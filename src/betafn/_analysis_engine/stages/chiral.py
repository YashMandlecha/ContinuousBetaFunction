"""Massless estimates at fixed bare coupling, geometry, channel, and flow time.

Sources. The default linear form g²(am) = c0 + c1 am is the leading-order chiral-perturbation-
theory expectation that observables depend analytically and, at leading order, linearly on the
quark mass (Gasser and Leutwyler, Ann. Phys. 158 (1984) 142, https://doi.org/10.1016/0003-4916(84)90242-2;
Nucl. Phys. B 250 (1985) 465, https://doi.org/10.1016/0550-3213(85)90492-4). The stage treats the
polynomial powers as a declared analysis choice (docs/chiral-extrapolation.md); the fixed-coordinate
procedure reproduces the legacy ContinuousBetaFunction/src/betafn/stages/chiral.py (behavioural
reference). Full GLS with the parent-owned covariance: fitting/polynomial.py.
"""

from __future__ import annotations

from pathlib import Path
from betafn._analysis_engine.data.checkpoints import checkpointed

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from ..fitting import FitError, PolynomialFit, PolynomialModel
from ..fitting.polynomial import FitRequest, fit_many
from ..execution import validate_workers
from ..execution.progress import Progress, validate_verbosity
from ..setup import EnsembleKey
from .process import ProcessedChannel, ProcessingResult

Bounds = tuple[float | None, float | None]


class ChiralError(ValueError):
    """No valid chiral result could be produced; exclusions retain the reasons."""

    def __init__(self, message: str, exclusions: tuple[ChiralExclusion, ...] = ()) -> None:
        super().__init__(message)
        self.exclusions = exclusions


def _bounds(value: Bounds | None, name: str) -> tuple[float, float]:
    if value is None:
        return -np.inf, np.inf
    if len(value) != 2 or any(item is not None and not np.isfinite(item) for item in value):
        raise ConfigurationError(f"{name} requires two finite bounds or None")
    lower = -np.inf if value[0] is None else float(value[0])
    upper = np.inf if value[1] is None else float(value[1])
    if lower > upper:
        raise ConfigurationError(f"{name} lower bound must not exceed upper bound")
    return lower, upper


@dataclass(frozen=True)
class ChiralExtrapolation:
    """Extrapolate g² only; beta is derived after the infinite-volume limit.

    All available positive masses in mass_range are used at every common
    measured time in times. No interpolation or flow-time thinning occurs.
    Existing zero-mass measurements take precedence over an extrapolation.
    Exclude individual ensembles by semantic EnsembleKey identity.
    """

    model: PolynomialModel = field(default_factory=PolynomialModel)
    times: Bounds | None = None
    mass_range: Bounds | None = None
    exclude: tuple[EnsembleKey, ...] = ()
    quality_threshold: float = 0.05
    workers: int = 1
    verbosity: int = 0

    checkpoint_path: str | Path | None = None
    load_checkpoint: bool = False
    save_checkpoint: bool = False
    production: bool | str = False
    _production_origin: str | None = None

    def __post_init__(self) -> None:
        from .production import validate_production_selector
        validate_production_selector(self.production)
        validate_workers(self.workers)
        validate_verbosity(self.verbosity)
        if not isinstance(self.model, PolynomialModel):
            raise ConfigurationError("chiral model must be a PolynomialModel")
        for name in ("times", "mass_range"):
            value = getattr(self, name)
            _bounds(value, name)
            if value is not None:
                object.__setattr__(self, name, tuple(value))
        object.__setattr__(self, "exclude", tuple(self.exclude))
        if any(not isinstance(key, EnsembleKey) for key in self.exclude):
            raise ConfigurationError("exclude must contain EnsembleKey values")
        for key in self.exclude:
            key.identity
        if not np.isfinite(self.quality_threshold) or not 0 < self.quality_threshold < 1:
            raise ConfigurationError("quality_threshold must lie between zero and one")

    def report(self) -> str:
        return "\n".join((
            "Chiral extrapolation configuration (not a completed-run report)",
            f"model: polynomial powers={self.model.powers}; target am=0; no priors",
            "fixed: bare coupling, lattice geometry, flow action, energy operator, t/a²",
            f"flow-time window: {self.times or 'all'}; positive-mass window: {self.mass_range or 'all'}",
            f"explicitly excluded ensembles: {len(self.exclude)}",
            "massless measurements: retain directly when available",
            f"quantity: coupling only; workers: {self.workers}; beta deferred until infinite volume",
            f"verbosity: {self.verbosity}",
            "covariance: full across masses in each fit; no regularization or chi² rescaling",
            f"quality: flag Q < {self.quality_threshold:g}; keep flagged fits; zero dof unassessed",
        ))

    @checkpointed("chiral")
    def run(self, source: ProcessingResult) -> ChiralResult:
        return _extrapolate(source, self)


@dataclass(frozen=True)
class ChiralFit:
    flow_time: float
    fit: PolynomialFit


@dataclass(frozen=True)
class ChiralChannel:
    flow: str
    observable: str
    flow_times: tuple[float, ...]
    coupling: tuple[gv.GVar, ...]
    origin: Literal["measured", "extrapolated"]
    sources: tuple[EnsembleKey, ...]
    fits: tuple[ChiralFit, ...]
    support_times: tuple[float, ...] = ()


@dataclass(frozen=True)
class ChiralEnsemble:
    key: EnsembleKey
    channels: tuple[ChiralChannel, ...]


@dataclass(frozen=True)
class ChiralExclusion:
    key: EnsembleKey
    flow: str
    observable: str
    flow_time: float | None
    reason: str


@dataclass(frozen=True)
class ChiralResult:
    configuration: ChiralExtrapolation
    source: ProcessingResult
    ensembles: tuple[ChiralEnsemble, ...]
    exclusions: tuple[ChiralExclusion, ...]

    def report(self) -> str:
        config = self.configuration
        lines = [config.report().replace(
            "configuration (not a completed-run report)", "completed result",
        )]
        channels = tuple(channel for ensemble in self.ensembles for channel in ensemble.channels)
        lines.extend((
            f"massless channels: {len(channels)} "
            f"({sum(c.origin == 'extrapolated' for c in channels)} extrapolated, "
            f"{sum(c.origin == 'measured' for c in channels)} measured)",
            f"upstream rejected files: {len(self.source.exclusions)}; "
            f"unresolved autocorrelation: {self.source.unresolved_autocorrelation_count} ensemble(s)",
            f"upstream missing files: {len(self.source.inventory.missing) if self.source.inventory is not None else 'inventory unavailable'}",
            "Errors are propagated statistical errors; mass-model uncertainty is not included.",
            "Q values are per-time diagnostics, not independent tests across flow time.",
            "", "bare / geometry / channel: origin; masses; times; fit quality",
        ))
        for ensemble in self.ensembles:
            bare, volume, _ = ensemble.key.identity
            for channel in ensemble.channels:
                masses = ", ".join(f"{key.identity[2]:g}" for key in channel.sources)
                times = channel.flow_times
                lines.append(
                    f"{bare:g} / {volume} / {channel.flow}/{channel.observable}: "
                    f"{channel.origin}; am=[{masses}]; {len(times)} times [{times[0]:g}, {times[-1]:g}]"
                )
                fits = [item.fit for item in channel.fits]
                if fits:
                    assessed = [fit for fit in fits if fit.q_value is not None]
                    flagged = sum(fit.q_value < config.quality_threshold for fit in assessed)
                    unassessed = len(fits) - len(assessed)
                    quality = (
                        f"min Q={min(fit.q_value for fit in assessed):.3g}; "
                        f"max chi²/dof={max(fit.chi2 / fit.dof for fit in assessed):.3g}"
                        if assessed else "quality unassessed"
                    )
                    lines.append(f"  coupling: {quality}; {flagged} flagged; {unassessed} zero-dof fits")
        if self.exclusions:
            lines.extend(("", "Excluded inputs / targets (full detail in result.exclusions):"))
            grouped: dict[tuple[EnsembleKey, str, str, str], list[float]] = defaultdict(list)
            for item in self.exclusions:
                entry = grouped[(item.key, item.flow, item.observable, item.reason)]
                if item.flow_time is not None:
                    entry.append(item.flow_time)
            for (key, flow, observable, reason), times in grouped.items():
                window = f"; {len(times)} times [{min(times):g}, {max(times):g}]" if times else ""
                lines.append(f"  {key.coupling}/{key.volume}/am={key.mass} {flow}/{observable}: {reason}{window}")
        return "\n".join(lines)


def _validate_channel(channel: ProcessedChannel) -> None:
    times = np.asarray(channel.flow_times, dtype=float)
    if (times.ndim != 1 or not len(times) or not np.all(np.isfinite(times))
            or np.any(np.diff(times) <= 0)
            or len(channel.coupling) != len(times)):
        raise FitError("invalid or inconsistent flow-time support")
    for values in (channel.coupling,):
        if any(not isinstance(value, gv.GVar) for value in values):
            raise FitError("channel values must be correlated estimates")
        if not np.all(np.isfinite(gv.mean(values))) or not np.all(np.isfinite(gv.sdev(values))):
            raise FitError("non-finite channel estimates")


def _extrapolate(source: ProcessingResult, config: ChiralExtrapolation) -> ChiralResult:
    progress = Progress(config.verbosity, "Chiral")
    progress.message(f"preparing coupling fits: powers {config.model.powers}; "
                     f"times {config.times or 'all'}; masses {config.mass_range or 'all'}; "
                     f"workers={config.workers}")
    low, high = _bounds(config.times, "times")
    mass_bounds = _bounds(config.mass_range, "mass_range")
    mass_low, mass_high = (Decimal(str(bound)) for bound in mass_bounds)
    excluded = {key.identity for key in config.exclude}
    groups: dict[tuple[Decimal, str, str, str], dict[Decimal, tuple[EnsembleKey, ProcessedChannel]]] = defaultdict(dict)
    exclusions: list[ChiralExclusion] = []
    for ensemble in sorted(source.ensembles, key=lambda item: item.key.identity):
        bare, volume, mass = ensemble.key.identity
        reason = None
        if ensemble.key.identity in excluded:
            reason = "explicitly excluded ensemble"
        elif mass < 0:
            reason = "negative mass is outside this chiral extrapolation's domain"
        elif mass != 0 and not mass_low <= mass <= mass_high:
            reason = "outside positive-mass fit window"
        for channel in ensemble.channels:
            if reason is not None:
                exclusions.append(ChiralExclusion(ensemble.key, channel.flow, channel.observable, None, reason))
                continue
            group = groups[(bare, volume, channel.flow, channel.observable)]
            if mass in group:
                raise ChiralError(f"duplicate mass/channel input: {ensemble.key}, {channel.flow}/{channel.observable}")
            group[mass] = (ensemble.key, channel)
    outputs: dict[tuple[Decimal, str], list[ChiralChannel]] = defaultdict(list)
    requests: list[FitRequest] = []
    pending: list[tuple[EnsembleKey, str, str, tuple[EnsembleKey, ...], tuple[float, ...], tuple[float, ...], int]] = []
    for (bare, volume, flow, observable), group in sorted(groups.items()):
        target = EnsembleKey(str(bare), volume, "0")
        try:
            used = (group[Decimal(0)],) if Decimal(0) in group else group.values()
            for _, channel in used:
                _validate_channel(channel)
        except FitError as error:
            exclusions.append(ChiralExclusion(target, flow, observable, None, str(error)))
            continue
        if Decimal(0) in group:
            key, measured = group[Decimal(0)]
            indices = tuple(i for i, time in enumerate(measured.flow_times) if low <= time <= high)
            for mass, (unused, _) in group.items():
                if mass != 0:
                    exclusions.append(ChiralExclusion(unused, flow, observable, None, "measured zero-mass channel takes precedence"))
            for time in measured.flow_times:
                if not low <= time <= high:
                    exclusions.append(ChiralExclusion(key, flow, observable, time, "outside flow-time window"))
            if not indices:
                exclusions.append(ChiralExclusion(key, flow, observable, None, "no times in requested window"))
                continue
            outputs[(bare, volume)].append(ChiralChannel(
                flow, observable, tuple(measured.flow_times[i] for i in indices),
                tuple(measured.coupling[i] for i in indices),
                "measured", (key,), (),
            ))
            continue
        inputs = tuple(group[mass] for mass in sorted(group))
        if len(inputs) < config.model.parameter_count:
            exclusions.append(ChiralExclusion(target, flow, observable, None,
                f"powers {config.model.powers} requires at least {config.model.parameter_count} masses; found {len(inputs)}"))
            continue
        grids = [set(channel.flow_times) for _, channel in inputs]
        common = set.intersection(*grids)
        for time in sorted(set.union(*grids)):
            reason = None
            if not low <= time <= high:
                reason = "outside flow-time window"
            elif time not in common:
                reason = "flow time absent at one or more selected masses; no interpolation"
            if reason is not None:
                exclusions.append(ChiralExclusion(target, flow, observable, time, reason))
        selected = sorted(time for time in common if low <= time <= high)
        if not selected:
            exclusions.append(ChiralExclusion(target, flow, observable, None, "no common flow times in requested window"))
            continue
        locations = [{time: i for i, time in enumerate(channel.flow_times)} for _, channel in inputs]
        masses = tuple(float(key.identity[2]) for key, _ in inputs)
        pending.append((target, flow, observable, tuple(key for key, _ in inputs), tuple(selected), tuple(t for t in sorted(set.union(*grids)) if low <= t <= high), len(requests)))
        for time in selected:
            requests.append((config.model, masses, tuple(channel.coupling[grid[time]]
                             for (_, channel), grid in zip(inputs, locations))))
    measured = sum(len(channels) for channels in outputs.values())
    progress.message(f"{len(groups)} selected channels; {measured} measured massless channels retained; "
                     f"{len(pending)} channels to extrapolate; {len(exclusions)} input/target exclusions")
    fit_progress = Progress(config.verbosity, "Chiral", len(requests))

    def fitted(fit: PolynomialFit | FitError) -> None:
        failed = isinstance(fit, FitError)
        fit_progress.advance(rejected=failed, detail=str(fit) if failed else "",
                             flagged=not failed and fit.q_value is not None and fit.q_value < config.quality_threshold)

    solutions = fit_many(requests, workers=config.workers, on_result=fitted,
                         on_wait=fit_progress.waiting if config.verbosity else None)
    for target, flow, observable, sources, times, support_times, start in pending:
        fits: list[ChiralFit] = []
        accepted_times: list[float] = []
        coupling_values: list[gv.GVar] = []
        for time, fit in zip(times, solutions[start:start + len(times)]):
            if isinstance(fit, FitError):
                exclusions.append(ChiralExclusion(target, flow, observable, time, str(fit)))
                continue
            accepted_times.append(time)
            coupling_values.append(fit.evaluate(0.0))
            fits.append(ChiralFit(time, fit))
        if fits:
            outputs[target.identity[:2]].append(ChiralChannel(
                flow, observable, tuple(accepted_times), tuple(coupling_values),
                "extrapolated", sources, tuple(fits), support_times,
            ))
    if not outputs:
        reasons = "; ".join(sorted({entry.reason for entry in exclusions}))
        progress.message(f"failed: no massless channels; {len(exclusions)} exclusions")
        raise ChiralError(f"no massless channels could be produced: {reasons or 'empty processing result'}", tuple(exclusions))
    progress.message(f"complete: {sum(len(channels) for channels in outputs.values())} massless channels; "
                     f"{len(exclusions)} input/target exclusions (see report)")
    return ChiralResult(
        config, source,
        tuple(ChiralEnsemble(EnsembleKey(str(bare), volume, "0"), tuple(sorted(channels, key=lambda channel: (channel.flow, channel.observable))))
              for (bare, volume), channels in sorted(outputs.items())),
        tuple(exclusions),
    )
