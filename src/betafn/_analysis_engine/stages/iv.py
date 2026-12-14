"""Infinite-volume coupling with an explicit derivative/volume ordering.

Sources. The leading algebraic finite-volume effect of the flowed energy density at fixed
t/a² is the zero-mode term proportional to t²/L⁴, Fodor, Holland, Kuti, Nogradi and Wong,
JHEP 11 (2012) 007, https://doi.org/10.1007/JHEP11(2012)007, Eq. (1.3); the t²/L⁴ form in the
continuous-beta-function context is discussed by Hasenfratz and Witzel, Phys. Rev. D 101 (2020)
034514, https://doi.org/10.1103/PhysRevD.101.034514, and the infinite-volume analysis by
Hasenfratz and Peterson, arXiv:2402.18038, Sec. III.1 (as cited in
docs/infinite-volume-extrapolation.md). The coordinate a/L (first spatial
extent) and the fixed-aspect-ratio requirement are toolkit choices; the legacy
ContinuousBetaFunction/src/betafn/stages/iv.py used inverse four-volume. Slope pooling:
stages/fv_pooling.py. docs/infinite-volume-extrapolation.md.
Independent beta extrapolation: Hasenfratz et al., PRD 108 (2023) 014502,
DOI 10.1103/PhysRevD.108.014502, Sec. III B.
"""

from __future__ import annotations

from pathlib import Path
from betafn._analysis_engine.data.checkpoints import checkpointed

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from ..execution import validate_workers
from ..execution.progress import Progress, validate_verbosity
from ..fitting import FitError, PolynomialFit, PolynomialModel
from ..fitting.polynomial import FitRequest, fit_many
from ..fitting.joint_volume import (JointVolumeFamily, JointVolumeFit, JointVolumeShared, JointVolumeSolution,
                                    fit_joint_volume, fit_joint_volume_family, fit_joint_volume_shared, select_points)
from ..setup import EnsembleKey
from .chiral import Bounds, ChiralChannel, ChiralResult, _bounds
from .differentiation import DerivativePoint, DerivativeResult, FlowDerivative
from .fv_pooling import FiniteVolumePooling, FiniteVolumePoolingResult, pool_infinite_volume
from .fv_bare import BareCouplingSlope
from .tree_level import LatticeGeometry


DISPLAY_MODES = ("pooled", "unpooled", "both")


def display_mode(result: InfiniteVolumeResult, override: str | None = None) -> str:
    """What a plot shows: 'unpooled' when the result was not pooled, else the override or the configuration's display."""
    if override is not None and override not in DISPLAY_MODES:
        raise ValueError(f"pooling display must be one of {DISPLAY_MODES} or None")
    if result.pooling is None:
        return "unpooled"
    return override or getattr(result.configuration, "display", "both")


class InfiniteVolumeError(ValueError):
    def __init__(self, message: str, exclusions: tuple[InfiniteVolumeExclusion, ...] = ()) -> None:
        super().__init__(message)
        self.exclusions = exclusions


@dataclass(frozen=True)
class InfiniteVolumeExtrapolation:
    """Fit g² versus a/L at fixed bare coupling, channel, and flow time.

    A constant plus power four is linear in (a/L)^4. Geometry aspect ratios
    must match within each fit. L is the first spatial extent; all four
    extents scale together. Input is the explicit completed chiral stage.

    ``pooling`` (a FiniteVolumePooling) pools the finite-volume slope across
    bare couplings sharing a volume set before differentiation; the per-coupling
    fits are kept unchanged in ``channel.fits``.

    ``display`` ("pooled", "unpooled" or "both") is what infinite-volume plots show
    by default when pooling is on: the pooled values (used downstream), each
    coupling's own volume fit, or both. Display only; it never changes a result,
    and every plot can override it with its own ``pooling`` option.

    ``joint`` (a JointVolumeFit) replaces the independent fit at every flow time by one fit
    of all flow times and volumes of a channel, with finite-volume coefficients smooth in the
    flow time and, optionally, a damping length (fitting/joint_volume.py,
    docs/joint-finite-volume-fit.md). The terms are those of ``model``. The volume set may then
    differ between flow times; ``channel.fits`` hold the joint model at each flow time and
    ``channel.joint`` the solution and its quality.
    """

    model: PolynomialModel = field(default_factory=lambda: PolynomialModel(4, 4))
    times: Bounds | None = None
    volumes: tuple[int | str, ...] | None = None
    exclude: tuple[EnsembleKey, ...] = ()
    derivative: FlowDerivative = field(default_factory=FlowDerivative)
    quality_threshold: float = 0.05
    pooling: FiniteVolumePooling | None = None
    slope_model: BareCouplingSlope | None = None
    beta_order: str = "after-volume"
    joint: JointVolumeFit | None = None
    display: str = "both"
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
        if self.beta_order not in ("after-volume", "before-volume"):
            raise ConfigurationError("beta_order must be after-volume or before-volume")
        if self.beta_order == "before-volume" and (self.pooling is not None or self.slope_model is not None):
            raise ConfigurationError("independent beta extrapolation does not support slope pooling")
        if self.slope_model is not None and not isinstance(self.slope_model, BareCouplingSlope):
            raise ConfigurationError("slope_model must be BareCouplingSlope or None")
        if self.slope_model is not None and self.pooling is not None:
            raise ConfigurationError("choose slope_model or pooling, not both")
        if self.slope_model is not None and self.model.powers != (0,4):
            raise ConfigurationError("direct bare-coupling slope requires the leading (a/L)^4 model")
        if self.pooling is not None and not isinstance(self.pooling, FiniteVolumePooling):
            raise ConfigurationError("pooling must be a FiniteVolumePooling or None")
        if self.display not in DISPLAY_MODES:
            raise ConfigurationError(f"display must be one of {DISPLAY_MODES}")
        if self.joint is not None:
            if not isinstance(self.joint, JointVolumeFit):
                raise ConfigurationError("joint must be a JointVolumeFit or None")
            if self.pooling is not None or self.slope_model is not None:
                raise ConfigurationError("choose the joint fit over flow times or slope pooling across bare couplings, not both")
            if self.beta_order != "after-volume":
                raise ConfigurationError("the joint finite-volume fit extrapolates the coupling; beta_order must be after-volume")
            if isinstance(self.model, PolynomialModel) and self.model.parameter_count < 2:
                raise ConfigurationError("a joint finite-volume fit needs a model with at least one finite-volume term")
        validate_verbosity(self.verbosity)
        if not isinstance(self.model, PolynomialModel):
            raise ConfigurationError("infinite-volume model must be a PolynomialModel")
        if not isinstance(self.derivative, FlowDerivative):
            raise ConfigurationError("derivative must be a FlowDerivative")
        _bounds(self.times, "times")
        if self.times is not None:
            object.__setattr__(self, "times", tuple(self.times))
        if self.volumes is not None:
            if isinstance(self.volumes, (str, bytes)):
                raise ConfigurationError("volumes must be a sequence")
            object.__setattr__(self, "volumes", tuple(self.volumes))
        object.__setattr__(self, "exclude", tuple(self.exclude))
        for key in self.exclude:
            if not isinstance(key, EnsembleKey) or key.identity[2] != 0:
                raise ConfigurationError("exclude must contain zero-mass EnsembleKey values")
        if not np.isfinite(self.quality_threshold) or not 0 < self.quality_threshold < 1:
            raise ConfigurationError("quality_threshold must lie between zero and one")

    def report(self) -> str:
        return "\n".join((
            "Infinite-volume extrapolation configuration (not a completed-run report)",
            f"model: polynomial powers={self.model.powers} in a/L"
            + (f" with ln(a/L) terms at powers {self.model.log_powers}" if self.model.log_powers else "")
            + "; intercept at a/L=0; no priors",
            "fixed: bare coupling, mass=0, flow action, energy operator, t/a²; fixed geometry aspect ratios",
            f"flow-time window: {self.times or 'all'}; volumes: {self.volumes or 'all'}; workers: {self.workers}",
            f"verbosity: {self.verbosity}",
            ("limit order: processing -> chiral coupling -> finite-volume beta -> independent coupling and beta volume fits"
             if self.beta_order == "before-volume" else "limit order: processing -> chiral coupling -> infinite-volume coupling -> beta_GF=-t dg²/dt"),
            f"derivative: centered {self.derivative.stencil_size}-point stencil; no bridging missing estimates",
            f"beta derivative/volume order: {self.beta_order}",
            ("Independent coupling and beta volume fits: https://doi.org/10.1103/PhysRevD.108.014502, Sec. III B"
             if self.beta_order == "before-volume" else "Beta is differentiated after the volume limit."),
            "covariance: full GLS; parent-owned gvar dependencies; no regularization or chi² rescaling",
            f"quality: flag Q < {self.quality_threshold:g}; keep flagged fits; zero dof unassessed",
            (self.slope_model or self.pooling).report() if (self.slope_model or self.pooling) is not None else "finite-volume slope pooling: off",
            *((self.joint.report(),) if self.joint is not None else ()),
            f"plots show (when pooled): {self.display}",
        ))

    @checkpointed("infinite-volume")
    def run(self, source: ChiralResult, *, workspace=None) -> InfiniteVolumeResult:
        if not isinstance(source, ChiralResult):
            raise InfiniteVolumeError("infinite volume requires a ChiralResult, including direct zero-mass channels")
        return _extrapolate(source, self, workspace=workspace)


@dataclass(frozen=True)
class InfiniteVolumeKey:
    coupling: str

    @property
    def volume(self) -> None:
        return None

    @property
    def identity(self) -> tuple[Decimal, None, Decimal]:
        return Decimal(self.coupling.replace("p", ".")), None, Decimal(0)


@dataclass(frozen=True)
class InfiniteVolumeFit:
    flow_time: float
    fit: PolynomialFit


@dataclass(frozen=True)
class InfiniteVolumeChannel:
    flow: str
    observable: str
    flow_times: tuple[float, ...]
    coupling: tuple[gv.GVar, ...]
    sources: tuple[EnsembleKey, ...]
    fits: tuple[InfiniteVolumeFit, ...]
    derivative: DerivativeResult
    support_times: tuple[float, ...]
    # With pooling: each coupling's own volume-fit intercept at flow_times, on the same compact
    # lineage as ``coupling`` (display and comparison only; ``coupling`` holds the pooled values).
    unpooled_coupling: tuple[gv.GVar, ...] = ()
    beta_fits: tuple[InfiniteVolumeFit, ...] = ()
    # With a joint fit over flow times: its solution (coefficients, damping length, quality).
    joint: JointVolumeSolution | None = None

    @property
    def beta_flow_times(self) -> tuple[float, ...]:
        return tuple(point.flow_time for point in self.derivative.points)

    @property
    def beta(self) -> tuple[gv.GVar, ...]:
        return tuple(point.value for point in self.derivative.points)


@dataclass(frozen=True)
class InfiniteVolumeTrajectory:
    key: InfiniteVolumeKey
    channels: tuple[InfiniteVolumeChannel, ...]


def combine_infinite_volume(members) -> "InfiniteVolumeResult":
    """Infinite-volume results of several datasets of one theory, combined for one joint fit.

    For datasets that discretize the same continuum differently (e.g. values of an action parameter): each channel's
    observable becomes "<observable> <label>" (the label alone when all datasets share one observable), so the joint
    stage gives every dataset its own cutoff coefficients, and
    ``JointInterpolationContinuum(common_continuum=True)`` fits one continuum to all of them. The datasets are
    independent Monte Carlo samples; each keeps its own covariance. Bare couplings need not coincide across datasets.
    """
    from collections.abc import Mapping
    from dataclasses import replace
    items = tuple(members.items()) if isinstance(members, Mapping) else tuple(members)
    labels = [label for label, _ in items]
    if len(items) < 2:
        raise ConfigurationError("combining needs at least two infinite-volume results")
    if len(set(labels)) != len(labels) or any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ConfigurationError("combined datasets need distinct non-empty labels")
    for label, member in items:
        if not isinstance(member, InfiniteVolumeResult):
            raise ConfigurationError(f"{label}: combine InfiniteVolumeResult objects")
        if member.combined:
            raise ConfigurationError(f"{label}: combine the results of single datasets, not combined results")
    # One observable shared by every dataset: the label alone names a dataset's channels.
    single = len({channel.observable for _, member in items for trajectory in member.trajectories
                  for channel in trajectory.channels}) == 1
    trajectories = tuple(
        replace(trajectory, channels=tuple(replace(channel, observable=label if single else f"{channel.observable} {label}")
                                           for channel in trajectory.channels))
        for label, member in items for trajectory in member.trajectories)
    exclusions = tuple(exclusion for _, member in items for exclusion in member.exclusions)
    first = items[0][1]
    return InfiniteVolumeResult(first.configuration, first.source, trajectories, exclusions, combined=items)


@dataclass(frozen=True)
class InfiniteVolumeExclusion:
    coupling: str
    flow: str
    observable: str
    flow_time: float | None
    reason: str
    volume: str | None = None


@dataclass(frozen=True)
class InfiniteVolumeResult:
    configuration: InfiniteVolumeExtrapolation
    source: ChiralResult
    trajectories: tuple[InfiniteVolumeTrajectory, ...]
    exclusions: tuple[InfiniteVolumeExclusion, ...]
    pooling: FiniteVolumePoolingResult | None = None
    # With a joint fit tied across bare couplings by a length law: (flow, observable, family) per channel type.
    families: tuple[tuple[str, str, JointVolumeFamily | JointVolumeShared], ...] = ()
    # A combination of several datasets (``combine_infinite_volume``): (label, result) of each; their channels are
    # carried here with observables renamed "<observable> <label>". Empty for the result of one dataset.
    combined: tuple[tuple[str, "InfiniteVolumeResult"], ...] = ()

    def report(self) -> str:
        lines = [self.configuration.report().replace("configuration (not a completed-run report)", "completed result")]
        if self.combined:
            lines.append("combined datasets (independent; channels renamed '<observable> <label>'): "
                         + ", ".join(label for label, _ in self.combined))
        if self.pooling is not None:
            lines.extend(self.pooling.report().splitlines()[1:])
        for flow, observable, family in self.families:
            lines.append(f"{flow}/{observable}: {family.report()}")
        lines.append(f"bare couplings: {len(self.trajectories)}; upstream chiral exclusions: {len(self.source.exclusions)}")
        processing = self.source.source
        lines.append(f"upstream rejected files: {len(processing.exclusions)}; unresolved autocorrelation: {processing.unresolved_autocorrelation_count} ensemble(s)")
        lines.append("Statistical covariance is retained; model-choice and derivative-truncation errors are not included.")
        for trajectory in self.trajectories:
            for channel in trajectory.channels:
                fits = [item.fit for item in channel.fits]
                assessed = [fit for fit in fits if fit.q_value is not None]
                flagged = sum(fit.q_value < self.configuration.quality_threshold for fit in assessed)
                quality = f"min Q={min(fit.q_value for fit in assessed):.3g}" if assessed else "quality unassessed"
                lines.append(f"{trajectory.key.coupling} / {channel.flow}/{channel.observable}: "
                             f"{len(channel.sources)} volumes; {len(fits)} coupling fits; {len(channel.beta)} derived beta points; "
                             f"{quality}; {flagged} flagged; {len(fits)-len(assessed)} zero-dof fits")
                lines.append("  geometries (a/L increasing): " + ", ".join(key.volume for key in channel.sources))
                if channel.joint is not None:
                    lines.append("  " + channel.joint.report())
                lines.append(f"  coupling times [{channel.flow_times[0]:g}, {channel.flow_times[-1]:g}]; "
                             f"derivative exclusions: {len(channel.derivative.exclusions)}")
        if self.exclusions:
            lines.append("Excluded inputs / targets (full detail in result.exclusions):")
            grouped: dict[tuple[str, str, str, str | None, str], list[float]] = defaultdict(list)
            for item in self.exclusions:
                times = grouped[(item.coupling, item.flow, item.observable, item.volume, item.reason)]
                if item.flow_time is not None:
                    times.append(item.flow_time)
            for (bare, flow, observable, volume, reason), times in grouped.items():
                suffix = f"; {len(times)} times [{min(times):g}, {max(times):g}]" if times else ""
                lines.append(f"  {bare}/{flow}/{observable}{'/' + volume if volume else ''}: {reason}{suffix}")
        return "\n".join(lines)


def _extrapolate_jointly(source: ChiralResult, config: InfiniteVolumeExtrapolation, groups: dict,
                         exclusions: list[InfiniteVolumeExclusion], progress: Progress) -> InfiniteVolumeResult:
    """One joint fit per channel over its flow times and volumes (fitting/joint_volume.py).

    With a length law the bare couplings of a flow and operator are fitted together.
    """
    joint = config.joint
    low, high = _bounds(config.times, "times")
    selected: dict[tuple[Decimal, str, str], tuple] = {}
    for (bare, flow, observable), inputs in sorted(groups.items()):
        def reject(reason: str, time: float | None = None) -> None:
            exclusions.append(InfiniteVolumeExclusion(str(bare), flow, observable, time, reason))

        if len({key.volume for key, _ in inputs}) != len(inputs):
            raise InfiniteVolumeError(f"duplicate geometry at {bare}/{flow}/{observable}")
        geometries = [LatticeGeometry.parse(key.volume).extents for key, _ in inputs]
        if joint.damping is not None and any(len(extents) != 2 for extents in geometries):
            raise InfiniteVolumeError("the massive-torus damping factor is implemented for two-dimensional lattices only")
        if len(inputs) < 2:
            reject(f"a joint finite-volume fit requires at least 2 volumes; found {len(inputs)}")
            continue
        if len({tuple(Fraction(extent, extents[0]) for extent in extents) for extents in geometries}) != 1:
            reject("geometry aspect ratios differ; a one-coordinate infinite-volume fit is undefined")
            continue
        inputs.sort(key=lambda item: 1.0 / LatticeGeometry.parse(item[0].volume).extents[0])
        coordinates = tuple(1.0 / LatticeGeometry.parse(key.volume).extents[0] for key, _ in inputs)
        locations = [{time: i for i, time in enumerate(channel.flow_times)} for _, channel in inputs]
        union = sorted(set().union(*(channel.support_times or channel.flow_times for _, channel in inputs)))
        times = tuple(time for time in union if low <= time <= high)
        fit_times: list[float] = []
        fit_coordinates: list[tuple[float, ...]] = []
        fit_values: list[tuple[gv.GVar, ...]] = []
        for time in union:
            if not low <= time <= high:
                reject("outside flow-time window", time)
                continue
            present = [index for index, grid in enumerate(locations) if time in grid]
            keep = select_points(joint, time, [coordinates[index] for index in present])
            if not keep:
                reject(f"fewer than {joint.minimum_volumes} volumes at this flow time"
                       + (f" with sqrt(8t)/L <= {joint.smearing_max:g}" if joint.smearing_max is not None else ""), time)
                continue
            chosen = [present[index] for index in keep]
            fit_times.append(time)
            fit_coordinates.append(tuple(coordinates[index] for index in chosen))
            fit_values.append(tuple(inputs[index][1].coupling[locations[index][time]] for index in chosen))
        if not fit_times:
            reject("no flow times with enough volumes in the requested window")
            continue
        used = {x for group in fit_coordinates for x in group}
        sources = tuple(key for (key, _), x in zip(inputs, coordinates) if x in used)
        selected[bare, flow, observable] = (times, fit_times, fit_coordinates, fit_values, sources)
    progress.message(f"{len(selected)} channels selected for joint finite-volume fits; {len(exclusions)} input/target exclusions")

    solutions: dict[tuple[Decimal, str, str], JointVolumeSolution] = {}
    families: list[tuple[str, str, JointVolumeFamily | JointVolumeShared]] = []

    def collect(flow: str, observable: str, members: dict, family) -> None:
        families.append((flow, observable, family))
        for bare in members:
            if float(bare) in family.solutions:
                solutions[bare, flow, observable] = family.solutions[float(bare)]
            else:
                exclusions.append(InfiniteVolumeExclusion(str(bare), flow, observable, None,
                                                          family.failures.get(float(bare), "not fitted")))

    for flow, observable in sorted({(flow, observable) for _, flow, observable in selected}):
        members = {bare: content for (bare, f, o), content in selected.items() if (f, o) == (flow, observable)}
        sharing = {bare: content for bare, content in members.items()
                   if joint.shared is not None and joint.shared.includes(float(bare))}
        alone = {bare: content for bare, content in members.items() if bare not in sharing}
        law_parameters = None if joint.length is None else tuple(joint.length.start)
        if alone and joint.length is not None:
            try:
                family = fit_joint_volume_family(joint, config.model, {float(bare): content[1:4] for bare, content in alone.items()})
            except FitError as error:
                for bare in alone:
                    exclusions.append(InfiniteVolumeExclusion(str(bare), flow, observable, None, f"joint fit with the length law failed: {error}"))
            else:
                law_parameters = tuple(float(value) for value in gv.mean(family.parameters))
                collect(flow, observable, alone, family)
        elif alone:
            for bare, content in alone.items():
                try:
                    solutions[bare, flow, observable] = fit_joint_volume(joint, config.model, *content[1:4])
                except FitError as error:
                    exclusions.append(InfiniteVolumeExclusion(str(bare), flow, observable, None, str(error)))
        if not sharing:
            continue
        # Shared coefficients are implemented for undamped channels: the law must leave them an infinite length.
        damped = [] if joint.length is None else [bare for bare in sharing
                                                  if float(joint.length.inverse_length(float(bare), law_parameters)) > 0]
        if damped:
            raise InfiniteVolumeError(f"shared coefficients need undamped channels, but the length law gives a finite length at "
                                      f"{flow}/{observable} for bare couplings {', '.join(str(bare) for bare in damped)}: "
                                      "restrict SharedCoefficients.bare_couplings")
        try:
            family = fit_joint_volume_shared(joint, config.model, {float(bare): content[1:4] for bare, content in sharing.items()})
        except FitError as error:
            for bare in sharing:
                exclusions.append(InfiniteVolumeExclusion(str(bare), flow, observable, None, f"joint fit with shared coefficients failed: {error}"))
            continue
        collect(flow, observable, sharing, family)

    outputs: dict[Decimal, list[InfiniteVolumeChannel]] = defaultdict(list)
    for (bare, flow, observable), solution in sorted(solutions.items()):
        times, fit_times, fit_coordinates, fit_values, sources = selected[bare, flow, observable]
        lookup = dict(zip(solution.flow_times, solution.values))
        derivative = config.derivative.apply(times, [lookup.get(time) for time in times])
        exclusions.extend(InfiniteVolumeExclusion(str(bare), flow, observable, time, reason)
                          for time, reason in derivative.exclusions)
        fits = tuple(InfiniteVolumeFit(time, solution.time_fit(index, fit_coordinates[index], fit_values[index]))
                     for index, time in enumerate(solution.flow_times))
        outputs[bare].append(InfiniteVolumeChannel(flow, observable, solution.flow_times, solution.values, sources,
                                                   fits, derivative, times, (), (), solution))
    if not outputs:
        reasons = "; ".join(sorted({item.reason for item in exclusions}))
        progress.message(f"failed: no infinite-volume channels; {len(exclusions)} exclusions")
        raise InfiniteVolumeError(f"no infinite-volume channels could be produced: {reasons or 'empty input'}", tuple(exclusions))
    progress.message(f"complete: {sum(len(channels) for channels in outputs.values())} jointly fitted infinite-volume channels; "
                     f"{len(exclusions)} input/target exclusions (see report)")
    return InfiniteVolumeResult(config, source,
        tuple(InfiniteVolumeTrajectory(InfiniteVolumeKey(str(bare)), tuple(channels)) for bare, channels in sorted(outputs.items())),
        tuple(exclusions), None, tuple(families))


def _pooled_blocks(pooling: FiniteVolumePoolingResult | None, flow: str, observable: str,
                   volumes: tuple[str, ...]) -> dict[float, int] | None:
    """With FiniteVolumePooling(common_times=False): the pooled block (set of bare couplings) of each flow time of a
    channel's layout, or None when every time of the layout shares one block."""
    if pooling is None:
        return None
    blocks = [layout for layout in pooling.layouts
              if (layout.flow, layout.observable, tuple(layout.volumes)) == (flow, observable, tuple(volumes))]
    if len(blocks) < 2:
        return None
    return {time: index for index, layout in enumerate(blocks) for time in layout.times}


def _derivative(derivative: FlowDerivative, times, trajectory, blocks: dict[float, int] | None) -> DerivativeResult:
    """The flow derivative of one channel. With per-time pooling its stencils stay inside one pooled block: where a
    bare coupling's reach ends the others change block and their pooled values can step, and a stencil across the
    step would turn it into a spike."""
    if blocks is None:
        return derivative.apply(times, trajectory)
    runs: list[list[int]] = []
    for index, time in enumerate(times):
        if runs and blocks.get(time) == blocks.get(times[runs[-1][-1]]):
            runs[-1].append(index)
        else:
            runs.append([index])
    points, exclusions = [], []
    half = derivative.stencil_size // 2
    for run in runs:
        part = derivative.apply([times[i] for i in run], [trajectory[i] for i in run])
        points += part.points
        inner = {times[i] for i in run[half:len(run) - half]}
        crossing = {times[i] for i in run if half <= i < len(times) - half}
        exclusions += [(time, "derivative stencil would cross a change of pooled bare couplings")
                       if reason == "insufficient centered derivative support" and time in crossing - inner
                       else (time, reason) for time, reason in part.exclusions]
    return DerivativeResult(tuple(sorted(points, key=lambda point: point.flow_time)), tuple(sorted(exclusions)))


def _extrapolate(source: ChiralResult, config: InfiniteVolumeExtrapolation, *, workspace=None) -> InfiniteVolumeResult:
    progress = Progress(config.verbosity, "Infinite volume")
    progress.message(f"preparing coupling fits: powers {config.model.powers}; "
                     f"times {config.times or 'all'}; volumes {config.volumes or 'all'}; workers={config.workers}")
    low, high = _bounds(config.times, "times")
    excluded = {key.identity for key in config.exclude}
    groups: dict[tuple[Decimal, str, str], list[tuple[EnsembleKey, ChiralChannel]]] = defaultdict(list)
    exclusions: list[InfiniteVolumeExclusion] = []
    for ensemble in source.ensembles:
        bare, volume, mass = ensemble.key.identity
        if mass != 0:
            raise InfiniteVolumeError("infinite-volume input must have zero fermion mass")
        extents = LatticeGeometry.parse(volume).extents
        spatial = extents[:-1] if len(extents) == 4 else extents      # all directions of a 2D lattice are spatial
        lx = spatial[0]
        reason = None
        if ensemble.key.identity in excluded:
            reason = "explicitly excluded geometry"
        elif config.volumes is not None and volume not in config.volumes and not (len(set(spatial)) == 1 and lx in config.volumes):
            reason = "outside volume selection"
        for channel in ensemble.channels:
            if reason is not None:
                exclusions.append(InfiniteVolumeExclusion(str(bare), channel.flow, channel.observable, None, reason, volume))
            else:
                groups[(bare, channel.flow, channel.observable)].append((ensemble.key, channel))
    if config.joint is not None:
        return _extrapolate_jointly(source, config, groups, exclusions, progress)
    requests: list[FitRequest] = []
    pending: list[tuple[Decimal, str, str, tuple[EnsembleKey, ...], tuple[float, ...], dict[float, int]]] = []
    for (bare, flow, observable), inputs in sorted(groups.items()):
        def reject(reason: str, time: float | None = None) -> None:
            exclusions.append(InfiniteVolumeExclusion(str(bare), flow, observable, time, reason))

        if len({key.volume for key, _ in inputs}) != len(inputs):
            raise InfiniteVolumeError(f"duplicate geometry at {bare}/{flow}/{observable}")
        if len(inputs) < config.model.parameter_count:
            reject(f"powers {config.model.powers} requires at least {config.model.parameter_count} volumes; found {len(inputs)}")
            continue
        shapes = {tuple(Fraction(extent, LatticeGeometry.parse(key.volume).extents[0])
                        for extent in LatticeGeometry.parse(key.volume).extents) for key, _ in inputs}
        if len(shapes) != 1:
            reject("geometry aspect ratios differ; a one-coordinate infinite-volume fit is undefined")
            continue
        inputs.sort(key=lambda item: 1.0 / LatticeGeometry.parse(item[0].volume).extents[0])
        coordinates = tuple(1.0 / LatticeGeometry.parse(key.volume).extents[0] for key, _ in inputs)
        grids = [set(channel.flow_times) for _, channel in inputs]
        common = set.intersection(*grids)
        # Retain failed upstream targets even when every volume lacks that
        # point, so differentiation cannot silently bridge a gap.
        union = sorted(set().union(*(channel.support_times or channel.flow_times for _, channel in inputs)))
        locations = [{time: i for i, time in enumerate(channel.flow_times)} for _, channel in inputs]
        indices: dict[float, int] = {}
        for time in union:
            if not low <= time <= high:
                reject("outside flow-time window", time)
            elif time not in common:
                reject("flow time absent at a selected volume; volume set remains fixed", time)
            else:
                indices[time] = len(requests)
                requests.append((config.model, coordinates, tuple(channel.coupling[grid[time]]
                                 for (_, channel), grid in zip(inputs, locations))))
        times = tuple(time for time in union if low <= time <= high)
        pending.append((bare, flow, observable, tuple(key for key, _ in inputs), times, indices))
        if not indices:
            reject("no common flow times in requested window")
    progress.message(f"{len(groups)} selected channels; {len(exclusions)} input/target exclusions")
    fit_progress = Progress(config.verbosity, "Infinite volume", len(requests))

    def fitted(fit: PolynomialFit | FitError) -> None:
        failed = isinstance(fit, FitError)
        fit_progress.advance(rejected=failed, detail=str(fit) if failed else "",
                             flagged=not failed and fit.q_value is not None and fit.q_value < config.quality_threshold)

    solutions = fit_many(requests, workers=config.workers, on_result=fitted,
                         on_wait=fit_progress.waiting if config.verbosity else None)
    beta_solutions = ()
    beta_indices = {}
    if config.beta_order == "before-volume":
        beta_requests = []
        for bare, flow, observable, sources, times, indices in pending:
            inputs = sorted(groups[bare, flow, observable],
                            key=lambda item: 1. / LatticeGeometry.parse(item[0].volume).extents[0])
            derivatives = []
            for key, channel in inputs:
                grid = channel.support_times or channel.flow_times
                lookup = dict(zip(channel.flow_times, channel.coupling))
                derivative = config.derivative.apply(grid, tuple(lookup.get(t) for t in grid))
                derivatives.append({p.flow_time:p.value for p in derivative.points})
            coordinates = tuple(1./LatticeGeometry.parse(key.volume).extents[0] for key, _ in inputs)
            for t in times:
                if all(t in d for d in derivatives):
                    beta_indices[bare,flow,observable,t] = len(beta_requests)
                    beta_requests.append((config.model,coordinates,tuple(d[t] for d in derivatives)))
        progress.message(f"independently extrapolating {len(beta_requests)} finite-volume beta values")
        beta_solutions = fit_many(beta_requests, workers=config.workers)
    pooled: dict | None = None
    own: dict | None = None
    pooling: FiniteVolumePoolingResult | None = None
    slope_configuration = config.slope_model or config.pooling
    if slope_configuration is not None:
        progress.message("pooling finite-volume slopes across bare couplings")
        if len(config.model.powers) != 2 or config.model.powers[0] != 0:
            raise InfiniteVolumeError("finite-volume pooling needs a constant plus one finite-volume power")
        points_by_channel = {}
        for bare, flow, observable, sources, times, indices in pending:
            good = {time: requests[i][2] for time, i in indices.items() if not isinstance(solutions[i], FitError)}
            if good:
                coordinates = np.asarray(requests[next(iter(indices.values()))][1], float)
                points_by_channel[bare, flow, observable] = (tuple(key.volume for key in sources),
                                                             tuple(coordinates**config.model.powers[1]), good)
        pooled, own, pooling = pool_infinite_volume(slope_configuration, points_by_channel, source.source, workspace=workspace)
    progress.message(f"assembling coupling trajectories and differentiating with {config.derivative.stencil_size}-point stencils")
    derivative_progress = Progress(config.verbosity, "Infinite-volume assembly", len(pending), "channels")
    outputs: dict[Decimal, list[InfiniteVolumeChannel]] = defaultdict(list)
    for bare, flow, observable, sources, times, indices in pending:
        fits: list[InfiniteVolumeFit] = []
        values: list[gv.GVar] = []
        unpooled: list[gv.GVar] = []
        trajectory: list[gv.GVar | None] = []
        for time in times:
            fit = solutions[indices[time]] if time in indices else None
            if fit is None or isinstance(fit, FitError):
                trajectory.append(None)
                if isinstance(fit, FitError):
                    exclusions.append(InfiniteVolumeExclusion(str(bare), flow, observable, time, str(fit)))
                continue
            if pooled is not None:
                value = pooled.get((bare, flow, observable), {}).get(time)
                if value is None:
                    trajectory.append(None)
                    exclusions.append(InfiniteVolumeExclusion(str(bare), flow, observable, time, (
                        "not pooled: flow time absent at another bare coupling of the layout"
                        if getattr(slope_configuration, "common_times", True) else
                        f"not pooled: fewer than {slope_configuration.minimum_couplings} bare couplings of the layout "
                        "reach this flow time")))
                    continue
            else:
                value = fit.evaluate(0)
            values.append(value)
            if own is not None:
                unpooled.append(own[bare, flow, observable][time])
            trajectory.append(value)
            fits.append(InfiniteVolumeFit(time, fit))
        if not fits:
            derivative_progress.advance(detail=f"{bare}/{flow}/{observable}: no valid fits")
            continue
        derivative = _derivative(config.derivative, times, trajectory, _pooled_blocks(
            pooling if pooled is not None and not getattr(slope_configuration, "common_times", True) else None,
            flow, observable, tuple(key.volume for key in sources)))
        beta_fits = []
        if config.beta_order == "before-volume":
            beta_points = []
            beta_exclusions = []
            for t in times:
                index = beta_indices.get((bare,flow,observable,t))
                fit = beta_solutions[index] if index is not None else None
                if fit is None or isinstance(fit,FitError):
                    beta_exclusions.append((t,str(fit) if fit is not None else "missing finite-volume derivative support"))
                else:
                    beta_fits.append(InfiniteVolumeFit(t,fit))
                    beta_points.append(DerivativePoint(t,fit.evaluate(0.),(t,),()))
            derivative = DerivativeResult(tuple(beta_points),tuple(beta_exclusions))
        exclusions.extend(InfiniteVolumeExclusion(str(bare), flow, observable, time, reason)
                          for time, reason in derivative.exclusions)
        outputs[bare].append(InfiniteVolumeChannel(flow, observable, tuple(item.flow_time for item in fits),
                                                   tuple(values), sources, tuple(fits), derivative, times,
                                                   tuple(unpooled), tuple(beta_fits)))
        derivative_progress.advance(detail=f"{bare}/{flow}/{observable}")
    if not outputs:
        reasons = "; ".join(sorted({item.reason for item in exclusions}))
        progress.message(f"failed: no infinite-volume channels; {len(exclusions)} exclusions")
        raise InfiniteVolumeError(f"no infinite-volume channels could be produced: {reasons or 'empty input'}", tuple(exclusions))
    progress.message(f"complete: {sum(len(channels) for channels in outputs.values())} infinite-volume channels; "
                     f"{len(exclusions)} input/target exclusions (see report)")
    return InfiniteVolumeResult(config, source,
        tuple(InfiniteVolumeTrajectory(InfiniteVolumeKey(str(bare)), tuple(channels)) for bare, channels in sorted(outputs.items())),
        tuple(exclusions), pooling)
