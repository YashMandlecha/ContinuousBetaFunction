"""Finite-ensemble processing: energy histories -> correlated gradient-flow couplings.

Sources.
- Gradient-flow coupling g²_GF(t) = 128 π² t² <E(t)> / [3 (Nc² - 1)]: Lüscher, JHEP 08 (2010)
  071, https://doi.org/10.1007/JHEP08(2010)071, arXiv:1006.4518; the finite-volume
  normalization form and the c = 0.3 convention follow Fodor, Holland, Kuti, Nogradi and
  Wong, JHEP 11 (2012) 007, https://doi.org/10.1007/JHEP11(2012)007.
- Tree-level finite-lattice normalization C(t, L): stages/tree_level (Fodor et al.,
  JHEP 09 (2014) 018, https://doi.org/10.1007/JHEP09(2014)018, Eq. (6.2)).
- Long-run (autocorrelation-aware) covariance of the aligned histories:
  stages/statistics (Bartlett/Newey–West; docs/long-run-covariance-methods.md).
- The Symanzik energy operator as the combination 5/3 E_plaquette - 2/3 E_rectangle is a
  user-declared observable combination (notebook), formed before averaging so its
  cross-covariance with the other operators is retained (invariant 6).
"""

from __future__ import annotations

from contextlib import closing

from dataclasses import dataclass
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
import pickle
import re

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from .one_loop.oln import FiniteVolumeOneLoopNormalization, lattice_threads
from ..execution import ordered_map
from ..setup import (
    DatasetConfiguration,
    DatasetEntry,
    EnsembleKey,
    ProcessingConfiguration,
)
from .statistics.core import LongRunCovarianceMethod, correlated_values_from_factor
from .tree_level.core import CorrectionMethod, RawCoupling
from ..theory.coupling_schemes import ENERGY_DENSITY, CouplingScheme, EnergyDensityCoupling, coupling_scheme
from ..theory.systems import LatticeGaugeTheory, Theory, TheoryError, parse_extents
from .statistics import (
    AutocorrelationResolutionStatus,
    LongRunCovarianceEvidence,
    StatisticsError,
    UnresolvedAutocorrelation,
)
from .tree_level import (
    CorrectionEvidence,
    CorrectionRequest,
    TreeLevelCorrectionError,
)


class ProcessingError(ValueError):
    """Raised when selected measurement data violate the processing contract."""


_DATA_FILE = re.compile(
    r"^(?P<coupling>[^_]+)_"
    r"(?P<volume>l\d+l\d+l\d+t\d+)_"
    r"(?P<mass>[^_]+)_"
    r"(?P<flow>[^_]+)\.bin$"
)


@dataclass(frozen=True)
class ProcessedChannel:
    flow: str
    observable: str
    flow_times: tuple[float, ...]
    coupling: tuple[object, ...]
    beta: tuple[object, ...]
    statistics: LongRunCovarianceEvidence
    correction: CorrectionEvidence
    #: The coupling scheme of a lattice-gauge-theory channel (theory/coupling_schemes.py); None when another
    #: theory forms the coupling itself (Theory.coupling).
    scheme: CouplingScheme | None = ENERGY_DENSITY


@dataclass(frozen=True)
class ProcessedEnsemble:
    key: EnsembleKey
    channels: tuple[ProcessedChannel, ...]


@dataclass(frozen=True)
class ExcludedDatasetEntry:
    path: Path
    reason: str


@dataclass(frozen=True)
class DatasetInventory:
    """Selection snapshot used for this processing run."""

    entries: tuple[DatasetEntry, ...]
    missing: tuple[DatasetEntry, ...]
    ignored: tuple[Path, ...]
    expected_count: int | None


@dataclass(frozen=True)
class ProcessingResult:
    ensembles: tuple[ProcessedEnsemble, ...]
    exclusions: tuple[ExcludedDatasetEntry, ...]
    inventory: DatasetInventory | None = None
    configuration: ProcessingConfiguration | None = None
    history_evidence: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()
    input_exclusions: tuple[tuple[str, str], ...] = ()
    theory: Theory | None = None

    def report(self) -> str:
        """Summarize selection, per-ensemble evidence, and rejection reasons."""
        lines: list[str] = [str(self)]
        lines.extend(self.history_evidence)
        if self.configuration is not None:
            lines.extend(("", self.configuration.report().replace(
                "configuration (not a completed-run report)", "run configuration",
            )))
        if self.inventory is not None:
            inventory = self.inventory
            expected = (
                str(inventory.expected_count)
                if inventory.expected_count is not None else "not declared"
            )
            lines.extend((
                f"expected ensemble files: {expected}",
                f"selected ensemble files: {len(inventory.entries)}",
                f"missing ensemble files: {len(inventory.missing)}",
                f"files outside selection: {len(inventory.ignored)}",
            ))
        lines.extend((
            "",
            f"{'coupling':>8} {'volume':>18} {'mass':>8} {'flow':>10} "
            f"{'Ncfg':>6} {'lag':>5} {'batch':>6} {'variance change':>16} "
            f"{'autocorrelation':>18}",
        ))
        for ensemble in sorted(self.ensembles, key=lambda item: item.key.identity):
            if not ensemble.channels:
                continue
            channel = ensemble.channels[0]
            evidence = channel.statistics
            change = evidence.maximum_relative_variance_change
            change_text = "not assessed" if change is None else f"{change:.1%}"
            lag = "—" if evidence.maximum_lag is None else str(evidence.maximum_lag)
            batch = "—" if evidence.batch_size is None else str(evidence.batch_size)
            coupling, volume, mass = ensemble.key.identity
            lines.append(
                f"{coupling:8.2f} {volume:>18} {mass:8g} {channel.flow:>10} "
                f"{evidence.configuration_count:6d} {lag:>5} {batch:>6} "
                f"{change_text:>16} {evidence.autocorrelation.status.value:>18}"
            )
            lines.extend(f"  {message}" for message in evidence.autocorrelation.diagnostics)
        if self.inventory is not None and self.inventory.missing:
            lines.extend(("", "Missing ensemble files:"))
            lines.extend(f"  {entry.path.name}" for entry in self.inventory.missing)
        if self.exclusions:
            lines.extend(("", "Rejected ensemble files:"))
            lines.extend(
                f"  {entry.path.name}: {entry.reason}" for entry in self.exclusions
            )
        return "\n".join(lines)

    @property
    def ensemble_count(self) -> int: return len(self.ensembles)

    @property
    def measurement_channels(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    f"{channel.flow}/{channel.observable}"
                    for ensemble in self.ensembles
                    for channel in ensemble.channels
                }
            )
        )

    @property
    def flow_time_point_count(self) -> int:
        return sum(
            len(channel.flow_times)
            for ensemble in self.ensembles
            for channel in ensemble.channels
        )

    @property
    def covariance_projection_count(self) -> int:
        return sum(
            ensemble.channels[0].statistics.covariance.applied
            for ensemble in self.ensembles
            if ensemble.channels
        )

    @property
    def maximum_relative_covariance_adjustment(self) -> float:
        adjustments = (
            ensemble.channels[0].statistics.covariance.relative_frobenius_adjustment
            for ensemble in self.ensembles
            if ensemble.channels
        )
        return max(adjustments, default=0.0)

    @property
    def unresolved_autocorrelation_count(self) -> int:
        return sum(
            ensemble.channels[0].statistics.autocorrelation.status
            is AutocorrelationResolutionStatus.Unresolved
            for ensemble in self.ensembles
            if ensemble.channels
        )

    @property
    def statistical_methods(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    f"{channel.statistics.estimator} "
                    f"[source: {channel.statistics.source or 'unavailable'}]"
                    for ensemble in self.ensembles
                    for channel in ensemble.channels
                }
            )
        )

    @property
    def correction_methods(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    channel.correction.report_description
                    for ensemble in self.ensembles
                    for channel in ensemble.channels
                }
            )
        )

    def _statistical_report_lines(self) -> tuple[str, ...]:
        methods = sorted(
            {
                (
                    channel.statistics.estimator,
                    channel.statistics.source or "unavailable",
                )
                for ensemble in self.ensembles
                for channel in ensemble.channels
            }
        )
        if not methods:
            return ("statistics: none",)
        lines = ["statistics:"]
        for method, source in methods:
            lines.extend((f"  {method}", f"    source: {source}"))
        return tuple(lines)

    def _correction_report_lines(self) -> tuple[str, ...]:
        corrections = {
            channel.correction.report_description: channel.correction
            for ensemble in self.ensembles
            for channel in ensemble.channels
        }
        if not corrections:
            return ("corrections: none",)
        lines = ["corrections:"]
        for description in sorted(corrections):
            evidence = corrections[description]
            lines.extend((f"  {evidence.method}", f"    source: {evidence.source}"))
            if evidence.flow_action is not None:
                lines.append(f"    flow: {evidence.flow_action}")
            if evidence.gauge_action is not None:
                lines.append(f"    gauge action: {evidence.gauge_action}")
            if evidence.energy_density_operator is not None:
                lines.append(f"    energy: {evidence.energy_density_operator}")
            if evidence.validity_domain is not None:
                lines.append(f"    domain: {evidence.validity_domain}")
            if evidence.numerical_tolerance is not None:
                lines.append(
                    "    numerical tolerance: "
                    f"{evidence.numerical_tolerance:.3g}"
                )
            if evidence.implementation_notes:
                lines.append("    implementation:")
                lines.extend(
                    f"      - {note}"
                    for note in evidence.implementation_notes
                )
        return tuple(lines)

    def __str__(self) -> str:
        channels = ", ".join(self.measurement_channels) or "none"
        covariance_estimate_count = sum(
            bool(ensemble.channels)
            for ensemble in self.ensembles
        )
        lines = [
                "Processing result",
                f"processed ensembles: {self.ensemble_count}",
                f"excluded ensembles: {len(self.exclusions)}",
                f"measurement channels: {channels}",
                f"processed flow-time points: {self.flow_time_point_count}",
        ]
        lines.extend(self._statistical_report_lines())
        lines.extend(self._correction_report_lines())
        lines.extend(
            (
                "covariance projections: "
                f"{self.covariance_projection_count}/"
                f"{covariance_estimate_count} estimates",
                "maximum relative covariance adjustment: "
                f"{self.maximum_relative_covariance_adjustment:.3g}",
            )
        )
        if self.unresolved_autocorrelation_count:
            lines.append(
                "unresolved autocorrelation estimates: "
                f"{self.unresolved_autocorrelation_count}/"
                f"{covariance_estimate_count}"
            )
        return "\n".join(lines)


def _catalog(configuration: DatasetConfiguration, theory: Theory | None = None) -> DatasetInventory:
    """Selected data files. A theory other than a lattice gauge theory names its own files."""
    pattern = _DATA_FILE if theory is None else theory.data_file_pattern

    def file_name(key: EnsembleKey, flow: str) -> str:
        if theory is None:
            return f"{key.coupling}_{key.volume}_{key.mass}_{flow}.bin"
        return theory.data_file_name(key.coupling, key.volume, flow)

    if not configuration.path.is_dir():
        raise ProcessingError(f"dataset path does not exist: {configuration.path}")

    expected: dict[tuple[Decimal, str, Decimal, str], DatasetEntry] = {}
    for key in configuration.ensembles or ():
        for flow in configuration.flows:
            entry = DatasetEntry(
                key=key, flow=flow,
                path=configuration.path / file_name(key, flow),
            )
            if configuration.predicate(entry):
                expected[(*key.identity, flow)] = entry
    entries: list[DatasetEntry] = []
    ignored: list[Path] = []
    present: set[tuple[Decimal, str, Decimal, str]] = set()
    for path in sorted(configuration.path.glob("*.bin"), key=lambda item: item.name):
        match = pattern.fullmatch(path.name)
        if match is None:
            ignored.append(path)
            continue
        entry = DatasetEntry(
            key=EnsembleKey(
                coupling=match.group("coupling"),
                volume=match.group("volume"),
                mass=match.groupdict().get("mass") or "0",
            ),
            flow=match.group("flow"),
            path=path,
        )
        try:
            identity = (*entry.key.identity, entry.flow)
        except ConfigurationError:
            ignored.append(path)
            continue
        if (
            entry.flow not in configuration.flows
            or (configuration.ensembles is not None and identity not in expected)
            or not configuration.predicate(entry)
        ):
            ignored.append(path)
            continue
        if identity in present:
            raise ProcessingError(f"duplicate ensemble identity in {path.name}")
        present.add(identity)
        entries.append(entry)
    return DatasetInventory(
        entries=tuple(entries),
        missing=tuple(expected[key] for key in sorted(expected.keys() - present)),
        ignored=tuple(ignored),
        expected_count=len(expected) if configuration.ensembles is not None else None,
    )


def _differentiate(values: np.ndarray, flow_times: np.ndarray) -> np.ndarray:
    if len(flow_times) < 5:
        raise ProcessingError("at least five flow times are required for the beta function")
    beta_values = []
    for center in range(2, len(flow_times) - 2):
        local_times = flow_times[center - 2 : center + 3]
        offsets = local_times - flow_times[center]
        system = np.vstack([offsets**power for power in range(5)])
        target = np.zeros(5)
        target[1] = 1.0
        weights = np.linalg.solve(system, target)
        derivative = sum(
            weight * value for weight, value in zip(weights, values[center - 2 : center + 3],)
        )
        beta_values.append(-flow_times[center] * derivative)
    return np.asarray(beta_values, dtype=object)


def _load_trusted_pickle(path: Path) -> dict:
    try:
        with path.open("rb") as stream: value = pickle.load(stream)
    except (OSError, pickle.PickleError, EOFError) as error:
        raise ProcessingError(f"could not load trusted dataset entry {path.name}") from error
    if not isinstance(value, dict):
        raise ProcessingError(f"{path.name} does not contain a measurement mapping")
    return value


def _selected_histories(
    raw_data: dict,
    observable: str,
    flow_times: np.ndarray,
    selected_indices: np.ndarray,
) -> np.ndarray:
    name = "E" + observable
    if name not in raw_data:
        raise ProcessingError(f"measurement data do not contain {name}")
    histories = raw_data[name]
    if len(histories) != len(flow_times):
        raise ProcessingError(f"{name} history count does not match the flow-time grid")
    selected = [histories[int(index)] for index in selected_indices]
    configuration_counts = {len(history) for history in selected}
    if len(configuration_counts) != 1:
        raise ProcessingError(f"{name} histories have inconsistent configuration counts")
    return np.asarray(selected, dtype=float).T


@dataclass(frozen=True)
class _EntryTask:
    entry: DatasetEntry
    times: tuple[float, float]
    observables: tuple[str, ...]
    combine: tuple[tuple[str, tuple[tuple[str, float], ...]], ...]
    correction: CorrectionMethod | FiniteVolumeOneLoopNormalization
    statistics: LongRunCovarianceMethod
    nc: int | None
    gauge_action: str | None
    nf: int | None = None
    theory: Theory | None = None       # set for theories other than lattice gauge theories

    def _observable_histories(self, observable: str) -> tuple[str, ...]:
        if self.theory is None:
            return coupling_scheme(observable).histories(observable)
        return tuple(self.theory.histories[observable])

    @property
    def history_names(self) -> tuple[str, ...]:
        """Raw histories read from the file, in the order of the joint covariance; a history shared by several
        observables (e.g. 'static' and 'staticmu') is read once."""
        return tuple(dict.fromkeys(name for observable in self.observables
                                   for name in self._observable_histories(observable)))

    def history_rows(self) -> tuple[tuple[int, ...], ...]:
        """Rows of each observable's histories in the joint estimate, in observable order."""
        index = {name: row for row, name in enumerate(self.history_names)}
        return tuple(tuple(index[name] for name in self._observable_histories(observable))
                     for observable in self.observables)


@dataclass(frozen=True)
class _NumericalEnsemble:
    task: _EntryTask
    times: np.ndarray
    means: np.ndarray
    factor: np.ndarray | None
    covariance: np.ndarray | None
    normalizations: tuple[np.ndarray | None, ...]     # None for a channel whose scheme forms its own coupling
    corrections: tuple[CorrectionEvidence, ...]
    statistics: LongRunCovarianceEvidence


@dataclass(frozen=True)
class _EntryFailure:
    reason: str
    unresolved: bool = False


def _entry_task(entry: DatasetEntry, configuration: ProcessingConfiguration, nc: int | None, gauge_action: str | None,
                nf: int | None = None, theory: Theory | None = None) -> _EntryTask:
    # Catalog predicates and read-only MappingProxyType objects stay in the parent.
    return _EntryTask(entry, configuration.dataset.times, configuration.dataset.observables,
                      tuple((target, tuple(weights.items())) for target, weights in configuration.dataset.combine.items()),
                      configuration.correction.method, configuration.averaging.method, nc, gauge_action, nf, theory)


def _read_entry_histories(task: _EntryTask, *, metadata=False):
    raw_data = _load_trusted_pickle(task.entry.path)
    if "flow_times" not in raw_data:
        raise ProcessingError("measurement data do not contain flow_times")
    flow_times = np.asarray(raw_data["flow_times"], dtype=float)
    if flow_times.ndim != 1 or not np.all(np.isfinite(flow_times)):
        raise ProcessingError("flow times must be a finite one-dimensional grid")
    if np.any(np.diff(flow_times) <= 0.0):
        raise ProcessingError("flow times must be strictly increasing")

    minimum, maximum = task.times
    selected_indices = np.flatnonzero(
        (flow_times >= minimum) & (flow_times <= maximum)
    )
    selected_times = flow_times[selected_indices]
    if len(selected_times) < 5:
        raise ProcessingError("the configured flow-time window must contain at least five points")

    histories = {
        observable: _selected_histories(
            raw_data,
            observable,
            flow_times,
            selected_indices,
        ) for observable in task.history_names
    }

    # combine histories according to the configuration's combine rules;
    # for example, applied if one wants to calculate Symanzik observable
    # from available values of plaquette and rectangle operators
    for target, sources in task.combine:
        combined = np.zeros_like(next(iter(histories.values())))
        for source, weight in sources:
            combined = combined + weight * histories[source]
        histories[target] = combined

    # this is where all of the real numerical work for processing MC data
    joint_histories = np.concatenate( # concatenate samples along value axis
        [histories[observable] for observable in task.history_names],
        axis=1,
    )
    if metadata:
        return selected_times, joint_histories, dict(configuration_ids=raw_data.get("configuration_ids"),
                                                    metadata=raw_data.get("metadata",{}))
    return selected_times, joint_histories


def _entry_normalizations(task: _EntryTask, selected_times):
    normalizations: list[np.ndarray | None] = []
    corrections: list[CorrectionEvidence] = []
    for observable in task.observables:
        scheme = coupling_scheme(observable)
        if not isinstance(scheme, EnergyDensityCoupling):
            # The scheme forms its coupling from its own histories in the parent (_assemble_entry).
            normalizations.append(None)
            corrections.append(scheme.evidence(volume=task.entry.key.volume, flow_action=task.entry.flow,
                                               gauge_action=task.gauge_action))
            continue
        try:
            correction = task.correction.estimate(CorrectionRequest(
                flow_times=tuple(float(time) for time in selected_times), volume=task.entry.key.volume,
                flow_action=task.entry.flow, gauge_action=task.gauge_action, energy_density_operator=observable,
            ))
        except TreeLevelCorrectionError as error:
            raise ProcessingError(str(error)) from error
        normalizations.append(128.0 * np.pi**2 / (3.0 * (task.nc**2 - 1.0)) * selected_times**2 / (1.0 + correction.delta))
        corrections.append(correction.evidence)
    return tuple(normalizations), tuple(corrections)


def _estimate_entry(task: _EntryTask) -> _NumericalEnsemble:
    selected_times, joint_histories = _read_entry_histories(task)
    numeric_estimate = getattr(task.statistics, "estimate_numeric", None)
    if numeric_estimate is not None:
        estimate = numeric_estimate(joint_histories)
        means, factor, covariance = estimate.means, estimate.factor, None
    else:
        # Compatibility for external estimators: preserve the entire joint
        # covariance of this independent ensemble, never individual marginals.
        estimate = task.statistics.estimate(joint_histories)
        means, factor, covariance = gv.mean(estimate.values), None, gv.evalcov(estimate.values)
    if isinstance(task.correction, FiniteVolumeOneLoopNormalization):
        # All one-loop coefficients are evaluated in the parent. This keeps
        # shared theory inputs in one GVar store across independent entries.
        normalizations, corrections = (), ()
    elif task.theory is not None:
        # The theory forms its own coupling from the correlated means in the parent.
        normalizations = ()
        corrections = tuple(task.correction.estimate(CorrectionRequest(
            flow_times=tuple(float(time) for time in selected_times), volume=task.entry.key.volume,
            flow_action=task.entry.flow, gauge_action="", energy_density_operator=observable,
        )).evidence for observable in task.observables)
    else:
        normalizations, corrections = _entry_normalizations(task, selected_times)
    return _NumericalEnsemble(task, selected_times, means, factor, covariance,
                              tuple(normalizations), tuple(corrections), estimate.evidence)


def _entry_worker(task: _EntryTask) -> _NumericalEnsemble | _EntryFailure:
    try:
        return _estimate_entry(task)
    except UnresolvedAutocorrelation as error:
        return _EntryFailure(str(error), unresolved=True)
    except (ProcessingError, StatisticsError) as error:
        return _EntryFailure(str(error))


def _assemble_entry(result: _NumericalEnsemble, coefficient_cache=None) -> ProcessedEnsemble:
    # This is the only creation of the authoritative ensemble gvars, in the
    # parent. All operators and times share one joint covariance/factor.
    energy = (correlated_values_from_factor(result.means, result.factor) if result.factor is not None
              else np.asarray(gv.gvar(result.means, result.covariance, fast=True), dtype=object))
    task = result.task
    energy = energy.reshape(len(task.history_names), len(result.times))
    channels: list[ProcessedChannel] = []
    if task.theory is not None:
        means = dict(zip(task.history_names, energy, strict=True))
        # A theory's own correction method is applied inside its coupling; RawCoupling leaves the call unchanged.
        extra = () if isinstance(task.correction, RawCoupling) else (task.correction,)
        normalized = [(task.theory.coupling(observable, means, result.times, *extra), correction)
                      for observable, correction in zip(task.observables, result.corrections, strict=True)]
        schemes: tuple[CouplingScheme | None, ...] = (None,) * len(task.observables)
    else:
        schemes = tuple(coupling_scheme(observable) for observable in task.observables)
        rows = task.history_rows()
        normalized = [None] * len(task.observables)
        gauge = [index for index, scheme in enumerate(schemes) if isinstance(scheme, EnergyDensityCoupling)]
        if gauge:
            # Energy-density channels: one history each, normalized as before.
            energy_rows = energy[[rows[index][0] for index in gauge]]
            if isinstance(task.correction, FiniteVolumeOneLoopNormalization):
                items = task.correction.normalize_channels(
                    energy_rows, result.times, task.entry, tuple(task.observables[index] for index in gauge),
                    nc=task.nc, nf=task.nf, gauge_action=task.gauge_action, combine=task.combine,
                    cache=coefficient_cache,
                )
            else:
                items = zip(energy_rows*np.asarray([result.normalizations[index] for index in gauge]),
                            [result.corrections[index] for index in gauge], strict=True)
            for index, item in zip(gauge, items, strict=True):
                normalized[index] = item
        extents = parse_extents(task.entry.key.volume, 4)
        for index, (observable, scheme) in enumerate(zip(task.observables, schemes, strict=True)):
            if isinstance(scheme, EnergyDensityCoupling):
                continue
            # Other schemes form their coupling from their own rows of the same joint estimate.
            means = dict(zip(scheme.histories(observable), energy[list(rows[index])], strict=True))
            evidence = scheme.evidence(volume=task.entry.key.volume, flow_action=task.entry.flow,
                                       gauge_action=task.gauge_action)
            channel = getattr(scheme, "channel", None)
            if channel is not None:
                # Channels at the heat-trace scale (coupling_schemes) keep the grid times they can read.
                try:
                    times, coupling = channel(means, result.times, extents=extents, nc=task.nc)
                except ConfigurationError as error:
                    raise ProcessingError(f"{observable}: {error}") from error
                normalized[index] = (coupling, evidence, np.asarray(times, dtype=float))
            else:
                coupling = scheme.coupling(means, result.times, extents=extents, nc=task.nc)
                normalized[index] = (coupling, evidence)
    for observable, scheme, item in zip(task.observables, schemes, normalized, strict=True):
        coupling, correction = item[:2]
        times = item[2] if len(item) > 2 else result.times
        if len(times) < 5:
            raise ProcessingError(f"{observable}: fewer than five flow times remain at the heat-trace scale")
        channels.append(ProcessedChannel(
            result.task.entry.flow, observable, tuple(float(t) for t in times[2:-2]),
            tuple(coupling[2:-2]), tuple(_differentiate(coupling, times)), result.statistics, correction,
            scheme,
        ))
    return ProcessedEnsemble(result.task.entry.key, tuple(channels))


def _process_entry(entry: DatasetEntry, configuration: ProcessingConfiguration, nc: int, gauge_action: str) -> ProcessedEnsemble:
    return _assemble_entry(_estimate_entry(_entry_task(entry, configuration, nc, gauge_action)))


def process_dataset(
    configuration: ProcessingConfiguration,
    *,
    nc: int | None = None,
    gauge_action: str | None = None,
    nf: int | None = None,
    fermion_action: str = "HISQ",
    theory: Theory | None = None,
) -> ProcessingResult:
    """Process the selected files. Lattice gauge theories pass nc and gauge_action (and nf);
    any other theory passes itself and supplies file naming, histories and the coupling."""
    from ..theory.systems import LatticeGaugeTheory
    resolved_theory = theory if theory is not None else LatticeGaugeTheory(
        nc=nc, nf=nf, gauge_action=gauge_action, fermion_action=fermion_action
    ) if nc is not None and nf is not None and gauge_action is not None else None
    if configuration.production:
        raise ConfigurationError("resolve production processing through RunningCoupling.process")
    method = configuration.correction.method
    if isinstance(theory, LatticeGaugeTheory):
        nc, gauge_action, nf, fermion_action, theory = theory.nc, theory.gauge_action, theory.nf, theory.fermion_action, None
    if theory is None:
        if nc is None or gauge_action is None:
            raise ConfigurationError("processing a lattice gauge theory requires nc and gauge_action")
    else:
        theory.require("process")
        if not isinstance(method, (RawCoupling, *theory.corrections)):
            raise TheoryError(f"{method} is a gauge-theory normalization; use RawCoupling() for the {theory.label}"
                              + (f" or one of its corrections ({', '.join(c.__name__ for c in theory.corrections)})"
                                 if theory.corrections else ""))
        unknown = [o for o in configuration.dataset.observables if o not in theory.histories]
        if unknown:
            raise TheoryError(f"observables {unknown} are not defined for the {theory.label}; "
                              f"available: {sorted(theory.histories)}")
        flows = [f for f in configuration.dataset.flows if f not in theory.flows]
        if flows:
            raise TheoryError(f"flows {flows} are not defined for the {theory.label}; available: {list(theory.flows)}")
        if configuration.dataset.combine:
            raise TheoryError(f"observable combinations are not defined for the {theory.label}")
    if theory is None:
        schemed = [o for o in configuration.dataset.observables
                   if not isinstance(coupling_scheme(o), EnergyDensityCoupling)]
        combined = {o for target, sources in configuration.dataset.combine.items() for o in (target, *sources)}
        if combined & set(schemed):
            raise ConfigurationError(f"observable combinations are energy-density operators; {sorted(combined & set(schemed))} "
                                     "belong to another coupling scheme")
    if isinstance(method, FiniteVolumeOneLoopNormalization):
        if fermion_action.casefold() != "hisq":
            raise ConfigurationError(f"one-loop normalization requires HISQ, received {fermion_action!r}")
        method.gauge_coefficient(gauge_action)
        method.sea_for_theory(nc, nf)
    inventory = _catalog(configuration.dataset, theory)
    entries = inventory.entries
    if not entries:
        raise ProcessingError("dataset selection contains no ensemble files")
    if configuration.verbosity >= 1:
        print(
            f"Processing {len(entries)} selected ensemble(s)",
            flush=True,
        )

    ensembles = []
    exclusions = []
    coefficient_cache = {}
    def tasks() -> list[_EntryTask]:
        return [_entry_task(entry, configuration, nc, gauge_action, nf, theory) for entry in entries]

    def queued_tasks() -> Iterator[_EntryTask]:
        for index, task in enumerate(tasks(), start=1):
            if configuration.verbosity >= 1:
                action = "working on" if configuration.workers == 1 else "queued"
                print(f"[{index}/{len(entries)}] {action} coupling={task.entry.key.coupling}, "
                      f"volume={task.entry.key.volume}, mass={task.entry.key.mass}, flow={task.entry.flow}", flush=True)
            yield task
    collected = 0

    def waiting() -> None:
        print(f"[Processing] {collected}/{len(entries)} results collected; waiting for the next worker", flush=True)

    outcomes = ordered_map(_entry_worker, queued_tasks(), workers=min(len(entries), configuration.workers),
                           on_wait=waiting if configuration.verbosity else None)
    with closing(outcomes):
        for index, (entry, outcome) in enumerate(zip(entries, outcomes), start=1):
            collected = index
            progress = f"[{index}/{len(entries)}]"
            if isinstance(outcome, _EntryFailure):
                if outcome.unresolved:
                    raise UnresolvedAutocorrelation(outcome.reason)
                exclusions.append(ExcludedDatasetEntry(entry.path, outcome.reason))
                if configuration.verbosity >= 1:
                    print(f"{progress} excluded: {outcome.reason}", flush=True)
            else:
                # The one-loop calculation shares the configured workers as threads.
                with lattice_threads(configuration.workers):
                    ensembles.append(_assemble_entry(outcome, coefficient_cache))
                if configuration.verbosity >= 1:
                    print(f"{progress} completed", flush=True)
    if not ensembles:
        reasons = "; ".join(exclusion.reason for exclusion in exclusions)
        raise ProcessingError(f"no selected ensemble could be processed: {reasons}")
    result = ProcessingResult(
        ensembles=tuple(ensembles),
        exclusions=tuple(exclusions),
        inventory=inventory,
        configuration=configuration,
        theory=resolved_theory,
    )
    if configuration.verbosity >= 1:
        print(
            f"Processing complete: {len(ensembles)} processed, "
            f"{len(exclusions)} excluded",
            flush=True,
        )
    return result
