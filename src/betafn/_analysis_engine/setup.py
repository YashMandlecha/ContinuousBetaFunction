from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from types import MappingProxyType

import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from .stages.one_loop.oln import FiniteVolumeOneLoopNormalization
from .execution import validate_workers
from .stages.statistics import LongRunCovarianceMethod
from .stages.tree_level import (
    CorrectionMethod,
    FiniteLatticeTreeLevelNormalization,
    FiniteVolumeNormalization,
    RawCoupling,
)


class Correction(Enum):
    """Finite-lattice correction policies supported by processing."""

    FiniteVolume = "finite-volume"
    FiniteVolumeTreeLevel = "finite-volume-tree-level"
    FiniteVolumeOneLoop = "finite-volume-one-loop"


@dataclass(frozen=True)
class CorrectionConfiguration:
    correction: Correction | CorrectionMethod | FiniteVolumeOneLoopNormalization

    def __post_init__(self) -> None:
        if not isinstance(self.correction, (Correction, CorrectionMethod, FiniteVolumeOneLoopNormalization)):
            raise ConfigurationError("correction must be a Correction value or correction method")

    @property
    def method(self) -> CorrectionMethod | FiniteVolumeOneLoopNormalization:
        if self.correction is Correction.FiniteVolume:
            return FiniteVolumeNormalization()
        if self.correction is Correction.FiniteVolumeTreeLevel:
            return FiniteLatticeTreeLevelNormalization()
        if self.correction is Correction.FiniteVolumeOneLoop:
            return FiniteVolumeOneLoopNormalization()
        return self.correction


@dataclass(frozen=True)
class StatisticsConfiguration:
    method: LongRunCovarianceMethod

    def __post_init__(self) -> None:
        if not isinstance(self.method, LongRunCovarianceMethod):
            raise ConfigurationError("statistics method must be a supported long-run covariance method")


@dataclass(frozen=True)
class EnsembleKey:
    coupling: str
    volume: str
    mass: str = "0"      # theories without a mass parameter keep the default

    @property
    def identity(self) -> tuple[Decimal, str, Decimal]:
        """Numeric identity, independent of filename decimal formatting."""
        try:
            coupling = Decimal(self.coupling.replace("p", "."))
            mass = Decimal(self.mass.replace("p", "."))
        except InvalidOperation as error:
            raise ConfigurationError("ensemble coupling and mass must be numeric") from error
        if not coupling.is_finite() or not mass.is_finite():
            raise ConfigurationError("ensemble coupling and mass must be finite")
        return coupling, self.volume, mass


@dataclass(frozen=True)
class DatasetEntry:
    key: EnsembleKey
    flow: str
    path: Path


DatasetPredicate = Callable[[DatasetEntry], bool]


def _select_every_entry(_entry: DatasetEntry) -> bool:
    return True


@dataclass(frozen=True)
class DatasetConfiguration:
    path: Path | str
    flows: tuple[str, ...]
    observables: tuple[str, ...]
    times: tuple[float, float]
    predicate: DatasetPredicate = _select_every_entry
    combine: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    ensembles: tuple[EnsembleKey, ...] | None = None

    def __post_init__(self) -> None:
        path = Path(self.path)
        if not self.flows or len(set(self.flows)) != len(self.flows):
            raise ConfigurationError("flows must contain unique values")
        if not self.observables or len(set(self.observables)) != len(self.observables):
            raise ConfigurationError("observables must contain unique values")
        if len(self.times) != 2:
            raise ConfigurationError("times must contain a minimum and maximum")
        minimum, maximum = self.times
        if not np.isfinite(minimum) or not np.isfinite(maximum) or minimum >= maximum:
            raise ConfigurationError("times must satisfy finite minimum < maximum")
        if not callable(self.predicate):
            raise ConfigurationError("predicate must be callable")
        if self.ensembles is not None:
            ensembles = tuple(self.ensembles)
            if any(not isinstance(key, EnsembleKey) for key in ensembles):
                raise ConfigurationError("ensembles must contain EnsembleKey values")
            if len({key.identity for key in ensembles}) != len(ensembles):
                raise ConfigurationError("ensembles must contain unique identities")
            object.__setattr__(self, "ensembles", ensembles)

        normalized_combine: dict[str, Mapping[str, float]] = {}
        for target, sources in self.combine.items():
            if target not in self.observables or not sources:
                raise ConfigurationError("combined observables must name a configured target and at least one source")
            if any(source not in self.observables for source in sources):
                raise ConfigurationError("combined-observable sources must be configured")
            if any(not np.isfinite(weight) for weight in sources.values()):
                raise ConfigurationError("combined-observable weights must be finite")
            normalized_combine[target] = MappingProxyType(dict(sources))

        object.__setattr__(self, "path", path)
        object.__setattr__(self, "flows", tuple(self.flows))
        object.__setattr__(self, "observables", tuple(self.observables))
        object.__setattr__(self, "times", (float(minimum), float(maximum)))
        object.__setattr__(self, "combine", MappingProxyType(normalized_combine))


@dataclass(frozen=True)
class ProcessingConfiguration:
    dataset: DatasetConfiguration | str | Path
    correction: CorrectionConfiguration | None = None
    averaging: StatisticsConfiguration | None = None
    verbosity: int = 0
    workers: int = 1
    checkpoint_path: str | Path | None = None
    load_checkpoint: bool = False
    save_checkpoint: bool = False
    production: bool | str = False
    _production_origin: str | None = None

    def __post_init__(self) -> None:
        from .stages.production import validate_production_selector
        validate_production_selector(self.production)
        if not self.production and (not isinstance(self.dataset, DatasetConfiguration)
                or not isinstance(self.correction, CorrectionConfiguration)
                or not isinstance(self.averaging, StatisticsConfiguration)):
            raise ConfigurationError("processing requires dataset, correction and averaging configurations")
        validate_workers(self.workers)
        if not isinstance(self.load_checkpoint, bool) or not isinstance(self.save_checkpoint, bool):
            raise ConfigurationError("checkpoint flags must be bool")
        if (self.load_checkpoint or self.save_checkpoint) and self.checkpoint_path is None:
            raise ConfigurationError("checkpoint_path is required when loading or saving")
        if isinstance(self.verbosity, bool) or not isinstance(self.verbosity, int):
            raise ConfigurationError("verbosity must be an integer")
        if self.verbosity < 0:
            raise ConfigurationError("verbosity must be non-negative")

    def report(self) -> str:
        """Describe requested processing, independently of whether it has run."""
        return "\n".join((
            "Processing configuration (not a completed-run report)",
            f"dataset: {self.dataset.path}",
            f"flows: {', '.join(self.dataset.flows)}; operators: {', '.join(self.dataset.observables)}",
            f"flow-time window: {self.dataset.times}; verbosity: {self.verbosity}",
            f"workers: {self.workers}; independent ensembles distributed; joint channel covariance retained",
            f"normalization: {self.correction.method}",
            f"statistics: {self.averaging.method}",
            f"observable combinations: { {key: dict(value) for key, value in self.dataset.combine.items()} }",
        ))
