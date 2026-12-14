"""Validated in-memory energy histories; file formats are separate adapters."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from betafn._analysis_engine.setup import EnsembleKey
from betafn._analysis_engine.stages.statistics.replicas import ReplicaLayout
from betafn._analysis_engine.stages.tree_level import LatticeGeometry


@dataclass(frozen=True, eq=False)
class FlowHistory:
    """One flow/operator/step-size channel in dimensionless lattice units.

    Energy has axes (configuration, flow_time); it has no t², coupling, or
    finite-volume normalization. Input arrays are copied into immutable bytes
    so later caller mutations cannot change an analysis input.
    """

    key: EnsembleKey
    flow: str
    observable: str
    step_size: float
    layout: ReplicaLayout
    flow_times: tuple[float, ...]
    energy: np.ndarray = field(repr=False)
    sea_masses: tuple[float, ...] = ()
    provenance: tuple[str, ...] = ()
    exclusions: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if not isinstance(self.key, EnsembleKey) or not isinstance(self.layout, ReplicaLayout):
            raise ConfigurationError("FlowHistory requires an EnsembleKey and ReplicaLayout")
        self.key.identity
        LatticeGeometry.parse_four_dimensional(self.key.volume)      # FlowHistory holds gauge-theory energies
        if self.flow not in ("wilson", "symanzik") or self.observable not in ("p", "s", "c"):
            raise ConfigurationError("unsupported flow action or energy-density operator")
        if not np.isfinite(self.step_size) or self.step_size <= 0:
            raise ConfigurationError("integration step size must be positive and finite")
        times = np.asarray(self.flow_times, dtype=float)
        energy = np.asarray(self.energy, dtype=float)
        if (times.ndim != 1 or len(times) < 5 or not np.isfinite(times).all()
                or np.any(times < 0) or np.any(np.diff(times) <= 0)):
            raise ConfigurationError("flow times must contain at least five finite increasing nonnegative points")
        if energy.shape != (self.layout.configuration_count, len(times)) or not np.isfinite(energy).all():
            raise ConfigurationError("energy must be finite with shape (layout configurations, flow times)")
        masses = tuple(float(m) for m in self.sea_masses)
        if any(not np.isfinite(m) or m < 0 for m in masses):
            raise ConfigurationError("sea masses must be finite and nonnegative")
        immutable = np.frombuffer(energy.astype('<f8').tobytes(), dtype='<f8').reshape(energy.shape)
        object.__setattr__(self, "energy", immutable)
        object.__setattr__(self, "flow_times", tuple(float(t) for t in times))
        object.__setattr__(self, "sea_masses", masses)
        object.__setattr__(self, "provenance", tuple(self.provenance))
        object.__setattr__(self, "exclusions", tuple(tuple(x) for x in self.exclusions))

    @property
    def channel(self):
        return self.flow, self.observable, self.step_size


def aligned_histories(histories):
    """Validate channels before any operation that claims joint covariance."""
    histories = tuple(histories)
    if not histories or any(not isinstance(h, FlowHistory) for h in histories):
        raise ConfigurationError("pass a nonempty sequence of FlowHistory values")
    first = histories[0]
    if any(h.key.identity != first.key.identity or h.layout != first.layout or h.sea_masses != first.sea_masses for h in histories):
        raise ConfigurationError("joint histories must share ensemble, all sea masses, and configuration layout")
    if len({h.channel for h in histories}) != len(histories):
        raise ConfigurationError("joint histories contain duplicate channels")
    return histories
