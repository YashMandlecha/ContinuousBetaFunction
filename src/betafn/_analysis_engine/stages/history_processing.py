"""Finite-ensemble processing from typed, aligned in-memory energy histories."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from betafn._analysis_engine.data.measurements import aligned_histories
from .one_loop.oln import FiniteVolumeOneLoopNormalization
from .differentiation import FlowDerivative
from .process import ProcessedChannel, ProcessedEnsemble, ProcessingResult
from .statistics.replicas import ReplicaBartlett
from .tree_level import CorrectionMethod, CorrectionRequest, FiniteVolumeNormalization


@dataclass(frozen=True)
class HistoryProcessing:
    """Joint coupling/beta estimation with derivatives on the original time grid.

    stride selects display centers only: the five-point derivative still uses
    all neighbouring measured times. All channels share one covariance estimate.
    This stage never concatenates replicas into an uninterrupted history.
    """

    averaging: ReplicaBartlett | None = None
    correction: CorrectionMethod = FiniteVolumeNormalization()
    times: tuple[float, float] | None = None
    stride: int = 1
    derivative: FlowDerivative = FlowDerivative(5)
    production: bool | str = False
    _production_origin: str | None = None

    def __post_init__(self):
        from .production import validate_production_selector
        validate_production_selector(self.production)
        if self.production:
            return
        if isinstance(self.correction, FiniteVolumeOneLoopNormalization):
            raise ConfigurationError("one-loop normalization requires file-based processing; typed histories are unsupported")
        if not isinstance(self.averaging, ReplicaBartlett):
            raise ConfigurationError("history processing requires ReplicaBartlett")
        if not isinstance(self.correction, CorrectionMethod):
            raise ConfigurationError("pass a supported correction method")
        if isinstance(self.stride, bool) or not isinstance(self.stride, int) or self.stride < 1:
            raise ConfigurationError("stride must be a positive integer")
        if not isinstance(self.derivative, FlowDerivative):
            raise ConfigurationError("derivative must be a FlowDerivative")
        if self.times is not None:
            times = tuple(self.times)
            if len(times) != 2 or not np.isfinite(times).all() or times[0] < 0 or times[0] >= times[1]:
                raise ConfigurationError("times must be finite increasing nonnegative bounds")
            object.__setattr__(self, "times", times)

    def run(self, histories, *, nc=3, gauge_action="s"):
        if self.production:
            raise ConfigurationError("resolve production history processing through RunningCoupling")
        histories = aligned_histories(histories)
        if (isinstance(nc, bool) or not isinstance(nc, int) or nc < 2
                or gauge_action not in ("w", "s")):
            raise ConfigurationError("invalid gauge group or action")
        if histories[0].layout != self.averaging.layout:
            raise ConfigurationError("processing statistics disagree with the measurement layout")
        if len({(h.flow, h.observable) for h in histories}) != len(histories):
            raise ConfigurationError("process different integration step sizes in separate results")
        projected, descriptors = [], []
        for h in histories:
            times = np.asarray(h.flow_times)
            positive = times > 0
            selected_times = times[positive]
            request = CorrectionRequest(tuple(selected_times), h.key.volume, h.flow, gauge_action, h.observable)
            correction = self.correction.estimate(request)
            normalization = np.zeros(len(times))
            normalization[positive] = (128 * np.pi**2 / (3 * (nc**2 - 1))
                                      * selected_times**2 / (1 + correction.delta))
            if not np.isfinite(normalization).all() or np.any(normalization[positive] <= 0):
                raise ConfigurationError("normalization must be positive and finite")
            points = self.derivative.apply(times, tuple(np.zeros(len(times)))).points
            points = tuple(p for p in points if p.flow_time > 0 and
                           (self.times is None or self.times[0] <= p.flow_time <= self.times[1]))[::self.stride]
            if not points:
                raise ConfigurationError("no supported derivative centers in the requested time window")
            lookup = {t: i for i, t in enumerate(times)}
            derivative = np.zeros((len(times), len(points)))
            for j, p in enumerate(points):
                for t, weight in zip(p.support_times, p.weights):
                    derivative[lookup[t], j] = weight * normalization[lookup[t]]
            centers = np.asarray([lookup[p.flow_time] for p in points])
            coupling = h.energy[:, centers] * normalization[centers]
            beta = h.energy @ derivative
            projected.extend((coupling, beta))
            descriptors.append((h, points, correction.evidence))
        estimate = self.averaging.estimate(np.concatenate(projected, axis=1))
        channels, start = [], 0
        for h, points, correction in descriptors:
            size = len(points)
            channels.append(ProcessedChannel(h.flow, h.observable, tuple(p.flow_time for p in points),
                tuple(estimate.values[start:start + size]), tuple(estimate.values[start + size:start + 2*size]),
                estimate.evidence, correction))
            start += 2*size
        evidence = (
            "Typed in-memory energy histories; independent replicas and actual configuration gaps retained.",
            f"Sea masses: {histories[0].sea_masses}; integration steps: {sorted({h.step_size for h in histories})}.",
            f"Selected centers: stride={self.stride}; derivatives use the original {self.derivative.stencil_size}-point stencils.",
            f"Recorded input exclusions: {len({e for h in histories for e in h.exclusions})}.",
        )
        return ProcessingResult((ProcessedEnsemble(histories[0].key, tuple(channels)),), (),
                                history_evidence=evidence,
                                provenance=tuple(sorted({s for h in histories for s in h.provenance})),
                                input_exclusions=tuple(sorted({e for h in histories for e in h.exclusions})))
