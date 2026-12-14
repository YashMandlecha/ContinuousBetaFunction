"""Gradient-flow reference scales from ensemble-mean energy densities.

Definitions: arXiv:2509.14367, Eqs. (8)--(9); local fourth-order
interpolation and five-point differentiation: Sec. IV A. Statistical propagation
here is the multivariate delta method with a declared long-run covariance,
not the paper's infinite-bin-size jackknife extrapolation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import gvar as gv
import numpy as np
from scipy.optimize import brentq

from betafn._analysis_engine.core.errors import ConfigurationError
from betafn._analysis_engine.data.measurements import FlowHistory, aligned_histories
from ..setup import EnsembleKey
from .differentiation import FlowDerivative
from .statistics.core import LongRunCovarianceEvidence, LongRunCovarianceMethod
from .statistics.replicas import ReplicaBartlett


class ScaleExtractionError(ValueError):
    """No supported, unambiguous scale crossing could be extracted."""


@dataclass(frozen=True)
class ScaleRootEvidence:
    quantity: str
    threshold: float
    bracket: tuple[float, float]
    fit_times: tuple[float, ...]
    energy_support_times: tuple[float, ...]
    polynomial_degree: int
    slope: float
    maximum_absolute_residual: float
    root_residual: float
    energy_sensitivity: tuple[float, ...]
    uncertainty_method: str = "implicit-root delta method; bracket, window, and unweighted polynomial map held fixed"


@dataclass(frozen=True)
class FlowScaleEstimate:
    flow: str
    observable: str
    step_size: float
    t0_over_a2: object
    w0_over_a: object
    t0_evidence: ScaleRootEvidence
    w0_evidence: ScaleRootEvidence

    @property
    def sqrt_t0_over_a(self):
        return self.t0_over_a2**0.5

    def lattice_spacing(self, physical_w0):
        """Use one shared physical-w0 GVar to retain cross-ensemble scale errors."""
        if not np.isfinite(gv.mean(physical_w0)) or gv.mean(physical_w0) <= 0:
            raise ConfigurationError("physical w0 must have a positive finite mean")
        return physical_w0 / self.w0_over_a


@dataclass(frozen=True)
class FlowScaleResult:
    key: EnsembleKey
    estimates: tuple[FlowScaleEstimate, ...]
    configuration: GradientFlowScales
    statistics: LongRunCovarianceEvidence
    provenance: tuple[str, ...]
    exclusions: tuple[tuple[str, str], ...]

    def report(self):
        lines = [f"Flow scales for {self.key}: threshold={self.configuration.threshold:g}",
                 "Original t²<E> scales in lattice units; no finite-volume or tree-level correction.",
                 f"Statistics: {self.statistics.estimator}; autocorrelation: {self.statistics.autocorrelation.status.value}"]
        for e in self.estimates:
            lines.append(f"{e.flow}/{e.observable} dt={e.step_size:g}: t0/a²={e.t0_over_a2}, w0/a={e.w0_over_a}")
        lines.extend(self.statistics.autocorrelation.diagnostics)
        lines.append(f"Recorded exclusions: {len(self.exclusions)}")
        return "\n".join(lines)

    def to_record(self):
        """Versioned, JSON-compatible scientific record with the joint covariance."""
        labels, values, channels = [], [], []
        for e in self.estimates:
            prefix = f"{e.flow}/{e.observable}/dt={e.step_size:g}"
            labels.extend((prefix+"/t0_over_a2", prefix+"/w0_over_a"))
            values.extend((e.t0_over_a2, e.w0_over_a))
            channels.append({"flow": e.flow, "observable": e.observable, "step_size": e.step_size,
                "t0_over_a2": {"mean": float(gv.mean(e.t0_over_a2)), "sdev": float(gv.sdev(e.t0_over_a2))},
                "w0_over_a": {"mean": float(gv.mean(e.w0_over_a)), "sdev": float(gv.sdev(e.w0_over_a))},
                "t0_evidence": asdict(e.t0_evidence), "w0_evidence": asdict(e.w0_evidence)})
        method = self.statistics.method
        return {"schema_version": 1, "ensemble_key": asdict(self.key), "channels": channels,
            "joint_labels": labels, "joint_mean": np.asarray(gv.mean(values)).tolist(),
            "joint_covariance": np.asarray(gv.evalcov(values)).tolist(),
            "configuration": asdict(self.configuration),
            "statistics": {"estimator": self.statistics.estimator, "source": self.statistics.source,
                "configuration_count": self.statistics.configuration_count,
                "maximum_lag": self.statistics.maximum_lag,
                "autocorrelation_status": self.statistics.autocorrelation.status.value,
                "diagnostics": list(self.statistics.autocorrelation.diagnostics),
                "bandwidth_comparisons": [asdict(c) for c in self.statistics.bandwidth_comparisons],
                "replicas": [asdict(r) for r in method.layout.replicas] if isinstance(method, ReplicaBartlett) else None},
            "normalization": "original t^2<E>; threshold without finite-volume or tree-level correction",
            "provenance": list(self.provenance), "exclusions": [list(e) for e in self.exclusions]}


@dataclass(frozen=True)
class GradientFlowScales:
    """Extract t0/a² and w0/a jointly, without averaging per-configuration roots.

    Fit an unweighted polynomial to the nearest 2*half_window+1 available
    points around the measured crossing. Near endpoints this window can be
    asymmetric; it always contains the measured bracket. Roots are confined
    to that bracket. No extrapolation or implicit polynomial-order fallback.
    """

    threshold: float = 0.3
    polynomial_degree: int = 4
    half_window: int = 3
    derivative: FlowDerivative = FlowDerivative(5)
    production: bool | str = False
    _production_origin: str | None = None

    def __post_init__(self):
        from .production import validate_production_selector
        validate_production_selector(self.production)
        if not np.isfinite(self.threshold) or self.threshold <= 0:
            raise ConfigurationError("scale threshold must be positive and finite")
        if (isinstance(self.polynomial_degree, bool) or not isinstance(self.polynomial_degree, int)
                or self.polynomial_degree < 1):
            raise ConfigurationError("polynomial degree must be a positive integer")
        if (isinstance(self.half_window, bool) or not isinstance(self.half_window, int)
                or self.half_window < 1 or 2 * self.half_window < self.polynomial_degree):
            raise ConfigurationError("fit window must support the declared polynomial degree")
        if not isinstance(self.derivative, FlowDerivative):
            raise ConfigurationError("scale derivative must be a FlowDerivative")

    def _root(self, times, energy_mean, quantity):
        times = np.asarray(times, dtype=float)
        weighted = times**2 * energy_mean
        if quantity == "t0/a2":
            grid = times
            transform = np.diag(times**2)
        else:
            points = self.derivative.apply(times, tuple(weighted)).points
            grid = np.asarray([p.flow_time for p in points])
            transform = np.zeros((len(points), len(times)))
            indices = {t: i for i, t in enumerate(times)}
            for row, point in zip(transform, points):
                for t, weight in zip(point.support_times, point.weights):
                    row[indices[t]] = -weight * t**2  # FlowDerivative carries -t d/dt.
        values = transform @ energy_mean
        residual = values - self.threshold
        exact = np.flatnonzero(residual == 0)
        crossings = np.flatnonzero((residual[:-1] < 0) & (residual[1:] > 0))
        if len(exact):
            if (len(exact) != 1 or len(crossings) or not 0 < exact[0] < len(grid) - 1
                    or residual[exact[0] - 1] >= 0 or residual[exact[0] + 1] <= 0):
                raise ScaleExtractionError(f"{quantity}: ambiguous or unbracketed exact threshold crossing")
            lower, upper = int(exact[0] - 1), int(exact[0] + 1)
        elif len(crossings) == 1:
            lower, upper = int(crossings[0]), int(crossings[0] + 1)
        else:
            raise ScaleExtractionError(f"{quantity}: expected one increasing threshold crossing, found {len(crossings)}")
        if np.any((residual[:-1] > 0) & (residual[1:] < 0)):
            raise ScaleExtractionError(f"{quantity}: ambiguous threshold crossings")
        count = 2 * self.half_window + 1
        if len(grid) < count:
            raise ScaleExtractionError(f"{quantity}: insufficient measured points for the declared fit window")
        center = 0.5 * (grid[lower] + grid[upper])
        selected = np.sort(np.argsort(np.abs(grid - center), kind="stable")[:count])
        if lower not in selected or upper not in selected:
            raise ScaleExtractionError(f"{quantity}: fit window does not contain the measured bracket")
        scale = float(np.max(np.abs(grid[selected] - center)))
        x = (grid[selected] - center) / scale
        design = np.polynomial.polynomial.polyvander(x, self.polynomial_degree)
        inverse = np.linalg.pinv(design)
        coefficients = inverse @ values[selected]
        polynomial = coefficients.copy(); polynomial[0] -= self.threshold
        roots = np.polynomial.polynomial.polyroots(polynomial)
        bracket = (float(grid[lower]), float(grid[upper]))
        candidates = [center + scale * r.real for r in roots if abs(r.imag) < 1e-10
                      and bracket[0] - 1e-12 <= center + scale * r.real <= bracket[1] + 1e-12]
        if len(candidates) != 1:
            raise ScaleExtractionError(f"{quantity}: fitted polynomial lacks one root inside the measured bracket")
        f = lambda t: np.polynomial.polynomial.polyval((t - center) / scale, polynomial)
        if f(bracket[0]) * f(bracket[1]) > 0:
            raise ScaleExtractionError(f"{quantity}: polynomial does not bracket the root")
        root = brentq(f, *bracket, xtol=1e-13, rtol=1e-14)
        u = (root - center) / scale
        slope = np.polynomial.polynomial.polyval(u, np.polynomial.polynomial.polyder(coefficients)) / scale
        if not np.isfinite(slope) or slope <= np.finfo(float).eps * max(1., np.max(np.abs(values))) / scale:
            raise ScaleExtractionError(f"{quantity}: nonpositive or unresolved root slope")
        sensitivity = -(u**np.arange(self.polynomial_degree + 1) @ inverse @ transform[selected]) / slope
        support = np.flatnonzero(sensitivity != 0)
        evidence = ScaleRootEvidence(quantity, self.threshold, bracket,
            tuple(float(t) for t in grid[selected]), tuple(float(t) for t in times[support]),
            self.polynomial_degree, float(slope), float(np.max(np.abs(design @ coefficients - values[selected]))),
            float(abs(f(root))), tuple(float(s) for s in sensitivity))
        return root, sensitivity, evidence

    def run(self, histories: tuple[FlowHistory, ...], *, averaging: LongRunCovarianceMethod):
        if self.production:
            raise ConfigurationError("resolve production scale extraction through RunningCoupling")
        histories = aligned_histories(histories)
        if not isinstance(averaging, LongRunCovarianceMethod):
            raise ConfigurationError("pass a long-run covariance method")
        if isinstance(averaging, ReplicaBartlett) and averaging.layout != histories[0].layout:
            raise ConfigurationError("statistics and energy histories have different replica layouts")
        if not isinstance(averaging, ReplicaBartlett) and (len(histories[0].layout.replicas) != 1 or histories[0].layout.replicas[0].missing_count):
            raise ConfigurationError("multiple replicas or gaps require coordinate-aware statistics")
        projected, roots, evidence = [], [], []
        for history in histories:
            mean = history.energy.mean(axis=0)
            for quantity in ("t0/a2", "w0_squared/a2"):
                root, sensitivity, item = self._root(history.flow_times, mean, quantity)
                projected.append(root + (history.energy - mean) @ sensitivity)
                roots.append(root); evidence.append(item)
        estimated = averaging.estimate(np.stack(projected, axis=1))
        estimates = []
        for i, history in enumerate(histories):
            t0, w2 = estimated.values[2*i:2*i + 2]
            # Avoid a floating summation offset from the independently found root.
            t0 = roots[2*i] + (t0 - gv.mean(t0))
            w2 = roots[2*i+1] + (w2 - gv.mean(w2))
            estimates.append(FlowScaleEstimate(history.flow, history.observable, history.step_size,
                                              t0, w2**0.5, evidence[2*i], evidence[2*i+1]))
        return FlowScaleResult(histories[0].key, tuple(estimates), self, estimated.evidence,
            tuple(sorted({s for h in histories for s in h.provenance})),
            tuple(sorted({e for h in histories for e in h.exclusions})))
