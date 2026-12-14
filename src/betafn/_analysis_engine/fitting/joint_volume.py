"""Joint finite-volume fit over flow times and volumes, optionally tied across bare couplings.

Model. At fixed bare coupling, flow and operator, with s = sqrt(t)/L (so sqrt(8t)/L = sqrt(8) s),

    y(t, L) = u(t) + D(L/xi) * sum over terms (p, q) of C_pq(t) s^p (ln s)^q,
    C_pq(t) = sum_{k=0..degree} c_pqk [ln(t / t_ref)]^k,

with the infinite-volume value u(t) a free parameter at every flow time, the terms taken from a
``PolynomialModel`` in a/L (powers p; q = 1 for its ``log_powers``), and D = 1 (no damping) or the
massive-torus factor of ``polynomial.massive_torus_damping`` with a length xi. The finite-volume
coefficients are smooth in the flow time instead of free at every flow time, which is what makes
the fit joint: flow times with few volumes borrow the shape from the others, a flow time needs only
two volumes, and the volume set may change with the flow time. Written in s the coefficients are
dimensionless; a term s^p is the (a/L)^p term of the per-flow-time fit with coefficient C t^(p/2).
t_ref is the geometric mean of the flow times (a conditioning choice; the fit is invariant under it).

The length. Three choices (``JointVolumeFit.damping`` and ``length``):
- no damping;
- one free length per channel, profiled and bounded to 0 <= L_min/xi <= ``largest_damping_argument``;
- a length law xi(bare coupling; parameters) shared by all bare couplings of a flow and operator,
  whose few parameters are fitted to all of them at once (``fit_joint_volume_family``). This is the
  form in which the finite-volume behaviour changes smoothly with the bare coupling, from the
  critical form (xi infinite) to none (xi far below L). A free length is weakly identified when a
  channel has few volumes: a short length confines the correction to the smallest volumes, and the
  flexible coefficients can then reproduce almost any data with u(t) equal to the largest volume.
  The law removes that freedom.

Why smooth in t at one bare coupling. Finite-size scaling gives y = Phi(state at scale t, s) with the
state a point of the renormalized flow; along one bare coupling's trajectory that state is a function
of t. The form is a toolkit ansatz with a recorded fit quality, not a derived expansion.

Coefficients shared between bare couplings (``JointVolumeFit.shared``, ``fit_joint_volume_shared``).
Where the renormalized flow has one parameter, the state is labelled by the infinite-volume value
itself, and finite-size scaling reads y = Phi(u, s) for every bare coupling on that trajectory:

    y_b(t, L) = u_b(t) + sum over terms (p, q) of C_pq(u_b(t)) s^p (ln s)^q,
    C_pq(u) = sum_{k=0..degree} c_pqk [(u - centre) / scale]^k,

with one set of c_pqk for all the bare couplings that share (centre and scale map the fitted range of
u to [-1, 1]; a conditioning choice). A bare coupling with two volumes then borrows the coefficient
from those with many. The form holds up to cutoff effects in the coefficients, and only where u is
monotonic along the trajectory and labels the state: not across a turning point of the coupling,
and not near a Kosterlitz-Thouless point, where the flow has two parameters. The model is non-linear
(the coefficients depend on the fitted u) and is solved by Gauss-Newton with the u eliminated exactly.

Estimator. Weights are the inverse variances of the points (no covariance inversion: the points of
one ensemble at neighbouring flow times are almost perfectly correlated). Errors and the fit quality
use the full covariance: the parameters respond linearly to the data through the Gauss-Newton
tangent (Bruno and Sommer, Comput. Phys. Commun. 285 (2023) 108643,
https://doi.org/10.1016/j.cpc.2022.108643, Appendix A), so every result stays a linear function of
the parent GVars, and chi2 is compared with its expectation and null distribution under the true
covariance (``covariance.projected_quality``), not with the nominal number of degrees of freedom.
The quality cannot tell apart forms that differ only beyond the largest volume; compare variants.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import gvar as gv
import numpy as np
from scipy import linalg, optimize

from betafn._analysis_engine.core.errors import ConfigurationError
from .covariance import FitQuality, projected_quality
from .polynomial import DampedVolumeModel, FitError, PolynomialFit, PolynomialModel, massive_torus_damping

DAMPINGS = (None, "massive-torus")
#: Below this value of the damping factor on every point a channel carries no finite-volume term
#: (D = 1e-4 at L/xi = 12.6: the correction is 1e-4 of its critical size on the smallest volume).
NEGLIGIBLE = 1e-4
#: A law parameter whose propagated error exceeds this multiple of its allowed range marks a flat
#: direction of the objective and is held at its starting value. (Two strongly correlated parameters
#: of a well-determined law can each have an error of about their range; ten times it is not that.)
FLAT_DIRECTION = 10.0
#: Weight of tr(P C) in the objective that fixes a length law (``fit_joint_volume_family``): 1 makes the
#: objective chi2 minus its expectation; 2 would be Takeuchi's information criterion.
LAW_PENALTY = 1.0
#: A flat law parameter is moved to its starting value only if that costs the objective less than this.
FLAT_TOLERANCE = 1.0
#: A fitted length beyond this multiple of the largest lattice is indistinguishable from infinite
#: (D(0.3) = 0.96) and the tangent in 1/xi is singular there; it is then held at infinity.
INFINITE_ARGUMENT = 0.3


@dataclass(frozen=True)
class SharedCoefficients:
    """Finite-volume coefficients as functions of the infinite-volume value, shared by bare couplings.

    degree: degree in the infinite-volume value u of every finite-volume coefficient.
    bare_couplings: inclusive (low, high) range of the bare couplings that share one set of
        coefficients; None leaves that side open. Bare couplings outside the range are fitted as
        without sharing (one by one, or with the length law).
    """

    degree: int = 3
    bare_couplings: tuple[float | None, float | None] = (None, None)

    def __post_init__(self) -> None:
        if isinstance(self.degree, bool) or not isinstance(self.degree, int) or self.degree < 0:
            raise ConfigurationError("the degree of shared coefficients must be a non-negative integer")
        if len(self.bare_couplings) != 2:
            raise ConfigurationError("bare_couplings is a (low, high) pair; None leaves a side open")
        low, high = (None if value is None else float(value) for value in self.bare_couplings)
        if any(value is not None and not np.isfinite(value) for value in (low, high)) or (
                low is not None and high is not None and low > high):
            raise ConfigurationError("bare_couplings needs finite ends with low <= high")
        object.__setattr__(self, "bare_couplings", (low, high))

    def includes(self, bare: float) -> bool:
        low, high = self.bare_couplings
        return (low is None or bare >= low) and (high is None or bare <= high)

    def report(self) -> str:
        low, high = self.bare_couplings
        span = "all bare couplings" if low is None and high is None else (
            f"bare couplings from {'the lowest' if low is None else f'{low:.8g}'} to {'the highest' if high is None else f'{high:.8g}'}")
        return f"coefficients of degree {self.degree} in the infinite-volume value, shared by {span}"


@dataclass(frozen=True)
class JointVolumeFit:
    """Configuration of the joint finite-volume fit (module docstring).

    degree: degree in ln t of every finite-volume coefficient.
    damping: None, or 'massive-torus' for the factor D(L/xi) (two dimensions).
    length: None for one free length per channel, or a length law shared by the bare couplings: an
        object with ``start`` and ``bounds`` (parameter tuples), ``inverse_length(bare, parameters)``
        returning 1/xi >= 0 in lattice units, and ``report()``; e.g.
        ``theory.kosterlitz_thouless.KosterlitzThoulessLength``.
    smearing_max: largest sqrt(8t)/L of a point; larger ones are left out (None: all points).
    minimum_volumes: fewest volumes a flow time needs to be fitted.
    largest_damping_argument: bound on L_min/xi of a free length, beyond which the smallest volume
        has no measurable correction left (D(8) = 0.006).
    shared: None, or ``SharedCoefficients``: the bare couplings in its range share one set of
        coefficients, polynomials in the infinite-volume value instead of in ln t. Those channels
        must be undamped: no damping, or a length law that gives them an infinite length.
    """

    degree: int = 2
    damping: str | None = None
    length: object | None = None
    smearing_max: float | None = None
    minimum_volumes: int = 2
    largest_damping_argument: float = 8.0
    shared: SharedCoefficients | None = None

    def __post_init__(self) -> None:
        if isinstance(self.degree, bool) or not isinstance(self.degree, int) or self.degree < 0:
            raise ConfigurationError("degree must be a non-negative integer")
        if self.damping not in DAMPINGS:
            raise ConfigurationError(f"damping must be one of {DAMPINGS}")
        if self.length is not None:
            if self.damping is None:
                raise ConfigurationError("a length law requires damping")
            if not all(hasattr(self.length, name) for name in ("start", "bounds", "inverse_length", "report")):
                raise ConfigurationError("a length law provides start, bounds, inverse_length(bare, parameters) and report()")
            if len(self.length.start) != len(self.length.bounds) or len(self.length.start) == 0:
                raise ConfigurationError("a length law needs one bound pair per parameter")
        if self.smearing_max is not None and not (np.isfinite(self.smearing_max) and self.smearing_max > 0):
            raise ConfigurationError("smearing_max must be positive or None")
        if isinstance(self.minimum_volumes, bool) or not isinstance(self.minimum_volumes, int) or self.minimum_volumes < 1:
            raise ConfigurationError("minimum_volumes must be a positive integer")
        if not (np.isfinite(self.largest_damping_argument) and self.largest_damping_argument > 0):
            raise ConfigurationError("largest_damping_argument must be positive")
        if self.shared is not None:
            if not isinstance(self.shared, SharedCoefficients):
                raise ConfigurationError("shared must be a SharedCoefficients or None")
            if self.damping is not None and self.length is None:
                raise ConfigurationError("shared coefficients cannot be combined with a free damping length per channel: "
                                         "use a length law, or no damping")

    def report(self) -> str:
        if self.damping is None:
            damping = "none"
        elif self.length is None:
            damping = f"{self.damping}, one free length per channel (L_min/xi <= {self.largest_damping_argument:g})"
        else:
            damping = f"{self.damping}, length law shared by the bare couplings: {self.length.report()}"
        shared = "" if self.shared is None else f"; {self.shared.report()}"
        return (f"joint finite-volume fit over flow times: coefficients of degree {self.degree} in ln t{shared}; "
                f"damping: {damping}; sqrt(8t)/L <= {self.smearing_max or 'unrestricted'}; "
                f"at least {self.minimum_volumes} volumes per flow time; weights: inverse variances; "
                "errors and quality: full covariance (Bruno-Sommer)")


@dataclass(frozen=True)
class JointVolumeSolution:
    """Result of one channel's joint fit.

    coefficients[j][k] multiplies s^p (ln s)^q [ln(t / reference_time)]^k for terms[j] = (p, q); they
    are empty when the channel carries no finite-volume term (length far below every lattice).
    length is the damping length in lattice units, None when there is no damping or it is infinite;
    length_status says which. time_chi2 are the flow times' shares of ``quality.statistic``.

    With shared coefficients ``coupling_polynomial`` is (centre, scale) and coefficients[j][k]
    multiplies s^p (ln s)^q [(u(t) - centre) / scale]^k instead; the coefficients are then the same
    objects in every channel that shares, and ``quality`` is conditional on them.
    """

    model: PolynomialModel
    flow_times: tuple[float, ...]
    values: tuple[gv.GVar, ...]
    terms: tuple[tuple[int, int], ...]
    coefficients: tuple[tuple[gv.GVar, ...], ...]
    reference_time: float
    length: gv.GVar | None
    length_status: str
    quality: FitQuality
    time_chi2: tuple[float, ...]
    points: int
    coupling_polynomial: tuple[float, float] | None = None

    def volume_model(self) -> PolynomialModel | DampedVolumeModel:
        """The model in a/L that the joint fit implies at one flow time."""
        if not self.coefficients:
            return PolynomialModel(0, 0)
        if self.length is None:
            return self.model
        return DampedVolumeModel(self.model, float(gv.mean(self.length)))

    def coefficient(self, term: int, flow_time: float) -> gv.GVar:
        """C_pq of terms[term] at a flow time (with shared coefficients: at a fitted flow time)."""
        if self.coupling_polynomial is not None:
            index = int(np.argmin(np.abs(np.asarray(self.flow_times) - flow_time)))
            if not np.isclose(self.flow_times[index], flow_time, rtol=1e-9, atol=0.0):
                raise FitError("shared coefficients are functions of the infinite-volume value: ask at a fitted flow time")
            centre, scale = self.coupling_polynomial
            z = (self.values[index] - centre) / scale
        else:
            z = np.log(flow_time / self.reference_time)
        return sum(c * z ** k for k, c in enumerate(self.coefficients[term]))

    def curve_coefficients(self, flow_time: float, value: gv.GVar) -> tuple[gv.GVar, ...]:
        """Coefficients in x = a/L at one flow time, ordered as the model's (powers, log powers).

        s^p = t^(p/2) x^p and s^p ln s = t^(p/2) x^p (ln x + (1/2) ln t).
        """
        if not self.coefficients:
            return (value,)
        plain = {p: 0.0 for p in self.model.powers[1:]}
        logs = {p: 0.0 for p in self.model.log_powers}
        for index, (power, log) in enumerate(self.terms):
            scaled = self.coefficient(index, flow_time) * flow_time ** (power / 2)
            if log:
                logs[power] = logs[power] + scaled
                plain[power] = plain[power] + scaled * 0.5 * np.log(flow_time)
            else:
                plain[power] = plain[power] + scaled
        return (value, *(plain[p] for p in self.model.powers[1:]), *(logs[p] for p in self.model.log_powers))

    def time_fit(self, index: int, coordinates: Sequence[float], values: Sequence[gv.GVar]) -> PolynomialFit:
        """The joint model at flow_times[index] as a per-flow-time fit record (for plots and reports).

        chi2 is that flow time's share of the joint statistic; no Q value is attached to it, because
        the quality of a joint fit is a property of the whole (``quality``).
        """
        time = self.flow_times[index]
        return PolynomialFit(self.volume_model(), tuple(float(x) for x in coordinates), tuple(values),
                             self.curve_coefficients(time, self.values[index]), self.time_chi2[index],
                             len(coordinates) - 1, None, float("nan"), float("nan"))

    def report(self) -> str:
        if self.length_status == "off":
            length = "no damping"
        elif self.length is None:
            length = f"damping length: {self.length_status}"
        else:
            length = f"damping length = {self.length} lattice units ({self.length_status})"
        q = self.quality
        shared = "" if self.coupling_polynomial is None else "; coefficients shared between bare couplings (quality conditional on them)"
        return (f"joint fit of {self.points} points at {len(self.flow_times)} flow times: chi2 = {q.statistic:.4g}, "
                f"expected {q.expected_statistic:.4g}, Q = {q.q_description}; {length}{shared}")


@dataclass(frozen=True)
class JointVolumeFamily:
    """Channels of one flow and operator fitted with a shared length law."""

    solutions: dict
    parameters: tuple[gv.GVar, ...]
    statistic: float
    law: object = field(repr=False, default=None)
    #: Bare couplings that could not be fitted, with the reason.
    failures: dict = field(default_factory=dict)
    #: Per law parameter: 'fitted', or why it was held fixed.
    parameter_status: tuple[str, ...] = ()

    def report(self) -> str:
        described = ", ".join(f"{p}" + ("" if status == "fitted" else f" ({status})")
                              for p, status in zip(self.parameters, self.parameter_status or ("fitted",) * len(self.parameters)))
        return (f"length law {self.law.report()}: parameters {described}; "
                f"total chi2 = {self.statistic:.4g} over {len(self.solutions)} bare couplings"
                + (f"; {len(self.failures)} bare couplings not fitted" if self.failures else ""))


@dataclass(frozen=True)
class JointVolumeShared:
    """Bare couplings of one flow and operator fitted with shared finite-volume coefficients.

    coefficients[j][k] multiplies s^p (ln s)^q [(u - centre) / scale]^k for terms[j] = (p, q);
    domain is the range of infinite-volume values the fit covers; quality is that of the whole fit.
    """

    solutions: dict
    terms: tuple[tuple[int, int], ...]
    coefficients: tuple[tuple[gv.GVar, ...], ...]
    centre: float
    scale: float
    domain: tuple[float, float]
    quality: FitQuality
    shared: SharedCoefficients = field(repr=False, default=None)
    #: Bare couplings that could not be fitted, with the reason.
    failures: dict = field(default_factory=dict)

    @property
    def statistic(self) -> float:
        return self.quality.statistic

    def coefficient(self, term: int, value):
        """C_pq(u) of terms[term] at an infinite-volume value u inside ``domain``."""
        z = (value - self.centre) / self.scale
        return sum(c * z ** k for k, c in enumerate(self.coefficients[term]))

    def report(self) -> str:
        q = self.quality
        return (f"{self.shared.report()}: {len(self.solutions)} bare couplings, infinite-volume values from "
                f"{self.domain[0]:.5g} to {self.domain[1]:.5g}; chi2 = {q.statistic:.4g}, expected {q.expected_statistic:.4g}, "
                f"Q = {q.q_description}" + (f"; {len(self.failures)} bare couplings not fitted" if self.failures else ""))


def _terms(model: PolynomialModel) -> tuple[tuple[int, int], ...]:
    terms = [(power, 0) for power in model.powers[1:]] + [(power, 1) for power in model.log_powers]
    if not terms:
        raise FitError("a joint finite-volume fit needs at least one finite-volume term; a constant model has none")
    return tuple(terms)


@dataclass(frozen=True)
class _Points:
    group: np.ndarray           # flow-time index of each point
    times: np.ndarray           # flow times of the groups
    extent: np.ndarray          # L = 1 / coordinate
    flat: tuple                 # the GVars
    means: np.ndarray
    covariance: np.ndarray
    weights: np.ndarray         # inverse variances
    basis: np.ndarray           # undamped columns s^p (ln s)^q z^k, shape (points, coefficients)
    reference: float

    @property
    def groups(self) -> int:
        return len(self.times)


def _prepare(config: JointVolumeFit, model: PolynomialModel, flow_times: Sequence[float],
             coordinates: Sequence[Sequence[float]], values: Sequence[Sequence[gv.GVar]], *,
             own_coefficients: bool = True) -> _Points:
    """own_coefficients=False: the channel shares its coefficients (basis without powers of ln t)."""
    if not isinstance(model, PolynomialModel):
        raise ConfigurationError("the finite-volume terms come from a PolynomialModel")
    terms = _terms(model)
    times = np.asarray(flow_times, dtype=float)
    if times.ndim != 1 or len(times) == 0 or len(times) != len(coordinates) or len(times) != len(values):
        raise FitError("flow times, coordinates and values must be aligned and non-empty")
    if not np.all(np.isfinite(times)) or np.any(times <= 0) or len(set(times.tolist())) != len(times):
        raise FitError("flow times must be positive, finite and distinct")
    if any(len(x) != len(y) or len(x) == 0 for x, y in zip(coordinates, values)):
        raise FitError("each flow time needs matching, non-empty coordinates and values")
    flat = tuple(value for group in values for value in group)
    if any(not isinstance(value, gv.GVar) for value in flat):
        raise FitError("fit values must be correlated estimates (gvar.GVar)")
    group = np.concatenate([np.full(len(x), g) for g, x in enumerate(coordinates)]).astype(int)
    x = np.concatenate([np.asarray(item, dtype=float) for item in coordinates])
    if not np.all(np.isfinite(x)) or np.any(x <= 0):
        raise FitError("coordinates a/L must be positive and finite")
    degree = config.degree if own_coefficients else 0
    count = len(terms) * (degree + 1)
    if own_coefficients and len(flat) - len(times) < count + 1:
        raise FitError(f"{len(flat)} points at {len(times)} flow times cannot determine {count} finite-volume "
                       "coefficients with a positive number of degrees of freedom")
    if not own_coefficients and len(flat) == len(times):
        raise FitError("one volume at every flow time: nothing to fit")
    means = np.asarray(gv.mean(flat), dtype=float)
    covariance = np.asarray(gv.evalcov(flat), dtype=float)
    variance = np.diag(covariance)
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(covariance)) or np.any(variance <= 0):
        raise FitError("fit estimates need finite means and strictly positive variances")
    reference = float(np.exp(np.mean(np.log(times))))
    time = times[group]
    s = np.sqrt(time) * x
    z = np.log(time / reference)
    basis = np.stack([s ** p * np.log(s) ** q * z ** k for p, q in terms for k in range(degree + 1)], axis=1)
    return _Points(group, times, 1.0 / x, flat, means, covariance, 1.0 / variance, basis, reference)


def _damping(points: _Points, m: float) -> tuple[np.ndarray, np.ndarray]:
    """Damping factor of each point and its derivative with respect to m = 1/xi."""
    if m == 0:
        return np.ones_like(points.extent), np.zeros_like(points.extent)
    argument = m * points.extent
    return massive_torus_damping(argument), massive_torus_damping(argument, derivative=True) * points.extent


def _centre(points: _Points, array: np.ndarray) -> np.ndarray:
    """Remove each flow time's weighted mean: the exact elimination of u(t)."""
    weights = points.weights if array.ndim == 1 else points.weights[:, None]
    total = np.zeros((points.groups,) + array.shape[1:])
    np.add.at(total, points.group, array * weights)
    norm = np.zeros(points.groups)
    np.add.at(norm, points.group, points.weights)
    mean = total / (norm if array.ndim == 1 else norm[:, None])
    return array - mean[points.group]


def _linear(points: _Points, m: float) -> tuple[float, np.ndarray | None]:
    """Weighted least squares at fixed m: chi2 and the coefficients (None: no finite-volume term left)."""
    damping, _ = _damping(points, m)
    root = np.sqrt(points.weights)
    target = _centre(points, points.means) * root
    if damping.max() < NEGLIGIBLE:
        return float(target @ target), None
    design = _centre(points, points.basis * damping[:, None]) * root[:, None]
    norms = np.linalg.norm(design, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise FitError("rank-deficient joint finite-volume design")
    solution, _, rank, _ = linalg.lstsq(design / norms, target, cond=len(target) * np.finfo(float).eps,
                                        lapack_driver="gelsd")
    if rank != design.shape[1] and m == 0:
        raise FitError("rank-deficient joint finite-volume design: the volumes and flow times do not identify "
                       "every finite-volume coefficient")
    # With strong damping only the smallest volume carries a correction and the design can lose rank
    # numerically; the minimum-norm solution still gives the correct chi2 for the profile.
    coefficients = solution / norms
    residual = design @ coefficients - target
    return float(residual @ residual), coefficients


@dataclass(frozen=True)
class _Tangent:
    """Whitened Gauss-Newton tangent of one channel at fixed m."""
    centre: np.ndarray           # u(t) then coefficients
    jacobian: np.ndarray         # d model / d (u, coefficients), whitened
    pseudo: np.ndarray           # pseudo-inverse of jacobian
    length_column: np.ndarray    # d model / d m, whitened
    residual: np.ndarray         # whitened
    root: np.ndarray
    constant: bool               # no finite-volume term
    span: np.ndarray             # full-rank basis of the jacobian's column space (for the fit quality)
    degenerate: bool             # the coefficients are not separately identified (the values u are)


def _tangent(points: _Points, m: float) -> _Tangent:
    _, coefficients = _linear(points, m)
    damping, slope = _damping(points, m)
    root = np.sqrt(points.weights)
    indicator = np.zeros((len(points.means), points.groups))
    indicator[np.arange(len(points.means)), points.group] = 1.0
    constant = coefficients is None
    if constant:
        blocks, correction, column = [indicator], np.zeros_like(points.means), np.zeros_like(points.means)
        coefficients = np.zeros(0)
    else:
        blocks = [indicator, points.basis * damping[:, None]]
        correction = (points.basis @ coefficients) * damping
        column = (points.basis @ coefficients) * slope
    jacobian = np.hstack(blocks) * root[:, None]
    norms = np.linalg.norm(jacobian, axis=0)
    if np.any(norms == 0) or not np.all(np.isfinite(norms)):
        raise FitError("rank-deficient joint finite-volume design")
    u_factor, singular, vt = linalg.svd(jacobian / norms, full_matrices=False)
    keep = singular > len(points.means) * np.finfo(float).eps * singular[0]
    if not np.all(keep):
        # Strong damping leaves a correction on the smallest volume only; its coefficients then cannot be
        # told apart (a logarithm from a plain power, say), but the values u are still determined, by the
        # larger volumes. Anything else is a design the data cannot fit.
        if m == 0 or np.abs(vt[~keep][:, :points.groups]).max() > 1e-6:
            raise FitError("rank-deficient joint finite-volume design")
    pseudo = (vt[keep].T / singular[keep]) @ u_factor[:, keep].T / norms[:, None]
    u_means = np.zeros(points.groups)
    np.add.at(u_means, points.group, points.weights * (points.means - correction))
    norm = np.zeros(points.groups)
    np.add.at(norm, points.group, points.weights)
    u_means /= norm
    residual = (points.means - u_means[points.group] - correction) * root
    return _Tangent(np.concatenate([u_means, coefficients]), jacobian, pseudo, column * root, residual, root, constant,
                    u_factor[:, keep] * singular[keep], not bool(np.all(keep)))


def _solution(config: JointVolumeFit, model: PolynomialModel, points: _Points, tangent: _Tangent,
              parameters: np.ndarray, length: gv.GVar | None, status: str,
              quality_jacobian: np.ndarray) -> JointVolumeSolution:
    """quality_jacobian: a well-scaled basis of the tangent's column space (strongly damped columns are
    tiny next to those of u and would otherwise be read as a rank deficiency)."""
    time_chi2 = np.zeros(points.groups)
    np.add.at(time_chi2, points.group, tangent.residual ** 2)
    whitened = points.covariance * tangent.root[:, None] * tangent.root[None, :]
    quality = projected_quality(float(tangent.residual @ tangent.residual), quality_jacobian, whitened)
    terms = _terms(model)
    per_term = config.degree + 1
    fitted = parameters[points.groups:]
    coefficients = () if tangent.constant else tuple(tuple(fitted[j * per_term:(j + 1) * per_term]) for j in range(len(terms)))
    return JointVolumeSolution(model, tuple(float(t) for t in points.times), tuple(parameters[:points.groups]), terms,
                               coefficients, points.reference, length, status, quality,
                               tuple(float(v) for v in time_chi2), len(points.means))


def fit_joint_volume(config: JointVolumeFit, model: PolynomialModel, flow_times: Sequence[float],
                     coordinates: Sequence[Sequence[float]], values: Sequence[Sequence[gv.GVar]]) -> JointVolumeSolution:
    """Fit one channel on its own. coordinates[g] are the a/L of the points at flow_times[g], values[g] their estimates.

    Every listed point is used; apply ``JointVolumeFit.smearing_max`` and ``minimum_volumes`` before
    calling (``select_points``). A configuration with a length law needs ``fit_joint_volume_family``.
    """
    if config.length is not None:
        raise ConfigurationError("a length law ties bare couplings together: use fit_joint_volume_family")
    points = _prepare(config, model, flow_times, coordinates, values)
    m, status, fitted = 0.0, "off", False
    if config.damping is not None:
        upper = config.largest_damping_argument / points.extent.min()
        grid = np.concatenate(([0.0], np.geomspace(0.05 / points.extent.max(), upper, 48)))
        profile = np.array([_linear(points, value)[0] for value in grid])
        best = int(np.argmin(profile))
        if best == 0:
            status = "infinite: the fit prefers no damping (bound)"
        elif best == len(grid) - 1:
            m, status = float(upper), (f"at the bound L_min/xi = {config.largest_damping_argument:g}: the smallest "
                                       "volume shows no measurable correction; the length is not identified")
        else:
            refined = optimize.minimize_scalar(lambda value: _linear(points, value)[0], method="bounded",
                                               bounds=(grid[best - 1], grid[best + 1]), options={"xatol": 1e-10 * upper})
            m = float(refined.x if refined.fun <= profile[best] else grid[best])
            if m * points.extent.max() < INFINITE_ARGUMENT:
                m, status = 0.0, (f"infinite: the fitted length exceeds {1 / INFINITE_ARGUMENT:.1f} times the largest "
                                  "lattice and cannot be told from none")
            else:
                status, fitted = "fitted", True
    tangent = _tangent(points, m)
    if tangent.degenerate:
        raise FitError("rank-deficient joint finite-volume design")
    fluctuations = np.asarray(points.flat, dtype=object) - points.means
    if fitted and not tangent.constant:
        jacobian = np.hstack([tangent.jacobian, tangent.length_column[:, None]])
        norms = np.linalg.norm(jacobian, axis=0)
        u_factor, singular, vt = linalg.svd(jacobian / norms, full_matrices=False)
        if singular[-1] <= len(points.means) * np.finfo(float).eps * singular[0]:
            raise FitError("rank-deficient joint finite-volume design")
        response = (vt.T / singular) @ u_factor.T / norms[:, None] * tangent.root[None, :]
        parameters = np.concatenate([tangent.centre, [m]]) + response @ fluctuations
        return _solution(config, model, points, tangent, parameters[:-1], 1.0 / parameters[-1], status, u_factor * singular)
    parameters = tangent.centre + (tangent.pseudo * tangent.root[None, :]) @ fluctuations
    length = gv.gvar(1.0 / m, 0.0) if m > 0 else None
    return _solution(config, model, points, tangent, parameters, length, status, tangent.span)


def fit_joint_volume_family(config: JointVolumeFit, model: PolynomialModel, channels: dict) -> JointVolumeFamily:
    """Fit the bare couplings of one flow and operator with the shared length law of ``config.length``.

    channels maps a bare coupling (a number) to (flow_times, coordinates, values) as in
    ``fit_joint_volume``. Given the law's parameters every channel is linear. The parameters minimise
    the estimated misfit

        sum over bare couplings of [chi2_b - E_b],        E_b = tr(C_b) - tr(P_b C_b),

    with P_b the projector on channel b's design, C_b its whitened covariance, and E_b the expectation
    of chi2_b if the model with that law were true (tr(C_b) is the number of points, so this is
    chi2 + tr(P C) up to a constant). Plain chi2 cannot be used: the number of free coefficients
    changes with the law (a channel far below every lattice is a constant fit), and chi2 alone always
    prefers no damping anywhere, where every channel absorbs noise with all of its coefficients; for
    these strongly correlated data nine smooth coefficients absorb about a hundred units of chi2.
    Subtracting the expectation removes that preference without adding one for the smaller model.
    Twice the penalty would be the information criterion of Takeuchi (Akaike's chi2 + 2k for
    uncorrelated points; K. P. Burnham and D. R. Anderson, Model Selection and Multimodel Inference,
    Springer 2002, Sec. 7.3.1); it selects for prediction and drops corrections that are real but
    barely significant, which biases the infinite-volume values (seen on loop-model data as
    inconsistent bond weights in the continuum fit), so it is not used. The penalty shifts the law's
    parameters by an amount of second order in the errors. Errors: with theta the law's parameters, K_b = d model_b / d theta and P_b the projector on
    channel b's own tangent, d theta = S^-1 sum_b K_b^T (1 - P_b) dy_b with S = sum_b K_b^T (1 - P_b) K_b,
    and each channel's parameters respond to its own data and to d theta (block elimination of the
    joint Gauss-Newton system; the curvature of the penalty is neglected against that of chi2).
    Each channel's quality is conditional on the law's parameters.

    The declared starting values are kept, without errors, unless the optimum has a lower objective
    by more than one standard deviation of the difference (the data must speak against the default).
    Otherwise: a parameter that runs to a bound stays there (the constrained optimum) and is reported
    so; one along which the objective is flat is held at its declared starting value, or at its
    fitted value if the starting value fits worse (a plateau next to excluded values).
    """
    law = config.length
    if law is None:
        raise ConfigurationError("fit_joint_volume_family needs a configuration with a length law")
    if not channels:
        raise FitError("no channels to fit")
    prepared = {bare: _prepare(config, model, *content) for bare, content in sorted(channels.items())}
    lower = np.array([pair[0] for pair in law.bounds], dtype=float)
    upper = np.array([pair[1] for pair in law.bounds], dtype=float)

    def inverse(bare, theta) -> float:
        value = float(law.inverse_length(float(bare), tuple(theta)))
        if not value >= 0:
            raise FitError("a length law must return a non-negative inverse length")
        return value

    # A channel whose volumes cannot identify the finite-volume terms (two volumes with a logarithm,
    # say) takes no part in fixing the law; it is fitted afterwards if the law leaves it no such terms.
    weak: dict = {}
    for bare, points in list(prepared.items()):
        try:
            _linear(points, 0.0)
        except FitError as error:
            weak[bare] = (prepared.pop(bare), str(error))
    if not prepared:
        raise FitError("no bare coupling has enough volumes to identify the finite-volume terms: "
                       + "; ".join(sorted({reason for _, reason in weak.values()})))

    whitened = {bare: points.covariance * np.sqrt(points.weights)[:, None] * np.sqrt(points.weights)[None, :]
                for bare, points in prepared.items()}

    def design_basis(points, m: float) -> np.ndarray:
        """Orthonormal basis of the channel's whitened design at fixed m."""
        damping, _ = _damping(points, m)
        indicator = np.zeros((len(points.means), points.groups))
        indicator[np.arange(len(points.means)), points.group] = 1.0
        blocks = [indicator] if damping.max() < NEGLIGIBLE else [indicator, points.basis * damping[:, None]]
        design = np.hstack(blocks) * np.sqrt(points.weights)[:, None]
        left, singular, _ = linalg.svd(design / np.linalg.norm(design, axis=0), full_matrices=False)
        return left[:, singular > len(points.means) * np.finfo(float).eps * singular[0]]

    def penalty(bare, points, m: float) -> float:
        """tr(P C): the effective number of parameters of the channel's fit at fixed m."""
        left = design_basis(points, m)
        return float(np.einsum("ij,ij->", whitened[bare] @ left, left))

    def gap_error(first, second) -> float:
        """Standard deviation of total(first) - total(second) if both laws describe the data:
        the variance of y^T (P_2 - P_1) y is 2 tr[((P_2 - P_1) C)^2], channel by channel."""
        variance = 0.0
        for bare, points in prepared.items():
            one, two = design_basis(points, inverse(bare, first)), design_basis(points, inverse(bare, second))
            difference = (two @ two.T - one @ one.T) @ whitened[bare]
            variance += 2.0 * float(np.einsum("ij,ji->", difference, difference))
        return float(np.sqrt(max(variance, 0.0)))

    def total(theta) -> float:
        value = 0.0
        for bare, points in prepared.items():
            m = inverse(bare, theta)
            value += _linear(points, m)[0] + LAW_PENALTY * penalty(bare, points, m)
        return value

    start = np.clip(np.asarray(law.start, dtype=float), lower, upper)
    span = upper - lower
    count = len(start)

    def minimise(held: dict[int, float]) -> np.ndarray:
        """Coarse scan, then a bounded simplex, over the parameters that are not held."""
        open_indices = [i for i in range(count) if i not in held]
        base = start.copy()
        for index, value in held.items():
            base[index] = value
        if not open_indices:
            return base

        def expand(values) -> np.ndarray:
            theta = base.copy()
            theta[open_indices] = values
            return theta

        axes = [np.linspace(lower[i], upper[i], 9) for i in open_indices]
        candidates = [base[open_indices]] + list(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(open_indices)))
        best = min(candidates, key=lambda values: total(expand(values)))
        result = optimize.minimize(lambda values: total(expand(values)), best, method="Nelder-Mead",
                                   bounds=[(lower[i], upper[i]) for i in open_indices],
                                   options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 4000, "maxfev": 8000})
        return np.clip(expand(result.x if result.fun <= total(expand(best)) else best), lower, upper)

    def gradient(bare, theta, indices) -> np.ndarray:
        step = 1e-5 * span
        return np.array([(inverse(bare, theta + step * (np.arange(count) == i))
                          - inverse(bare, theta - step * (np.arange(count) == i))) / (2 * step[i]) for i in indices])

    # A parameter that runs to a bound is kept there: the constrained optimum, with no error of its own.
    # A parameter along which the objective is flat (its propagated error exceeds FLAT_DIRECTION times
    # its allowed range, or the reduced normal matrix is singular) is held at its declared starting
    # value: letting it float would make every result depend on a number the fit has no information
    # about. One parameter is fixed per pass, the least constrained first. A parameter that is only
    # weakly constrained stays fitted and its uncertainty is propagated.
    held: dict[int, float] = {}
    notes: dict[int, str] = {}
    # The declared starting values are the default: the law is identified from one side only (module
    # documentation), so the fitted optimum replaces them only if it describes the data better by more
    # than one standard deviation of the difference of the two objectives.
    optimum = minimise({})
    if total(start) - total(optimum) <= gap_error(start, optimum):
        held = {index: float(start[index]) for index in range(count)}
        notes = {index: "not distinguished from its starting value by the data; held at its starting value" for index in range(count)}
    while True:
        theta = minimise(held)
        at_bound = (theta - lower < 1e-6 * span) | (upper - theta < 1e-6 * span)
        running = [i for i in range(count) if i not in held and at_bound[i]]
        if running:
            index = running[0]
            side = "lower" if theta[index] - lower[index] < 1e-6 * span[index] else "upper"
            held[index] = float(lower[index] if side == "lower" else upper[index])
            notes[index] = f"at its {side} bound"
            continue
        free = [i for i in range(count) if i not in held]
        failures = {}
        fitted = dict(prepared)
        for bare, (points, reason) in weak.items():
            if _damping(points, inverse(bare, theta))[0].max() < NEGLIGIBLE:
                fitted[bare] = points
            else:
                failures[bare] = reason
        tangents = {}
        for bare, points in list(fitted.items()):
            try:
                tangents[bare] = _tangent(points, inverse(bare, theta))
            except FitError as error:
                failures[bare] = str(error)
                del fitted[bare]
        fluctuations = {bare: np.asarray(points.flat, dtype=object) - points.means for bare, points in fitted.items()}
        delta = None
        unidentified: list[int] = []
        if free:
            law_columns = {}
            for bare, tangent in tangents.items():
                columns = tangent.length_column[:, None] * gradient(bare, theta, free)[None, :]
                law_columns[bare] = columns - tangent.jacobian @ (tangent.pseudo @ columns)          # (1 - P_b) K_b
            schur = sum(columns.T @ columns for columns in law_columns.values())
            scale = np.sqrt(np.diag(schur))
            if np.all(scale > 0) and np.linalg.cond(schur / scale[:, None] / scale[None, :]) < 1e12:
                delta = linalg.inv(schur) @ sum((columns.T * tangents[bare].root[None, :]) @ fluctuations[bare]
                                                for bare, columns in law_columns.items())
                relative = [gv.sdev(delta[position]) / span[index] if np.isfinite(gv.sdev(delta[position])) else np.inf
                            for position, index in enumerate(free)]
                worst = int(np.argmax(relative))
                unidentified = [free[worst]] if relative[worst] > FLAT_DIRECTION else []
            else:
                unidentified = [free[int(np.argmin(scale))]]
        if not unidentified:
            break
        # Flat everywhere: the declared starting value is as good as any and makes the result reproducible.
        # Flat only at the optimum (a plateau, such as no damping within reach of the lattices, next to
        # values the data exclude): keep the fitted value. Either way no error is propagated for it.
        index = unidentified[0]
        moved = theta.copy()
        moved[index] = start[index]
        if total(moved) <= total(theta) + FLAT_TOLERANCE:
            held[index] = float(start[index])
            notes[index] = "not identified by the data; held at its starting value"
        else:
            held[index] = float(theta[index])
            notes[index] = "on a plateau of the objective; held at its fitted value, without an error"

    theta_out = [gv.gvar(value, 0.0) for value in theta]
    if delta is not None:
        for position, index in enumerate(free):
            theta_out[index] = theta[index] + delta[position]
    solutions = {}
    for bare, points in fitted.items():
        tangent = tangents[bare]
        m = inverse(bare, theta)
        parameters = tangent.centre + (tangent.pseudo * tangent.root[None, :]) @ fluctuations[bare]
        length = gv.gvar(1.0 / m, 0.0) if m > 0 else None
        if delta is not None:
            slope = gradient(bare, theta, free)
            parameters = parameters - (tangent.pseudo @ (tangent.length_column[:, None] * slope[None, :])) @ delta
            if m > 0:
                length = 1.0 / (m + slope @ delta)
        if tangent.constant:
            status = "from the length law; far below every lattice: no finite-volume term, constant fit"
        elif m == 0:
            status = "infinite, from the length law"
        elif tangent.degenerate:
            status = ("from the length law; only the smallest volume carries a correction: its coefficients are not "
                      "separately identified")
        else:
            status = "from the length law"
        try:
            solutions[bare] = _solution(config, model, points, tangent, parameters, length, status, tangent.span)
        except FitError as error:
            failures[bare] = str(error)
    if not solutions:
        raise FitError("no bare coupling could be fitted: " + "; ".join(sorted(set(failures.values()))))
    return JointVolumeFamily(solutions, tuple(theta_out), float(sum(s.quality.statistic for s in solutions.values())), law,
                             failures, tuple(notes.get(index, "fitted") for index in range(count)))


def fit_joint_volume_shared(config: JointVolumeFit, model: PolynomialModel, channels: dict) -> JointVolumeShared:
    """Fit bare couplings of one flow and operator with the shared coefficients of ``config.shared``.

    channels maps a bare coupling (a number) to (flow_times, coordinates, values) as in
    ``fit_joint_volume``; every channel is undamped. Model and validity: module docstring.

    Solution: Gauss-Newton on (u, c). With a_i = d model_i / d u = 1 + sum C'_pq(u) s^p (ln s)^q and
    X the columns d model / d c, each flow time's u is eliminated exactly by projecting out a within
    its group of volumes, which leaves a small dense system for the shared c. Errors: the same
    tangent at the solution, so u and c are linear functions of the parent GVars and the infinite-volume
    values of different bare couplings are correlated through c. The quality of the whole fit uses the
    full tangent and covariance; each channel's own quality is conditional on the shared coefficients.
    """
    shared = config.shared
    if shared is None:
        raise ConfigurationError("fit_joint_volume_shared needs a configuration with shared coefficients")
    if not channels:
        raise FitError("no channels to fit")
    terms = _terms(model)
    prepared, failures = {}, {}
    for bare, content in sorted(channels.items()):
        try:
            prepared[bare] = _prepare(config, model, *content, own_coefficients=False)
        except FitError as error:
            failures[bare] = str(error)
    if not prepared:
        raise FitError("no bare coupling could be fitted: " + "; ".join(sorted(set(failures.values()))))
    order = list(prepared)
    offsets = np.concatenate(([0], np.cumsum([prepared[bare].groups for bare in order])))
    starts = np.concatenate(([0], np.cumsum([len(prepared[bare].means) for bare in order])))
    group = np.concatenate([prepared[bare].group + offsets[i] for i, bare in enumerate(order)])
    means = np.concatenate([prepared[bare].means for bare in order])
    weights = np.concatenate([prepared[bare].weights for bare in order])
    basis = np.concatenate([prepared[bare].basis for bare in order])
    points, groups, powers = len(means), int(offsets[-1]), np.arange(shared.degree + 1)
    count = len(terms) * len(powers)
    if points - groups < count + 1:
        raise FitError(f"{points} points at {groups} flow times and bare couplings cannot determine {count} shared "
                       "finite-volume coefficients with a positive number of degrees of freedom")
    root = np.sqrt(weights)

    def total(array: np.ndarray) -> np.ndarray:
        out = np.zeros((groups,) + array.shape[1:])
        np.add.at(out, group, array)
        return out

    u = total(weights * means) / total(weights)
    low, high = float(u.min()), float(u.max())
    centre, scale = (low + high) / 2, ((high - low) / 2 or 1.0)

    def parts(u: np.ndarray, c: np.ndarray):
        """Finite-volume correction, a = d model / d u, and the columns d model / d c."""
        z = (u[group] - centre) / scale
        monomials = z[:, None] ** powers
        slopes = powers * z[:, None] ** np.clip(powers - 1, 0, None) / scale
        table = c.reshape(len(terms), len(powers))
        correction = np.einsum("nt,nk,tk->n", basis, monomials, table)
        a = 1.0 + np.einsum("nt,nk,tk->n", basis, slopes, table)
        return correction, a, (basis[:, :, None] * monomials[:, None, :]).reshape(points, count)

    def chi2(u: np.ndarray, c: np.ndarray) -> float:
        residual = (means - u[group] - parts(u, c)[0]) * root
        return float(residual @ residual)

    def step(u: np.ndarray, c: np.ndarray):
        correction, a, columns = parts(u, c)
        residual = means - u[group] - correction
        norm = total(weights * a * a)
        reduced = columns - a[:, None] * (total((weights * a)[:, None] * columns) / norm[:, None])[group]
        target = residual - a * (total(weights * a * residual) / norm)[group]
        design = reduced * root[:, None]
        norms = np.linalg.norm(design, axis=0)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0):
            raise FitError("rank-deficient shared finite-volume design")
        solution, _, rank, _ = linalg.lstsq(design / norms, target * root, cond=points * np.finfo(float).eps,
                                            lapack_driver="gelsd")
        if rank != count:
            raise FitError("rank-deficient shared finite-volume design: the volumes and infinite-volume values do not "
                           "identify every shared coefficient")
        dc = solution / norms
        du = total(weights * a * (residual - columns @ dc)) / norm
        return du, dc

    c = np.zeros(count)
    value = chi2(u, c)
    for _ in range(200):
        du, dc = step(u, c)
        fraction = 1.0
        while True:
            trial_u, trial_c = u + fraction * du, c + fraction * dc
            trial = chi2(trial_u, trial_c)
            if trial <= value or fraction < 1e-6:
                break
            fraction /= 2
        if trial > value:                       # no descent left at the numerical floor
            break
        gain, (u, c, value) = value - trial, (trial_u, trial_c, trial)
        if fraction == 1.0 and gain <= 1e-12 * (1.0 + value):
            break
    else:
        raise FitError("the shared finite-volume fit did not converge in 200 Gauss-Newton steps")

    correction, a, columns = parts(u, c)
    norm = total(weights * a * a)
    mixing = total((weights * a)[:, None] * columns) / norm[:, None]                 # (groups, count)
    reduced = (columns - a[:, None] * mixing[group]) * root[:, None]
    normal = reduced.T @ reduced
    scales = np.sqrt(np.diag(normal))
    response = (linalg.inv(normal / scales[:, None] / scales[None, :]) / scales[:, None] / scales[None, :]) @ (reduced.T * root[None, :])
    flat = tuple(value for bare in order for value in prepared[bare].flat)
    fluctuations = np.asarray(flat, dtype=object) - means
    c_out = c + response @ fluctuations
    projected = np.zeros(groups, dtype=object)
    np.add.at(projected, group, (weights * a / norm[group]) * fluctuations)
    u_out = u + projected - mixing @ (c_out - c)
    residual = (means - u[group] - correction) * root
    indicator = np.zeros((points, groups))
    indicator[np.arange(points), group] = a
    covariance = np.asarray(gv.evalcov(flat), dtype=float)
    quality = projected_quality(float(residual @ residual), np.hstack([indicator, columns]) * root[:, None],
                                covariance * root[:, None] * root[None, :])
    per_term = len(powers)
    coefficients = tuple(tuple(c_out[j * per_term:(j + 1) * per_term]) for j in range(len(terms)))
    solutions = {}
    for i, bare in enumerate(order):
        channel = prepared[bare]
        rows = slice(int(starts[i]), int(starts[i + 1]))
        own = slice(int(offsets[i]), int(offsets[i + 1]))
        time_chi2 = np.zeros(channel.groups)
        np.add.at(time_chi2, channel.group, residual[rows] ** 2)
        try:
            conditional = projected_quality(float(residual[rows] @ residual[rows]), indicator[rows, own] * root[rows, None],
                                            channel.covariance * root[rows, None] * root[None, rows])
        except FitError as error:
            failures[bare] = str(error)
            continue
        solutions[bare] = JointVolumeSolution(model, tuple(float(t) for t in channel.times), tuple(u_out[own]), terms,
                                              coefficients, channel.reference, None, "off", conditional,
                                              tuple(float(v) for v in time_chi2), len(channel.means), (centre, scale))
    if not solutions:
        raise FitError("no bare coupling could be fitted: " + "; ".join(sorted(set(failures.values()))))
    return JointVolumeShared(solutions, terms, coefficients, centre, scale, (low, high), quality, shared, failures)


def select_points(config: JointVolumeFit, flow_time: float, coordinates: Sequence[float]) -> tuple[int, ...]:
    """Indices of the volumes that enter at one flow time (the smearing cut); empty if too few remain."""
    keep = tuple(index for index, x in enumerate(coordinates)
                 if config.smearing_max is None or np.sqrt(8.0 * flow_time) * x <= config.smearing_max * (1 + 1e-12))
    return keep if len(keep) >= config.minimum_volumes else ()


__all__ = ["JointVolumeFit", "JointVolumeSolution", "JointVolumeFamily", "JointVolumeShared", "SharedCoefficients",
           "fit_joint_volume", "fit_joint_volume_family", "fit_joint_volume_shared", "select_points"]
