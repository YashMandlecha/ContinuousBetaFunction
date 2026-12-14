"""Correlated polynomial least squares with parent-owned uncertainty dependencies.

Sources. Generalized (full-covariance) least squares, Aitken, Proc. R. Soc. Edinburgh 55
(1936) 42–48, https://doi.org/10.1017/S0370164600014346; the fit's linear response to the input GVars, which keeps parent-owned
ancestry, is the same linearization as Bruno and Sommer, Comput. Phys. Commun. 285 (2023)
108643, https://doi.org/10.1016/j.cpc.2022.108643, Appendix A, with the full covariance as
weight. No priors, regularization or chi² rescaling (invariant 5).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import gvar as gv
import numpy as np
from scipy import linalg
from scipy.special import k0
from scipy.stats import chi2 as chi_squared

from betafn._analysis_engine.core.errors import ConfigurationError
from ..execution import ordered_map


class FitError(ValueError):
    """Inputs cannot support the declared fit."""


@dataclass(frozen=True)
class PolynomialModel:
    """Constant intercept plus powers lowest_power through highest_power.

    (1, 1): c0+c1*x. (4, 4): c0+c4*x**4. (1, 3): a full cubic.
    (0, 0) is a constant model. The intercept is included exactly once.
    """

    lowest_power: int = 1
    highest_power: int = 1

    def __post_init__(self) -> None:
        if any(isinstance(power, bool) or not isinstance(power, int) or power < 0
               for power in (self.lowest_power, self.highest_power)):
            raise ConfigurationError("polynomial powers must be non-negative integers")
        if self.lowest_power > self.highest_power:
            raise ConfigurationError("lowest_power must not exceed highest_power")

    @property
    def powers(self) -> tuple[int, ...]:
        return tuple(sorted({0, *range(self.lowest_power, self.highest_power + 1)}))

    @property
    def log_powers(self) -> tuple[int, ...]:
        """Powers that also appear multiplied by ln x; none for a plain polynomial."""
        return ()

    @property
    def parameter_count(self) -> int:
        return len(self.powers) + len(self.log_powers)

    def fit(self, x: Sequence[float], y: Sequence[gv.GVar]) -> PolynomialFit:
        result = fit_many(((self, tuple(x), tuple(y)),), workers=1)[0]
        if isinstance(result, FitError):
            raise result
        return result


@dataclass(frozen=True)
class LogPolynomialModel(PolynomialModel):
    """Polynomial whose non-constant powers also carry a logarithm.

    c0 + sum over p = lowest_power..highest_power of (c_p + d_p ln x) x^p, with p >= 1 so that the
    value at x = 0 is the intercept c0. Coefficients are ordered (c0, c_p..., d_p...).

    (2, 2): c0 + (c2 + d2 ln x) x^2 in x = a/L is the finite-volume form of a two-dimensional model
    at a critical point with a marginal operator: at fixed flow time the correction is
    (b + b' ln(t/L^2)) t/L^2 (operator of dimension 2 with a multiplicative logarithm; for the XY
    class see Pelissetto and Vicari, Phys. Rev. E 87 (2013) 032105, Sec. III, on L^-2 ln^q L terms).
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.lowest_power < 1:
            raise ConfigurationError("a logarithmic term requires powers of at least one")

    @property
    def log_powers(self) -> tuple[int, ...]:
        return tuple(range(self.lowest_power, self.highest_power + 1))


@dataclass(frozen=True)
class PowerTermsModel(PolynomialModel):
    """Constant plus explicitly listed powers, some of them also multiplied by ln x.

    c0 + sum over p in ``plain`` of c_p x^p + sum over p in ``logs`` of d_p x^p ln x; coefficients
    are ordered (c0, c_p..., d_p...). ``PowerTermsModel(plain=(2, 4), logs=(2,))`` in x = a/L is the
    two-dimensional critical form c0 + (c2 + d2 ln x) x^2 with the next even power, c4 x^4. Every
    power is positive, so the value at x = 0 is c0. Powers may be non-integer: a critical point
    whose leading finite-volume correction comes from an operator of dimension X has a term x^X.
    Give the powers by keyword.
    """

    plain: tuple[float, ...] = (2,)
    logs: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        plain, logs = tuple(self.plain), tuple(self.logs)
        for name, values in (("plain", plain), ("logs", logs)):
            if any(isinstance(p, bool) or not isinstance(p, (int, float)) or not np.isfinite(p) or p <= 0 for p in values):
                raise ConfigurationError(f"{name} powers must be positive numbers")
            if len(set(values)) != len(values):
                raise ConfigurationError(f"{name} powers must be distinct")
        if not plain:
            raise ConfigurationError("PowerTermsModel needs at least one plain power")
        object.__setattr__(self, "plain", tuple(sorted(plain)))
        object.__setattr__(self, "logs", tuple(sorted(logs)))
        object.__setattr__(self, "lowest_power", min(plain + logs))
        object.__setattr__(self, "highest_power", max(plain + logs))

    @property
    def powers(self) -> tuple[int, ...]:
        return (0, *self.plain)

    @property
    def log_powers(self) -> tuple[int, ...]:
        return self.logs


@lru_cache(maxsize=1)
def _torus_damping_spline():
    """Cubic spline of ln D(z) on 0 <= z <= 60 for massive_torus_damping.

    With K_0(z r) = (1/2) int_0^inf (d tau / tau) exp(-z^2 tau - r^2 / (4 tau)),
        sum over n != 0 of K_0(z |n|) = (1/2) int d(ln tau) exp(-z^2 tau) [theta(tau)^2 - 1],
    theta(tau) = sum over integers n of exp(-n^2 / (4 tau)) = sqrt(4 pi tau) sum_k exp(-4 pi^2 k^2 tau)
    (Poisson; used for tau >= 1/(4 pi)). The integrand is smooth and positive, so the quadrature in
    ln tau holds at every z, including z -> 0 where the direct sum converges slowly.
    """
    from scipy.interpolate import CubicSpline

    z = np.concatenate(([0.0], np.geomspace(1e-3, 60.0, 900)))
    log_tau = np.linspace(np.log(1e-4), np.log(1e9), 26001)
    tau = np.exp(log_tau)
    n = np.arange(1, 400)
    small = tau < 1.0 / (4 * np.pi)
    theta = np.empty_like(tau)
    theta[small] = 1.0 + 2.0 * np.exp(-n[None, :] ** 2 / (4.0 * tau[small, None])).sum(axis=1)
    theta[~small] = np.sqrt(4 * np.pi * tau[~small]) * (
        1.0 + 2.0 * np.exp(-4 * np.pi ** 2 * n[None, :40] ** 2 * tau[~small, None]).sum(axis=1))
    weight = theta ** 2 - 1.0
    values = np.ones_like(z)
    step = log_tau[1] - log_tau[0]
    for index in range(1, len(z)):
        integrand = np.exp(-z[index] ** 2 * tau) * weight
        values[index] = z[index] ** 2 / (4 * np.pi) * (integrand.sum() - 0.5 * (integrand[0] + integrand[-1])) * step
    return CubicSpline(z, np.log(values), bc_type=((1, 0.0), "not-a-knot"))


def massive_torus_damping(z, derivative: bool = False):
    """D(z) = (z^2 / 2 pi) sum over n in Z^2, n != 0, of K_0(z |n|), with D(0) = 1; or dD/dz.

    Finite-volume effects of a two-dimensional field with correlation length xi on a torus of size L
    come from its periodic images. For a free massive field the propagator of the images, expanded
    to second order in the separation r, is (r^2 / 4 L^2) D(L / xi): the coefficient of the leading
    r^2 / L^2 (after flow, t / L^2) correction is the massless one times D. D(0) = 1 (critical),
    D(1) = 0.77, D(3) = 0.26, D(6) = 0.03, D ~ z^(3/2) exp(-z) for large z (massive: no correction).
    Used as a damping factor that takes a finite-volume model continuously from the critical form to
    none. It is exact for a free field only; for an interacting model it is an ansatz for the crossover.
    Evaluated from a spline on 0 <= z <= 60 and set to zero beyond (D(60) < 1e-22).
    """
    spline = _torus_damping_spline()
    z = np.asarray(z, dtype=float)
    if np.any(np.isnan(z)) or np.any(z < 0):
        raise FitError("damping argument must be non-negative")
    inside = z <= spline.x[-1]
    clipped = np.where(inside, z, spline.x[-1])
    value = np.where(inside, np.exp(spline(clipped)), 0.0)
    if derivative:
        return value * np.where(inside, spline(clipped, 1), 0.0)
    return value


@dataclass(frozen=True)
class DampedVolumeModel:
    """A polynomial (or log-polynomial) in x = a/L whose non-constant terms carry D(L / length).

    length is a correlation length in lattice units; infinity means no damping. The constant
    (infinite-volume) term is never damped.
    """

    base: PolynomialModel
    length: float

    def __post_init__(self) -> None:
        if not isinstance(self.base, PolynomialModel):
            raise ConfigurationError("DampedVolumeModel wraps a PolynomialModel")
        if not self.length > 0:
            raise ConfigurationError("damping length must be positive (infinity for none)")

    @property
    def powers(self) -> tuple[int, ...]:
        return self.base.powers

    @property
    def log_powers(self) -> tuple[int, ...]:
        return self.base.log_powers

    @property
    def parameter_count(self) -> int:
        return self.base.parameter_count

    def factor(self, coordinates) -> np.ndarray:
        """Damping of the non-constant terms at the coordinates a/L."""
        x = np.asarray(coordinates, dtype=float)
        if np.isinf(self.length):
            return np.ones_like(x)
        with np.errstate(divide="ignore"):
            return massive_torus_damping(np.where(x > 0, 1.0 / (x * self.length), np.inf))


def model_design(model, x) -> np.ndarray:
    """Columns of a volume model at coordinates x, in coefficient order (powers, then log powers).

    Handles x = 0 (a term x^p ln x with p >= 1 vanishes there) and the damping of a
    ``DampedVolumeModel``; the constant column is never damped.
    """
    x = np.asarray(x, dtype=float)
    powers = np.asarray(model.powers)
    design = x[:, None] ** powers
    if model.log_powers:
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), 0.0)
        design = np.hstack([design, x[:, None] ** np.asarray(model.log_powers) * logs[:, None]])
    if hasattr(model, "factor"):
        factor = np.where(x > 0, model.factor(np.where(x > 0, x, 1.0)), 1.0)
        damped = np.concatenate([powers != 0, np.ones(len(model.log_powers), dtype=bool)])
        design[:, damped] *= factor[:, None]
    return design


@dataclass(frozen=True)
class PolynomialCurve:
    """Correlated polynomial curve, also usable for derivatives of fitted curves."""

    model: PolynomialModel
    coordinates: tuple[float, ...]
    values: tuple[gv.GVar, ...]
    coefficients: tuple[gv.GVar, ...]

    @property
    def domain(self) -> tuple[float, float]:
        return self.coordinates[0], self.coordinates[-1]

    def evaluate(self, x: float) -> gv.GVar:
        if not np.isfinite(x):
            raise FitError("polynomial evaluation coordinate must be finite")
        value = self.coefficients[0]
        damping = float(self.model.factor([x])[0]) if hasattr(self.model, "factor") and x != 0 else 1.0
        for power, coefficient in zip(self.model.powers[1:], self.coefficients[1:]):
            value = value + coefficient * x**power * damping
        if self.model.log_powers and x != 0:
            if x < 0:
                raise FitError("a logarithmic term is undefined at a negative coordinate")
            for power, coefficient in zip(self.model.log_powers, self.coefficients[len(self.model.powers):]):
                value = value + coefficient * x**power * np.log(x) * damping
        if not np.isfinite(gv.mean(value)) or not np.isfinite(gv.sdev(value)):
            raise FitError("non-finite polynomial evaluation")
        return value


@dataclass(frozen=True)
class PolynomialFit(PolynomialCurve):
    """Parameters aligned with model.powers and unregularized GLS evidence."""

    chi2: float
    dof: int
    q_value: float | None
    covariance_condition: float
    design_condition: float


@dataclass(frozen=True)
class _Problem:
    powers: tuple[int, ...]
    coordinates: np.ndarray
    means: np.ndarray
    covariance: np.ndarray
    log_powers: tuple[int, ...] = ()
    factor: np.ndarray | None = None        # multiplies every non-constant column (DampedVolumeModel)


@dataclass(frozen=True)
class _Solution:
    weights: np.ndarray
    chi2: float
    dof: int
    q_value: float | None
    covariance_condition: float
    design_condition: float


FitRequest = tuple[PolynomialModel, tuple[float, ...], tuple[gv.GVar, ...]]


def _prepare(request: FitRequest) -> _Problem:
    model, x, values = request
    coordinates = np.asarray(x, dtype=float)
    if coordinates.ndim != 1 or len(coordinates) != len(values) or len(values) < model.parameter_count:
        raise FitError(f"powers {model.powers} requires at least {model.parameter_count} points with matching values")
    if not np.all(np.isfinite(coordinates)) or np.any(np.diff(coordinates) <= 0):
        raise FitError("fit coordinates must be finite, unique, and strictly increasing")
    if any(not isinstance(value, gv.GVar) for value in values):
        raise FitError("fit values must be correlated estimates (gvar.GVar)")
    if model.log_powers and np.any(coordinates <= 0):
        raise FitError("a logarithmic term requires strictly positive coordinates")
    return _Problem(model.powers, coordinates, np.asarray(gv.mean(values)), np.asarray(gv.evalcov(values)),
                    model.log_powers, model.factor(coordinates) if hasattr(model, "factor") else None)


def _solve(problem: _Problem | str) -> _Solution | str:
    """Worker boundary: every input and output is numerical, never a GVar."""
    if isinstance(problem, str):
        return problem
    try:
        coordinates, means, covariance = problem.coordinates, problem.means, problem.covariance
        if not np.all(np.isfinite(means)) or not np.all(np.isfinite(covariance)):
            raise FitError("non-finite fit estimates or covariance")
        if np.any(np.diag(covariance) <= 0):
            raise FitError("fit covariance requires strictly positive variances")
        errors = np.sqrt(np.diag(covariance))
        correlation = covariance / errors[:, None] / errors[None, :]
        eigenvalues = linalg.eigvalsh(correlation)
        tolerance = len(means) * np.finfo(float).eps
        if eigenvalues[0] <= tolerance * eigenvalues[-1]:
            raise FitError("singular fit covariance; no covariance regularization is applied")
        scale = float(np.max(np.abs(coordinates))) or 1.0
        powers = np.asarray(problem.powers + problem.log_powers)
        design = (coordinates[:, None] / scale)**powers
        if problem.log_powers:
            design[:, len(problem.powers):] *= np.log(coordinates)[:, None]
        if problem.factor is not None:
            design[:, powers != 0] *= problem.factor[:, None]
        root = linalg.cholesky(correlation, lower=True)
        whitening = linalg.solve_triangular(root, np.diag(1.0 / errors), lower=True)
        whitened_design = whitening @ design
        weights, _, rank, singular_values = linalg.lstsq(
            whitened_design, whitening, cond=tolerance, lapack_driver="gelsd",
        )
        if rank != len(powers):
            raise FitError("rank-deficient polynomial design")
        residual = whitening @ means - whitened_design @ (weights @ means)
        chi2 = float(residual @ residual)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            factors = scale**powers.astype(float)
            if not np.all(np.isfinite(factors)) or np.any(factors == 0):
                raise FitError("polynomial coordinate scaling exceeds floating-point range")
            weights = weights / factors[:, None]
        if not np.isfinite(chi2) or not np.all(np.isfinite(weights)):
            raise FitError("non-finite polynomial solution")
        dof = len(means) - len(powers)
        return _Solution(weights, chi2, dof, float(chi_squared.sf(chi2, dof)) if dof > 0 else None,
                         float(eigenvalues[-1] / eigenvalues[0]), float(singular_values[0] / singular_values[-1]))
    except (FitError, linalg.LinAlgError) as error:
        return str(error)


def fit_many(requests: Sequence[FitRequest], *, workers: int,
             on_result: Callable[[PolynomialFit | FitError], None] | None = None,
             on_wait: Callable[[], None] | None = None) -> tuple[PolynomialFit | FitError, ...]:
    """Solve batched fits remotely and attach weights to ORIGINAL parent gvars."""
    def problems() -> Sequence[_Problem | str]:
        output: list[_Problem | str] = []
        for request in requests:
            try:
                output.append(_prepare(request))
            except FitError as error:
                output.append(str(error))
        return output

    results: list[PolynomialFit | FitError] = []
    for request, solution in zip(requests, ordered_map(_solve, problems(), workers=workers, batch_size=64,
                                                     on_wait=on_wait)):
        if isinstance(solution, str):
            results.append(FitError(solution))
        else:
            model, x, values = request
            coefficients = tuple(solution.weights @ np.asarray(values, dtype=object))
            if not all(np.all(np.isfinite(array)) for array in (gv.mean(coefficients), gv.sdev(coefficients))):
                results.append(FitError("non-finite polynomial coefficients"))
            else:
                results.append(PolynomialFit(model, tuple(float(v) for v in x), values, coefficients,
                                             solution.chi2, solution.dof, solution.q_value,
                                             solution.covariance_condition, solution.design_condition))
        if on_result is not None:
            on_result(results[-1])
    return tuple(results)
