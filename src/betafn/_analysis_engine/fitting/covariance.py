"""Declared fit weights; original covariance always supplies error propagation.

General-weight goodness of fit: Bruno & Sommer, CPC 285 (2023) 108643,
https://doi.org/10.1016/j.cpc.2022.108643, Eqs. (2.13), (2.18).
RBF correlation regression reproduces ContinuousBetaFunction's grid search;
this is a working weight model, not an inferred replacement sampling law.
Shifted errors: Hasenfratz et al., https://doi.org/10.1103/PhysRevD.108.014502,
Sec. III E. A coherent +/-sigma shift is not a covariance or a universal bound.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import TypeAlias
import numpy as np
from scipy import linalg
from scipy.stats import chi2
from .polynomial import FitError
from .interpolation_fit import whitening


@dataclass(frozen=True)
class FullCovariance:
    """Unmodified empirical covariance; reject numerically singular weights."""


@dataclass(frozen=True)
class UncorrelatedFit:
    """Diagonal fit weights; full source covariance in errors and fit quality.

    Bruno/Sommer, DOI 10.1016/j.cpc.2022.108643, Eqs. (2.13), (2.18),
    Appendix A (A.2)-(A.3). Weights/covariance estimates are held fixed.
    No coherent-shift refits or independent replacement GVars are introduced.
    """


@dataclass(frozen=True)
class RBFCovariance:
    """Product RBF plus nugget, fit to empirical off-diagonal correlations.

    Coordinates are log(t/a²), and (for joint fits) measured g². Lengths
    are in those units. None fits lengths on the legacy logarithmic grid.
    None nugget fits its amplitude with the declared floor. Hyperparameters
    are held fixed for propagation; vary them explicitly to assess sensitivity.
    """
    lengths: tuple[float, ...] | None = None
    nugget: float | None = None
    nugget_floor: float = .001
    scan_points: int = 25

    def __post_init__(self) -> None:
        if self.lengths is not None:
            object.__setattr__(self, 'lengths', tuple(self.lengths))
            if not self.lengths or not np.all(np.isfinite(self.lengths)) or min(self.lengths) <= 0:
                raise ValueError('RBF lengths must be positive and finite')
        if not 0 < self.nugget_floor <= 1:
            raise ValueError('nugget_floor must lie in (0,1]')
        if self.nugget is not None and not self.nugget_floor <= self.nugget <= 1:
            raise ValueError('nugget must lie between nugget_floor and one')
        if isinstance(self.scan_points, bool) or not isinstance(self.scan_points, int) or self.scan_points < 2:
            raise ValueError('scan_points must be an integer >= 2')


@dataclass(frozen=True)
class ShiftedErrors:
    """Diagonal fit weights plus separately reported coherent +/-sigma refits.

    The GVar estimate retains its original statistical covariance. The paper's
    shifted half-difference is a separate diagnostic, never an invented GVar.
    """


CovariancePolicy: TypeAlias = FullCovariance | UncorrelatedFit | RBFCovariance | ShiftedErrors


@dataclass(frozen=True)
class WeightEvidence:
    policy: str
    lengths: tuple[tuple[float, ...], ...] = ()
    nuggets: tuple[float, ...] = ()
    correlation_losses: tuple[float, ...] = ()
    negative_correlation_fraction: float = 0.


@dataclass(frozen=True)
class FitQuality:
    """Conditional fit evidence; covariance_condition describes the WEIGHT correlation matrix."""
    statistic: float
    residual_dof: int
    expected_statistic: float
    q_value: float
    q_mc_error: float
    q_method: str
    covariance_condition: float
    design_condition: float
    q_samples: int = 0
    q_exceedances: int | None = None
    null_min_eigenvalue: float = 0.
    null_roundoff_tolerance: float = 0.
    null_roundoff_modes: int = 0
    # Directly evaluated tr(W H C) for a non-projecting linear smoother. None
    # means the projector identity tr(W H C) = tr(W C) - E[loss] applies.
    fitted_optimism: float | None = None

    @property
    def normalized_statistic(self) -> float:
        """Bruno/Sommer chi² / E[chi²], not chi² divided by nominal N-p."""
        if self.expected_statistic <= 0:
            return float('inf') if self.statistic else float('nan')
        return self.statistic / self.expected_statistic

    @property
    def q_description(self) -> str:
        if self.q_samples and self.q_exceedances == 0:
            upper = -np.expm1(np.log(.05) / self.q_samples)
            return f'<{upper:.4g} (95% Monte Carlo upper limit; 0/{self.q_samples})'
        return f'{self.q_value:.5g} (MC error {self.q_mc_error:.3g})'


def validate_policy(policy: CovariancePolicy) -> None:
    if not isinstance(policy, (FullCovariance, UncorrelatedFit, RBFCovariance, ShiftedErrors)):
        raise ValueError('covariance must be FullCovariance, UncorrelatedFit, RBFCovariance, or ShiftedErrors')


def weight_covariance(covariance: np.ndarray, coordinates: np.ndarray,
                      policy: CovariancePolicy, blocks: np.ndarray | None = None
                      ) -> tuple[np.ndarray, WeightEvidence]:
    validate_policy(policy)
    covariance = np.asarray(covariance, dtype=float)
    if not np.all(np.isfinite(covariance)) or np.any(np.diag(covariance) <= 0):
        raise FitError('finite positive input variances required')
    if isinstance(policy, FullCovariance):
        return covariance, WeightEvidence('full')
    if isinstance(policy, UncorrelatedFit):
        return np.diag(np.diag(covariance)), WeightEvidence('uncorrelated weights; full source covariance in errors and Q')
    if isinstance(policy, ShiftedErrors):
        return np.diag(np.diag(covariance)), WeightEvidence('shifted; diagonal weights')
    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 2 or len(coordinates) != len(covariance) or not np.all(np.isfinite(coordinates)):
        raise FitError('kernel coordinates must be a finite matrix aligned with observations')
    if policy.lengths is not None and len(policy.lengths) != coordinates.shape[1]:
        raise FitError('one RBF length is required per coordinate dimension')
    labels = np.zeros(len(covariance), dtype=int) if blocks is None else np.asarray(blocks)
    result = np.zeros_like(covariance)
    lengths_used: list[tuple[float, ...]] = []
    nuggets: list[float] = []
    losses: list[float] = []
    negative, total = 0, 0
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        c = covariance[np.ix_(indices, indices)]
        errors = np.sqrt(np.diag(c))
        empirical = c / np.outer(errors, errors)
        off = ~np.eye(len(indices), dtype=bool)
        target = empirical[off]
        negative += int(np.sum(target < 0)); total += len(target)
        distances = coordinates[indices, None, :] - coordinates[None, indices, :]
        grids: list[np.ndarray] = []
        for dimension in range(coordinates.shape[1]):
            positive = np.abs(distances[:, :, dimension][off])
            positive = positive[positive > 0]
            grids.append(np.array([policy.lengths[dimension]]) if policy.lengths is not None else
                         np.geomspace(.5*positive.min(), 4*positive.max(), policy.scan_points)
                         if len(positive) else np.array([1.]))
        best: tuple[float, tuple[float, ...], float, np.ndarray] | None = None
        for lengths in product(*grids):
            kernel = np.exp(-.5*np.sum((distances/np.asarray(lengths))**2, axis=2))
            k = kernel[off]
            amplitude = (float(k@target)/float(k@k) if k@k > 0 else 0.)
            amplitude = float(np.clip(amplitude, 0., 1-policy.nugget_floor)) if policy.nugget is None else 1-policy.nugget
            loss = float(np.sum((amplitude*k-target)**2))
            if best is None or loss < best[0]:
                best = loss, tuple(float(x) for x in lengths), amplitude, kernel
        assert best is not None
        loss, lengths, amplitude, kernel = best
        correlation = amplitude*kernel + (1-amplitude)*np.eye(len(indices))
        result[np.ix_(indices, indices)] = correlation*np.outer(errors, errors)
        lengths_used.append(lengths); nuggets.append(1-amplitude); losses.append(loss)
    return result, WeightEvidence('RBF weights; original covariance propagated', tuple(lengths_used),
                                 tuple(nuggets), tuple(losses), negative/total if total else 0.)


def quality(residual: np.ndarray, jacobian: np.ndarray, transform: np.ndarray,
            covariance: np.ndarray, policy: CovariancePolicy, condition: float,
            *, draws: int = 32768, seed: int = 20261022) -> FitQuality:
    """Gaussian tangent-model null; conditional on estimated covariance/weights.

    Full GLS has the ordinary chi-square law. Other weights use the positive
    spectrum of the projected ORIGINAL covariance, not nominal chi2.sf.
    This does not calibrate finite-MCMC covariance estimation or nonlinear bias.
    """
    u, s, _ = linalg.svd(jacobian, full_matrices=False)
    rank = int(np.sum(s > max(jacobian.shape)*np.finfo(float).eps*s[0])) if len(s) else 0
    if rank != jacobian.shape[1]:
        raise FitError('rank-deficient fit design')
    dof = len(residual)-rank
    if dof <= 0:
        raise FitError('positive residual degrees of freedom required')
    statistic = float(residual@residual)
    design_condition = float(s[0]/s[-1]) if len(s) else 1.
    if isinstance(policy, FullCovariance):
        return FitQuality(statistic,dof,float(dof),float(chi2.sf(statistic,dof)),0.,
                          'chi-square; covariance treated as known',condition,design_condition)
    transformed = transform@covariance@transform.T
    return projected_quality(statistic, jacobian, transformed, condition,
                             draws=draws, seed=seed)


def projected_quality(statistic: float, jacobian: np.ndarray, covariance: np.ndarray,
                      condition: float = 1., *, draws: int = 32768,
                      seed: int = 20261022, roundoff_bound: float = 0.) -> FitQuality:
    """General-weight null in residual coordinates; accepts singular covariance.

    An exact elimination of nuisance-coordinate directions may precede this
    function. The remaining residuals/design/covariance must use the SAME
    orthonormal residual transformation. No statistical eigenvalue cut is used.
    """
    u, s, _ = linalg.svd(jacobian, full_matrices=False)
    rank = int(np.sum(s > max(jacobian.shape)*np.finfo(float).eps*s[0])) if len(s) else 0
    if rank != jacobian.shape[1]:
        raise FitError('rank-deficient fit design')
    dof = len(covariance) - rank
    if dof <= 0:
        raise FitError('positive residual degrees of freedom required')
    design_condition = float(s[0]/s[-1]) if len(s) else 1.
    # (I-U U') C (I-U U'), using only small-parameter matrix products.
    cu = covariance@u
    null_cov = covariance - cu@u.T - u@cu.T + (u@(u.T@cu))@u.T
    eigenvalues = linalg.eigvalsh((null_cov+null_cov.T)/2)
    # Projection can remove the largest covariance modes. Backward error is
    # measured against the input matrix, not the much smaller projected one.
    # An orthonormal nuisance elimination may supply its pre-elimination bound.
    tolerance = max(roundoff_bound, 128*len(eigenvalues)*np.finfo(float).eps
                    *max(1., float(linalg.norm(covariance, np.inf))))
    if min(eigenvalues) < -tolerance:
        raise FitError(f'input covariance is not positive semidefinite: residual eigenvalue {min(eigenvalues):.6g}, roundoff tolerance {tolerance:.6g}')
    minimum = float(min(eigenvalues))
    roundoff_modes = int(np.count_nonzero(eigenvalues <= tolerance))
    eigenvalues = eigenvalues[eigenvalues > tolerance]
    q, exceed = _generalized_chi_square(eigenvalues, statistic, draws, seed)
    return FitQuality(statistic,dof,float(np.sum(eigenvalues)),q,float(np.sqrt(q*(1-q)/draws)),
                      f'generalized chi-square Gaussian tangent null; {exceed}/{draws}, seed={seed}',
                      condition,design_condition,draws,exceed,minimum,tolerance,roundoff_modes)


def _generalized_chi_square(eigenvalues: np.ndarray, statistic: float, draws: int, seed: int) -> tuple[float, int]:
    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0,draws,1024):
        z = rng.normal(size=(min(1024,draws-start),len(eigenvalues)))
        exceed += int(np.sum(z**2@eigenvalues >= statistic))
    return exceed/draws, exceed


def smoother_quality(statistic: float, hat: np.ndarray | None, prior_factor: np.ndarray,
                     covariance: np.ndarray, nominal_dof: int, *, saturated_trace: float = 0.,
                     draws: int = 32768, seed: int = 20261022, roundoff_bound: float = 0.,
                     smoother_factors: tuple[np.ndarray, np.ndarray] | None = None) -> FitQuality:
    """General-weight null for a linear smoother whose fit includes a Gaussian prior block.

    In whitened residual coordinates the fitted values are H y, with H the
    (non-projecting) smoother matrix. Under the prior-plus-noise marginal law
    the residual r = (I-H) y has covariance Z Z^T + (I-H) C (I-H)^T, where
    Z = (I-H) F R^-1 carries the prior covariance K = F (R^T R)^-1 F^T of the
    modelled function and C is the sampling covariance. Z is passed directly:
    for an augmented least-squares smoother Z = X A^-1 [R^T; 0], the fitted
    values' response to the prior pseudo-observations, which stays accurate
    when K itself spans many orders of magnitude. Its generalized chi-square
    spectrum supplies Q and the expected statistic.

    The optimism is tr(W H C) over ALL fitted observations (Mallows/SURE form):
    tr(H C) in these residual coordinates plus `saturated_trace`, the weighted
    covariance of coordinates the fit reproduces exactly (eliminated latent
    couplings). That is the same quantity the projector identity
    tr(W H C) = tr(W C) - E[loss] yields for flat-prior members, so scores
    stay comparable; the identity itself fails for a penalized smoother.
    C never appears inverted. ``smoother_factors=(A, B)`` supplies H=A B
    without forming the dense hat matrix. Expanding (I-H) C (I-H)^T
    then costs O(n^2 k), rather than dense cubic matrix products. This is
    exact algebra with no approximation or mode truncation (toolkit optimization).
    """
    n = len(covariance)
    if prior_factor.ndim != 2 or prior_factor.shape[0] != n:
        raise FitError('smoother, prior factor and sampling covariance must share one residual space')
    if smoother_factors is None:
        if hat is None or hat.shape != (n, n):
            raise FitError('smoother must share the sampling covariance residual space')
    else:
        left, right = smoother_factors
        if (hat is not None or left.ndim != 2 or right.ndim != 2
                or left.shape[0] != n or right.shape != (left.shape[1], n)):
            raise FitError('smoother factors must multiply to the sampling covariance residual space')
    if nominal_dof <= 0:
        raise FitError('positive nominal residual degrees of freedom required')
    if smoother_factors is None:
        residual = np.eye(n)-hat
        null_cov = prior_factor@prior_factor.T+residual@covariance@residual.T
        trace_hat = float(np.trace(hat))
        trace_hc = float(np.trace(hat@covariance))
    else:
        hc = right@covariance
        ch = covariance@right.T
        null_cov = (covariance-left@hc-ch@left.T
                    +(left@(right@ch))@left.T+prior_factor@prior_factor.T)
        trace_hat = float(np.einsum('ij,ji->', left, right))
        trace_hc = float(np.einsum('ij,ji->', left, hc))
    eigenvalues = linalg.eigvalsh((null_cov+null_cov.T)/2)
    tolerance = max(roundoff_bound, 128*n*np.finfo(float).eps*max(1., float(linalg.norm(covariance, np.inf))))
    if min(eigenvalues) < -tolerance:
        raise FitError(f'marginal covariance is not positive semidefinite: residual eigenvalue {min(eigenvalues):.6g}, roundoff tolerance {tolerance:.6g}')
    minimum = float(min(eigenvalues))
    roundoff_modes = int(np.count_nonzero(eigenvalues <= tolerance))
    eigenvalues = eigenvalues[eigenvalues > tolerance]
    q, exceed = _generalized_chi_square(eigenvalues, statistic, draws, seed)
    if not np.isfinite(saturated_trace) or saturated_trace < -tolerance:
        raise FitError('saturated-coordinate trace must be finite and nonnegative')
    effective = n-trace_hat
    optimism = trace_hc+max(0., float(saturated_trace))
    return FitQuality(statistic,nominal_dof,float(np.sum(eigenvalues)),q,float(np.sqrt(q*(1-q)/draws)),
                      f'generalized chi-square Gaussian-process marginal null; effective residual dof {effective:.4g}; '
                      f'{exceed}/{draws}, seed={seed}',
                      1.,1.,draws,exceed,minimum,tolerance,roundoff_modes,optimism)
