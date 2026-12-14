"""Fit quality of a joint continuum fit, resolved by flow time.

The diagonal-weight joint loss is a sum over points, L = sum_i (rx_i^2 + ry_i^2), and its
null distribution is the generalized chi-square of the projected source covariance in the
per-point residual coordinates (fitting._uncorrelated_joint; covariance.projected_quality
and smoother_quality). Restricting both to the points at one flow time gives an exact
L_t, E[L_t] and Q_t, with every correlation between ensembles and operators at that time.

Flow times are strongly correlated, so the Q_t are not independent tests. One set of
draws of the full residual vector gives their joint null distribution, from which:
  - a look-elsewhere-corrected global p: the probability that the smallest Q_t over all
    flow times is at most the observed smallest;
  - an effective number of independent flow times, the participation ratio of the
    eigenvalues of the correlation matrix of the L_t.
Conditional on the fitted model and, for empirical-Bayes members, the selected prior
hyperparameters, exactly as the fit's own Q.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy import linalg

from ..fitting.polynomial import FitError

if TYPE_CHECKING:
    from ..fitting.joint import JointProblem, JointSolution
    from .joint_average import JointAverageMember, JointAverageResult, JointAveragedCurve


@dataclass(frozen=True)
class TimeQuality:
    """Flow-time-resolved fit quality of one joint fit."""
    label: str
    window: tuple[float, float]
    times: tuple[float, ...]
    loss: tuple[float, ...]
    expected: tuple[float, ...]
    q: tuple[float, ...]
    q_mc_error: tuple[float, ...]
    total_loss: float
    total_expected: float
    total_q: float
    global_p: float               # look-elsewhere-corrected probability of the smallest Q_t
    effective_times: float        # participation ratio of the per-time correlation matrix
    correlation: tuple[tuple[float, ...], ...]
    draws: int
    seed: int

    @property
    def normalized(self) -> np.ndarray:
        return np.asarray(self.loss)/np.asarray(self.expected)


def _residual_null(problem: JointProblem, x: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-point loss and the null covariance of the per-point residual coordinates.

    The same construction, at the same solution, as solve_uncorrelated_joint's quality.
    """
    from ..fitting._uncorrelated_joint import _partials
    n, k = len(problem.x), problem.bound.parameter_count
    bound = problem.bound
    m = bound.gaussian_prior_count
    covariance = problem.covariance
    errors = np.sqrt(np.diag(covariance))
    latent = problem.options.coupling_errors
    if problem.quadrature_weights is not None:
        errors = errors/np.sqrt(np.tile(np.asarray(problem.quadrature_weights), 2 if latent else 1))
    sx, sy = (errors[:n], errors[n:]) if latent else (np.zeros(n), errors)
    root, _ = bound.gaussian_prior
    width = root.shape[1] if m else 0
    prior = np.c_[root, np.zeros((m, k-width))]
    y, fp, fx = _partials(problem, x, p)
    ry = (y - problem.means[-n:])/sy
    rx = (x - problem.means[:n])/sx if latent else np.zeros(n)
    loss = rx**2 + ry**2
    d = np.sqrt(sy**2 + (sx*fx)**2)
    whitened = fp/d[:, None]
    scales = np.linalg.norm(np.vstack((whitened, prior)), axis=0)
    effective = whitened/scales[None, :]
    if latent:
        cxx, cxy, cyy = covariance[:n, :n], covariance[:n, n:], covariance[n:, n:]
        residual_covariance = (cyy + fx[:, None]*cxx*fx[None, :] - fx[:, None]*cxy - cxy.T*fx[None, :])/np.outer(d, d)
    else:
        residual_covariance = covariance/np.outer(d, d)
    if m:
        orthogonal, triangular = linalg.qr(np.vstack((effective, prior/scales[None, :])), mode='economic')
        full = linalg.solve_triangular(triangular, orthogonal.T)
        hat = effective@full[:, :n]
        factor = whitened@(full[:, n:]/scales[:, None])
        residual = np.eye(n) - hat
        null = residual@residual_covariance@residual.T + factor@factor.T
    else:
        u, s, _ = linalg.svd(effective, full_matrices=False)
        u = u[:, :int(np.sum(s > max(effective.shape)*np.finfo(float).eps*s[0]))]
        cu = residual_covariance@u
        null = residual_covariance - cu@u.T - u@cu.T + (u@(u.T@cu))@u.T
    return loss, (null + null.T)/2


def time_quality(problem: JointProblem, solution: JointSolution, *, label: str = '', window: tuple[float, float] = (0., 0.),
                 draws: int = 16384, seed: int = 20261022) -> TimeQuality:
    """Flow-time-resolved quality of one solved joint problem."""
    if solution.hyperparameters:
        from ..fitting.empirical_bayes import with_prior
        names = problem.bound.model.continuum.hyperparameter_names
        values = dict(solution.hyperparameters)
        problem = with_prior(problem, **{n: values[n] for n in names})
    x = solution.fitted_coordinates if problem.options.coupling_errors else problem.x
    if x is None:
        raise FitError('the solution does not carry its fitted latent couplings')
    if solution.positive is not None:
        from ..fitting.positive_joint import positive_time_quality
        return positive_time_quality(problem,solution,label=label,window=window,draws=draws,seed=seed)
    loss, null = _residual_null(problem, np.asarray(x, float), np.asarray(solution.means, float))
    if solution.quality is not None and not np.isclose(loss.sum(), solution.quality.statistic, rtol=1e-6, atol=1e-10):
        raise FitError(f'per-point losses ({loss.sum():.8g}) do not reproduce the fit statistic ({solution.quality.statistic:.8g})')
    eigenvalues, vectors = linalg.eigh(null)
    tolerance = 128*len(null)*np.finfo(float).eps*max(1., float(np.max(np.abs(eigenvalues))))
    if eigenvalues[0] < -tolerance:
        raise FitError(f'null covariance is not positive semidefinite: {eigenvalues[0]:.3g}')
    keep = eigenvalues > tolerance
    root = vectors[:, keep]*np.sqrt(eigenvalues[keep])
    times = np.unique(problem.times)
    groups = [np.flatnonzero(problem.times == t) for t in times]
    indicator = np.zeros((len(null), len(times)))
    for j, g in enumerate(groups):
        indicator[g, j] = 1.
    observed = loss@indicator
    expected = np.array([np.trace(null[np.ix_(g, g)]) for g in groups])
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, len(times)))
    for start in range(0, draws, 1024):
        z = rng.standard_normal((min(1024, draws - start), root.shape[1]))
        samples[start:start + len(z)] = ((z@root.T)**2)@indicator
    return summarize_time_quality(times,observed,expected,samples,label=label,window=window,seed=seed)


def summarize_time_quality(times,observed,expected,samples,*,label,window,seed):
    """Common per-time tails and look-elsewhere correction from shared null draws."""
    draws=len(samples)
    exceed = samples >= observed[None, :]
    q = exceed.mean(axis=0)
    total = float(np.mean(samples.sum(axis=1) >= observed.sum()))
    # Each draw's own per-time Q, from the empirical marginals; the smallest over times.
    order = np.argsort(samples, axis=0)
    ranks = np.empty_like(order)
    for j in range(len(times)):
        ranks[order[:, j], j] = np.arange(draws)
    draw_q = (draws - ranks)/draws
    global_p = float(np.mean(draw_q.min(axis=1) <= q.min()))
    correlation = np.corrcoef(samples, rowvar=False) if len(times) > 1 else np.ones((1, 1))
    spectrum = np.clip(linalg.eigvalsh(correlation), 0., None)
    effective = float(spectrum.sum()**2/np.sum(spectrum**2))
    return TimeQuality(label, tuple(window), tuple(map(float, times)), tuple(map(float, observed)),
                       tuple(map(float, expected)), tuple(map(float, q)),
                       tuple(float(np.sqrt(v*(1-v)/draws)) for v in q),
                       float(observed.sum()), float(expected.sum()), total, global_p, effective,
                       tuple(tuple(map(float, row)) for row in correlation), draws, seed)


def member_problem(result: JointAverageResult, curve: JointAveragedCurve, member: JointAverageMember) -> JointProblem:
    """Rebuild the problem one member of a joint average was fitted to."""
    from .joint import _prepare
    config = result.configuration
    region = next(r for r in config.regions if r.name == curve.region)
    average = region.model or config.model
    window = member.window
    explicit = None if config.flow_times is None else tuple(t for t in config.flow_times if window[0] <= t <= window[1])
    member_config = replace(config, model=average.models[0], regions=(replace(region, model=None),), times=window,
                            flow_times=explicit, time_measure=average.measure, verbosity=0)
    tasks, metadata, _ = _prepare(result.source, member_config, result.theory)
    for task, meta in zip(tasks, metadata):
        if meta[0] == (curve.region, curve.flow, curve.observable):
            return replace(task, bound=member.bound)
    raise FitError('could not rebuild the member problem for this curve')


def joint_quality_by_time(result: JointAverageResult, curve: JointAveragedCurve, members: list[JointAverageMember], *,
                          draws: int = 16384, seed: int = 20261022) -> list[TimeQuality]:
    """Flow-time-resolved quality of the given members (refitted; must reproduce their stored means)."""
    from . import joint_average
    out = []
    for member in members:
        problem = member_problem(result, curve, member)
        solution = joint_average.solve_joint(problem)
        if isinstance(solution, str):
            raise FitError(f'refit failed: {solution}')
        if not np.allclose(solution.means, member.evidence.means, rtol=1e-6, atol=1e-9):
            raise FitError('refit does not reproduce the stored member; time-resolved quality would be for another fit')
        continuum = getattr(member.bound.model.continuum, 'pole_scale', None)
        artifacts = member.bound.model.artifacts
        degree = getattr(artifacts, 'degree', None) or max(getattr(artifacts, 'coupling_powers', (0,)))
        label = f'c={continuum:g}, cutoff degree {degree}, [{member.window[0]:g}, {member.window[1]:g}]' if continuum else f'[{member.window[0]:g}, {member.window[1]:g}]'
        out.append(time_quality(problem, solution, label=label, window=member.window, draws=draws, seed=seed))
    return out
