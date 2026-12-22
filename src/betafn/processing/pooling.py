"""Cross-ensemble (hierarchical, empirical-Bayes) pooling of autocorrelation.

Each ensemble's long-run covariance is estimated from its own history only.
For short histories that estimate is noisy (few effective degrees of freedom
nu), and the fixed-b fold multiplies it by kappa ~ 1 + 2/nu.  Autocorrelation
times, however, vary smoothly with the bare coupling, the volume and the mass,
so other ensembles carry information about the overall *size* of the
autocorrelation inflation of a given ensemble.

Summary statistic (per ensemble i, recorded by ``factor_average``):

    y_i = median over channels of log( Var_selected / Var_IID ),

the log of the variance inflation factor 2 tau_int, before the fold.  Its
sampling law follows from the fixed-b law of the estimator, q ~ chi2_nu/nu:

    y_i = theta_i + E[log q] + e_i,   Var(e_i) = psi'(nu_i/2),
    E[log q] = psi(nu_i/2) - log(nu_i/2)     (psi = digamma).

The median over strongly correlated channels has at most this noise, so the
measurement variance used here is an upper bound.

Model for the true log inflation theta_i (random effects):

    theta_i = x_i . b + u_i,   u_i ~ N(0, s2),   x_i = (1, beta_b, log L, m).

b and s2 are estimated by REML.  The intrinsic scatter s2 absorbs anything the
smooth trend does not describe (an ensemble with a genuinely different slow
mode keeps a large u_i).

Because the measurement variance psi'(nu/2) is only an UPPER bound (the median
over correlated channels is less noisy than one channel), REML can attribute
all residual dispersion to noise and return s2 = 0, i.e. trust the trend
completely.  The default ``scatter='upper'`` therefore uses the upper bound

    s2_upper = max(s2_REML, weighted mean residual^2 about the trend),

i.e. it allows ALL observed dispersion about the trend to be genuine
ensemble-to-ensemble variation.  With both the noise and the scatter at their
upper bounds the posterior variance (hence the fold) is conservative, while
each ensemble's own measurement keeps a substantial weight.  ``scatter='reml'``
is the textbook empirical-Bayes choice, for comparison only.  The posterior of theta_i is normal with mean mu_i and
variance v_i; the predictive expected true variance is
Var_IID exp(mu_i + v_i/2).  Relative to the ensemble's own (unfolded) estimate
the variance multiplier is therefore

    m_i = exp(mu_i + v_i/2 - y_i).

With no pooling (s2 -> infinity) m_i = exp(-E log q + psi'/2) ~ 1 + 2/nu, i.e.
the fixed-b kappa, so the two treatments agree in that limit.  The equivalent
degrees of freedom of the pooled estimate solve psi'(nu/2) = v_i.

Safety: with ``floor='unfolded'`` (default) the pooled variance never falls
below the ensemble's own bias-corrected estimate (m_i >= 1): pooling may
remove the fold's extra conservatism for short histories and may RAISE an
ensemble that looks anomalously quiet, but it can never shrink an ensemble's
own measured autocorrelation away.  A leave-one-out predictive check of the
model is always reported.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict

import numpy as np
from scipy import optimize, special

__all__ = ['PoolingResult', 'ensemble_covariates', 'hierarchical_inflation']


def ensemble_covariates(coupling: str, volume: str, mass: str) -> tuple[float, float, float]:
    """(beta_b, log L, m) from catalogue strings such as ('7p125','l20l20l20t40','0p001')."""
    beta = float(str(coupling).replace('p', '.'))
    match = re.match(r'l(\d+)', str(volume))
    if not match:
        raise ValueError(f'Cannot read the spatial extent from {volume!r}')
    mass_value = float(str(mass).replace('p', '.'))
    return beta, math.log(float(match.group(1))), mass_value


def _inverse_trigamma_dof(v: float) -> float:
    """nu with psi'(nu/2) = v (v>0)."""
    if v <= 0:
        return math.inf
    f = lambda nu: float(special.polygamma(1, nu / 2)) - v
    lo, hi = 1e-6, 1.0
    while f(hi) > 0:
        hi *= 2
        if hi > 1e12:
            return math.inf
    return float(optimize.brentq(f, lo, hi))


@dataclass(frozen=True)
class PoolingResult:
    labels: tuple
    multipliers: np.ndarray          # variance multiplier relative to the UNFOLDED estimate
    unpooled_multipliers: np.ndarray  # exp(-E log q + psi'/2) (no-pooling limit)
    pooled_dof: np.ndarray
    own_dof: np.ndarray
    posterior_mean: np.ndarray
    posterior_variance: np.ndarray
    observed: np.ndarray
    trend: np.ndarray
    coefficients: np.ndarray
    coefficient_names: tuple
    scatter_sd: float
    loo_mean_z2: float
    loo_z: np.ndarray
    floor: str
    floored: np.ndarray
    scatter_rule: str = 'upper'
    reml_scatter_sd: float = 0.0

    def table(self):
        import pandas as pd
        return pd.DataFrame(dict(ensemble=self.labels, own_dof=self.own_dof, pooled_dof=self.pooled_dof,
                                 observed_log_inflation=self.observed, trend=self.trend,
                                 posterior_mean=self.posterior_mean, loo_z=self.loo_z,
                                 unpooled_multiplier=self.unpooled_multipliers,
                                 pooled_multiplier=self.multipliers, floored=self.floored))

    def summary(self) -> dict:
        return dict(model='theta_i = (1, beta_b, log L, m).b + u_i, u_i ~ N(0, s^2); REML trend',
                    scatter_rule=self.scatter_rule, reml_scatter_sd=float(self.reml_scatter_sd),
                    coefficients=dict(zip(self.coefficient_names, map(float, self.coefficients))),
                    scatter_sd=float(self.scatter_sd), loo_mean_z2=float(self.loo_mean_z2),
                    # Under scatter='upper' the predictive variance is deliberately an upper
                    # bound, so <z^2> < 1 is expected; only <z^2> > 1.5 signals a misfit.
                    loo_check=('MODEL MISFIT: inspect before use' if self.loo_mean_z2 > 1.5 else
                               'consistent' if self.loo_mean_z2 >= 0.5 else
                               'conservative (predictive variance overstated)' if self.scatter_rule == 'upper'
                               else 'noise overstated: prefer scatter=upper'),
                    reml_note='The REML (scatter=reml) model is the one whose LOO check tests calibration.',
                    floor=self.floor, floored_fraction=float(np.mean(self.floored)),
                    median_dof_gain=float(np.median(self.pooled_dof / self.own_dof)),
                    multiplier_change_median=float(np.median(self.multipliers / self.unpooled_multipliers)),
                    multiplier_change_min=float(np.min(self.multipliers / self.unpooled_multipliers)),
                    multiplier_change_max=float(np.max(self.multipliers / self.unpooled_multipliers)))


def _reml(y, X, noise):
    """REML for s2 (scatter) in y = X b + u + e; returns (s2, b, cov_b)."""
    def pieces(s2):
        w = 1.0 / (noise + s2)
        XtW = X.T * w
        A = XtW @ X
        A_inv = np.linalg.inv(A)
        b = A_inv @ (XtW @ y)
        r = y - X @ b
        return w, A, A_inv, b, r
    def negative(log_s2):
        s2 = math.exp(log_s2)
        w, A, _, _, r = pieces(s2)
        return 0.5 * (np.sum(np.log(1 / w)) + np.linalg.slogdet(A)[1] + np.sum(w * r * r))
    grid = np.linspace(math.log(1e-8), math.log(25.0), 200)
    values = [negative(g) for g in grid]
    best = int(np.argmin(values))
    lo, hi = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
    if hi > lo:
        best_log = optimize.minimize_scalar(negative, bounds=(lo, hi), method='bounded').x
    else:
        best_log = grid[best]
    s2 = math.exp(best_log)
    if s2 < 1e-6:
        s2 = 0.0
    _, _, A_inv, b, _ = pieces(s2)
    return s2, b, A_inv


def hierarchical_inflation(labels, covariates, log_inflation, dof, *, floor: str = 'unfolded',
                           scatter: str = 'upper') -> PoolingResult:
    """Empirical-Bayes pooled variance multipliers (see module docstring).

    labels: ensemble identifiers; covariates: rows (beta_b, log L, m);
    log_inflation: y_i (median log Var/Var_IID before the fold); dof: the
    ensemble's own effective covariance dof nu_i (Satterthwaite).
    """
    if floor not in ('unfolded', 'none'):
        raise ValueError("floor must be 'unfolded' or 'none'")
    if scatter not in ('upper', 'reml'):
        raise ValueError("scatter must be 'upper' or 'reml'")
    y_obs = np.asarray(log_inflation, float)
    nu = np.asarray(dof, float)
    if len(y_obs) < 8:
        raise ValueError('Hierarchical pooling needs at least 8 ensembles')
    if np.any(~np.isfinite(nu)) or np.any(nu <= 4):
        raise ValueError('Every ensemble needs a finite covariance dof > 4')
    Z = np.asarray(covariates, float)
    columns = [np.ones(len(y_obs))]
    names = ['intercept']
    for j, name in enumerate(('beta_b', 'log_L', 'mass')):
        column = Z[:, j]
        if np.ptp(column) > 0:
            columns.append(column - column.mean())
            names.append(name)
    X = np.column_stack(columns)
    bias = special.digamma(nu / 2) - np.log(nu / 2)      # E[log q]
    noise = special.polygamma(1, nu / 2)                 # Var[log q]
    y = y_obs - bias                                     # unbiased for theta_i
    s2, b, cov_b = _reml(y, X, noise)
    s2_reml = s2
    if scatter == 'upper':
        trend0 = X @ b
        tv0 = np.einsum('ij,jk,ik->i', X, cov_b, X)
        upper = float(np.mean(np.maximum((y - trend0) ** 2 - tv0, 0.0)))
        if upper > s2:
            s2 = upper
            w = 1.0 / (noise + s2)
            cov_b = np.linalg.inv((X.T * w) @ X)
            b = cov_b @ ((X.T * w) @ y)
    trend = X @ b
    trend_var = np.einsum('ij,jk,ik->i', X, cov_b, X)
    prior_var = s2 + trend_var
    v = 1.0 / (1.0 / noise + 1.0 / prior_var)
    mu = v * (y / noise + trend / prior_var)
    # Leave-one-out predictive check (refit b with s2 fixed).
    z = np.empty(len(y))
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        w = 1 / (noise[keep] + s2)
        A_inv = np.linalg.inv((X[keep].T * w) @ X[keep])
        bi = A_inv @ ((X[keep].T * w) @ y[keep])
        z[i] = (y[i] - X[i] @ bi) / math.sqrt(noise[i] + s2 + X[i] @ A_inv @ X[i])
    unpooled = np.exp(-bias + noise / 2)
    multipliers = np.exp(mu + v / 2 - y_obs)
    floored = np.zeros(len(y), bool)
    if floor == 'unfolded':
        floored = multipliers < 1.0
        multipliers = np.maximum(multipliers, 1.0)
    pooled_dof = np.array([_inverse_trigamma_dof(float(x)) for x in v])
    return PoolingResult(tuple(labels), multipliers, unpooled, pooled_dof, nu, mu, v, y_obs, trend,
                         b, tuple(names), math.sqrt(s2), float(np.mean(z * z)), z, floor, floored,
                         scatter, math.sqrt(s2_reml))


def rescale_deviations(tree, factor):
    """Scale every gvar's deviation from its mean by ``factor`` (exact for the
    linear latent-factor representation: equivalent to scaling the latent
    covariance).  Non-gvar leaves are returned unchanged."""
    import gvar as gv
    if factor == 1.0:
        return tree
    if isinstance(tree, gv.GVar):
        return gv.mean(tree) + factor * (tree - gv.mean(tree))
    if isinstance(tree, gv.BufferDict):
        return gv.BufferDict({k: rescale_deviations(v, factor) for k, v in tree.items()})
    if isinstance(tree, dict):
        return type(tree)((k, rescale_deviations(v, factor)) for k, v in tree.items())
    if isinstance(tree, np.ndarray) and tree.dtype == object and tree.size and isinstance(tree.flat[0], gv.GVar):
        mean = gv.mean(tree)
        return mean + factor * (tree - mean)
    if isinstance(tree, (list, tuple)) and tree and any(isinstance(x, (gv.GVar, dict, np.ndarray, list, tuple)) for x in tree):
        out = [rescale_deviations(x, factor) for x in tree]
        return type(tree)(out) if isinstance(tree, tuple) else out
    return tree


def result_record(result: PoolingResult) -> dict:
    record = result.summary()
    def plain(v):
        v = v.item() if hasattr(v, 'item') else v
        return v if not isinstance(v, float) or math.isfinite(v) else str(v)   # strict JSON
    record['ensembles'] = [{k: plain(v) for k, v in row.items()}
                           for row in result.table().to_dict('records')]
    return record
