"""Folding the uncertainty of an estimated (autocorrelated) covariance into errors.

Every ensemble covariance in this analysis is an ESTIMATE built from one
finite Monte Carlo history with a lag-window (Bartlett or Lugsail) kernel.
The usual propagation treats that estimate as exact.  This module supplies
the missing piece: the sampling uncertainty of the variance estimate itself.

Model (fixed-b / Kiefer--Vogelsang asymptotics)
------------------------------------------------
For any linear projection y_t = w.x_t of the centred history, the kernel
estimator of the long-run variance is a quadratic form s^2 ∝ z^T K z with
K = C A C (C = centring matrix, A_ts = max(0, b-|t-s|), b = lag+1; the
Lugsail kernel is the signed combination of two such matrices).  Under the
functional central limit theorem the ratio q = s^2/sigma^2 has the law of
sum_j lambda_j chi^2_1 / sum_j lambda_j, with lambda_j the eigenvalues of K.
Crucially this law does NOT depend on the projection w, so one number per
ensemble describes the reliability of every element of its covariance.

Folding (posterior mean of the variance)
-----------------------------------------
With the scale-invariant prior p(sigma^2) ∝ 1/sigma^2 for each projection,
the true variance given the estimate is sigma^2 = s^2/q and its posterior mean
is kappa s^2 with kappa = E[1/q] = ∫_0^∞ prod_j (1+2 t lambda_j/sum lambda)^{-1/2} dt.
Multiplying the whole ensemble covariance by kappa therefore reproduces the
exact posterior-mean variance of every linear functional of that ensemble,
and, because ensembles are independent, of every downstream linear(ised)
quantity: variances of independent contributions add.  The resulting
distribution has Student-like tails; the effective (Satterthwaite) degrees of
freedom nu = (tr K)^2 / tr(K^2) are recorded so that final intervals can use
a Welch--Satterthwaite combination (``welch_satterthwaite``).

For the signed Lugsail kernel q can be negative, E[1/q] does not exist, and
the moment-matched scaled chi^2 approximation kappa = nu/(nu-2) is used.

References
----------
N. M. Kiefer and T. J. Vogelsang, Econometric Theory 21 (2005) 1130;
Y. Sun, J. Econometrics 178 (2014) 659 (fixed-b law);
F. E. Satterthwaite, Biometrics Bulletin 2 (1946) 110 and B. L. Welch,
Biometrika 34 (1947) 28 (effective degrees of freedom);
D. Vats and J. M. Flegal, arXiv:1809.04541 (Lugsail kernels);
the toolkit's covariance-uncertainty note (GradientFlowRGToolkit
docs/covariance-uncertainty.md) uses the same fixed-b law with a joint
invariant prior; here the prior is placed on each reported projection, see
documentation/STATISTICS_AND_UNCERTAINTY_GUIDE.md for why.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache
import numpy as np


# Exact eigen-decomposition up to this history length; beyond it nu is large
# and the Satterthwaite closed form is used (O(N * lag) work, no N^3).
_EXACT_EIGEN_MAX_N = 2500
MINIMUM_DOF = 4.0


@dataclass(frozen=True)
class CovarianceUncertainty:
    n_configurations: int
    lag: int
    kernel: str
    inner_lag: int | None
    lugsail_c: float | None
    satterthwaite_dof: float
    kappa: float
    kappa_method: str

    def as_dict(self):
        return asdict(self)


def _kernel_matrix(n: int, lag: int) -> np.ndarray:
    """C A C with A_ts = max(0, lag+1-|t-s|), normalised to unit IID mean."""
    b = lag + 1
    k = np.arange(n)
    A = np.maximum(0, b - np.abs(k[:, None] - k[None, :])).astype(float)
    row = A.mean(axis=1)
    K = A - row[:, None] - row[None, :] + A.mean()
    return K / np.trace(K)


@lru_cache(maxsize=256)
def _bartlett_uncertainty(n: int, lag: int):
    K = _kernel_matrix(n, lag)
    nu = 1.0 / float(np.sum(K * K))          # (tr K)^2 / tr K^2 with tr K = 1
    if n <= _EXACT_EIGEN_MAX_N:
        lam = np.linalg.eigvalsh(K)
        lam = lam[lam > 1e-14 * lam.max()]
        from scipy.integrate import quad

        def integrand(t):
            return float(np.exp(-0.5 * np.sum(np.log1p(2.0 * t * lam))))
        # Split the range for accuracy; the integrand decays like t^{-rank/2}.
        scale = 1.0
        value = quad(integrand, 0, scale, limit=200)[0] + quad(integrand, scale, np.inf, limit=400)[0]
        return nu, float(value), 'exact fixed-b E[1/q]'
    return nu, nu / (nu - 2.0), 'Satterthwaite nu/(nu-2)'


@lru_cache(maxsize=256)
def _lugsail_uncertainty(n: int, lag: int, inner_lag: int, c: float):
    K = (_kernel_matrix(n, lag) - c * _kernel_matrix(n, inner_lag)) / (1.0 - c)
    trace = float(np.trace(K))
    nu = trace * trace / float(np.sum(K * K))
    return nu, nu / (nu - 2.0), 'Satterthwaite nu/(nu-2) (signed Lugsail kernel)'


def effective_dof(n: int, lag: int, r: float | None = None, c: float | None = None) -> float:
    """Satterthwaite dof of the Bartlett (or marginal Lugsail r, c) estimator."""
    if r is None or c is None:
        return float(_bartlett_uncertainty(int(n), int(lag))[0])
    inner = max(0, int(np.floor((int(lag) + 1) / float(r))) - 1)
    return float(_lugsail_uncertainty(int(n), int(lag), inner, float(c))[0])


def covariance_uncertainty(n: int, lag: int, *, inner_lag: int | None = None,
                           lugsail_c: float | None = None,
                           minimum_dof: float = MINIMUM_DOF) -> CovarianceUncertainty:
    """Return the fixed-b folding factor kappa and effective dof for one history.

    Raises when the effective dof are too small for a finite posterior-mean
    variance: that ensemble's covariance is then statistically unresolved and
    must not be silently used with a finite error bar.
    """
    if isinstance(n, bool) or isinstance(lag, bool) or int(n) != n or int(lag) != lag:
        raise ValueError('n and lag must be integers')
    n, lag = int(n), int(lag)
    if not 0 <= lag < n - 1 or n < 4:
        raise ValueError('Require N >= 4 and 0 <= lag < N-1')
    if lugsail_c is None or lugsail_c == 0 or inner_lag is None:
        nu, kappa, method = _bartlett_uncertainty(n, lag)
        kernel, inner_lag, lugsail_c = 'bartlett', None, None
    else:
        if not 0 < lugsail_c < 1 or not 0 <= inner_lag <= lag:
            raise ValueError('Lugsail requires 0<c<1 and 0 <= inner lag <= lag')
        nu, kappa, method = _lugsail_uncertainty(n, lag, int(inner_lag), float(lugsail_c))
        kernel = 'lugsail'
    if not np.isfinite(nu) or nu <= minimum_dof or not np.isfinite(kappa) or kappa < 1:
        raise ValueError(f'Covariance estimate has only {nu:.2f} effective degrees of freedom '
                         f'(N={n}, lag={lag}); its uncertainty cannot be folded into a finite error')
    return CovarianceUncertainty(n, lag, kernel, inner_lag, lugsail_c, float(nu), float(kappa), method)


def welch_satterthwaite(variances, dofs):
    """Effective dof of a sum of independent variance contributions.

    ``dofs`` may contain np.inf for contributions whose variance is known
    (priors, declared physical inputs).  Returns np.inf if all are known.
    """
    v = np.asarray(variances, float)
    d = np.asarray(dofs, float)
    if v.shape != d.shape or np.any(v < 0) or np.any(d <= 0):
        raise ValueError('Need matching nonnegative variances and positive dofs')
    finite = np.isfinite(d) & (v > 0)
    if not finite.any():
        return float('inf')
    return float(v.sum() ** 2 / np.sum(v[finite] ** 2 / d[finite]))


def coverage_factor(dof: float, probability: float = 0.6826894921370859, *, folded: bool = True):
    """Multiplier of the reported SD giving a central interval of the given probability.

    With ``folded=True`` the reported SD is already the posterior-mean SD
    (kappa-folded), so the factor is t_q(nu) * sqrt((nu-2)/nu).
    """
    from scipy.stats import t as student
    if not np.isfinite(dof):
        from scipy.stats import norm
        return float(norm.ppf(0.5 + probability / 2))
    if dof <= 2:
        raise ValueError('Effective dof <= 2: no finite variance')
    q = float(student.ppf(0.5 + probability / 2, dof))
    return q * float(np.sqrt((dof - 2) / dof)) if folded else q


def scale_mixture_interval(variances, dofs, probabilities=(0.6827, 0.9545), *, draws=400_000, seed=20261219):
    """Bayesian interval for a linear(ised) result from independent sources whose
    variances were ESTIMATED with finite dof (fixed-b law), instead of the
    Welch--Satterthwaite/Student-t approximation.

    Each source e contributes a reported (already folded) variance V_e.  Its
    true variance is sigma_e^2 = c_e / q_e with q_e ~ chi2_nu/nu independent
    (the fixed-b law of that source's projection) and c_e = V_e (nu-2)/nu, so
    E[sigma_e^2] = V_e: the reported total variance is reproduced exactly.
    Sources with dof=inf (priors, model terms) are known Gaussians.  The error
    of the result is then a Gaussian SCALE MIXTURE; its exact quantiles are
    obtained by Monte Carlo.  This is the full marginalisation over the
    covariance-estimation uncertainty for every linear function of the data
    (with the fit weights held fixed).  Returns a dict with the half-widths in
    units of the reported SD (directly comparable with coverage_factor).
    """
    v = np.asarray(variances, float)
    nu = np.asarray(dofs, float)
    if v.shape != nu.shape or np.any(v < 0):
        raise ValueError('variances and dofs must match and be nonnegative')
    total = float(v.sum())
    if total <= 0:
        raise ValueError('Total variance must be positive')
    finite = np.isfinite(nu) & (v > 0)
    if np.any(nu[finite] <= 2):
        raise ValueError('Every estimated source needs dof > 2 for a finite folded variance')
    rng = np.random.default_rng(seed)
    known = float(v[~finite].sum())
    sigma2 = np.full(draws, known)
    for ve, n in zip(v[finite], nu[finite]):
        sigma2 += ve * (n - 2) / n / (rng.chisquare(n, draws) / n)
    error = np.abs(rng.standard_normal(draws)) * np.sqrt(sigma2 / total)
    probabilities = tuple(float(x) for x in probabilities)
    widths = np.quantile(error, probabilities)
    return dict(method='Gaussian scale mixture over fixed-b covariance laws (Monte Carlo)',
                draws=int(draws), mean_variance_ratio=float(np.mean(sigma2) / total),
                **{f'half_width_{100*p:.4g}': float(w) for p, w in zip(probabilities, widths)})
