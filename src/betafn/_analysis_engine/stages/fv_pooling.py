"""Partial pooling of the finite-volume slope across bare couplings.

At fixed flow, operator, t/a² and L/a the finite-volume slope depends only on
the bare coupling, smoothly. Per layout (bare couplings sharing one volume
set) and flow time, every volume data point of the layout is fitted jointly:

    y_bL = g_b + s_b u_L + e_bL,   e_b ~ N(0, C_b),   u_L = (a/L)^p,
    s_b = m(ĝ_b) + δ_b,   δ_b ~ N(0, τ²),   m(g²) = Σ_k c_k (g²)^k  (g, c flat),
    τ ~ half-Cauchy(prior_scale · median slope error),

integrated over τ by quadrature (θ = arctan(τ/scale) uniform), so the data
decide how strongly slopes are pooled: a scatter beyond the errors drives τ up
and pooling off. The pooled intercept g*_b is the τ-mixture posterior mean, a
linear map of the points, plus fresh unit primaries z carrying the remaining
posterior covariance (mixture covariance minus the propagated data covariance,
exact).

With flat g_b, each coupling's own fit (ĝ_b, ŝ_b, Σ_b) is sufficient for its
points, so this is identical to pooling the fitted slopes and conditioning the
intercepts on them (``_posterior``, ``PooledSlopes.conditioned``, used by the
figures); tests/test_fv_pooling.py checks the two routes against each other.
The point form makes the fit quality explicit: the chi² of all points against
the fully pooled model splits into each coupling's own volume-fit chi² (dof
N_L − 2, unchanged by pooling) and the slope-trend chi² (dof n − k).

Lineage. A pooled value depends on every ensemble of its layout; carried as
gvar derivatives over the original primaries that costs ~26k nonzeros per
value in nf4 (>10 GB). Each ensemble's contribution to the infinite-volume
fit coefficients of its bare coupling (all channels and flow times) has tiny
numerical rank (~10-40), so it is re-expressed EXACTLY (to ~1e-14 relative
variance, verified) on fresh unit primaries owned by that ensemble and listed
in ``FiniteVolumePoolingResult.lineage``. Every coefficient of a pooled
bare coupling uses the new basis, so correlations among infinite-volume
values are preserved; only correlations with upstream (processed or chiral)
values are cut, which no downstream stage uses. The error graph attributes
the fresh primaries to their ensembles and the pooling prior z to its own
model-prior group.

The trend abscissa is each coupling's own intercept mean (a fixed design). Residual
finite-volume effects after tree-level normalization start at O(g⁴), hence the
default trend powers (2, 3) in g²; a layout with n couplings keeps at most
n − 2 trend terms and is left unpooled below ``minimum_couplings``.

Coverage. By default a layout pools only at the flow times every one of its bare
couplings reaches; the stage omits its other times. With ``common_times=False``
each flow time is pooled over the bare couplings that reach it: the times are
grouped by that set of couplings and each group is pooled as its own layout
(its own record, trend terms and pooling prior). Times reached by fewer than
``minimum_couplings`` couplings are omitted. Where a coupling's coverage ends,
the remaining couplings change group, so their pooled values can step there;
the step is the change of the pooled slope times (a/L)^p. The stage keeps
flow-derivative stencils inside one group (iv._derivative).

Sources.
- Hierarchical (partial-pooling) model and the half-Cauchy prior on the
  between-group scale: Gelman, Bayesian Analysis 1 (2006) 515–534,
  https://doi.org/10.1214/06-BA117A. Integrating over τ by quadrature instead of
  plugging in a point estimate follows that paper; the arctan grid is a toolkit choice.
- Flat-prior linear fixed effects with a Gaussian random effect: standard
  mixed-model algebra, e.g. Searle, Casella and McCulloch, Variance Components
  (Wiley, 1992).
- Tree-level finite-volume normalization and the O(g⁴) onset of the residual
  volume dependence: Fodor, Holland, Kuti, Nogradi and Wong, JHEP 11 (2012)
  007, https://doi.org/10.1007/JHEP11(2012)007, Eqs. (1.2)–(1.3), and
  JHEP 09 (2014) 018, https://doi.org/10.1007/JHEP09(2014)018.
- Low-rank re-expression of each ensemble's covariance contribution: thin
  singular value decomposition of J L (L L^T the ensemble's primary
  covariance), numerical rank cut at max(shape) * machine epsilon; standard
  linear algebra (LAPACK gesdd through numpy.linalg.svd). Exact to round-off
  and deterministic; it replaced a randomized range finder (Halko, Martinsson
  and Tropp, SIAM Review 53 (2011) 217–288) on 2026-11-01.
- Carrying the pooled values on fresh gvar primaries with their exact
  covariance: the same device as ADR 0001 (docs/adr/0001-model-average-dependencies.md),
  from Peterson's Appendix D (unpublished note supplied to this project).
- The mixture-over-τ posterior as a linear map plus independent fluctuation
  is a toolkit construction; the test suite checks it against the exact
  mixture moments.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal

import gvar as gv
import numpy as np
from gvar._svec_smat import smask

from betafn._analysis_engine.core.errors import ConfigurationError
from ..setup import EnsembleKey


@dataclass(frozen=True)
class FiniteVolumePooling:
    """Configuration for pooling the finite-volume slope across bare couplings."""

    trend_powers: tuple[int, ...] = (2, 3)
    prior_scale: float = 1.0
    quadrature: int = 64
    minimum_couplings: int = 3
    common_times: bool = True

    def __post_init__(self) -> None:
        powers = tuple(self.trend_powers)
        if not powers or any(not isinstance(p, int) or p < 0 for p in powers) or len(set(powers)) != len(powers):
            raise ConfigurationError("trend_powers must be distinct non-negative integers (powers of g²)")
        object.__setattr__(self, "trend_powers", tuple(sorted(powers)))
        if not np.isfinite(self.prior_scale) or self.prior_scale <= 0:
            raise ConfigurationError("prior_scale must be positive")
        if not isinstance(self.quadrature, int) or self.quadrature < 8:
            raise ConfigurationError("quadrature must be an integer of at least 8")
        if not isinstance(self.minimum_couplings, int) or self.minimum_couplings < 3:
            raise ConfigurationError("minimum_couplings must be at least 3 (a trend term plus scatter)")

    def report(self) -> str:
        return (f"finite-volume slope pooling: trend powers of g² {self.trend_powers} (at most n-2 per layout); "
                f"tau ~ half-Cauchy({self.prior_scale:g} x median slope error), {self.quadrature}-point quadrature; "
                f"layouts with < {self.minimum_couplings} bare couplings stay unpooled"
                + ("" if self.common_times else
                   f"; each flow time pooled over the couplings that reach it (>= {self.minimum_couplings})"))

    def design(self, coupling: np.ndarray) -> np.ndarray:
        """Trend design matrix at the unpooled intercept means of one layout."""
        coupling = np.asarray(coupling, float)
        powers = self.trend_powers[:max(len(coupling) - 2, 0)]
        return np.stack([coupling**p for p in powers], 1)

    def posterior(self, coupling: np.ndarray, slope: np.ndarray, variance: np.ndarray, *,
                  retain_components: bool = False) -> PooledSlopes:
        """Mixture posterior of slopes at one flow time, in numpy.

        retain_components exposes the existing quadrature mixture for predictive
        diagnostics. It does not change the stage estimator or its uncertainty.
        """
        slope, variance = np.asarray(slope, float), np.asarray(variance, float)
        if np.any(variance <= 0) or not np.all(np.isfinite(slope)):
            raise ConfigurationError("slope pooling needs finite slopes with positive variances")
        return _posterior(slope, variance, self.design(coupling),
                          self.prior_scale*float(np.sqrt(np.median(variance))), self.quadrature,
                          retain_components=retain_components)


@dataclass(frozen=True)
class PooledSlopes:
    """ŝ* = M ŝ + R z with z unit primaries; tau is the posterior RMS of τ in units of the median slope error."""

    M: np.ndarray
    R: np.ndarray
    tau: float
    q_value: float  # goodness of the pure trend (τ = 0) fit; a diagnostic of the pooling assumption
    component_weights: np.ndarray | None = None
    component_means: np.ndarray | None = None
    component_covariances: np.ndarray | None = None

    def conditioned(self, intercept: np.ndarray, slope: np.ndarray, covariances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pooled (intercept, slope) means and their 2x2 covariances, from per-coupling means and 2x2 covariances.

        Pure numpy: exact for the linear map, without gvar lineage (figures and diagnostics)."""
        covariances = np.asarray(covariances, float)
        v, k = covariances[:, 1, 1], covariances[:, 0, 1]/covariances[:, 1, 1]
        pooled = self.M @ slope
        var = np.diag(self.M @ np.diag(v) @ self.M.T + self.R @ self.R.T)
        m = np.diag(self.M)
        intercept = np.asarray(intercept, float) + k*(pooled - slope)
        var_g = covariances[:, 0, 0] + k**2*(var - 2*m*v + v) + 2*k*(m - 1)*covariances[:, 0, 1]
        cov_gs = m*covariances[:, 0, 1] + k*(var - m*v)
        return np.stack([intercept, pooled], 1), np.stack([np.stack([var_g, cov_gs], 1), np.stack([cov_gs, var], 1)], 1)


def _posterior(shat: np.ndarray, v: np.ndarray, X: np.ndarray, scale: float, grid: int, *,
               retain_components: bool = False) -> PooledSlopes:
    from scipy.stats import chi2

    n = len(shat)
    X = X/np.linalg.norm(X, axis=0)   # column space only (c flat); conditioning as in _pool_points
    D = np.diag(v)
    u = np.concatenate([[0.], np.tan((np.arange(grid) + .5)/grid*np.pi/2)])
    logs, maps, covs, means = [], [], [], []
    for x in u:
        V = v + (x*scale)**2
        Vi = np.diag(1/V)
        Ai = np.linalg.inv(X.T @ Vi @ X)
        H = X @ Ai @ X.T @ Vi
        M = np.eye(n) - D @ Vi @ (np.eye(n) - H)
        P = D - D @ Vi @ D + D @ Vi @ X @ Ai @ X.T @ Vi @ D
        r = shat - H @ shat
        logs.append(-.5*(np.sum(np.log(V)) + np.linalg.slogdet(X.T @ Vi @ X)[1] + r @ Vi @ r))
        maps.append(M); covs.append(P); means.append(M @ shat)
    # u = 0 has zero prior mass under the half-Cauchy; the node is kept only for the chi² diagnostic.
    prior = np.concatenate([[0.], np.ones(grid)])
    w = prior*np.exp(np.array(logs) - max(logs))
    w /= w.sum()
    Mbar = np.einsum('j,jab->ab', w, maps)
    spread = np.array(means) - Mbar @ shat
    P = np.einsum('j,jab->ab', w, covs) + np.einsum('j,ja,jb->ab', w, spread, spread)
    extra = P - Mbar @ D @ Mbar.T
    lam, Q = np.linalg.eigh((extra + extra.T)/2)
    # Eigenvalues within round-off of zero are zero: extra is rank-deficient (no fluctuation along the trend), and the
    # square root of round-off noise (~1e-8 relative) would otherwise enter covariances between flow times, which
    # share z (found 2026-11-01; tests/test_fv_pooling.py::test_pooled_values_do_not_depend_on_the_processed_flow_times).
    lam = np.where(lam > n*np.finfo(float).eps*max(float(np.max(np.abs(lam))), 0.), lam, 0.)
    R = Q @ np.diag(np.sqrt(lam)) @ Q.T
    r0 = shat - X @ np.linalg.solve(X.T @ (X/v[:, None]), X.T @ (shat/v))
    q = float(chi2.sf(np.sum(r0**2/v), n - X.shape[1]))
    return PooledSlopes(Mbar, R, float(np.sqrt(w @ (u*scale)**2)/np.sqrt(np.median(v))), q,
                        w if retain_components else None,
                        np.asarray(means) if retain_components else None,
                        np.asarray(covs) if retain_components else None)


def _gls(y: np.ndarray, C: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """One coupling's own volume fit y = g + s u: (g, s), their covariance, the map from y, and chi²."""
    D = np.c_[np.ones(len(u)), u]
    CiD = np.linalg.solve(C, D)
    covariance = np.linalg.inv(D.T @ CiD)
    G = covariance @ CiD.T
    r = y - D @ (G @ y)
    return G @ y, covariance, G, float(r @ np.linalg.solve(C, r))


@dataclass(frozen=True)
class _PooledPoints:
    """Pooled intercepts g* = intercept_map @ y + loading * (R @ z) and slopes s* = slope_map @ y + R @ z."""

    intercept_map: np.ndarray  # n x N
    slope_map: np.ndarray      # n x N
    R: np.ndarray              # n x n: posterior covariance beyond the propagated data covariance
    loading: np.ndarray        # n: Cov(g, s)/Var(s) of each coupling's own fit
    tau: float                 # posterior RMS tau / median slope error
    total_chi2: float          # all points against the fully pooled model (tau = 0)


def _pool_points(y: list[np.ndarray], C: list[np.ndarray], u: list[np.ndarray], X: np.ndarray,
                 scale: float, grid: int) -> _PooledPoints:
    """Joint hierarchical fit of every volume point of one layout at one flow time.

        y_bL = g_b + s_b u_bL + e_bL,  e ~ N(0, C_b),  s_b = X_b c + delta_b,  delta_b ~ N(0, tau²),

    g and c flat, tau integrated on the same half-Cauchy quadrature as ``_posterior``. With flat
    g_b each coupling's (g, s) fit is sufficient for its points, so this equals pooling the fitted
    slopes (``_posterior``) exactly; tests/test_fv_pooling.py checks that.
    """
    n, k = len(y), X.shape[1]
    # The pooled values depend on X only through its column space (c is flat). Unit columns keep the normal
    # equations conditioned when the trend powers differ by orders of magnitude (g^4 ~ 280 and g^6 ~ 4700 at
    # g^2 = 16.7 failed the structure check below by round-off).
    X = X/np.linalg.norm(X, axis=0)
    sizes = [len(v) for v in y]
    offsets = np.cumsum([0, *sizes])
    N = offsets[-1]
    A, B, U = np.zeros((N, n)), np.zeros((N, k)), np.zeros((N, n))
    Cf = np.zeros((N, N))
    for b in range(n):
        rows = slice(offsets[b], offsets[b + 1])
        A[rows, b] = 1.
        B[rows] = np.outer(u[b], X[b])
        U[rows, b] = u[b]
        Cf[rows, rows] = C[b]
    yy = np.concatenate(y)
    W = np.c_[A, B]
    nodes = np.concatenate([[0.], np.tan((np.arange(grid) + .5)/grid*np.pi/2)])
    taus = nodes*scale
    # Marginal likelihood of tau (g, c integrated with flat priors), one node per quadrature point.
    S = Cf[None] + taus[:, None, None]**2*(U @ U.T)[None]
    Si = np.linalg.inv(S)
    G = np.einsum('na,jnm,mb->jab', W, Si, W)
    beta = np.linalg.solve(G, np.einsum('na,jnm,m->ja', W, Si, yy)[..., None])[..., 0]
    r = yy[None] - beta @ W.T
    logs = -.5*(np.linalg.slogdet(S)[1] + np.linalg.slogdet(G)[1] + np.einsum('jn,jnm,jm->j', r, Si, r))
    # Posterior of theta = (g, c, delta) at each tau > 0, mapped to (g, s = X c + delta).
    Z = np.c_[A, B, U]
    ZtCi = np.linalg.solve(Cf, Z).T
    precision = np.repeat((ZtCi @ Z)[None], grid, 0)
    precision[:, n + k:, n + k:] += np.eye(n)[None]/taus[1:, None, None]**2
    P = np.linalg.inv(precision)
    T = np.zeros((2*n, 2*n + k))
    T[:n, :n] = np.eye(n); T[n:, n:n + k] = X; T[n:, n + k:] = np.eye(n)
    maps = T @ P @ ZtCi
    covs = T @ P @ T.T
    # u = 0 has zero prior mass under the half-Cauchy; that node only supplies the fully pooled chi².
    w = np.exp(logs[1:] - logs[1:].max())
    w /= w.sum()
    Lbar = np.einsum('j,jab->ab', w, maps)
    spread = maps @ yy - Lbar @ yy
    posterior = np.einsum('j,jab->ab', w, covs) + np.einsum('j,ja,jb->ab', w, spread, spread)
    extra = posterior - Lbar @ Cf @ Lbar.T
    extra = (extra + extra.T)/2
    fits = [_gls(y[b], C[b], u[b]) for b in range(n)]
    loading = np.array([cov[0, 1]/cov[1, 1] for _, cov, _, _ in fits])
    slope_extra = extra[n:, n:]
    # Given tau, g_b | s_b is each coupling's own conditional (flat g_b), so the intercept part of
    # the extra covariance is loading x slope part, exactly; the slope's z primaries carry both.
    expected = np.block([[loading[:, None]*slope_extra*loading[None], loading[:, None]*slope_extra],
                         [slope_extra*loading[None], slope_extra]])
    size = max(float(np.max(np.abs(np.diag(posterior)))), 1e-300)
    if np.max(np.abs(extra - expected)) > 1e-8*size:
        raise ConfigurationError("finite-volume pooling: intercept/slope posterior structure check failed")
    # Square root of the slope block without forming the difference above (2026-11-01): it equals
    #   sum_j w_j [Ts P_j (E E^T / tau_j^2) P_j Ts^T + (maps_j - Lbar)_s Cf (maps_j - Lbar)_s^T + spread_j,s spread_j,s^T]
    # (posterior precision = Z^T Cf^-1 Z + E E^T / tau^2 on the delta block, and sum_j w_j = 1), a sum of explicit
    # factors. One SVD of the stacked factors gives the principal square root to round-off; taking eigh of the
    # difference instead put sqrt(round-off) ~ 1e-8 into covariances between flow times, which share z.
    Lc = np.linalg.cholesky(Cf)
    delta = slice(n + k, 2*n + k)
    pieces = []
    for j in range(grid):
        sw = np.sqrt(w[j])
        pieces += [sw*(T[n:] @ P[j][:, delta])/taus[j + 1], sw*((maps[j] - Lbar)[n:] @ Lc), sw*spread[j][n:, None]]
    Uf, Sf, _ = np.linalg.svd(np.hstack(pieces), full_matrices=False)
    keep = Sf > max(n, sum(x.shape[1] for x in pieces))*np.finfo(float).eps*max(float(Sf[0]), 0.) if len(Sf) else Sf > 0
    R = (Uf[:, keep]*Sf[keep]) @ Uf[:, keep].T
    if np.max(np.abs(R @ R.T - slope_extra)) > 1e-8*size:
        raise ConfigurationError("finite-volume pooling: slope fluctuation factor does not reproduce the posterior")
    variance = np.array([cov[1, 1] for _, cov, _, _ in fits])
    tau = float(np.sqrt(w @ taus[1:]**2)/np.sqrt(np.median(variance)))
    r0 = r[0]
    return _PooledPoints(Lbar[:n], Lbar[n:], R, loading, tau, float(r0 @ np.linalg.solve(Cf, r0)))


# ----------------------------------------------------------------------------------------------
# Stage application (called by InfiniteVolumeExtrapolation)

@dataclass(frozen=True)
class PooledLayout:
    """One pooled (flow, observable, volume set): per-time posterior pooling strength and fit quality.

    Quality of the volume data points, per flow time. The chi² of all points against the fully
    pooled model (tau = 0) splits exactly into each coupling's own volume-fit chi² (``within_chi2``,
    dof N_L - 2 each; pooling cannot change it) and the slope-trend chi² (dof n - k), whose Q is
    ``q_value``. Records from before 2026-10-29 lack the within/total fields."""

    flow: str
    observable: str
    volumes: tuple[str, ...]
    couplings: tuple[str, ...]
    trend_powers: tuple[int, ...]
    times: tuple[float, ...]
    tau: tuple[float, ...]
    q_value: tuple[float, ...]
    within_chi2: tuple[tuple[float, ...], ...] = ()  # per time, per coupling
    total_chi2: tuple[float, ...] = ()                # per time: all points, fully pooled
    within_dof: int = 0                               # per coupling
    total_dof: int = 0
    log_evidence: tuple[float, ...] = ()
    loo_z: tuple[tuple[float, ...], ...] = ()
    effective_parameters: tuple[float, ...] = ()


@dataclass(frozen=True)
class FiniteVolumePoolingResult:
    configuration: FiniteVolumePooling
    layouts: tuple[PooledLayout, ...]
    unpooled: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...], str], ...]
    lineage: tuple[tuple[EnsembleKey, tuple[gv.GVar, ...]], ...]
    prior: tuple[gv.GVar, ...]

    def report(self) -> str:
        lines = [self.configuration.report()]
        for layout in self.layouts:
            from .fv_bare import BareCouplingSlope
            direct = isinstance(self.configuration, BareCouplingSlope)
            tau, q = np.array(layout.tau), np.array(layout.q_value)
            if direct:
                lines.append(f"  direct {layout.flow}/{layout.observable}: {len(layout.couplings)} bare couplings, "
                             f"{len(layout.times)} times; conditional prior-predictive Q median {np.median(q):.3g}, min {q.min():.3g}")
                if layout.log_evidence:
                    lines.append(f"    slope log evidence median {np.median(layout.log_evidence):.3g}; "
                                 f"LOO RMS z {np.sqrt(np.mean(np.asarray(layout.loo_z)**2)):.3g}; "
                                 "times correlated: no summed evidence or global-Q interpretation")
            else:
                lines.append(f"  pooled {layout.flow}/{layout.observable} L/a {'/'.join(sorted((v.split('l')[1] for v in layout.volumes), key=int))}: "
                             f"{len(layout.couplings)} bare couplings, trend g^2 powers {layout.trend_powers}, {len(layout.times)} times; "
                             f"tau/slope error median {np.median(tau):.2g} [{tau.min():.2g}, {tau.max():.2g}]; "
                             f"pure-trend Q median {np.median(q):.2g}, min {q.min():.2g}")
            if layout.total_chi2:
                from scipy.stats import chi2
                within = chi2.sf(np.sum(layout.within_chi2, 1), len(layout.couplings)*layout.within_dof)
                lines.append(f"    within-coupling volume Q median {np.median(within):.2g} "
                             f"(dof {len(layout.couplings)*layout.within_dof}; before slope sharing)")
                if not direct:
                    total = chi2.sf(np.array(layout.total_chi2), layout.total_dof)
                    lines.append(f"    fully pooled Q median {np.median(total):.2g} (dof {layout.total_dof})")
        for flow, observable, volumes, couplings, reason in self.unpooled:
            lines.append(f"  unpooled {flow}/{observable} ({', '.join(couplings)}): {reason}")
        ranks = [len(primaries) for _, primaries in self.lineage]
        lines.append(f"  lineage: {len(self.lineage)} ensembles re-expressed exactly on {sum(ranks)} fresh primaries "
                     f"(rank {min(ranks, default=0)}-{max(ranks, default=0)} each; verified); pooling prior: {len(self.prior)} unit primaries")
        return "\n".join(lines)


def _ancestry(values) -> np.ndarray:
    """Collect distinct primary indices without holding the input derivatives."""
    seen = np.zeros(0, dtype=bool)
    for value in values:
        _, derivative, store = value.internaldata
        if len(store) > len(seen):
            seen.resize(len(store))
        seen[derivative.indices()] = True
    return np.flatnonzero(seen)


def _primary_covariance(store, indices: np.ndarray) -> np.ndarray:
    # gvar's masked_mat/masked_vec index the mask by every stored column of each
    # selected row without bounds checks: the mask must span the whole store.
    mask = np.zeros(max(len(store), int(indices[-1]) + 1), dtype=np.int8)
    mask[indices] = 1
    return np.asarray(store.masked_mat(smask(mask)), dtype=float)


def _ensemble_primaries(processing) -> dict[EnsembleKey, np.ndarray]:
    """Primary indices owned by each processed ensemble (the error graph's definition)."""
    return {e.key: _ancestry(v for c in e.channels for channel in (c.coupling, c.beta)
                             for v in channel if isinstance(v, gv.GVar))
            for e in processing.ensembles}


# Per-row reproduction tolerance of the low-rank lineage (relative residual standard deviation). Every covariance
# element between kept rows is then exact to <= _TOLERANCE**2 relative, since the dropped part is orthogonal to the
# kept one: |(F F^T - A A^T)_ij| = |(T T^T)_ij| <= |T_i| |T_j|.
_TOLERANCE = 1e-6
# 1e-6, not 1e-5 (2026-11-01, nf4 measurement): the beta derivative and the pooling's extrapolation weights amplify
# element errors ~25x; at 1e-5 beta correlations between flow-time windows differed by 2.5e-9, above the 1e-9 rule.
# Measured rank on nf4 ensembles: median 46 at 1e-6 (38 at 1e-5; 42 for the replaced randomized method).


def _rank_needed(projected: np.ndarray, original: np.ndarray, floor: float, tolerance: float,
                 pairs: np.ndarray | None = None) -> int:
    """Smallest rank satisfying the residual norm bound on rows or differences."""
    rank = 0
    row_count = len(projected) if pairs is None else len(pairs)
    for start in range(0, row_count, 256):
        rows = slice(start, start + 256)
        if pairs is None:
            tail = np.square(projected[rows, ::-1])
            norm = np.linalg.norm(original[rows], axis=1)
        else:
            first, second = pairs[rows].T
            tail = projected[second, ::-1] - projected[first, ::-1]
            np.square(tail, out=tail)
            norm = np.linalg.norm(original[second] - original[first], axis=1)
        np.cumsum(tail, axis=1, out=tail)
        np.sqrt(tail, out=tail)
        ok = np.all(tail[:, ::-1] <= np.maximum(tolerance*norm, floor)[:, None], axis=0)
        rank = max(rank, int(np.argmax(ok)) if np.any(ok) else len(ok))
    return rank


def _factor(J: np.ndarray, C: np.ndarray, pairs: np.ndarray | None = None, tolerance: float = _TOLERANCE) -> np.ndarray:
    """F with F F^T = J C J^T, deterministic, at the smallest rank that reproduces every row, and every row
    difference listed in ``pairs``, to ``tolerance`` relative standard deviation (floor: round-off).

    Thin SVD of A = J L (L L^T = C), truncated by that a-posteriori criterion (2026-11-01; toolkit
    construction). It replaced a
    randomized range finder whose per-row tolerance (1e-7) and shared random stream made covariances depend on
    which rows were factorized together; truncating at full numerical rank instead kept 2-4x the columns
    (AGENTS.md "Cost of correlated values"). ``pairs`` are the flow-time neighbours the beta derivative
    combines; their near-cancelling differences live in small singular directions, so they are checked too."""
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        lam, V = np.linalg.eigh(C)
        L = V*np.sqrt(np.clip(lam, 0, None))
    A = J @ L
    if not A.size:
        return np.zeros((J.shape[0], 0))
    projected, sigma, _ = np.linalg.svd(A, full_matrices=False)
    if not len(sigma) or sigma[0] <= 0:
        return np.zeros((J.shape[0], 0))
    projected *= sigma
    floor = 10*max(A.shape)*np.finfo(float).eps*float(sigma[0])
    rank = _rank_needed(projected, A, floor, tolerance)
    if pairs is not None:
        rank = max(rank, _rank_needed(projected, A, floor, tolerance, np.asarray(pairs, int)))
    # Multiple ensembles are retained until the compact bare-coupling matrix is
    # assembled. A slice alone would keep the entire SVD allocation alive.
    return projected if rank == projected.shape[1] else projected[:, :rank].copy()


def _ensemble_factor(values, store, used: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Gather one ensemble's Jacobian before moving on to the next ensemble."""
    columns = np.full(len(store), -1, dtype=np.intp)
    columns[used] = np.arange(len(used))
    J = np.zeros((len(values), len(used)))
    for row, value in enumerate(values):
        derivative = value.internaldata[1]
        positions = columns[derivative.indices()]
        take = positions >= 0
        if np.any(take):
            J[row, positions[take]] = np.asarray(derivative.values())[take]
    return _factor(J, _primary_covariance(store, used), pairs)


@dataclass
class VolumeWorkspace:
    """Explicit, run-owned cache of exact prepared point factors.

    Reuse requires the identical immutable source graph and selected GVar
    objects/coordinates. No process-global cache or configuration-dependent
    fitted values are retained. Can be checkpointed together with its source.
    """
    processing: object = None
    signature: tuple = ()
    prepared: object = None
    references: tuple = ()

    def points(self, points, processing):
        signature=tuple((key, tuple(value[0]), tuple(value[1]),
                         tuple((time,len(values)) for time,values in sorted(value[2].items())))
                        for key,value in sorted(points.items()))
        references=tuple(v for _,value in sorted(points.items()) for _,values in sorted(value[2].items()) for v in values)
        if self.prepared is None:
            self.references=references
            self.processing=processing
            self.signature=signature
            self.prepared=_prepare_volume_points(points,processing)
        elif (self.processing is not processing or self.signature != signature or
              len(self.references)!=len(references) or any(a is not b for a,b in zip(self.references,references))):
            raise ConfigurationError("volume workspace source or selected points changed; use a fresh workspace")
        return self.prepared


def _prepare_volume_points(points,processing):
    owned = _ensemble_primaries(processing)
    by_bare: dict[Decimal, list] = defaultdict(list)
    for key, (_, _, channel) in sorted(points.items()):
        for time in sorted(channel):
            by_bare[key[0]].append((key, time))
    # 1. Exact low-rank re-expression of each ensemble's contribution to the data points, one bare coupling at a time.
    compact: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}  # (key, time) -> point means, factor rows
    basis: dict[Decimal, list[gv.GVar]] = {}
    lineage: list[tuple[EnsembleKey, tuple[gv.GVar, ...]]] = []
    for bare, rows in by_bare.items():
        sizes = [len(points[key][2][time]) for key, time in rows]
        values = [v for key, time in rows for v in points[key][2][time]]
        store = values[0].cov
        ancestry = _ancestry(values)
        mine = [(k, idx) for k, idx in owned.items() if k.identity[0] == bare]
        claimed = np.concatenate([idx for _, idx in mine]) if mine else np.zeros(0, np.intp)
        if len(np.setdiff1d(ancestry, claimed)):
            raise ConfigurationError(f"finite-volume pooling: bare coupling {bare} depends on primaries outside its processed ensembles")
        # Flow-time neighbours of the same channel and volume: the beta derivative's near-cancelling differences.
        offsets_rows = np.cumsum([0, *sizes])
        pairs = np.array([(offsets_rows[r] + v, offsets_rows[r + 1] + v) for r in range(len(rows) - 1)
                          if rows[r][0] == rows[r + 1][0] and sizes[r] == sizes[r + 1] for v in range(sizes[r])],
                         int).reshape(-1, 2)
        factors, primaries = [], []
        for ensemble, idx in mine:
            used = np.intersect1d(idx, ancestry)
            if not len(used):
                continue
            F = _ensemble_factor(values, store, used, pairs)
            if F.shape[1]:
                fresh = gv.gvar(np.zeros(F.shape[1]), np.ones(F.shape[1]))
                factors.append(F); primaries.extend(fresh)
                lineage.append((ensemble, tuple(fresh)))
        F = np.hstack(factors)
        basis[bare] = primaries
        means = gv.mean(values)
        offsets = np.cumsum([0, *sizes])
        for r, (key, time) in enumerate(rows):
            compact[key, time] = (means[offsets[r]:offsets[r + 1]], F[offsets[r]:offsets[r + 1]])
    return compact,basis,lineage


def pool_infinite_volume(config: FiniteVolumePooling, points: dict, processing, *, workspace: VolumeWorkspace | None = None):
    """Pooled intercepts {(bare, flow, observable): {time: g*}}, each coupling's own intercepts on the
    same compact lineage (same keys), and the result record.

    ``points`` maps (bare, flow, observable) to (volumes, u, {time: values}): the finite-volume
    coordinate u = (a/L)^p of each volume and the infinite-volume stage's input values there
    (the volume data points of a constant plus one finite-volume power)."""
    from scipy.stats import chi2
    from .fv_bare import BareCouplingSlope, direct_points
    direct = isinstance(config, BareCouplingSlope)

    compact,basis,lineage = (_prepare_volume_points(points,processing) if workspace is None
                             else workspace.points(points,processing))
    # 2. Pool per (flow, observable, volume set) and flow time; unpooled channels use the compact basis.
    out: dict[tuple, dict[float, gv.GVar]] = defaultdict(dict)
    own_out: dict[tuple, dict[float, gv.GVar]] = defaultdict(dict)
    groups: dict[tuple, list] = defaultdict(list)
    for key, (volumes, _, _) in points.items():
        groups[key[1], key[2], volumes].append(key)
    layouts, unpooled, prior = [], [], []
    for (flow, observable, volumes), keys in sorted(groups.items()):
        keys.sort()
        bares = [k[0] for k in keys]
        pooled_times: set[float] = set()
        if getattr(config, "common_times", True):
            common = sorted(set.intersection(*(set(points[k][2]) for k in keys)))
            if len(keys) < config.minimum_couplings:
                unpooled.append((flow, observable, volumes, tuple(str(b) for b in bares),
                                 f"{len(keys)} bare couplings < minimum_couplings={config.minimum_couplings}"))
            elif not common:
                unpooled.append((flow, observable, volumes, tuple(str(b) for b in bares), "no flow time common to all bare couplings"))
            blocks = [(keys, common)] if len(keys) >= config.minimum_couplings and common else []
        else:
            # Per flow time over the bare couplings that reach it: one block per set of couplings.
            cover: dict[tuple, list[float]] = defaultdict(list)
            for time in sorted(set.union(*(set(points[k][2]) for k in keys))):
                cover[tuple(k for k in keys if time in points[k][2])].append(time)
            blocks = [(list(sub), times) for sub, times in cover.items() if len(sub) >= config.minimum_couplings]
            short = sorted(t for sub, times in cover.items() if len(sub) < config.minimum_couplings for t in times)
            if short:
                unpooled.append((flow, observable, volumes, tuple(str(b) for b in bares),
                                 f"{len(short)} flow times ({short[0]:g}-{short[-1]:g}) reached by fewer than "
                                 f"minimum_couplings={config.minimum_couplings} bare couplings"
                                 + ("; omitted" if blocks else "")))
        for block, block_times in blocks:
            block_bares = [k[0] for k in block]
            offsets = np.cumsum([0] + [len(basis[b]) for b in block_bares])
            x = np.array([*(p for b in block_bares for p in basis[b])], dtype=object)
            nz=config.degree+1 if direct else len(block)
            z = gv.gvar(np.zeros(nz), np.ones(nz))
            prior.extend(z)
            inputs = np.concatenate([x, z])
            # One rescaling of (a/L)^p per layout for conditioning; intercepts, tau in slope-error units and
            # the pooled values do not depend on it (the trend coefficients are flat).
            unit = 1/config.reference_length**4 if direct else max(float(np.max(np.abs(points[k][1]))) for k in block)
            u = [np.asarray(points[k][1], float)/unit for k in block]
            taus, qs, within, totals = [], [], [], []
            logzs, loo, neff = [], [], []
            for time in block_times:
                y = [compact[k, time][0] for k in block]
                C = [compact[k, time][1] @ compact[k, time][1].T for k in block]
                own = [_gls(y[j], C[j], u[j]) for j in range(len(block))]
                # Trend abscissa: each coupling's own intercept mean (a fixed design).
                X = config.design(np.array(block_bares,float) if direct else np.array([theta[0] for theta, _, _, _ in own]))
                variance = np.array([cov[1, 1] for _, cov, _, _ in own])
                if direct:
                    pooled, post = direct_points(y,C,u,np.array(block_bares,float),config,time)
                    logzs.append(post.log_evidence);loo.append(tuple(post.loo_z));neff.append(post.effective_parameters)
                else:
                    pooled = _pool_points(y, C, u, X, config.prior_scale*float(np.sqrt(np.median(variance))), config.quadrature)
                rows_y = np.zeros((sum(map(len, y)), offsets[-1]))
                point = np.cumsum([0, *map(len, y)])
                for j, k in enumerate(block):
                    rows_y[point[j]:point[j + 1], offsets[j]:offsets[j + 1]] = compact[k, time][1]
                mean = pooled.intercept_map @ np.concatenate(y)
                rows = np.hstack([pooled.intercept_map @ rows_y, pooled.loading[:, None]*pooled.R])
                for j, k in enumerate(block):
                    out[k][time] = gv.gvar_function(inputs, float(mean[j]), rows[j])
                    G, F = own[j][2][0], compact[k, time][1]
                    own_out[k][time] = gv.gvar_function(np.array(basis[k[0]], dtype=object), float(G @ y[j]), G @ F)
                chis = [chi for _, _, _, chi in own]
                taus.append(pooled.tau)
                qs.append(post.q_value if direct else float(chi2.sf(pooled.total_chi2 - sum(chis), len(block) - X.shape[1])))
                within.append(tuple(chis)); totals.append(pooled.total_chi2)
            pooled_times.update(block_times)
            points_per = len(u[0])
            layouts.append(PooledLayout(flow, observable, volumes, tuple(str(b) for b in block_bares),
                                        config.trend_powers[:max(len(block) - 2, 0)], tuple(block_times), tuple(taus), tuple(qs),
                                        tuple(within), tuple(totals), points_per - 2,
                                        sum(map(len, u)) - len(block) - len(config.trend_powers[:max(len(block) - 2, 0)]),
                                        tuple(logzs),tuple(loo),tuple(neff)))
        if pooled_times:
            continue  # a pooled layout omits its times that no block pooled; the stage records them
        for k in keys:
            local = np.array(basis[k[0]], dtype=object)
            u = np.asarray(points[k][1], float)
            u = u/np.max(np.abs(u))
            for time in points[k][2]:
                y, F = compact[k, time]
                _, _, G, _ = _gls(y, F @ F.T, u)
                out[k][time] = own_out[k][time] = gv.gvar_function(local, float(G[0] @ y), G[0] @ F)
    result = FiniteVolumePoolingResult(config, tuple(layouts), tuple(unpooled), tuple(lineage), tuple(prior))
    return dict(out), dict(own_out), result
