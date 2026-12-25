"""Polynomial in the compactified coupling w = u/(u+c): a pole-free rational family.

    beta(u)/u^2 = -(1-w)^(2-p) B_N(w),   B_N(w) = sum_{k<=N} b_k w^k,   w = u/(u+c).

Equivalently -u^2 P_N(u)/(1+u/c)^(N+2-p): a rational function whose only pole
is at u = -c, so there is none for u >= 0. Matching L = matching_loops fixes
b_0..b_{L-1} exactly; they depend only on c, p and the perturbative
coefficients. The remaining b_L..b_N are free LINEAR parameters. As
u -> infinity, beta ~ -c^(2-p) B_N(1) u^p with a free amplitude: p = 1 declares
a linear strong-coupling slope.

Polynomials in w are complete on [0,1], so for a smooth beta the family is as
expressive as a free-pole rational of equal parameter count. What it gives up
is the freedom to place singularities near the positive axis, the freedom that
made three-loop free-pole fits non-convergent (docs/research). The map is a
Mobius transformation in the spirit of the z-expansion for form factors (Boyd,
Grinstein and Lebed, PRL 74 (1995) 4603); the analogy is the method, not a
claim about analytic structure. c is a declared scale to vary in a model
average, not a fitted pole.

The ultraviolet remainder H(u) in beta/u^2 = -b0 - b1 u + u^2 H(u) follows by
two exact polynomial divisions, so the Lambda stage can integrate the family
from u = 0 without cancellation.

Theory-adapted options. The defaults above are the gauge-theory family and its
code path; the options below change the ends of the family to those of another
theory and are only active when set.

- weak_power r (default 2): beta = -u^r (1-w)^q B_N(w); the matched coefficients
  are the first coefficients of -beta/u^r in u from the theory's reference
  (``coefficients``), e.g. r = 1 and -beta/u = -1 + ... for beta = u + ....
- ultraviolet_zero u* (default None): an ultraviolet fixed point at finite u* in
  place of the asymptote u^p. The Moebius map becomes w = u (u* + c)/[(u + c) u*],
  which sends u* to w = 1 and keeps the single pole at u = -c, and the envelope
  becomes (1-w): a simple zero at u* with a free slope (strong_power does not
  apply). With ultraviolet_zero_width the location is a fit parameter (first in
  the parameter vector) with a Gaussian prior N(u*, width^2), entering the fit as
  one prior pseudo-observation.
- one_loop_side s = -1 or +1 (default None): beta stays below (s = -1) or above
  (s = +1) its matched one-loop term -b0 u^r everywhere:
      beta = -b0 u^r + s u^r w P(w),  P(w) = sum_k exp(theta_k) C(N,k) w^k (1-w)^(N-k) >= 0,
  a positive Bernstein polynomial with log coefficients, as the denominator of
  ``interpolation_models.RationalModel``. A zero at w = 1 (ultraviolet_zero, or
  the asymptote u^1 at strong coupling) fixes P(1) = s b0, which needs s b0 > 0.
  Requires matching_loops = 1.
- log_squared (default None): the next order of the expansion is the theory's two-loop term with logarithms,
  beta = -b0 u^r + u^(r+1) [log_squared ln^2 u + c1 ln u + c0] + O(u^(r+2) ln^2 u), with log_squared declared by the
  theory and c1, c0 fitted. With one_loop_side and an ultraviolet zero:
      beta = -b0 u^r [1 - R(u)],   R(u) = u [lam (ln u - l)^2 + exp(m)] S(w),   lam = log_squared/b0 > 0,
  S a positive Bernstein polynomial with S(0) = 1 (the two-loop term is exact) and S(1) = 1/(u* [lam (ln u* - l)^2
  + exp(m)]) (the zero at u*). R >= 0 keeps beta on the one-loop side; the two-loop term itself never crosses the
  one-loop line. Parameters l and m (c1 = -2 log_squared l, c0 = log_squared l^2 + b0 exp(m);
  ``two_loop_coefficients``) and the free Bernstein coefficients of S.
- ultraviolet_crossing (default False): beta crosses the ultraviolet zero with the slope of an ultraviolet fixed point,
  R'(u*) > 0 (for -b0 > 0, beta'(u*) < 0: the critical exponent theta = -2 beta'(u*) u*^(1-r)/(-b0) is positive and the
  zero is simple). The dimensionless slope s* = u* R'(u*) is fitted as s* = s_max sigma(eta), sigma the logistic
  function: the slope fixes the second-highest Bernstein coefficient, which stays positive (so the one-loop side
  holds) for 0 < s* < s_max. Needs one_loop_side and an ultraviolet zero; ``ultraviolet_slope`` returns beta'(u*).
The fitted location and the side constraint make the family nonlinear; the
coefficient priors, empirical Bayes and the Lambda-stage remainders stay with
the gauge family.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError


@lru_cache(maxsize=256)
def taylor_matrix(pole_scale: float, envelope: int, size: int) -> np.ndarray:
    """A with A[n, j] = coefficient of u^n in (1-w)^q w^j, w = u/(u+c); n, j < size.

    -beta/u^2 = T(w) = sum_j b_j (1-w)^q w^j, so A b are the Taylor coefficients of
    -beta/u^2 in u. With (1-w)^q w^j = sum_i t_i w^i and
    w^i = sum_m (-1)^m C(i+m-1, m) (u/c)^(i+m), the coefficient of u^n is
    c^-n sum_{i=1..n} t_i (-1)^(n-i) C(n-1, n-i), or t_0 for n = 0. A is lower
    triangular with diagonal c^-n, hence invertible.
    """
    matrix = np.zeros((size, size))
    for j in range(size):
        t = np.zeros(j+envelope+1)
        for i in range(envelope+1):
            t[j+i] = comb(envelope, i)*(-1)**i
        for n in range(size):
            matrix[n, j] = t[0] if n == 0 else sum(
                t[i]*(-1)**(n-i)*comb(n-1, n-i) for i in range(1, min(n, len(t)-1)+1))/pole_scale**n
    matrix.setflags(write=False)
    return matrix


@lru_cache(maxsize=256)
def _fixed(pole_scale: float, envelope: int, loops: int, theory: tuple[float, ...]) -> np.ndarray:
    """b_0..b_{L-1} reproducing the first L perturbative coefficients exactly (triangular system)."""
    fixed = np.linalg.solve(taylor_matrix(pole_scale, envelope, loops), np.asarray(theory[:loops], dtype=float))
    fixed.setflags(write=False)
    return fixed


def _stretched_taylor(pole_scale: float, envelope: int, size: int, stretch) -> np.ndarray:
    """taylor_matrix for w = stretch * u/(u+c) (the ultraviolet-zero map); stretch may be a GVar.

    (1-w)^q w^j = sum_i C(q,i) (-1)^i stretch^(i+j) w0^(i+j) with w0 = u/(u+c); the expansion of
    w0^m in u is the one of taylor_matrix.
    """
    matrix = np.zeros((size, size), dtype=object)
    for j in range(size):
        t = [0.0]*(j+envelope+1)
        for i in range(envelope+1):
            t[j+i] = comb(envelope, i)*(-1)**i*stretch**(i+j)
        for n in range(size):
            matrix[n, j] = t[0] if n == 0 else sum(
                t[i]*(-1)**(n-i)*comb(n-1, n-i) for i in range(1, min(n, len(t)-1)+1))/pole_scale**n
    return matrix


def _lower_solve(matrix: np.ndarray, target) -> np.ndarray:
    """Forward substitution for a lower-triangular system; works on GVars."""
    solution = []
    for n in range(len(target)):
        value = target[n] - sum(matrix[n, k]*solution[k] for k in range(n))
        solution.append(value/matrix[n, n])
    return np.array(solution, dtype=object)


@dataclass(frozen=True)
class CompactifiedPolynomialModel:
    """-u^2 (1-w)^(2-p) B_N(w), w = u/(u+c); see the module docstring.

    degree is N; the free parameters are b_L..b_N. strong_power p in 0..2
    declares beta = O(u^p) at strong coupling. pole_scale is c > 0.

    Optional zero-mean Gaussian priors on prior coordinates z, sd width*decay^j within a block:
      prior_basis='w':      z_j = b_{L+j}, the coefficients in w (prior_width, prior_decay);
      prior_basis='taylor': z_j = a_{L+j}, the Taylor coefficients of -beta/u^2 in u beyond
                            the exact ones: 4-loop, 5-loop, ... (prior_width, prior_decay);
      prior_basis='hybrid': the first taylor_orders Taylor coefficients a_L.. (taylor_width,
                            taylor_decay), then the remaining w coefficients (prior_width,
                            prior_decay).
      prior_basis='smooth': a prior on the FUNCTION, independent of the basis and of c:
                            f(s) = beta/u^2 with s = ln u, penalty int (d^2 f/ds^2)^2 ds / smooth_scale^2
                            over smooth_range in u (an integrated-Brownian-motion prior: the slope
                            df/ds diffuses by about smooth_scale per e-fold of u), plus the
                            taylor_orders Taylor priors (taylor_width, taylor_decay) and a very weak
                            ridge N(0, smooth_ridge^2) on every b_k that only makes the prior proper.
    The Taylor block states perturbative naturalness of the next few loop
    coefficients. It should not be applied to all orders: the perturbative
    series is asymptotic, and a zero-mean prior on many Taylor orders drags beta
    toward the truncated series at moderate coupling. The w block states
    smoothness on the physical range. The Taylor map is lower triangular, so
    higher w coefficients never change the low Taylor orders and the blocks
    separate cleanly. Priors on Taylor coefficients induce a full covariance and
    a non-zero mean on b (taylor_matrix).
    With empirical_bayes=True the joint fit determines every width and decay
    (fitting/empirical_bayes.py); declared values are then only a starting
    point. The fitted parameters are always the b_k themselves, so evaluation,
    archives and the Lambda stage never depend on the prior.

    prior_start optionally sets the first absolute polynomial/Taylor order
    receiving a prior, independently of matching_loops. For example,
    prior_start=3 with a one-order hybrid block keeps the same four-loop
    Taylor and w^4..w^N priors when releasing b1 or b2. Released lower orders
    have no separate prior. The default None preserves the original policy
    of starting at matching_loops. Explicit starts support fixed priors in
    power coordinates only.
    """
    degree: int = 6
    pole_scale: float = 8.
    matching_loops: int = 3
    strong_power: int = 1
    prior_width: float | None = None
    prior_decay: float = 1.
    empirical_bayes: bool = False
    prior_basis: str = 'w'
    taylor_orders: int = 0
    taylor_width: float | None = None
    taylor_decay: float = .5
    smooth_scale: float | None = None
    smooth_range: tuple[float, float] = (.1, 100.)
    smooth_ridge: float = 1.
    free_basis: str = 'power'
    prior_start: int | None = None
    positive_four_loop: bool = False
    empirical_bayes_decay: bool = True
    weak_power: int = 2
    ultraviolet_zero: float | None = None
    ultraviolet_zero_width: float | None = None
    one_loop_side: int | None = None
    log_squared: float | None = None
    ultraviolet_crossing: bool = False
    # b3^GF/(16 pi²)^4 (theory.four_loop_gf), required by and only used with
    # matching_loops=4. Carried by the model, not by the three-coefficient
    # theory tuple, so stored fits and the Lambda stage keep their inputs.
    four_loop_coefficient: float | None = None
    # Empirical-Bayes width estimation only. None: unpenalized moment equations
    # (a width may land on its lower bound, i.e. the free coefficients are
    # switched off). 'gamma2': boundary-avoiding penalized estimate, a
    # Gamma(shape 2, rate -> 0) hyperprior on every width (Chung, Rabe-Hesketh,
    # Dorie, Gelman and Liu, Psychometrika 78 (2013) 685,
    # https://doi.org/10.1007/s11336-013-9328-2): adds +1 to the score of
    # every log width, so a width can never collapse to zero.
    # The penalty is proper only for a width shared by at least two coordinates:
    # for one coordinate the marginal score in log s tends to -1 as s -> inf, so
    # +1 leaves no maximum (the width runs to its upper bound). Such blocks are
    # rejected below; hold them fixed instead (empirical_bayes_taylor=False).
    hyperparameter_penalty: str | None = None
    # Hybrid prior: estimate the Taylor-block width(s) by EB (True, historical
    # default) or keep the declared taylor_width/taylor_decay fixed (False).
    # One Taylor order is one number: an EB width from it has one degree of
    # freedom, so a data-independent scale (e.g. |b3^GF|) is the robust choice.
    empirical_bayes_taylor: bool = True

    def __post_init__(self) -> None:
        if self.hyperparameter_penalty not in (None, 'gamma2'):
            raise ConfigurationError("hyperparameter_penalty must be None or 'gamma2'")
        if not isinstance(self.empirical_bayes_taylor, bool):
            raise ConfigurationError('empirical_bayes_taylor must be bool')
        if not self.empirical_bayes_taylor and (self.prior_basis != 'hybrid' or self.positive_four_loop):
            raise ConfigurationError('empirical_bayes_taylor=False applies to the hybrid prior only (not with positive_four_loop)')
        if self.theory_adapted:
            self._validate_theory_adapted()
        if self.matching_loops == 4 and self.theory_adapted:
            raise ConfigurationError('four matched loops are available for the gauge-theory family only')
        if (self.matching_loops == 4) != (self.four_loop_coefficient is not None):
            raise ConfigurationError('matching_loops=4 requires four_loop_coefficient, and only it uses one')
        if self.four_loop_coefficient is not None:
            value = self.four_loop_coefficient
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ConfigurationError('four_loop_coefficient must be a finite number')
            object.__setattr__(self, 'four_loop_coefficient', float(value))
        if not isinstance(self.positive_four_loop,bool) or not isinstance(self.empirical_bayes_decay,bool):
            raise ConfigurationError('positive_four_loop and empirical_bayes_decay must be bool')
        if self.positive_four_loop and (self.matching_loops!=3 or self.free_basis!='power'
                or self.prior_basis!='hybrid' or self.taylor_orders!=1 or self.prior_width is None
                or self.prior_start not in (None,3)):
            raise ConfigurationError('positive four-loop fits require three exact loops and a one-order hybrid prior in power coordinates')
        if self.free_basis not in ('power','chebyshev'):
            raise ConfigurationError('free_basis must be power or chebyshev')
        if self.free_basis=='chebyshev' and (self.prior_width is not None or self.empirical_bayes
                or self.prior_basis!='w' or self.taylor_width is not None):
            raise ConfigurationError('Chebyshev coordinates currently require flat priors')
        for name, minimum, maximum in (('degree', 1, None), ('matching_loops', 1, 4), ('strong_power', 0, 2)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum or (maximum is not None and value > maximum):
                raise ConfigurationError(f'{name} must be an integer in [{minimum}, {maximum if maximum is not None else "inf"}]')
        if self.degree < self.matching_loops:
            raise ConfigurationError('degree must be at least matching_loops, leaving one free coefficient')
        if self.matching_loops==1 and self.free_basis!='power':
            raise ConfigurationError('one-loop compactified fits currently require power coordinates')
        if self.prior_start is not None:
            if isinstance(self.prior_start,bool) or not isinstance(self.prior_start,int) or not self.matching_loops<=self.prior_start<=self.degree:
                raise ConfigurationError('prior_start must lie between matching_loops and degree')
            if self.prior_basis=='smooth' or self.free_basis!='power' or self.empirical_bayes:
                raise ConfigurationError('an explicit prior_start requires fixed power-coordinate coefficient priors')
        if not isinstance(self.empirical_bayes, bool):
            raise ConfigurationError('empirical_bayes must be bool')
        if self.prior_basis not in ('w', 'taylor', 'hybrid', 'smooth'):
            raise ConfigurationError("prior_basis must be 'w', 'taylor', 'hybrid' or 'smooth'")
        if self.prior_basis == 'smooth':
            self._validate_smooth()
            return
        hybrid = self.prior_basis == 'hybrid'
        if isinstance(self.taylor_orders, bool) or not isinstance(self.taylor_orders, int) or (
                hybrid and not 1 <= self.taylor_orders < self.prior_parameter_count) or (
                not hybrid and self.taylor_orders):
            raise ConfigurationError('hybrid priors need 1 <= taylor_orders < free coefficients; other bases none')
        if self.empirical_bayes:
            # Starting points only: |b_0| ~ b0 ~ .05 in w; |a_3| ~ |b2| ~ 1e-3 in u.
            if self.prior_width is None:
                object.__setattr__(self, 'prior_width', 1e-3 if self.prior_basis == 'taylor' else .05)
            if hybrid and self.taylor_width is None:
                object.__setattr__(self, 'taylor_width', 1e-3)
        if hybrid and (self.prior_width is None) != (self.taylor_width is None):
            raise ConfigurationError('hybrid priors declare both blocks or neither')
        names = ['pole_scale', 'prior_decay', 'taylor_decay']
        names += [n for n in ('prior_width', 'taylor_width') if getattr(self, n) is not None]
        for name in names:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ConfigurationError(f'{name} must be a positive finite number')
            object.__setattr__(self, name, float(value))

    def _validate_smooth(self) -> None:
        if self.empirical_bayes or self.prior_width is not None:
            raise ConfigurationError('smooth priors are declared (no empirical Bayes) and use no w-coefficient width')
        if isinstance(self.taylor_orders, bool) or not isinstance(self.taylor_orders, int) or not (
                0 <= self.taylor_orders < self.parameter_count) or (self.taylor_orders > 0) != (self.taylor_width is not None):
            raise ConfigurationError('smooth priors: 0 <= taylor_orders < free coefficients, with taylor_width iff taylor_orders > 0')
        lo, hi = (float(v) for v in self.smooth_range)
        if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi):
            raise ConfigurationError('smooth_range must be 0 < lower < upper')
        object.__setattr__(self, 'smooth_range', (lo, hi))
        for name in ('pole_scale', 'smooth_scale', 'smooth_ridge', 'taylor_decay') + (('taylor_width',) if self.taylor_orders else ()):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ConfigurationError(f'{name} must be a positive finite number')
            object.__setattr__(self, name, float(value))

    def _smooth_prior(self, theory: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
        """Square (R, t) with |R b - t|^2 = b^T A b + 2 h^T b: curvature penalty + Taylor rows + ridge."""
        k = self.parameter_count
        s = np.linspace(np.log(self.smooth_range[0]), np.log(self.smooth_range[1]), 1201)
        u, ds = np.exp(s), s[1]-s[0]
        fixed = np.zeros(self.degree+1); fixed[:self.matching_loops] = self.fixed_coefficients(theory)
        f0 = self.evaluate(u, theory, np.zeros(k))/u**2
        basis = self.gradient(u)/u**2                                 # (k, grid): d f / d b_k
        second = lambda y: (y[..., 2:]-2*y[..., 1:-1]+y[..., :-2])/ds**2
        g, g0 = second(basis), second(f0)
        weights = np.full(g.shape[-1], ds); weights[[0, -1]] *= .5
        scale2 = self.smooth_scale**2
        a = (g*weights)@g.T/scale2 + np.eye(k)/self.smooth_ridge**2
        h = (g*weights)@g0/scale2
        if self.taylor_orders:
            matrix = taylor_matrix(self.pole_scale, self.envelope, self.degree+1)
            low = self.matching_loops
            rows = matrix[low:low+self.taylor_orders, low:]
            offset = matrix[low:low+self.taylor_orders, :low]@self.fixed_coefficients(theory)
            widths = self.taylor_width*self.taylor_decay**np.arange(self.taylor_orders, dtype=float)
            r = rows/widths[:, None]
            a = a + r.T@r
            h = h + r.T@(offset/widths)
        root = np.linalg.cholesky((a+a.T)/2).T                       # upper: root^T root = a
        return root, -np.linalg.solve(root.T, h)

    @property
    def hyperparameter_names(self) -> tuple[str, ...]:
        """Prior hyperparameters, in the order of prior_log_derivatives."""
        return tuple(name for width, decay, _ in self._estimated_blocks()
                     for name in ((width, decay) if self.empirical_bayes_decay else (width,)))

    def _estimated_blocks(self) -> tuple[tuple[str, str, int], ...]:
        blocks = self._blocks()
        if self.prior_basis == 'hybrid' and not self.empirical_bayes_taylor:
            return tuple(b for b in blocks if b[0] != 'taylor_width')
        return blocks

    def _blocks(self) -> tuple[tuple[str, str, int], ...]:
        k = self.prior_parameter_count
        if self.prior_basis == 'hybrid':
            return (('taylor_width', 'taylor_decay', self.taylor_orders),
                    ('prior_width', 'prior_decay', k-self.taylor_orders))
        return (('prior_width', 'prior_decay', k),)

    def prior_scales(self) -> np.ndarray:
        """Prior standard deviations of the prior coordinates z; empty when no prior is declared."""
        if self.prior_width is None:
            return np.empty(0)
        return np.concatenate([getattr(self, width)*getattr(self, decay)**np.arange(size, dtype=float)
                               for width, decay, size in self._blocks()])

    def prior_log_derivatives(self) -> tuple[np.ndarray, ...]:
        """d log s_j / d log h for each hyperparameter h, in hyperparameter_names order."""
        vectors, start, k = [], 0, self.prior_parameter_count
        estimated = {b[0] for b in self._estimated_blocks()}
        for width, _, size in self._blocks():
            if width in estimated:
                for orders in ((np.ones(size), np.arange(size, dtype=float)) if self.empirical_bayes_decay else (np.ones(size),)):
                    vector = np.zeros(k); vector[start:start+size] = orders
                    vectors.append(vector)
            start += size
        return tuple(vectors)

    def four_loop_constraint(self, theory):
        """(h,o) for the physical Taylor coefficient b3=h@parameters+o >= 0.

        This is a user-requested modelling restriction, not a consequence of
        perturbative matching. The Gaussian Taylor prior is restricted to its
        positive half. Width moment equations retain its nonzero mean and
        centered covariance; fit quality uses the half-normal null explicitly.
        """
        if not self.positive_four_loop:return None
        matrix=taylor_matrix(self.pole_scale,self.envelope,self.degree+1)
        return np.array(matrix[3,3:]),float(matrix[3,:3]@self.fixed_coefficients(theory))

    def prior_coordinates(self, theory: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
        """(T,o), z=T b_free+o; prior_start can leave lower UV orders flat.

        Taylor orders are absolute orders in u. Thus prior_start=3 retains the
        same four-loop Taylor and higher w-coefficient priors when fewer than
        three perturbative coefficients are fixed. Lower free coefficients
        still enter the Taylor row algebraically; they receive no separate prior.
        """
        k = self.parameter_count
        begin=self.matching_loops if self.prior_start is None else self.prior_start
        skip=begin-self.matching_loops
        if self.prior_basis == 'w':
            return np.eye(k)[skip:], np.zeros(k-skip)
        matrix = taylor_matrix(self.pole_scale, self.envelope, self.degree+1)
        low = self.matching_loops
        transform, offset = np.array(matrix[begin:, low:]), matrix[begin:, :low]@self.fixed_coefficients(theory)
        if self.prior_basis == 'hybrid':
            # Taylor rows for the first orders; identity rows (w coefficients) after them.
            # Row j of the lower-triangular Taylor block involves b_L..b_{L+j} only.
            cut = self.taylor_orders
            transform[cut:, :] = np.eye(k)[skip+cut:, :]
            offset = np.r_[offset[:cut], np.zeros(k-skip-cut)]
        return transform, offset

    def gaussian_prior(self, theory: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
        """(R, t) with R b_free - t ~ N(0, 1) under the prior; empty without a prior."""
        if self.fitted_zero:
            # The location of the ultraviolet zero leads the parameters; coefficient priors are flat.
            return (np.array([[1/self.ultraviolet_zero_width]]),
                    np.array([self.ultraviolet_zero/self.ultraviolet_zero_width]))
        if self.prior_basis == 'smooth':
            return self._smooth_prior(tuple(float(b) for b in theory))
        scales = self.prior_scales()
        if not len(scales):
            return np.empty((0, 0)), np.empty(0)
        transform, offset = self.prior_coordinates(theory)
        return transform/scales[:, None], -offset/scales

    @property
    def envelope(self) -> int:
        """q = 2-p: power of (1-w) multiplying the polynomial (1 at an ultraviolet zero)."""
        if self.ultraviolet_zero is not None:
            return 1
        return 2-self.strong_power

    @property
    def parameter_count(self) -> int:
        if self.theory_adapted:
            return int(self.fitted_zero) + self.coefficient_count
        return self.degree+1-self.matching_loops

    @property
    def prior_parameter_count(self) -> int:
        return self.degree+1-(self.matching_loops if self.prior_start is None else self.prior_start)

    def matching_series(self, theory) -> tuple[float, ...]:
        """The perturbative Taylor coefficients of -beta/u^2 that are matched exactly."""
        series = tuple(float(b) for b in theory[:3])
        if self.matching_loops == 4:
            series = (*series, self.four_loop_coefficient)
        return series[:self.matching_loops]

    def fixed_coefficients(self, theory: tuple[float, float, float]) -> np.ndarray:
        return _fixed(self.pole_scale, self.envelope, self.matching_loops, self.matching_series(theory))

    def coefficients(self, theory: tuple[float, float, float], parameters: np.ndarray) -> np.ndarray:
        parameters = np.asarray(parameters)
        if parameters.shape != (self.parameter_count,):
            raise ValueError('compactified polynomial expects one value per free coefficient')
        fixed = self.fixed_coefficients(theory)
        if self.free_basis=='chebyshev':
            # T_j(2w-1) is a change of basis for the SAME free polynomial.
            # Construct columns numerically; object parameters preserve GVars.
            matrix=self._chebyshev_to_power()
            parameters=matrix@parameters
        if parameters.dtype == object:
            return np.concatenate((fixed.astype(object), parameters))
        return np.concatenate((fixed, parameters.astype(float)))

    def _chebyshev_to_power(self) -> np.ndarray:
        from numpy.polynomial import Chebyshev, Polynomial
        n=self.parameter_count
        matrix=np.zeros((n,n))
        for j in range(n):
            coefficients=Chebyshev.basis(j,domain=(0.,1.)).convert(kind=Polynomial).coef
            matrix[:len(coefficients),j]=coefficients
        return matrix

    def _free(self,w,parameters):
        return (np.polynomial.chebyshev.chebval(2*w-1,parameters) if self.free_basis=='chebyshev'
                else np.polynomial.polynomial.polyval(w,parameters))

    def coordinate(self, x: np.ndarray) -> np.ndarray:
        if self.ultraviolet_zero is not None:
            return self._coordinate(x, self.ultraviolet_zero)
        return x/(x+self.pole_scale)

    def evaluate(self, x: np.ndarray, theory: tuple[float, float, float], parameters: np.ndarray) -> np.ndarray:
        if self.theory_adapted:
            return self._evaluate_adapted(x, theory, parameters)
        x = np.asarray(x)
        if x.dtype != object:
            x = x.astype(float)
        w = self.coordinate(x)
        if self.free_basis=='chebyshev':
            polynomial=np.polynomial.polynomial.polyval(w,self.fixed_coefficients(theory))+w**self.matching_loops*self._free(w,parameters)
        else:
            polynomial=np.polynomial.polynomial.polyval(w,self.coefficients(theory,parameters))
        return -x*x*(1-w)**self.envelope*polynomial

    def derivative(self, x: np.ndarray, theory: tuple[float, float, float], parameters: np.ndarray) -> np.ndarray:
        """d beta/du, analytic; dw/du = (1-w)^2/c."""
        self._gauge_only('the analytic derivative')
        x = np.asarray(x)
        if x.dtype != object:
            x = x.astype(float)
        w = self.coordinate(x)
        b = self.coefficients(theory, parameters)
        q = self.envelope
        p = np.polynomial.polynomial.polyval(w, b)
        dp = np.polynomial.polynomial.polyval(w, b[1:]*np.arange(1, len(b)))
        if self.free_basis=='chebyshev':
            fixed=self.fixed_coefficients(theory);free=self._free(w,parameters);loops=self.matching_loops
            p=np.polynomial.polynomial.polyval(w,fixed)+w**loops*free
            dfree=2*np.polynomial.chebyshev.chebval(2*w-1,np.polynomial.chebyshev.chebder(parameters))
            dp=np.polynomial.polynomial.polyval(w,fixed[1:]*np.arange(1,len(fixed)))+loops*w**(loops-1)*free+w**loops*dfree
        dw = (1-w)**2/self.pole_scale
        result = -2*x*(1-w)**q*p - x*x*(1-w)**q*dp*dw
        if q:
            result = result + x*x*q*(1-w)**(q-1)*p*dw
        return result

    # -- ultraviolet remainder --------------------------------------------
    def _second_quotient(self, b: np.ndarray, b1c: float) -> np.ndarray:
        """T2 with T(w) - T(0) = w T1(w) and (1-w) T1(w) - b1 c = w T2(w); both divisions exact."""
        t = np.convolve([comb(self.envelope, i)*(-1)**i for i in range(self.envelope+1)], b)
        t1 = t[1:]
        u = np.convolve([1., -1.], t1)
        u = u.copy(); u[0] = u[0]-b1c
        return u[1:]                      # u[0] vanishes by the matching condition

    def remainder(self, x: np.ndarray, theory: tuple[float, float, float], parameters: np.ndarray) -> np.ndarray:
        """H(u) = -(1-w) T2(w)/c^2, cancellation-free; H(0) = -b2 when three loops are matched."""
        self._gauge_only('the ultraviolet remainder')
        x = np.asarray(x, dtype=float)
        w = self.coordinate(x)
        if self.free_basis=='chebyshev':
            fixed=self.fixed_coefficients(theory)
            t2=self._second_quotient(fixed,float(theory[1])*self.pole_scale)
            baseline=-(1-w)*np.polynomial.polynomial.polyval(w,t2)/self.pole_scale**2
            return baseline-(1-w)**(self.envelope+2)*w**(self.matching_loops-2)*self._free(w,parameters)/self.pole_scale**2
        b = self.coefficients(theory, parameters)
        t2 = self._second_quotient(b, float(theory[1])*self.pole_scale)
        return -(1-w)*np.polynomial.polynomial.polyval(w, t2)/self.pole_scale**2

    def gradient(self, x: np.ndarray, *, remainder: bool = False) -> np.ndarray:
        """d beta/d b_k (or d H/d b_k) for the free coefficients; shape (free, len(x))."""
        if self.theory_adapted:
            return self._gradient_adapted(x, remainder)
        x = np.asarray(x, dtype=float).ravel()
        w = self.coordinate(x)
        if self.free_basis=='chebyshev':
            basis=np.polynomial.chebyshev.chebvander(2*w-1,self.parameter_count-1).T
            factor=(-(1-w)**(self.envelope+2)*w**(self.matching_loops-2)/self.pole_scale**2 if remainder
                    else -x*x*(1-w)**self.envelope*w**self.matching_loops)
            return basis*factor
        rows = []
        for k in range(self.matching_loops, self.degree+1):
            unit = np.zeros(self.degree+1); unit[k] = 1.
            if remainder:
                rows.append(-(1-w)*np.polynomial.polynomial.polyval(w, self._second_quotient(unit, 0.))/self.pole_scale**2)
            else:
                rows.append(-x*x*(1-w)**self.envelope*w**k)
        return np.array(rows)

    def third_remainder(self,x,theory,parameters):
        """K=(beta+b0 u²+b1 u³+b2 u⁴)/u⁵, with exact polynomial division.

        Toolkit algebraic rescaling of the traditional continuum estimator;
        unlike subtracting the perturbative terms numerically this is finite at zero.
        """
        self._gauge_only('the third remainder')
        if self.matching_loops<3:
            raise ValueError('third remainder requires at least three exactly matched loops')
        x=np.asarray(x,dtype=float);w=self.coordinate(x)
        fixed=self.fixed_coefficients(theory)
        t2=self._second_quotient(fixed,float(theory[1])*self.pole_scale)
        quotient=-np.convolve([1.,-1.],t2)[1:]
        baseline=(1-w)*np.polynomial.polynomial.polyval(w,quotient)/self.pole_scale**3
        # Free part -u²(1-w)^q w^L P(w) divided by u⁵ = (c w/(1-w))³ u².
        return baseline-(1-w)**(self.envelope+3)*w**(self.matching_loops-3)*self._free(w,parameters)/self.pole_scale**3

    def third_gradient(self,x):
        if self.matching_loops<3:
            raise ValueError('third remainder requires at least three exactly matched loops')
        w=self.coordinate(np.asarray(x,dtype=float).ravel())
        basis=(np.polynomial.chebyshev.chebvander(2*w-1,self.parameter_count-1).T if self.free_basis=='chebyshev'
               else np.asarray([w**i for i in range(self.parameter_count)]))
        return -basis*(1-w)**(self.envelope+3)*w**(self.matching_loops-3)/self.pole_scale**3

    # -- theory-adapted options (module docstring); inactive at their defaults ---------------
    @property
    def theory_adapted(self) -> bool:
        return (self.weak_power != 2 or self.ultraviolet_zero is not None or self.one_loop_side is not None
                or self.log_squared is not None or self.ultraviolet_crossing)

    @property
    def fitted_zero(self) -> bool:
        return self.ultraviolet_zero_width is not None

    @property
    def linear(self) -> bool:
        return self.one_loop_side is None and not self.fitted_zero

    @property
    def _fixed_end(self) -> bool:
        """Whether P(1) is fixed: a zero at w = 1 (ultraviolet zero, or the asymptote u^1)."""
        return self.ultraviolet_zero is not None or self.envelope == 1

    @property
    def coefficient_count(self) -> int:
        """Free coefficients, without a fitted ultraviolet zero."""
        if self.log_squared is not None:
            # l, m and the Bernstein coefficients of S between its fixed ends (the slope fixes one more)
            return 2 + self.degree - 1
        if self.one_loop_side is not None:
            return self.degree + 1 - int(self._fixed_end)
        return self.degree + 1 - self.matching_loops

    @property
    def parameter_names(self) -> tuple[str, ...]:
        zero = ('ultraviolet_zero',) if self.fitted_zero else ()
        if self.log_squared is not None:
            if self.ultraviolet_crossing:
                return (*zero, 'two_loop_shift', 'log_two_loop_floor', 'ultraviolet_slope_logit',
                        *(f'log_s{k}' for k in range(1, self.degree - 1)))
            return (*zero, 'two_loop_shift', 'log_two_loop_floor', *(f'log_s{k}' for k in range(1, self.degree)))
        if self.one_loop_side is not None:
            if self.ultraviolet_crossing:
                return (*zero, 'ultraviolet_slope_logit', *(f'log_p{k}' for k in range(self.coefficient_count - 1)))
            return (*zero, *(f'log_p{k}' for k in range(self.coefficient_count)))
        return (*zero, *(f'b{k}' for k in range(self.matching_loops, self.degree+1)))

    @property
    def bounded_indices(self) -> tuple[int, ...]:
        """Log Bernstein coefficients of the one-loop-side form (bounded like RationalModel's)."""
        if self.one_loop_side is None:
            return ()
        start = int(self.fitted_zero)
        if self.log_squared is not None:          # the shift l is not a log coefficient
            return tuple(range(start + 1, start + self.coefficient_count))
        return tuple(range(start, start + self.coefficient_count))

    def _validate_theory_adapted(self) -> None:
        if isinstance(self.weak_power, bool) or not isinstance(self.weak_power, int) or self.weak_power < 1:
            raise ConfigurationError('weak_power must be a positive integer')
        for name in ('ultraviolet_zero', 'ultraviolet_zero_width'):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                    raise ConfigurationError(f'{name} must be a positive finite number or None')
                object.__setattr__(self, name, float(value))
        if self.ultraviolet_zero_width is not None and self.ultraviolet_zero is None:
            raise ConfigurationError('ultraviolet_zero_width needs ultraviolet_zero')
        if self.ultraviolet_zero is not None and self.strong_power != 1:
            raise ConfigurationError('an ultraviolet zero replaces the strong-coupling asymptote; leave strong_power at its default')
        if self.one_loop_side is not None:
            if isinstance(self.one_loop_side, bool) or self.one_loop_side not in (-1, 1):
                raise ConfigurationError('one_loop_side must be -1, +1 or None')
            if self.matching_loops != 1:
                raise ConfigurationError('one_loop_side keeps beta on one side of the matched one-loop term: matching_loops=1')
            if self.envelope == 2:
                raise ConfigurationError('one_loop_side supports an ultraviolet zero or the asymptotes u^1 and u^2')
        if self.log_squared is not None:
            if isinstance(self.log_squared, bool) or not isinstance(self.log_squared, (int, float)) or not np.isfinite(self.log_squared) or self.log_squared == 0:
                raise ConfigurationError('log_squared must be a finite non-zero coefficient or None')
            object.__setattr__(self, 'log_squared', float(self.log_squared))
            if self.one_loop_side is None or self.ultraviolet_zero is None or self.degree < 1:
                raise ConfigurationError('log_squared needs one_loop_side, an ultraviolet zero and degree >= 1')
        if not isinstance(self.ultraviolet_crossing, bool):
            raise ConfigurationError('ultraviolet_crossing must be bool')
        if self.ultraviolet_crossing:
            if self.one_loop_side is None or self.ultraviolet_zero is None:
                raise ConfigurationError('ultraviolet_crossing needs one_loop_side and an ultraviolet zero')
            if self.degree < (2 if self.log_squared is not None else 1):
                raise ConfigurationError('ultraviolet_crossing fixes one more Bernstein coefficient: degree >= 2 with '
                                         'log_squared, >= 1 without')
        if (self.prior_width is not None or self.taylor_width is not None or self.empirical_bayes
                or self.prior_basis != 'w' or self.positive_four_loop or self.prior_start is not None
                or self.free_basis != 'power'):
            raise ConfigurationError('the theory-adapted options use flat coefficient priors in power coordinates')

    def _gauge_only(self, what: str) -> None:
        if self.theory_adapted:
            raise ConfigurationError(f'{what} belongs to the gauge-theory family (weak_power 2, strong asymptote, '
                                     'no one-loop side)')

    def _coordinate(self, x, zero):
        """w = u (u* + c)/[(u + c) u*]: the Moebius map sending the ultraviolet zero u* to w = 1."""
        return x*(zero+self.pole_scale)/((x+self.pole_scale)*zero)

    def _split(self, parameters):
        values = list(parameters)
        if self.fitted_zero:
            return values[0], values[1:]
        return self.ultraviolet_zero, values

    def _matched(self, theory, zero) -> np.ndarray:
        """b_0..b_{L-1} of -beta/u^r = (1-w)^q B(w) from the theory's coefficients, for the declared map."""
        loops = self.matching_loops
        target = [float(b) for b in theory[:loops]]
        if zero is None:
            return _fixed(self.pole_scale, self.envelope, loops, tuple(target) + tuple(float(b) for b in theory[loops:3]))
        stretch = (zero+self.pole_scale)/zero
        return _lower_solve(_stretched_taylor(self.pole_scale, self.envelope, loops, stretch), target)

    def _bernstein(self, w, thetas):
        value = 0.
        for k, theta in enumerate(thetas):
            weight = gv.exp(theta) if isinstance(theta, gv.GVar) else np.exp(theta)
            # Zero powers are skipped: a GVar power w**0 has the derivative 0 * w**-1, undefined at w = 0.
            term = weight*comb(self.degree, k)
            if k:
                term = term*w**k
            if self.degree-k:
                term = term*(1-w)**(self.degree-k)
            value = value + term
        return value

    def _two_loop_part(self, x, zero, free, b0):
        """R(u) = u [lam (ln u - l)^2 + exp(m)] S(w) of the log_squared form (module docstring)."""
        log = lambda v: gv.log(v) if isinstance(v, gv.GVar) or (isinstance(v, np.ndarray) and v.dtype == object) else np.log(np.maximum(v, 1e-300))
        exp = lambda v: gv.exp(v) if isinstance(v, gv.GVar) else np.exp(v)
        lam = self.log_squared/b0
        if self.ultraviolet_crossing:
            shift, floor, logit, *middle = free
        else:
            shift, floor, *middle = free
        bracket = lambda v: lam*(log(v) - shift)**2 + exp(floor)
        end = 1/(zero*bracket(zero))                                    # S(1): the zero R(u*) = 1
        thetas = [0., *middle]
        if self.ultraviolet_crossing:
            thetas.append(log(self._crossing(zero, end, logit, 1 + 2*lam*(log(zero) - shift)/bracket(zero),
                                              self.degree*zero*bracket(zero)*self.pole_scale/(zero + self.pole_scale))))
        thetas.append(log(end))
        return x*bracket(x)*self._bernstein(self._coordinate(x, zero), thetas)

    def _slope_fraction(self, logit):
        exp = gv.exp if isinstance(logit, gv.GVar) else np.exp
        return 1/(1 + exp(-logit))

    def _crossing(self, zero, end, logit, offset, gain):
        """Second-highest Bernstein coefficient from the slope s* = u* R'(u*) = offset + gain (end - c), with
        s* = s_max sigma(logit) and s_max = offset + gain end (that coefficient -> 0)."""
        slope = (offset + gain*end)*self._slope_fraction(logit)
        return end - (slope - offset)/gain

    def ultraviolet_slope(self, parameters, theory):
        """beta'(u*) of the ultraviolet_crossing form: b0 u*^(r-1) s*."""
        if not self.ultraviolet_crossing:
            raise ConfigurationError('ultraviolet_slope needs ultraviolet_crossing')
        zero, free = self._split(parameters)
        b0, side = float(theory[0]), self.one_loop_side
        log = gv.log if isinstance(zero, gv.GVar) or any(isinstance(v, gv.GVar) for v in free) else np.log
        exp = gv.exp if isinstance(zero, gv.GVar) or any(isinstance(v, gv.GVar) for v in free) else np.exp
        if self.log_squared is not None:
            lam = self.log_squared/b0
            shift, floor, logit = free[0], free[1], free[2]
            bracket = lam*(log(zero) - shift)**2 + exp(floor)
            offset = 1 + 2*lam*(log(zero) - shift)/bracket
            gain = self.degree*zero*bracket*self.pole_scale/(zero + self.pole_scale)
            slope = (offset + gain/(zero*bracket))*self._slope_fraction(logit)
        else:
            kappa = self.pole_scale/(zero + self.pole_scale)
            slope = (self.degree + 1)*kappa*self._slope_fraction(free[0])
        return b0*zero**(self.weak_power - 1)*slope

    def two_loop_coefficients(self, parameters, theory):
        """(c1, c0): the fitted coefficients of u^(r+1) ln u and u^(r+1) in beta (the log_squared form)."""
        if self.log_squared is None:
            raise ConfigurationError('two_loop_coefficients needs the log_squared form')
        _, free = self._split(parameters)
        shift, floor = free[0], free[1]
        exp = gv.exp if isinstance(floor, gv.GVar) else np.exp
        b0 = float(theory[0])
        return -2*self.log_squared*shift, self.log_squared*shift**2 + b0*exp(floor)

    def _evaluate_adapted(self, x, theory, parameters):
        x = np.asarray(x)
        if x.dtype != object:
            x = x.astype(float)
        zero, free = self._split(parameters)
        w = x/(x+self.pole_scale) if zero is None else self._coordinate(x, zero)
        scale = x**self.weak_power
        if self.log_squared is not None:
            b0 = float(theory[0])
            return -b0*scale*(1 - self._two_loop_part(x, zero, free, b0))
        if self.one_loop_side is None:
            b = np.array([*self._matched(theory, zero), *free])     # float unless a parameter is a GVar
            return -scale*(1-w)**self.envelope*np.polynomial.polynomial.polyval(w, b)
        b0, side = float(theory[0]), self.one_loop_side
        thetas = list(free)
        end = np.log(side*b0) if side*b0 > 0 else np.nan
        if self.ultraviolet_crossing:
            # R = (s/b0) w P(w): s* = u* R'(u*) = [1 + (s/b0) N (p_N - p_(N-1))] kappa, kappa = c/(u* + c), p_N = s b0;
            # s_max = (N + 1) kappa at p_(N-1) -> 0.
            logit, *thetas = thetas
            kappa = self.pole_scale/(zero + self.pole_scale)
            slope = (self.degree + 1)*kappa*self._slope_fraction(logit)
            below = side*b0*(1 - (slope/kappa - 1)/self.degree)
            thetas.append(gv.log(below) if isinstance(below, gv.GVar) else np.log(below))
        if self._fixed_end:
            thetas.append(end)
        return -b0*scale + side*scale*w*self._bernstein(w, thetas)

    def _gradient_adapted(self, x, remainder):
        if remainder or not self.linear:
            self._gauge_only('the remainder and the gradient of a nonlinear family')
        x = np.asarray(x, dtype=float).ravel()
        w = self.coordinate(x)
        return np.array([-x**self.weak_power*(1-w)**self.envelope*w**k for k in range(self.matching_loops, self.degree+1)])

    def initial(self, x, y, theory) -> np.ndarray:
        """Start of a nonlinear fit: the ultraviolet zero at its prior centre, the free part from the data."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        zero = [self.ultraviolet_zero] if self.fitted_zero else []
        w = self.coordinate(x)
        scale = x**self.weak_power
        if self.one_loop_side is None:
            design = np.column_stack([-scale*(1-w)**self.envelope*w**k for k in range(self.matching_loops, self.degree+1)])
            fixed = np.asarray(self._matched(theory, self.ultraviolet_zero), dtype=float)
            baseline = -scale*(1-w)**self.envelope*np.polynomial.polynomial.polyval(w, fixed)
            return np.r_[zero, np.linalg.lstsq(design, y-baseline, rcond=None)[0]]
        b0, side = float(theory[0]), self.one_loop_side
        if self._fixed_end and not side*b0 > 0:
            raise ConfigurationError('one_loop_side with a zero at w = 1 needs one_loop_side * b0 > 0 '
                                     f'(b0 = {b0:g} from the theory)')
        if self.log_squared is not None:
            lam = self.log_squared/b0
            if not lam > 0:
                raise ConfigurationError('the log_squared form needs log_squared/b0 > 0 (the two-loop term on the '
                                         f'one-loop side); log_squared = {self.log_squared:g}, b0 = {b0:g}')
            keep = x > 0
            logs = np.log(x[keep])
            shift = float(np.median(logs))
            height = (1 - y[keep]/(-b0*scale[keep]))/x[keep] - lam*(logs - shift)**2
            level = float(np.median(height[height > 0])) if np.any(height > 0) else lam
            if self.ultraviolet_crossing:            # the slope starts at half its range
                return np.r_[zero, shift, np.log(level), 0., np.zeros(self.degree - 2)]
            return np.r_[zero, shift, np.log(level), np.zeros(self.degree - 1)]
        keep = (x > 0) & (w > 0)
        level = side*(y[keep]+b0*scale[keep])/(scale[keep]*w[keep])
        start = float(np.median(level[level > 0])) if np.any(level > 0) else abs(b0)
        if self.ultraviolet_crossing:
            return np.r_[zero, 0., np.full(self.coefficient_count - 1, np.log(start))]
        return np.r_[zero, np.full(self.coefficient_count, np.log(start))]

    def _describe_adapted(self) -> str:
        if self.ultraviolet_zero is None:
            end = f'strong asymptote u^{self.strong_power}'
        else:
            end = (f'ultraviolet zero at u* = {self.ultraviolet_zero:g}'
                   + (f' (fitted, Gaussian prior width {self.ultraviolet_zero_width:g})' if self.fitted_zero else '')
                   + f', w = u(u*+{self.pole_scale:g})/[(u+{self.pole_scale:g})u*]')
        if self.log_squared is not None:
            side = 'below' if self.one_loop_side < 0 else 'above'
            form = (f'{side} its matched one-loop term, two-loop term with logarithms (log^2 coefficient '
                    f'{self.log_squared:g} declared, ln and constant fitted): -b0 u^{self.weak_power} [1 - R], '
                    f'R = u [lam (ln u - l)^2 + e^m] S(w), S positive Bernstein of degree {self.degree}')
        elif self.one_loop_side is not None:
            side = 'below' if self.one_loop_side < 0 else 'above'
            form = (f'{side} its matched one-loop term: -b0 u^{self.weak_power} + s u^{self.weak_power} w P(w), '
                    f'P a positive Bernstein polynomial of degree {self.degree}')
        else:
            form = f'-u^{self.weak_power} (1-w)^{self.envelope} B(w), B of degree {self.degree}'
        return (f'compactified rational family adapted to the theory: {form}; {self.matching_loops} coefficient(s) '
                f'matched at u = 0; {end}; pole at u = -{self.pole_scale:g}; {self.parameter_count} parameters, flat priors')

    def describe(self) -> str:
        if self.theory_adapted:
            return self._describe_adapted()
        space = {'taylor': 'Taylor coefficients in u', 'w': 'w coefficients', 'smooth': 'the function',
                 'hybrid': f'{self.taylor_orders} Taylor orders then w coefficients'}[self.prior_basis]
        prior = (f'smoothness prior on beta/u^2 in ln u (scale {self.smooth_scale:g} on '
                 f'[{self.smooth_range[0]:g}, {self.smooth_range[1]:g}]), {self.taylor_orders} Taylor priors'
                 if self.prior_basis == 'smooth' else
                 'flat priors' if self.prior_width is None else
                 f'empirical-Bayes priors on {space}' if self.empirical_bayes else
                 f'priors N(0, ({self.prior_width:g} * {self.prior_decay:g}^k)^2) on {space}')
        if self.prior_start is not None:
            prior += f'; first prior order {self.prior_start} (absolute), lower released orders flat'
        if self.positive_four_loop:prior += '; actual four-loop Taylor coefficient nonnegative (half-normal prior)'
        if self.empirical_bayes and not self.empirical_bayes_decay:prior += '; EB widths only, declared decays fixed'
        return (f'compactified polynomial: degree {self.degree} in w=u/(u+{self.pole_scale:g}), '
                f'{self.matching_loops} loops exact, strong asymptote u^{self.strong_power}, '
                f'{self.parameter_count} free linear coefficients ({self.free_basis} coordinates), {prior}')
