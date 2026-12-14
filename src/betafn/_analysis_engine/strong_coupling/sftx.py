"""Short-flow-time expansion (SFTX) of the gradient-flow coupling into MS-bar alpha_s, blinded.

Method. Black, Harlander, Hasenfratz, Rago, Witzel, "Renormalized quark masses using gradient
flow", arXiv:2506.16327 (here "BHHRW"), translated from the quark mass to the coupling:

* Matching, BHHRW Eq. (8): alpha_MS(mu) = lim_{tau->0} zeta_g^{-1}(mu^2 tau) g^2_GF(tau)/(4 pi).
  zeta_g^{-1} is the inverse matching of Artz, Harlander, Lange, Neumann, Prausa, JHEP 06 (2019)
  121 [Erratum JHEP 10 (2019) 032], arXiv:1905.00882v2 ("AHLNP"), Eq. (88), with the logarithms
  of Eq. (74), L = ln(2 mu^2 tau) + gamma_E, and the constants of Eq. (75). NLO keeps O(a), NNLO
  O(a^2), a = g^2_GF/(16 pi^2).
* RG improvement, BHHRW Eqs. (9)-(11): the anomalous dimension of g^2 is
  gamma_g = tau d ln g^2/d tau = -beta_GF/g^2 (toolkit convention beta_GF = -t dg^2/dt), so the
  improvement runs g^2_GF from tau to tau_mu = exp(-gamma_E)/(2 mu^2), where L = 0, and matches
  there: ln(tau/tau_mu) = L = int_{g^2(tau_mu)}^{g^2(tau)} dx/(-beta_GF(x)). As in BHHRW, NLO uses
  gamma to O(alpha^2) (two-loop beta) and NNLO to O(alpha^3) (three-loop GF beta, AHLNP Eq. (90),
  via ``theory.perturbative``). BHHRW note below Eq. (11) that the nonperturbative gamma is the
  ideal choice; ``NonperturbativeRunning`` uses the continuum beta function for it. The
  translation gamma_m -> gamma_g is a toolkit derivation (ADR 0006).
* tau -> 0, BHHRW Sec. IV: continuum points enter two ansaetze, f2 = c2 tau^2 + c1 tau + c0 and
  fl = tau (cl log(tau mu^2) + c1) + c0; fit ranges tau_min in (0.08, 0.2) GeV^-2 at tau_max = 0.3
  and tau_max in (0.25, 0.35) GeV^-2 at tau_min = 0.14; for each range two uncorrelated fits with
  all central values shifted coherently by plus/minus their uncertainties; the result is the
  symmetric uncertainty over the interval spanned by all variations.
* Final values, BHHRW Sec. IV and Fig. 6: values at mu_UV = 3, 4, 5 GeV, converted with four-loop
  Nf = 4 MS-bar running (their Refs. [46, 47]) to the reference scale, are combined by the
  correlated average of their Ref. [49], Schmelling, Phys. Scripta 51 (1995) 676: inverse-variance
  weights and one global correlation coefficient adjusted so chi^2 equals its expectation n-1
  (recipe as restated in Schmelling, arXiv:hep-ex/0006004, Sec. 3, Eqs. (2), (4)). Combining both
  ansaetze in that average, the common-correlation model C_ij = rho s_i s_j and rho = 0 when the
  uncorrelated chi^2 already reaches n-1 are toolkit choices.
* alpha^(5)(M_Z) from the averaged Nf = 4 coupling follows ``StrongCouplingCalculation``:
  five-loop running (``theory.msbar``) and bottom decoupling at mb(mb) = 4.195(14) GeV
  (Bazavov et al., arXiv:1802.04248).

Blinding (ADR 0006, user decision 2026-12-04). Energy-scale blind: every nominal mu is replaced by
mu/f, so alpha_b(mu) = alpha(mu/f), equivalent to Lambda_b = f Lambda. The unblinded g^2_GF(tau)
data and beta function are public by design, so a finite-flow-time blinded coupling would reveal f
by one line of algebra. Such couplings, blinded logarithms and fit details therefore never leave
``ShortFlowTimeExpansion.run``; only the tau -> 0 limits do. Every failure mode is decided from the
data and the DECLARED factor range before the blind is opened.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import datetime
import json
import math
from pathlib import Path

import gvar as gv
import numpy as np
from scipy import integrate, interpolate, optimize
from scipy.special import zeta

from ..fitting.polynomial import PolynomialModel, PowerTermsModel
from ..lambda_parameter.blinding import DECLARED_FACTOR_RANGE, BlindingError, PersistentBlind
from ..theory.msbar import MSbarRunning, match_bottom_coupling
from ..theory.perturbative import PerturbativeBetaFunction
from .api import BlindedPrediction

EULER_GAMMA = float(np.euler_gamma)
LOOP_GAMMA_FOR_ORDER = {1: 2, 2: 3}          # BHHRW: NLO with gamma at O(alpha^2), NNLO at O(alpha^3)
ORDER_NAMES = {1: 'NLO', 2: 'NNLO'}
PAPER_TAU_MIN_SPAN = (0.08, 0.2)             # GeV^-2, BHHRW Sec. IV
PAPER_TAU_MAX = 0.3
PAPER_TAU_MAX_SPAN = (0.25, 0.35)
PAPER_TAU_MIN = 0.14
PAPER_SCALES_GEV = (3., 4., 5.)
PAPER_REFERENCE_GEV = 3.
ANSATZ_MODELS = {'quadratic': PolynomialModel(1, 2), 'linear-log': PowerTermsModel(plain=(1,), logs=(1,))}


class SFTXError(ValueError):
    """Inputs or configuration cannot support the declared SFTX analysis."""


@dataclass(frozen=True)
class GradientFlowMatching:
    """Inverse GF -> MS-bar coupling matching, AHLNP Eq. (88) with Eqs. (74), (75), SU(Nc), nf massless.

    alpha_MS = alpha_GF [1 - e1 a + (2 e1^2 - e2) a^2], a = g^2_GF/(16 pi^2), alpha_GF = g^2_GF/(4 pi).
    """

    nf: int = 4
    nc: int = 3
    e10: float = field(init=False)
    e20: float = field(init=False)
    beta0: float = field(init=False)
    beta1: float = field(init=False)

    def __post_init__(self) -> None:
        if isinstance(self.nf, bool) or not isinstance(self.nf, int) or self.nf < 0:
            raise SFTXError('nf must be a non-negative integer')
        ca, cf, tf = self.nc, (self.nc**2 - 1) / (2 * self.nc), self.nf / 2
        object.__setattr__(self, 'beta0', (11 * ca - 4 * tf) / 3)
        object.__setattr__(self, 'beta1', 34 * ca**2 / 3 - (4 * cf + 20 * ca / 3) * tf)
        object.__setattr__(self, 'e10', (52 / 9 + 22 * math.log(2) / 3 - 3 * math.log(3)) * ca - 8 * tf / 9)
        object.__setattr__(self, 'e20', 27.9786 * ca**2 - 31.5652 * tf * ca
                           + (16 * float(zeta(3)) - 43 / 3) * tf * cf + (8 * math.pi**2 / 27 - 80 / 81) * tf**2)

    def coefficients(self, log_term):
        """(e1, e2) at L = ln(2 mu^2 tau) + gamma_E, AHLNP Eq. (74)."""
        e1 = self.e10 + self.beta0 * log_term
        e2 = self.e20 + (2 * self.beta0 * self.e10 + self.beta1) * log_term + self.beta0**2 * log_term**2
        return e1, e2

    def alpha_msbar(self, g2, log_term, order: int):
        if order not in ORDER_NAMES:
            raise SFTXError('order must be 1 (NLO) or 2 (NNLO)')
        a = g2 / (16 * math.pi**2)
        e1, e2 = self.coefficients(log_term)
        series = 1 - e1 * a + ((2 * e1**2 - e2) * a**2 if order == 2 else 0)
        return g2 / (4 * math.pi) * series

    def alpha_msbar_inverted(self, g2, log_term, order: int):
        """alpha_MS solving AHLNP Eq. (87) truncated at the same order, alpha_GF = alpha (1 + e1 a + e2 a^2),
        a = alpha/(4 pi), numerically instead of through its re-expansion Eq. (88) (toolkit choice).
        Exact first-order propagation of g2. Requires L >= 0, where every coefficient is positive."""
        if order not in ORDER_NAMES:
            raise SFTXError('order must be 1 (NLO) or 2 (NNLO)')
        e1, e2 = self.coefficients(float(log_term))
        if log_term < 0 or e1 <= 0 or (order == 2 and e2 <= 0):
            raise SFTXError('numerical inversion is defined here for non-negative logarithms only')
        c1, c2 = e1 / (4 * math.pi), (e2 / (4 * math.pi)**2 if order == 2 else 0.)

        def forward(x):
            return x * (1 + c1 * x + c2 * x * x)
        target = g2 / (4 * math.pi)
        mean = float(gv.mean(target))
        root = optimize.brentq(lambda x: forward(x) - mean, 0., mean, xtol=1e-15, rtol=1e-15)
        return root + (target - mean) / (1 + 2 * c1 * root + 3 * c2 * root * root)


@dataclass(frozen=True)
class PerturbativeRunning:
    """GF running with the ``loops``-loop GF beta function (AHLNP Eq. (90) at three loops)."""

    loops: int
    nf: int = 4

    def __post_init__(self) -> None:
        if self.loops not in (2, 3):
            raise SFTXError('perturbative improvement uses two or three loops')

    def beta(self, x):
        return np.asarray(PerturbativeBetaFunction(self.nf)(np.asarray(x, float), loops=self.loops), float)

    mean_beta = beta

    @property
    def upper_limit(self) -> float:
        """First positive zero of beta (the coupling cannot be run through it), else infinity."""
        coefficients = PerturbativeBetaFunction(self.nf).coefficients[:self.loops]
        roots = np.roots(coefficients[::-1])
        real = [r.real for r in roots if abs(r.imag) < 1e-12 and r.real > 0]
        return min(real) if real else math.inf


@dataclass(frozen=True)
class NonperturbativeRunning:
    """GF running with the continuum beta function (any object with ``evaluate`` and ``domain``)."""

    beta_function: object
    nodes: int = 801
    _table: object = field(init=False, repr=False)
    _grid: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        upper = float(self.beta_function.domain[1])
        grid = np.linspace(0., upper, self.nodes)
        means = np.asarray(gv.mean(self.beta_function.evaluate(grid)), float)
        object.__setattr__(self, '_table', interpolate.CubicSpline(grid, means))
        object.__setattr__(self, '_grid', (grid, means))

    def gvar_factory(self):
        """Factory for independent inputs (the couplings) in this beta function's covariance space,
        as ``chiral_scale`` does for its physical inputs; gvar cannot add GVars across spaces."""
        value = np.asarray(self.beta([1.]), dtype=object)[0]
        return gv.gvar_factory(value.cov) if isinstance(value, gv.GVar) else gv.gvar

    def negative_below(self, coupling: float) -> bool:
        """Mean beta strictly negative on (0, coupling]: every UV running path below it is defined."""
        grid, means = self._grid
        inside = (grid > 0) & (grid <= coupling)
        return bool(np.all(means[inside] < 0))

    def beta(self, x):
        return self.beta_function.evaluate(np.asarray(x, float))

    def mean_beta(self, x):
        return self._table(np.asarray(x, float))

    @property
    def upper_limit(self) -> float:
        return float(self.beta_function.domain[1])


def run_coupling(g2: gv.GVar, log_ratio: float, running, *, nodes: int = 48) -> gv.GVar:
    """g^2_GF at tau' from g^2_GF(tau), ln(tau/tau') = log_ratio: int_{g^2(tau')}^{g^2(tau)} dx/(-beta) = log_ratio.

    Mean root from the mean beta function; one linearized step with the correlated beta function
    and the input fixes the mean and propagates both (Gauss-Legendre quadrature, a toolkit choice).
    """
    upper = float(gv.mean(g2))
    if not 0 < upper < running.upper_limit:
        raise SFTXError('input coupling outside the running domain')

    def remaining(y: float) -> float:
        value, _ = integrate.quad(lambda x: -1 / float(running.mean_beta(x)), y, upper,
                                  epsabs=1e-13, epsrel=1e-12, limit=200)
        return value - log_ratio

    if log_ratio == 0:
        root = upper
    elif log_ratio > 0:
        low = upper / 2
        while remaining(low) <= 0:
            low *= .5
            if low < 1e-8:
                raise SFTXError('running did not bracket the target coupling')
        root = optimize.brentq(remaining, low, upper, xtol=1e-14, rtol=1e-14)
    else:
        limit = running.upper_limit
        for k in range(1, 61):
            high = limit - (limit - upper) * .5**k if math.isfinite(limit) else upper * 2.**k
            if remaining(high) < 0:
                break
        else:
            raise SFTXError('running toward the infrared leaves the domain')
        root = optimize.brentq(remaining, upper, high, xtol=1e-14, rtol=1e-14)
    points, weights = np.polynomial.legendre.leggauss(nodes)
    half, middle = (upper - root) / 2, (upper + root) / 2
    beta_nodes = running.beta(middle + half * points)
    beta_upper = float(np.asarray(gv.mean(running.beta([upper])))[0])
    beta_root = float(np.asarray(gv.mean(running.beta([root])))[0])
    if np.any(np.asarray(gv.mean(beta_nodes), float) >= 0) or beta_upper >= 0 or beta_root >= 0:
        raise SFTXError('beta has a zero or sign change on the running path')
    residual = half * np.sum(weights / -beta_nodes) + (g2 - upper) / -beta_upper - log_ratio
    return root - residual * beta_root


@dataclass(frozen=True)
class FitRange:
    minimum_gev2: float
    maximum_gev2: float


@dataclass(frozen=True)
class FitRangeDesign:
    """BHHRW Sec. IV variation scheme: tau_min over grid points in tau_min_span at fixed tau_max, and
    tau_max over grid points in tau_max_span at fixed tau_min (GeV^-2). Defaults are BHHRW's numbers."""

    tau_min_span: tuple[float, float] = PAPER_TAU_MIN_SPAN
    tau_max: float = PAPER_TAU_MAX
    tau_max_span: tuple[float, float] = PAPER_TAU_MAX_SPAN
    tau_min: float = PAPER_TAU_MIN

    def __post_init__(self) -> None:
        if not (0 < self.tau_min_span[0] <= self.tau_min_span[1] < self.tau_max
                and 0 < self.tau_min < self.tau_max_span[0] <= self.tau_max_span[1]):
            raise SFTXError('fit-range design must have tau_min below tau_max in every variation')


PAPER_FIT_DESIGN = FitRangeDesign()


def paper_fit_ranges(times_gev2: Sequence[float], design: FitRangeDesign = PAPER_FIT_DESIGN) -> tuple[FitRange, ...]:
    """BHHRW Sec. IV: grid points tau_min in (0.08, 0.2) at tau_max = 0.3, and tau_max in (0.25, 0.35) at 0.14."""
    times = np.asarray(times_gev2, float)
    lo, hi = design.tau_min_span
    ranges = [FitRange(float(t), design.tau_max) for t in times if lo <= t <= hi]
    lo, hi = design.tau_max_span
    ranges += [FitRange(design.tau_min, float(t)) for t in times if lo <= t <= hi]
    unique, seen = [], set()
    for r in ranges:
        members = tuple(np.flatnonzero((times >= r.minimum_gev2) & (times <= r.maximum_gev2)))
        if members not in seen:
            seen.add(members)
            unique.append(r)
    if not unique:
        raise SFTXError('no BHHRW fit range is populated by the flow-time grid')
    return tuple(unique)


def shifted_interval(times: np.ndarray, values: np.ndarray, ranges: Sequence[FitRange], model) -> tuple[float, float]:
    """(center, half-width) of the interval spanned by every range and coherent +/- shift (BHHRW Sec. IV)."""
    means, errors = np.asarray(gv.mean(values), float), np.asarray(gv.sdev(values), float)
    intercepts = []
    for r in ranges:
        keep = (times >= r.minimum_gev2) & (times <= r.maximum_gev2)
        if keep.sum() <= model.parameter_count:
            raise SFTXError('a fit range has no residual degree of freedom')
        for sign in (-1., 1.):
            shifted = [gv.gvar(m + sign * s, s) for m, s in zip(means[keep], errors[keep])]   # uncorrelated
            intercepts.append(float(gv.mean(model.fit(times[keep], shifted).coefficients[0])))
    low, high = min(intercepts), max(intercepts)
    return (low + high) / 2, (high - low) / 2


def schmelling_average(values: Sequence[float], errors: Sequence[float]) -> tuple[gv.GVar, float, float]:
    """Inverse-variance average with one global correlation coefficient set by chi^2 = n - 1.

    Weights and chi^2: Schmelling, arXiv:hep-ex/0006004, Eqs. (4), (2); the global coefficient
    follows Schmelling, Phys. Scripta 51 (1995) 676 (as restated there, Sec. 3). When the
    uncorrelated chi^2 exceeds n - 1, rho = 0 and the variance is scaled by chi^2/(n - 1),
    hep-ex/0006004 Eq. (20). Returns (average, rho, chi^2/(n - 1) at rho = 0).
    """
    x, s = np.asarray(values, float), np.asarray(errors, float)
    if x.ndim != 1 or x.size != s.size or x.size < 1 or np.any(~np.isfinite(x)) or np.any(s <= 0):
        raise SFTXError('averaging needs finite values with positive errors')
    weights = s**-2 / np.sum(s**-2)
    mean = float(weights @ x)
    n = x.size
    if n == 1:
        return gv.gvar(mean, float(s[0])), 0., 0.
    pulls = (x - mean) / s
    a_term, b_term = float(pulls @ pulls), float(np.sum(pulls))**2

    def chi2(rho: float) -> float:
        return (a_term - rho * b_term / (1 + (n - 1) * rho)) / (1 - rho)

    scale = 1.
    if chi2(0.) >= n - 1:
        rho, scale = 0., chi2(0.) / (n - 1)
    elif chi2(1 - 1e-15) <= n - 1:          # values agree to rounding: maximal correlation
        rho = 1.
    else:
        rho = optimize.brentq(lambda r: chi2(r) - (n - 1), 0., 1 - 1e-15, xtol=1e-15)
    covariance = rho * np.outer(s, s) + (1 - rho) * np.diag(s**2)
    return gv.gvar(mean, math.sqrt(scale * float(weights @ covariance @ weights))), rho, chi2(0.) / (n - 1)


@dataclass(frozen=True)
class SFTXVariant:
    running: str          # 'none' (unimproved), 'perturbative' or 'nonperturbative'
    order: int            # 1 = NLO, 2 = NNLO
    ansatz: str = ''      # empty for an average over ansaetze

    @property
    def label(self) -> str:
        name = ORDER_NAMES[self.order] + ('' if self.running == 'none' else
                                          ' imp (pert. GF beta)' if self.running == 'perturbative' else
                                          ' imp (NP beta)')
        return name + (f', {self.ansatz}' if self.ansatz else '')


@dataclass(frozen=True)
class SFTXEstimate:
    variant: SFTXVariant
    scale_gev: float
    alpha: BlindedPrediction      # gvar(center, half-width) of the blinded alpha_s^(4)(scale)


@dataclass(frozen=True)
class SFTXAverage:
    variant: SFTXVariant
    reference_gev: float
    alpha: BlindedPrediction      # blinded alpha_s^(4)(reference)
    alpha_z: BlindedPrediction | None
    correlation: float
    lambda_ratio: float | None = None   # Lambda_b(variant)/Lambda_b(primary): the blind cancels
    chi2_per_dof: float = 0.            # uncorrelated scatter of the averaged values


@dataclass(frozen=True)
class SFTXResult:
    estimates: tuple[SFTXEstimate, ...]
    averages: tuple[SFTXAverage, ...]
    undefined: tuple[tuple[str, str], ...]
    fit_ranges: tuple[FitRange, ...]
    scales_gev: tuple[float, ...]
    blind_id: str
    provenance: tuple[str, ...]

    def report(self) -> str:
        lines = [f'SFTX alpha_s, energy-scale blind {self.blind_id} (alpha_b(mu) = alpha(mu/f)); ALL VALUES BLINDED.',
                 f'Fit ranges [GeV^-2]: ' + ', '.join(f'({r.minimum_gev2:.4g}, {r.maximum_gev2:.4g})' for r in self.fit_ranges),
                 '', 'tau -> 0 limits, alpha_b^(4)(mu_UV) (center +/- half-width of all variations):']
        for e in self.estimates:
            lines.append(f'  mu_UV = {e.scale_gev:g} GeV  {e.variant.label:42s} {e.alpha.value}')
        lines += ['', f'Correlated averages over mu_UV and ansaetze, alpha_b^(4)({self.averages[0].reference_gev:g} GeV) '
                  'and alpha_b^(5)(M_Z); Lambda ratio to the primary variant (blind-invariant):'] if self.averages else []
        for a in self.averages:
            ratio = '' if a.lambda_ratio is None else f'  Lambda/Lambda_primary = {a.lambda_ratio:.4f}'
            z = '' if a.alpha_z is None else f'  alpha_b(MZ) = {a.alpha_z.value}'
            lines.append(f'  {a.variant.label:34s} {a.alpha.value}  (rho = {a.correlation:.2f}, '
                         f'chi2/dof = {a.chi2_per_dof:.1f}){z}{ratio}')
        if self.undefined:
            lines += ['', 'Not computable (decided from the data and the declared factor range, before blinding):']
            lines += [f'  {label}: {reason}' for label, reason in self.undefined]
        return '\n'.join(lines)

    def save(self, path: str | Path) -> None:
        def prediction(p):
            return None if p is None else dict(mean=float(gv.mean(p.value)), sdev=float(gv.sdev(p.value)),
                                               observable=p.observable, blind_id=p.blind_id)
        payload = dict(
            kind='betafn._analysis_engine.strong_coupling.sftx-blinded', schema=1,
            created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
            blinding='energy scale: alpha_b(mu) = alpha(mu/f); every value below is BLINDED',
            blind_id=self.blind_id, scales_gev=list(self.scales_gev),
            fit_ranges_gev2=[[r.minimum_gev2, r.maximum_gev2] for r in self.fit_ranges],
            estimates=[dict(variant=e.variant.label, scale_gev=e.scale_gev, alpha=prediction(e.alpha)) for e in self.estimates],
            averages=[dict(variant=a.variant.label, reference_gev=a.reference_gev, alpha=prediction(a.alpha),
                           alpha_z=prediction(a.alpha_z), correlation=a.correlation, lambda_ratio=a.lambda_ratio,
                           chi2_per_dof=a.chi2_per_dof)
                      for a in self.averages],
            undefined=[list(u) for u in self.undefined], provenance=list(self.provenance))
        Path(path).write_text(json.dumps(payload, indent=2) + '\n')


def combine_estimates(estimates: Sequence[SFTXEstimate], *, reference_gev: float = PAPER_REFERENCE_GEV,
                      primary: SFTXVariant | None = None, bottom_mass_gev=None,
                      z_mass_gev: float = 91.1876) -> tuple[SFTXAverage, ...]:
    """Blind-free post-processing of blinded tau -> 0 limits (functions of blinded outputs only).

    Four-loop Nf = 4 running to the reference scale (BHHRW), correlated average over scales and
    ansaetze, alpha^(5)(M_Z) as in ``StrongCouplingCalculation``, and Lambda ratios between variants,
    in which the shared blind cancels.
    """
    reference_running, running4, running5 = MSbarRunning(4, loops=4), MSbarRunning(4, loops=5), MSbarRunning(5, loops=5)
    mb = gv.gvar(4.195, .014) if bottom_mass_gev is None else bottom_mass_gev
    groups: dict[tuple[str, int], list[SFTXEstimate]] = {}
    for e in estimates:
        groups.setdefault((e.variant.running, e.variant.order), []).append(e)
    blind_ids = {e.alpha.blind_id for e in estimates}
    if len(blind_ids) > 1:
        raise SFTXError('estimates from different blinds cannot be combined')
    averages = []
    for (running, order), members in groups.items():
        converted = [reference_running.evolve(m.alpha.value, m.scale_gev, reference_gev) for m in members]
        alpha, rho, chi2_dof = schmelling_average(gv.mean(converted), gv.sdev(converted))
        lam4 = running4.lambda_from_alpha(alpha, reference_gev)
        a5 = match_bottom_coupling(running4.alpha_from_lambda(lam4, mb), mb, loops=5)
        alpha_z = running5.evolve(a5, mb, z_mass_gev)
        blind_id = members[0].alpha.blind_id
        variant = SFTXVariant(running, order)
        averages.append(SFTXAverage(
            variant, reference_gev,
            BlindedPrediction(alpha, f'alpha_s^(4)({reference_gev:g} GeV) SFTX {variant.label}', '', blind_id),
            BlindedPrediction(alpha_z, f'alpha_s^(5)(MZ) SFTX {variant.label}', '', blind_id), rho,
            chi2_per_dof=chi2_dof))
    if primary is not None:
        base = next((a for a in averages if (a.variant.running, a.variant.order) == (primary.running, primary.order)), None)
        if base is not None:
            reference_lambda = float(gv.mean(reference_running.lambda_from_alpha(gv.mean(base.alpha.value), reference_gev)))
            averages = [SFTXAverage(a.variant, a.reference_gev, a.alpha, a.alpha_z, a.correlation,
                                    float(gv.mean(reference_running.lambda_from_alpha(gv.mean(a.alpha.value), reference_gev)))
                                    / reference_lambda, a.chi2_per_dof) for a in averages]
    return tuple(averages)


@dataclass(frozen=True)
class ShortFlowTimeExpansion:
    """BHHRW short-flow-time extrapolation of continuum g^2_GF(tau) to blinded alpha_s^(4)(mu_UV)."""

    blind: PersistentBlind
    nonperturbative_beta: object | None = None
    scales_gev: tuple[float, ...] = PAPER_SCALES_GEV
    orders: tuple[int, ...] = (1, 2)
    matching: GradientFlowMatching = GradientFlowMatching(4)
    reference_gev: float = PAPER_REFERENCE_GEV
    primary: SFTXVariant = SFTXVariant('nonperturbative', 2)
    fit_design: FitRangeDesign = PAPER_FIT_DESIGN
    improvements: tuple[str, ...] = ('none', 'perturbative', 'nonperturbative')
    matching_form: str = 'inverse-series'      # AHLNP Eq. (88); 'forward-inverted' solves Eq. (87)

    def run(self, flow_times_gev2: Sequence[float], couplings: Sequence[gv.GVar]) -> SFTXResult:
        if not isinstance(self.blind, PersistentBlind):
            raise SFTXError('a PersistentBlind is required; SFTX alpha_s is never computed unblinded')
        times = np.asarray(flow_times_gev2, float)
        values = np.asarray(couplings, dtype=object)
        if times.ndim != 1 or times.size != values.size or np.any(np.diff(times) <= 0) or np.any(times <= 0):
            raise SFTXError('flow times must be positive and strictly increasing, one coupling each')
        if self.matching_form not in ('inverse-series', 'forward-inverted'):
            raise SFTXError("matching_form is 'inverse-series' (Eq. (88)) or 'forward-inverted' (Eq. (87))")
        if not set(self.improvements) <= {'none', 'perturbative', 'nonperturbative'} or not self.improvements:
            raise SFTXError("improvements are drawn from 'none', 'perturbative', 'nonperturbative'")
        if 'nonperturbative' in self.improvements and self.nonperturbative_beta is None:
            raise SFTXError('nonperturbative improvement needs the continuum beta function')
        ranges = paper_fit_ranges(times, self.fit_design)
        used = np.zeros(times.size, bool)
        for r in ranges:
            used |= (times >= r.minimum_gev2) & (times <= r.maximum_gev2)
        times, values = times[used], values[used]
        g2 = np.asarray(gv.mean(values), float)

        # Every check below uses only the data and the DECLARED range: no blind is open yet.
        lowest_log = min(math.log(2 * mu**2 * times.min()) + EULER_GAMMA for mu in self.scales_gev) \
            - 2 * math.log(DECLARED_FACTOR_RANGE[1])
        if lowest_log <= 0:
            raise SFTXError('for some declared blind factor the improvement would run toward the infrared; '
                            'raise mu_UV or tau_min')
        runnings: dict[tuple[str, int], object] = {}
        undefined: list[tuple[str, str]] = []
        nonpert = (NonperturbativeRunning(self.nonperturbative_beta)
                   if 'nonperturbative' in self.improvements else None)
        if nonpert is not None:
            probe = np.asarray(nonpert.beta([float(g2[0])]), dtype=object)[0]
            try:
                values[0] + probe
            except AssertionError:
                raise SFTXError('couplings and beta function live in different gvar covariance spaces; create the '
                                'couplings with NonperturbativeRunning(beta).gvar_factory()') from None
        for order in self.orders:
            if 'none' in self.improvements:
                runnings[('none', order)] = None
            loops = LOOP_GAMMA_FOR_ORDER[order]
            pert = PerturbativeRunning(loops, self.matching.nf)
            if 'perturbative' not in self.improvements:
                pass
            elif g2.max() < pert.upper_limit:
                runnings[('perturbative', order)] = pert
            else:
                undefined.append((SFTXVariant('perturbative', order).label,
                                  f'g^2_GF in the fit ranges reaches the zero of the {loops}-loop GF beta function '
                                  f'(g^2 = {pert.upper_limit:.3f}); the coupling cannot be run through it'))
            if nonpert is not None:
                if g2.max() < nonpert.upper_limit and nonpert.negative_below(float(g2.max())):
                    runnings[('nonperturbative', order)] = nonpert
                else:
                    undefined.append((SFTXVariant('nonperturbative', order).label,
                                      'g^2_GF in the fit ranges leaves the beta-function domain or meets a zero of its mean'))
        scales = tuple(float(mu) for mu in self.scales_gev)
        match = (self.matching.alpha_msbar if self.matching_form == 'inverse-series'
                 else self.matching.alpha_msbar_inverted)

        def computation(shift: float) -> dict:
            # Holds blinded finite-flow-time couplings; returns tau -> 0 intervals only.
            limits = {}
            try:
                for mu in scales:
                    logs = np.log(2 * mu**2 * times) + EULER_GAMMA + shift
                    cache: dict[int, list] = {}
                    for (running, order), engine in runnings.items():
                        if running == 'none':
                            alpha = [match(v, L, order) for v, L in zip(values, logs)]
                        else:
                            key = 0 if running == 'nonperturbative' else engine.loops
                            if key not in cache:
                                cache[key] = [run_coupling(v, L, engine) for v, L in zip(values, logs)]
                            alpha = [match(h, 0., order) for h in cache[key]]
                        for name, model in ANSATZ_MODELS.items():
                            limits[(running, order, name, mu)] = shifted_interval(times, np.asarray(alpha, object), ranges, model)
                    del logs, cache
            except Exception:
                raise SFTXError('blinded SFTX computation failed; no value released') from None
            return limits

        limits, blind_id = self.blind._evaluate_at_blinded_scale(computation)
        estimates = []
        for (running, order, ansatz, mu), (center, half) in limits.items():
            if not (math.isfinite(center) and math.isfinite(half)):
                raise BlindingError('non-finite blinded limit; no value released')
            variant = SFTXVariant(running, order, ansatz)
            estimates.append(SFTXEstimate(variant, mu, BlindedPrediction(
                gv.gvar(center, max(half, 1e-300)), f'alpha_s^(4)({mu:g} GeV) SFTX {variant.label}', '', blind_id)))
        convertible = [e for e in estimates if 0 < float(gv.mean(e.alpha.value)) < .6]
        for e in estimates:
            if e not in convertible:
                undefined.append((f'{e.variant.label} at mu_UV = {e.scale_gev:g} GeV',
                                  'blinded limit outside the MS-bar running domain (0, 0.6); not averaged'))
        complete = {}
        for e in convertible:
            complete.setdefault((e.variant.running, e.variant.order), []).append(e)
        expected = len(scales) * len(ANSATZ_MODELS)
        averaged = [e for members in complete.values() if len(members) == expected for e in members]
        averages = combine_estimates(averaged, reference_gev=self.reference_gev, primary=self.primary)
        return SFTXResult(tuple(estimates), averages, tuple(undefined), ranges, scales, blind_id,
                          (f'matching: {self.matching_form}', 'BHHRW arXiv:2506.16327 Sec. IV, Eqs. (8)-(11)', 'AHLNP arXiv:1905.00882v2 Eqs. (74), (75), (88), (90)',
                           'Schmelling Phys. Scripta 51 (1995) 676; arXiv:hep-ex/0006004 Sec. 3'))
