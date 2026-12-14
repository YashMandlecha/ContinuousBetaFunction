"""Blind-invariant bias tests of the continuum -> Lambda -> alpha_s chain.

Closure (parametric bootstrap). A declared truth surface replaces the data:
pseudo-data are its prediction at every joint input (artifacts included) plus
Monte Carlo noise drawn from each ensemble's measured covariance. Every
production member is refit, the model weights are recomputed by the production
rule, and the result is compared with the truth's own Lambda. The default truth
is the production average itself (estimator bias: nonlinear fits, fixed-prior
shrinkage, weight selection). A different truth, such as a fit with quadratic
a^2/t terms, tests misspecification: what the production strategy returns if
the data had that structure.

Blind invariance. The blind multiplies Lambda by one factor, so it cancels from
every ratio Lambda_draw/Lambda_truth = exp(-int_0^{u0} [I_draw(u) - I_truth(u)] du).
Only the integrand DIFFERENCE is integrated, so no absolute Lambda integral is
ever formed. alpha_s shifts are differences of blinded values; the blinded
value enters them only through the curvature of the running, a negligible
second-order effect.

Each draw's continuum is rebuilt exactly. The compact functions are linear in
their member parameters (compactified polynomial members only; others are
rejected), so a draw is the mixture of member curves at the refit parameters
and recomputed weights, evaluated in plain floats.

Scope: the t0 scale (chiral analysis), the quark masses and external inputs are
held fixed; this tests the data -> continuum -> Lambda part. It cannot test
for bias against the truth of nature; only against declared truths.

Sources. Parametric bootstrap: Efron and Tibshirani, An Introduction to the Bootstrap
(Chapman and Hall, 1993). Blind analysis and the role of closure tests: Klein and
Roodman, Annu. Rev. Nucl. Part. Sci. 55 (2005) 141–163,
https://doi.org/10.1146/annurev.nucl.55.090704.151521. The blind-invariant ratio
construction is a toolkit choice (AGENTS.md, "Blinding integrity"). Mixture covariance:
ADR 0001 (Peterson, Appendix D); Neil and Sitison, Phys. Rev. D 109 (2024) 014510.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import gvar as gv
import numpy as np

from ..lambda_parameter import ContinuumBetaFunctions, LambdaResult
from ..lambda_parameter.beta import ContinuumBeta, LambdaError, _Member
from ..theory.msbar import StrongCouplingError
from .analysis import StrongCouplingAnalysisResult
from .api import SmearingRadius
from .projection import StatisticalProjection

if TYPE_CHECKING:
    from ..stages.joint_average import JointAverageResult


@dataclass(frozen=True)
class ClosureTruth:
    """A declared truth: a joint average fitted to the SAME data, and its compact functions.

    Its finite-spacing average prediction (members whose window contains the
    flow time) is the pseudo-data centre; its continuum is the truth for Lambda.
    """
    name: str
    joint: JointAverageResult
    functions: ContinuumBetaFunctions

    def __post_init__(self) -> None:
        from ..stages.joint_average import JointAverageResult
        if not self.name or not isinstance(self.joint, JointAverageResult) or not isinstance(self.functions, ContinuumBetaFunctions):
            raise StrongCouplingError('a closure truth needs a name, a JointAverageResult and its ContinuumBetaFunctions')

    @classmethod
    def fit(cls, name: str, configuration, production: JointAverageResult, *,
            uv_region: str | tuple[str, ...], minimum_uv_loops: int = 3) -> ClosureTruth:
        """Fit ``configuration`` (a JointInterpolationContinuum with a model average) to the
        SAME infinite-volume data and theory as ``production``; no facade state changes."""
        from ..stages.joint_average import JointAverageResult
        if not isinstance(production, JointAverageResult):
            raise StrongCouplingError('pass the production JointAverageResult')
        joint = configuration.run(production.source, theory=production.theory)
        if not isinstance(joint, JointAverageResult):
            raise StrongCouplingError('a closure truth needs a model-average configuration (JointModelAverage)')
        functions = ContinuumBetaFunctions.from_joint(joint, uv_region=uv_region, minimum_uv_loops=minimum_uv_loops)
        return cls(name, joint, functions)


@dataclass(frozen=True)
class ClosureResult:
    """Draw-by-draw ratios and shifts; summaries are blind-invariant."""
    truth: str
    log_ratios: tuple[float, ...]      # ln(Lambda_draw / Lambda_truth)
    log_sd: float                      # quoted relative SD of Lambda (production, data + priors + spread)
    failures: tuple[str, ...]
    truth_log_ratio: float = 0.        # ln(Lambda_truth / Lambda_production)
    alpha_shifts: tuple[float, ...] = ()  # alpha_s(draw) - alpha_s(truth), blinded differences
    continuum_sd: float = float('nan')    # quoted continuum-part alpha_s SD (production)
    truth_alpha_offset: float = 0.        # alpha_s(truth) - alpha_s(production), blinded difference

    @property
    def draws(self) -> int:
        return len(self.log_ratios)

    @staticmethod
    def _mean(values) -> tuple[float, float]:
        v = np.asarray(values, float)
        return float(np.mean(v)), float(np.std(v, ddof=1)/np.sqrt(len(v)))

    @property
    def log_ratio_bias(self) -> tuple[float, float]:
        """Mean ln(Lambda_draw/Lambda_truth) and its Monte Carlo error."""
        return self._mean(self.log_ratios)

    @property
    def alpha_bias(self) -> tuple[float, float] | None:
        return self._mean(self.alpha_shifts) if self.alpha_shifts else None

    @property
    def scatter(self) -> float:
        """SD of ln Lambda over draws: the sampling error the Monte Carlo noise actually produces."""
        return float(np.std(self.log_ratios, ddof=1))

    @property
    def coverage(self) -> float:
        """Fraction of draws within the quoted Lambda SD of the truth (0.683 if calibrated)."""
        return float(np.mean(np.abs(self.log_ratios) <= self.log_sd))

    def report(self) -> str:
        mean, error = self.log_ratio_bias
        lines = [f'Closure test, truth = {self.truth}: {self.draws} draws, {len(self.failures)} failed',
                 f'  ln(Lambda_draw/Lambda_truth) = {mean:+.4f} +- {error:.4f} (MC); '
                 f'{mean/self.log_sd:+.2f} of the quoted relative Lambda SD {self.log_sd:.4f}',
                 f'  draw scatter / quoted SD = {self.scatter/self.log_sd:.2f} (the quoted SD also holds the '
                 f'fixed-prior risk and model spread, so < 1 is expected); coverage of +-1 SD = {self.coverage:.2f}']
        if self.alpha_bias is not None:
            bias, berr = self.alpha_bias
            lines.append(f'  alpha_s bias = {bias:+.5f} +- {berr:.5f}; {bias/self.continuum_sd:+.2f} of the quoted '
                         f'continuum alpha_s SD {self.continuum_sd:.5f}')
        if self.truth_log_ratio:
            lines.append(f'  truth vs production: ln(Lambda_truth/Lambda_production) = {self.truth_log_ratio:+.4f}'
                         + (f', alpha_s difference {self.truth_alpha_offset:+.5f}' if self.alpha_shifts else ''))
        lines.extend(f'  failed draw: {f}' for f in self.failures)
        lines.append('  t0, quark masses and external inputs held fixed; blind-invariant ratios and blinded differences only.')
        return '\n'.join(lines)


class _AlphaMap:
    """alpha_s(Lambda_b * s) - alpha_s(Lambda_b) for scalings s, from the production inputs.

    Scaling Lambda by s equals scaling the smearing radius by 1/s (the same
    route as the SFTX scale scenarios). Central values only, on a grid in
    ln s with cubic interpolation; the interpolation error is checked.
    """

    def __init__(self, alpha: StrongCouplingAnalysisResult, low: float, high: float) -> None:
        from scipy.interpolate import CubicSpline
        inputs, running = alpha.prediction.inputs, alpha.configuration.running
        radius = float(gv.mean(inputs.radius.fm))
        center = float(gv.mean(alpha.alpha_s_mz.value))

        def value(log_s: float) -> float:
            changed = replace(inputs, radius=SmearingRadius(radius*np.exp(-log_s), inputs.radius.definition))
            return float(gv.mean(running.run(changed).alpha_s_mz.value)) - center

        span = max(high - low, 1e-3)
        grid = np.linspace(low - .1*span, high + .1*span, 13)
        self._spline = CubicSpline(grid, [value(g) for g in grid])
        middle = .5*(grid[5] + grid[6])
        if abs(self._spline(middle) - value(middle)) > 1e-7:
            raise StrongCouplingError('alpha_s(Lambda) interpolation is not converged')
        self.low, self.high = grid[0], grid[-1]

    def __call__(self, log_s: np.ndarray) -> np.ndarray:
        log_s = np.asarray(log_s, float)
        if np.any(log_s < self.low) or np.any(log_s > self.high):
            raise StrongCouplingError('Lambda scaling outside the interpolated alpha_s map')
        return np.asarray(self._spline(log_s), float)


def _compact(functions: ContinuumBetaFunctions, parameters: dict[tuple[int, int], np.ndarray] | None = None,
             weights: dict[tuple[int, int], float] | None = None) -> ContinuumBetaFunctions:
    """Central (float) copy of the functions, optionally at new member parameters and weights."""
    from ..fitting.compactified import CompactifiedPolynomialModel
    curves = []
    for c, curve in enumerate(functions.curves):
        members = []
        raw = {j: (weights or {}).get((c, j), m.weight) for j, m in enumerate(curve.members)}
        total = sum(raw.values())
        for j, member in enumerate(curve.members):
            if not isinstance(member.bound.model, CompactifiedPolynomialModel):
                raise StrongCouplingError('closure draws are exact only for compactified-polynomial members')
            k = len(member.fluctuation)
            theta = member.parameters if parameters is None or (c, j) not in parameters else tuple(map(float, parameters[c, j]))
            members.append(_Member(member.bound, tuple(theta), raw[j]/total, (0.,)*k, 0., member.denominator))
        curves.append(replace(curve, members=tuple(members)))
    return replace(functions, curves=tuple(curves))


def _log_ratio(normalization: LambdaResult, functions: ContinuumBetaFunctions,
               reference: ContinuumBetaFunctions) -> float:
    """ln(Lambda(functions)/Lambda(reference)) = -int [I - I_reference]; differences only."""
    beta = normalization.configuration.beta
    combined, base = beta.bind(functions), beta.bind(reference)
    top = normalization.reference_coupling
    cuts = sorted({0., top, *[u for u in beta.transition if 0 < u < top],
                   *[r.upper for r in normalization.regions if 0 < r.upper < top]})
    nodes, weights = np.polynomial.legendre.leggauss(48)

    def integral(pieces: int) -> float:
        total = 0.
        for a, b in zip(cuts, cuts[1:]):
            edges = np.linspace(a, b, pieces + 1)
            for lo, hi in zip(edges, edges[1:]):
                u = .5*(hi - lo)*nodes + .5*(hi + lo)
                difference = (np.asarray(combined.integrand(u), float) - np.asarray(base.integrand(u), float))
                total += .5*(hi - lo)*float(weights @ difference)
        return total

    coarse, fine = integral(2), integral(4)
    if abs(fine - coarse) > 1e-9*max(1., abs(fine)):
        raise StrongCouplingError('integrand-difference quadrature is not converged')
    return -fine


@dataclass(frozen=True)
class ClosureTest:
    """Run closure tests on the production chain; see the module docstring."""
    projection: StatisticalProjection
    functions: ContinuumBetaFunctions
    normalization: LambdaResult
    alpha: StrongCouplingAnalysisResult | None = None

    @classmethod
    def build(cls, projection: StatisticalProjection, functions: ContinuumBetaFunctions,
              normalization: LambdaResult, alpha: StrongCouplingAnalysisResult | None = None) -> ClosureTest:
        """``functions`` are the LIVE compact functions the projection was built from.

        Without ``alpha`` the results are in ln Lambda only.
        """
        if not isinstance(projection, StatisticalProjection) or not isinstance(normalization, LambdaResult) \
                or not isinstance(functions, ContinuumBetaFunctions) \
                or (alpha is not None and not isinstance(alpha, StrongCouplingAnalysisResult)):
            raise StrongCouplingError('pass the projection, live functions, Lambda result and optionally alpha_s')
        # Each compact member's parameters are its joint member's fitted coefficients.
        for c, offset, k, weight, original in projection.layout:
            member = functions.curves[c].members[[o for cc, o, *_ in projection.layout if cc == c].index(offset)]
            if not np.array_equal(np.asarray(original.evidence.means[:k], float), np.asarray(member.parameters)):
                raise StrongCouplingError('projection layout does not match these continuum functions')
        _compact(functions)  # rejects unsupported member models up front
        return cls(projection, functions, normalization, alpha)

    def _truth_data(self, truth: ClosureTruth | None) -> np.ndarray:
        p = self.projection
        if truth is None:
            return p._truth(None)
        centre = p.means.copy()
        by_key = {(j.region, j.flow, j.observable): j for j in truth.joint.curves}
        done = np.zeros(len(centre), bool)
        for (key, _), window in p.windows.items():
            if key not in by_key:
                raise StrongCouplingError(f'closure truth has no curve {key}')
            curve = by_key[key]
            rows = np.array([r for r in window.rows if p.catalog[r][0] == 'y' and not done[r]], dtype=np.intp)
            if not len(rows):
                continue
            info = [p.catalog[r] for r in rows]
            x = np.array([p.couplings[b, t, o] for _, b, t, o in info])
            times = np.array([t for _, _, t, _ in info])
            observables = np.array([o for *_, o in info])
            total, value = np.zeros(len(rows)), np.zeros(len(rows))
            for member, w in zip(curve.members, curve.weights):
                inside = (times >= member.window[0] - 1e-12) & (times <= member.window[1] + 1e-12)
                if not np.any(inside):
                    continue
                y = member.bound.evaluate(x[inside], 1/times[inside], member.evidence.means,
                                          observables[inside] if member.bound.observables else None)
                value[inside] += w*np.asarray(y, float)
                total[inside] += w
            if np.any(total <= 0):
                raise StrongCouplingError('closure truth windows do not cover every fitted flow time')
            centre[rows] = value/total
            done[rows] = True
        return centre

    def run(self, *, draws: int = 32, seed: int = 0, truth: ClosureTruth | None = None,
            noise: float = 1.) -> ClosureResult:
        """``noise`` scales the drawn Monte Carlo noise (1 = measured; 0 checks the truth is recovered)."""
        if isinstance(draws, bool) or not isinstance(draws, int) or draws < 4:
            raise StrongCouplingError('a closure test needs at least four draws')
        if not np.isfinite(noise) or noise < 0:
            raise StrongCouplingError('noise scale must be finite and non-negative')
        p = self.projection
        central = _compact(self.functions)
        name = 'the estimator\'s own average (estimator bias)' if truth is None else truth.name
        reference = central if truth is None else _compact(truth.functions)
        truth_shift = 0. if truth is None else _log_ratio(self.normalization, reference, central)
        centre = self._truth_data(truth)
        roots = p._roots(list(p.pieces))
        rng = np.random.default_rng(seed)
        positions = {}
        for c in sorted({entry[0] for entry in p.layout}):
            for j, i in enumerate(i for i, entry in enumerate(p.layout) if entry[0] == c):
                positions[i] = (c, j)
        ratios, failures = [], []
        for d in range(draws):
            pseudo = centre.copy()
            for rows, root in roots:
                pseudo[rows] += noise*(root @ rng.standard_normal(root.shape[1]))
            try:
                _, _, solutions = p._refit(list(p.pieces), None, pseudo)
                weights = p._weights(solutions, None)
                parameters = {positions[i]: np.asarray(solved.means[:entry[2]], float)
                              for i, (entry, (solved, _)) in enumerate(zip(p.layout, solutions))}
                drawn = _compact(self.functions, parameters, {positions[i]: float(w) for i, w in enumerate(weights)})
                ratios.append(_log_ratio(self.normalization, drawn, reference))
            except (StrongCouplingError, LambdaError, ValueError) as error:
                failures.append(f'draw {d}: {error}')
        if len(ratios) < 4:
            raise StrongCouplingError('fewer than four closure draws succeeded:\n' + '\n'.join(failures))
        ratios_array = np.asarray(ratios)
        result = ClosureResult(name, tuple(map(float, ratios_array)), float(self.normalization.fractional_error),
                               tuple(failures), truth_shift)
        if self.alpha is None:
            return result
        mapping = _AlphaMap(self.alpha, float(min(ratios_array.min() + truth_shift, truth_shift, 0.)),
                            float(max(ratios_array.max() + truth_shift, truth_shift, 0.)))
        truth_alpha = float(mapping(np.array([truth_shift]))[0])
        shifts = mapping(ratios_array + truth_shift) - truth_alpha
        continuum = p.current_variance - p.fixed_variance - p.systematic_variance
        return replace(result, alpha_shifts=tuple(map(float, shifts)),
                       continuum_sd=float(np.sqrt(max(continuum, 0.))), truth_alpha_offset=truth_alpha)
