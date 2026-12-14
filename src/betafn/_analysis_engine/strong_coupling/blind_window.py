"""True alpha_s values compatible with a blinded one, from public information only.

The blind multiplies Lambda by an unknown factor f drawn uniformly from the
DECLARED range [0.5, 1.5) (lambda_parameter.blinding.DECLARED_FACTOR_RANGE).
The true Lambda is then Lambda_b/f for some f in that range, so the true
alpha_s is alpha_s(Lambda_b/f). Everything here is a deterministic function of
(the blinded result, the declared range, a hypothesis supplied by the caller).
No blind object, seed, factor or file is read or accepted, so the output carries
no information about f beyond what the blinded value already does.

What it can tell you: the interval and the uniform-f distribution of
compatible true values, and how often the blind ALONE produces a given offset
of the blinded value from a hypothesized true value. What it cannot tell you,
by construction: where in that interval the truth lies.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import gvar as gv
import numpy as np

from ..lambda_parameter.blinding import DECLARED_FACTOR_RANGE
from ..theory.msbar import StrongCouplingError
from .analysis import StrongCouplingAnalysisResult
from .api import SmearingRadius


@dataclass(frozen=True)
class BlindCompatibility:
    """alpha_s(Lambda_b*s) on a wide grid of scalings s (blinded inputs only).

    Over the declared range the true value is alpha_s(Lambda_b/f), i.e. s = 1/f.
    The wider grid (s from 1/3 to 4) serves hypotheses for offset_probability.
    """
    blinded_alpha: float
    log_scales: tuple[float, ...]
    values: tuple[float, ...]             # alpha_s(Lambda_b * exp(log_scale)), central
    blinded_sd: float                     # working SD of the blinded result (blind-invariant)

    @classmethod
    def from_result(cls, alpha: StrongCouplingAnalysisResult, *, points: int = 61) -> BlindCompatibility:
        """Uses only the blinded inputs and the running of ``alpha``: Lambda*s equals radius/s."""
        if not isinstance(alpha, StrongCouplingAnalysisResult):
            raise StrongCouplingError('pass a StrongCouplingAnalysisResult')
        if isinstance(points, bool) or not isinstance(points, int) or points < 9:
            raise StrongCouplingError('points must be an integer >= 9')
        inputs, running = alpha.prediction.inputs, alpha.configuration.running
        radius = float(gv.mean(inputs.radius.fm))
        log_scales = np.linspace(np.log(1/3), np.log(4.), points)
        values = [float(gv.mean(running.run(replace(inputs, radius=SmearingRadius(
                  radius*np.exp(-x), inputs.radius.definition))).alpha_s_mz.value)) for x in log_scales]
        if np.any(np.diff(values) <= 0):
            raise StrongCouplingError('alpha_s is not monotone in Lambda on the grid')
        record = alpha.budget.to_record()
        return cls(float(gv.mean(alpha.alpha_s_mz.value)), tuple(map(float, log_scales)), tuple(values),
                   float(record['working_combined_sd']))

    def _alpha(self, log_scale) -> np.ndarray:
        x = np.asarray(log_scale, float)
        if np.any(x < self.log_scales[0]) or np.any(x > self.log_scales[-1]):
            raise StrongCouplingError('Lambda scaling outside the computed grid; use a hypothesis nearer the blinded value')
        from scipy.interpolate import CubicSpline
        return np.asarray(CubicSpline(self.log_scales, self.values)(x), float)

    @property
    def factors(self) -> np.ndarray:
        low, high = DECLARED_FACTOR_RANGE
        return np.linspace(low, high, 101)

    @property
    def alphas(self) -> np.ndarray:
        """True central value if the factor were f, for f over the declared range."""
        return self._alpha(-np.log(self.factors))

    @property
    def interval(self) -> tuple[float, float]:
        """Every true central value the declared range allows."""
        return min(self.alphas), max(self.alphas)

    def quantiles(self, probabilities=(.01, .025, .05, .16, .25, .5, .75, .84, .95, .975, .99)) -> tuple[float, ...]:
        """Quantiles of the true central value if f is uniform over the declared range."""
        low, high = DECLARED_FACTOR_RANGE
        probabilities = tuple(probabilities)
        if any(not np.isfinite(q) or not 0 <= q <= 1 for q in probabilities):
            raise StrongCouplingError('quantile probabilities must be finite and in [0, 1]')
        return tuple(float(self._alpha(-np.log(low + (high - low)*(1 - q)))) for q in probabilities)

    def cdf(self, value: float) -> float:
        """Uniform-factor sensitivity percentile, not a posterior probability."""
        from scipy.optimize import brentq
        lo, hi = self.interval
        if not np.isfinite(value):
            raise StrongCouplingError('CDF value must be finite')
        if value <= lo:
            return 0.
        if value >= hi:
            return 1.
        low, high = DECLARED_FACTOR_RANGE
        factor = brentq(lambda f: float(self._alpha(-np.log(f))) - value, low, high)
        return float((high - factor)/(high - low))

    @property
    def mean(self) -> float:
        """Mean induced by a uniform factor; measurement uncertainty excluded."""
        nodes, weights = np.polynomial.legendre.leggauss(96)
        low, high = DECLARED_FACTOR_RANGE
        factors = low + (high - low)*(nodes + 1)/2
        return float(weights @ self._alpha(-np.log(factors))/2)

    def density(self, factors: np.ndarray) -> np.ndarray:
        """Density per unit alpha, evaluated at alpha(Lambda_b/f)."""
        from scipy.interpolate import CubicSpline
        factors = np.asarray(factors, float)
        low, high = DECLARED_FACTOR_RANGE
        if not np.isfinite(factors).all() or np.any((factors < low) | (factors > high)):
            raise StrongCouplingError('density factors must be inside the declared range')
        derivative = CubicSpline(self.log_scales, self.values)(-np.log(factors), 1)
        if np.any(derivative <= 0):
            raise StrongCouplingError('compatibility interpolation is not strictly monotone')
        return factors/((high - low)*derivative)

    @property
    def mode(self) -> float:
        """Global density mode in alpha coordinates (possibly at a boundary)."""
        from scipy.interpolate import CubicSpline
        low, high = DECLARED_FACTOR_RANGE
        spline = CubicSpline(self.log_scales, self.values)
        candidates = [low, high]
        # p(alpha(x)) = exp(-x)/A'(x)/(high-low), x = log(Lambda/Lambda_b).
        # Its stationary points satisfy A' + A'' = 0, a quadratic per spline segment.
        for i, left in enumerate(spline.x[:-1]):
            cubic, quadratic, linear, _ = spline.c[:, i]
            for root in np.roots([3*cubic, 2*quadratic + 6*cubic, linear + 2*quadratic]):
                if abs(root.imag) < 1e-12 and 0 <= root.real <= spline.x[i+1] - left:
                    factor = float(np.exp(-(left + root.real)))
                    if low <= factor <= high:
                        candidates.append(factor)
        factor = max(candidates, key=lambda f: float(self.density(f)))
        return float(self._alpha(-np.log(factor)))

    def offset_probability(self, hypothesis: float, offset: float) -> float:
        """P(blinded - true >= offset | true central value = hypothesis), from the blind alone.

        For a true value T (Lambda_T = Lambda_b*s_T) the blinded value under factor
        f is alpha_s(Lambda_b*s_T*f), with f uniform over the declared range.
        """
        low, high = DECLARED_FACTOR_RANGE
        values = np.asarray(self.values)
        if not values[0] <= hypothesis <= values[-1]:
            raise StrongCouplingError('hypothesis lies outside the computed grid')
        log_truth = float(np.interp(hypothesis, values, self.log_scales))
        grid = low + (high - low)*(np.arange(4000) + .5)/4000
        return float(np.mean(self._alpha(log_truth + np.log(grid)) >= hypothesis + offset))

    def report(self) -> str:
        lo, hi = self.interval
        probabilities = (.01, .025, .05, .16, .25, .5, .75, .84, .95, .975, .99)
        q = self.quantiles(probabilities)
        return '\n'.join((
            f'Blinded alpha_s(MZ) = {self.blinded_alpha:.5f} (working SD {self.blinded_sd:.5f})',
            f'True central values compatible with the declared blind range {DECLARED_FACTOR_RANGE}: '
            f'[{lo:.5f}, {hi:.5f}]',
            'Uniform-factor sensitivity quantiles (probability: alpha_s): ' +
            ', '.join(f'{100*p:g}%: {v:.5f}' for p, v in zip(probabilities, q)),
            f'Uniform-factor mean={self.mean:.5f}; median={self.quantiles((.5,))[0]:.5f}; mode={self.mode:.5f}',
            f'Blinded value percentile in this sensitivity distribution: {100*self.cdf(self.blinded_alpha):.1f}%',
            'This is a transformation of a uniform factor, not a posterior for true alpha_s; measurement errors are excluded.',
            'Computed from blinded inputs and the declared range only; it says nothing about which value is true.'))
