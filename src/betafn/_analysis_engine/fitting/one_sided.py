"""Continuum families that approach a perturbative baseline from one side and never cross it.

    f(x) = B(x) + s A x^(p+m) exp(q(x)),    q(x) = sum_{k=k0..degree} a_k [T_k(u) - T_k(-1) [k0 = 1]],
    u = 2 x / scale - 1,

with x = g^2 and
- B(x) = sum_{j<m} c_j x^(p+j) the baseline: explicit coefficients (``baseline``, e.g. the one-loop gamma_m
  6 C_F/(16 pi^2) with p = 1) or the first ``loops`` terms of the gauge beta function of the theory
  (c_j = -theory[j], p = 2, the convention of ``interpolation_models``);
- s = +1 or -1 the side: f - B has the sign s at every x > 0, so f lies on one side of the baseline everywhere and
  approaches it as x -> 0;
- T_k Chebyshev polynomials, u in [-1, 1] for 0 <= x <= scale (``scale`` above every fitted coupling; it sets the
  basis, the family itself does not depend on it beyond that);
- A and k0: with ``matched_next`` the coefficient of x^(p+m) is the theory's next one, -theory[m], which must have the
  sign s; then A = |theory[m]|, k0 = 1 and q(0) = 0, so that coefficient is reproduced exactly (e.g. the universal
  two-loop gauge coefficient). Otherwise A = 1 and k0 = 0: the next coefficient s exp(q(0)) is fitted, its sign fixed.

The exponential makes the sign of the remainder hold for any parameter values, so it is a property of the family and
not of a particular fit. The family is nonlinear in a_k; ``initial`` starts from the linear least-squares fit of
log[s (y - B)/(A x^(p+m))] in the same basis on the points where that is defined. The Chebyshev basis keeps the a_k of
order one; in monomials of x/scale, cubic exponents needed cancelling coefficients of order 10-30.
Tests: tests/test_one_sided.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError


def _exp(values):
    """exp of numbers, float arrays, GVars and object arrays of GVars."""
    if isinstance(values, gv.GVar):
        return gv.exp(values)
    array = np.asarray(values)
    if array.dtype != object:
        return np.exp(array)
    return np.array([gv.exp(v) if isinstance(v, gv.GVar) else math.exp(v) for v in array.flat],
                    dtype=object).reshape(array.shape)


@dataclass(frozen=True)
class OneSidedModel:
    """f = B + s A x^(p+m) exp(q(x/scale)) (module docstring).

    weak_power: p. baseline: explicit coefficients c_j of B; or loops: the number of gauge beta-function terms of
    the theory in B (p must then be 2). sign: s. matched_next: fix the coefficient after B to the theory's next one.
    degree: highest Chebyshev degree in q. Parameters: a_k, k = k0..degree.
    """

    weak_power: int = 1
    baseline: tuple[float, ...] = ()
    loops: int = 0
    sign: int = 1
    matched_next: bool = False
    degree: int = 2
    scale: float = 10.0
    label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "baseline", tuple(float(c) for c in self.baseline))
        for name, minimum in (("weak_power", 1), ("loops", 0), ("degree", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ConfigurationError(f"{name} must be an integer >= {minimum}")
        if self.baseline and self.loops:
            raise ConfigurationError("give either explicit baseline coefficients or loops, not both")
        if not self.baseline and not self.loops:
            raise ConfigurationError("a one-sided family needs a baseline (coefficients or loops)")
        if self.loops and self.weak_power != 2:
            raise ConfigurationError("a gauge beta-function baseline starts at x^2 (weak_power=2)")
        if self.loops > 2:
            raise ConfigurationError("loops must be 1 or 2")
        if not all(np.isfinite(self.baseline)):
            raise ConfigurationError("baseline coefficients must be finite")
        if isinstance(self.sign, bool) or self.sign not in (-1, 1):
            raise ConfigurationError("sign must be -1 or +1")
        if self.matched_next and not self.loops:
            raise ConfigurationError("matched_next takes the next coefficient from the theory (needs loops)")
        if self.matched_next and self.degree < 1:
            raise ConfigurationError("matched_next needs degree >= 1 (at least one free parameter)")
        if not (np.isfinite(self.scale) and self.scale > 0):
            raise ConfigurationError("scale must be positive and finite")

    @property
    def parameter_count(self) -> int:
        return self.degree + (0 if self.matched_next else 1)

    @property
    def first_power(self) -> int:
        """k0: the lowest power of z in q."""
        return 1 if self.matched_next else 0

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(f"a{k}" for k in range(self.first_power, self.degree + 1))

    def _baseline(self, theory) -> tuple[float, ...]:
        if self.baseline:
            return self.baseline
        return tuple(-float(theory[j]) for j in range(self.loops))

    def _amplitude(self, theory) -> float:
        if not self.matched_next:
            return 1.0
        coefficient = -float(theory[self.loops])
        if not np.isfinite(coefficient) or coefficient == 0.0 or np.sign(coefficient) != self.sign:
            raise ConfigurationError(f"the theory's next coefficient {coefficient:g} does not have the declared sign "
                                     f"{self.sign:+d}")
        return abs(coefficient)

    def fixed(self, x, theory):
        """The baseline B(x)."""
        return sum(c * x ** (self.weak_power + j) for j, c in enumerate(self._baseline(theory)))

    def columns(self, x) -> list:
        """The basis functions of q: T_k(u) for k >= k0, shifted to vanish at x = 0 when k0 = 1."""
        u = 2.0 * x / self.scale - 1.0
        polynomials = [1.0 + 0.0 * u, u]
        for _ in range(2, self.degree + 1):
            polynomials.append(2.0 * u * polynomials[-1] - polynomials[-2])
        return [polynomials[k] - (float((-1) ** k) if self.matched_next else 0.0)
                for k in range(self.first_power, self.degree + 1)]

    def exponent(self, x, parameters):
        return sum(a * column for a, column in zip(parameters, self.columns(x)))

    def evaluate(self, x, theory, parameters):
        """f(x); works on numbers, arrays and GVars."""
        power = self.weak_power + len(self._baseline(theory))
        return (self.fixed(x, theory)
                + self.sign * self._amplitude(theory) * x ** power * _exp(self.exponent(x, parameters)))

    def initial(self, x, y, theory) -> np.ndarray:
        """Least squares of log[s (y - B)/(A x^(p+m))] in z on the points where it is defined; zeros (a_0 = log of the
        median remainder, or -5) where too few points remain."""
        x, y = np.asarray(gv.mean(x), dtype=float), np.asarray(gv.mean(y), dtype=float)
        power = self.weak_power + len(self._baseline(theory))
        remainder = self.sign * (y - self.fixed(x, theory)) / (self._amplitude(theory) * x ** power)
        keep = (x > 0) & np.isfinite(remainder) & (remainder > 0)
        parameters = np.zeros(self.parameter_count)
        if np.count_nonzero(keep) <= self.parameter_count:
            if not self.matched_next:
                parameters[0] = math.log(float(np.median(remainder[keep]))) if np.any(keep) else -5.0
            return parameters
        design = np.column_stack(self.columns(x[keep]))
        return np.linalg.lstsq(design, np.log(remainder[keep]), rcond=None)[0]

    def describe(self) -> str:
        base = (f"explicit baseline {self.baseline} x^{self.weak_power}..." if self.baseline
                else f"{self.loops}-loop gauge beta function")
        nxt = "next coefficient from the theory" if self.matched_next else "next coefficient fitted, sign fixed"
        return (f"one-sided family: {base} + ({self.sign:+d}) x^(p+m) exp(Chebyshev series of degree {self.degree} on "
                f"[0, {self.scale:g}]); {nxt}" + (f"; {self.label}" if self.label else ""))


__all__ = ["OneSidedModel"]
