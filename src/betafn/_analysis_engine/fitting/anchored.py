"""Continuum families anchored on exact end-point knowledge instead of a weak-coupling expansion.

A gauge-theory continuum family matches the perturbative series at g^2 = 0
(``interpolation_models``, ``compactified``). A theory whose beta function is known exactly at both
ends of a trajectory (fixed-point couplings, their slopes or higher Taylor coefficients) gets the
analogous construction here:

    beta(x) = F(x) + E(x) * sum_{k=0..degree} c_k T_k(u(x)),        x = g^2,

where, on the interval [a, b] between the two ends,
- F is the polynomial of lowest degree that vanishes at a and at b and reproduces the declared
  Taylor coefficients there (beta = sum_j low_taylor[j-1] (x - a)^j near a, likewise at b);
- E = (x - a)^(m_a + 1) (b - x)^(m_b + 1) / (b - a)^(m_a + m_b + 2), with m the number of declared
  coefficients at each end, so that the free part cannot change anything that was declared (an
  end at which nothing is declared contributes no condition to F and no factor to E);
- T_k are Chebyshev polynomials in u in [-1, 1], with u linear in x or, with ``compactification`` c,
  linear in w = (x - a)(b - a + c) / [(x - a + c)(b - a)] (a Moebius map that resolves the region
  near a when the interval is long compared with the scale c on which beta varies there).

The family is linear in its parameters and carries no perturbative input, so it is admissible for
theories without a weak-coupling expansion. The anchors come from the theory's analytic reference
(``theory/kosterlitz_thouless.py``, ``theory/loop_model.py``). Construction and tests: this toolkit
(tests/test_anchored.py); the strategy of constraining the continuum by its known ends is the one
of the compactified gauge families (docs/compactified-continuum.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError


@dataclass(frozen=True)
class EndpointAnchor:
    """What is known exactly at the two ends [low, high] of a trajectory.

    low_taylor[j-1] is the coefficient of (x - low)^j in beta near ``low`` and high_taylor[j-1] that
    of (x - high)^j near ``high``; beta vanishes at both ends. An empty tuple declares only the zero.
    ``low_zero=False`` or ``high_zero=False`` declares nothing at that end, which then only bounds
    the interval (a trajectory known at one end, fitted up to a chosen coupling); no Taylor
    coefficients may be given there. ``label`` names the anchor in reports.
    """

    low: float
    high: float
    low_taylor: tuple[float, ...] = ()
    high_taylor: tuple[float, ...] = ()
    label: str = ""
    low_zero: bool = True
    high_zero: bool = True

    def __post_init__(self) -> None:
        if not (np.isfinite(self.low) and np.isfinite(self.high) and self.low < self.high):
            raise ConfigurationError("an anchor needs finite ends with low < high")
        for name in ("low_taylor", "high_taylor"):
            values = tuple(float(v) for v in getattr(self, name))
            if not all(np.isfinite(values)):
                raise ConfigurationError(f"{name} must contain finite coefficients")
            object.__setattr__(self, name, values)
        if (not self.low_zero and self.low_taylor) or (not self.high_zero and self.high_taylor):
            raise ConfigurationError("Taylor coefficients need the zero at that end")
        if not (self.low_zero or self.high_zero):
            raise ConfigurationError("an anchor declares the behaviour at one end at least")

    @property
    def width(self) -> float:
        return self.high - self.low

    def fixed_coefficients(self) -> np.ndarray:
        """Coefficients of F in powers of y = (x - low) / width, lowest first."""
        ma, mb = len(self.low_taylor), len(self.high_taylor)
        size = (ma + 1 if self.low_zero else 0) + (mb + 1 if self.high_zero else 0)
        # Unknowns: p_0..p_{size-1} of F(y) = sum p_i y^i. Conditions: the value and the first ma
        # derivatives at y = 0, the value and the first mb derivatives at y = 1 (at the declared ends).
        rows, target = [], []
        for order in range(ma + 1) if self.low_zero else ():
            row = np.zeros(size)
            row[order] = 1.0                                          # F^(order)(0) / order!
            rows.append(row)
            target.append(0.0 if order == 0 else self.low_taylor[order - 1] * self.width ** order)
        for order in range(mb + 1) if self.high_zero else ():
            row = np.array([_binomial(i, order) for i in range(size)], dtype=float)      # F^(order)(1) / order!
            rows.append(row)
            target.append(0.0 if order == 0 else self.high_taylor[order - 1] * self.width ** order)
        return np.linalg.solve(np.array(rows), np.array(target))

    def fixed(self, x):
        y = (x - self.low) / self.width
        value = 0.0
        for coefficient in self.fixed_coefficients()[::-1]:
            value = value * y + coefficient
        return value

    def envelope(self, x):
        y = (x - self.low) / self.width
        value = 1.0 + 0.0 * y
        if self.low_zero:
            value = value * y ** (len(self.low_taylor) + 1)
        if self.high_zero:
            value = value * (1.0 - y) ** (len(self.high_taylor) + 1)
        return value

    def describe(self) -> str:
        def end(value, zero, taylor):
            return f"{value:.6g} ({'zero, Taylor coefficients ' + str(taylor or 'none') if zero else 'nothing declared'})"
        return f"{self.label or 'anchor'}: from {end(self.low, self.low_zero, self.low_taylor)} to {end(self.high, self.high_zero, self.high_taylor)}"


def _binomial(n: int, k: int) -> float:
    if k > n:
        return 0.0
    value = 1.0
    for index in range(k):
        value = value * (n - index) / (index + 1)
    return value


@dataclass(frozen=True)
class AnchoredPolynomialModel:
    """beta(x) = F(x) + E(x) sum_k c_k T_k(u(x)) on an ``EndpointAnchor`` (module docstring).

    degree: degree of the free Chebyshev polynomial; degree + 1 parameters, all linear.
    compactification: None for u linear in x, or the scale c of the Moebius map anchored at the
    lower end.
    """

    anchor: EndpointAnchor
    degree: int = 4
    compactification: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.anchor, EndpointAnchor):
            raise ConfigurationError("AnchoredPolynomialModel needs an EndpointAnchor")
        if isinstance(self.degree, bool) or not isinstance(self.degree, int) or self.degree < 0:
            raise ConfigurationError("degree must be a non-negative integer")
        if self.compactification is not None and not (np.isfinite(self.compactification) and self.compactification > 0):
            raise ConfigurationError("compactification must be a positive scale or None")

    @property
    def parameter_count(self) -> int:
        return self.degree + 1

    @property
    def interval(self) -> tuple[float, float]:
        return self.anchor.low, self.anchor.high

    def coordinate(self, x):
        """u in [-1, 1] on the anchor's interval."""
        y = (x - self.anchor.low) / self.anchor.width
        if self.compactification is not None:
            ratio = self.compactification / self.anchor.width
            y = y * (1.0 + ratio) / (y + ratio)
        return 2.0 * y - 1.0

    def basis(self, x) -> list:
        """E(x) T_k(u(x)), k = 0..degree; works on numbers, arrays and GVars."""
        u = self.coordinate(x)
        envelope = self.anchor.envelope(x)
        polynomials = [1.0 + 0.0 * u, u]
        for _ in range(2, self.degree + 1):
            polynomials.append(2.0 * u * polynomials[-1] - polynomials[-2])
        return [envelope * polynomials[k] for k in range(self.degree + 1)]

    def evaluate(self, x, theory, parameters):
        """theory (perturbative coefficients) is accepted for the interface and not used."""
        value = self.anchor.fixed(x)
        for coefficient, column in zip(parameters, self.basis(x)):
            value = value + coefficient * column
        return value

    def describe(self) -> str:
        variable = "x" if self.compactification is None else f"a Moebius coordinate with scale {self.compactification:g}"
        return f"anchored polynomial of degree {self.degree} in {variable}; {self.anchor.describe()}"


__all__ = ["AnchoredPolynomialModel", "EndpointAnchor"]
