"""Linear-flow coupling of a free massive field in two dimensions: a reference for massive phases.

The coupling g^2 = 16 pi t B / A = -4 pi dlnA/dlnt (``theory/systems.py``) of a field with two-point
function G(p) is 8 pi t <p^2>, the mean of p^2 with weight G(p) exp(-2 t p^2), because
A(t) = int d^2p G(p) exp(-2 t p^2). For a single pole, G = 1 / (p^2 + m^2), with u = 2 t m^2:

    A  proportional to  exp(u) E1(u),          g^2(u) = 4 pi [1 / (exp(u) E1(u)) - u],
    beta = -t dg^2/dt = -u dg^2/du = 4 pi [(u f - 1) / f^2 + u],     f = exp(u) E1(u),

with E1 the exponential integral (f' = f - 1/u). Limits: g^2 -> 4 pi (1 - 1/u) at long flow time,
which is the model-independent massive end beta = -(4 pi - g^2) of ``kosterlitz_thouless.py``;
g^2 -> 4 pi / ln(1/u) at short flow time, the free massless field.

What it is and is not. The spin two-point function of an interacting massive phase is this pole plus
a multi-particle continuum that starts at a multiple of the mass, and at short distance it is the
critical power law, not a logarithm. The curve is therefore not the beta function of any of the
models here; it is what the one-particle pole alone would give. It is useful near the long-flow-time
end, where the pole dominates: the minimum of beta, -1.70305 at g^2 = 8.18812, is to be compared
with the measured minima of the massive sides. Derivation: this module (tests/test_theory_systems.py
checks the limits, the derivative and the minimum numerically).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import hyperu

TRIVIAL_END = 4.0 * math.pi


def _f(u):
    """exp(u) E1(u) = U(1, 1, u), stable at large u."""
    return hyperu(1.0, 1.0, np.asarray(u, dtype=float))


def coupling(u):
    """g^2 at u = 2 t m^2 > 0."""
    u = np.asarray(u, dtype=float)
    return TRIVIAL_END * (1.0 / _f(u) - u)


def beta(u):
    """beta = -t dg^2/dt at u = 2 t m^2 > 0."""
    u = np.asarray(u, dtype=float)
    f = _f(u)
    with np.errstate(over="ignore", invalid="ignore"):
        closed = TRIVIAL_END * ((u * f - 1.0) / (f * f) + u)
    # The closed form cancels at large u; there the expansion of g^2 / 4 pi = 1 - 1/u + 3/u^2 - 13/u^3 + 71/u^4 - 461/u^5
    # (from f = sum_k (-1)^k k! / u^(k+1)) is exact to better than 1e-9 of the leading term for u > 200.
    w = 1.0 / np.maximum(u, 1.0)
    series = -TRIVIAL_END * w * (1.0 + w * (-6.0 + w * (39.0 + w * (-284.0 + w * 2305.0))))
    return np.where(u > 200.0, series, closed)


def beta_of_coupling(g2):
    """beta as a function of g^2 in (0, 4 pi), by inverting the monotonic g^2(u)."""
    values = np.atleast_1d(np.asarray(g2, dtype=float))
    if np.any((values <= 0.0) | (values >= TRIVIAL_END)):
        raise ValueError("the free massive coupling lies strictly between 0 and 4 pi")
    # g^2 > 4 pi (1 - 1/u) and g^2 < 4 pi / ln(1/u) bracket the root.
    out = np.array([float(beta(brentq(lambda u: float(coupling(u)) - value, 1e-300, 2.0 * TRIVIAL_END / (TRIVIAL_END - value) + 2.0,
                                      xtol=1e-300, rtol=1e-14))) for value in values])
    return out.reshape(np.shape(g2)) if np.ndim(g2) else float(out[0])


def minimum() -> tuple[float, float]:
    """(g^2, beta) at the minimum of beta."""
    result = minimize_scalar(lambda u: float(beta(u)), bounds=(0.1, 5.0), method="bounded", options={"xatol": 1e-12})
    return float(coupling(result.x)), float(result.fun)


__all__ = ["TRIVIAL_END", "beta", "beta_of_coupling", "coupling", "minimum"]
