"""Height (solid-on-solid) models on the square lattice and their linear-flow coupling.

A height model has one integer or real height h per site with a weight per nearest-neighbour pair
that depends on the height difference, invariant under h -> h + 1. In its rough phase the heights are
a free massless field at long distance, <(h_x - h_0)^2> = (g^2 / pi) ln |x|, a line of fixed points
labelled by g^2; the roughening transition is the Kosterlitz-Thouless point at g^2 = 2 / pi, beyond
which the surface is smooth (massive). Actions (``systems.HeightModel``):

    dual_xy             weight I_|d|(1/T) per pair: the exact dual of the XY model at temperature T
                        (rough heights = low-temperature spins). Bare coupling T.
    discrete_gaussian   weight exp(-(K/2) d^2): the dual of the Villain model. Bare coupling K.
    sine_gordon         real heights, exp(-(K/2) d^2) per pair and exp(lam cos 2 pi h) per site; lam -> infinity
                        is the discrete Gaussian model, lam -> 0 the free field. Bare coupling K at fixed lam.

Coupling. The linear flow h_t = exp(t Laplacian) h and B(t) = (1/V) sum (1/2) |grad h_t|^2 give, in
the lattice Gaussian theory with action (1 / 2 g^2) (grad h)^2, exactly B = g^2 S_W(t, L) with
``gaussian_sum``. So

    g^2_h(t) = <B(t)> / S_W(t, L)

has no normalisation ambiguity and no finite-volume effect in the free theory. With
x = 2 - pi g^2_h and l = (1/2) ln t the universal critical flow into the fixed point is

    dx/dl = x^2 - x^3/2 + O(x^4),   i.e.   2 pi beta_h = x^2 - x^3/2,   beta_h = -t dg^2_h/dt

(second coefficient: Pelissetto and Vicari, Phys. Rev. E 87 (2013) 032105, as in
``kosterlitz_thouless.py``). Off the critical trajectory c' = 2 pi beta_h - (x^2 - x^3/2) is constant
along a flow at leading order: negative on the rough side (the flow stops on the fixed line),
positive on the smooth side (it runs through). ``height_spin_map`` converts this coupling to the
coupling of the XY spin field.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

ACTIONS = ("dual_xy", "discrete_gaussian", "sine_gordon")


def gaussian_sum(times: ArrayLike, size: int) -> NDArray[np.float64]:
    """S_W(t, L) = (1 / 2V) sum over nonzero momenta of exp(-2 t p^2) on an L x L periodic lattice.

    p^2 is the lattice momentum 4 sin^2(p_x/2) + 4 sin^2(p_y/2). For 1 << t << L^2 it tends to 1 / (16 pi t).
    """
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 2:
        raise ValueError("size must be an integer of at least two")
    times = np.asarray(times, dtype=float)
    if np.any(times < 0):
        raise ValueError("flow times must be non-negative")
    one = np.exp(-8.0 * times[..., None] * np.sin(math.pi * np.arange(size) / size) ** 2).sum(axis=-1)
    return (one * one - 1.0) / (2.0 * size * size)


@dataclass(frozen=True)
class HeightModelFlow:
    """What is known about the flow of the height coupling near the roughening point."""

    #: g^2_h at the Kosterlitz-Thouless (roughening) point.
    fixed_point: float = 2.0 / math.pi
    #: Coefficient of x^3 in dx/dl on the critical trajectory.
    cubic_coefficient: float = -0.5

    def x(self, g2: ArrayLike):
        """x = 2 - pi g^2_h: zero at the fixed point, negative on the critical trajectory flowing into it."""
        return 2.0 - math.pi * np.asarray(g2)

    def critical(self, g2: ArrayLike, order: int = 2):
        """beta_h on the critical trajectory, to leading (1) or next (2) order in x."""
        if order not in (1, 2):
            raise ValueError("order must be 1 (leading) or 2 (next-to-leading)")
        x = self.x(g2)
        return (x * x + (self.cubic_coefficient * x ** 3 if order == 2 else 0.0)) / (2.0 * math.pi)

    def off_critical(self, g2: ArrayLike, c: float):
        """beta_h of a flow with invariant c: 2 pi beta_h = x^2 - x^3/2 + c."""
        return self.critical(g2, order=2) + c / (2.0 * math.pi)

    def invariant(self, g2, beta):
        """c' = 2 pi beta_h - (x^2 - x^3/2) from a measured (g^2_h, beta_h); zero on the critical trajectory up to x^4."""
        x = self.x(g2)
        return 2.0 * math.pi * np.asarray(beta) - (x * x + self.cubic_coefficient * x ** 3)

    def reference_curves(self, coupling_range: tuple[float, float] | None = None):
        """(order, label, g^2_h, beta_h) tuples for comparison plots, drawn for |x| <= 0.6."""
        low, high = coupling_range if coupling_range is not None else (0.0, math.inf)
        a, b = max(self.fixed_point, low), min(self.fixed_point + 0.6 / math.pi, high)
        if b <= a:
            return ()
        grid = np.linspace(a, b, 120)
        return ((1, "Kosterlitz, leading order (critical trajectory)", tuple(grid), tuple(self.critical(grid, order=1))),
                (2, "next order (universal)", tuple(grid), tuple(self.critical(grid, order=2))))


__all__ = ["ACTIONS", "HeightModelFlow", "gaussian_sum"]
