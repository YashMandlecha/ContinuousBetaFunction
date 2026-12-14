"""What is known analytically about the flow of the XY-class coupling g^2 = 16 pi t B / A.

This is the counterpart, for the Kosterlitz-Thouless transition, of ``perturbative.py`` for an
asymptotically free gauge theory: the behaviour of the continuum beta function at its two ends.

Conventions. beta(g^2) = -t dg^2/dt (AGENTS.md invariant 1). With x = 2 - pi/g^2 and l = (1/2) ln t,
beta = -(g^4 / 2 pi) dx/dl exactly (a change of variable).

Ultraviolet end, the Kosterlitz-Thouless fixed point g^2 = pi/2 (eta = 1/4; g^2 = 2 pi eta).
- Leading order (Kosterlitz, J. Phys. C 7 (1974) 1046): dx/dl = x^2 + c, with c the invariant
  of the flow, proportional to T - T_BKT. On the critical trajectory (c = 0) this is
  beta = -(g^4 / 2 pi) x^2 = -(2/pi) (g^2 - pi/2)^2 identically.
- Next order: Pelissetto and Vicari, Phys. Rev. E 87 (2013) 032105, arXiv:1212.2322, Eqs. (17)-(20):
  after an analytic redefinition of the two marginal couplings the beta functions take the canonical
  form beta_u = -u v, beta_v = -u^2 [1 + v f(v^2)], with f(0) = b0 = 3/2 universal. On the critical
  trajectory (their invariant Q = 0, F(v) = v^2 - (2 b0 / 3) v^3 + ...) this gives
  dv/dl = -v^2 - v^3/2 + O(v^4). With x = -v: dx/dl = x^2 - x^3/2 + O(x^4). The coefficient of the
  cubic term is unchanged by x -> x + a x^2 + ..., so it holds for x defined from the flow coupling:
      beta = -(2/pi) d^2 [1 - (2/pi) d + O(d^2)],   d = g^2 - pi/2.
  (The translation from their variables to this coupling is this module's derivation, not a formula
  quoted from the paper.) The next coefficient b1 is unknown (needs four loops).
- Away from the critical trajectory the term in c at leading order is -(g^4 / 2 pi) c; its
  first correction in x is not invariant under redefinitions and is not fixed here.

Infrared end of the massive phase, g^2 = 4 pi. With a finite susceptibility the flowed two-point
function is white noise at long flow time, A ~ 1/t, so g^2 = -4 pi dlnA/dlnt -> 4 pi with
corrections of relative order 1/t: beta = -(4 pi - g^2) + O((4 pi - g^2)^2). This holds for any
massive phase in two dimensions and is independent of the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class KosterlitzThoulessLength:
    """Correlation length above a Kosterlitz-Thouless transition, as a length law for finite-volume fits.

    xi(T) = exp(a + b / sqrt(T / T_c - 1)) lattice units for T > T_c and infinite at and below T_c:
    the essential singularity of Kosterlitz, J. Phys. C 7 (1974) 1046, with a non-universal
    amplitude exp(a) and constant b fitted to the data (parameters (a, b)); T_c is an input. For the
    square-lattice XY model with the cosine action T_c = 0.8929 (Hasenbusch, J. Phys. A 38 (2005) 5869,
    beta_c = 1.1199(1)). The length is the one that enters the damping factor
    ``fitting.polynomial.massive_torus_damping``; it is proportional to, not equal to, a correlation
    length defined from the two-point function, so the fitted amplitude is specific to that use.
    Interface: ``fitting.joint_volume.JointVolumeFit(length=...)``.
    """

    critical: float
    start: tuple[float, float] = (-1.0, 1.7)
    bounds: tuple[tuple[float, float], tuple[float, float]] = field(default=((-8.0, 6.0), (0.2, 6.0)))
    #: 'above': massive for bare couplings above the critical one (XY temperature); 'below': below
    #: it (bond weight of the n = 2 loop model), with T / T_c - 1 replaced by 1 - x / x_c.
    massive_side: str = "above"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.critical) and self.critical > 0):
            raise ValueError("the critical bare coupling must be positive")
        if self.massive_side not in ("above", "below"):
            raise ValueError("massive_side must be 'above' or 'below'")

    def inverse_length(self, bare: float, parameters) -> float:
        reduced = bare / self.critical - 1.0 if self.massive_side == "above" else 1.0 - bare / self.critical
        if reduced <= 0:
            return 0.0
        exponent = parameters[0] + parameters[1] / math.sqrt(reduced)
        return math.exp(-exponent) if exponent < 700 else 0.0

    def report(self) -> str:
        if self.massive_side == "above":
            return f"xi(T) = exp(a + b / sqrt(T / {self.critical:g} - 1)), infinite for T <= {self.critical:g}"
        return f"xi(x) = exp(a + b / sqrt(1 - x / {self.critical:g})), infinite for x >= {self.critical:g}"


@dataclass(frozen=True)
class KosterlitzThoulessFlow:
    """End-point behaviour of the continuum beta function of an XY-class linear-flow coupling."""

    #: Coupling at the Kosterlitz-Thouless fixed point, 2 pi eta with eta = 1/4.
    fixed_point: float = math.pi / 2
    #: Coupling at which every massive flow ends.
    trivial_end: float = 4 * math.pi
    #: Universal b0 of the canonical beta functions (Pelissetto-Vicari Eq. (20)).
    b0: float = 1.5

    @property
    def cubic_coefficient(self) -> float:
        """Coefficient of x^3 in dx/dl on the critical trajectory: dx/dl = x^2 + cubic x^3."""
        return -(self.b0 - 1.0)

    @property
    def next_order(self) -> float:
        """k in beta = -(2/pi) d^2 (1 + k d + ...), d = g^2 - pi/2, on the critical trajectory."""
        return 4.0 * self.cubic_coefficient / math.pi

    def x(self, g2: ArrayLike) -> NDArray[np.float64]:
        return 2.0 - math.pi / np.asarray(g2, dtype=float)

    def critical(self, g2: ArrayLike, order: int = 2) -> NDArray[np.float64]:
        """Critical-trajectory beta function near the fixed point, to leading (1) or next (2) order."""
        if order not in (1, 2):
            raise ValueError("order must be 1 (leading) or 2 (next-to-leading)")
        d = np.asarray(g2, dtype=float) - self.fixed_point
        return -(2.0 / math.pi) * d * d * (1.0 + (self.next_order * d if order == 2 else 0.0))

    def leading(self, g2: ArrayLike, c: float = 0.0) -> NDArray[np.float64]:
        """Leading-order Kosterlitz flow with invariant c: beta = -(g^4 / 2 pi)(x^2 + c)."""
        g2 = np.asarray(g2, dtype=float)
        x = self.x(g2)
        return -(g2 * g2) / (2.0 * math.pi) * (x * x + c)

    def massive_end(self, g2: ArrayLike) -> NDArray[np.float64]:
        """Approach of a massive flow to white noise: beta = -(4 pi - g^2)."""
        return -(self.trivial_end - np.asarray(g2, dtype=float))

    def continuum_anchor(self, order: int = 2):
        """End-point knowledge of the massive trajectory for ``fitting.anchored.AnchoredPolynomialModel``.

        At pi/2: beta = -(2/pi) d^2 (order 1) or -(2/pi) d^2 (1 + k d) with the universal k (order 2).
        At 4 pi: beta = -(4 pi - g^2), slope +1.
        """
        from ..fitting.anchored import EndpointAnchor
        if order not in (1, 2):
            raise ValueError("order must be 1 (leading) or 2 (next-to-leading)")
        leading = -2.0 / math.pi
        low = (0.0, leading) if order == 1 else (0.0, leading, leading * self.next_order)
        return EndpointAnchor(self.fixed_point, self.trivial_end, low, (1.0,),
                              label="Kosterlitz-Thouless point to the massive end")

    def cutoff_model(self, **options):
        """Cutoff model with the logarithmic terms of the marginal operator (``fitting.cutoff_marginal``)."""
        from ..fitting.cutoff_marginal import CutoffMarginal
        return CutoffMarginal(fixed_point=self.fixed_point, **options)

    def reference_curves(self, coupling_range: tuple[float, float] | None = None):
        """What is known at the two ends, for comparison plots: (order, label, g^2, beta) tuples.

        Each curve is drawn only near the end where it holds: the critical-trajectory forms for
        |g^2 - pi/2| <= 0.6 and the massive approach for 4 pi - g^2 <= 1.5 (plot ranges, not
        validity claims), intersected with coupling_range when given.
        """
        low, high = coupling_range if coupling_range is not None else (0.0, self.trivial_end)

        def grid(a: float, b: float) -> NDArray[np.float64] | None:
            a, b = max(a, low), min(b, high)
            return np.linspace(a, b, 120) if b > a else None

        curves = []
        near = grid(self.fixed_point - 0.6, self.fixed_point + 0.6)
        if near is not None:
            curves.append((1, "Kosterlitz, leading order (critical trajectory)", tuple(near), tuple(self.critical(near, order=1))))
            curves.append((2, "next order (universal, $b_0 = 3/2$)", tuple(near), tuple(self.critical(near, order=2))))
        far = grid(self.trivial_end - 1.5, self.trivial_end)
        if far is not None:
            curves.append((3, r"massive end, $-(4\pi - g^2)$", tuple(far), tuple(self.massive_end(far))))
        return tuple(curves)
