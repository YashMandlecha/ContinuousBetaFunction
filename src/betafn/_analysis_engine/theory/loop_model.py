"""What is known exactly about the O(n) loop model on the honeycomb lattice and its flow couplings.

Model. Z = sum over configurations of non-intersecting loops of x^(number of bonds) n^(number of loops),
-2 <= n <= 2. Exact critical weights (Nienhuis, Phys. Rev. Lett. 49 (1982) 1062,
https://doi.org/10.1103/PhysRevLett.49.1062):
    x_c = [2 + sqrt(2 - n)]^(-1/2)   dilute critical point,
    x_d = [2 - sqrt(2 - n)]^(-1/2)   a point of the dense phase x > x_c, which is critical throughout.
For x < x_c loops are small and the O(n) spin is disordered (massive).

Coulomb gas (Nienhuis, J. Stat. Phys. 34 (1984) 731, https://doi.org/10.1007/BF01009437). With the
coupling g defined by n = -2 cos(pi g / 4), 2 <= g <= 4 in the dense phase and 4 <= g <= 6 at the
dilute critical point (g here is four times the g of that review):
    X_h = 1 - 2/g - 3g/32         one-leg (spin) dimension,   eta = 2 X_h
    X_T = 16/g - 2                thermal dimension: relevant (< 2) at x_c, irrelevant (> 2) when dense
    c   = 1 - 6 (1 - g/4)^2 / (g/4)
The loops are the domain walls of a Potts model with q = n^2 states (tricritical at x_c, critical in
the dense phase); its spin has magnetic eigenvalue y_h = (g + 2)(g + 6) / (8 g), eta = 2 (2 - y_h).
Checks in tests/test_theory_systems.py: Ising (n = 1) eta = 1/4 and X_T = 1 at x_c; n = sqrt 2 gives
the tricritical Ising (c = 7/10, eta = 3/20) and Ising (c = 1/2, eta = 1/4) values for the Potts spin.

Flow coupling. g^2 = 16 pi t <B>/<A> = -4 pi dlnA/dlnt of the linear flow of a field phi equals
2 pi eta wherever the two-point function of phi is a pure power law, so the beta function
beta = -t dg^2/dt has zeros at 2 pi eta of the two critical regimes:
- ultraviolet zero at 2 pi eta(x_c); the flow leaves it along the thermal direction, so near it
  beta = -(y_T / 2)(g^2 - g*^2) with y_T = 2 - X_T (leading order, both signs of x - x_c);
- infrared zero at 2 pi eta(dense), reached for x > x_c;
- for x < x_c the flow ends at a trivial value fixed by kinematics. Spin field (disordered, finite
  susceptibility): A ~ 1/t, g^2 -> 4 pi, beta = -(4 pi - g^2). Potts spin (ordered: A -> m^2 + C/t):
  g^2 -> 0 with beta = g^2 (1 - g^2 / 4 pi), exact for that form of A. Only the leading term beta = g^2 is
  model-independent: a 1/t^2 term of A changes the coefficient of g^4 (Ising spin: -48.3 / 4 pi, ``ising_scaling.py``).
The approach to the infrared zero is not given here: its exponent depends on which irrelevant
operators couple to the field (the Coulomb-gas X_T is absent from the unitary minimal models).

Watermelon (L-leg) dimensions, Saleur and Duplantier, Phys. Rev. Lett. 58 (1987) 2325,
https://doi.org/10.1103/PhysRevLett.58.2325: with g4 = g/4, X_L = g4 L^2 / 8 - (1 - g4)^2 / (2 g4)
(X_1 = X_h above). The four-leg dimension X_4 is below 2 in the dense phase and equals 2 at n = 2,
where it is the marginal operator of the Kosterlitz-Thouless point.

Finite-volume effects (empirical, this project). Scans of the leading power p of the correction
(sqrt(t)/L)^p to the flow coupling of the spin field at the dense point x_d, on 512^2 to 2048^2
lattices, select p = 1.50(5) at n = sqrt 2 and 1.65(8) at n = sqrt 3; the dense four-leg dimension is
1.458 and 1.650, and p = 2 is excluded. With that power the infinite-volume coupling at x_d agrees
with 2 pi eta (n = sqrt 3: 1.0997(6) against 1.0996; the 2048^2 lattice alone gives 1.0934(6)).
Close to x_c a second power is needed; the critical four-leg dimension, the thermal dimension and 2
describe the data about equally well. ``finite_volume_powers`` returns the two four-leg dimensions.
This is an identification from data, not a derivation: which operators of the field's operator
product have an expectation value on the torus has not been worked out here.

For x < x_c the correlation length is finite, xi ~ |1 - x/x_c|^(-nu) with nu = 1 / (2 - X_T), and
finite-volume effects are damped: ``PowerLawLength`` is the corresponding length law for
``fitting.joint_volume.JointVolumeFit``.

Unitary points: n = 2 cos(pi/m), m = 3, 4, 5, 6, ... (n = 1, sqrt 2, golden ratio, sqrt 3, ..., 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import cmath
import math

import numpy as np
from numpy.typing import NDArray

FIELDS = ("spin", "potts")


@dataclass(frozen=True)
class PowerLawLength:
    """Length law of a massive phase next to a critical point with correlation-length exponent nu.

    xi(x) = exp(a) |1 - x / x_c|^(-nu) lattice units on the massive side (x < x_c for
    ``massive_side='below'``) and infinite at x_c. One fitted parameter, a. On the other side the
    length is infinite, unless ``other_side_ratio`` r is given: then that side is massive as well
    with xi = r exp(a) |1 - x / x_c|^(-nu), r being the universal ratio of the two amplitudes
    (two-dimensional Ising model: the ordered phase has half the correlation length of the
    disordered one, r = 1/2; Wu, McCoy, Tracy and Barouch, Phys. Rev. B 13 (1976) 316).
    The length is the one entering ``fitting.polynomial.massive_torus_damping``.
    """

    critical: float
    exponent: float
    massive_side: str = "below"
    start: tuple[float] = (0.0,)
    bounds: tuple[tuple[float, float]] = field(default=((-6.0, 6.0),))
    other_side_ratio: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.critical) and self.critical > 0 and math.isfinite(self.exponent) and self.exponent > 0):
            raise ValueError("critical coupling and exponent must be positive")
        if self.massive_side not in ("below", "above"):
            raise ValueError("massive_side must be 'below' or 'above'")
        if self.other_side_ratio is not None and not (math.isfinite(self.other_side_ratio) and self.other_side_ratio > 0):
            raise ValueError("other_side_ratio must be positive or None")

    def inverse_length(self, bare: float, parameters) -> float:
        reduced = 1.0 - bare / self.critical if self.massive_side == "below" else bare / self.critical - 1.0
        if reduced > 0:
            return math.exp(-parameters[0]) * reduced ** self.exponent
        if reduced < 0 and self.other_side_ratio is not None:
            return math.exp(-parameters[0]) * (-reduced) ** self.exponent / self.other_side_ratio
        return 0.0

    def report(self) -> str:
        side, other = ("<", ">") if self.massive_side == "below" else (">", "<")
        text = f"xi(x) = exp(a) |1 - x / {self.critical:.6g}|^(-{self.exponent:.4g}) for x {side} {self.critical:.6g}, "
        if self.other_side_ratio is None:
            return text + "infinite otherwise"
        return text + f"{self.other_side_ratio:.4g} times that for x {other} {self.critical:.6g}"


@dataclass(frozen=True)
class LoopModelFlow:
    """Fixed points and end-point behaviour of a loop-model flow coupling (module docstring)."""

    n: float
    field: str = "spin"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.n) and -2.0 <= self.n <= 3.0):
            raise ValueError("the loop weight n must lie in [-2, 3]")
        if self.field not in FIELDS:
            raise ValueError(f"field must be one of {FIELDS}")
        if self.n > 2.0 + 1e-12 and self.field != "spin":
            raise ValueError("past the merger (n > 2) only the spin field is implemented")

    @property
    def past_merger(self) -> bool:
        """n > 2. The two zeros of beta coincide at n = 2 and are a complex-conjugate pair beyond it: the flow
        has no fixed point and passes the place where they were slowly ('walking')."""
        return self.n > 2.0 + 1e-12

    def complex_coulomb_gas(self) -> complex:
        """g of the critical branch continued in n: 8 - (4/pi) arccos(-n/2). Real up to n = 2; beyond it
        4 + (4i/pi) arccosh(n/2), and the dense branch is its complex conjugate."""
        return 8.0 - 4.0 * cmath.acos(-self.n / 2.0) / math.pi

    @property
    def complex_zeros(self) -> tuple[float, float]:
        """(real part, |imaginary part|) of the zeros 2 pi eta of the spin coupling, continued in n.

        For n > 2 this is where the merged zeros went. The continuation of the exact exponents to complex
        Coulomb-gas coupling is this module's evaluation (complex fixed points of the Potts and O(n) models:
        Gorbenko, Rychkov and Zan, arXiv:1808.04380); measured at n^2 = 4.5: top of the bump at g^2 = 1.62 to
        1.63 against 1.646, imaginary part 0.167 to 0.172 against 0.165.
        """
        g = self.complex_coulomb_gas()
        zero = 2.0 * math.pi * 2.0 * (1.0 - 2.0 / g - 3.0 * g / 32.0)
        return float(zero.real), abs(float(zero.imag))

    @property
    def complex_critical_weight(self) -> complex:
        """x_c = 1 / sqrt(2 + sqrt(2 - n)) continued in n (the dense point is its conjugate for n > 2)."""
        return 1.0 / cmath.sqrt(2.0 + cmath.sqrt(2.0 - self.n))

    def walking(self, g2, curvature: float = 2.0 / math.pi):
        """Normal form of beta next to a pair of complex zeros: -curvature [(g^2 - Re)^2 + Im^2].

        The default curvature 2/pi is that of the double zero at n = 2 (``kosterlitz_thouless.py``); it is
        an estimate for n > 2, not an exact statement.
        """
        real, imaginary = self.complex_zeros
        g2 = np.asarray(g2, dtype=float)
        return -curvature * ((g2 - real) ** 2 + imaginary ** 2)

    def coulomb_gas(self, branch: str) -> float:
        """g with n = -2 cos(pi g / 4): 'dense' in [2, 4], 'critical' in [4, 6]."""
        if self.past_merger:
            raise ValueError("for n > 2 the Coulomb-gas coupling is complex and there are no real zeros: use complex_coulomb_gas and complex_zeros")
        dense = math.acos(-self.n / 2.0) / math.pi * 4.0
        if branch == "dense":
            return dense
        if branch == "critical":
            return 8.0 - dense
        raise ValueError("branch must be 'critical' or 'dense'")

    @property
    def critical_weight(self) -> float:
        """x_c; for n > 2 the real part of the complex pair."""
        if self.past_merger:
            return float(self.complex_critical_weight.real)
        return 1.0 / math.sqrt(2.0 + math.sqrt(2.0 - self.n))

    @property
    def dense_weight(self) -> float:
        if self.past_merger:
            return float(self.complex_critical_weight.real)
        return 1.0 / math.sqrt(2.0 - math.sqrt(2.0 - self.n))

    def eta(self, branch: str) -> float:
        g = self.coulomb_gas(branch)
        if self.field == "spin":
            return 2.0 * (1.0 - 2.0 / g - 3.0 * g / 32.0)
        return 2.0 * (2.0 - (g + 2.0) * (g + 6.0) / (8.0 * g))

    def thermal_dimension(self, branch: str) -> float:
        return 16.0 / self.coulomb_gas(branch) - 2.0

    def watermelon_dimension(self, legs: int, branch: str) -> float:
        """X_L = g4 L^2 / 8 - (1 - g4)^2 / (2 g4), g4 = g/4 (module docstring)."""
        g = self.coulomb_gas(branch) / 4.0
        return g * legs * legs / 8.0 - (1.0 - g) ** 2 / (2.0 * g)

    @property
    def finite_volume_powers(self) -> tuple[float, ...]:
        """Powers of sqrt(t)/L for a finite-volume model: the dense and critical four-leg dimensions.

        An identification from data (module docstring). At n = 2 both equal 2 and the model needs a
        logarithm instead (``PowerTermsModel(plain=(2, 4), logs=(2,))``); a single value is returned.
        """
        if self.past_merger:
            g = self.complex_coulomb_gas() / 4.0
            return (round(float((2.0 * g - (1.0 - g) ** 2 / (2.0 * g)).real), 12),)       # real part of the four-leg dimension
        powers = sorted({round(self.watermelon_dimension(4, branch), 12) for branch in ("dense", "critical")})
        return tuple(powers)

    @property
    def length_law(self):
        """Correlation length of the phase x < x_c as a length law for the joint finite-volume fit.

        nu = 1 / (2 - X_T) of the dilute critical point; at n = 2 the thermal operator is marginal
        and the law is the Kosterlitz-Thouless one.
        """
        if self.past_merger:
            raise ValueError("no length law is implemented past the merger: fit the critical form without damping")
        relevance = 2.0 - self.thermal_dimension("critical")
        if relevance < 1e-9:
            from .kosterlitz_thouless import KosterlitzThoulessLength
            return KosterlitzThoulessLength(critical=self.critical_weight, massive_side="below")
        if self.ordered_above_critical:
            return PowerLawLength(self.critical_weight, 1.0 / relevance, other_side_ratio=0.5)
        return PowerLawLength(self.critical_weight, 1.0 / relevance)

    @property
    def ordered_above_critical(self) -> bool:
        """Whether the field has long-range order, and a finite correlation length, for x > x_c.

        True for the spin field at n = 1 only. There the model is the high-temperature expansion of
        the Ising model on the honeycomb lattice with x = tanh K, and the one-leg correlator is the
        Ising spin correlator: x > x_c is the ordered phase (eta = 0, so the infrared zero is at
        g^2 = 0, approached as beta = g^2 (1 - g^2 / 4 pi) like the ordered end of the Potts spin),
        and finite-volume effects are damped on both sides of x_c. The loops themselves stay
        critical above x_c (percolation hulls, c = 0); that does not show in this field.
        """
        return self.field == "spin" and abs(self.n - 1.0) < 1e-9

    def central_charge(self, branch: str) -> float:
        g = self.coulomb_gas(branch) / 4.0
        return 1.0 - 6.0 * (1.0 - g) ** 2 / g

    @property
    def unitary(self) -> bool:
        """Whether n = 2 cos(pi / m) for an integer m >= 3 (to 1e-9), or n = 2."""
        if abs(self.n - 2.0) < 1e-9:
            return True
        if not 1.0 - 1e-9 <= self.n < 2.0:
            return False
        m = math.pi / math.acos(self.n / 2.0)
        return abs(m - round(m)) < 1e-6

    @property
    def ultraviolet_zero(self) -> float:
        return 2.0 * math.pi * self.eta("critical")

    @property
    def infrared_zero(self) -> float:
        return 2.0 * math.pi * self.eta("dense")

    @property
    def trivial_end(self) -> float:
        """Where the flow ends for x < x_c: 4 pi for the spin field, 0 for the Potts spin."""
        return 4.0 * math.pi if self.field == "spin" else 0.0

    def near_ultraviolet_zero(self, g2) -> NDArray[np.float64]:
        """beta = -(y_T / 2)(g^2 - g*^2), y_T = 2 - X_T of the dilute critical point."""
        slope = (2.0 - self.thermal_dimension("critical")) / 2.0
        return -slope * (np.asarray(g2, dtype=float) - self.ultraviolet_zero)

    def trivial_end_flow(self, g2) -> NDArray[np.float64]:
        g2 = np.asarray(g2, dtype=float)
        if self.field == "spin":
            return -(4.0 * math.pi - g2)
        return g2 * (1.0 - g2 / (4.0 * math.pi))

    def exact_continuum(self, stretch: str):
        """The exact continuum beta(g^2) of a stretch as a callable, or None where it is not known.

        Known for the spin field at n = 1, the Ising spin: ``theory/ising_scaling.py`` gives both the
        massive side ('trivial') and the ordered side ('between') from the exact scaling two-point
        function. The second returned value is (g^2, beta) at the extremum.
        """
        if not self.ordered_above_critical or stretch not in ("between", "trivial"):
            return None
        from . import ising_scaling
        phase = "ordered" if stretch == "between" else "disordered"
        return (lambda g2: ising_scaling.beta_of_coupling(g2, phase)), ising_scaling.extremum(phase)

    def continuum_anchor(self, stretch: str = "between", slope: bool = True, end: float | None = None):
        """End-point knowledge of one stretch for ``fitting.anchored.AnchoredPolynomialModel``.

        'ultraviolet': only the ultraviolet zero (and its slope), on the interval from it to the
        coupling ``end``. For a field whose coupling does not run monotonically into the infrared
        zero (the Potts spin above x_c overshoots it and returns), this fits the first branch.

        'between': the trajectory from the ultraviolet to the infrared zero (x > x_c). Both zeros are
        imposed, and with ``slope`` the slope -y_T/2 at the ultraviolet one. Where the field is
        ordered above x_c (``ordered_above_critical``) the infrared zero is the ordered end g^2 = 0
        and its kinematic slope +1 is imposed as well.
        'trivial': the trajectory from the ultraviolet zero to the trivial end (x < x_c), with the
        slope at the ultraviolet zero (if ``slope``) and the kinematic slope at the end: +1 at 4 pi
        for the spin field, +1 at 0 for the Potts spin.
        """
        from ..fitting.anchored import EndpointAnchor
        if stretch == "walking" or self.past_merger:
            # n > 2: no zero on the real axis. Only the massive end is known; the interval starts at ``end``.
            if stretch != "walking" or not self.past_merger:
                raise ValueError("the 'walking' stretch is the only one for n > 2, and exists only there")
            if end is None or not 0.0 < end < 4.0 * math.pi:
                raise ValueError("the 'walking' stretch needs the coupling at which the interval starts")
            return EndpointAnchor(end, 4.0 * math.pi, (), (1.0,), low_zero=False,
                                  label=f"loop model n = {self.n:.6g}, spin field, past the merger: from g^2 = {end:.6g} to the massive end")
        uv, ir = self.ultraviolet_zero, self.infrared_zero
        thermal = (-(2.0 - self.thermal_dimension("critical")) / 2.0,) if slope else ()
        if stretch == "ultraviolet":
            if end is None or abs(end - uv) < 1e-9:
                raise ValueError("the 'ultraviolet' stretch needs the coupling at which the interval ends")
            label = f"loop model n = {self.n:.6g}, {self.field} field, from the ultraviolet zero to g^2 = {end:.6g}"
            if end > uv:
                return EndpointAnchor(uv, end, thermal, (), label=label, high_zero=False)
            return EndpointAnchor(end, uv, (), thermal, label=label, low_zero=False)
        if stretch == "between":
            if abs(uv - ir) < 1e-9:
                raise ValueError("at n = 2 the two zeros coincide; there is no stretch between them")
            low, high = (uv, ir) if uv < ir else (ir, uv)
            if self.ordered_above_critical:
                return EndpointAnchor(low, high, (1.0,), thermal, label=f"loop model n = {self.n:.6g}, spin field, ordered side")
            return EndpointAnchor(low, high, thermal if uv < ir else (), () if uv < ir else thermal,
                                  label=f"loop model n = {self.n:.6g}, {self.field} field, between the zeros")
        if stretch == "trivial":
            if self.field == "spin" and abs(self.n - 2.0) < 1e-9:
                # The thermal operator is marginal: the Kosterlitz-Thouless double zero and its universal next order.
                from .kosterlitz_thouless import KosterlitzThoulessFlow
                return KosterlitzThoulessFlow().continuum_anchor(order=2 if slope else 1)
            if self.field == "spin":
                return EndpointAnchor(uv, 4.0 * math.pi, thermal, (1.0,),
                                      label=f"loop model n = {self.n:.6g}, spin field, massive side")
            return EndpointAnchor(0.0, uv, (1.0,), thermal,
                                  label=f"loop model n = {self.n:.6g}, Potts spin, ordered side")
        raise ValueError("stretch must be 'between', 'trivial' or 'ultraviolet'")

    def cutoff_model(self, coupling_powers=(0, 1, 2, 3), time_powers=(1,), reference_time: float = 16.0, **marginal):
        """Cutoff model of a joint continuum fit: a polynomial in (g^2, a^2/t) for n < 2.

        At n = 2 the thermal operator is marginal and the approach to the continuum is logarithmic:
        the spin field then gets ``fitting.cutoff_marginal.CutoffMarginal`` (options in ``marginal``).
        """
        from ..fitting.joint import CutoffPolynomial
        if abs(self.n - 2.0) < 1e-9 and self.field == "spin":
            from ..fitting.cutoff_marginal import CutoffMarginal
            return CutoffMarginal(fixed_point=self.ultraviolet_zero, coupling_powers=tuple(coupling_powers),
                                  time_powers=tuple(time_powers), reference_time=reference_time, **marginal)
        if marginal:
            raise ValueError("marginal-operator options apply to the spin field at n = 2 only")
        return CutoffPolynomial(coupling_powers=tuple(coupling_powers), time_powers=tuple(time_powers), reference_time=reference_time)

    def reference_curves(self, coupling_range: tuple[float, float] | None = None):
        """(order, label, g^2, beta) tuples: the two zeros, the slope at the ultraviolet one, the trivial end.

        The linear form is drawn for |g^2 - g*^2| <= 0.12 and the trivial end within 1.5 of 4 pi
        (spin) or below 0.4 (Potts spin): plot ranges, not validity claims.
        """
        low, high = coupling_range if coupling_range is not None else (0.0, 4.0 * math.pi)

        def grid(a: float, b: float):
            a, b = max(a, low), min(b, high)
            return np.linspace(a, b, 60) if b > a else None

        curves = []
        if self.past_merger:
            real, imaginary = self.complex_zeros
            near = grid(real - 0.35, real + 0.35)
            if near is not None:
                curves.append((2, rf"complex zeros ${real:.3f} \pm {imaginary:.3f}i$ with the $n=2$ curvature", tuple(near), tuple(self.walking(near))))
            end = grid(4.0 * math.pi - 1.5, 4.0 * math.pi)
            if end is not None:
                curves.append((3, r"massive end, $-(4\pi - g^2)$", tuple(end), tuple(self.trivial_end_flow(end))))
            return tuple(curves)
        uv, ir = self.ultraviolet_zero, self.infrared_zero
        near = grid(uv - 0.12, uv + 0.12)
        if near is not None:
            curves.append((2, rf"slope $-y_T/2$ at the ultraviolet zero ${uv:.4f}$", tuple(near), tuple(self.near_ultraviolet_zero(near))))
        if low <= ir <= high and abs(ir - uv) > 1e-9:
            curves.append((1, rf"infrared zero ${ir:.4f}$", (ir,), (0.0,)))
        end = grid(4.0 * math.pi - 1.5, 4.0 * math.pi) if self.field == "spin" else grid(0.0, 0.4)
        if end is not None:
            label = r"massive end, $-(4\pi - g^2)$" if self.field == "spin" else r"ordered end, $g^2(1 - g^2/4\pi)$ (leading order: $g^2$)"
            curves.append((3, label, tuple(end), tuple(self.trivial_end_flow(end))))
        return tuple(curves)
