"""What is known about the probe coupling of four-dimensional causal dynamical triangulations (CDT).

Flow and coupling. The flow is the linear heat flow on the dual graph of the triangulation (one node per
4-simplex, the five glued facets as edges), phi_tau = exp(-tau L) phi with L = 5 - (adjacency). From the heat
trace P(tau) = Tr exp(-tau L) and Q(tau) = Tr L exp(-tau L) = -dP/dtau the spectral dimension is
d_s = 2 tau Q / P = -2 dln P / dln tau, and the probe coupling is g_GF^2 = (pi/18) (4 - d_s), positive where d_s < 4. The
beta function is beta = -tau dg_GF^2/dtau. Measurement: cdt-gflow (cdt/cdt-gflow/src/cdtgflow/flow/gflow.nim; the
traces are Chebyshev-moment Hutchinson estimates, the zero mode removed from every probe and added back exactly
as 1/N per simplex).

Gaussian end. Near g_GF^2 = 0 (large scales of a universe with d_s -> 4),
    beta = g_GF^2 - (pi/18) g_GF^4 [A2 ln^2 g_GF^2 + b1 ln g_GF^2 + b0] + O(g_GF^6 ln^2 g_GF^2),
with the slope 1 and A2 = 42/pi^2 universal and b1, b0 dependent on matching (cdt/notes/probe-two-loop/RESULT.md).
Only the zero and its slope are imposed by ``continuum_anchor``; the logarithmic next order is not, because its
coefficients b1, b0 are not known. The same exact leading term is declared for the compactified family as
-beta/g_GF^2 = -1 + ... (``weak_power`` 1, ``coefficients``): one matched coefficient. The universal correction
-(pi/18) A2 g^2 ln^2 g with A2 > 0 is negative near g_GF^2 = 0, so beta lies below its one-loop term g_GF^2 there;
``one_loop_side`` = -1 requires that of the continuum over the whole range (``continuum_model``).

Ultraviolet end. At an ultraviolet fixed point the spectral dimension tends to a constant d_s* at short
distances, so the beta function vanishes at g_GF^2* = (pi/18)(4 - d_s*). Its slope there is -theta/2, with theta > 0 the
critical exponent of the fixed point (beta = (1/2) mu dg_GF^2/dmu); the sign is imposed and theta is fitted. d_s* itself is
not fixed independently of the ultraviolet completion: d_s* = 2 is an exact consequence of asymptotic safety
(Lauscher and Reuter, JHEP 0510 (2005) 050, arXiv:hep-th/0508202) and the value at a z = 3 Lifshitz point
(Horava, Phys. Rev. Lett. 102 (2009) 161301, arXiv:0902.3657); CDT measurements found about 2 (Ambjorn, Jurkiewicz
and Loll, Phys. Rev. Lett. 95 (2005) 171301, arXiv:hep-th/0505113) and about 3/2 (Coumbe and Jurkiewicz,
arXiv:1411.7712) at short distances. ``continuum_anchor(ultraviolet_dimension=d)`` declares the zero for a chosen
d; it is an assumption about the continuum limit, not a property of the data.

Finite volume. The universe is closed (spatial S^3, T slices). The zero mode contributes exactly 1/N per simplex
to P, so at fixed tau the coupling depends on the volume linearly in 1/N4 at leading order; a straight line in
1/N41 described the pilot volume series 20k, 40k, 80k (cdt/prod/STATUS.md, 2026-11-30 09:50 and 10:10).
``finite_volume_model`` is that line in the coordinate 1/N41 of the geometry label n<N41>t<T>.

Method: continuous beta function of arXiv:2303.00704 (Sec. III): infinite volume at fixed tau/a^2, then the
continuum at fixed coupling; cdt/notes/continuous-beta-method/README.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ZeroModeNormalization:
    """Correction method of the CDT probe coupling: the zero mode subtracted from the heat trace.

    cdt-gflow removes the zero mode from every probe and adds it back exactly as 1/N4 per simplex, so the trace per
    simplex is P = 1/N4 + (the nonzero modes), for the bulk and the uniform trace alike; Q has no zero-mode part. With
    this method the coupling is formed from P - Z, Z = 1/N4 per configuration (``CausalDynamicalTriangulations``), so
    the pure 1/N4 finite-volume term of the trace is not left to the infinite-volume extrapolation. Specified like the
    gauge theory's finite-lattice normalizations, ``CorrectionConfiguration(ZeroModeNormalization())``; the theory
    applies it (``Theory.corrections``).
    """

    def estimate(self, request):
        from ..stages.tree_level.core import CorrectionEstimate, CorrectionEvidence
        return CorrectionEstimate(
            delta=np.zeros(len(request.flow_times)),
            evidence=CorrectionEvidence(
                method="zero-mode subtraction",
                source="exact zero-mode part 1/N4 of the heat trace per simplex subtracted, P - Z (cdt-gflow gflow.nim)",
                volume=request.volume, flow_action=request.flow_action, gauge_action=None,
                energy_density_operator=request.energy_density_operator, flow_time_units="lattice",
                interpolation_spacing=None,
            ),
        )

    def __str__(self) -> str:
        return "zero-mode subtraction (P - 1/N4)"


class CausalDynamicalTriangulationsFlow:
    """Analytic reference of the CDT probe coupling: the Gaussian end and the forms used by the fit stages."""

    #: Zero of the beta function at the Gaussian end (d_s = 4) and the slope there.
    infrared_zero: float = 0.0
    infrared_slope: float = 1.0
    #: Universal coefficient of g^2 ln^2 g in the beta function of (d_s - 4)/c1 (probe-two-loop/RESULT.md).
    universal_log_squared: float = 42.0 / math.pi ** 2
    #: Exact expansion where the coupling vanishes, for the compactified family: -beta/g_GF^2 = -1 + ... (one coefficient).
    weak_power: int = 1
    coefficients: tuple[float, ...] = (-1.0,)
    #: beta stays below its one-loop term g_GF^2 (module docstring).
    one_loop_side: int = -1

    #: Coefficient of g_GF^4 ln^2 g_GF^2 in beta: -(pi/18) A2 = -7/(3 pi) (probe-two-loop/RESULT.md, headline 3).
    two_loop_log_squared: float = -math.pi / 18.0 * 42.0 / math.pi ** 2

    def continuum_model(self, degree: int = 3, pole_scale: float = 0.1, ultraviolet_dimension: float = 2.0,
                        ultraviolet_dimension_width: float | None = 1.0, two_loop: bool = True):
        """Compactified rational continuum family for this theory (``fitting.compactified``).

        Matched to beta = g_GF^2 + ... at the Gaussian end, below its one-loop term g_GF^2 everywhere, with an ultraviolet
        zero at g_GF^2* = (pi/18)(4 - d_s*); with ``ultraviolet_dimension_width`` the location is fitted with a Gaussian
        prior on d_s* of that width (in g_GF^2: (pi/18) width). pole_scale is the compactification scale c (pole at -c).
        two_loop: the next order is the two-loop term -(pi/18) g_GF^4 [A2 ln^2 g_GF^2 + b1 ln g_GF^2 + b0] with A2 = 42/pi^2
        and b1, b0 fitted (``two_loop_coefficients``); otherwise it is free.
        The zero is crossed as at an ultraviolet fixed point: beta'(g_GF^2*) = -theta/2 < 0, theta > 0 fitted
        (``critical_exponent``).
        """
        from ..fitting.compactified import CompactifiedPolynomialModel
        width = None if ultraviolet_dimension_width is None else math.pi / 18.0 * float(ultraviolet_dimension_width)
        return CompactifiedPolynomialModel(degree=degree, pole_scale=pole_scale, matching_loops=1,
                                           weak_power=self.weak_power,
                                           ultraviolet_zero=self.ultraviolet_zero(ultraviolet_dimension),
                                           ultraviolet_zero_width=width, one_loop_side=self.one_loop_side,
                                           log_squared=self.two_loop_log_squared if two_loop else None,
                                           ultraviolet_crossing=True)

    @staticmethod
    def critical_exponent(slope):
        """theta = -2 beta'(g_GF^2*): beta = -tau dg/dtau = (1/2) mu dg/dmu and g - g* ~ mu^(-theta) at the ultraviolet zero."""
        return -2.0 * slope

    @staticmethod
    def two_loop_coefficients(coefficients):
        """(b1, b0) of beta = g_GF^2 - (pi/18) g_GF^4 [A2 ln^2 g_GF^2 + b1 ln g_GF^2 + b0] from the coefficients (c1, c0) of
        g_GF^4 ln g_GF^2 and g_GF^4 in beta (``CompactifiedPolynomialModel.two_loop_coefficients``)."""
        c1, c0 = coefficients
        return -18.0 / math.pi * c1, -18.0 / math.pi * c0

    def two_loop(self, g, b1, b0):
        """The two-loop beta function g - (pi/18) g^2 [A2 ln^2 g + b1 ln g + b0] (GVars allowed in b1, b0)."""
        logs = np.log(np.asarray(g, dtype=float))
        return g - math.pi / 18.0 * g ** 2 * (self.universal_log_squared * logs ** 2 + b1 * logs + b0)

    def ultraviolet_zero(self, dimension: float) -> float:
        """Coupling of the ultraviolet zero for a short-distance spectral dimension d_s*: (pi/18)(4 - d_s*)."""
        if not (np.isfinite(dimension) and 0.0 < dimension < 4.0):
            raise ValueError("the ultraviolet spectral dimension must lie between 0 and 4")
        return math.pi / 18.0 * (4.0 - float(dimension))

    def continuum_anchor(self, end: float | None = None, slope: bool = True,
                         ultraviolet_dimension: float | None = None):
        """End-point knowledge for ``fitting.anchored.AnchoredPolynomialModel``.

        The interval starts at the Gaussian end g_GF^2 = 0, where beta vanishes (with slope 1 when ``slope``).
        Without ``ultraviolet_dimension`` it ends at the coupling ``end``, at which nothing is declared. With it, it
        ends at the ultraviolet zero g_GF^2* = (pi/18)(4 - d_s*), where beta vanishes with a free slope.
        """
        from ..fitting.anchored import EndpointAnchor
        low = (self.infrared_slope,) if slope else ()
        start = f"CDT probe coupling: Gaussian end{' with slope 1' if slope else ''}"
        if ultraviolet_dimension is not None:
            if end is not None:
                raise ValueError("with an ultraviolet zero declared the stretch ends there; do not pass end")
            zero = self.ultraviolet_zero(ultraviolet_dimension)
            return EndpointAnchor(self.infrared_zero, zero, low, (),
                                  label=f"{start} to the ultraviolet zero g_GF^2* = {zero:.6g} (d_s* = {ultraviolet_dimension:g})")
        if end is None or not (np.isfinite(end) and end > 0.0):
            raise ValueError("the stretch needs a positive coupling at which it ends")
        return EndpointAnchor(self.infrared_zero, float(end), low, (), label=f"{start} to g_GF^2 = {end:.6g}",
                              high_zero=False)

    def finite_volume_model(self):
        """Infinite-volume model at fixed flow time: c0 + c1/N41 (``stages.iv``, coordinate 1/N41)."""
        from ..fitting.polynomial import PolynomialModel
        return PolynomialModel(1, 1)

    def cutoff_model(self, coupling_powers=(0, 1, 2), time_powers=(1,), reference_time: float = 16.0):
        """Cutoff terms sum c_ij (g_GF^2/scale)^i (reference_time a^2/tau)^j of the joint fit, linear in a^2/tau by default."""
        from ..fitting.joint import CutoffPolynomial
        return CutoffPolynomial(coupling_powers=tuple(coupling_powers), time_powers=tuple(time_powers),
                                reference_time=reference_time)

    def reference_curves(self, coupling_range: tuple[float, float] | None = None, two_loop=None, two_loop_end=None):
        """(order, label, g_GF^2, beta) tuples for comparison plots: the one-loop term beta = g_GF^2 over coupling_range and,
        given fitted (b1, b0), the two-loop curve (beta as GVars when they are) up to two_loop_end (e.g. the lowest
        measured coupling)."""
        low, high = coupling_range if coupling_range is not None else (0.0, 0.15)
        low = max(low, 0.0)
        if high <= low:
            return ()
        grid = np.linspace(low, high, 240)
        curves = [(1, "1-loop", tuple(grid), tuple(grid))]
        if two_loop is not None:
            end = high if two_loop_end is None else min(high, float(two_loop_end))
            positive = np.linspace(max(low, 1e-6), end, 200)
            curves.append((2, "2-loop", tuple(positive), tuple(self.two_loop(positive, *two_loop))))
        return tuple(curves)

    def ultraviolet_text(self, zero) -> str:
        """Figure text for the continuum's ultraviolet zero g_GF^2* (a GVar when fitted): the spectral dimension there."""
        dimension = 4.0 - 18.0 * zero / math.pi
        return rf"$d_s^* = {dimension}$" if hasattr(dimension, "sdev") else rf"$d_s^* = {dimension:.3g}$"


__all__ = ["CausalDynamicalTriangulationsFlow", "ZeroModeNormalization"]
