"""Coupling schemes of a lattice gauge theory.

A coupling scheme says how a renormalized coupling is formed from flowed measurements: which histories are measured,
the formula applied to their correlated means, the finite-lattice treatment, and the perturbative orders known in
that scheme. Processing resolves every requested observable to exactly one scheme (``coupling_scheme``). All
histories of one ensemble, whatever their scheme, enter one long-run covariance, so couplings of different schemes
measured on the same configurations remain correlated through every later stage.

EnergyDensityCoupling
    g_GF^2(t) = 128 pi^2 t^2 <E(t)> / (3 (Nc^2 - 1)) / (1 + delta(t)) (Luscher, JHEP 08 (2010) 071,
    arXiv:1006.4518), with E measured by the energy-density operator p, s or c (or a declared combination) and
    delta from the processing configuration's correction. Its formula and corrections stay in
    ``stages/process.py`` and ``stages/tree_level``; this class names the scheme.
NoiseProbeCoupling
    g_P^2(t) = (8 pi^2 / (3 C_R)) [d_P(t) - d_P^0(t)],  d_P = 8 t <B> / <A>.
    A Z4 noise vector eta in representation R (the fundamental here) is flowed by the covariant Laplacian of the
    gradient-flowed links, d chi/ds = Delta[V_s] chi with chi(0) = eta, the flowed-fermion equation of Luscher,
    JHEP 04 (2013) 123, arXiv:1302.5246, applied to noise. Per point and colour A = <|chi_t|^2> and
    B = (1/2) sum_mu <|V_mu chi_t(x + mu) - chi_t(x)|^2> = -(1/4) dA/dt. d_P^0 is the exact value of d_P with unit
    links on the same periodic lattice at continuous flow time, so the subtraction removes the free finite-lattice
    part of d_P exactly. In infinite volume d_P = 4 + (3 C_R / (8 pi^2)) g^2 + O(g^4), so g_P^2 = g^2 + O(g^4) and its
    first two beta-function coefficients are the universal ones; higher coefficients are not known. The derivation is
    in xy/notes/gauge_probe/gauge_probe.tex of the beta-fcn repository. There is no interacting finite-volume
    normalization: the tree-level factor of the energy-density coupling does not apply to the probe, whose leading
    term is a one-loop quantity, and the probe's own has not been derived. Finite-volume effects are removed by the
    infinite-volume extrapolation.
StaticProbeCoupling
    g_D^2(t) = (4 pi^2 / (3 C_R)) [D^0(t) - D(t)],  D = 8 t^2 (<C>/<A> - 4 <B>^2/<A>^2).
    The same noise vector evolved by the covariant Laplacian of the unflowed links, d chi/ds = Delta[U] chi (no gauge
    flow): the gauge analogue of the probe on the raw CDT triangulation. With C = <|Delta chi_t|^2> = -dB/dt,
    A = (1/N) sum_k exp(-2 t lambda_k) over the eigenvalues lambda_k of -Delta[U], and
    D = d_P - t d d_P/dt = 8 t^2 (<lambda^2>_t - <lambda>_t^2), the variance of the spectrum in the weight
    exp(-2 t lambda). The charged probe renormalizes like a valence scalar, lambda = Z_m lambda_R + delta m^2:
    the additive mass delta m^2 shifts the spectrum and drops out of D exactly, and Z_m (the scalar mass
    renormalization) only rescales the flow time, D(t) = D_R(Z_m t), which leaves beta as a function of g_D^2 and
    its two universal coefficients unchanged. Renormalization-group invariance gives D = 4 + 2 gamma_{m^2} at one
    loop, with gamma_{m^2} = d ln m^2 / d ln mu = -3 C_R g^2 / (8 pi^2) for a scalar in representation R, so
    D = 4 - (3 C_R / (4 pi^2)) g^2 + O(g^4) and g_D^2 = g^2 + O(g^4). D^0 is the exact free value on the same
    periodic lattice at continuous flow time. Finite-volume effects are removed by the infinite-volume
    extrapolation.
NhypStaticProbeCoupling
    The same coupling with the probe in the nHYP-smeared unflowed links (the links the nHYP-smeared fermions of the
    simulation see; observable 'nhyp', histories NA, NB, NC). Smearing changes the probe's lattice action only at
    the cutoff scale: unit links smear to unit links, so D^0 is unchanged, and the one-loop coefficient of D, a
    logarithm from loop momenta far below 1/a, is the same.

Channels at the heat-trace scale (observables 'staticmu' and 'dirac')
    A static probe's time tau is conjugate to a bare mass, so equal probe times of two probes are not equal scales.
    The value of the heat trace defines a physical scale. With s = 2 tau, K(s)/(N V) = A(tau) and the exact free
    values A^0, d^0, D^0 on the same lattice,
        scalar probe:  mu^4 = s^-2 (A / A^0) exp[(d - d^0)/2],   d = 8 tau B / A,
        Dirac probe:   mu^4 = s^-2 (A / A^0),
    both equal to s^-2 for free fields on the lattice (the continuum forms are Eq. (muscale) and the definition of
    mu_psi in xy/notes/gauge_probe/covariant_heat_flow.tex of the beta-fcn repository). exp(d/2) removes the scalar's
    additive mass; the Dirac probe has none (chiral symmetry). A channel at this scale uses the flow-time coordinate
        t = 1 / (2 mu^2),
    the probe time a free field would need to reach the scale mu, and reads its probe at the time tau(t) where
    mu(tau) = (2 t)^(-1/2). Channels of different probes at the same t are at the same physical scale.
    tau(t) is found on the mean heat trace by cubic interpolation of ln mu^4 on the measured grid and propagated to
    first order: delta tau = [ln mu^4(t) - ln mu^4(tau_0)] / (d ln mu^4/d tau). Only grid times t whose tau(t) lies
    inside the processed window (with two grid points on either side) are kept.
StaticProbeScaleCoupling
    g_D^2 of the static-links probe at its heat-trace scale (observable 'staticmu', histories SA, SB, SC):
    g_D^2(t) = g_D^2(tau(t)). Its flow beta function -t dg^2/dt is the running against the physical scale; the
    probe-time renormalization that makes the second coefficient of -tau dg_D^2/dtau non-universal does not enter.
DiracProbeRunningMass
    The static staggered Dirac probe (observable 'dirac', histories DA, DB): d psi/dtau = D^2 psi with the massless
    staggered operator of the simulation, unflowed nHYP-smeared links, staggered phases and the fermion boundary
    conditions of the ensemble. The channel value is h(t) = ln[t / tau_psi(t)]. Since
        d ln s / d ln mu^-2 = 4 / (4 + d_psi - d_psi^0) = 1 + gamma_psi
    (Eq. (muDirac) of the note, with the free-lattice normalization of mu), the flow beta function of the channel is
    the mass anomalous dimension of the probe,
        -t dh/dt = gamma_psi = 4 / (4 + d_psi - d_psi^0) - 1,
    the beta function of the running mass, mu dm/dmu = -gamma_m m. gamma_psi = gamma_m + O(g^4) with
    gamma_m = 6 C_R g^2 / (16 pi^2) at one loop, and gamma_psi equals gamma_m* at a fixed point. The free staggered
    spectrum is -P = sum_mu sin^2 p_mu with p_mu = (2 pi n + pi [antiperiodic in mu]) / L_mu. Read against a
    coupling at the same t (JointInterpolationContinuum.abscissa), it gives gamma_m as a function of that coupling.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import ClassVar

import gvar as gv
import numpy as np

from ..core.errors import ConfigurationError
from ..stages.tree_level.core import CorrectionEvidence


@dataclass(frozen=True)
class CouplingScheme:
    """Base of the coupling schemes: identity, figure symbols and the perturbative orders known in the scheme."""

    name: ClassVar[str]
    #: TeX symbols (without $) of the coupling and of its flow beta function in figures.
    coupling_symbol: ClassVar[str]
    beta_symbol: ClassVar[str]
    #: Legend heading of the perturbative reference curves drawn for this scheme.
    reference_title: ClassVar[str]
    #: Highest loop order of the beta function known in this scheme.
    known_loops: ClassVar[int]

    def histories(self, observable: str) -> tuple[str, ...]:
        """Histories (file keys without the leading 'E') that the coupling of this observable is formed from."""
        raise NotImplementedError


@dataclass(frozen=True)
class EnergyDensityCoupling(CouplingScheme):
    """The gradient-flow coupling from the flowed energy density (module docstring)."""

    name: ClassVar[str] = "energy density"
    coupling_symbol: ClassVar[str] = r"g_{\mathrm{GF}}^2"
    beta_symbol: ClassVar[str] = r"\beta_{\mathrm{GF}}"
    reference_title: ClassVar[str] = "GF perturbation theory"
    # Four loops for SU(3) at tabulated nf (theory/four_loop_gf.py); the
    # reference curves keep only the orders the theory object provides.
    known_loops: ClassVar[int] = 4

    def histories(self, observable: str) -> tuple[str, ...]:
        return (observable,)


@dataclass(frozen=True)
class NoiseProbeCoupling(CouplingScheme):
    """The noise-probe coupling g_P^2 (module docstring). Its observable is 'probe'; histories A and B."""

    representation: str = "fundamental"

    name: ClassVar[str] = "noise probe"
    observable: ClassVar[str] = "probe"
    coupling_symbol: ClassVar[str] = r"g_{\mathrm{P}}^2"
    beta_symbol: ClassVar[str] = r"\beta_{\mathrm{P}}"
    reference_title: ClassVar[str] = "Universal perturbation theory"
    known_loops: ClassVar[int] = 2

    def __post_init__(self) -> None:
        if self.representation != "fundamental":
            raise ConfigurationError("NoiseProbeCoupling is implemented for the fundamental representation only")

    def histories(self, observable: str) -> tuple[str, ...]:
        if observable != self.observable:
            raise ConfigurationError(f"observable {observable!r} does not belong to the {self.name} scheme")
        return ("A", "B")

    @staticmethod
    def casimir(nc: int) -> float:
        """C_F = (Nc^2 - 1) / (2 Nc), the quadratic Casimir of the fundamental representation."""
        return (nc * nc - 1.0) / (2.0 * nc)

    @staticmethod
    def free_dimension(flow_times, extents: tuple[int, ...]) -> np.ndarray:
        """d_P^0(t) = 8 t B_0 / A_0 = -2 t d ln A_0 / dt with unit links on a periodic lattice of the given extents.

        A_0(t) = prod_mu a_mu(t),  a_mu(t) = (1/L_mu) sum_n exp(-8 t sin^2(pi n / L_mu)), the return amplitude of
        chi_t = exp(t Delta) eta for unit-variance noise at continuous flow time.
        """
        times = np.asarray(flow_times, dtype=float)
        if times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(times < 0.0):
            raise ConfigurationError("flow times must be finite and non-negative")
        if not extents or any(isinstance(L, bool) or not isinstance(L, (int, np.integer)) or L < 1 for L in extents):
            raise ConfigurationError("lattice extents must be positive integers")
        logarithmic = np.zeros_like(times)
        for length in extents:
            s2 = np.sin(np.pi * np.arange(length) / length) ** 2
            weights = np.exp(-8.0 * np.outer(times, s2))
            logarithmic += (-8.0 * weights @ s2) / weights.sum(axis=1)
        return -2.0 * times * logarithmic

    def coupling(self, means, flow_times, *, extents: tuple[int, ...], nc: int):
        """g_P^2 from the correlated means of A and B; the ratio is formed from the means."""
        times = np.asarray(flow_times, dtype=float)
        dimension = 8.0 * times * means["B"] / means["A"]
        return 8.0 * np.pi ** 2 / (3.0 * self.casimir(nc)) * (dimension - self.free_dimension(times, extents))

    def evidence(self, *, volume: str, flow_action: str, gauge_action: str | None) -> CorrectionEvidence:
        return CorrectionEvidence(
            method="exact free-lattice subtraction",
            source="d_P^0 from the unit-link lattice sums at continuous flow time (NoiseProbeCoupling.free_dimension)",
            volume=volume, flow_action=flow_action, gauge_action=gauge_action, energy_density_operator=None,
            flow_time_units="lattice", interpolation_spacing=None,
            validity_domain="no interacting finite-volume normalization; finite-volume effects remain in g_P^2",
            implementation_notes=(f"{self.name} coupling, {self.representation} representation",),
        )


@dataclass(frozen=True)
class StaticProbeCoupling(CouplingScheme):
    """The static-links probe coupling g_D^2 (module docstring). Its observable is 'static'; histories SA, SB, SC."""

    representation: str = "fundamental"

    name: ClassVar[str] = "static probe"
    observable: ClassVar[str] = "static"
    #: Histories of A = <|chi_t|^2>, B = B_spatial + B_temporal and C = <|Delta chi_t|^2>, in that order.
    history_names: ClassVar[tuple[str, str, str]] = ("SA", "SB", "SC")
    links: ClassVar[str] = "unflowed links"
    coupling_symbol: ClassVar[str] = r"g_{\mathrm{D}}^2"
    beta_symbol: ClassVar[str] = r"\beta_{\mathrm{D}}"
    reference_title: ClassVar[str] = "Universal perturbation theory"
    known_loops: ClassVar[int] = 2

    def __post_init__(self) -> None:
        if self.representation != "fundamental":
            raise ConfigurationError("StaticProbeCoupling is implemented for the fundamental representation only")

    def histories(self, observable: str) -> tuple[str, ...]:
        if observable != self.observable:
            raise ConfigurationError(f"observable {observable!r} does not belong to the {self.name} scheme")
        return self.history_names

    @staticmethod
    def free_spread(flow_times, extents: tuple[int, ...]) -> np.ndarray:
        """D^0(t) = 8 t^2 Var(lambda) of the free lattice Laplacian's spectrum in the weight exp(-2 t lambda).

        lambda = sum_mu 4 sin^2(pi n_mu / L_mu) is a sum of independent directions, so the variance is the sum of
        the one-dimensional variances, each in the weight exp(-8 t sin^2(pi n / L_mu)).
        """
        times = np.asarray(flow_times, dtype=float)
        if times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(times < 0.0):
            raise ConfigurationError("flow times must be finite and non-negative")
        if not extents or any(isinstance(L, bool) or not isinstance(L, (int, np.integer)) or L < 1 for L in extents):
            raise ConfigurationError("lattice extents must be positive integers")
        variance = np.zeros_like(times)
        for length in extents:
            p2 = 4.0 * np.sin(np.pi * np.arange(length) / length) ** 2
            weights = np.exp(-2.0 * np.outer(times, p2))
            weights /= weights.sum(axis=1, keepdims=True)
            mean = weights @ p2
            variance += weights @ p2 ** 2 - mean ** 2
        return 8.0 * times ** 2 * variance

    def coupling(self, means, flow_times, *, extents: tuple[int, ...], nc: int):
        """g_D^2 from the correlated means of A, B and C; the moments are formed from the means."""
        times = np.asarray(flow_times, dtype=float)
        a, b, c = (means[name] for name in self.history_names)
        spread = 8.0 * times ** 2 * (c / a - 4.0 * b * b / (a * a))
        return 4.0 * np.pi ** 2 / (3.0 * NoiseProbeCoupling.casimir(nc)) * (self.free_spread(times, extents) - spread)

    def evidence(self, *, volume: str, flow_action: str, gauge_action: str | None) -> CorrectionEvidence:
        return CorrectionEvidence(
            method="exact free-lattice subtraction",
            source="D^0 from the unit-link lattice sums at continuous flow time (StaticProbeCoupling.free_spread)",
            volume=volume, flow_action=flow_action, gauge_action=gauge_action, energy_density_operator=None,
            flow_time_units="lattice", interpolation_spacing=None,
            validity_domain="no interacting finite-volume normalization; finite-volume effects remain in g_D^2",
            implementation_notes=(f"{self.name} coupling ({self.links}), {self.representation} representation",),
        )


@dataclass(frozen=True)
class NhypStaticProbeCoupling(StaticProbeCoupling):
    """g_D^2 of the probe in the nHYP-smeared unflowed links (module docstring). Observable 'nhyp'; NA, NB, NC."""

    name: ClassVar[str] = "nHYP static probe"
    observable: ClassVar[str] = "nhyp"
    history_names: ClassVar[tuple[str, str, str]] = ("NA", "NB", "NC")
    links: ClassVar[str] = "nHYP-smeared unflowed links"


def _check_grid(flow_times, extents: tuple[int, ...]) -> np.ndarray:
    times = np.asarray(flow_times, dtype=float)
    if times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(times < 0.0):
        raise ConfigurationError("flow times must be finite and non-negative")
    if not extents or any(isinstance(L, bool) or not isinstance(L, (int, np.integer)) or L < 1 for L in extents):
        raise ConfigurationError("lattice extents must be positive integers")
    return times


def free_heat_moments(flow_times, spectra) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(A^0, d^0, D^0) of a free probe whose operator -P has eigenvalues sum_mu lambda_mu(n_mu).

    spectra: one array of one-dimensional eigenvalues per direction. A^0(tau) = prod_mu mean_n exp(-2 tau lambda_mu),
    d^0 = 8 tau B^0 / A^0 = 4 tau sum_mu <lambda_mu>, D^0 = 8 tau^2 sum_mu Var(lambda_mu), the averages in the weight
    exp(-2 tau lambda_mu) of each direction (the directions are independent).
    """
    times = np.asarray(flow_times, dtype=float)
    amplitude, mean, variance = np.ones_like(times), np.zeros_like(times), np.zeros_like(times)
    for values in spectra:
        values = np.asarray(values, dtype=float)
        shift = values.min()                       # exp(-2 tau (lambda - min)) keeps the sums finite at large tau
        weights = np.exp(-2.0 * np.outer(times, values - shift))
        total = weights.sum(axis=1)
        amplitude *= np.exp(-2.0 * times * shift) * total / len(values)
        first = weights @ values / total
        mean += first
        variance += weights @ values ** 2 / total - first ** 2
    return amplitude, 4.0 * times * mean, 8.0 * times ** 2 * variance


def infinite_free_moments(flow_times, operator: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(A^0, d^0, D^0) of a free probe on the infinite lattice: the L -> infinity limit of free_heat_moments.

    Each direction's eigenvalue is c (1 - cos p) with p continuous: c = 2 for the scalar Laplacian (4 sin^2(p/2)) and
    c = 1/2 for the staggered -D^2 (sin^2 p = (1 - cos 2p)/2; the boundary conditions drop out). With x = 2 tau c and
    r_n = I_n(x)/I_0(x): the one-direction average of exp(-2 tau lambda) is e^-x I_0(x), <lambda> = c (1 - r_1) and
    Var(lambda) = c^2 [(1 + r_2)/2 - r_1^2], so (scalar) A^0 = [e^-4t I_0(4t)]^4, d^0 = 32 t (1 - r_1),
    D^0 = 128 t^2 [(1 + r_2)/2 - r_1^2] and (staggered) A^0 = [e^-t I_0(t)]^4, d^0 = 8 t (1 - r_1),
    D^0 = 8 t^2 [(1 + r_2)/2 - r_1^2], t the probe time. Bessel functions: scipy.special.ive (exponentially scaled).
    """
    from scipy.special import ive
    times = np.asarray(flow_times, dtype=float)
    if times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(times < 0.0):
        raise ConfigurationError("flow times must be finite and non-negative")
    scale = {"scalar": 2.0, "staggered": 0.5}.get(operator)
    if scale is None:
        raise ConfigurationError("operator must be 'scalar' or 'staggered'")
    x = 2.0 * times * scale
    i0, i1, i2 = ive(0, x), ive(1, x), ive(2, x)
    r1, r2 = i1 / i0, i2 / i0
    return i0 ** 4, 4.0 * times * 4.0 * scale * (1.0 - r1), 8.0 * times ** 2 * 4.0 * scale ** 2 * ((1.0 + r2) / 2.0 - r1 ** 2)


def scalar_spectra(extents: tuple[int, ...]) -> list[np.ndarray]:
    """One-dimensional eigenvalues 4 sin^2(pi n / L) of the free periodic lattice Laplacian -Delta."""
    return [4.0 * np.sin(np.pi * np.arange(L) / L) ** 2 for L in extents]


def staggered_spectra(extents: tuple[int, ...], boundary_conditions: str) -> list[np.ndarray]:
    """One-dimensional eigenvalues sin^2 p of -D^2 for the free staggered operator, p = (2 pi n + pi [a]) / L."""
    if len(boundary_conditions) != len(extents) or set(boundary_conditions) - set("pa"):
        raise ConfigurationError("boundary conditions need one character p or a per direction")
    return [np.sin((2.0 * np.pi * np.arange(L) + (np.pi if bc == "a" else 0.0)) / L) ** 2
            for L, bc in zip(extents, boundary_conditions)]


def _lagrange(nodes: np.ndarray, x: float) -> tuple[np.ndarray, np.ndarray]:
    """Weights of the interpolating polynomial through nodes and of its derivative, at x."""
    k = len(nodes)
    weights, slopes = np.ones(k), np.zeros(k)
    for j in range(k):
        others = np.delete(nodes, j)
        denominator = np.prod(nodes[j] - others)
        weights[j] = np.prod(x - others) / denominator
        slopes[j] = sum(np.prod(x - np.delete(others, i)) for i in range(k - 1)) / denominator
    return weights, slopes


def at_heat_trace_scale(flow_times, log_scale, values, *, scale_times=None):
    """Read gvar arrays on the probe-time grid at the heat-trace scale of the grid times (module docstring).

    flow_times: the probe-time grid tau_i (> 0); log_scale: ln mu^4 on it (gvars, decreasing on the means);
    values: further gvar arrays on the same grid. For every grid time t with ln mu^4(tau) = -2 ln(2 t) at a tau
    bracketed by the means between nodes 1 and n - 3, returns t, tau(t) and the values at tau(t), each to first
    order in the fluctuations around the mean solution (cubic interpolation through the four nearest nodes).
    scale_times: the candidate times t (default: flow_times), for a probe-time grid restricted to a sub-window.
    """
    times = np.asarray(flow_times, dtype=float)
    if np.any(times <= 0.0):
        raise ConfigurationError("the heat-trace scale needs positive probe times")
    means = np.asarray(gv.mean(log_scale), dtype=float)
    if not np.all(np.diff(means) < 0.0):
        raise ConfigurationError("ln mu^4 must decrease with the probe time on the processed window")
    kept, taus, results = [], [], [[] for _ in values]
    for t in (times if scale_times is None else np.asarray(scale_times, dtype=float)):
        target = -2.0 * np.log(2.0 * t)
        k = int(np.searchsorted(-means, -target)) - 1      # means[k] >= target > means[k + 1]
        if k < 1 or k + 2 > len(times) - 1:
            continue
        nodes = times[k - 1:k + 3]
        low, high = times[k], times[k + 1]
        for _ in range(60):                                  # bisection on the mean interpolant
            middle = 0.5 * (low + high)
            if _lagrange(nodes, middle)[0] @ means[k - 1:k + 3] > target:
                low = middle
            else:
                high = middle
        tau0 = 0.5 * (low + high)
        w, w1 = _lagrange(nodes, tau0)
        local = log_scale[k - 1:k + 3]
        shift = (target - w @ local) / (w1 @ local)
        kept.append(t)
        taus.append(tau0 + shift)
        for result, array in zip(results, values):
            piece = array[k - 1:k + 3]
            result.append(w @ piece + (w1 @ piece) * shift)
    return np.asarray(kept), np.asarray(taus, dtype=object), [np.asarray(r, dtype=object) for r in results]


@dataclass(frozen=True)
class StaticProbeScaleCoupling(StaticProbeCoupling):
    """g_D^2 of the static-links probe at its heat-trace scale (module docstring). Observable 'staticmu'."""

    name: ClassVar[str] = "static probe at the heat-trace scale"
    observable: ClassVar[str] = "staticmu"
    free_volume: ClassVar[str] = "box"

    def free_moments(self, flow_times, extents: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(A^0, d^0, D^0) of the free scalar probe: on the lattice of the ensemble (box) or infinite."""
        times = _check_grid(flow_times, extents)
        if self.free_volume == "infinite":
            return infinite_free_moments(times, "scalar")
        return free_heat_moments(times, scalar_spectra(extents))

    def channel(self, means, flow_times, *, extents: tuple[int, ...], nc: int):
        """(t, g_D^2(t)) on the grid times t whose probe time tau(t) is inside the processed window."""
        times = _check_grid(flow_times, extents)
        a, b, c = (means[name] for name in self.history_names)
        amplitude, dimension, spread = self.free_moments(times, extents)
        d = 8.0 * times * b / a
        coupling = 4.0 * np.pi ** 2 / (3.0 * NoiseProbeCoupling.casimir(nc)) * (
            spread - 8.0 * times ** 2 * (c / a - 4.0 * b * b / (a * a)))
        log_scale = np.log(a / amplitude) + 0.5 * (d - dimension) - 2.0 * np.log(2.0 * times)
        start, coupling = self._one_gluon(times, coupling)
        kept, _, (values,) = at_heat_trace_scale(times[start:], log_scale[start:], (coupling[start:],),
                                                 scale_times=times)
        return kept, values

    def _one_gluon(self, times, coupling):
        """(first kept probe-time index, coupling on the probe-time grid): no change here; see the one-gluon schemes."""
        return 0, coupling

    def evidence(self, *, volume: str, flow_action: str, gauge_action: str | None) -> CorrectionEvidence:
        base = super().evidence(volume=volume, flow_action=flow_action, gauge_action=gauge_action)
        return replace(base, implementation_notes=(
            *base.implementation_notes, "read at the heat-trace scale t = 1/(2 mu^2), "
            "mu^4 = s^-2 (A/A^0) exp[(d - d^0)/2] (StaticProbeScaleCoupling)",
            f"free normalization A^0, d^0, D^0: {self.free_volume} lattice"))


@dataclass(frozen=True)
class StaticProbeScaleCouplingInfiniteFree(StaticProbeScaleCoupling):
    """StaticProbeScaleCoupling normalized by the free values of the infinite lattice (infinite_free_moments), not of
    the ensemble's box. Observable 'staticmuinf'; histories SA, SB, SC.

    The box values carry the free field's finite-volume effects (its exact zero modes), which grow with tau/L^2 and
    are large at the end of the probe-time window; the interacting moments need not have them. With the infinite
    normalization the data keep only their own finite-volume effects, removed by L -> infinity at fixed t."""

    name: ClassVar[str] = "static probe at the heat-trace scale, infinite-lattice free normalization"
    observable: ClassVar[str] = "staticmuinf"
    free_volume: ClassVar[str] = "infinite"


# ---------------------------------------------------------------- one-gluon (O(g0^2)) improvement of the probes
#: Probe times are used only on the longest tail of the window on which the factor c(tau) lies in this range: below
#: tau ~ 2.2 the one-gluon coefficient differs from the continuum one by factors of 2 or more and changes sign
#: (theory.probe_one_gluon), where an improvement at this order cannot be trusted.
ONE_GLUON_RANGE = (0.5, 2.0)


def _one_gluon_factor(times, probe: str) -> np.ndarray:
    """c(tau) of theory.probe_one_gluon.tree_level_factor on the probe-time grid (computed once per grid)."""
    return _one_gluon_factor_cached(tuple(float(t) for t in times), probe)


@lru_cache(maxsize=16)
def _one_gluon_factor_cached(times: tuple[float, ...], probe: str) -> np.ndarray:
    from .probe_one_gluon import tree_level_factor
    factor = tree_level_factor(np.asarray(times), probe)
    factor.setflags(write=False)
    return factor


def _one_gluon_start(factor: np.ndarray) -> int:
    """First index of the longest tail of the grid on which ONE_GLUON_RANGE[0] <= c <= ONE_GLUON_RANGE[1]."""
    low, high = ONE_GLUON_RANGE
    outside = np.flatnonzero((factor < low) | (factor > high))
    return int(outside[-1]) + 1 if len(outside) else 0


def _cumulative_integral(x: np.ndarray, f) -> np.ndarray:
    """int_{x_0}^{x_i} f for every node: on each interval the cubic through the four nearest nodes, integrated exactly
    (3-point Gauss-Legendre). f may hold gvars."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 4:
        raise ConfigurationError("cumulative integration needs at least four nodes")
    gauss, weights = np.polynomial.legendre.leggauss(3)
    out = [0.0 * f[0]]
    for i in range(n - 1):
        first = min(max(i - 1, 0), n - 4)
        nodes = x[first:first + 4]
        half = 0.5 * (x[i + 1] - x[i])
        row = np.zeros(4)
        for g, w in zip(gauss, weights):
            row += w * half * _lagrange(nodes, x[i] + half * (1.0 + g))[0]
        out.append(out[-1] + row @ f[first:first + 4])
    return np.asarray(out, dtype=object if isinstance(out[-1], gv.GVar) else float)


@dataclass(frozen=True)
class StaticProbeScaleCouplingOneGluon(StaticProbeScaleCouplingInfiniteFree):
    """staticmuinf improved at the first order at which the gauge field enters (theory.probe_one_gluon).

    g_D^2(tau) = c_D(tau) g^2 + O(g^4) on the lattice, c_D -> 1 in the continuum. Observable 'staticmuinfimp':
    g_D^2(tau) / c_D(tau) on the probe-time grid, read at the heat-trace scale, the analogue of the tree-level
    normalization of t^2 E; histories SA, SB, SC. Only the probe times of the longest tail of the window with
    c_D in ONE_GLUON_RANGE are used."""

    name: ClassVar[str] = "static probe at the heat-trace scale, infinite-lattice free normalization, one-gluon improved"
    observable: ClassVar[str] = "staticmuinfimp"

    def histories(self, observable: str) -> tuple[str, ...]:
        if observable != self.observable:
            raise ConfigurationError(f"observable {observable!r} does not belong to the {self.name} scheme")
        return self.history_names

    def _one_gluon(self, times, coupling):
        factor = _one_gluon_factor(times, "scalar")
        start = _one_gluon_start(factor)
        return start, coupling / factor

    def evidence(self, *, volume: str, flow_action: str, gauge_action: str | None) -> CorrectionEvidence:
        base = super().evidence(volume=volume, flow_action=flow_action, gauge_action=gauge_action)
        return replace(base, implementation_notes=(
            *base.implementation_notes,
            "one-gluon improvement g_D^2 / c_D(tau), c_D the lattice over the continuum O(g0^2) coefficient "
            f"(theory.probe_one_gluon); probe times with {ONE_GLUON_RANGE[0]} <= c_D <= {ONE_GLUON_RANGE[1]}"))


@dataclass(frozen=True)
class DiracProbeRunningMass(CouplingScheme):
    """h(t) = ln[t / tau_psi(t)] of the static staggered Dirac probe; -t dh/dt = gamma_psi (module docstring).

    Observable 'dirac'; histories DA, DB. boundary_conditions: the fermion boundary conditions of the ensembles, one
    character p or a per direction (time last).
    """

    boundary_conditions: str = "pppa"

    name: ClassVar[str] = "Dirac probe running mass"
    observable: ClassVar[str] = "dirac"
    history_names: ClassVar[tuple[str, str]] = ("DA", "DB")
    coupling_symbol: ClassVar[str] = r"\ln(t/\tau_\psi)"
    beta_symbol: ClassVar[str] = r"\gamma_\psi"
    reference_title: ClassVar[str] = "Universal perturbation theory"
    known_loops: ClassVar[int] = 1

    def __post_init__(self) -> None:
        if not self.boundary_conditions or set(self.boundary_conditions) - set("pa"):
            raise ConfigurationError("boundary conditions need one character p or a per direction")

    def histories(self, observable: str) -> tuple[str, ...]:
        if observable != self.observable:
            raise ConfigurationError(f"observable {observable!r} does not belong to the {self.name} scheme")
        return self.history_names

    free_volume: ClassVar[str] = "box"

    def free_moments(self, flow_times, extents: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(A^0, d^0, D^0) of the free staggered Dirac probe at continuous probe time: on the lattice of the ensemble
        with its boundary conditions (box) or infinite."""
        times = _check_grid(flow_times, extents)
        if self.free_volume == "infinite":
            return infinite_free_moments(times, "staggered")
        return free_heat_moments(times, staggered_spectra(extents, self.boundary_conditions))

    def perturbative(self, couplings, *, loops: int = 1, nc: int):
        """gamma_m to the given loop order in g^2 of any scheme: the one-loop 6 C_F g^2 / (16 pi^2) is universal;
        higher orders depend on the coupling and mass schemes and are not known for this one."""
        if loops != 1:
            raise ConfigurationError("only the one-loop gamma_m is scheme independent")
        return 6.0 * NoiseProbeCoupling.casimir(nc) * np.asarray(couplings, dtype=float) / (16.0 * np.pi ** 2)

    def anomalous_dimension(self, means, flow_times, *, extents: tuple[int, ...]):
        """gamma_psi(tau) = 4 / (4 + d_psi - d_psi^0) - 1 at the probe times themselves."""
        times = _check_grid(flow_times, extents)
        a, b = (means[name] for name in self.history_names[:2])
        return 4.0 / (4.0 + 8.0 * times * b / a - self.free_moments(times, extents)[1]) - 1.0

    def channel(self, means, flow_times, *, extents: tuple[int, ...], nc: int):
        """(t, h(t)) on the grid times t whose probe time tau_psi(t) is inside the processed window."""
        times = _check_grid(flow_times, extents)
        a = means[self.history_names[0]]
        amplitude = self.free_moments(times, extents)[0]
        kept, taus, _ = at_heat_trace_scale(times, np.log(a / amplitude) - 2.0 * np.log(2.0 * times), ())
        return kept, np.log(kept) - np.log(taus)

    def evidence(self, *, volume: str, flow_action: str, gauge_action: str | None) -> CorrectionEvidence:
        return CorrectionEvidence(
            method="exact free-lattice normalization of the heat-trace scale",
            source="A^0 of the free staggered operator, boundary conditions "
                   f"{self.boundary_conditions} (DiracProbeRunningMass.free_moments)",
            volume=volume, flow_action=flow_action, gauge_action=gauge_action, energy_density_operator=None,
            flow_time_units="lattice", interpolation_spacing=None,
            validity_domain="no interacting finite-volume normalization; finite-volume effects remain",
            implementation_notes=(f"{self.name}: h = ln(t/tau_psi), -t dh/dt = gamma_psi, read at t = 1/(2 mu_psi^2)",
                                  f"free normalization A^0, d^0: {self.free_volume} lattice"),
        )


@dataclass(frozen=True)
class DiracProbeRunningMassInfiniteFree(DiracProbeRunningMass):
    """DiracProbeRunningMass normalized by the free values of the infinite lattice (infinite_free_moments). Observable
    'diracinf'; histories DA, DB. See StaticProbeScaleCouplingInfiniteFree."""

    name: ClassVar[str] = "Dirac probe running mass, infinite-lattice free normalization"
    observable: ClassVar[str] = "diracinf"
    free_volume: ClassVar[str] = "infinite"


@dataclass(frozen=True)
class DiracProbeRunningMassOneGluon(DiracProbeRunningMassInfiniteFree):
    """diracinf improved at the first order at which the gauge field enters (theory.probe_one_gluon), normalized.

    gamma_psi(tau) = c_gamma(tau) gamma_0 g^2 + O(g^4) on the lattice, c_gamma -> 1 in the continuum. Observable
    'diracinfdiv': h~(t) with -t dh~/dt = gamma_psi(t) / c_gamma(tau_psi(t)). Since h = -(1/2) ln(A/A^0) at tau_psi
    and dh/dtau = (d - d^0)/(4 tau), h~(tau) = int (d - d^0)/(4 tau c_gamma) dtau on the probe-time grid (cubic
    through the four nearest nodes, integrated exactly), read at tau_psi(t); the constant of integration drops out of
    gamma. Histories DA, DB. Only the probe times of the longest tail of the window with c_gamma in ONE_GLUON_RANGE
    are used."""

    name: ClassVar[str] = "Dirac probe running mass, infinite-lattice free normalization, one-gluon normalized"
    observable: ClassVar[str] = "diracinfdiv"

    def channel(self, means, flow_times, *, extents: tuple[int, ...], nc: int):
        """(t, h~(t)) on the grid times t whose probe time tau_psi(t) is inside the used part of the window."""
        times = _check_grid(flow_times, extents)
        a, b = (means[name] for name in self.history_names[:2])
        amplitude, dimension, _ = self.free_moments(times, extents)
        factor = _one_gluon_factor(times, "staggered")
        start = _one_gluon_start(factor)
        tau = times[start:]
        slope = (8.0 * tau * b[start:] / a[start:] - dimension[start:]) / (4.0 * tau * factor[start:])
        log_scale = np.log(a / amplitude) - 2.0 * np.log(2.0 * times)
        kept, _, (values,) = at_heat_trace_scale(tau, log_scale[start:], (_cumulative_integral(tau, slope),),
                                                 scale_times=times)
        return kept, values

    def evidence(self, *, volume: str, flow_action: str, gauge_action: str | None) -> CorrectionEvidence:
        base = super().evidence(volume=volume, flow_action=flow_action, gauge_action=gauge_action)
        return replace(base, implementation_notes=(
            *base.implementation_notes,
            "one-gluon improvement gamma_psi / c_gamma(tau_psi), c_gamma the lattice over the continuum O(g0^2) "
            f"coefficient (theory.probe_one_gluon); probe times with {ONE_GLUON_RANGE[0]} <= c_gamma <= "
            f"{ONE_GLUON_RANGE[1]}"))


@dataclass(frozen=True)
class DiracProbeRunningMassOneGluonSubtracted(DiracProbeRunningMassInfiniteFree):
    """diracinf with its O(g0^2) lattice artifact subtracted, the improved scalar coupling as reference coupling.

    Observable 'diracinfsub': h~(t) with -t dh~/dt = gamma_psi(t) - gamma_0 [c_gamma(tau_psi(t)) - 1] g~^2(t), where
    g~^2(t) is the one-gluon improved scalar coupling of StaticProbeScaleCouplingOneGluon ('staticmuinfimp') at the
    same t, gamma_0 = 6 C_F/(16 pi^2). Both terms are gamma_0 g^2 (1 + O(g^2)), so the subtraction removes exactly
    the O(g^2) artifact; at O(g^4) the result depends on the reference coupling. h~ = h + int gamma_0 (c_gamma - 1) g~^2 d ln t
    over the grid times kept by both channels; h(tau) = int (d - d^0)/(4 tau) dtau on the probe-time grid as in
    DiracProbeRunningMassOneGluon (both integrals: cubic through the four nearest nodes, integrated exactly).
    Histories DA, DB (Dirac) and SA, SB, SC (scalar), so the reference coupling is correlated with gamma_psi.
    c_gamma(tau_psi) is read at the fluctuating tau_psi(t) to first order, like h."""

    name: ClassVar[str] = "Dirac probe running mass, infinite-lattice free normalization, one-gluon subtracted"
    observable: ClassVar[str] = "diracinfsub"
    history_names: ClassVar[tuple[str, ...]] = ("DA", "DB", "SA", "SB", "SC")

    def channel(self, means, flow_times, *, extents: tuple[int, ...], nc: int):
        """(t, h~(t)) on the grid times kept by both the Dirac channel and the improved scalar channel."""
        times = _check_grid(flow_times, extents)
        a, b = means["DA"], means["DB"]
        amplitude, dimension, _ = self.free_moments(times, extents)
        factor = _one_gluon_factor(times, "staggered")
        start = _one_gluon_start(factor)
        tau = times[start:]
        slope = (8.0 * tau * b[start:] / a[start:] - dimension[start:]) / (4.0 * tau)
        log_scale = np.log(a / amplitude) - 2.0 * np.log(2.0 * times)
        kept, _, (h, c_gamma) = at_heat_trace_scale(tau, log_scale[start:],
                                                    (_cumulative_integral(tau, slope), factor[start:]),
                                                    scale_times=times)
        scalar_kept, coupling = STATIC_PROBE_AT_SCALE_ONE_GLUON.channel(
            {name: means[name] for name in StaticProbeScaleCouplingOneGluon.history_names}, times,
            extents=extents, nc=nc)
        dirac_rows = np.isin(kept, scalar_kept)
        scalar_rows = np.isin(scalar_kept, kept)
        common = kept[dirac_rows]
        if len(common) < 5:
            raise ConfigurationError("the Dirac and the scalar channel share fewer than five grid times")
        gamma0 = 6.0 * NoiseProbeCoupling.casimir(nc) / (16.0 * np.pi ** 2)
        artifact = gamma0 * (c_gamma[dirac_rows] - 1.0) * coupling[scalar_rows]
        return common, h[dirac_rows] + _cumulative_integral(np.log(common), artifact)

    def evidence(self, *, volume: str, flow_action: str, gauge_action: str | None) -> CorrectionEvidence:
        base = super().evidence(volume=volume, flow_action=flow_action, gauge_action=gauge_action)
        return replace(base, implementation_notes=(
            *base.implementation_notes,
            "one-gluon subtraction gamma_psi - gamma_0 (c_gamma(tau_psi) - 1) g~^2, g~^2 = staticmuinfimp at the same "
            f"t (theory.probe_one_gluon); probe times with {ONE_GLUON_RANGE[0]} <= c <= {ONE_GLUON_RANGE[1]}"))


ENERGY_DENSITY = EnergyDensityCoupling()
NOISE_PROBE = NoiseProbeCoupling()
STATIC_PROBE = StaticProbeCoupling()
NHYP_STATIC_PROBE = NhypStaticProbeCoupling()
STATIC_PROBE_AT_SCALE = StaticProbeScaleCoupling()
DIRAC_PROBE = DiracProbeRunningMass()
STATIC_PROBE_AT_SCALE_INFINITE = StaticProbeScaleCouplingInfiniteFree()
DIRAC_PROBE_INFINITE = DiracProbeRunningMassInfiniteFree()
STATIC_PROBE_AT_SCALE_ONE_GLUON = StaticProbeScaleCouplingOneGluon()
DIRAC_PROBE_ONE_GLUON = DiracProbeRunningMassOneGluon()
DIRAC_PROBE_ONE_GLUON_SUBTRACTED = DiracProbeRunningMassOneGluonSubtracted()


def coupling_scheme(observable: str) -> CouplingScheme:
    """The scheme of a lattice-gauge-theory observable: 'probe' is the noise probe, 'static' the static-links probe,
    'nhyp' the static-links probe in nHYP-smeared links, 'staticmu' the static-links probe at its heat-trace scale,
    'dirac' the Dirac probe's running mass, 'staticmuinf' and 'diracinf' the same two normalized by the free values of
    the infinite lattice, 'staticmuinfimp', 'diracinfdiv' and 'diracinfsub' those with the one-gluon improvement
    (normalized scalar coupling; normalized or subtracted anomalous dimension); energy-density operators and their
    declared combinations belong to the energy-density scheme."""
    for scheme in (NOISE_PROBE, STATIC_PROBE, NHYP_STATIC_PROBE, STATIC_PROBE_AT_SCALE, DIRAC_PROBE,
                   STATIC_PROBE_AT_SCALE_INFINITE, DIRAC_PROBE_INFINITE, STATIC_PROBE_AT_SCALE_ONE_GLUON,
                   DIRAC_PROBE_ONE_GLUON, DIRAC_PROBE_ONE_GLUON_SUBTRACTED):
        if observable == scheme.observable:
            return scheme
    return ENERGY_DENSITY
