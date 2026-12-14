"""Finite-volume, finite-spacing tree-level normalization (TLN).

This module implements published Eq. (6.2) of Fodor et al., JHEP 09 (2014) 018,
``https://doi.org/10.1007/JHEP09(2014)018``, for periodic gauge fields. In
lattice units ``a=1``, the normalized tree-level factor is

``C(t,L) = 128*pi**2*t**2/(3*V) + 64*pi**2*t**2/(3*V) * sum_{p != 0} T(p,t)``.

Here ``T`` is the trace of two flowed kernels, the inverse gauge-action
kernel, and the energy-density kernel. ``tree_level_delta`` returns
``C(t,L)-1`` because processing divides the measured coupling by ``1+delta``.

Wilson, Symanzik and Zeuthen flows are supported. Zeuthen uses the
row factor (1-p_hat_mu**2/12) multiplying the LW force, not Symanzik
flow: Ramos and Sint, arXiv:1508.05552, Eq. (1.5) and Appendix C.
Its nonsymmetric heat kernel is reduced by a diagonal similarity transform.
The dynamical gauge action
may be Wilson or tree-level Symanzik, and the energy-density operator may be
plaquette, tree-level Symanzik, or clover. Those discretizations are recorded
because they change the finite-spacing factor.

The direct momentum sum is reorganized without changing the formula: spatial
permutations and reflections are replaced by weighted momentum orbits; the
symmetric flow kernel is diagonalized once per momentum; and equal spectral
exponents are collapsed. The collapsed spectrum is evaluated directly at the
requested flow times with a fixed-order reduction. The zero momentum mode is
omitted from the lattice sum and restored analytically.

This code was originally implemented by Akhil Chauhan from the University of Illinois
Urbana-Champaign.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from numba import njit, prange
import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from .core import (
    CorrectionEstimate,
    CorrectionEvidence,
    CorrectionRequest,
    LatticeGeometry,
    TreeLevelCorrectionError,
)


_ENERGY_KERNEL = {
    "p": 0.0,
    "s": -1.0 / 12.0,
    "c": 999.0,
}
_GAUGE_KERNEL = {
    "s": -1.0 / 12.0,
    "w": 0.0,
}
_DIRECTIONS = np.arange(4)
_METHOD = "finite-lattice-tree-level-normalization"
_SOURCE = "https://doi.org/10.1007/JHEP09(2014)018"


@dataclass(frozen=True)
class FiniteLatticeTreeLevelNormalization:
    """Finite-volume, finite-spacing tree-level correction method."""

    exponent_collapse_tolerance: float = 1e-11

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.exponent_collapse_tolerance)
            or self.exponent_collapse_tolerance <= 0.0
        ):
            raise ConfigurationError(
                "exponent_collapse_tolerance must be positive and finite"
            )

    def estimate(self, request: CorrectionRequest) -> CorrectionEstimate:
        return tree_level_correction(
            request.flow_times,
            flow_action=request.flow_action,
            observable=request.energy_density_operator,
            volume=request.volume,
            gauge_action=request.gauge_action,
            exponent_collapse_tolerance=(
                self.exponent_collapse_tolerance
            ),
        )


def _momentum_orbits(spatial_extent: int, temporal_extent: int):
    """Return nonzero momentum representatives and exact multiplicities.

    Reflections reduce each component to ``0..N_mu//2``. Permuting the equal
    spatial axes permits sorted triples ``n_x <= n_y <= n_z``. The closure
    check proves that all ``Ns**3*Nt - 1`` nonzero momenta are represented.
    """
    spatial = np.arange(spatial_extent // 2 + 1)
    temporal = np.arange(temporal_extent // 2 + 1)
    spatial_reflections = np.where(
        (spatial == 0) | (2 * spatial == spatial_extent), 1, 2,
    )
    temporal_reflections = np.where(
        (temporal == 0) | (2 * temporal == temporal_extent), 1, 2,
    )

    first, second, third = np.meshgrid(spatial, spatial, spatial, indexing="ij",)
    keep = (first <= second) & (second <= third)
    first = first[keep]
    second = second[keep]
    third = third[keep]

    first_equals_second = first == second
    second_equals_third = second == third
    permutations = np.where(
        first_equals_second & second_equals_third,
        1,
        np.where(first_equals_second | second_equals_third, 3, 6),
    )
    spatial_multiplicity = (
        permutations
        * spatial_reflections[first]
        * spatial_reflections[second]
        * spatial_reflections[third]
    )

    temporal_count = temporal.size
    representatives = np.empty(
        (first.size * temporal_count, 4),
        dtype=np.int64,
    )
    representatives[:, 0] = np.repeat(first, temporal_count)
    representatives[:, 1] = np.repeat(second, temporal_count)
    representatives[:, 2] = np.repeat(third, temporal_count)
    representatives[:, 3] = np.tile(temporal, first.size)
    multiplicities = (
        np.repeat(spatial_multiplicity, temporal_count)
        * np.tile(temporal_reflections, first.size)
    ).astype(float)

    representatives = representatives[1:]
    multiplicities = multiplicities[1:]
    expected = spatial_extent**3 * temporal_extent - 1
    if int(multiplicities.sum()) != expected:
        raise TreeLevelCorrectionError("tree-level momentum-orbit multiplicities do not close")
    return representatives, multiplicities


def _action_kernel(coefficient, half_momentum, half_squared, half_norm):
    """Evaluate the Symanzik-family kernel of published Eq. (3.5)."""
    matrix = (
        -half_momentum[:, :, None]
        * half_momentum[:, None, :]
        * (
            1.0
            - coefficient
            * (half_squared[:, :, None] + half_squared[:, None, :])
        )
    )
    matrix[:, _DIRECTIONS, _DIRECTIONS] += (
        half_norm[:, None]
        - coefficient * np.sum(half_squared**2, axis=1)[:, None]
        - coefficient * half_squared * half_norm[:, None]
    )
    return matrix


def _clover_kernel(momentum, momentum_norm, cosine_half):
    """Evaluate the clover energy-density kernel of published Eq. (3.6)."""
    matrix = -momentum[:, :, None] * momentum[:, None, :]
    matrix[:, _DIRECTIONS, _DIRECTIONS] += momentum_norm[:, None]
    return matrix * cosine_half[:, :, None] * cosine_half[:, None, :]


def _kernel(
    coefficient,
    half_momentum,
    half_squared,
    half_norm,
    momentum,
    momentum_norm,
    cosine_half,
):
    """Dispatch a Symanzik coefficient or the private clover sentinel."""
    if coefficient == 999.0:
        return _clover_kernel(momentum, momentum_norm, cosine_half)
    return _action_kernel(coefficient, half_momentum, half_squared, half_norm,)


def _wilson_trace(half, squared, norm, gauge, energy, pi=None):
    """Transverse energy trace for Wilson heat, optionally with a sea insertion.

    With v = h/|h|, the rectangular gauge operator on v-perp equals
    norm times the restriction of a diagonal matrix. Its constrained inverse
    in these units is L = diag(d) - a a^T / k, a = d v and k = v.a.
    """
    v = half/np.sqrt(norm[:, None])
    squared_v = squared/norm[:, None]
    offset = squared + np.sum(squared_v*squared, axis=1)[:, None]
    d = 1/(1-gauge*offset)
    a = d*v
    k = np.sum(v*a, axis=1)
    clover = energy == _ENERGY_KERNEL["c"]
    if clover:
        m = 1-squared/4
        diagonal = m*np.sum(squared_v*m, axis=1)[:, None]
        c = m*v
        lc = d*c - a*(np.sum(a*c, axis=1)/k)[:, None]
    else:
        diagonal = 1-energy*offset
    if pi is None:
        terms = diagonal*(d - a*a/k[:, None])
        if clover:
            terms -= c*lc
        return np.sum(terms, axis=1)

    # Diagonal of L Pi L. The difference between the two contractions
    # with Pi vanishes for symmetric Pi, but callers may supply either form.
    if pi.ndim == 1:
        # A diagonal insertion shared by all momenta (Haar or FP contact).
        diag_pi = pi
        pa = atp = pi*a
    else:
        diag_pi = np.diagonal(pi, axis1=1, axis2=2)
        pa = np.einsum("nij,nj->ni", pi, a)
        atp = np.einsum("ni,nij->nj", a, pi)
    ak = a/k[:, None]
    lpl = d*d*diag_pi - d*ak*(pa+atp)
    lpl += ak*ak*np.sum(a*pa, axis=1)[:, None]
    trace = np.sum(diagonal*lpl, axis=1)
    if clover:
        trace -= (np.sum(pi*lc*lc, axis=1) if pi.ndim == 1 else
                  np.einsum("ni,nij,nj->n", lc, pi, lc))
    return trace/norm


def _spectral_terms(
    representatives,
    multiplicities,
    spatial_extent,
    temporal_extent,
    flow_kernel,
    gauge_kernel,
    energy_kernel,
    block_size=200_000,
    *, extents=None, polarization=None,
):
    """Reduce the nonzero momentum trace to exponential coefficients.

    With ``Sf+G = V diag(lambda) V.T``, define
    ``A = V.T @ inv(Sg+G) @ V`` and ``B = V.T @ Se @ V``. The trace at one
    momentum is ``sum_ij A_ij B_ji exp[-t(lambda_i+lambda_j)]``. Orbit
    multiplicities are folded into the coefficients. Blocks bound temporary
    memory without changing the mathematical sum.
    """
    if extents is None:
        extents = (spatial_extent,) * 3 + (temporal_extent,)
    coefficients = []
    exponents = []

    for lower in range(0, representatives.shape[0], block_size):
        indices = representatives[lower : lower + block_size]
        weights = multiplicities[lower : lower + block_size]
        lattice_momentum = 2.0 * np.pi * indices / extents
        half_momentum = 2.0 * np.sin(lattice_momentum / 2.0)
        half_squared = half_momentum**2
        half_norm = half_squared.sum(axis=1)
        if flow_kernel == 0.0 and gauge_kernel < 1/8:
            pi = None if polarization is None else polarization[lower : lower+block_size]
            trace = _wilson_trace(half_momentum, half_squared, half_norm, gauge_kernel, energy_kernel, pi)
            coefficients.append(weights*trace)
            exponents.append(2.0*half_norm)
            continue
        momentum = np.sin(lattice_momentum)
        momentum_norm = (momentum**2).sum(axis=1)
        cosine_half = np.cos(lattice_momentum / 2.0)

        gauge_fixing = half_momentum[:, :, None] * half_momentum[:, None, :]
        zeuthen = flow_kernel == "zeuthen"
        flow_matrix = _kernel(
            -1.0 / 12.0 if zeuthen else flow_kernel,
            half_momentum,
            half_squared,
            half_norm,
            momentum,
            momentum_norm,
            cosine_half,
        ) + gauge_fixing
        gauge_matrix = _kernel(
            gauge_kernel,
            half_momentum,
            half_squared,
            half_norm,
            momentum,
            momentum_norm,
            cosine_half,
        ) + gauge_fixing
        energy_matrix = _kernel(
            energy_kernel,
            half_momentum,
            half_squared,
            half_norm,
            momentum,
            momentum_norm,
            cosine_half,
        )

        # For a sea insertion the covariance between the two linear flows is
        # P Pi P. Pi holds a sum over reflected momenta in midpoint convention.
        # The longitudinal lift in P drops out because T^dagger Se T kills p_hat.
        sea_covariance = None
        if polarization is not None:
            inverse = np.linalg.inv(gauge_matrix)
            sea_covariance = inverse @ polarization[lower : lower + block_size] @ inverse

        if flow_kernel == 0.0:
            # Wilson flow plus Feynman gauge fixing is exactly p_hat² I.
            # Its exponential is scalar, so the trace needs one spectral term
            # per orbit rather than sixteen degenerate eigenvector products.
            # This is an algebraic identity, not a momentum truncation; it
            # bounds storage for large physical-point lattices as well.
            trace_matrix = (np.linalg.solve(gauge_matrix, energy_matrix)
                            if sea_covariance is None else sea_covariance @ energy_matrix)
            coefficients.append(weights * np.trace(trace_matrix, axis1=1, axis2=2))
            exponents.append(2.0 * half_norm)
            continue

        if zeuthen:
            # K_Z = R S_LW at zero flow gauge damping. K_Z p_hat=0.
            # K_Z = sqrt(R) [sqrt(R) S_LW sqrt(R)] invsqrt(R).
            # Gauge-invariant E annihilates the undamped longitudinal mode.
            root_r = np.sqrt(1.0 - half_squared / 12.0)
            flow_matrix = (flow_matrix - gauge_fixing) * root_r[:, :, None] * root_r[:, None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(flow_matrix)
        transpose = np.swapaxes(eigenvectors, 1, 2)
        if zeuthen:
            inverse_r_vectors = eigenvectors / root_r[:, :, None]
            r_vectors = eigenvectors * root_r[:, :, None]
            inverse_basis = inverse_r_vectors
            measured_energy = np.swapaxes(r_vectors, 1, 2) @ (energy_matrix @ r_vectors)
        else:
            inverse_basis = eigenvectors
            measured_energy = transpose @ (energy_matrix @ eigenvectors)
        covariance_vectors = (np.linalg.solve(gauge_matrix, inverse_basis) if sea_covariance is None
                              else sea_covariance @ inverse_basis)
        inverse_action = np.swapaxes(inverse_basis, 1, 2) @ covariance_vectors
        coefficients.append(
            (
                inverse_action
                * np.swapaxes(measured_energy, 1, 2)
                * weights[:, None, None]
            ).ravel()
        )
        exponents.append((eigenvalues[:, :, None] + eigenvalues[:, None, :]).ravel())

    return np.concatenate(coefficients), np.concatenate(exponents)


def _collapse_terms(exponents, coefficients, tolerance=1e-11):
    """Merge numerically equal exponents by summing their coefficients."""
    order = np.argsort(exponents, kind="stable")
    sorted_exponents = exponents[order]
    sorted_coefficients = coefficients[order]
    starts_new = np.empty(sorted_exponents.size, dtype=bool)
    starts_new[0] = True
    np.greater(np.diff(sorted_exponents), tolerance, out=starts_new[1:],)
    starts = np.flatnonzero(starts_new)
    return (sorted_exponents[starts], np.add.reduceat(sorted_coefficients, starts),)


@njit(parallel=True, cache=False)
def _evaluate_spectrum(coefficients, exponents, flow_times):
    """Evaluate spectral terms directly with a fixed per-time reduction."""
    values = np.empty(flow_times.shape[0])
    for time_index in prange(flow_times.shape[0]):
        total = 0.0
        for term_index in range(coefficients.shape[0]):
            total += coefficients[term_index] * np.exp(
                -flow_times[time_index] * exponents[term_index]
            )
        values[time_index] = total
    return values


@lru_cache(maxsize=64)
def _tree_level_spectrum(
    spatial_extent: int,
    temporal_extent: int,
    gauge_kernel: float,
    energy_kernel: float,
    exponent_collapse_tolerance: float,
    flow_action: str = "wilson",
):
    """Compute and cache collapsed nonzero-momentum spectral terms."""
    representatives, multiplicities = _momentum_orbits(
        spatial_extent,
        temporal_extent,
    )
    coefficients, exponents = _spectral_terms(
        representatives,
        multiplicities,
        spatial_extent,
        temporal_extent,
        flow_kernel={"wilson": 0.0, "symanzik": -1.0 / 12.0, "zeuthen": "zeuthen"}[flow_action],
        gauge_kernel=gauge_kernel,
        energy_kernel=energy_kernel,
    )
    exponents, coefficients = _collapse_terms(
        exponents,
        coefficients,
        tolerance=exponent_collapse_tolerance,
    )
    coefficients.setflags(write=False)
    exponents.setflags(write=False)
    return coefficients, exponents


def _tree_level_normalization(
    flow_times: np.ndarray,
    *,
    spatial_extent: int,
    temporal_extent: int,
    gauge_kernel: float,
    energy_kernel: float,
    exponent_collapse_tolerance: float,
    flow_action: str = "wilson",
) -> np.ndarray:
    """Evaluate published Eq. (6.2) directly at requested flow times."""
    coefficients, exponents = _tree_level_spectrum(
        spatial_extent,
        temporal_extent,
        gauge_kernel,
        energy_kernel,
        exponent_collapse_tolerance,
        flow_action,
    )
    lattice_sum = _evaluate_spectrum(
        coefficients,
        exponents,
        flow_times,
    )
    prefactor = (
        64.0
        * np.pi**2
        * flow_times * flow_times
        / (3.0 * spatial_extent**3 * temporal_extent)
    )
    return 2.0 * prefactor + prefactor * lattice_sum


def _geometry(volume: str) -> tuple[int, int]:
    """Parse an isotropic spatial lattice and its temporal extent."""
    values = LatticeGeometry.parse_four_dimensional(volume).extents
    if len(set(values[:3])) != 1:
        raise TreeLevelCorrectionError("tree-level normalization requires equal spatial extents")
    if int(np.prod(values)) <= 1:
        raise TreeLevelCorrectionError(
            "tree-level normalization requires at least one nonzero momentum"
        )
    return values[0], values[-1]


def tree_level_delta(
    flow_times,
    *,
    observable: str,
    volume: str,
    gauge_action: str,
    exponent_collapse_tolerance: float = 1e-11,
    flow_action: str = "wilson",
):
    """Return the declared-flow tree-level correction ``C(t,L)-1``.

    ``flow_times`` are expressed in lattice units ``t/a**2``. ``observable``
    is ``p`` (plaquette), ``s`` (tree-level Symanzik), or ``c`` (clover), and
    ``gauge_action`` is ``w`` (Wilson) or ``s`` (tree-level Symanzik).
    Requests beyond ``sqrt(8t)/L_s=1/2`` reject. Spectral exponent merging is
    controlled by an explicit numerical tolerance and requested times are
    evaluated directly without interpolation.
    """
    if flow_action not in ("wilson", "symanzik", "zeuthen"):
        raise TreeLevelCorrectionError(f"unsupported flow action {flow_action!r}")
    if observable not in _ENERGY_KERNEL:
        raise TreeLevelCorrectionError(f"unsupported energy-density operator {observable!r}")
    if gauge_action not in _GAUGE_KERNEL:
        raise TreeLevelCorrectionError(f"unsupported gauge action {gauge_action!r}")
    times = np.asarray(flow_times, dtype=float)
    if (
        times.ndim != 1
        or times.size == 0
        or not np.all(np.isfinite(times))
        or np.any(times <= 0.0)
    ):
        raise TreeLevelCorrectionError("tree-level normalization requires positive finite flow times")
    if (
        not np.isfinite(exponent_collapse_tolerance)
        or exponent_collapse_tolerance <= 0.0
    ):
        raise TreeLevelCorrectionError(
            "exponent_collapse_tolerance must be positive and finite"
        )

    spatial_extent, temporal_extent = _geometry(volume)
    maximum_time = spatial_extent**2 / 32.0
    if float(times.max()) > maximum_time:
        raise TreeLevelCorrectionError(
            "tree-level normalization requires sqrt(8t)/N_s <= 1/2; "
            f"maximum flow time is {maximum_time:g}"
        )
    normalization = _tree_level_normalization(
        times,
        spatial_extent=spatial_extent,
        temporal_extent=temporal_extent,
        gauge_kernel=_GAUGE_KERNEL[gauge_action],
        energy_kernel=_ENERGY_KERNEL[observable],
        exponent_collapse_tolerance=float(exponent_collapse_tolerance),
        flow_action=flow_action,
    )
    if not np.all(np.isfinite(normalization)) or np.any(normalization <= 0.0):
        raise TreeLevelCorrectionError(
            "tree-level normalization produced a non-positive or non-finite factor"
        )
    return normalization - 1.0


def tree_level_correction(
    flow_times,
    *,
    flow_action: str,
    observable: str,
    volume: str,
    gauge_action: str,
    exponent_collapse_tolerance: float = 1e-11,
) -> CorrectionEstimate:
    """Return finite-lattice tree-level normalization and its source evidence."""
    return CorrectionEstimate(
        delta=tree_level_delta(
            flow_times,
            observable=observable,
            volume=volume,
            gauge_action=gauge_action,
            exponent_collapse_tolerance=exponent_collapse_tolerance,
            flow_action=flow_action,
        ),
        evidence=CorrectionEvidence(
            method=_METHOD,
            source=_SOURCE + ("; https://arxiv.org/abs/1508.05552, Eq. (1.5)" if flow_action == "zeuthen" else ""),
            volume=volume,
            flow_action=flow_action,
            gauge_action=gauge_action,
            energy_density_operator=observable,
            flow_time_units="t/a^2",
            interpolation_spacing=None,
            validity_domain="0 < sqrt(8t)/N_s <= 1/2",
            numerical_tolerance=float(exponent_collapse_tolerance),
            implementation_notes=(
                "rectangular-time periodic momentum sum",
                "direct requested-time spectral evaluation",
                "fixed-order per-time reduction without fast math",
            ),
        ),
    )


@lru_cache(maxsize=16)
def _rectangular_spectrum(extents, gauge_c1, energy_kernel, flow_action):
    # Component reflections stay exact when all four periods differ.
    half_grid = [np.arange(n // 2 + 1) for n in extents]
    reps = np.stack(np.meshgrid(*half_grid, indexing="ij"), axis=-1).reshape(-1, 4)[1:]
    weights = np.prod(np.where((reps == 0) | (2 * reps == extents), 1, 2), axis=1)
    coeff, rates = _spectral_terms(
        reps, weights, extents[0], extents[3],
        {"wilson": 0.0, "symanzik": -1/12, "zeuthen": "zeuthen"}[flow_action],
        gauge_c1, energy_kernel, extents=extents,
    )
    rates, coeff = _collapse_terms(rates, coeff)
    return coeff, rates


def tree_energy_coefficient(flow_times, extents, gauge_c1, flow_action, observable):
    """SU(3) A0 for X=t²<E>. Published Eq. (6.2) times 3/(16π²), including zero modes."""
    times = np.asarray(flow_times, dtype=float)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or np.any(times <= 0):
        raise ConfigurationError("one-loop normalization requires positive finite flow times")
    if flow_action not in ("wilson", "symanzik", "zeuthen") or observable not in _ENERGY_KERNEL:
        raise ConfigurationError("unsupported one-loop flow or energy kernel")
    if gauge_c1 >= 1/8 or not np.isfinite(gauge_c1):
        raise ConfigurationError("the supported coercive plaquette-rectangle family requires c1 < 1/8")
    volume = int(np.prod(extents))
    if volume <= 1:
        raise ConfigurationError("one-loop normalization requires nonzero lattice modes")
    if len(set(extents[:3])) == 1:
        coeff, rates = _tree_level_spectrum(extents[0], extents[3], gauge_c1,
                                            _ENERGY_KERNEL[observable], 1e-11, flow_action)
    else:
        coeff, rates = _rectangular_spectrum(tuple(extents), gauge_c1, _ENERGY_KERNEL[observable], flow_action)
    a0 = 4 * times**2 / volume * (2 + _evaluate_spectrum(coeff, rates, times))
    if not np.isfinite(a0).all() or np.any(a0 <= 0):
        raise ConfigurationError("one-loop normalization requires finite positive A0")
    return a0
