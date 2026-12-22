"""Explicit-scheme massless beta functions in the common u=g² convention.

Artz et al., arXiv:1905.00882v2, Eqs. (74), (75), (90), with the general
MSbar coefficient from Larin and Vermaseren, hep-ph/9302208, Eq. (9).
The convention is beta_GF(g²) = -t d(g²)/dt = (mu/2) d(g²)/dmu.
The SU(3) MSbar option uses Herzog et al., arXiv:1701.01404, through
five loops, supplied by qcdevol.BETA_MSB with explicit alpha-to-g² conversion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.special import zeta


class PerturbativeError(ValueError):
    """Invalid perturbative theory, coordinates, or integration."""


class PerturbativeScheme(str, Enum):
    GradientFlow = 'gradient-flow, massless, infinite-volume'
    MSbar = 'MSbar'


def validate_loops(loops: int, maximum: int = 3) -> None:
    if isinstance(loops, np.integer):
        loops = int(loops)
    if isinstance(loops, bool) or not isinstance(loops, int) or not 1 <= loops <= maximum:
        raise PerturbativeError(f"loops must be an integer from 1 through {maximum} for this scheme")


def validate_coupling_range(bounds: tuple[float, float]) -> None:
    if len(bounds) != 2 or not np.all(np.isfinite(bounds)) or not 0 <= bounds[0] < bounds[1]:
        raise PerturbativeError("coupling range requires finite 0 <= lower < upper bounds")


def validate_reference(reference: tuple[float, float]) -> None:
    if len(reference) != 2 or not np.all(np.isfinite(reference)) or min(reference) <= 0:
        raise PerturbativeError("reference must be a positive finite (flow time, g²) pair")


@dataclass(frozen=True)
class PerturbativeTrajectory:
    """Integrated mean reference, stopped at the declared coupling bounds.

    Coordinates include requested times, the anchor if inside the time window,
    and any boundary crossing inside that window. No anchor uncertainty or
    perturbative truncation uncertainty is implied.
    """

    flow_times: tuple[float, ...]
    coupling: tuple[float, ...]
    reached_coupling_bound: bool


@dataclass(frozen=True)
class _CouplingBoundary:
    bound: float
    upper: bool
    terminal: ClassVar[bool] = True
    direction: ClassVar[float] = -1.0

    def __call__(self, log_time: float, state: NDArray[np.float64]) -> float:
        return float(self.bound - state[0] if self.upper else state[0] - self.bound)


@dataclass(frozen=True)
class PerturbativeBetaFunction:
    """Explicit-scheme beta function for nf massless fundamental fermions.

    ``coefficients[n]`` multiplies ``-(g²)**(n+2)``. These coefficients
    include powers of 16*pi². Both schemes use u=g² and d u/d log(mu²).
    GF supports three loops and general SU(Nc); MSbar supports five loops
    for SU(3). GF is the backward-compatible default. Its three-loop
    matching retains the published rounded constants of Eq. (75). For SU(3)
    at tabulated nf, loops=4 adds b3^GF from theory.four_loop_gf (kept out of
    ``coefficients``; see ``four_loop_coefficient``).
    """

    nf: int
    nc: int = 3
    scheme: PerturbativeScheme = PerturbativeScheme.GradientFlow
    coefficients: tuple[float, ...] = field(init=False)
    source: str = field(init=False)

    def __post_init__(self) -> None:
        if isinstance(self.nf, bool) or not isinstance(self.nf, int) or self.nf < 0:
            raise PerturbativeError("nf must be a non-negative integer")
        if isinstance(self.nc, bool) or not isinstance(self.nc, int) or self.nc < 2:
            raise PerturbativeError("nc must be an integer of at least two")
        try:scheme=PerturbativeScheme(self.scheme)
        except ValueError as error:raise PerturbativeError('declare GradientFlow or MSbar scheme') from error
        object.__setattr__(self,'scheme',scheme)
        if scheme is PerturbativeScheme.MSbar:
            if self.nc!=3 or self.nf>6:
                raise PerturbativeError('five-loop MSbar backend supports SU(3), nf=0..6')
            import qcdevol
            coefficients=qcdevol.BETA_MSB(self.nf)/(4*np.pi)**np.arange(1,6)
            object.__setattr__(self,'coefficients',tuple(float(x) for x in coefficients))
            object.__setattr__(self,'source','https://arxiv.org/abs/1701.01404')
            return
        object.__setattr__(self,'source','https://arxiv.org/abs/1905.00882v2')
        ca, cf, tf = self.nc, (self.nc**2 - 1) / (2 * self.nc), self.nf / 2
        b0 = (11 * ca - 4 * tf) / 3
        b1 = 34 * ca**2 / 3 - (4 * cf + 20 * ca / 3) * tf
        b2_ms = (2857 * ca**3 / 54
                 + (2 * cf**2 - 205 * cf * ca / 9 - 1415 * ca**2 / 27) * tf
                 + (44 * cf / 9 + 158 * ca / 27) * tf**2)
        e10 = (52 / 9 + 22 * np.log(2) / 3 - 3 * np.log(3)) * ca - 8 * tf / 9
        e20 = (27.9786 * ca**2 - 31.5652 * tf * ca
               + (16 * zeta(3) - 43 / 3) * tf * cf
               + (8 * np.pi**2 / 27 - 80 / 81) * tf**2)
        # All log(2*rho)+gamma_E terms cancel in Eq. (90).
        b2_gf = b2_ms - e10 * b1 + (e20 - e10**2) * b0
        scale = 16 * np.pi**2
        object.__setattr__(self, "coefficients", (b0 / scale, b1 / scale**2, float(b2_gf) / scale**3))

    @property
    def four_loop_coefficient(self) -> float | None:
        """b3^GF/(16 pi²)^4 for SU(3) at tabulated nf (theory.four_loop_gf), else None.

        Deliberately not part of ``coefficients``: that tuple keeps its
        established three-loop GF length, so every existing consumer and
        stored fit is unchanged. Request loops=4 or use ``series(4)``.
        """
        if self.scheme is not PerturbativeScheme.GradientFlow:
            return None
        from . import four_loop_gf
        return four_loop_gf.coefficient(self.nf, self.nc) if four_loop_gf.available(self.nf, self.nc) else None

    @property
    def max_loops(self) -> int:
        return len(self.coefficients) + (self.four_loop_coefficient is not None)

    def series(self, loops: int) -> tuple[float, ...]:
        """The first ``loops`` coefficients, including the four-loop GF term when requested."""
        validate_loops(loops, self.max_loops)
        if loops <= len(self.coefficients):
            return tuple(self.coefficients[:loops])
        return (*self.coefficients, float(self.four_loop_coefficient))

    def require_gradient_flow(self) -> None:
        if self.scheme is not PerturbativeScheme.GradientFlow:
            raise PerturbativeError('gradient-flow analysis requires GradientFlow coefficients, not MSbar')

    @property
    def alpha_coefficients(self) -> tuple[float, ...]:
        """MSbar coefficients for alpha=g²/(4*pi), with explicit scheme gate."""
        if self.scheme is not PerturbativeScheme.MSbar:
            raise PerturbativeError('alpha_s running requires explicitly selected MSbar theory')
        return tuple(c*(4*np.pi)**(i+1) for i,c in enumerate(self.coefficients))

    def over_g4(self, g2: ArrayLike, loops: int = 3) -> float | NDArray[np.float64]:
        """Evaluate beta/g⁴ in the selected scheme, finite also at g²=0."""
        series = self.series(loops)
        values = np.asarray(g2, dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise PerturbativeError("g² must be finite and non-negative")
        with np.errstate(over="ignore", invalid="ignore"):
            answer = -np.polynomial.polynomial.polyval(values, series)
        if not np.all(np.isfinite(answer)):
            raise PerturbativeError("non-finite perturbative values; reduce the coupling range")
        return float(answer) if answer.ndim == 0 else answer

    def __call__(self, g2: ArrayLike, loops: int = 3) -> float | NDArray[np.float64]:
        """Evaluate d(g²)/dlog(mu²) in the selected scheme and loop order."""
        values = np.asarray(g2, dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            answer = np.asarray(self.over_g4(values, loops)) * values**2
        if not np.all(np.isfinite(answer)):
            raise PerturbativeError("non-finite perturbative values; reduce the coupling range")
        return float(answer) if answer.ndim == 0 else answer

    def integrate(
        self, flow_times: ArrayLike, *, reference: tuple[float, float],
        coupling_range: tuple[float, float], loops: int = 3,
    ) -> PerturbativeTrajectory:
        """Solve d(g²)/d(log t) = -beta_GF from an explicit (t0, g²0).

        Integration runs in both directions as needed and stops at the supplied
        coupling bounds, before a possible pole. Solver failure raises.
        """
        validate_loops(loops,self.max_loops)
        validate_reference(reference)
        validate_coupling_range(coupling_range)
        times = np.asarray(flow_times, dtype=float)
        if (times.ndim != 1 or not times.size or not np.all(np.isfinite(times))
                or np.any(times <= 0) or np.any(np.diff(times) <= 0)):
            raise PerturbativeError("flow times must be a nonempty, positive, finite, strictly increasing grid")
        t0, g20 = reference
        lower, upper = coupling_range
        if not lower <= g20 <= upper:
            raise PerturbativeError("reference g² must lie inside the coupling range")
        if self(g20, loops=loops) == 0:
            grid = sorted({float(time) for time in times} | ({float(t0)} if times[0] <= t0 <= times[-1] else set()))
            return PerturbativeTrajectory(tuple(grid), (float(g20),) * len(grid), False)
        log_times = np.log(times) - np.log(t0)
        points: dict[float, float] = {}
        if times[0] <= t0 <= times[-1]:
            points[float(t0)] = float(g20)
        reached_bound = False

        def derivative(log_time: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
            # Bounded continuation only for solver trial steps outside the
            # domain. Events terminate the returned solution at the boundary.
            value = float(np.clip(state[0], lower, upper))
            return np.array([-float(self(value, loops=loops))])

        for forward in (False, True):
            indices = np.flatnonzero(log_times > 0 if forward else log_times < 0)
            if not len(indices):
                continue
            endpoint = float(log_times[indices[-1] if forward else indices[0]])
            solution = solve_ivp(
                derivative, (0., endpoint), [g20], method="DOP853", dense_output=True,
                events=(_CouplingBoundary(lower, False), _CouplingBoundary(upper, True)),
                rtol=1e-10, atol=1e-12,
            )
            if not solution.success:
                raise PerturbativeError(f"perturbative integration failed: {solution.message}")
            stop = solution.t[-1]
            included = indices[log_times[indices] <= stop] if forward else indices[log_times[indices] >= stop]
            if len(included):
                values = solution.sol(log_times[included])[0]
                points.update((float(times[i]), float(value)) for i, value in zip(included, values))
            if solution.status == 1:
                reached_bound = True
                boundary_time = float(t0) if stop == 0 else float(np.exp(np.log(t0) + stop))
                if times[0] <= boundary_time <= times[-1]:
                    bound = lower if len(solution.t_events[0]) else upper
                    points[boundary_time] = bound
        ordered = sorted(points.items())
        if any(not np.isfinite(value) or value < lower - 1e-9 or value > upper + 1e-9
               for _, value in ordered):
            raise PerturbativeError("integrated coupling left its declared range")
        return PerturbativeTrajectory(
            flow_times=tuple(time for time, _ in ordered),
            coupling=tuple(value for _, value in ordered), reached_coupling_bound=reached_bound,
        )
