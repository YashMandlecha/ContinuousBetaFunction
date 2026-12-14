"""Local polynomial differentiation of correlated flow-time trajectories.

Sources. beta_GF = -t dg²/dt is the continuous-beta-function definition of Hasenfratz and
Witzel, Phys. Rev. D 101 (2020) 034514, https://doi.org/10.1103/PhysRevD.101.034514. The centred
finite-difference weights on a nonuniform grid are obtained by solving the local Vandermonde
system for the first derivative, equivalent to Fornberg's recursion, Math. Comp. 51 (1988)
699–706, https://doi.org/10.2307/2008770. The odd centred stencil and the refusal to bridge
missing points are toolkit choices (invariant 3).

With ``degree`` below ``stencil_size - 1`` the weights are those of the least-squares polynomial of that degree
over the stencil (Savitzky and Golay, Anal. Chem. 36 (1964) 1627, https://doi.org/10.1021/ac60214a047; here on the
actual, possibly nonuniform, grid). Adopted 2026-11-01: on the 0.01 flow-time grid, neighbouring g^2 are so
strongly correlated that the 5-point interpolant amplifies relative covariance errors in Var(beta) by up to ~1e6;
41 points with degree 4 reduce that 60x on nf4 while moving beta by <= 7e-4 of its standard deviation
(analysis/nf4/one_loop_exact_2026-11-01/extended/derivative_candidates.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from collections.abc import Sequence

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from betafn._analysis_engine.core.uncertainty import standard_deviations


@lru_cache(maxsize=4096)
def _least_squares_projection(shape: tuple[int, int], data: bytes) -> np.ndarray | None:
    """Reuse the exact polynomial design across channels; no grid rounding.

    Bounded cache of numeric weights only (never correlated values). Rank and
    pseudoinverse use the same NumPy operations and thresholds as the uncached
    implementation. This is an implementation optimization, not a new method.
    """
    design = np.frombuffer(data, dtype=float).reshape(shape)
    if np.linalg.matrix_rank(design) < shape[1]:
        return None
    row = np.linalg.pinv(design)[1].copy()
    row.flags.writeable = False
    return row


@dataclass(frozen=True)
class DerivativePoint:
    flow_time: float
    value: gv.GVar
    support_times: tuple[float, ...]
    weights: tuple[float, ...]


@dataclass(frozen=True)
class DerivativeResult:
    points: tuple[DerivativePoint, ...]
    exclusions: tuple[tuple[float, str], ...]


@dataclass(frozen=True)
class FlowDerivative:
    """beta_GF=-t dg²/dt from an odd, centered stencil; five points by default.

    Weights are valid on nonuniform measured grids. Missing estimates invalidate
    their entire stencil; no interpolation, bridging, or one-sided fallback.
    """

    stencil_size: int = 5
    # None: the exact interpolating polynomial (degree stencil_size - 1). Otherwise a least-squares polynomial of
    # this degree over the stencil (Savitzky-Golay), 2 <= degree < stencil_size - 1.
    degree: int | None = None

    def __post_init__(self) -> None:
        if (isinstance(self.stencil_size, bool) or not isinstance(self.stencil_size, int)
                or self.stencil_size < 3 or self.stencil_size % 2 != 1):
            raise ConfigurationError("stencil_size must be an odd integer of at least three")
        if self.degree is not None and (isinstance(self.degree, bool) or not isinstance(self.degree, int)
                                        or not 2 <= self.degree < self.stencil_size - 1):
            raise ConfigurationError("degree must be None or an integer with 2 <= degree < stencil_size - 1")

    def __repr__(self) -> str:
        # Unchanged for the default, so existing configurations keep their identity.
        text = f"FlowDerivative(stencil_size={self.stencil_size!r}"
        return text + (f", degree={self.degree!r})" if self.degree is not None else ")")

    def apply(self, times: Sequence[float], coupling: Sequence[gv.GVar | None], *,
              flow_times: Sequence[float] | None = None) -> DerivativeResult:
        """Differentiate selected centers using the full original support grid."""
        grid = np.asarray(times, dtype=float)
        if (grid.ndim != 1 or len(grid) != len(coupling) or not np.all(np.isfinite(grid))
                or np.any(np.diff(grid) <= 0)):
            raise ConfigurationError("derivative requires matching estimates and a finite increasing time grid")
        half = self.stencil_size // 2
        points: list[DerivativePoint] = []
        exclusions: list[tuple[float, str]] = []
        selected = None if flow_times is None else frozenset(flow_times)
        for center, time in enumerate(grid):
            if selected is not None and time not in selected:
                continue
            if center < half or center + half >= len(grid):
                exclusions.append((float(time), "insufficient centered derivative support"))
                continue
            values = coupling[center - half:center + half + 1]
            if any(value is None for value in values):
                exclusions.append((float(time), "derivative stencil includes an unavailable coupling estimate"))
                continue
            support = grid[center - half:center + half + 1]
            offsets = support - time
            scale = float(np.max(np.abs(offsets)))
            if self.degree is None:
                system = np.vstack([(offsets / scale)**power for power in range(self.stencil_size)])
                target = np.zeros(self.stencil_size)
                target[1] = -time / scale
                try:
                    weights = np.linalg.solve(system, target)
                except np.linalg.LinAlgError:
                    exclusions.append((float(time), "singular derivative stencil"))
                    continue
            else:
                design = np.vstack([(offsets / scale)**power for power in range(self.degree + 1)]).T
                projection = _least_squares_projection(design.shape, design.tobytes())
                if projection is None:
                    exclusions.append((float(time), "singular derivative stencil"))
                    continue
                weights = -time / scale * projection
            if self.degree is None:
                value = sum(weight * estimate for weight, estimate in zip(weights, values))
            else:
                # One pass per output (AGENTS.md "Cost of correlated values"): wide stencils over lineage-heavy
                # values would be slow with object arithmetic.
                value = gv.gvar_function(np.asarray(values, dtype=object), float(weights @ gv.mean(values)), weights)
            points.append(DerivativePoint(float(time), value, tuple(float(t) for t in support),
                                          tuple(float(w) for w in weights)))
        # Finiteness is checked in one batched pass; per-point gv.sdev dominated run time.
        errors, = standard_deviations([[point.value for point in points]])
        finite: list[DerivativePoint] = []
        for point, error in zip(points, errors):
            if np.isfinite(gv.mean(point.value)) and np.isfinite(error):
                finite.append(point)
            else:
                exclusions.append((point.flow_time, "non-finite derivative estimate"))
        exclusions.sort(key=lambda item: item[0])
        return DerivativeResult(tuple(finite), tuple(exclusions))
