"""Matplotlib presentation of completed finite-ensemble processing results.

No processing, re-estimation, interpolation, or extrapolation is done here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from ..setup import EnsembleKey
from ..stages.process import ProcessingResult
from ..stages.chiral import ChiralResult, ChiralChannel
from ..stages.iv import InfiniteVolumeResult, InfiniteVolumeKey, display_mode
from ..stages.differentiation import FlowDerivative
from ..stages.tree_level import LatticeGeometry
from ..core.uncertainty import standard_deviations
from .types import NumericLabel, TimeRange

if TYPE_CHECKING:
    from .plots import _ProcessedPlot


@dataclass(frozen=True)
class _Series:
    key: EnsembleKey | InfiniteVolumeKey
    flow: str
    observable: str
    times: tuple[float, ...]
    x: tuple[object, ...]
    y: tuple[object, ...]
    dx: np.ndarray = field(compare=False)
    dy: np.ndarray = field(compare=False)
    variant: str = ""  # infinite volume with pooling: "pooled" or "unpooled"

    @property
    def measurement(self) -> tuple[str, str, Decimal]:
        return self.flow, self.observable, self.key.identity[2]


def _numeric_labels(values: Sequence[NumericLabel] | None) -> frozenset[Decimal] | None:
    if values is None:
        return None
    try:
        parsed = frozenset(Decimal(str(value).replace("p", ".")) for value in values)
    except InvalidOperation as error:
        raise PlottingError("couplings and masses must be finite numeric labels") from error
    if any(not value.is_finite() for value in parsed):
        raise PlottingError("couplings and masses must be finite numeric labels")
    return parsed


def _time_bounds(times: TimeRange | None) -> tuple[float, float]:
    if times is None:
        return -np.inf, np.inf
    if len(times) != 2:
        raise PlottingError("times must contain a lower and upper bound")
    lower, upper = times
    if any(value is not None and not np.isfinite(value) for value in times):
        raise PlottingError("times must contain finite bounds or None")
    low = -np.inf if lower is None else float(lower)
    high = np.inf if upper is None else float(upper)
    if low > high:
        raise PlottingError("times lower bound must not exceed the upper bound")
    return low, high


def _select_series(
    result: ProcessingResult | ChiralResult | InfiniteVolumeResult,
    plot: _ProcessedPlot,
) -> tuple[_Series, ...]:
    low, high = _time_bounds(plot.times)
    bare_values = _numeric_labels(plot.couplings)
    mass_values = _numeric_labels(plot.masses)
    selected: list[tuple] = []
    rows = result.trajectories if isinstance(result, InfiniteVolumeResult) else result.ensembles
    pooled = isinstance(result, InfiniteVolumeResult) and result.pooling is not None and result.configuration.pooling is not None
    if plot.pooling is not None and not isinstance(result, InfiniteVolumeResult):
        raise PlottingError("pooling selects pooled/unpooled infinite-volume values; the source is not an infinite-volume result")
    mode = display_mode(result, plot.pooling) if isinstance(result, InfiniteVolumeResult) else "unpooled"
    variants = (("pooled", "unpooled") if mode == "both" else (mode,)) if pooled else ("",)
    for ensemble in sorted(rows, key=lambda item: item.key.identity):
        bare, volume, mass = ensemble.key.identity
        if bare_values is not None and bare not in bare_values:
            continue
        if mass_values is not None and mass not in mass_values:
            continue
        if plot.volumes is not None:
            if volume is None:
                raise PlottingError("an infinite-volume result has no finite-volume selection")
            cubic = LatticeGeometry.parse(volume).cubic_size
            if volume not in plot.volumes and not (cubic is not None and cubic in plot.volumes):
                continue
        for channel in sorted(ensemble.channels, key=lambda item: (item.flow, item.observable)):
            if plot.flows is not None and channel.flow not in plot.flows:
                continue
            if plot.observables is not None and channel.observable not in plot.observables:
                continue
            for variant in variants:
                _select_channel(result, plot, ensemble, channel, variant, low, high, selected)
    if not selected:
        raise PlottingError("No processed data match the plot selection; check coupling.report() and filters")
    # Batch each curve's correlated coordinates. A dataset-wide sparse design
    # duplicates every GVar derivative simultaneously (GBs for dense histories).
    # Curve-sized batches preserve identical variances with bounded temporaries.
    series: list[_Series] = []
    for key, channel, variant, times, x, y in selected:
        dx, dy = standard_deviations((x, y))
        if not all(np.all(np.isfinite(values)) for values in (gv.mean(x), gv.mean(y), dx, dy)):
            raise PlottingError(f"non-finite plotted estimates for {key}")
        series.append(_Series(key=key, flow=channel.flow, observable=channel.observable,
                              times=times, x=x, y=y, dx=dx, dy=dy, variant=variant))
    return tuple(series)


def _select_channel(result, plot: _ProcessedPlot, ensemble, channel, variant: str, low: float, high: float,
                    selected: list) -> None:
    grid = channel.flow_times
    g2 = channel.coupling
    unpooled = variant == "unpooled"
    if unpooled:
        # Each coupling's own volume-fit intercept, stored by the stage on the pooled values' compact
        # lineage; beta from the stage's own derivative. (The fits' intercepts carry the full upstream
        # ancestry: GBs and minutes to propagate for a figure.)
        if len(channel.unpooled_coupling) != len(grid):
            raise PlottingError("this infinite-volume result predates stored unpooled values; rerun the infinite-volume "
                                "stage, or plot with pooling='pooled'")
        g2 = channel.unpooled_coupling
    beta_values: tuple[object, ...] = ()
    if plot.needs_beta:
        if isinstance(channel, ChiralChannel) or plot.derivative is not None or unpooled:
            derivative = plot.derivative or (result.configuration.derivative if unpooled else FlowDerivative())
            support = getattr(channel, "support_times", ()) or grid
            by_time = dict(zip(grid, g2))
            derived = derivative.apply(support, tuple(by_time.get(time) for time in support),
                                       flow_times=tuple(time for time in support if low <= time <= high))
            grid = tuple(point.flow_time for point in derived.points)
            beta_values = tuple(point.value for point in derived.points)
            g2 = tuple(by_time[time] for time in grid)
        else:
            beta_grid = getattr(channel, "beta_flow_times", grid)
            by_time = dict(zip(grid, g2))
            g2 = tuple(by_time[time] for time in beta_grid)
            grid, beta_values = beta_grid, channel.beta
    indices = tuple(i for i, time in enumerate(grid) if low <= time <= high)
    if not indices:
        return
    selected_times = tuple(grid[i] for i in indices)
    coupling = tuple(g2[i] for i in indices)
    beta = tuple(beta_values[i] for i in indices) if plot.needs_beta else ()
    x, y = plot.coordinates(selected_times, coupling, beta)
    selected.append((ensemble.key, channel, variant, selected_times, x, y))

