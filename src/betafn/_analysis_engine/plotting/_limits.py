"""Separate mass-extrapolation diagnostics for each bare coupling and geometry."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from ..fitting.polynomial import PolynomialCurve
from ..stages.chiral import ChiralResult
from ..stages.iv import InfiniteVolumeResult
from ..stages.differentiation import FlowDerivative
from ._derived import DiagnosticCurve, beta_curves, beta_curve_times
from ..stages.tree_level import LatticeGeometry
from ._selection import _numeric_labels, _time_bounds
from .collection import FigureCollection
from .plots import Plot
from .style import PlotStyle
from ._sampling import display_indices, validate_thinning
from .types import NumericLabel, TimeRange

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..coupling import RunningCoupling


@dataclass(frozen=True, kw_only=True)
class _LimitFitPlot(Plot):
    times: TimeRange | None = None
    flow_times: Sequence[float] | None = None
    max_times: int | None = 3
    couplings: Sequence[NumericLabel] | None = None
    volumes: Sequence[int | str] | None = None
    flows: Sequence[str] | None = None
    observables: Sequence[str] | None = None
    time_palette: str = "viridis"
    source: ChiralResult | InfiniteVolumeResult | None = None
    derivative: FlowDerivative | None = None

    thin: bool = True
    max_points: int = 18

    derived_beta: ClassVar[bool] = False
    coordinate_power: ClassVar[int] = 1
    default_xlabel: ClassVar[str] = r"$am$"
    default_ylabel: ClassVar[str]

    def __post_init__(self) -> None:
        validate_thinning(self.thin, self.max_points)
        for name in ("times", "flow_times", "couplings", "volumes", "flows", "observables"):
            values = getattr(self, name)
            if values is not None:
                if isinstance(values, (str, bytes)):
                    raise PlottingError(f"{name} must be a sequence, not a string")
                object.__setattr__(self, name, tuple(values))
        if self.derivative is not None and not isinstance(self.derivative, FlowDerivative):
            raise PlottingError("derivative must be a FlowDerivative")
        _time_bounds(self.times)
        _numeric_labels(self.couplings)
        if self.max_times is not None and (
            isinstance(self.max_times, bool) or not isinstance(self.max_times, int) or self.max_times < 1
        ):
            raise PlottingError("max_times must be a positive integer or None")
        if self.flow_times is not None and (
            not self.flow_times or not np.all(np.isfinite(self.flow_times))
            or len(set(self.flow_times)) != len(self.flow_times)
        ):
            raise PlottingError("flow_times must contain distinct finite measured times")

    def result(self, coupling: RunningCoupling) -> ChiralResult | InfiniteVolumeResult:
        raise NotImplementedError

    def axis(self, result) -> tuple[int, str]:
        """Power of the fit coordinate on the horizontal axis, and its label."""
        return self.coordinate_power, self.default_xlabel

    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> FigureCollection:
        result = self.result(coupling)
        return _render_limit_plots(coupling, result, self, style=style, legend=legend)


def _display_times(
    available: set[float], *, window: TimeRange | None,
    flow_times: Sequence[float] | None, max_times: int | None,
) -> tuple[float, ...]:
    low, high = _time_bounds(window)
    times = np.asarray(sorted(time for time in available if low <= time <= high))
    if flow_times is not None:
        missing = set(flow_times) - set(times)
        if missing:
            raise PlottingError(f"requested flow times absent from a selected figure or outside its window: {sorted(missing)}")
        return tuple(sorted(flow_times))
    if max_times is None or len(times) <= max_times:
        return tuple(float(time) for time in times)
    targets = np.linspace(times[0], times[-1], max_times) if max_times > 1 else [(times[0] + times[-1]) / 2]
    return tuple(sorted({float(times[np.argmin(np.abs(times - target))]) for target in targets}))


def _render_limit_plots(
    coupling: RunningCoupling, result: ChiralResult | InfiniteVolumeResult, plot: _LimitFitPlot,
    *, style: PlotStyle, legend: bool,
) -> FigureCollection:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from ._display import PlotFigure
    from .processing import _add_legends, _escape, _volume_label

    if plot.time_palette not in mpl.colormaps:
        raise PlottingError(f"unknown time_palette: {plot.time_palette}")
    bare_selection = _numeric_labels(plot.couplings)
    coordinate_power, xlabel = plot.axis(result)
    encodings = coupling.plot_encodings.extended(result)
    rows = result.trajectories if isinstance(result, InfiniteVolumeResult) else result.ensembles
    derivative = plot.derivative or (result.configuration.derivative if isinstance(result, InfiniteVolumeResult) else FlowDerivative())
    available: dict[tuple[object, str, str], tuple[float, ...]] = {}
    for row in rows:
        for channel in row.channels:
            key = (row.key, channel.flow, channel.observable)
            if plot.derived_beta:
                available[key] = beta_curve_times(tuple(item.flow_time for item in channel.fits),
                                                 channel.support_times or channel.flow_times, derivative)
            else:
                available[key] = tuple(item.flow_time for item in channel.fits)
    all_times = sorted({time for entries in available.values() for time in entries})
    if not all_times:
        raise PlottingError("no supported extrapolation curves to plot; check fitted data and derivative support")
    # Color coordinates use the ENTIRE result, so filtering cannot recolor a time.
    minimum, maximum = all_times[0], all_times[-1]
    palette = mpl.colormaps[plot.time_palette]
    patterns: tuple[tuple[float, ...], ...] = ((), (6, 2), (2, 2), (6, 2, 1, 2))
    channel_styles = {
        key: (0, patterns[index] if index < len(patterns) else (6, 2) + (1, 2) * index)
        for index, key in enumerate(encodings.channels)
    }

    def time_color(time: float) -> tuple[float, float, float, float]:
        fraction = (time - minimum) / (maximum - minimum) if maximum > minimum else 0.5
        return tuple(palette(0.08 + 0.78 * fraction))

    figures: dict[str, Figure] = {}
    # Infinite-volume plots of a pooled result: 'pooled', 'unpooled' (each coupling's own fit) or 'both'.
    mode = plot.display_mode(result) if hasattr(plot, "display_mode") else "unpooled"
    pooled_hook = getattr(plot, "pooled_fits", None) if mode != "unpooled" else None
    pooled_cache: dict = {}
    with mpl.rc_context({"text.usetex": style.usetex, "mathtext.default": "regular"}), plt.ioff():
        try:
            for ensemble in rows:
                bare, volume, _ = ensemble.key.identity
                if bare_selection is not None and bare not in bare_selection:
                    continue
                if plot.volumes is not None and volume is not None:
                    cubic = LatticeGeometry.parse(volume).cubic_size
                    if volume not in plot.volumes and not (cubic is not None and cubic in plot.volumes):
                        continue
                channels = [channel for channel in ensemble.channels
                            if (plot.flows is None or channel.flow in plot.flows)
                            and (plot.observables is None or channel.observable in plot.observables)]
                if not channels:
                    continue
                candidate_times = {time for channel in channels
                                   for time in available[(ensemble.key, channel.flow, channel.observable)]}
                if not candidate_times:
                    continue
                times = _display_times(candidate_times, window=plot.times,
                                       flow_times=plot.flow_times, max_times=plot.max_times)
                selected: list[tuple[tuple[str, str], DiagnosticCurve]] = []
                pooled_selected: list[tuple[tuple[str, str], DiagnosticCurve]] = []
                for channel in channels:
                    curves = (beta_curves(tuple((item.flow_time, item.fit) for item in channel.fits),
                                          channel.support_times or channel.flow_times, derivative, flow_times=times)
                              if plot.derived_beta else
                              tuple(DiagnosticCurve(item.flow_time, item.fit) for item in channel.fits if item.flow_time in times))
                    selected.extend(((channel.flow, channel.observable), item) for item in curves)
                    if pooled_hook is not None:
                        grid = channel.support_times or channel.flow_times
                        needed = set(times)
                        if plot.derived_beta:
                            half = derivative.stencil_size // 2
                            for time in times:
                                if time in grid:
                                    i = grid.index(time)
                                    needed.update(grid[max(i - half, 0):i + half + 1])
                        pooled = pooled_hook(result, bare, channel, tuple(sorted(needed)), pooled_cache)
                        if pooled:
                            pooled_curves = (beta_curves(tuple(sorted(pooled.items())), grid, derivative, flow_times=times)
                                             if plot.derived_beta else
                                             tuple(DiagnosticCurve(t, pooled[t]) for t in times if t in pooled))
                            pooled_selected.extend(((channel.flow, channel.observable), item) for item in pooled_curves)
                if not selected:
                    continue
                figure = plt.figure(FigureClass=PlotFigure, figsize=style.panel_size, layout="constrained")
                name = f"beta-{format(bare.normalize(), 'f').replace('.', 'p')}" + (f"-{volume}" if volume is not None else "-infinite-volume")
                figures[name] = figure
                axis = figure.add_subplot()
                shown_channels = sorted({channel for channel, _ in selected})
                for channel, item in pooled_selected:
                    # The pooled fit (used downstream): band, line and filled intercept.
                    fit = item.fit
                    color = time_color(item.flow_time)
                    marker = encodings.channels[channel]
                    x = np.linspace(0.0, fit.domain[1]**coordinate_power, 160)
                    mean, error = _polynomial_band(fit, x**(1.0 / coordinate_power))
                    axis.fill_between(x, mean - error, mean + error, color=color,
                                      alpha=style.band_alpha, linewidth=0, zorder=1)
                    line, = axis.plot(x, mean, color=color, linewidth=style.line_width,
                                      linestyle=channel_styles[channel], zorder=2)
                    line.set_gid(f"pooled-{channel[0]}-{channel[1]}-t{item.flow_time:g}")
                    intercept = fit.evaluate(0.0)
                    axis.errorbar([0.0], [gv.mean(intercept)], yerr=[gv.sdev(intercept)],
                                  fmt=marker, color=color, markerfacecolor=color,
                                  markersize=style.marker_size + 1, capsize=2, elinewidth=1, zorder=5)
                for channel, item in selected:
                    fit = item.fit
                    color = time_color(item.flow_time)
                    marker = encodings.channels[channel]
                    x = np.linspace(0.0, fit.domain[1]**coordinate_power, 160)
                    mean, error = _polynomial_band(fit, x**(1.0 / coordinate_power))
                    own = not (pooled_selected and mode == "pooled")
                    if own and pooled_selected:
                        # Each coupling's own fit, drawn thin and without a band beside the pooled one.
                        line, = axis.plot(x, mean, color=color, linewidth=style.line_width*.6, alpha=.6,
                                          linestyle=(0, (1, 1.5)), zorder=2)
                        line.set_gid(f"fit-{channel[0]}-{channel[1]}-t{item.flow_time:g}")
                    elif own:
                        axis.fill_between(x, mean - error, mean + error, color=color,
                                          alpha=style.band_alpha, linewidth=0, zorder=1)
                        line, = axis.plot(x, mean, color=color, linewidth=style.line_width,
                                          linestyle=channel_styles[channel], zorder=2)
                        line.set_gid(f"fit-{channel[0]}-{channel[1]}-t{item.flow_time:g}")
                    coordinates = np.asarray(fit.coordinates)**coordinate_power
                    shown = display_indices(coordinates, thin=plot.thin, max_points=plot.max_points)
                    axis.errorbar(coordinates[shown], np.asarray(gv.mean(fit.values))[shown], yerr=np.asarray(gv.sdev(fit.values))[shown],
                                  fmt=marker, linestyle="none", color=color, markerfacecolor=color,
                                  markersize=style.marker_size + 1, capsize=2, elinewidth=1, zorder=4)
                    if not own:
                        continue  # data points only: the pooled fit replaces this coupling's own line
                    intercept = fit.evaluate(0.0)
                    # Unpooled intercept: open marker, nudged left of the pooled one when both are shown.
                    shift = -.02*fit.domain[1]**coordinate_power if pooled_selected else 0.
                    axis.errorbar([shift], [gv.mean(intercept)], yerr=[gv.sdev(intercept)],
                                  fmt=marker, color=color, markerfacecolor="none" if pooled_selected else color,
                                  markersize=style.marker_size + 1, capsize=2, elinewidth=1, zorder=4)
                axis.set_xlabel(xlabel, fontsize=style.label_size)
                axis.set_ylabel(plot.default_ylabel, fontsize=style.label_size)
                axis.set_title(rf"${coupling.theory.plot_labels.bare_symbol}={bare:g}$, {_volume_label(volume)}",
                               fontsize=style.label_size, color=encodings.bare_couplings[bare])
                style.decorate(axis)
                if legend:
                    shown_flows = {flow for flow, _ in shown_channels}
                    channel_title = f"{next(iter(shown_flows))} operator" if len(shown_flows) == 1 else "Flow / operator"
                    groups = [
                        (r"$t/a^2$",
                         [Line2D([], [], color=time_color(time), linewidth=style.line_width) for time in times],
                         [f"${time:g}$" for time in times]),
                        (_escape(channel_title, usetex=style.usetex),
                         [Line2D([], [], color="0.25", marker=encodings.channels[key], linestyle=channel_styles[key],
                                 markerfacecolor=".3", markersize=style.marker_size + 1) for key in shown_channels],
                         [_escape(observable if len(shown_flows) == 1 else f"{flow} / {observable}",
                                  usetex=style.usetex) for flow, observable in shown_channels]),
                    ]
                    if pooled_selected and mode == "both":
                        groups.append(("Fit", [Line2D([], [], color="0.25", linewidth=style.line_width, marker="o",
                                                      markerfacecolor=".25", markersize=style.marker_size + 1),
                                               Line2D([], [], color="0.25", linewidth=style.line_width*.6, alpha=.6,
                                                      linestyle=(0, (1, 1.5)), marker="o", markerfacecolor="none",
                                                      markersize=style.marker_size + 1)],
                                       ["pooled (used downstream)", "own volumes only"]))
                    _add_legends(figure, groups, style)
        except Exception:
            for figure in figures.values():
                plt.close(figure)
            raise
    if not figures:
        raise PlottingError("no extrapolation curves match the plot selection; check coupling.report() and filters")
    return FigureCollection(figures)


def _polynomial_band(fit: PolynomialCurve, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact pointwise band from the small coefficient covariance, for display only.

    Keep all coefficient cross terms; never construct a full upstream GVar per
    drawing point. The scientific curve and its ancestor dependencies stay intact.
    """
    from ..fitting.polynomial import model_design
    design = model_design(fit.model, x)
    covariance = np.asarray(gv.evalcov(fit.coefficients))
    mean = design @ np.asarray(gv.mean(fit.coefficients))
    variance = np.einsum('ij,jk,ik->i', design, covariance, design)
    # A negative value beyond roundoff is a scientific failure, not a band.
    tolerance = 64*np.finfo(float).eps*np.einsum('ij,jk,ik->i', np.abs(design), np.abs(covariance), np.abs(design))
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(variance)) or np.any(variance < -tolerance):
        raise PlottingError('non-finite or negative polynomial prediction variance')
    return mean, np.sqrt(np.maximum(variance, 0.))
