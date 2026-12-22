"""Fixed-flow-time interpolation curves, with compact independent legend keys."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from ..fitting.model_average import AveragedInterpolationFit
from ..stages.interpolation import Curve, InterpolationResult
from ..theory import PerturbativeError
from ..theory.perturbative import validate_coupling_range, validate_loops
from ..core.uncertainty import standard_deviations
from ._limits import _display_times
from ._selection import _time_bounds
from .plots import Plot
from .style import PlotStyle
from ._sampling import display_indices, validate_thinning
from .types import TimeRange

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..coupling import RunningCoupling


@dataclass(frozen=True, kw_only=True)
class InterpolatedBetaVsCoupling(Plot):
    """One figure; time colors, region dashes, and persistent channel markers.

    Input points and their fitted curve share the same flow-time color. Discrete
    input errors use bars; continuous interpolation uncertainty uses bands.
    Explicit flow_times overrides max_times. Filtering only changes display.
    """
    regions: Sequence[str] | None = None
    times: TimeRange | None = None
    flow_times: Sequence[float] | None = None
    max_times: int | None = 3
    flows: Sequence[str] | None = None
    observables: Sequence[str] | None = None
    coupling_range: tuple[float, float] | None = None
    thin: bool = True
    max_points: int = 18
    show_data: bool = True
    show_members: bool = False
    time_palette: str = "viridis"
    perturbative_loops: tuple[int, ...] = (1, 2, 3, 4)
    perturbative_range: tuple[float, float] | None = None
    source: InterpolationResult | None = None

    normalized: ClassVar[bool] = False
    default_xlabel: ClassVar[str] = r"$g_{\mathrm{GF}}^2$"
    default_ylabel: ClassVar[str] = r"$\beta_{\mathrm{GF}}(g_{\mathrm{GF}}^2)$"

    def __post_init__(self) -> None:
        validate_thinning(self.thin, self.max_points)
        for name in ('regions', 'times', 'flow_times', 'flows', 'observables',
                     'coupling_range', 'perturbative_loops', 'perturbative_range'):
            values = getattr(self, name)
            if values is not None:
                if isinstance(values, (str, bytes)):
                    raise PlottingError(f'{name} requires a sequence')
                object.__setattr__(self, name, tuple(values))
        _time_bounds(self.times)
        if self.max_times is not None and (isinstance(self.max_times, bool)
                or not isinstance(self.max_times, int) or self.max_times < 1):
            raise PlottingError('max_times must be a positive integer or None')
        if self.flow_times is not None and (not self.flow_times or not np.all(np.isfinite(self.flow_times))
                                           or len(set(self.flow_times)) != len(self.flow_times)):
            raise PlottingError('flow_times must contain distinct finite measured times')
        if len(set(self.perturbative_loops)) != len(self.perturbative_loops):
            raise PlottingError('perturbative_loops must not contain duplicates')
        try:
            for order in self.perturbative_loops:
                validate_loops(order, 4)
            for limits in (self.coupling_range, self.perturbative_range):
                if limits is not None:
                    validate_coupling_range(limits)
        except PerturbativeError as error:
            raise PlottingError(str(error)) from error

    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> Figure:
        result = self.source if self.source is not None else coupling.interpolation_result
        if result is None:
            raise PlottingError('call coupling.interpolate(...) successfully before plotting interpolations')
        return _render(coupling, result, self, style=style, legend=legend)


@dataclass(frozen=True, kw_only=True)
class InterpolatedOneLoopNormalizedBetaVsCoupling(InterpolatedBetaVsCoupling):
    normalized: ClassVar[bool] = True
    default_ylabel: ClassVar[str] = r"$\beta_{\mathrm{GF}}(g_{\mathrm{GF}}^2)/g_{\mathrm{GF}}^4$"


def _display_prediction(curve: Curve, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute the exact marginal band without expanding the upstream graph per pixel.

    These temporary parameter gvars are confined to rendering. Public result
    evaluation continues to use the originals, with every upstream dependency.
    The mixture's marginal variance is Eq. (D.35) evaluated pointwise.
    """
    members = curve.members if isinstance(curve,AveragedInterpolationFit) else (curve,)
    weights = curve.weights if isinstance(curve,AveragedInterpolationFit) else (1.,)
    means, variances = [], []
    for member in members:
        parameters = (gv.gvar_factory()(member.parameter_means,member.parameter_covariance)
                      if len(member.parameter_means) else np.array([]))
        values = member.bound.evaluate(x,parameters)
        means.append(np.asarray(gv.mean(values)))
        variances.append(standard_deviations([values])[0]**2)
    mean = sum(w*value for w,value in zip(weights,means))
    variance = sum(w*(v+(m-mean)**2) for w,m,v in zip(weights,means,variances))
    return mean,np.sqrt(variance)


def _render(
    coupling: RunningCoupling, result: InterpolationResult, plot: InterpolatedBetaVsCoupling,
    *, style: PlotStyle, legend: bool,
) -> Figure:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from ._display import PlotFigure
    from .processing import _add_legends, _escape

    if plot.time_palette not in mpl.colormaps:
        raise PlottingError(f'unknown time_palette: {plot.time_palette}')
    names = {region.selection.name for region in result.regions}
    if plot.regions is not None and set(plot.regions) - names:
        raise PlottingError(f'unknown or uncompleted interpolation regions: {sorted(set(plot.regions) - names)}')
    candidates = [(region.selection.name, channel, item)
                  for region in result.regions if plot.regions is None or region.selection.name in plot.regions
                  for channel in region.channels
                  if (plot.flows is None or channel.flow in plot.flows)
                  and (plot.observables is None or channel.observable in plot.observables)
                  for item in channel.fits]
    times = _display_times({item.flow_time for _, _, item in candidates}, window=plot.times,
                           flow_times=plot.flow_times, max_times=plot.max_times)
    selected = [(name, channel, item) for name, channel, item in candidates if item.flow_time in times]
    if not selected:
        raise PlottingError('no interpolation curves match the plot selection')
    encodings = coupling.plot_encodings.extended(result.source)
    all_times = sorted({item.flow_time for region in result.regions for channel in region.channels for item in channel.fits})
    palette = mpl.colormaps[plot.time_palette]
    patterns = ((), (6, 2), (2, 2), (6, 2, 1, 2))
    dashes = {region.name: (0, patterns[i] if i < len(patterns) else (6, 2) + (1, 2)*i)
              for i, region in enumerate(result.configuration.regions)}

    def time_color(time: float) -> tuple[float, float, float, float]:
        span = all_times[-1] - all_times[0]
        fraction = (time - all_times[0])/span if span else .5
        return tuple(palette(.08 + .78*fraction))

    with mpl.rc_context({'text.usetex': style.usetex, 'mathtext.default': 'regular'}), plt.ioff():
        figure = plt.figure(FigureClass=PlotFigure, figsize=style.panel_size, layout='constrained')
        try:
            axis = figure.add_subplot()
            shown_times: set[float] = set()
            shown_regions: set[str] = set()
            shown_channels: set[tuple[str, str]] = set()
            seen_inputs: set[tuple[str, str, float, object]] = set()
            for name, channel, item in selected:
                curve = item.curve
                low, high = curve.domain
                if plot.coupling_range is not None:
                    low, high = max(low, plot.coupling_range[0]), min(high, plot.coupling_range[1])
                if low >= high:
                    continue
                shown_times.add(item.flow_time)
                shown_regions.add(name)
                key = channel.flow, channel.observable
                shown_channels.add(key)
                color, marker = time_color(item.flow_time), encodings.channels[key]
                x = np.linspace(low, high, 200)
                mean, error = _display_prediction(curve,x)
                if plot.normalized:
                    mean,error = mean/x**2,error/x**2
                axis.fill_between(x, mean-error, mean+error, color=color, alpha=style.band_alpha, linewidth=0)
                line, = axis.plot(x, mean, color=color, linestyle=dashes[name],
                                  linewidth=style.line_width, zorder=3)
                line.set_gid(f'interpolation-{name}-{channel.flow}-{channel.observable}-t{item.flow_time:g}')
                members = curve.members if isinstance(curve, AveragedInterpolationFit) else (curve,)
                if plot.show_members and isinstance(curve, AveragedInterpolationFit):
                    for member in members:
                        member_mean, member_error = _display_prediction(member, x)
                        denominator = x*x if plot.normalized else 1.
                        axis.fill_between(x, (member_mean-member_error)/denominator, (member_mean+member_error)/denominator,
                                          color=color, alpha=style.band_alpha*.55, linewidth=0)
                        axis.plot(x, member_mean/denominator,
                                  color=color, linewidth=.7, linestyle=':', alpha=.55, zorder=2)
                if plot.show_data:
                    displayed = display_indices(np.asarray(gv.mean(members[0].coordinates)), thin=plot.thin, max_points=plot.max_points)
                    for index in displayed:
                        source, gx, by = channel.sources[index], members[0].coordinates[index], members[0].values[index]
                        identity = (*key, item.flow_time, source)
                        if identity in seen_inputs or not low <= gv.mean(gx) <= high:
                            continue
                        seen_inputs.add(identity)
                        y = by/gx**2 if plot.normalized else by
                        axis.errorbar([gv.mean(gx)], [gv.mean(y)], xerr=[gv.sdev(gx)], yerr=[gv.sdev(y)],
                                      fmt=marker, color=color, markerfacecolor=color,
                                      markersize=style.marker_size+1, capsize=2, elinewidth=.8, zorder=4)
            if not shown_times:
                raise PlottingError('coupling_range does not intersect any selected interpolation domain')
            xlim, ylim = axis.get_xlim(), axis.get_ylim()
            refs: list[Line2D] = []
            limits = plot.perturbative_range or (max(0., xlim[0]), xlim[1])
            from ._perturbative import known_loops, loop_label, loop_linestyle
            for loops in known_loops(result.theory, plot.perturbative_loops):
                x = np.linspace(*limits, 200)
                y = result.theory.over_g4(x, loops=loops) if plot.normalized else result.theory(x, loops=loops)
                line, = axis.plot(x, y, color='.2', linestyle=loop_linestyle(loops),
                                  linewidth=style.line_width*1.2, label=loop_label(loops), zorder=5)
                refs.append(line)
            axis.set_xlim(xlim)
            axis.set_ylim(ylim)
            axis.set_xlabel(plot.default_xlabel, fontsize=style.label_size)
            axis.set_ylabel(plot.default_ylabel, fontsize=style.label_size)
            style.decorate(axis)
            if legend:
                groups = [(r'$t/a^2$', [Line2D([], [], color=time_color(t)) for t in sorted(shown_times)],
                           [f'${t:g}$' for t in sorted(shown_times)])]
                if len(shown_regions) > 1:
                    ordered = [region.name for region in result.configuration.regions if region.name in shown_regions]
                    groups.append(('Region', [Line2D([], [], color='.25', linestyle=dashes[name]) for name in ordered],
                                   [_escape(name, usetex=style.usetex) for name in ordered]))
                keys = sorted(shown_channels)
                groups.append(('Flow / operator', [Line2D([], [], color='.25', marker=encodings.channels[key],
                                                         linestyle='none', markerfacecolor='white') for key in keys],
                               [_escape(f'{flow} / {obs}', usetex=style.usetex) for flow, obs in keys]))
                if refs:
                    groups.append(('GF perturbation theory', refs, [line.get_label() for line in refs]))
                _add_legends(figure, groups, style)
        except Exception:
            plt.close(figure)
            raise
    return figure
