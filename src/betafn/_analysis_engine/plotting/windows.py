"""Scaling-window evidence using the toolkit's CTPlot-derived figure style."""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar
import numpy as np
from betafn._analysis_engine.core.errors import PlottingError
from ..stages.windows import ScalingWindowResult
from .plots import Plot
from .style import PlotStyle
from .collection import FigureCollection

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..coupling import RunningCoupling


@dataclass(frozen=True, kw_only=True)
class ScalingWindowStability(Plot):
    """Pointwise worst contrasts/budgets, not independent significance scores."""
    source: ScalingWindowResult | None = None
    regions: tuple[str, ...] | None = None
    flows: tuple[str, ...] | None = None
    logarithmic: bool = True
    default_xlabel: ClassVar[str] = r'$[t_{\min}/a^2,t_{\max}/a^2]$'
    default_ylabel: ClassVar[str] = 'Shift / budget'

    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> FigureCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .continuum import _finish
        from .processing import _escape
        result = self.source or coupling.scaling_window_result
        if result is None:
            raise PlottingError('complete scan_scaling_windows first')
        figures: dict[str, Figure] = {}
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            for s in result.selections:
                if (self.regions is not None and s.region not in self.regions) or (self.flows is not None and s.flow not in self.flows):
                    continue
                if not s.candidates:
                    continue
                size = (style.panel_size[0]*(1.3 if legend else 1.), style.panel_size[1])
                figure = plt.figure(FigureClass=PlotFigure, figsize=size, layout='constrained')
                axis = figure.add_subplot()
                x = np.arange(len(s.candidates))
                for offset, kind, label, marker, color in (
                    (-.1, 'operator', 'Operators', 'o', '#0072B2'),
                    (.1, 'order', 'Quadratic minus linear', 's', '#D55E00')):
                    y = np.array([max((max(d.ratios) for d in e.contrasts if d.kind == kind),
                                      default=np.nan) for e in s.candidates])
                    valid = np.isfinite(y) & ((y > 0) if self.logarithmic else True)
                    axis.plot(x[valid]+offset, y[valid], marker, color=color,
                              markersize=style.marker_size, label=label)
                axis.axhline(1., color='.3', linestyle='--', linewidth=style.line_width)
                for i, e in enumerate(s.candidates):
                    if e.window in s.selected_windows:
                        axis.axvspan(i-.45, i+.45, color='#009E73', alpha=style.band_alpha, linewidth=0)
                axis.set_xticks(x, [f'[{e.window[0]:g}, {e.window[1]:g}]' for e in s.candidates], rotation=35)
                if self.logarithmic:
                    axis.set_yscale('log')
                title = f'{s.region} / {s.flow}\n'+('Supported windows shaded' if s.neighborhoods else 'No supported window')
                axis.set_title(_escape(title, usetex=style.usetex), fontsize=style.label_size)
                _finish(axis, self, style, legend)
                figures[f'{s.region}-{s.flow}'] = figure
        if not figures:
            raise PlottingError('no selected scaling-window candidates to plot; inspect the result report')
        return FigureCollection(figures)
