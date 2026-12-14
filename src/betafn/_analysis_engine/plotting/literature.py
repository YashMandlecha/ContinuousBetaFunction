"""Forward literature blind-range distributions with a blinded observation.

Public inputs and references are owned by strong_coupling.literature; no
normalization, blind secret or inferred factor is consumed here.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar
import numpy as np
from ..core.errors import PlottingError
from .plots import Plot
from .style import PlotStyle

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..coupling import RunningCoupling
    from ..strong_coupling.literature import LiteratureBlindCompatibility


@dataclass(frozen=True, kw_only=True)
class AlphaLiteratureBlindWindow(Plot):
    source: LiteratureBlindCompatibility
    default_xlabel: ClassVar[str] = r'Blinded $\alpha_s^{(5)}(M_Z)$'
    default_ylabel: ClassVar[str] = 'Forward sensitivity density'

    def __post_init__(self) -> None:
        from ..strong_coupling.literature import LiteratureBlindCompatibility
        if not isinstance(self.source, LiteratureBlindCompatibility):
            raise PlottingError('pass a LiteratureBlindCompatibility')

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> Figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .continuum import _finish
        result = self.source
        limits = [r.quantiles((.001, .999)) for r in result.predictions]
        low = min(lo for lo, _ in limits)
        high = max(hi for _, hi in limits)
        low = min(low, result.observed-result.observed_sd*2)
        high = max(high, result.observed+result.observed_sd*2)
        x = np.linspace(low, high, 1501)
        colors = ('#0077BB', '#EE7733', '#009988', '#CC3311')
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            fig = plt.figure(FigureClass=PlotFigure, figsize=style.panel_size, layout='constrained')
            axis = fig.add_subplot()
            for i, row in enumerate(result.predictions):
                color = colors[i % len(colors)]
                y = row.density(x)
                axis.plot(x, y, color=color, linewidth=style.line_width, label=row.reference.label)
                lo, hi = row.quantiles((.025, .975))
                axis.fill_between(x, 0, y, where=(x >= lo) & (x <= hi), color=color, alpha=style.band_alpha)
            axis.axvspan(result.observed-result.observed_sd, result.observed+result.observed_sd,
                         color='#CC6677', alpha=style.band_alpha, label=r'Observed $\pm1\sigma$')
            axis.axvline(result.observed, color='#CC6677', linestyle='--', linewidth=style.line_width,
                         label='Observed (blinded)')
            axis.set_ylim(bottom=0)
            _finish(axis, self, style, legend)
            return fig
