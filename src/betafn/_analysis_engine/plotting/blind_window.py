"""Blind-safe picture of the true alpha_s values compatible with a blinded result.

Draws only strong_coupling.BlindCompatibility, which is computed from blinded
inputs and the declared factor range; this module never sees a blind object.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from .plots import Plot
from .style import PlotStyle

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..coupling import RunningCoupling
    from ..strong_coupling.blind_window import BlindCompatibility


@dataclass(frozen=True, kw_only=True)
class AlphaBlindWindow(Plot):
    """True alpha_s(MZ) against the blinding factor f over the declared range.

    Line: alpha_s(Lambda_b/f). Shaded: the 25-75% and 5-95% ranges if f is
    uniform. Dashed: the blinded value (f = 1 reading). ``reference`` adds a
    caller-chosen line; it uses no blind information. ``distribution=True``
    shows the induced uniform-factor sensitivity density instead of f on the
    horizontal axis. Neither view is a posterior for the true alpha_s.
    """
    source: BlindCompatibility
    reference: float | None = None
    distribution: bool = False
    summaries: bool = True
    default_xlabel: ClassVar[str] = r'Blinding factor $f$ (declared range)'
    default_ylabel: ClassVar[str] = r'True $\alpha_s(M_Z)$ if the factor were $f$'

    def __post_init__(self) -> None:
        from ..strong_coupling.blind_window import BlindCompatibility
        if not isinstance(self.source, BlindCompatibility):
            raise PlottingError('pass a BlindCompatibility as source')
        if self.reference is not None and not np.isfinite(self.reference):
            raise PlottingError('reference must be finite')

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> Figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .continuum import _finish
        window = self.source
        q05, q25, q50, q75, q95 = window.quantiles((.05, .25, .5, .75, .95))
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            fig = plt.figure(FigureClass=PlotFigure, figsize=style.panel_size, layout='constrained')
            axis = fig.add_subplot()
            span = axis.axvspan if self.distribution else axis.axhspan
            span(q05, q95, color='#4477AA', alpha=.12, linewidth=0,
                 label=r'5--95\%' if style.usetex else '5-95%')
            span(q25, q75, color='#4477AA', alpha=.22, linewidth=0,
                 label=r'25--75\%' if style.usetex else '25-75%')
            if self.distribution:
                factors = np.linspace(window.factors[0], window.factors[-1], 501)
                axis.plot(window._alpha(-np.log(factors)), window.density(factors), color='#222222', linewidth=style.line_width)
            else:
                axis.plot(window.factors, window.alphas, color='#222222', linewidth=style.line_width)
            line = axis.axvline if self.distribution else axis.axhline
            if self.summaries:
                line(window.mean, color='#228833', linestyle='-.', linewidth=style.line_width*.8, label='Uniform-factor mean')
                line(window.mode, color='#AA3377', linestyle=':', linewidth=style.line_width*.8, label='Uniform-factor mode')
            line(window.blinded_alpha, color='#CC6677', linestyle='--', linewidth=style.line_width*.8,
                         label='Blinded value')
            if self.reference is not None:
                line(self.reference, color='.4', linestyle=':', linewidth=style.line_width*.8,
                             label='Reference (caller-chosen)')
            _finish(axis, self, style, legend)
            if self.distribution:
                axis.set_xlabel(r'$\alpha_s(M_Z)$ compatible with the blind')
                axis.set_ylabel('Uniform-factor sensitivity density')
            return fig
