"""Explicitly distinguish measured support and rational continuum continuation."""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING,ClassVar
import gvar as gv
import numpy as np
from .plots import Plot
from .style import PlotStyle
from betafn._analysis_engine.core.errors import PlottingError
from ..core.uncertainty import standard_deviations
if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..coupling import RunningCoupling
    from ..stages.continuum_scales import ContinuumScaleCurve,ContinuumReferenceScaleResult


@dataclass(frozen=True,kw_only=True)
class ContinuumContinuationVsCoupling(Plot):
    source: ContinuumScaleCurve
    reference_scales: ContinuumReferenceScaleResult | None = None
    comparison: ContinuumScaleCurve | None = None
    coupling_range: tuple[float,float] | None = None
    points: int = 401
    default_xlabel: ClassVar[str] = r'$g_{\mathrm{GF}}^2$'
    default_ylabel: ClassVar[str] = r'$\beta_{\mathrm{GF}}$'

    def render(self,coupling: RunningCoupling,*,style: PlotStyle,legend: bool) -> Figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .continuum import _finish
        domain=self.source.pole_free_domain
        if domain is None:
            raise PlottingError('continuation plot requires a rational pole-free domain')
        lower,upper=self.coupling_range or (self.source.domain[0],domain[1])
        if not domain[0]<=lower<upper<=domain[1] or type(self.points) is not int or self.points<3:
            raise PlottingError('plot range must lie inside the rational pole-free domain')
        with mpl.rc_context({'text.usetex':style.usetex}),plt.ioff():
            fig=plt.figure(FigureClass=PlotFigure,figsize=style.panel_size,layout='constrained')
            ax=fig.add_subplot()
            edge=self.source.domain[1]
            for lo,hi,label,color,dash in (
                (lower,min(edge,upper),'Measured support','#0072B2','-'),
                (max(lower,edge),upper,'Rational continuation','#CC6677','--'),
            ):
                if lo>=hi:continue
                x=np.linspace(lo,hi,max(3,round(self.points*(hi-lo)/(upper-lower))))
                values=self.source.evaluate(x,extrapolate=True)
                center,(error,)=np.asarray(gv.mean(values)),standard_deviations([values])
                ax.plot(x,center,color=color,linestyle=dash,linewidth=style.line_width,label=label)
                ax.fill_between(x,center-error,center+error,color=color,alpha=style.band_alpha,linewidth=0)
            if self.comparison is not None:
                lo=max(lower,self.comparison.domain[0]);hi=min(upper,self.comparison.domain[1])
                if lo<hi:
                    x=np.linspace(lo,hi,self.points)
                    ax.plot(x,gv.mean(self.comparison.evaluate(x)),color='.4',linestyle=':',
                            linewidth=style.line_width,label='Previous central curve')
            if lower<edge<upper:ax.axvline(edge,color='.6',linestyle=':',linewidth=1.)
            if self.reference_scales is not None:
                result=self.reference_scales
                if result.source is not self.source:
                    raise PlottingError('scale marker must come from this same curve object')
                center=float(gv.mean(result.w0_coupling));error=float(gv.sdev(result.w0_coupling))
                ax.axhline(-result.t0_coupling,color='.4',linestyle=':',linewidth=1.)
                ax.plot(center,-result.t0_coupling,marker='D',color='#228833',linestyle='none',label=r'$w_0$ crossing')
                ax.hlines(-result.t0_coupling,center-error,center+error,color='#228833',linewidth=2.)
            ax.set_xlim(lower,upper)
            _finish(ax,self,style,legend)
            return fig
