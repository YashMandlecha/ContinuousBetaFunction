"""CTPlot-style Lambda integrands and correlated regional error budgets.

Only the final sqrt(8t0)*Lambda normalization is blinded. These plots contain
no such value, no cumulative Lambda curve, and no blinding seed or factor.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar
import gvar as gv
import numpy as np
from .plots import Plot
from .style import PlotStyle
from betafn._analysis_engine.core.errors import PlottingError
from ..core.uncertainty import standard_deviations
if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..coupling import RunningCoupling
    from ..lambda_parameter import LambdaResult

_COLORS=('#4477AA','#228833','#CC6677','#AA3377','#66CCEE')


@dataclass(frozen=True,kw_only=True)
class LambdaIntegrand(Plot):
    source: LambdaResult | None = None
    coupling_range: tuple[float,float] | None = None
    points: int = 401
    default_xlabel: ClassVar[str] = r'$u=g_{\mathrm{GF}}^2$'
    default_ylabel: ClassVar[str] = r'$I(u)=\frac{1}{2\beta(u)}+\frac{1}{2b_0u^2}-\frac{b_1}{2b_0^2u}$'

    def render(self,coupling: RunningCoupling,*,style: PlotStyle,legend: bool) -> Figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .continuum import _finish
        from .processing import _escape
        result=self.source or coupling.lambda_result
        if result is None:raise PlottingError('complete the Lambda stage first')
        lower,upper=self.coupling_range or (0.,result.reference_coupling)
        if not 0<=lower<upper<=result.reference_coupling or type(self.points) is not int or self.points<3:
            raise PlottingError('integrand range must lie inside [0,reference] and points >= 3')
        with mpl.rc_context({'text.usetex':style.usetex}),plt.ioff():
            fig=plt.figure(FigureClass=PlotFigure,figsize=style.panel_size,layout='constrained')
            ax=fig.add_subplot()
            for i,region in enumerate(result.regions):
                lo,hi=max(lower,region.lower),min(upper,region.upper)
                if lo>=hi:continue
                x=np.linspace(lo,hi,max(3,round(self.points*(hi-lo)/(upper-lower))))
                y=result.integrand(x);mean,(error,)=np.asarray(gv.mean(y)),standard_deviations([y])
                color=_COLORS[i%len(_COLORS)]
                ax.plot(x,mean,color=color,linewidth=style.line_width,label=_escape(region.name,usetex=style.usetex))
                ax.fill_between(x,mean-error,mean+error,color=color,alpha=style.band_alpha,linewidth=0)
            ax.axhline(0,color='.5',linewidth=.8,linestyle=':')
            ax.set_xlim(lower,upper)
            _finish(ax,self,style,legend)
            return fig


@dataclass(frozen=True,kw_only=True)
class LambdaErrorBudget(Plot):
    source: LambdaResult | None = None
    default_ylabel: ClassVar[str] = 'Variance contribution (percent)'
    default_xlabel: ClassVar[str] = 'Integration region'

    def render(self,coupling: RunningCoupling,*,style: PlotStyle,legend: bool) -> Figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .processing import _escape
        result=self.source or coupling.lambda_result
        if result is None:raise PlottingError('complete the Lambda stage first')
        variance=float(np.sum(result.regional_covariance))
        share=np.asarray(result.variance_allocations)*100/variance if variance>0 else np.zeros(len(result.regions))
        with mpl.rc_context({'text.usetex':style.usetex}),plt.ioff():
            fig=plt.figure(FigureClass=PlotFigure,figsize=style.panel_size,layout='constrained')
            ax=fig.add_subplot()
            ax.bar(np.arange(len(share)),share,color=[_COLORS[i%len(_COLORS)] for i in range(len(share))],alpha=.8)
            ax.axhline(0,color='.5',linewidth=.8)
            ax.set_xticks(np.arange(len(share)),[_escape(r.name,usetex=style.usetex) for r in result.regions])
            style.decorate(ax)
            ax.set_ylabel(self.default_ylabel,fontsize=style.label_size)
            ax.set_xlabel(self.default_xlabel,fontsize=style.label_size)
            return fig
