"""Vector plots of joint averages, without allocating source/model-world GVars."""
from __future__ import annotations
from typing import TYPE_CHECKING
import gvar as gv
import numpy as np
from .collection import FigureCollection
from betafn._analysis_engine.core.errors import PlottingError
from .style import PlotStyle
from ._sampling import display_indices
from ..stages.joint_average import JointAverageResult
if TYPE_CHECKING:
    from .continuum import JointBetaVsCoupling


def render_average(plot: JointBetaVsCoupling, result: JointAverageResult, *,
                   style: PlotStyle, legend: bool) -> FigureCollection:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from ._display import PlotFigure
    from .continuum import _finish, _selected
    from .processing import _escape
    result = result.with_prediction_range(result.configuration.prediction_range)
    figures: dict[str, Figure] = {}
    with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
        for curve in result.curves:
            if not any(_selected(curve.region,curve.flow,op,plot) for op in curve.observables):
                continue
            operators = tuple(op for op in curve.observables if plot.observables is None or op in plot.observables)
            lo = max(m.window[0] for m in curve.members)
            hi = min(m.window[1] for m in curve.members)
            available = sorted(set(t for trajectory in result.source.trajectories
                if float(trajectory.key.identity[0]) in curve.bare_couplings
                for channel in trajectory.channels if channel.flow == curve.flow and channel.observable in operators
                for t in channel.beta_flow_times if lo <= t <= hi))
            if plot.flow_times is not None:
                if set(plot.flow_times)-set(available):
                    raise PlottingError('averaged finite-spacing plots require times inside every model window')
                times = plot.flow_times
            else:
                times = tuple(available[i] for i in np.unique(np.linspace(0,len(available)-1,
                         min(plot.max_times,len(available)),dtype=int))) if available else ()
            figure = plt.figure(FigureClass=PlotFigure,figsize=style.panel_size,layout='constrained')
            axis = figure.add_subplot()
            xgrid = np.linspace(*curve.domain,200)
            denominator = xgrid**2 if plot.normalized else np.ones_like(xgrid)
            if plot.show_continuum:
                mean, error = curve.moments(xgrid)
                lower,upper = ((mean-error,mean+error) if plot.mixture_probability is None else
                               curve.interval(xgrid,probability=plot.mixture_probability))
                label = 'Continuum average' if plot.mixture_probability is None else f'Continuum mean ({100*plot.mixture_probability:g}% interval)'
                axis.plot(xgrid,mean/denominator,color='.15',linestyle='--',label=label)
                axis.fill_between(xgrid,lower/denominator,upper/denominator,color='.15',alpha=style.band_alpha)
            for ti, time in enumerate(times):
                color = mpl.colormaps['viridis'](.15+.65*ti/max(1,len(times)-1))
                for oi, op in enumerate(operators):
                    mean,error = curve.moments(xgrid,inverse_time=1/time,observable=op)
                    lower,upper = ((mean-error,mean+error) if plot.mixture_probability is None else
                                   curve.interval(xgrid,probability=plot.mixture_probability,inverse_time=1/time,observable=op))
                    axis.plot(xgrid,mean/denominator,color=color,linestyle=('-', '--', ':', '-.')[oi%4],
                              label=rf'$t/a^2={time:g}$' if oi == 0 else '_nolegend_')
                    axis.fill_between(xgrid,lower/denominator,upper/denominator,color=color,alpha=style.band_alpha)
                    if plot.show_data:
                        points: list[tuple[gv.GVar, gv.GVar]] = []
                        for trajectory in result.source.trajectories:
                            if float(trajectory.key.identity[0]) not in curve.bare_couplings:
                                continue
                            for channel in trajectory.channels:
                                if (channel.flow,channel.observable) != (curve.flow,op):
                                    continue
                                if time in channel.flow_times and time in channel.beta_flow_times:
                                    x = channel.coupling[channel.flow_times.index(time)]
                                    y = channel.beta[channel.beta_flow_times.index(time)]
                                    points.append((x,y/x**2 if plot.normalized else y))
                        if points:
                            x,y = zip(*points)
                            shown = display_indices(np.asarray(gv.mean(x)), thin=plot.thin, max_points=plot.max_points)
                            axis.errorbar(np.asarray(gv.mean(x))[shown],np.asarray(gv.mean(y))[shown],
                                xerr=np.asarray(gv.sdev(x))[shown],yerr=np.asarray(gv.sdev(y))[shown],
                                color=color,mfc=color,fmt=('o','s','^','D')[oi%4],markersize=style.marker_size,capsize=2)
            if len(operators)>1 and times:
                for oi, op in enumerate(operators):
                    axis.plot([],[],color='.4',linestyle=('-', '--', ':', '-.')[oi%4],marker=('o','s','^','D')[oi%4],label=op)
            limits = axis.get_xlim(),axis.get_ylim()
            from ._perturbative import known_loops, loop_label, loop_linestyle
            for loop in known_loops(result.theory, plot.perturbative_loops):
                x = np.linspace(*(plot.perturbative_range or (max(0.,limits[0][0]),limits[0][1])),200)
                y = result.theory.over_g4(x,loops=loop) if plot.normalized else result.theory(x,loops=loop)
                axis.plot(x,y,color='.4',linestyle=loop_linestyle(loop),label=loop_label(loop))
            axis.set_xlim(limits[0]); axis.set_ylim(limits[1])
            axis.set_title(_escape(f'{curve.region} / {curve.flow} / {curve.observable}',usetex=style.usetex),fontsize=style.label_size)
            _finish(axis,plot,style,legend)
            figures[f'{curve.region}-{curve.flow}-{curve.observable}'] = figure
    if not figures:
        raise PlottingError('no selected joint averages')
    return FigureCollection(figures)
