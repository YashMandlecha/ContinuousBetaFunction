"""Inside a joint model/window average: weights, members, extrapolation, residuals.

JointMemberWeights: the BMA weight of every (model, window) member, with chi²/E.
JointMemberContinua: every member's continuum curve against the average, and its
  deviation in units of the average's SD.
JointContinuumExtrapolation: the continuum limit at fixed g² from measured data
  only: each bare coupling at the flow time where its own g²(t) equals the target
  (no interpolation between ensembles, no shift along the fit), with the averaged
  surface and its band.
JointPriorConstraints: how far the data constrain each fixed-prior coordinate.
JointResiduals: per-point pulls of x and y at the member's fitted latent
  couplings, and each bare coupling's share of the fit loss.

Everything is drawn from means and member covariance matrices. Data SDs come
from the curve's cached source covariance (evaluated once per result, shared
with the continuum stages); only data outside every fit window need one batched
standard_deviations call, limited to the values bracketing each crossing.
No GVar arithmetic happens on plotting grids.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from ..core.uncertainty import standard_deviations
from ..fitting.covariance import UncorrelatedFit
from .collection import FigureCollection
from .plots import Plot
from .style import PlotStyle
from ._sampling import validate_thinning

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from ..coupling import RunningCoupling
    from ..stages.joint_average import JointAverageMember, JointAverageResult, JointAveragedCurve

_MARKERS = ('o', 's', '^', 'D')
_LINES = ('-', '--', ':', '-.')


def _result(plot: Plot, coupling: RunningCoupling | None) -> JointAverageResult:
    from ..stages.joint_average import JointAverageResult
    result = plot.source if plot.source is not None else getattr(coupling, 'joint_result', None)
    if not isinstance(result, JointAverageResult):
        raise PlottingError('pass a JointAverageResult (a model/window average) as source, or fit one first')
    return result


def _curves(plot: Plot, result: JointAverageResult) -> list[JointAveragedCurve]:
    curves = [c for c in result.curves if (plot.regions is None or c.region in plot.regions)
              and (plot.flows is None or c.flow in plot.flows)]
    if not curves:
        raise PlottingError('no selected joint averages')
    return curves


def _name(curve: JointAveragedCurve) -> str:
    return f'{curve.region}-{curve.flow}-{curve.observable}'


def _model_label(member: JointAverageMember) -> str:
    model = member.bound.model
    continuum = getattr(model.continuum, 'pole_scale', None)
    head = f'c={continuum:g}' if continuum is not None else f'model {member.model_index}'
    powers = getattr(model.artifacts, 'coupling_powers', None)
    return head + (f', cutoff deg {max(powers)}' if powers is not None else '')


def _window_label(window: tuple[float, float]) -> str:
    return f'[{window[0]:g}, {window[1]:g}]'


def _member_moments(member: JointAverageMember, x: np.ndarray, inverse_time: float = 0.,
                    observable: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mean and within-member SD from the stored covariance, in numpy."""
    mean, derivative = member.linearized_prediction(x, inverse_time, observable)
    derivative = np.asarray(derivative, dtype=float).reshape(len(np.ravel(x)), -1)
    variance = np.einsum('ij,jk,ik->i', derivative, member.prediction_covariance, derivative)
    return np.asarray(mean, dtype=float).ravel(), np.sqrt(np.maximum(variance, 0.))


def _mixture(curve: JointAveragedCurve, x: np.ndarray, inverse_time: float = 0.,
             observable: str | None = None) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    rows = [_member_moments(m, x, inverse_time, observable) for m in curve.members]
    weights = np.asarray(curve.weights)
    means = np.array([m for m, _ in rows])
    mean = weights@means
    variance = weights@(np.array([s for _, s in rows])**2 + (means - mean)**2)
    return mean, np.sqrt(variance), rows


def _top_members(curve: JointAveragedCurve) -> list[JointAverageMember]:
    """Largest-weight member of every window, in window order."""
    best: dict[tuple[float, float], tuple[float, JointAverageMember]] = {}
    for member, weight in zip(curve.members, curve.weights):
        if member.window not in best or weight > best[member.window][0]:
            best[member.window] = (weight, member)
    return [best[w][1] for w in sorted(best)]


def _labels(result: JointAverageResult, curve: JointAveragedCurve) -> dict[int, tuple[float, str, float]]:
    """(bare coupling, operator, t/a²) of every measured x and y value, by identity."""
    labels: dict[int, tuple[float, str, float]] = {}
    for trajectory in result.source.trajectories:
        bare = float(trajectory.key.identity[0])
        if bare not in curve.bare_couplings:
            continue
        for c in trajectory.channels:
            if c.flow == curve.flow and c.observable in curve.observables:
                for t, value in zip(c.flow_times, c.coupling):
                    labels[id(value)] = (bare, c.observable, t)
                for t, value in zip(c.beta_flow_times, c.beta):
                    labels[id(value)] = (bare, c.observable, t)
    return labels


def _source_sdevs(curve: JointAveragedCurve) -> dict[int, float]:
    """Marginal SDs of every fitted value, from the curve's cached source covariance.

    The fit already evaluates that covariance once per result (downstream
    continuum construction reuses it), so the figures add no GVar evaluation.
    """
    covariance = curve._storage.source_covariance(curve._sources)
    return {id(v): float(np.sqrt(max(c, 0.))) for v, c in zip(curve._sources, np.diag(covariance))}


@dataclass(frozen=True)
class _MemberPoints:
    """One member's fitted points in fit order, with its fitted latent x and prediction."""
    bare: np.ndarray
    observable: np.ndarray
    time: np.ndarray
    x: np.ndarray
    y: np.ndarray
    x_error: np.ndarray
    y_error: np.ndarray
    x_fit: np.ndarray
    y_fit: np.ndarray
    quadrature: np.ndarray

    @property
    def loss(self) -> np.ndarray:
        """Each point's term of the fit loss: quadrature-weighted x and y pulls squared."""
        return self.quadrature*(((self.x - self.x_fit)/self.x_error)**2 + ((self.y - self.y_fit)/self.y_error)**2)


def _member_points(member: JointAverageMember, labels: dict[int, tuple[float, str, float]],
                   sdevs: dict[int, float], coupling_errors: bool, policy: object,
                   measure: object | None) -> _MemberPoints:
    if not coupling_errors:
        raise PlottingError('residual plots need fits with coupling_errors=True (fitted latent couplings)')
    if not isinstance(policy, UncorrelatedFit):
        raise PlottingError('residual pulls are defined for the uncorrelated (diagonal) fit metric')
    k = member.bound.parameter_count
    means = np.asarray(member.evidence.means, dtype=float)
    n = len(member.sources)//2
    xs, ys = member.sources[:n], member.sources[n:]
    if any(id(v) not in labels for v in ys):
        raise PlottingError('member sources are not values of the joint result source')
    bare, observable, time = (np.array(c) for c in zip(*(labels[id(v)] for v in ys)))
    y = np.asarray(gv.mean(ys), dtype=float)
    y_error = np.array([sdevs[id(v)] for v in ys])
    x = np.asarray(gv.mean(xs), dtype=float)
    x_error = np.array([sdevs[id(v)] for v in xs])
    observables = observable if member.bound.observables else None
    parameters = means[:k]
    inverse = 1/time

    def f(u: np.ndarray) -> np.ndarray:
        return np.asarray(member.bound.evaluate(u, inverse, parameters, observables), dtype=float)

    # The diagonal (uncorrelated) metric separates the latent couplings: each
    # minimizes ((u-x)/sx)^2 + ((y-f(u))/sy)^2 on its own. Newton on that 1-d
    # objective with a numerical slope; converges in a few steps.
    x_fit = x.copy()
    for _ in range(50):
        h = 1e-6*np.maximum(1., np.abs(x_fit))
        value = f(x_fit)
        slope = (f(x_fit + h) - f(x_fit - h))/(2*h)
        curvature = (f(x_fit + h) - 2*value + f(x_fit - h))/(h*h)
        gradient = (x_fit - x)/x_error**2 - slope*(y - value)/y_error**2
        hessian = 1/x_error**2 + (slope**2 - curvature*(y - value))/y_error**2
        step = gradient/np.where(hessian > 0, hessian, 1/x_error**2)
        x_fit = x_fit - step
        if np.all(np.abs(step) <= 1e-13*np.maximum(1., np.abs(x_fit))):
            break
    y_fit = f(x_fit)
    # Continuous-time quadrature of the averaged fits (stages.joint_average):
    # one weight per flow time, shared by x and y, divided over the operators.
    if measure is None:
        quadrature = np.ones(n)
    else:
        times = np.unique(time)
        weights = dict(zip(times, measure.weights(times)))
        quadrature = np.array([weights[t] for t in time])/max(1, len(member.bound.observables))
    return _MemberPoints(bare, observable, time, x, y, x_error, y_error, x_fit, y_fit, quadrature)


def _finish(axis: Axes, style: PlotStyle, xlabel: str | None, ylabel: str | None) -> None:
    style.decorate(axis)
    if xlabel is not None:
        axis.set_xlabel(xlabel, fontsize=style.label_size)
    if ylabel is not None:
        axis.set_ylabel(ylabel, fontsize=style.label_size)


def _legend(axis: Axes, style: PlotStyle) -> None:
    axis.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=style.legend_size*.65, frameon=False)


@dataclass(frozen=True, kw_only=True)
class _JointMemberPlot(Plot):
    source: JointAverageResult | None = None
    regions: tuple[str, ...] | None = None
    flows: tuple[str, ...] | None = None


@dataclass(frozen=True, kw_only=True)
class JointMemberWeights(_JointMemberPlot):
    """Weight of every member: models down, windows across; cells show weight and chi²/E."""

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> FigureCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm
        from ._display import PlotFigure
        from .processing import _escape
        result = _result(self, coupling)
        figures: dict[str, Figure] = {}
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            for curve in _curves(self, result):
                models = sorted({m.model_index for m in curve.members})
                windows = sorted({m.window for m in curve.members})
                labels = {m.model_index: _model_label(m) for m in curve.members}
                weight = np.full((len(models), len(windows)), np.nan)
                ratio = np.full_like(weight, np.nan)
                for m, w in zip(curve.members, curve.weights):
                    i, j = models.index(m.model_index), windows.index(m.window)
                    weight[i, j] = w
                    ratio[i, j] = m.evidence.quality.normalized_statistic
                size = (style.panel_size[0]*(.55 + .2*len(windows)), style.panel_size[1]*(.5 + .1*len(models)))
                fig = plt.figure(FigureClass=PlotFigure, figsize=size, layout='constrained')
                axis = fig.add_subplot()
                floor = max(1e-4, float(np.nanmin(weight[weight > 0])) if np.any(weight > 0) else 1e-4)
                image = axis.imshow(np.clip(weight, floor, 1.), cmap='Greys', norm=LogNorm(floor, 1.), aspect='auto')
                for i in range(len(models)):
                    for j in range(len(windows)):
                        if np.isnan(weight[i, j]):
                            continue
                        dark = weight[i, j] > np.sqrt(floor)
                        # Plain numbers: no per-cell TeX run (one compile each is most of the render time).
                        axis.text(j, i, f'{weight[i, j]:.3f}\n{ratio[i, j]:.2f}', ha='center', va='center',
                                  fontsize=.45*style.tick_size, color='white' if dark else 'black', usetex=False)
                row = np.nansum(weight, axis=1)
                column = np.nansum(weight, axis=0)
                axis.set_yticks(range(len(models)), [_escape(f'{labels[m]} ({r:.2f})', usetex=style.usetex)
                                                     for m, r in zip(models, row)], fontsize=.55*style.tick_size)
                axis.set_xticks(range(len(windows)), [f'{_window_label(w)}\n({c:.2f})' for w, c in zip(windows, column)],
                                fontsize=.6*style.tick_size)
                axis.set_xlabel(r'Window $[t_{\min}/a^2,t_{\max}/a^2]$ (total weight)' if style.usetex
                                else 'Window [t_min/a^2, t_max/a^2] (total weight)', fontsize=.75*style.label_size)
                axis.set_title(_escape(f'{curve.region} / {curve.flow} / {curve.observable}: '
                                       f'{len(curve.members)} members, effective {1/np.sum(np.square(curve.weights)):.1f}; '
                                       'cells: weight, ', usetex=style.usetex)
                               + (r'$\chi^2/E$' if style.usetex else 'chi²/E'), fontsize=.65*style.label_size)
                if legend:
                    bar = fig.colorbar(image, ax=axis)
                    bar.set_label('Weight', fontsize=.7*style.label_size)
                figures[_name(curve)] = fig
        return FigureCollection(figures)


@dataclass(frozen=True, kw_only=True)
class JointMemberContinua(_JointMemberPlot):
    """Every member's continuum curve (line opacity follows weight) against the average band."""
    normalized: bool = True
    minimum_weight: float = 0.
    points: int = 200

    def __post_init__(self) -> None:
        if not 0 <= self.minimum_weight < 1 or type(self.points) is not int or self.points < 3:
            raise PlottingError('minimum_weight must lie in [0, 1) and points must be an integer >= 3')

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> FigureCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .processing import _escape
        result = _result(self, coupling)
        figures: dict[str, Figure] = {}
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            for curve in _curves(self, result):
                x = np.linspace(*curve.domain, self.points)
                scale = x**2 if self.normalized else np.ones_like(x)
                mean, error, rows = _mixture(curve, x)
                models = sorted({m.model_index for m in curve.members})
                windows = sorted({m.window for m in curve.members})
                cmap = mpl.colormaps['viridis']
                colors = {m: cmap(.05 + .85*i/max(1, len(models)-1)) for i, m in enumerate(models)}
                size = (style.panel_size[0]*(1.45 if legend else 1.), style.panel_size[1]*1.7)
                fig = plt.figure(FigureClass=PlotFigure, figsize=size, layout='constrained')
                top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(1.4, 1.))
                top.fill_between(x, (mean - error)/scale, (mean + error)/scale, color='.15', alpha=style.band_alpha*1.5,
                                 linewidth=0)
                top.plot(x, mean/scale, color='.15', linewidth=style.line_width*1.4, label='Average')
                largest = max(curve.weights)
                seen: set[int] = set()
                for member, weight, (m, sigma) in sorted(zip(curve.members, curve.weights, rows), key=lambda r: r[1]):
                    if weight < self.minimum_weight:
                        continue
                    alpha = .15 + .85*np.sqrt(weight/largest)
                    top.fill_between(x, (m-sigma)/scale, (m+sigma)/scale,
                                     color=colors[member.model_index], alpha=style.band_alpha*alpha, linewidth=0)
                    line = _LINES[windows.index(member.window) % len(_LINES)]
                    label = (_escape(_model_label(member).split(',')[0], usetex=style.usetex)
                             if member.model_index not in seen and member.bound.model.continuum is not None else None)
                    if label and any(_model_label(o).split(',')[0] == _model_label(member).split(',')[0]
                                     for o in curve.members if o.model_index in seen):
                        label = None
                    seen.add(member.model_index)
                    for axis, y in ((top, m/scale), (bottom, (m - mean)/error)):
                        axis.plot(x, y, color=colors[member.model_index], linestyle=line, alpha=alpha,
                                  linewidth=style.line_width*.8, label=label if axis is top else None)
                for j, window in enumerate(windows):
                    top.plot([], [], color='.4', linestyle=_LINES[j % len(_LINES)], label=_window_label(window))
                bottom.axhline(0., color='.5', linewidth=.8)
                for level in (-1., 1.):
                    bottom.axhline(level, color='.5', linewidth=.8, linestyle=':')
                ylabel = r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if self.normalized else r'$\beta_{\mathrm{GF}}$'
                _finish(top, style, None, ylabel)
                _finish(bottom, style, r'$g_{\mathrm{GF}}^2$', r'(member$-$average)/SD' if style.usetex
                        else '(member-average)/SD')
                top.set_title(_escape(f'{curve.region} / {curve.flow} / {curve.observable}; '
                                      'opacity follows weight', usetex=style.usetex), fontsize=.65*style.label_size)
                if legend:
                    _legend(top, style)
                figures[_name(curve)] = fig
        return FigureCollection(figures)


@dataclass(frozen=True)
class _FixedCoupling:
    """Each bare coupling's own crossing of one target g² in flow time."""
    observable: np.ndarray
    bare: np.ndarray
    inverse_time: np.ndarray    # a²/t* at the crossing
    beta: np.ndarray            # beta(t*) of that ensemble
    error: np.ndarray           # full: beta, g² and their correlation, through t*
    included: np.ndarray        # t* inside a displayed fit window, bracketed by two fitted samples


def _default_targets(result: JointAverageResult, curve: JointAveragedCurve, members: list[JointAverageMember],
                     count: int = 6) -> tuple[float, ...]:
    """Targets at measured data: the g² of evenly spaced bare couplings at the middle of the fit range."""
    low = min(m.window[0] for m in members)
    high = max(m.window[1] for m in members)
    middle = .5*(low + high)
    centres = []
    for trajectory in result.source.trajectories:
        if float(trajectory.key.identity[0]) not in curve.bare_couplings:
            continue
        for c in trajectory.channels:
            if c.flow == curve.flow and c.observable == curve.observables[0]:
                times = np.asarray(c.flow_times, float)
                g = np.array([float(gv.mean(v)) for v in c.coupling])
                if times.min() <= middle <= times.max():
                    centres.append(float(np.interp(middle, times, g)))
    lo, hi = curve.domain
    centres = sorted({float(np.round(c, 2)) for c in centres if lo <= c <= hi})
    if not centres:
        return tuple(float(np.round(g, 2)) for g in lo + (hi - lo)*np.array([.05, .2, .4, .6, .8, .95]))
    picks = sorted({int(round(i)) for i in np.linspace(0, len(centres) - 1, min(count, len(centres)))})
    return tuple(centres[i] for i in picks)


def _fixed_coupling(result: JointAverageResult, curve: JointAveragedCurve, targets: tuple[float, ...],
                    members: list[JointAverageMember], delta_t: tuple[float, float]) -> list[_FixedCoupling]:
    """Measured data at fixed g², without interpolating between ensembles or moving along the fit.

    At a fixed g² a bare coupling has data only where its own g²(t) passes through
    the target. Within that ensemble, between the two measured flow times that
    bracket the crossing (0.1 apart in t/a² in production), linear interpolation in
    t gives the crossing time t* and beta(t*):
        t* = t1 + (target - g1)(t2 - t1)/(g2 - g1),  beta* = b1 + (b2 - b1)(t* - t1)/(t2 - t1),
    evaluated in GVars, so the error includes the g² errors and every correlation.
    Each bare coupling and operator contributes at most one point, at its own
    a²/t*. 'Included' points use fit inputs only: the crossing lies inside a
    displayed fit window between two adjacent fitted flow times. Otherwise the
    adjacent measured times are used, within delta_t of the window edges.
    """
    low = min(m.window[0] for m in members)
    high = max(m.window[1] for m in members)
    fitted_ids = {id(v) for m in members for v in m.sources}
    found: list[tuple] = []
    for trajectory in result.source.trajectories:
        bare = float(trajectory.key.identity[0])
        if bare not in curve.bare_couplings:
            continue
        for c in trajectory.channels:
            if c.flow != curve.flow or c.observable not in curve.observables:
                continue
            gs, bs = dict(zip(c.flow_times, c.coupling)), dict(zip(c.beta_flow_times, c.beta))
            available = sorted(t for t in gs if t in bs and low - delta_t[0] <= t <= high + delta_t[1])
            fitted = [t for t in available if id(gs[t]) in fitted_ids and id(bs[t]) in fitted_ids]

            def crossing(times: list[float], target: float):
                g = [float(gv.mean(gs[t])) for t in times]
                for i in range(len(times) - 1):
                    if (g[i] - target)*(g[i+1] - target) <= 0 and g[i] != g[i+1]:
                        t1, t2 = times[i], times[i+1]
                        star = t1 + (target - gs[t1])*(t2 - t1)/(gs[t2] - gs[t1])
                        return star, bs[t1] + (bs[t2] - bs[t1])*(star - t1)/(t2 - t1)
                return None
            for target in targets:
                # Filled points use fit inputs only: adjacent fitted flow times bracketing the crossing.
                hit = crossing(fitted, target)
                included = hit is not None and low <= float(gv.mean(hit[0])) <= high
                if not included:
                    hit = crossing(available, target)
                if hit is not None:
                    found.append((target, c.observable, bare, 1/float(gv.mean(hit[0])), hit[1], included))
    errors = standard_deviations([[v for *_, v, _ in found]])[0] if found else np.empty(0)
    out = []
    for target in targets:
        rows = [(op, bare, inverse, float(gv.mean(v)), float(e), inc)
                for (t_, op, bare, inverse, v, inc), e in zip(found, errors) if t_ == target]
        out.append(_FixedCoupling(*(np.array(c) for c in zip(*rows))) if rows
                   else _FixedCoupling(*(np.empty(0) for _ in range(6))))
    return out


@dataclass(frozen=True, kw_only=True)
class JointContinuumExtrapolation(_JointMemberPlot):
    """The continuum extrapolation at fixed g², from measured data only.

    The joint fit fits every bare coupling's measured (g², beta) directly; the
    data have no common g² across ensembles. At each target g² every bare
    coupling contributes the one point where its own g²(t) passes through the
    target (flow-time interpolation between its two neighbouring measured
    times; no interpolation between ensembles, no shift along the fit), at its
    own a²/t*, with its full error. Marker: operator; colour: bare coupling;
    filled: crossing inside a displayed fit window, open: within delta_t outside.
    Lines: the averaged surface at that g² with its mixture SD band, and (dashed)
    the largest-weight member or, with members='windows', each window's. Black:
    the averaged continuum value with its SD.

    The band and continuum point are the model average (including prior risk and
    the spread over members); point errors are data-only. The surface at one g²
    is constrained by data at every g², so a panel is not an independent per-g²
    extrapolation. couplings=None places the targets at the g² of evenly spaced
    bare couplings at the middle of the fit range.
    """
    couplings: tuple[float, ...] | None = None
    members: str = 'top'
    delta_t: float | tuple[float, float] = 1.
    normalized: bool = True
    columns: int = 3

    def __post_init__(self) -> None:
        try:
            delta = np.asarray((self.delta_t, self.delta_t) if np.isscalar(self.delta_t)
                               else self.delta_t, dtype=float)
        except (TypeError, ValueError) as error:
            raise PlottingError("delta_t must be a nonnegative number or (left, right) pair") from error
        if delta.shape != (2,) or not np.all(np.isfinite(delta)) or min(delta) < 0:
            raise PlottingError("delta_t must be a nonnegative number or (left, right) pair")
        object.__setattr__(self, "delta_t", tuple(float(d) for d in delta))
        if self.members not in ('top', 'windows'):
            raise PlottingError("members must be 'top' or 'windows'")
        if self.couplings is not None and (not self.couplings or any(not np.isfinite(c) or c <= 0 for c in self.couplings)):
            raise PlottingError('couplings must be positive and finite')
        if type(self.columns) is not int or self.columns < 1:
            raise PlottingError('columns must be a positive integer')

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> FigureCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .processing import _escape
        result = _result(self, coupling)
        figures: dict[str, Figure] = {}
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            for curve in _curves(self, result):
                lo, hi = curve.domain
                lines = ([max(zip(curve.weights, curve.members), key=lambda r: r[0])[1]]
                         if self.members == 'top' else _top_members(curve))
                targets = _default_targets(result, curve, lines) if self.couplings is None else self.couplings
                if any(not lo <= g <= hi for g in targets):
                    raise PlottingError(f'target couplings must lie in the joint domain {curve.domain}')
                windows = sorted({m.window for m in lines})
                lower = min(w[0] for w in windows)
                points = _fixed_coupling(result, curve, targets, lines, self.delta_t)
                average, average_error, _ = _mixture(curve, np.asarray(targets, dtype=float))
                palette = {b: plt.get_cmap('tab20')(i % 20) for i, b in enumerate(sorted(curve.bare_couplings))}
                ncol = min(self.columns, len(targets)); nrow = -(-len(targets)//ncol)
                size = (style.panel_size[0]*.62*ncol + (2.4 if legend else 0.), style.panel_size[1]*.82*nrow)
                fig = plt.figure(FigureClass=PlotFigure, figsize=size, layout='constrained')
                axes = fig.subplots(nrow, ncol, squeeze=False).ravel()
                largest_inverse = max([1/(lower - self.delta_t[0]) if lower > self.delta_t[0] else 1/lower]
                                      + [float(np.max(c.inverse_time)) for c in points if len(c.inverse_time)])
                labelled: set[float] = set()
                for axis, target, mean0, error0, data in zip(axes, targets, average, average_error, points):
                    scale = target**2 if self.normalized else 1.
                    grid = np.linspace(0., largest_inverse, 120)
                    for oi, op in enumerate(curve.observables):
                        color = f'C{oi % 10}'
                        marker = _MARKERS[oi % len(_MARKERS)]
                        rows = [_mixture(curve, np.array([target]), x, op)[:2] for x in grid]
                        y = np.array([r[0][0] for r in rows]); error = np.array([r[1][0] for r in rows])
                        band = axis.fill_between(grid, (y-error)/scale, (y+error)/scale,
                                                 color=color, alpha=style.band_alpha, linewidth=0)
                        band.set_gid(f'extrapolation-band-{op}')
                        axis.plot(grid, y/scale, color=color, linewidth=style.line_width)
                        for li, member in enumerate(lines):
                            ym, _ = _member_moments(member, np.full(len(grid), target), grid, op)
                            axis.plot(grid, ym/scale, color=color, linestyle=_LINES[(li + 1) % len(_LINES)],
                                      linewidth=style.line_width*.8, alpha=.8)
                        if not len(data.observable):
                            continue
                        for i in np.flatnonzero(data.observable == op):
                            bare = float(data.bare[i]); inside = bool(data.included[i])
                            artist = axis.errorbar([data.inverse_time[i]], [data.beta[i]/scale], [data.error[i]/scale],
                                                   fmt=marker, color=palette[bare], mfc=palette[bare] if inside else 'none',
                                                   markersize=style.marker_size*1.2, linewidth=.9, capsize=2, zorder=4,
                                                   label=(f'$\\beta_b={bare:g}$' if style.usetex else f'bare {bare:g}')
                                                   if bare not in labelled else None)
                            artist.lines[0].set_gid(f"{'included' if inside else 'excluded'}-{op}-{bare:g}")
                            labelled.add(bare)
                    axis.errorbar([0.], [mean0/scale], [error0/scale], fmt='o', color='black',
                                  markersize=style.marker_size*1.3, capsize=3, zorder=5)
                    axis.set_xlim(-.01*largest_inverse, 1.03*largest_inverse)
                    axis.set_title(rf'$g^2_{{\mathrm{{GF}}}}={target:g}$' if style.usetex else f'g^2={target:g}',
                                   fontsize=.7*style.label_size)
                    _finish(axis, style, r'$a^2/t$', None)
                for axis in axes[len(targets):]:
                    axis.set_visible(False)
                for row in range(nrow):
                    axes[row*ncol].set_ylabel(r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if self.normalized
                                              else r'$\beta_{\mathrm{GF}}$', fontsize=style.label_size)
                if legend:
                    for oi, op in enumerate(curve.observables):
                        axes[0].plot([], [], _MARKERS[oi % len(_MARKERS)], color='.3', label=f'operator {op}')
                        axes[0].plot([], [], color=f'C{oi % 10}', label=f'{op}: average surface')
                    for li, member in enumerate(lines):
                        axes[0].plot([], [], color='.3', linestyle=_LINES[(li + 1) % len(_LINES)],
                                     label=_escape(f'{_model_label(member)}, {_window_label(member.window)}',
                                                   usetex=style.usetex))
                    axes[0].plot([], [], 'o', color='black', label='Averaged continuum')
                    axes[0].plot([], [], 'o', mfc='none', color='.3', label='Crossing outside the fit windows')
                    handles: dict[str, object] = {}
                    for axis in (axes[0], *axes[1:]):     # bare couplings appear in different panels
                        for handle, label in zip(*axis.get_legend_handles_labels()):
                            handles.setdefault(label, handle)
                    fig.legend(list(handles.values()), list(handles), loc='outside right upper',
                               fontsize=style.legend_size*.6, frameon=False)
                fig.suptitle(_escape(f'{curve.region} / {curve.flow} / {curve.observable}: each ensemble at the flow time '
                                     f'where its g² equals the target; windows {", ".join(_window_label(w) for w in windows)}',
                                     usetex=style.usetex), fontsize=.65*style.label_size)
                figures[_name(curve)] = fig
        return FigureCollection(figures)


@dataclass(frozen=True, kw_only=True)
class JointResiduals(_JointMemberPlot):
    """Pulls of the largest-weight member of every window, by bare coupling.

    Upper panels: y pulls (filled) and x pulls (open) at the fitted latent
    couplings, against bare coupling, spread by flow time. Lower: each bare
    coupling's share of the member's loss (quadrature-weighted pulls squared;
    they sum to the fit's own loss, shown in each title). Dashed: an equal
    share. Pulls use the marginal errors of the uncorrelated fit metric.
    """

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> FigureCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .processing import _escape
        result = _result(self, coupling)
        coupling_errors = result.configuration.fit.coupling_errors
        figures: dict[str, Figure] = {}
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            for curve in _curves(self, result):
                labels, sdevs = _labels(result, curve), _source_sdevs(curve)
                members = _top_members(curve)
                fitted = [_member_points(m, labels, sdevs, coupling_errors, result.configuration.covariance,
                                         getattr(result.configuration.model, 'measure', None)) for m in members]
                bares = sorted({b for f in fitted for b in f.bare})
                size = (style.panel_size[0]*1.8*(1.12 if legend else 1.), style.panel_size[1]*(.9 + .75*len(members)))
                fig = plt.figure(FigureClass=PlotFigure, figsize=size, layout='constrained')
                axes = fig.subplots(len(members) + 1, 1, sharex=True,
                                    height_ratios=(*([1.]*len(members)), .9), squeeze=False)[:, 0]
                position = {b: i for i, b in enumerate(bares)}
                width = .7
                for row, (member, f) in enumerate(zip(members, fitted)):
                    axis = axes[row]
                    y_pull = (f.y - f.y_fit)/f.y_error
                    x_pull = (f.x - f.x_fit)/f.x_error
                    span = (f.time - member.window[0])/max(1e-12, member.window[1] - member.window[0]) - .5
                    base = np.array([position[b] for b in f.bare]) + width*span
                    for oi, op in enumerate(curve.observables):
                        on = f.observable == op
                        axis.plot(base[on], y_pull[on], _MARKERS[oi % 4], color=f'C{oi}', markersize=style.marker_size*.7,
                                  label=f'{op}: y' if row == 0 else None)
                        axis.plot(base[on], x_pull[on], _MARKERS[oi % 4], mfc='none', color=f'C{oi}',
                                  markersize=style.marker_size*.7, alpha=.6, label=f'{op}: x' if row == 0 else None)
                    for level in (-2., 2.):
                        axis.axhline(level, color='.5', linewidth=.8, linestyle=':')
                    axis.axhline(0., color='.5', linewidth=.8)
                    q = member.evidence.quality
                    loss = float(np.sum(f.loss))
                    axis.set_title(_escape(f'{_model_label(member)}, window {_window_label(member.window)}: '
                                           f'loss {loss:.3g} (fit: {q.statistic:.3g}), ', usetex=style.usetex)
                                   + (r'$\chi^2/E$' if style.usetex else 'chi²/E') + f' {q.normalized_statistic:.2f}',
                                   fontsize=.55*style.label_size)
                    _finish(axis, style, None, 'Pull')
                    share = np.array([np.sum(f.loss[f.bare == b]) for b in bares])
                    offset = (row - (len(members) - 1)/2)*width/len(members)
                    axes[-1].bar(np.arange(len(bares)) + offset, share/max(loss, 1e-300), width=width/len(members),
                                 color=f'C{row + len(curve.observables)}', alpha=.8,
                                 label=_escape(_window_label(member.window), usetex=style.usetex))
                axes[-1].axhline(1/len(bares), color='.3', linestyle='--', linewidth=.8)
                axes[-1].set_xticks(range(len(bares)), [f'{b:g}' for b in bares], fontsize=.6*style.tick_size)
                _finish(axes[-1], style, r'Bare coupling $\beta$ (points spread by $t/a^2$)' if style.usetex
                        else 'Bare coupling (points spread by t/a^2)', 'Share of loss')
                if legend:
                    _legend(axes[0], style)
                    _legend(axes[-1], style)
                figures[_name(curve)] = fig
        return FigureCollection(figures)


def _prior_labels(member: JointAverageMember, count: int, usetex: bool) -> list[str]:
    model = member.bound.model.continuum
    loops = getattr(model, 'matching_loops', None)
    basis = getattr(model, 'prior_basis', None)
    taylor = getattr(model, 'taylor_orders', 0) if basis == 'hybrid' else (count if basis == 'taylor' else 0)
    if loops is None or basis not in ('w', 'taylor', 'hybrid'):
        return [f'z{j}' for j in range(count)]
    labels = [f'{loops+1+j}-loop' for j in range(taylor)]
    labels += [rf'$b_{{{loops+taylor+j}}}$' if usetex else f'b{loops+taylor+j}' for j in range(count - taylor)]
    return labels


@dataclass(frozen=True, kw_only=True)
class JointPriorConstraints(_JointMemberPlot):
    """What the data do to each fixed-prior coordinate, for every model in one window.

    Coordinates z are in prior units, z ~ N(0, 1) before the data. Color: the
    posterior SD (fit response plus prior shrinkage) in those units; 1 means
    the prior alone sets it, near 0 means the data do. Text: the posterior
    mean, i.e. the pull away from the prior center. window=None takes the
    window with the largest total weight.
    """
    window: tuple[float, float] | None = None

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> FigureCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .processing import _escape
        result = _result(self, coupling)
        figures: dict[str, Figure] = {}
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            for curve in _curves(self, result):
                totals: dict[tuple[float, float], float] = {}
                for m, w in zip(curve.members, curve.weights):
                    totals[m.window] = totals.get(m.window, 0.) + w
                window = self.window if self.window is not None else max(totals, key=totals.get)
                if window not in totals:
                    raise PlottingError(f'window {window} is not one of {sorted(totals)}')
                rows = []
                for member, weight in sorted(((m, w) for m, w in zip(curve.members, curve.weights) if m.window == window),
                                             key=lambda r: r[0].model_index):
                    R, t = member.bound.gaussian_prior
                    if not len(t):
                        continue
                    k = R.shape[1]
                    covariance = np.array(member.parameter_covariance, dtype=float)[:k, :k]
                    if member.prior_covariance is not None:
                        covariance = covariance + np.asarray(member.prior_covariance, dtype=float)[:k, :k]
                    z = R@np.asarray(member.evidence.means[:k], dtype=float) - t
                    sd = np.sqrt(np.maximum(np.diag(R@covariance@R.T), 0.))
                    rows.append((member, weight, z, sd))
                if not rows:
                    raise PlottingError('no member of this window carries a Gaussian prior')
                count = max(len(z) for _, _, z, _ in rows)
                sd = np.full((len(rows), count), np.nan); mean = np.full_like(sd, np.nan)
                for i, (_, _, z, s) in enumerate(rows):
                    sd[i, :len(s)] = s; mean[i, :len(z)] = z
                size = (style.panel_size[0]*(.5 + .09*count), style.panel_size[1]*(.45 + .09*len(rows)))
                fig = plt.figure(FigureClass=PlotFigure, figsize=size, layout='constrained')
                axis = fig.add_subplot()
                image = axis.imshow(sd, cmap='viridis', vmin=0., vmax=1., aspect='auto')
                for i in range(len(rows)):
                    for j in range(count):
                        if np.isfinite(mean[i, j]):
                            axis.text(j, i, f'{mean[i, j]:+.2f}', ha='center', va='center',
                                      fontsize=.42*style.tick_size, color='white' if sd[i, j] < .6 else 'black', usetex=False)
                axis.set_xticks(range(count), _prior_labels(rows[0][0], count, style.usetex),
                                fontsize=.55*style.tick_size, rotation=90)
                axis.set_yticks(range(len(rows)), [_escape(f'{_model_label(m)} ({w:.2f})', usetex=style.usetex)
                                                   for m, w, _, _ in rows], fontsize=.55*style.tick_size)
                axis.set_xlabel('Prior coordinate', fontsize=.75*style.label_size)
                axis.set_title(_escape(f'{curve.region} / {curve.flow}: window {_window_label(window)}; '
                                       'color = posterior SD, text = posterior mean (prior units)',
                                       usetex=style.usetex), fontsize=.55*style.label_size)
                if legend:
                    bar = fig.colorbar(image, ax=axis)
                    bar.set_label('Posterior SD / prior SD', fontsize=.65*style.label_size)
                figures[_name(curve)] = fig
        return FigureCollection(figures)


@dataclass(frozen=True, kw_only=True)
class JointQualityByTime(_JointMemberPlot):
    """chi²/E and Q of a joint fit at each flow time, for each window's largest-weight member.

    The loss splits exactly into per-time pieces; E and Q at each t/a² come from the
    same projected null distribution as the fit's own Q (stages.joint_time_quality),
    so correlations between ensembles and operators at that time are included.
    Neighbouring times are strongly correlated: the legend gives the look-elsewhere
    corrected probability of the smallest Q_t and the effective number of independent
    flow times. Each member is refitted and must reproduce its stored parameters.
    """
    draws: int = 16384
    all_members: bool = False

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> FigureCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .processing import _escape
        from ..stages.joint_time_quality import joint_quality_by_time
        from ._quality_axes import (CHI2_COLOR, CHI2_GID, CHI2_LINE, Q_COLOR, Q_GID, Q_LINE, finish_quality_axes,
                                    legend_entries, marker, off_scale_note, place_text, quality_axes)
        result = _result(self, coupling)
        figures: dict[str, Figure] = {}
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            for curve in _curves(self, result):
                members=list(curve.members) if self.all_members else _top_members(curve)
                qualities = joint_quality_by_time(result, curve, members, draws=self.draws)
                fig = plt.figure(FigureClass=PlotFigure, figsize=style.panel_size, layout='constrained')
                left = fig.add_subplot()
                right = quality_axes(left)
                series, totals = [], []
                chi, qt, arrow = ((r'$\chi^2/E$', r'$Q_t$', r'$\to$') if style.usetex else ('χ²/E', 'Q_t', '→'))
                for i, quality in enumerate(qualities):
                    times = np.asarray(quality.times)
                    symbol = marker(i)
                    line, = left.plot(times, quality.normalized, marker=symbol, linestyle=CHI2_LINE, color=CHI2_COLOR,
                                      markersize=style.marker_size, linewidth=style.line_width*.8, markerfacecolor='none')
                    line.set_gid(f'{CHI2_GID}-{i}')
                    bars = right.errorbar(times, quality.q, quality.q_mc_error, marker=symbol, linestyle=Q_LINE, color=Q_COLOR,
                                          markersize=style.marker_size, linewidth=style.line_width*.8, capsize=2,
                                          markerfacecolor='none', clip_on=False)
                    bars.lines[0].set_gid(f'{Q_GID}-{i}')
                    series.append((_escape(quality.label, usetex=style.usetex) + f'; smallest {qt} {min(quality.q):.3g} {arrow} '
                                   f'look-elsewhere p {quality.global_p:.2f}; {quality.effective_times:.1f} effective times',
                                   symbol))
                    window = f'[{quality.window[0]:g}, {quality.window[1]:g}]'
                    totals.append(_escape(window, usetex=style.usetex) + f': overall {chi} {quality.total_loss/quality.total_expected:.2f}, '
                                  f'$Q$ {quality.total_q:.2f}' if style.usetex else
                                  f'{window}: overall {chi} {quality.total_loss/quality.total_expected:.2f}, Q {quality.total_q:.2f}')
                finish_quality_axes(left, right, style, chi2_label=r'$\chi^2_t/E_t$' if style.usetex else 'χ²_t / E_t',
                                    q_label=qt, q_reference=.05)
                left.set_xlabel(r'$t/a^2$', fontsize=style.label_size)
                if legend:
                    handles, labels = legend_entries(series, chi2_name=r'$\chi^2_t/E_t$' if style.usetex else 'χ²_t/E_t',
                                                     q_name=qt)
                    fig.legend(handles, labels, loc='outside lower center', fontsize=style.legend_size*.45, frameon=False)
                note = off_scale_note([(q.times, q.normalized) for q in qualities],
                                      r'$\chi^2_t/E_t$' if style.usetex else 'χ²_t/E_t')
                selection='all members' if self.all_members else "each window's largest-weight member"
                fig.suptitle(_escape(f'{curve.region} / {curve.flow} / {curve.observable}: fit quality at each flow time '
                                     f'({selection})', usetex=style.usetex), fontsize=.65*style.label_size)
                place_text(left, right, '\n'.join(totals + ([note] if note else [])), style)
                figures[_name(curve)] = fig
        return FigureCollection(figures)
