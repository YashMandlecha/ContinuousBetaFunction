"""Stages of the SFTX chiral-scale determination, in the toolkit's CTPlot style.

ChiralScaleMatching: one candidate's fitted model, piece by piece. Upper panel:
  the physical lattice couplings and their fitted curves at each spacing, the
  continuum physical curve, and the massless curve u_0(t) = chi(log t0 - log t)
  that fixes t0. Middle: the pieces separating them, NLO and NNLO mass
  matching, the power terms, and the cutoff terms at each spacing. Lower:
  data minus fit in u, with the marginal data error and, shaded, the SD of the
  propagated fit source (data plus the beta curve and mass inputs). The source
  is dominated by a coherent shift of u, so a common offset of the data from
  the fit can be several marginal data errors while Q is acceptable.
ChiralScaleCandidates: every candidate's t0 at each SFTX scale xi, the averaged
  t0 at each scale, and the central BAIC weights with their residual dof.
ChiralScaleShifts: the same candidate at another xi, as t0(xi)/t0 - 1, grouped
  by a plan attribute (ChiralScaleAnalysisResult.scale_variation_groups).
ChiralScaleScenarios: the averaged t0 at each scale and, given the alpha_s
  analysis, the central alpha_s shift each scenario enters the budget with.

t0 in fm^2 is not blinded. alpha_s appears only as differences of blinded values.
Uncertainties are evaluated once per figure with standard_deviations, never by
per-element gv.sdev: live results share very large GVar stores.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from ..core.uncertainty import standard_deviations
from .collection import FigureCollection
from .plots import Plot
from .style import PlotStyle

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from ..chiral_scale import ChiralScaleAnalysisResult, ChiralScaleResult
    from ..chiral_scale.averaging import ChiralScaleAverageResult
    from ..coupling import RunningCoupling
    from ..strong_coupling import StrongCouplingAnalysisResult

# Central scale first (black); scenarios take the Lambda-plot colors in order.
_CENTRAL = '#222222'
_SCENARIO_COLORS = ('#4477AA', '#CC6677', '#228833', '#AA3377', '#66CCEE')
_PIECES = (('mass_nlo', 'Mass, NLO', '#4477AA', '-'),
           ('mass_nnlo', 'Mass, NNLO', '#66CCEE', '-'),
           ('power_delta_u', 'Power terms', '#CC6677', '-'))


def _validate_source(source: object) -> None:
    from ..chiral_scale import ChiralScaleAnalysisResult
    if not isinstance(source, ChiralScaleAnalysisResult):
        raise PlottingError('pass a ChiralScaleAnalysisResult as source')


def _scenarios(result: ChiralScaleAnalysisResult) -> tuple[tuple[float, ChiralScaleAverageResult], ...]:
    """(xi, average) for every scale, sorted by xi."""
    central = (result.central.members[0].plan.xi, result.central)
    return tuple(sorted((central, *result.scale_variations), key=lambda item: item[0]))


def _t0_sd(result):
    """Reuse immutable, full-covariance fit/export moments, if available."""
    moments=getattr(result,'_display_moments',None)
    return float(moments[1]) if moments is not None else float(standard_deviations([[result.t0_fm2]])[0][0])


def _scenario_colors(result: ChiralScaleAnalysisResult) -> dict[float, str]:
    xi0 = result.central.members[0].plan.xi
    others = iter(_SCENARIO_COLORS)
    return {xi: _CENTRAL if xi == xi0 else next(others) for xi, _ in _scenarios(result)}


def _xi_label(xi: float, xi0: float, usetex: bool) -> str:
    name = rf'$\xi={xi:g}$' if usetex else f'xi={xi:g}'
    return name + (' (central)' if xi == xi0 else '')


def _plan_key(plan: object, xi0: float) -> object:
    return replace(plan, xi=xi0)


def _candidate_name(plan: object) -> str:
    return f'{plan.low_fm2:g}-{plan.cutoff}-{plan.power_family}'


def _short_name(plan: object) -> str:
    return f'{plan.cutoff} {plan.power_family}'


def _group_axis(axis: Axes, members: Sequence[ChiralScaleResult], style: PlotStyle,
                labels: Sequence[str] | None = None) -> np.ndarray:
    """Candidate positions with a gap between low_fm2 groups, which are labelled on top."""
    from .processing import _escape
    lows = [m.plan.low_fm2 for m in members]
    x = np.arange(len(members)) + np.cumsum([0] + [lows[i] != lows[i-1] for i in range(1, len(lows))])
    if labels is None:
        axis.set_xticks(x, [_escape(_short_name(m.plan), usetex=style.usetex) for m in members],
                        rotation=90, fontsize=.55*style.tick_size)
    else:
        axis.set_xticks(x, labels, fontsize=style.tick_size)
    axis.set_xlim(x[0] - .7, x[-1] + .7)
    return x


def _group_labels(axis: Axes, members: Sequence[ChiralScaleResult], x: np.ndarray, style: PlotStyle) -> None:
    lows = np.array([m.plan.low_fm2 for m in members])
    for low in dict.fromkeys(lows):
        where = x[lows == low]
        label = rf'$t_{{\min}}={low:g}\,\mathrm{{fm}}^2$' if style.usetex else f't_min={low:g} fm^2'
        axis.text(where.mean(), 1.01, label, transform=axis.get_xaxis_transform(),
                  ha='center', va='bottom', fontsize=.7*style.label_size)
        if where[0] != x[0]:
            axis.axvline(where[0] - 1., color='.6', linewidth=.8)


def _finish(axis: Axes, style: PlotStyle, xlabel: str | None, ylabel: str) -> None:
    style.decorate(axis)
    if xlabel is not None:
        axis.set_xlabel(xlabel, fontsize=style.label_size)
    axis.set_ylabel(ylabel, fontsize=style.label_size)


def _legend(axis: Axes, style: PlotStyle) -> None:
    axis.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=style.legend_size*.7, frameon=False)


@dataclass(frozen=True, kw_only=True)
class ChiralScaleMatching(Plot):
    """One figure per candidate: data -> continuum -> massless, at the fitted t0.

    candidates is a count (the largest central weights) or explicit indices
    into the central members. xi selects the scenario; None is the central scale.
    """
    source: ChiralScaleAnalysisResult
    candidates: int | tuple[int, ...] = 3
    xi: float | None = None
    default_xlabel: ClassVar[str] = r'$t\ [\mathrm{fm}^2]$'
    default_ylabel: ClassVar[str] = r'$u=\frac{16\pi^2}{3}t^2\langle E\rangle$'

    def __post_init__(self) -> None:
        _validate_source(self.source)
        count = isinstance(self.candidates, int) and not isinstance(self.candidates, bool)
        if count and self.candidates < 1 or not count and (
                not isinstance(self.candidates, tuple) or not self.candidates
                or any(type(i) is not int or not 0 <= i < len(self.source.central.members) for i in self.candidates)):
            raise PlottingError('candidates must be a positive count or indices of central members')
        if self.xi is not None and self.xi not in dict(_scenarios(self.source)):
            raise PlottingError('xi must be the central scale or one of the scale scenarios')

    def _members(self) -> list[ChiralScaleResult]:
        central = self.source.central
        indices = (tuple(np.argsort(central.weights)[::-1][:self.candidates])
                   if isinstance(self.candidates, int) else self.candidates)
        chosen = [central.members[i] for i in indices]
        xi0 = chosen[0].plan.xi
        if self.xi is None or self.xi == xi0:
            return chosen
        table = {_plan_key(m.plan, xi0): m for m in dict(_scenarios(self.source))[self.xi].members}
        missing = [m for m in chosen if m.plan not in table]
        if missing:
            raise PlottingError('a selected candidate has no fit at the requested scale')
        return [table[m.plan] for m in chosen]

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> FigureCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._colors import distinct_colors
        from ._display import PlotFigure
        from .processing import _escape
        physical = self.source.physical
        if physical is None:
            raise PlottingError('the physical inputs were not retained; plot a live analysis result')
        all_times = np.asarray(physical.times_fm2)
        means = np.asarray(gv.mean(physical.couplings), dtype=float)
        errors = np.vstack(standard_deviations(physical.couplings))
        spacings = np.asarray(gv.mean(physical.spacings_fm), dtype=float)
        weights = {_plan_key(m.plan, self.source.central.members[0].plan.xi): w
                   for m, w in zip(self.source.central.members, self.source.central.weights)}
        figures: dict[str, Figure] = {}
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            for member in self._members():
                fit = member.to_record()['fit']
                plan, n = member.plan, member.plan.spacings
                times = np.asarray(fit['times_fm2'])
                nt = len(times)
                prediction = np.asarray(fit['prediction'])
                continuum = np.asarray(fit['continuum'])
                chi = np.asarray(fit['chi_u'])
                source_sd = np.sqrt(np.diag(np.asarray(fit['source_covariance'])))
                inside = np.isin(np.round(all_times, 12), np.round(times, 12))
                colors = distinct_colors(n)
                size = (style.panel_size[0]*(1.35 if legend else 1.), style.panel_size[1]*2.1)
                fig = plt.figure(FigureClass=PlotFigure, figsize=size, layout='constrained')
                top, middle, bottom = fig.subplots(3, 1, sharex=True, height_ratios=(1.5, 1., .6))
                for e in range(n):
                    data, error, a = means[e], errors[e], spacings[e]
                    label = _escape(f'{physical.ensembles[e]}', usetex=style.usetex) + (
                        rf' ($a={a:.4f}$ fm)' if style.usetex else f' (a={a:.4f} fm)')
                    top.errorbar(all_times[inside], data[inside], error[inside], fmt='o',
                                 color=colors[e], markersize=style.marker_size, label=label)
                    top.errorbar(all_times[~inside], data[~inside], error[~inside], fmt='o',
                                 mfc='none', color=colors[e], alpha=.45, markersize=style.marker_size)
                    fitted = prediction[n + e*nt:n + (e+1)*nt]
                    top.plot(times, fitted, color=colors[e], linewidth=style.line_width*.8)
                    middle.plot(times, fitted - continuum, color=colors[e], linestyle='--',
                                linewidth=style.line_width*.8)
                    rows = slice(n + e*nt, n + (e+1)*nt)
                    bottom.fill_between(times, -source_sd[rows], source_sd[rows], color=colors[e],
                                        alpha=style.band_alpha*.6, linewidth=0)
                    bottom.errorbar(times + (e - (n-1)/2)*.006*np.ptp(times), data[inside] - fitted,
                                    error[inside], fmt='o', color=colors[e], markersize=style.marker_size)
                top.plot(times, continuum, color=_CENTRAL, linewidth=style.line_width*1.3,
                         label='Continuum, physical masses')
                top.plot(times, chi, color='.45', linestyle=':', linewidth=style.line_width*1.3,
                         label=r'Massless $u_0(t)$')
                for key, label, color, line in _PIECES:
                    middle.plot(times, fit[key], color=color, linestyle=line, linewidth=style.line_width, label=label)
                middle.plot([], [], color='.4', linestyle='--', label='Cutoff (each spacing)')
                middle.axhline(0., color='.5', linewidth=.8)
                bottom.axhline(0., color='.5', linewidth=.8)
                for axis in (top, middle, bottom):
                    axis.axvspan(times[0], times[-1], color='#009E73', alpha=.06, linewidth=0)
                t0 = gv.gvar(float(gv.mean(member.t0_fm2)), float(standard_deviations([[member.t0_fm2]])[0][0]))
                q = member.diagnostics
                title = (rf'{_escape(_candidate_name(plan), usetex=style.usetex)}, $\xi={plan.xi:g}$: '
                         rf'$t_0={t0}\,\mathrm{{fm}}^2$' '\n'
                         rf'weight {weights.get(_plan_key(plan, self.source.central.members[0].plan.xi), float("nan")):.3f}, '
                         rf'$Q={q.quality:.3g}$, residual dof {q.residual_dof}')
                if not style.usetex:
                    title = title.replace('$', '').replace(r'\xi', 'xi').replace(r'\,\mathrm{fm}^2', ' fm^2')
                top.set_title(title, fontsize=.7*style.label_size)
                _finish(top, style, None, self.default_ylabel)
                _finish(middle, style, None, r'$\Delta u$')
                _finish(bottom, style, self.default_xlabel, r'Data $-$ fit')
                if legend:
                    _legend(top, style)
                    _legend(middle, style)
                name = (f'xi{plan.xi:g}-' if self.xi is not None else '') + _candidate_name(plan)
                figures[name] = fig
        return FigureCollection(figures)


@dataclass(frozen=True, kw_only=True)
class ChiralScaleCandidates(Plot):
    """t0 of every central candidate at each scale, with the central weights.

    Filled weight bars meet mark_residual_dof; open bars fall below it. This
    marks candidates only; the weights are those of the source's own rule.
    """
    source: ChiralScaleAnalysisResult
    mark_residual_dof: int | None = 5
    slide_labels: bool = False
    default_ylabel: ClassVar[str] = r'$t_0\ [\mathrm{fm}^2]$'

    def __post_init__(self) -> None:
        _validate_source(self.source)
        if self.mark_residual_dof is not None and (type(self.mark_residual_dof) is not int or self.mark_residual_dof < 0):
            raise PlottingError('mark_residual_dof must be a non-negative integer or None')

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> Figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        result = self.source
        central = result.central
        xi0 = central.members[0].plan.xi
        scenarios = _scenarios(result)
        colors = _scenario_colors(result)
        order = list(range(len(central.members)))
        if self.slide_labels:
            order.sort(key=lambda i: central.members[i].plan.low_fm2)
        members = tuple(central.members[i] for i in order)
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            size = (2.2*style.panel_size[0]*(1.15 if legend else 1.), style.panel_size[1]*1.9)
            if self.slide_labels:
                size = (max(9.5, .58*len(members) + 2.3), 6.5)
            fig = plt.figure(FigureClass=PlotFigure, figsize=size, layout='constrained')
            top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(1.6, 1.))
            labels = None
            if self.slide_labels:
                labels = [f'Fit {i+1}' if len(members) <= 12 else str(i+1) for i in order]
            x = _group_axis(bottom, members, style, labels)
            offsets = np.linspace(-.22, .22, len(scenarios)) if len(scenarios) > 1 else np.zeros(1)
            sdevs = [[_t0_sd(m) for m in average.members]+[_t0_sd(average)]
                     for _,average in scenarios]
            for offset, (xi, average), sd_row in zip(offsets, scenarios, sdevs):
                table = {_plan_key(m.plan, xi0): (float(gv.mean(m.t0_fm2)), sd)
                         for m, sd in zip(average.members, sd_row)}
                values = [table.get(m.plan) for m in members]
                have = np.array([v is not None for v in values])
                y = np.array([v for v in values if v is not None], dtype=float).reshape(-1, 2)
                top.errorbar(x[have] + offset, y[:, 0], y[:, 1], fmt='o', color=colors[xi],
                             markersize=style.marker_size, linewidth=1., capsize=3 if self.slide_labels else 0,
                             label=_xi_label(xi, xi0, style.usetex or self.slide_labels))
                mean, sd = float(gv.mean(average.t0_fm2)), float(sd_row[-1])
                top.axhline(mean, color=colors[xi], linewidth=style.line_width*.8, linestyle='--')
                top.axhspan(mean - sd, mean + sd, color=colors[xi], alpha=style.band_alpha*.6, linewidth=0)
            if self.slide_labels:
                lows = np.array([m.plan.low_fm2 for m in members])
                for low in dict.fromkeys(lows):
                    where = x[lows == low]
                    top.text(where.mean(), 1.025, rf'$t_{{\min}}={low:g}\,\mathrm{{fm}}^2$',
                             transform=top.get_xaxis_transform(), ha='center', va='bottom',
                             fontsize=.86*style.label_size)
                    if where[0] != x[0]:
                        for axis in (top, bottom):
                            axis.axvline(where[0] - 1., color='.68', linewidth=.8)
            else:
                _group_labels(top, members, x, style)
            weights = np.asarray(central.weights)[order]
            dof = np.array([m.diagnostics.residual_dof for m in members])
            low = dof < self.mark_residual_dof if self.mark_residual_dof is not None else np.zeros(len(dof), bool)
            bottom.bar(x[~low], weights[~low], color=_CENTRAL, alpha=.75,
                       width=.35 if self.slide_labels and len(x) == 1 else .7)
            bottom.bar(x[low], weights[low], facecolor='none', edgecolor=_CENTRAL, hatch='///', width=.7,
                       label=(rf'residual dof $<$ {self.mark_residual_dof}' if style.usetex
                              else f'residual dof < {self.mark_residual_dof}') if low.any() else None)
            for xi_, w_, d_ in zip(x, weights, dof):
                if self.slide_labels:
                    bottom.annotate(f'{d_}', (xi_, w_), xytext=(0, 3), textcoords='offset points',
                                    ha='center', va='bottom', color='.3', fontsize=.77*style.tick_size)
                else:
                    bottom.text(xi_, w_, f'{d_}', ha='center', va='bottom',
                                fontsize=.45*style.tick_size, color='.3')
            _finish(top, style, None, self.default_ylabel)
            _finish(bottom, style, None, rf'Weight at $\xi={xi0:g}$' if style.usetex else f'Weight at xi={xi0:g}')
            excluded = len(central.excluded)
            if self.slide_labels:
                note = 'Numbers above bars show residual degrees of freedom'
                if excluded:
                    note += f' ({excluded} fits excluded)'
                bottom.set_title(note, fontsize=.72*style.label_size, loc='right')
                top.set_ylabel(r'$t_{0,\chi}\ [\mathrm{fm}^2]$')
                bottom.set_ylabel(rf'Weight at $\xi={xi0:g}$')
                if len(members) > 12:
                    bottom.set_xlabel('Fit candidate')
                bottom.set_ylim(0, 1.17*weights.max())
            else:
                note = 'bar labels: residual dof' + (f'; {excluded} candidates excluded by the source rule' if excluded else '')
                bottom.set_title(note, fontsize=.55*style.label_size, loc='right')
            if legend:
                if self.slide_labels:
                    fig.legend(*top.get_legend_handles_labels(), loc='outside upper center',
                               ncol=min(5, len(scenarios)), frameon=False, fontsize=.82*style.legend_size)
                else:
                    _legend(top, style)
                if low.any():
                    _legend(bottom, style)
            return fig


@dataclass(frozen=True, kw_only=True)
class ChiralScaleShifts(Plot):
    """Candidate-matched t0 shifts per group, against the averaged shift.

    Filled: central-weighted mean shift in the group. Open: the largest |shift|
    of any member. Dashed lines: the shift of the averaged t0. With
    minimum_residual_dof, the groups under that rule are drawn alongside (+).
    """
    source: ChiralScaleAnalysisResult
    attribute: str = 'low_fm2'
    minimum_residual_dof: int | None = None
    default_ylabel: ClassVar[str] = r'$t_0(\xi)/t_0(\xi_0)-1$ [\%]'

    def __post_init__(self) -> None:
        _validate_source(self.source)
        if not self.source.scale_variations:
            raise PlottingError('the source has no scale scenarios')
        if self.minimum_residual_dof is not None and (type(self.minimum_residual_dof) is not int or self.minimum_residual_dof < 0):
            raise PlottingError('minimum_residual_dof must be a non-negative integer or None')

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> Figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .processing import _escape
        from ..chiral_scale import ChiralScaleError
        result = self.source
        xi0 = result.central.members[0].plan.xi
        colors = _scenario_colors(result)
        try:
            groups = result.scale_variation_groups(self.attribute)
            strict = (result.scale_variation_groups(self.attribute, minimum_residual_dof=self.minimum_residual_dof)
                      if self.minimum_residual_dof is not None else ())
        except ChiralScaleError as error:
            raise PlottingError(str(error)) from error
        labels = [str(g.value) for g in groups]
        position = {label: i for i, label in enumerate(labels)}
        center = float(gv.mean(result.central.t0_fm2))
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            size = (style.panel_size[0]*(1.45 if legend else 1.), style.panel_size[1]*1.2)
            fig = plt.figure(FigureClass=PlotFigure, figsize=size, layout='constrained')
            axis = fig.add_subplot()
            for k, (xi, average) in enumerate(result.scale_variations):
                color = colors[xi]
                dx = .08*(k - (len(result.scale_variations) - 1)/2)
                for rows, marker, shift, tag in ((groups, 'o', 0., ''),
                                                 (strict, 'P', .16, f', dof $\\geq$ {self.minimum_residual_dof}'
                                                  if style.usetex else f', dof >= {self.minimum_residual_dof}')):
                    if not rows:
                        continue
                    xs = np.array([position[str(g.value)] for g in rows]) + dx + shift
                    weighted = np.array([dict(g.weighted_shifts).get(xi, np.nan) for g in rows])*100
                    largest = np.array([dict(g.largest_shifts).get(xi, np.nan) for g in rows])*100
                    axis.plot(xs, weighted, marker, color=color, markersize=style.marker_size*1.6,
                              linestyle='-', linewidth=style.line_width*.7,
                              label=_xi_label(xi, xi0, style.usetex) + ' weighted' + tag)
                    axis.plot(xs, largest, marker, mfc='none', color=color, markersize=style.marker_size*1.6,
                              linestyle='none', label=_xi_label(xi, xi0, style.usetex) + ' largest' + tag)
                axis.axhline((float(gv.mean(average.t0_fm2))/center - 1)*100, color=color, linestyle='--',
                             linewidth=style.line_width*.8, label=_xi_label(xi, xi0, style.usetex) + ' average')
            axis.axhline(0., color='.5', linewidth=.8)
            counts = {str(g.value): g.candidates for g in groups}
            weights = {str(g.value): g.central_weight for g in groups}
            axis.set_xticks(range(len(labels)), [_escape(f'{v}\n{counts[v]} cand., w={weights[v]:.2f}', usetex=style.usetex)
                                                 for v in labels], fontsize=.6*style.tick_size)
            _finish(axis, style, _escape(self.attribute, usetex=style.usetex), self.default_ylabel)
            if legend:
                _legend(axis, style)
            return fig


@dataclass(frozen=True, kw_only=True)
class ChiralScaleScenarios(Plot):
    """Averaged t0 at each scale; with alpha, the alpha_s shift of each scenario.

    alpha_s is drawn only as the difference from the central blinded value,
    against the propagated input SD; the budget counts max |shift| once.
    """
    source: ChiralScaleAnalysisResult
    alpha: StrongCouplingAnalysisResult | None = None
    default_xlabel: ClassVar[str] = r'$\xi$'

    def __post_init__(self) -> None:
        _validate_source(self.source)
        if self.alpha is not None:
            from ..strong_coupling import StrongCouplingAnalysisResult
            if not isinstance(self.alpha, StrongCouplingAnalysisResult):
                raise PlottingError('alpha must be a StrongCouplingAnalysisResult')

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> Figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        result = self.source
        xi0 = result.central.members[0].plan.xi
        scenarios = _scenarios(result)
        colors = _scenario_colors(result)
        with mpl.rc_context({'text.usetex': style.usetex}), plt.ioff():
            panels = 2 if self.alpha is not None else 1
            fig = plt.figure(FigureClass=PlotFigure, figsize=(style.panel_size[0]*panels*.8, style.panel_size[1]),
                             layout='constrained')
            axes = fig.subplots(1, panels, squeeze=False)[0]
            sdevs = [_t0_sd(average) for _,average in scenarios]
            for (xi, average), sd in zip(scenarios, sdevs):
                t0 = average.t0_fm2
                axes[0].errorbar([xi], [gv.mean(t0)], [sd], fmt='o', color=colors[xi],
                                 markersize=style.marker_size*1.5, capsize=3)
                axes[0].errorbar([xi], [gv.mean(t0)], [average.within_model_sd_fm2], fmt='none',
                                 color=colors[xi], linewidth=style.line_width*2.5, alpha=.45)
            _finish(axes[0], style, self.default_xlabel, r'$t_0\ [\mathrm{fm}^2]$')
            axes[0].set_title('thick: within-model SD', fontsize=.55*style.label_size, loc='right')
            if self.alpha is not None:
                record = self.alpha.budget.to_record()
                shifts = dict(self.alpha.scale_shifts)
                axis = axes[1]
                sd = float(record['input_sd'])
                axis.axhspan(-sd*1e3, sd*1e3, color='.5', alpha=style.band_alpha*1.5, linewidth=0,
                             label='Propagated input SD')
                for xi, _ in scenarios:
                    axis.plot([xi], [shifts.get(xi, 0.)*1e3], 'o', color=colors[xi], markersize=style.marker_size*1.5)
                axis.axhline(0., color='.5', linewidth=.8)
                _finish(axis, style, self.default_xlabel, r'$10^3\,\Delta\alpha_s(M_Z)$ (blinded)'
                        if style.usetex else '10^3 Delta alpha_s(MZ) (blinded)')
                if legend:
                    axis.legend(loc='best', fontsize=style.legend_size*.6, frameon=False)
            for axis in axes:
                axis.set_xscale('log')
                axis.set_xticks([xi for xi, _ in scenarios], [f'{xi:g}' for xi, _ in scenarios])
                axis.minorticks_off()
            return fig
