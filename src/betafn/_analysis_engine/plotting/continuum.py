"""CTPlot-style sequential and joint continuum figures; explicit sources."""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol
import gvar as gv
import numpy as np
from betafn._analysis_engine.core.errors import PlottingError
from ..stages.continuum import ContinuumResult
from ..stages.joint import JointResult
from ..fitting.source_covariance import source_covariance
from ..core.uncertainty import standard_deviations
from .plots import Plot
from .style import PlotStyle
from ._sampling import display_indices, validate_thinning
from .collection import FigureCollection
if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    from ..coupling import RunningCoupling


class PlotSelection(Protocol):
    regions: tuple[str,...] | None
    flows: tuple[str,...] | None
    observables: tuple[str,...] | None


def _selected(name: str, flow: str, obs: str, plot: PlotSelection) -> bool:
    return ((plot.regions is None or name in plot.regions) and
            (plot.flows is None or flow in plot.flows) and
            (plot.observables is None or obs in plot.observables))


def _band(axis: Axes, x: np.ndarray, y: np.ndarray, color: object, style: PlotStyle,
          label: str, *, linestyle: str = '-', error: np.ndarray | None = None) -> None:
    mean = np.asarray(gv.mean(y),dtype=float)
    sigma = standard_deviations([y])[0] if error is None else np.asarray(error)
    axis.plot(x,mean,color=color,label=label,linewidth=style.line_width,linestyle=linestyle)
    axis.fill_between(x,mean-sigma,mean+sigma,color=color,alpha=style.band_alpha,linewidth=0)


def _finish(axis: Axes, plot: Plot, style: PlotStyle, legend: bool) -> None:
    style.decorate(axis)
    axis.set_xlabel(plot.default_xlabel,fontsize=style.label_size)
    axis.set_ylabel(plot.default_ylabel,fontsize=style.label_size)
    if legend:
        axis.legend(loc='upper left',bbox_to_anchor=(1.01,1),fontsize=style.legend_size*.75,frameon=False)


# -- figures in the style of the zero-flavor paper (arXiv:2303.00704) --------------------------------------------
# Used for every joint beta figure, gauge theories and theories without a weak-coupling expansion alike.
# The theory's coupling and flow-time symbols, beta(coupling) against coupling, no title, every fit result as a band
# (finite flow time and continuum) with its central value as a thin line, the continuum's extensions to the exact ends of its family as unlabelled bands of
# their own colours, the y axis bounded from below, separate legends for the non-perturbative results and the
# perturbative curves, and the reference's text for an ultraviolet zero, all placed where they cover no data, results
# or each other. Colours: Okabe and Ito's colour-blind-safe set, the continuum in Tol's wine.
_FLOW_TIMES = ('#56B4E9', '#009E73', '#0072B2', '#F0E442')     # sky blue, bluish green, blue, yellow (Okabe-Ito)
_CONTINUUM = '#882255'      # maroon (Tol's wine): the continuum over the measured couplings
_EXTENDED_LOW = '#E69F00'      # orange: continuum extended to the exact low (IR) end of its family
_EXTENDED_HIGH = '#D55E00'     # vermillion: continuum extended to its ultraviolet zero
_BAND = .4
_MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X', '*')   # one per operator or combined dataset
_CENTRAL = .9          # line width of a fit's central value inside its band


@dataclass(frozen=True)
class _TheoryFreeFigure:
    coupling: str
    time: str
    reference: object
    beta: str = r'\beta'

    @classmethod
    def of(cls, theory) -> '_TheoryFreeFigure':
        labels = theory.theory.plot_labels
        return cls(labels.coupling_symbol, labels.flow_time_symbol, theory.reference, labels.beta_symbol)

    def time_label(self, t: float) -> str:
        return rf'${self.time}/a^2 = {t:.3g}$'

    @staticmethod
    def time_color(index: int) -> str:
        return _FLOW_TIMES[index % len(_FLOW_TIMES)]


def _band_only(axis: Axes, x: np.ndarray, y: np.ndarray, color: object, label: str) -> float:
    """A fit result as a filled band (legend patch) with its central value as a thin line; returns the lowest
    central value."""
    mean = np.asarray(gv.mean(y), dtype=float)
    sigma = standard_deviations([y])[0]
    axis.fill_between(x, mean-sigma, mean+sigma, color=color, alpha=_BAND, linewidth=0, label=label)
    axis.plot(x, mean, color=color, linewidth=_CENTRAL)
    return float(np.min(mean))


def _exact_ends(curve) -> tuple[float | None, object]:
    """(low, ultraviolet zero) of the continuum family: where it is exactly known to vanish; the zero is a GVar when
    fitted. None where the family declares nothing."""
    from ..fitting.anchored import AnchoredPolynomialModel
    from ..fitting.compactified import CompactifiedPolynomialModel
    from ..fitting.interpolation_models import AdditivePerturbativeModel, MultiplicativePerturbativeModel
    model = curve.bound.continuum.base.model
    from ..fitting.one_sided import OneSidedModel
    if isinstance(model, (AdditivePerturbativeModel, MultiplicativePerturbativeModel, OneSidedModel)):
        return 0., None          # beta = beta_l(g^2) + higher powers: exactly zero at g^2 = 0
    if isinstance(model, CompactifiedPolynomialModel):
        if model.ultraviolet_zero is None:
            return 0., None
        if model.fitted_zero:
            return 0., gv.gvar(gv.mean(curve.parameters[0]), gv.sdev(curve.parameters[0]))
        return 0., model.ultraviolet_zero
    if isinstance(model, AnchoredPolynomialModel):
        anchor = model.anchor
        return (anchor.low if anchor.low_zero else None), (anchor.high if anchor.high_zero else None)
    return None, None


def _extensions(axis: Axes, curve, parameters, labels=('_nolegend_', '_nolegend_')) -> tuple[float | None, object, float]:
    """Bands of the continuum beyond the measured couplings, down to its exact low end and up to its ultraviolet zero
    (unlabelled unless labels are given); returns (low end, zero, lowest central value)."""
    low, zero = _exact_ends(curve)
    start, stop = curve.domain
    floor = np.inf
    segments = []
    if low is not None and low < start:
        segments.append((low, start, _EXTENDED_LOW, labels[0]))
    if zero is not None and float(gv.mean(zero)) > stop:
        segments.append((stop, float(gv.mean(zero)), _EXTENDED_HIGH, labels[1]))
    for begin, end, color, label in segments:
        x = np.linspace(begin, end, 200)
        floor = min(floor, _band_only(axis, x, curve.bound.evaluate(x, np.asarray(0.), parameters), color, label))
    return low, zero, floor


def _fitted_expansion(curve, parameters, theory, expansion_range=None) -> dict:
    """Coefficients of the theory's expansion fitted by the continuum family, for the reference's curves."""
    from ..fitting.compactified import CompactifiedPolynomialModel
    model = curve.bound.continuum.base.model
    reference = theory.reference
    if (isinstance(model, CompactifiedPolynomialModel) and model.log_squared is not None
            and hasattr(reference, 'two_loop_coefficients')):
        return {'two_loop': reference.two_loop_coefficients(model.two_loop_coefficients(parameters, theory.coefficients)),
                # the expansion is compared where the continuum is extended, unless a range is given
                'two_loop_end': curve.domain[0] if expansion_range is None else expansion_range[1]}
    return {}


def _continuum_path(curve, parameters, low, zero, size: int = 800):
    """Central values of the continuum from its exact low end (or its first coupling) to its ultraviolet zero (or its
    last coupling), with the colour of each stretch."""
    start, stop = curve.domain
    begin = low if low is not None else start
    end = float(gv.mean(zero)) if zero is not None and float(gv.mean(zero)) > stop else stop
    x = np.linspace(begin, end, size)
    y = np.asarray(gv.mean(curve.bound.evaluate(x, np.asarray(0.), parameters)), dtype=float)
    colors = np.where(x < start, _EXTENDED_LOW, np.where(x > stop, _EXTENDED_HIGH, _CONTINUUM))
    return x, y, colors


def _darker(color, factor: float = .6):
    from matplotlib.colors import to_rgb
    return tuple(factor * channel for channel in to_rgb(color))


def _flow_arrows(axis: Axes, path, count: int, length: float = 14.0) -> None:
    """Small arrows evenly spaced in drawn length along the curve, pointing toward the infrared: the coupling moves
    by -beta per unit ln(flow time), so toward smaller coupling where beta > 0."""
    x, y, colors = path
    display = axis.transData.transform(np.column_stack([x, y]))
    arc = np.r_[0., np.cumsum(np.hypot(*np.diff(display, axis=0).T))]
    to_data = axis.transData.inverted()
    for k in range(1, count + 1):
        middle = arc[-1] * k / (count + 1)
        ends = [np.column_stack([np.interp(s, arc, display[:, 0]), np.interp(s, arc, display[:, 1])])[0]
                for s in (middle - length / 2, middle + length / 2)]
        index = int(np.searchsorted(arc, middle))
        lower, upper = to_data.transform(np.array(ends))
        tail, head = (upper, lower) if y[min(index, len(y) - 1)] > 0 else (lower, upper)
        axis.annotate('', xy=tuple(head), xytext=tuple(tail), zorder=4,
                      arrowprops=dict(arrowstyle='-|>', color=_darker(str(colors[min(index, len(colors) - 1)])),
                                      lw=1.1, mutation_scale=11, shrinkA=0, shrinkB=0))


def _drawn_points(axis: Axes) -> np.ndarray:
    """Every drawn vertex (lines, markers, band outlines, error bars) in axes coordinates."""
    points = [axis.transData.transform(line.get_xydata()) for line in axis.lines if len(line.get_xydata())]
    for collection in axis.collections:
        points += [axis.transData.transform(path.vertices) for path in collection.get_paths() if len(path.vertices)]
    if not points:
        return np.empty((0, 2))
    return axis.transAxes.inverted().transform(np.vstack(points))


def _filled(axis: Axes, box: tuple[float, float, float, float], samples: int = 12) -> int:
    """Grid points of an axes-coordinate box that lie inside a drawn band (filled area, not only its outline)."""
    x0, y0, x1, y1 = box
    grid = np.stack(np.meshgrid(np.linspace(x0, x1, samples), np.linspace(y0, y1, samples)), axis=-1).reshape(-1, 2)
    display = axis.transAxes.transform(grid)
    inside = np.zeros(len(grid), dtype=bool)
    for collection in axis.collections:
        for path in collection.get_paths():
            if len(path.vertices) > 2:
                inside |= path.contains_points(display, transform=collection.get_transform())
    return int(np.sum(inside))


def _place(axis: Axes, make, candidates, occupied: list, points: np.ndarray):
    """Create the artist at the candidate placement covering the fewest drawn points and no occupied box; keep it."""
    renderer = axis.figure.canvas.get_renderer()
    to_axes = axis.transAxes.inverted()
    best = None
    for candidate in candidates:
        artist = make(candidate)
        (x0, y0), (x1, y1) = to_axes.transform(artist.get_window_extent(renderer).get_points())
        artist.remove()
        pad = .01
        covered = int(np.sum((points[:, 0] >= x0-pad) & (points[:, 0] <= x1+pad) & (points[:, 1] >= y0-pad) & (points[:, 1] <= y1+pad)))
        covered += _filled(axis, (x0-pad, y0-pad, x1+pad, y1+pad))
        covered += 10**6 * sum(not (x1 < a0 or x0 > a1 or y1 < b0 or y0 > b1) for (a0, b0), (a1, b1) in occupied)
        covered += 10**6 * (x0 < -1e-3 or y0 < -1e-3 or x1 > 1+1e-3 or y1 > 1+1e-3)
        if best is None or covered < best[0]:
            best = (covered, candidate, ((x0, y0), (x1, y1)))
    artist = make(best[1])
    occupied.append(best[2])
    return artist


_LEGEND_PLACES = ('upper right', 'upper left', 'lower right', 'lower left', 'upper center', 'lower center',
                  'center left', 'center right', 'center')
# Text goes to a corner, or just below a top-corner legend or above a bottom corner when the corner itself is taken.
_TEXT_PLACES = tuple((ha, va, x, y) for y, va in ((.95, 'top'), (.05, 'bottom'), (.70, 'top'), (.30, 'bottom'),
                                                    (.55, 'top'), (.45, 'bottom'))
                     for ha, x in (('right', .97), ('left', .03)))


def _corner_places(corner: str) -> tuple:
    """Text placements along one corner's edge, from the corner toward the middle."""
    vertical, horizontal = corner.split()
    va, y = ('bottom', .05) if vertical == 'lower' else ('top', .95)
    steps = np.linspace(.03, .45, 15)
    return tuple(('left', va, float(x), y) if horizontal == 'left' else ('right', va, float(1 - x), y) for x in steps)


def _theory_free_finish(axis: Axes, style: PlotStyle, legend: bool, figure: _TheoryFreeFigure, low: float | None,
                        zero: object, floor: float, perturbative: list, banded: dict | None = None,
                        order: tuple[str, ...] = (), corner: str | None = None, path=None, arrows: int | None = None,
                        operator_handles: list | None = None) -> None:
    style.decorate(axis)
    axis.set_xlabel(rf'${figure.coupling}$', fontsize=style.label_size)
    axis.set_ylabel(rf'${figure.beta}({figure.coupling})$', fontsize=style.label_size)
    if low is not None:
        axis.set_xlim(left=low)
    bottom, top = axis.get_ylim()
    if np.isfinite(floor):
        axis.set_ylim(floor - .04*(top - floor), top)
    if path is not None and arrows:
        _flow_arrows(axis, path, arrows)
    axis.figure.canvas.draw()
    points, occupied = _drawn_points(axis), []
    size = style.legend_size*.7
    text = (figure.reference.ultraviolet_text(zero)
            if zero is not None and hasattr(figure.reference, 'ultraviolet_text') else None)
    place_text = lambda: _place(axis, lambda c: axis.text(c[2], c[3], text, transform=axis.transAxes, ha=c[0], va=c[1],
                                                          fontsize=style.legend_size*.8),
                                _corner_places(corner) if corner else _TEXT_PLACES, occupied, points)
    if text is not None and corner:          # a requested corner goes first; the legends make room
        place_text()
    if legend:
        handles, labels = axis.get_legend_handles_labels()
        banded = banded or {}
        # The continuum's stretches in coupling order (low extension, measured, high extension), after the rest.
        rank = lambda pair: order.index(pair[1]) if pair[1] in order else -1
        operators = operator_handles or []
        # Separate legends: the fits, the operators or datasets (markers), the perturbative curves.
        groups = (sorted([(h, l) for h, l in zip(handles, labels) if h not in perturbative and h not in operators], key=rank),
                  [(h, l) for h, l in zip(handles, labels) if h in operators],
                  [(banded.get(h, h), l) for h, l in zip(handles, labels) if h in perturbative])
        for group in groups:
            if not group:
                continue
            columns = 2 if len(group) > 5 else 1
            # Every place with the default layout first; more columns and a slightly smaller font only if needed.
            layouts = ((size, columns), *((size, n) for n in range(columns + 1, len(group) + 1)),
                       *((.85 * size, n) for n in range(columns, len(group) + 1)))
            candidates = tuple((loc, font, ncol) for font, ncol in layouts for loc in _LEGEND_PLACES)
            made = _place(axis, lambda c, group=group: axis.legend(*zip(*group), loc=c[0], fontsize=c[1], frameon=False,
                                                                   ncol=c[2]), candidates, occupied, points)
            axis.add_artist(made)
    if text is not None and not corner:
        place_text()


@dataclass(frozen=True,kw_only=True)
class ContinuumBetaVsCoupling(Plot):
    regions: tuple[str,...] | None = None
    flows: tuple[str,...] | None = None
    observables: tuple[str,...] | None = None
    uncertainty: str = 'statistical'
    perturbative_loops: tuple[int,...] = (1,2,3,4)
    perturbative_range: tuple[float,float] | None = None
    source: ContinuumResult | None = None
    normalized: ClassVar[bool] = False
    default_xlabel: ClassVar[str] = r'$g_{\mathrm{GF}}^2$'
    default_ylabel: ClassVar[str] = r'$\beta_{\mathrm{GF}}$'

    def __post_init__(self) -> None:
        if self.uncertainty not in ('statistical','shifted'):
            raise PlottingError('uncertainty must be statistical or shifted')
        if any(loop not in (1,2,3) for loop in self.perturbative_loops):
            raise PlottingError('perturbative loop orders must be 1,2,3')

    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> Figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from .processing import _escape
        result = self.source or coupling.continuum_result
        if result is None:
            raise PlottingError('complete continuum extrapolation first')
        selected = [c for c in result.channels if _selected(c.region,c.flow,c.observable,self)]
        if not selected:
            raise PlottingError('no selected continuum channels')
        with mpl.rc_context({'text.usetex':style.usetex}),plt.ioff():
            figure = plt.figure(FigureClass=PlotFigure,figsize=style.panel_size,layout='constrained')
            axis = figure.add_subplot()
            for i,c in enumerate(selected):
                x = np.array([p.coupling for p in c.points]); y = np.array([p.beta for p in c.points])
                error = None
                if self.uncertainty=='shifted':
                    if any(p.shifted_error is None for p in c.points):
                        plt.close(figure); raise PlottingError('shifted band requires ShiftedErrors fits')
                    error = np.array([p.shifted_error for p in c.points])
                if self.normalized:
                    y = y/x**2; error = error/x**2 if error is not None else None
                _band(axis,x,y,f'C{i%10}',style,_escape(f'{c.region}/{c.flow}/{c.observable}',usetex=style.usetex),error=error)
            limits = axis.get_xlim(),axis.get_ylim()
            from ._perturbative import known_loops, loop_label, loop_linestyle
            theory = result.source.theory
            for loop in known_loops(theory, self.perturbative_loops):
                x = np.linspace(*(self.perturbative_range or (max(0.,limits[0][0]),limits[0][1])),200)
                y = theory.over_g4(x,loops=loop) if self.normalized else theory(x,loops=loop)
                axis.plot(x,y,color='.25',linestyle=loop_linestyle(loop),label=loop_label(loop))
            axis.set_xlim(limits[0]);axis.set_ylim(limits[1])
            _finish(axis,self,style,legend)
        return figure


@dataclass(frozen=True,kw_only=True)
class ContinuumOneLoopNormalizedBetaVsCoupling(ContinuumBetaVsCoupling):
    normalized: ClassVar[bool] = True
    default_ylabel: ClassVar[str] = r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$'


@dataclass(frozen=True,kw_only=True)
class ContinuumBetaVsInverseFlowTime(Plot):
    regions: tuple[str,...] | None = None
    flows: tuple[str,...] | None = None
    observables: tuple[str,...] | None = None
    couplings: tuple[float,...] | None = None
    thin: bool = True
    max_points: int = 18
    max_couplings: int = 4
    normalized: bool = False
    source: ContinuumResult | None = None
    default_xlabel: ClassVar[str] = r'$a^2/t$'

    @property
    def default_ylabel(self) -> str:
        return r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if self.normalized else r'$\beta_{\mathrm{GF}}$'

    def __post_init__(self) -> None:
        validate_thinning(self.thin, self.max_points)
        if isinstance(self.max_couplings,bool) or not isinstance(self.max_couplings,int) or self.max_couplings<1:
            raise PlottingError('max_couplings must be a positive integer')

    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> FigureCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        result = self.source or coupling.continuum_result
        if result is None: raise PlottingError('complete continuum extrapolation first')
        figures: dict[str,Figure] = {}
        with mpl.rc_context({'text.usetex':style.usetex}),plt.ioff():
            for c in result.channels:
                if not _selected(c.region,c.flow,c.observable,self): continue
                points = list(c.points)
                if self.couplings is None:
                    points = [points[i] for i in np.unique(np.linspace(0,len(points)-1,min(len(points),self.max_couplings),dtype=int))]
                else:
                    points = [p for p in points if p.coupling in self.couplings]
                if not points: continue
                figure = plt.figure(FigureClass=PlotFigure,figsize=style.panel_size,layout='constrained')
                axis = figure.add_subplot()
                for i,p in enumerate(points):
                    x = 1/np.array(p.flow_times)
                    xx = np.linspace(0,max(x),200)
                    scale = p.coupling**2 if self.normalized else 1.
                    y = np.array(p.values)/scale
                    _band(axis,xx,p.evaluate(xx)/scale,f'C{i%10}',style,rf'$g^2={p.coupling:g}$')
                    shown = display_indices(x, thin=self.thin, max_points=self.max_points)
                    axis.errorbar(x[shown],np.asarray(gv.mean(y))[shown],yerr=np.asarray(gv.sdev(y))[shown],fmt='o',
                                  color=f'C{i%10}',mfc=f'C{i%10}',markersize=style.marker_size,capsize=2)
                from .processing import _escape
                axis.set_title(_escape(f'{c.region} / {c.flow} / {c.observable}',usetex=style.usetex),fontsize=style.label_size)
                _finish(axis,self,style,legend)
                figures[f'{c.region}-{c.flow}-{c.observable}']=figure
        if not figures: raise PlottingError('no selected continuum diagnostic points')
        return FigureCollection(figures)


@dataclass(frozen=True,kw_only=True)
class JointBetaVsCoupling(Plot):
    regions: tuple[str,...] | None = None
    flows: tuple[str,...] | None = None
    observables: tuple[str,...] | None = None
    flow_times: tuple[float,...] | None = None
    max_times: int = 3
    thin: bool = True
    max_points: int = 18
    show_data: bool = True
    show_continuum: bool = True
    perturbative_loops: tuple[int,...] = (1,2,3,4)
    perturbative_range: tuple[float,float] | None = None
    source: JointResult | None = None
    mixture_probability: float | None = None
    #: Theory-free figures: coupling range of curves built from expansion coefficients fitted by the continuum family
    #: (e.g. a two-loop curve); None ends them at the lowest measured coupling.
    expansion_range: tuple[float,float] | None = None
    #: False draws the continuum alone, without the finite-spacing fits and their data.
    show_finite_spacing: bool = True
    #: Theory-free figures: legend labels of the continuum's stretches (low extension, measured couplings, high
    #: extension); None labels only the measured stretch ("continuum").
    continuum_labels: tuple[str,str,str] | None = None
    #: Theory-free figures: corner for the reference's text ('lower left', 'lower right', 'upper left', 'upper right');
    #: the text moves along that edge toward the middle until it covers nothing. None places it automatically.
    text_corner: str | None = None
    #: Theory-free figures: number of small arrows along the continuum (its extensions included), evenly spaced in
    #: length along the drawn curve, pointing the way the coupling flows toward the infrared (growing flow time).
    flow_arrows: int | None = None
    normalized: ClassVar[bool] = False
    default_xlabel: ClassVar[str] = r'$g_{\mathrm{GF}}^2$'
    default_ylabel: ClassVar[str] = r'$\beta_{\mathrm{GF}}$'

    def __post_init__(self) -> None:
        validate_thinning(self.thin, self.max_points)
        if not isinstance(self.show_finite_spacing, bool):
            raise PlottingError('show_finite_spacing must be bool')
        if self.flow_arrows is not None and (isinstance(self.flow_arrows, bool) or not isinstance(self.flow_arrows, int)
                                             or self.flow_arrows < 1):
            raise PlottingError('flow_arrows must be a positive integer or None')
        if self.text_corner is not None and self.text_corner not in ('lower left', 'lower right', 'upper left', 'upper right'):
            raise PlottingError("text_corner must be 'lower left', 'lower right', 'upper left', 'upper right' or None")
        if self.continuum_labels is not None:
            if len(self.continuum_labels) != 3 or not all(isinstance(label, str) for label in self.continuum_labels):
                raise PlottingError('continuum_labels needs three strings: low extension, measured couplings, high extension')
            object.__setattr__(self, 'continuum_labels', tuple(self.continuum_labels))
        if self.mixture_probability is not None and (not np.isfinite(self.mixture_probability) or not 0<self.mixture_probability<1):
            raise PlottingError('mixture_probability must lie strictly between zero and one')
        if any(loop not in (1,2,3) for loop in self.perturbative_loops):
            raise PlottingError('perturbative loop orders must be 1,2,3')
        if isinstance(self.max_times,bool) or not isinstance(self.max_times,int) or self.max_times<1:
            raise PlottingError('max_times must be a positive integer')

    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> FigureCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        result = self.source or coupling.joint_result
        if result is None: raise PlottingError('complete joint fit first')
        from ..stages.joint_average import JointAverageResult
        if isinstance(result,JointAverageResult):
            from .joint_average import render_average
            return render_average(self,result,style=style,legend=legend)
        if self.mixture_probability is not None:
            raise PlottingError('mixture_probability requires a JointAverageResult')
        figures: dict[str,Figure] = {}
        with mpl.rc_context({'text.usetex':style.usetex}),plt.ioff():
            for c in result.curves:
                if not any(_selected(c.region,c.flow,op,self) for op in c.observables): continue
                operators = tuple(op for op in c.observables if self.observables is None or op in self.observables)
                times = c.flow_times
                if self.flow_times is None:
                    times = tuple(times[i] for i in np.unique(np.linspace(0,len(times)-1,min(self.max_times,len(times)),dtype=int)))
                else:
                    if set(self.flow_times)-set(times): raise PlottingError('selected joint plot time was not fitted')
                    times = tuple(t for t in times if t in self.flow_times)
                figure = plt.figure(FigureClass=PlotFigure,figsize=style.panel_size,layout='constrained')
                axis = figure.add_subplot()
                xx = np.linspace(*c.domain,200)
                scale = xx**2 if self.normalized else 1.
                # Drawing bands only needs the small parameter covariance.
                # A disposable private store prevents each display-grid point
                # from expanding the complete upstream derivative graph.
                local_parameters = gv.gvar_factory()(gv.mean(c.parameters), source_covariance(c.parameters))
                # Gauge theories and theories without a weak-coupling expansion share the figure style; only the
                # reference curves differ (loop orders, or the theory's own exact curves).
                free = (_TheoryFreeFigure(r'g^2_{\mathrm{GF}}', 't', None, r'\beta_{\mathrm{GF}}')
                        if callable(result.theory) else _TheoryFreeFigure.of(result.theory))
                low = zero = None
                floor, perturbative, banded = np.inf, [], {}
                path, operator_handles = None, []
                for index, t in enumerate(times if self.show_finite_spacing else ()):
                    color = free.time_color(index)
                    for position,op in enumerate(operators):
                        j = c.observables.index(op)
                        selected = np.array(c.point_times)==t
                        if c.point_observables:
                            selected &= np.asarray(c.point_observables)==op
                        indices = np.flatnonzero(selected)
                        x = np.array(c.coordinates)[indices]; y = np.array(c.values)[indices]
                        # Finite-spacing lines span their own observed support.
                        # Only the continuum band uses the intersection across
                        # all times/operators; neither line extrapolates data.
                        finite_x = np.linspace(min(gv.mean(x)), max(gv.mean(x)), 200)
                        finite_scale = finite_x**2 if self.normalized else 1.
                        _band_only(axis,finite_x,c.bound.evaluate(finite_x,np.asarray(1/t),local_parameters,op)/finite_scale,color,
                                   free.time_label(t) if position == 0 else '_nolegend_')
                        if self.show_data:
                            if self.normalized: y = y/x**2
                            floor = min(floor, float(np.min(gv.mean(y))))
                            shown = display_indices(np.asarray(gv.mean(x)), thin=self.thin, max_points=self.max_points)
                            axis.errorbar(np.asarray(gv.mean(x))[shown],np.asarray(gv.mean(y))[shown],
                                          xerr=np.asarray(gv.sdev(x))[shown],yerr=np.asarray(gv.sdev(y))[shown],color=color,
                                          mfc=color,fmt=_MARKERS[j % len(_MARKERS)],markersize=style.marker_size,capsize=2)
                if len(operators)>1 and self.show_finite_spacing:
                    for op in operators:
                        j = c.observables.index(op)
                        operator_handles += axis.plot([], [], color='.35', linestyle=('-', '--', ':', '-.')[j % 4],
                                  marker=_MARKERS[j % len(_MARKERS)], label=op)
                if self.show_continuum:
                    labels = self.continuum_labels or ('_nolegend_', 'continuum', '_nolegend_')
                    floor = min(floor, _band_only(axis,xx,c.bound.evaluate(xx,np.asarray(0.),local_parameters)/scale,_CONTINUUM,labels[1]))
                    if not self.normalized:
                        low, zero, extended = _extensions(axis, c, local_parameters, (labels[0], labels[2]))
                        floor = min(floor, extended)
                        if self.flow_arrows:
                            path = _continuum_path(c, local_parameters, low, zero)
                limits = axis.get_xlim(),axis.get_ylim()
                if not callable(result.theory):
                    # A theory without a weak-coupling expansion: its exact reference curves instead of loop orders.
                    if self.normalized:
                        raise PlottingError('beta/g^4 is a perturbative normalization and is not defined for this theory')
                    fitted = _fitted_expansion(c, local_parameters, result.theory, self.expansion_range)
                    for order,label,xref,yref in result.theory.reference_curves(self.perturbative_range or (max(0.,limits[0][0]),limits[0][1]),**fitted):
                        yref = np.asarray(yref)
                        band = None
                        if yref.dtype == object:          # built from fitted coefficients: a band with its central value
                            mean, sigma = np.asarray(gv.mean(yref),dtype=float), standard_deviations([yref])[0]
                            band = axis.fill_between(xref,mean-sigma,mean+sigma,color='.5',alpha=_BAND,linewidth=0)
                            yref = mean
                        line, = axis.plot(xref,yref,color='.3',linestyle={1:':',2:'--',3:'-',4:(0,(5,1.5,1,1.5,1,1.5))}[order],label=label,
                                          linewidth=_CENTRAL if band is not None else style.line_width,
                                          marker='o' if len(xref)==1 else None)
                        perturbative.append(line)
                        if band is not None:
                            banded[line] = (band, line)       # legend entry shows the band and its central value
                # A fitted channel whose scheme carries its own expansion (e.g. the running mass, whose beta function
                # is gamma_m) draws that expansion; the gauge beta function does not describe it.
                from ..theory.coupling_schemes import coupling_scheme
                schemes = {coupling_scheme(op) for op in operators}
                own = schemes.pop() if len(schemes) == 1 else None
                own = own if hasattr(own, 'perturbative') else None
                if own is not None and self.normalized:
                    raise PlottingError(f'beta/g^4 is not defined for the {own.name} channel')
                from ._perturbative import known_loops, loop_label, loop_linestyle
                for loop in known_loops(result.theory, self.perturbative_loops) if callable(result.theory) else ():
                    if own is not None and loop > own.known_loops:
                        continue
                    xref = np.linspace(*(self.perturbative_range or (max(0.,limits[0][0]),limits[0][1])),200)
                    yref = (own.perturbative(xref, loops=loop, nc=result.theory.nc) if own is not None else
                            result.theory.over_g4(xref,loops=loop) if self.normalized else result.theory(xref,loops=loop))
                    # Below the fits' central lines (zorder 2), above their bands (1): the continuum's extension
                    # toward g^2 = 0 runs along the loop curves and stays visible.
                    line, = axis.plot(xref,yref,color='.3',linestyle=loop_linestyle(loop),label=loop_label(loop),
                                      linewidth=style.line_width,zorder=1.5)
                    perturbative.append(line)
                axis.set_xlim(limits[0]);axis.set_ylim(limits[1])
                _theory_free_finish(axis, style, legend, free, low, zero, floor, perturbative, banded,
                                    self.continuum_labels or (), self.text_corner, path, self.flow_arrows,
                                    operator_handles)
                if self.normalized:
                    axis.set_ylabel(self.default_ylabel, fontsize=style.label_size)
                figures[f'{c.region}-{c.flow}-{c.observable}']=figure
        if not figures: raise PlottingError('no selected joint curves')
        return FigureCollection(figures)


@dataclass(frozen=True,kw_only=True)
class JointOneLoopNormalizedBetaVsCoupling(JointBetaVsCoupling):
    normalized: ClassVar[bool] = True
    default_ylabel: ClassVar[str] = r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$'
