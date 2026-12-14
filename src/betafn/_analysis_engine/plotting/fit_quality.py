"""Chiral/volume fit-quality plots and conditional post-pooling predictive checks.

GLS: Aitken, DOI:10.1017/S0370164600014346; E[chi²]=N-p for these
unregularized linear fits. Correlated-fit context: Bruno/Sommer,
DOI:10.1016/j.cpc.2022.108643.
Posterior predictive discrepancy: Gelman, Meng & Stern, Statistica Sinica
6 (1996) 733–807 (with discussion), Secs. 2.2–2.4, Eq. (7), https://www3.stat.sinica.edu.tw/statistica/j6n4/j6n41/j6n41.htm .
For known Gaussian observation covariance, replicate discrepancy is chi²_N.
We integrate its survival probability over the actual pooling quadrature
mixture, rather than call a nominal chi² survival function on pooled residuals.
Trend coordinates and observation covariance are held fixed, matching the
pooling model. Q_pp is a posterior predictive probability, not a uniform-null
frequentist Q. Display grouping/dual axes are user-requested toolkit choices.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import ClassVar, TYPE_CHECKING

import gvar as gv
import numpy as np
from scipy.special import gammaincc

from ..core.errors import PlottingError
from ..core.uncertainty import standard_deviations
from ..stages.chiral import ChiralResult
from ..stages.iv import InfiniteVolumeResult
from .plots import Plot
from .style import PlotStyle
from .types import TimeRange
from .collection import FigureCollection
from ._sampling import display_indices, validate_thinning

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..stages.fv_pooling import PooledSlopes
    from ..fitting.polynomial import PolynomialFit
    from ..coupling import RunningCoupling


@dataclass(frozen=True)
class PredictiveQuality:
    """Posterior mean observed discrepancy / N, Q_pp, and its Monte Carlo SE."""
    normalized_discrepancy: np.ndarray
    q_value: np.ndarray
    q_error: np.ndarray


def _root(matrix: np.ndarray) -> np.ndarray:
    eigenvalues, vectors = np.linalg.eigh((matrix + matrix.T)/2)
    tolerance = 128*len(matrix)*np.finfo(float).eps*max(np.max(np.abs(eigenvalues)), 1e-300)
    if np.min(eigenvalues) < -tolerance:
        raise PlottingError("pooling posterior covariance is not positive semidefinite")
    return vectors * np.sqrt(np.maximum(eigenvalues, 0.))


def posterior_predictive_quality(
    slope: np.ndarray, variance: np.ndarray, minimum_chi2: np.ndarray,
    observations: np.ndarray, posterior: PooledSlopes, *, draws: int, seed: int,
) -> PredictiveQuality:
    """Exact mixture sampling; Gaussian volume GLS sufficient statistics.

    For theta=(g,s), D(y,theta)=chi²_min +
    (theta-theta_hat)^T Cov(theta_hat)^-1 (theta-theta_hat).
    E[D(y_rep,theta)|theta]=N and Q_pp=E_post[chi²_N.sf(D(y,theta))].
    The left-axis discrepancy expectation is analytic in mixture moments.
    """
    slope = np.asarray(slope)
    variance = np.asarray(variance)
    n = len(slope)
    weights = posterior.component_weights
    if weights is None:
        raise PlottingError("pooling posterior components are required")
    slope_means = posterior.component_means
    slope_covariances = posterior.component_covariances
    if np.any(variance<=0):
        raise PlottingError("pooling quality needs positive slope variances")
    rng = np.random.default_rng(seed)
    component = rng.choice(len(weights), draws, p=weights)
    sampled_slopes = np.empty((draws, n))
    expected = np.zeros(n)
    for j, weight in enumerate(weights):
        if not weight:
            continue
        chosen = np.flatnonzero(component == j)
        if len(chosen):
            sampled_slopes[chosen] = slope_means[j] + rng.normal(size=(len(chosen), n)) @ _root(slope_covariances[j]).T
        expected += weight*((slope_means[j]-slope)**2+np.diag(slope_covariances[j]))/variance
    # Orthogonal Gaussian GLS coordinates eliminate the intercept exactly:
    # dg = Cov(g,s)/Var(s)*ds + sqrt(Var(g|s))*z, hence the
    # coefficient Mahalanobis term is ds²/Var(s) + z². The intercept/slope
    # correlation is accounted for algebraically, not set to zero.
    discrepancy = (minimum_chi2 + (sampled_slopes-slope)**2/variance
                   + rng.normal(size=(draws,n))**2)
    tails = gammaincc(np.asarray(observations)[None,:]/2, discrepancy/2)
    return PredictiveQuality((minimum_chi2+1+expected)/observations,
                             np.mean(tails, axis=0),
                             np.std(tails, axis=0, ddof=1)/np.sqrt(draws))



def _slope_statistics(fits: list[PolynomialFit]) -> tuple[np.ndarray, np.ndarray]:
    """Coefficient means and slope variances, in bounded sparse batches.

    Orthogonalization already accounts for intercept/slope correlation, so no
    full coefficient covariance needs to be evaluated for this diagnostic.
    """
    means = np.asarray([[gv.mean(v) for v in fit.coefficients] for fit in fits])
    variance = np.zeros(len(fits))
    for start in range(0, len(fits), 32):
        slopes = [fit.coefficients[1] for fit in fits[start:start+32]]
        sigma = standard_deviations((slopes,))[0]
        variance[start:start+len(slopes)] = sigma*sigma
    return means, variance


@dataclass(frozen=True, kw_only=True)
class _FitQuality(Plot):
    source: ChiralResult | InfiniteVolumeResult | None = None
    variations: tuple[ChiralResult | InfiniteVolumeResult, ...] = ()
    variation_labels: tuple[str, ...] | None = None
    times: TimeRange | None = None
    window: TimeRange | None = None  # analysis window: shaded; the off-scale note counts only these flow times
    couplings: tuple[float, ...] | None = None
    volumes: tuple[str | int, ...] | None = None
    flows: tuple[str, ...] | None = None
    observables: tuple[str, ...] | None = None
    thin: bool = True
    max_points: int = 24
    q_limits: tuple[float, float] = (0., 1.01)
    default_xlabel: ClassVar[str] = r"$t/a^2$"
    default_ylabel: ClassVar[str] = r"$\chi^2/E[\chi^2]$"
    stage: ClassVar[str]

    def __post_init__(self) -> None:
        validate_thinning(self.thin, self.max_points)
        for name in ("variations","variation_labels","couplings","volumes","flows","observables"):
            value = getattr(self,name)
            if value is not None:
                if isinstance(value,(str,bytes)):
                    raise PlottingError(f"{name} requires a sequence")
                object.__setattr__(self,name,tuple(value))
        from ._selection import _time_bounds
        for name in ("times", "window"):
            if getattr(self, name) is not None:
                _time_bounds(getattr(self, name))
        if len(self.q_limits) != 2 or not np.all(np.isfinite(self.q_limits)) or not 0 <= self.q_limits[0] < self.q_limits[1] <= 1.01:
            raise PlottingError("q_limits must increase within [0,1.01]")
        if self.variation_labels is not None and len(self.variation_labels) != 1+len(self.variations):
            raise PlottingError("variation_labels must name the source and every variation")

    def report(self) -> str:
        return (
            f"{self.stage} fit quality versus t/a²: GLS chi²/E[chi²], E=N-p, and Q.\n"
            f"analysis window: {self.window or 'none'} (shaded; the off-scale note counts flow times inside it)\n"
            "Zero-degree-of-freedom fits are explicitly unassessed.\n"
            "GLS: Aitken, https://doi.org/10.1017/S0370164600014346; "
            "correlated-fit context: Bruno/Sommer, https://doi.org/10.1016/j.cpc.2022.108643.\n"
            "When pooling is active, separate figures use posterior mean D_obs/N and "
            "Q_pp=E_post[chi²_N.sf(D_obs)], conditional on estimated covariance and trend coordinates. "
            "The actual quadrature mixture is sampled; Q_pp is not a uniform-null frequentist Q.\n"
            "Gelman, Meng & Stern (1996), Secs. 2.2–2.4, Eq. (7): "
            "https://www3.stat.sinica.edu.tw/statistica/j6n4/j6n41/j6n41.htm"
        )

    def _sources(self, coupling: RunningCoupling) -> tuple:
        source = self.source or getattr(coupling, self.stage+"_result", None)
        kind = ChiralResult if self.stage == "chiral" else InfiniteVolumeResult
        sources = (source, *self.variations)
        if any(not isinstance(item, kind) for item in sources):
            raise PlottingError(f"complete {self.stage} fits or pass their result as source")
        return sources

    def _series_label(self, index: int, result: ChiralResult | InfiniteVolumeResult, flow: str, observable: str) -> str:
        label = f"{flow}/{observable}"
        if self.variations:
            label += "; " + (self.variation_labels[index] if self.variation_labels is not None
                              else f"powers {result.configuration.model.powers}")
        return label

    def _time_selected(self, time: float) -> bool:
        from ._selection import _time_bounds
        low, high = _time_bounds(self.times)
        return low <= time <= high

    def _selected(self, key: object, channel: object) -> bool:
        if self.couplings is not None and float(key.identity[0]) not in self.couplings:
            return False
        if self.volumes is not None:
            from ..stages.tree_level import LatticeGeometry
            if not any(key.volume == volume or isinstance(volume,int) and
                       LatticeGeometry.parse(key.volume).extents[0] == volume for volume in self.volumes):
                return False
        return ((self.flows is None or channel.flow in self.flows)
                and (self.observables is None or channel.observable in self.observables))

    def _draw(self, rows: list, title: str, *, style: PlotStyle, legend: bool,
              posterior: bool = False, markers: dict | None = None) -> Figure:
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        from ._quality_axes import (CHI2_COLOR, CHI2_GID, CHI2_LINE, Q_COLOR, Q_GID, Q_LINE, finish_quality_axes,
                                    legend_entries, marker, off_scale_note, place_text, quality_axes)
        from ._selection import _time_bounds
        from .processing import _escape
        figure = plt.figure(FigureClass=PlotFigure, figsize=style.panel_size, layout="constrained")
        left = figure.add_subplot()
        right = quality_axes(left)
        series = []
        for index, (label, times, ratios, qs) in enumerate(rows):
            symbol = markers[label] if markers is not None else marker(index)
            positions = display_indices(np.asarray(times), thin=self.thin, max_points=self.max_points)
            line, = left.plot(times, ratios, color=CHI2_COLOR, linestyle=CHI2_LINE, marker=symbol, markevery=positions,
                              markersize=style.marker_size, linewidth=style.line_width, markerfacecolor="none")
            line.set_gid(f"{CHI2_GID}-{index}")
            line, = right.plot(times, qs, color=Q_COLOR, linestyle=Q_LINE, marker=symbol, markevery=positions,
                               markersize=style.marker_size, linewidth=style.line_width, clip_on=False,
                               markerfacecolor="none")
            line.set_gid(f"{Q_GID}-{index}")
            series.append((_escape(label, usetex=style.usetex), symbol))
        if self.window is not None:
            low, high = _time_bounds(self.window)
            times = np.concatenate([np.asarray(row[1], float) for row in rows]) if rows else np.empty(0)
            if len(times):
                left.axvspan(max(low, times.min()), min(high, times.max()), color=".92", zorder=0, linewidth=0)
        chi2_label = r"$\langle D_{\rm obs}\rangle_{\rm post}/E[D_{\rm rep}]$" if posterior else self.default_ylabel
        q_label = r"$Q_{\rm pp}$" if posterior else r"$Q$"
        finish_quality_axes(left, right, style, chi2_label=chi2_label, q_label=q_label, q_limits=self.q_limits)
        left.set_xlabel(self.default_xlabel, fontsize=style.label_size)
        left.set_title(_escape(title, usetex=style.usetex), fontsize=style.label_size*.65)
        if legend:
            handles, labels = legend_entries(series, chi2_name="Discrepancy" if posterior else r"$\chi^2/E$",
                                             q_name="Predictive $Q$" if posterior else "$Q$")
            figure.legend(handles, labels, loc="outside lower center",
                          ncols=min(3, len(labels)), frameon=False, fontsize=style.legend_size*.65)
        unassessed = sum(int(np.count_nonzero(~np.isfinite(row[2]))) for row in rows)
        notes = [self._off_scale(rows, r"$D/E[D]$" if posterior else r"$\chi^2/E$")]
        if unassessed:
            notes.append(f"{unassessed} fit-times: quality unassessed (E=0)")
        place_text(left, right, "\n".join(note for note in notes if note), style)
        return figure

    def _off_scale(self, rows: list, symbol: str = r"$\chi^2/E$") -> str:
        """Flow times (in the window, if set) where any curve exceeds the fixed [0, 2] axis."""
        from ._quality_axes import off_scale_note
        from ._selection import _time_bounds
        return off_scale_note([(row[1], row[2]) for row in rows], symbol, _time_bounds(self.window))

    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> FigureCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        sources = self._sources(coupling)
        groups = defaultdict(list)
        for index, result in enumerate(sources):
            entries = result.ensembles if self.stage == "chiral" else result.trajectories
            for entry in entries:
                for channel in entry.channels:
                    if not self._selected(entry.key, channel):
                        continue
                    fits = [item for item in channel.fits if self._time_selected(item.flow_time)]
                    if not fits:
                        continue
                    name = f"beta-{entry.key.coupling}" + (f"-{entry.key.volume}" if self.stage == "chiral" else "")
                    label = self._series_label(index, result, channel.flow, channel.observable)
                    times = np.array([item.flow_time for item in fits])
                    ratios = [item.fit.chi2/item.fit.dof if item.fit.dof>0 else np.nan for item in fits]
                    qs = [item.fit.q_value if item.fit.q_value is not None else np.nan for item in fits]
                    groups[name].append((label, times, ratios, qs))
        if not groups:
            raise PlottingError("no fitted channels match the fit-quality selection")
        # Reserve identities before display filtering, keeping channel/model
        # markers unchanged when times, bare couplings or operators are hidden.
        labels = sorted({self._series_label(i, result, channel.flow, channel.observable)
                         for i,result in enumerate(sources)
                         for entry in (result.ensembles if self.stage=="chiral" else result.trajectories)
                         for channel in entry.channels})
        from ._quality_axes import marker
        markers = {label: marker(i) for i, label in enumerate(labels)}
        with mpl.rc_context({"text.usetex":style.usetex}), plt.ioff():
            figures = {name:self._draw(rows, f"{self.stage.replace('_',' ')}: {name}"
                                      + (" (pre-pooling GLS)" if self.stage=="infinite_volume" else ""),
                                      style=style, legend=legend, markers=markers) for name,rows in groups.items()}
            if self.stage == "infinite_volume" and self.post_pooling:
                self._post_figures(sources, figures, style=style, legend=legend, markers=markers)
        return FigureCollection(figures)


@dataclass(frozen=True, kw_only=True)
class ChiralFitQuality(_FitQuality):
    """Dual-axis quality versus t/a², one figure per bare coupling and geometry."""
    stage: ClassVar[str] = "chiral"


@dataclass(frozen=True, kw_only=True)
class InfiniteVolumeFitQuality(_FitQuality):
    """GLS quality, plus separate posterior-predictive figures when pooling is on."""
    stage: ClassVar[str] = "infinite_volume"
    post_pooling: bool = True
    predictive_draws: int = 2048
    seed: int = 20261029

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.post_pooling, bool):
            raise PlottingError("post_pooling must be bool")
        if isinstance(self.predictive_draws,bool) or not isinstance(self.predictive_draws,int) or self.predictive_draws < 128:
            raise PlottingError("predictive_draws must be an integer >=128")
        if isinstance(self.seed,bool) or not isinstance(self.seed,int) or self.seed<0:
            raise PlottingError("seed must be a nonnegative integer")
        if self.volumes is not None:
            raise PlottingError("select fitted volumes on the infinite-volume analysis configuration")

    def report(self) -> str:
        return (super().report()
                + f"\npost_pooling={self.post_pooling}; predictive_draws={self.predictive_draws}; "
                + f"seed={self.seed}; worst-case Monte Carlo SE <= {0.5/np.sqrt(self.predictive_draws):.4g}")

    def _post_figures(self, sources: tuple, figures: dict, *, style: PlotStyle, legend: bool, markers: dict) -> None:
        from .fv_pooling import FiniteVolumePoolingSlopes
        groups = defaultdict(list)
        for index,result in enumerate(sources):
            if result.configuration.pooling is None or result.pooling is None:
                continue
            selector = FiniteVolumePoolingSlopes(source=result, flows=self.flows, observables=self.observables)
            for layout in selector.layouts(result):
                records = next((item for item in result.pooling.layouts
                                if (item.flow,item.observable,item.volumes) ==
                                (layout.flow,layout.observable,layout.volumes)), None)
                if records is None:
                    continue
                times = [time for time in records.times if self._time_selected(time)]
                if not times:
                    continue
                tables = [{item.flow_time:item.fit for item in channel.fits} for channel in layout.channels]
                means, variance = zip(*[_slope_statistics([table[t] for t in times]) for table in tables])
                means, variance = np.asarray(means), np.asarray(variance)
                ratios, qs = [], []
                for j,time in enumerate(times):
                    selected = [table[time] for table in tables]
                    post = result.configuration.pooling.posterior(means[:,j,0], means[:,j,1],
                                    variance[:,j], retain_components=True)
                    diagnostic = posterior_predictive_quality(
                        means[:,j,1], variance[:,j], np.array([fit.chi2 for fit in selected]),
                        np.array([len(fit.coordinates) for fit in selected]), post,
                        draws=self.predictive_draws, seed=self.seed)
                    ratios.append(diagnostic.normalized_discrepancy); qs.append(diagnostic.q_value)
                for k,bare in enumerate(layout.bares):
                    if self.couplings is not None and float(bare) not in self.couplings:
                        continue
                    label = self._series_label(index, result, layout.flow, layout.observable)
                    groups[f"beta-{bare}-post-pooling"].append(
                        (label,np.asarray(times),np.asarray(ratios)[:,k],np.asarray(qs)[:,k]))
        for name,rows in groups.items():
            figures[name] = self._draw(rows, f"Post-pooling predictive check: {name.split('-post')[0]}",
                                      style=style, legend=legend, posterior=True, markers=markers)
