"""Before/after figures for finite-volume slope pooling.

The figures pool in numpy from the per-coupling infinite-volume fits (means and
one batched covariance per bare coupling), so they never build lineage-heavy
gvars and never feed anything back into the pipeline. They work on pooled and
unpooled results alike: ``channel.fits`` always holds the unpooled fits.

The pooling algebra and its sources are in ``stages/fv_pooling.py``. The
perturbative reference curves come from ``theory.PerturbativeBetaFunction``
(Artz et al., arXiv:1905.00882, Eqs. 74, 75, 90; Larin and Vermaseren,
hep-ph/9302208, Eq. 9); see docs/perturbative-references.md.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from ..stages.fv_pooling import FiniteVolumePooling
from ..stages.iv import InfiniteVolumeResult
from .collection import FigureCollection
from .plots import Plot
from .style import PlotStyle
from ._perturbative import known_loops, loop_label, loop_linestyle

if TYPE_CHECKING:
    from ..coupling import RunningCoupling

BEFORE, AFTER = "#2a78d6", "#eb6834"


@dataclass(frozen=True)
class _Layout:
    flow: str
    observable: str
    volumes: tuple[str, ...]
    bares: tuple
    channels: tuple


@dataclass(frozen=True, kw_only=True)
class _PoolingPlot(Plot):
    source: InfiniteVolumeResult | None = None
    pooling: FiniteVolumePooling | None = None
    flows: Sequence[str] | None = None
    observables: Sequence[str] | None = None

    def result(self, coupling: RunningCoupling) -> InfiniteVolumeResult:
        result = self.source if self.source is not None else coupling.infinite_volume_result
        if not isinstance(result, InfiniteVolumeResult):
            raise PlottingError("call coupling.extrapolate_infinite_volume(...) before plotting finite-volume pooling")
        if result.configuration.model.powers[0] != 0 or len(result.configuration.model.powers) != 2:
            raise PlottingError("finite-volume pooling figures need a constant plus one finite-volume power")
        return result

    def configuration(self, result: InfiniteVolumeResult) -> FiniteVolumePooling:
        return self.pooling or result.configuration.pooling or FiniteVolumePooling()

    def layouts(self, result: InfiniteVolumeResult) -> list[_Layout]:
        groups = defaultdict(list)
        for trajectory in result.trajectories:
            for channel in trajectory.channels:
                if (self.flows is None or channel.flow in self.flows) and (self.observables is None or channel.observable in self.observables):
                    groups[channel.flow, channel.observable, tuple(key.volume for key in channel.sources)].append(
                        (trajectory.key.identity[0], channel))
        if not groups:
            raise PlottingError("no infinite-volume channels match the flows/observables selection")
        return [_Layout(f, o, v, *map(tuple, zip(*sorted(items, key=lambda item: item[0]))))
                for (f, o, v), items in sorted(groups.items())]

    @staticmethod
    def reaching(config: FiniteVolumePooling, layout: _Layout, time: float) -> _Layout:
        """With common_times=False the stage pools each flow time over the couplings that reach it: the same
        subset of the layout here. With common times the layout is unchanged."""
        if config.common_times:
            return layout
        keep = [i for i, channel in enumerate(layout.channels) if any(item.flow_time == time for item in channel.fits)]
        return _Layout(layout.flow, layout.observable, layout.volumes, tuple(layout.bares[i] for i in keep),
                       tuple(layout.channels[i] for i in keep))


def _fits(layout: _Layout, times: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Means (n, T, 2) and covariances (n, 2T, 2T) of (intercept, slope); one evalcov per bare coupling."""
    means, covariances = [], []
    for channel in layout.channels:
        fits = {item.flow_time: item.fit for item in channel.fits}
        flat = [c for t in times for c in fits[t].coefficients]
        means.append(np.reshape(gv.mean(flat), (len(times), 2)))
        covariances.append(np.asarray(gv.evalcov(flat)))
    return np.array(means), np.array(covariances)


@dataclass(frozen=True)
class _Pooled:
    """Unpooled fit moments and the pooled linear map, ordered (coupling, time).

    Pooled: s*_t = M_t s_t + R_t z and g*_t = g_t + k_t (s*_t - s_t), with z shared across time as in
    the stage. Row (b, t) of each map touches only the (intercept, slope) of every coupling at the same
    time t, so ``lam[b, t, b']`` (2-vectors) and ``z[b, t]`` define it; covariance blocks between two
    couplings are einsum contractions, never dense (coupling x time x 2)^2 products."""

    means: np.ndarray        # (n, T, 2) unpooled intercept and slope means
    covariances: np.ndarray  # (n, T, 2, T, 2) per-coupling fit covariance
    g: np.ndarray            # (n, T) pooled intercept means
    s: np.ndarray            # (n, T) pooled slope means
    lam_g: np.ndarray        # (n, T, n, 2)
    lam_s: np.ndarray        # (n, T, n, 2)
    z_g: np.ndarray          # (n, T, n)
    z_s: np.ndarray          # (n, T, n)

    def block(self, a: str, b: str, i: int, j: int) -> np.ndarray:
        """Cov(a_i(t), b_j(t')) over times, for a, b in {'g', 's'} (pooled) or 'g0' (unpooled intercept)."""
        if a == b == "g0":
            return self.covariances[i, :, 0, :, 0] if i == j else np.zeros(self.covariances.shape[1:4:2])
        la, za = (self.lam_g, self.z_g) if a == "g" else (self.lam_s, self.z_s)
        lb, zb = (self.lam_g, self.z_g) if b == "g" else (self.lam_s, self.z_s)
        T = self.covariances.shape[1]
        out = np.zeros((T, T))
        for c in range(len(self.covariances)):  # couplings are independent: one fit covariance each
            out += np.einsum("ta,sb,tasb->ts", la[i, :, c], lb[j, :, c], self.covariances[c])
        return out + za[i] @ zb[j].T


def _pooled(config: FiniteVolumePooling, layout: _Layout, times: Sequence[float]) -> _Pooled:
    means, covariances = _fits(layout, times)
    n, T = len(layout.bares), len(times)
    if n < config.minimum_couplings:
        raise PlottingError(f"{layout.flow}/{layout.observable} {layout.volumes}: {n} bare couplings; pooling needs "
                            f"{config.minimum_couplings}")
    cov = covariances.reshape(n, T, 2, T, 2)
    lam_g, lam_s = np.zeros((n, T, n, 2)), np.zeros((n, T, n, 2))
    z_g, z_s = np.zeros((n, T, n)), np.zeros((n, T, n))
    g1, s1 = np.zeros((n, T)), np.zeros((n, T))
    for j in range(T):
        g, s = means[:, j, 0], means[:, j, 1]
        block = cov[:, j, :, j, :]
        k = block[:, 0, 1]/block[:, 1, 1]
        post = config.posterior(g, s, block[:, 1, 1])
        s1[:, j] = post.M @ s
        g1[:, j] = g + k*(s1[:, j] - s)
        lam_s[:, j, :, 1] = post.M
        lam_g[:, j, :, 1] = k[:, None]*(post.M - np.eye(n))
        lam_g[np.arange(n), j, np.arange(n), 0] = 1.
        z_s[:, j] = post.R
        z_g[:, j] = k[:, None]*post.R
    return _Pooled(means, cov, g1, s1, lam_g, lam_s, z_g, z_s)


def _figure(style: PlotStyle, columns: int, rows: int = 1):
    import matplotlib.pyplot as plt
    from ._display import PlotFigure

    figure = plt.figure(FigureClass=PlotFigure, figsize=(style.panel_size[0]*columns*.75, style.panel_size[1]*rows*.8),
                        layout="constrained")
    return figure, figure.subplots(rows, columns, squeeze=False)


@dataclass(frozen=True, kw_only=True)
class FiniteVolumePoolingSlopes(_PoolingPlot):
    """Finite-volume slope versus infinite-volume g² at one t/a²: each bare coupling's fit and the pooled posterior."""

    time: float = 5.0

    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> FigureCollection:
        result = self.result(coupling); config = self.configuration(result)
        figures = {}
        for layout in self.layouts(result):
            layout = self.reaching(config, layout, self.time)
            if len(layout.bares) < config.minimum_couplings:
                continue
            pooled = _pooled(config, layout, (self.time,))
            n = len(layout.bares)
            figure, axes = _figure(style, 1); axis = axes[0, 0]
            g = pooled.means[:, 0, 0]; dx = .006*np.ptp(g)
            axis.errorbar(g - dx, pooled.means[:, 0, 1], np.sqrt(pooled.covariances[:, 0, 1, 0, 1]), fmt="o", color=BEFORE,
                          markersize=style.marker_size + 1, capsize=0, elinewidth=1.2, label="per bare coupling")
            axis.errorbar(g + dx, pooled.s[:, 0], np.sqrt([pooled.block("s", "s", b, b)[0, 0] for b in range(n)]), fmt="s", color=AFTER,
                          markersize=style.marker_size + 1, capsize=0, elinewidth=1.2, label="pooled")
            axis.set_xlabel(r"$g^2_{\mathrm{GF}}$ (infinite volume)", fontsize=style.label_size)
            axis.set_ylabel(rf"slope of $(a/L)^{{{result.configuration.model.powers[1]}}}$", fontsize=style.label_size)
            axis.set_title(rf"{layout.flow}/{layout.observable}, $L/a$ {_sizes(layout)}, $t/a^2={self.time:g}$", fontsize=style.label_size)
            style.decorate(axis)
            if legend:
                axis.legend(frameon=False, fontsize=style.legend_size*.7)
            figures[f"{layout.flow}-{layout.observable}-{_sizes(layout, '-')}"] = figure
        return _collection(figures)


@dataclass(frozen=True, kw_only=True)
class FiniteVolumePoolingExtrapolations(_PoolingPlot):
    """g² versus (a/L)^p at one t/a², one panel per bare coupling: unpooled and pooled infinite-volume fits."""

    time: float = 5.0
    columns: int = 4

    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> FigureCollection:
        result = self.result(coupling); config = self.configuration(result)
        power = result.configuration.model.powers[1]
        figures = {}
        for layout in self.layouts(result):
            layout = self.reaching(config, layout, self.time)
            if len(layout.bares) < config.minimum_couplings:
                continue
            pooled = _pooled(config, layout, (self.time,))
            rows = -(-len(layout.bares)//self.columns)
            figure, axes = _figure(style, min(self.columns, len(layout.bares)), rows)
            for b, (axis, bare, channel) in enumerate(zip(axes.flat, layout.bares, layout.channels)):
                fit = next(item.fit for item in channel.fits if item.flow_time == self.time)
                x = np.asarray(fit.coordinates)**power
                grid = np.linspace(0, 1.1*x.max(), 60)
                before = pooled.covariances[b, 0, :, 0, :]
                after = np.array([[pooled.block(p, q, b, b)[0, 0] for q in ("g", "s")] for p in ("g", "s")])
                for mean, cov, color, label in ((pooled.means[b, 0], before, BEFORE, "per bare coupling"),
                                                ((pooled.g[b, 0], pooled.s[b, 0]), after, AFTER, "pooled")):
                    line = mean[0] + mean[1]*grid
                    error = np.sqrt(np.clip(cov[0, 0] + 2*grid*cov[0, 1] + grid**2*cov[1, 1], 0, None))
                    axis.fill_between(grid, line - error, line + error, color=color, alpha=.25, linewidth=0)
                    axis.plot(grid, line, color=color, linewidth=style.line_width, label=label)
                axis.errorbar(x, gv.mean(fit.values), gv.sdev(fit.values), fmt="o", color="0.25",
                              markersize=style.marker_size + 1, capsize=0, elinewidth=1.2, label="ensembles")
                axis.set_title(rf"$\beta={bare:g}$", fontsize=style.label_size*.8)
                axis.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
                style.decorate(axis)
            for axis in axes.flat[len(layout.bares):]:
                axis.axis("off")
            figure.supxlabel(rf"$(a/L)^{power}$", fontsize=style.label_size)
            figure.supylabel(rf"$g^2_{{\mathrm{{GF}}}}$, {layout.flow}/{layout.observable}, $t/a^2={self.time:g}$", fontsize=style.label_size)
            if legend:
                axes[0, 0].legend(frameon=False, fontsize=style.legend_size*.55)
            figures[f"{layout.flow}-{layout.observable}-{_sizes(layout, '-')}"] = figure
        return _collection(figures)


@dataclass(frozen=True, kw_only=True)
class FiniteVolumePoolingBeta(_PoolingPlot):
    """Infinite-volume beta along flow time, one band per bare coupling, unpooled and pooled.

    Panels: beta (all couplings), beta at weak coupling, beta/g^4 at weak coupling, and the
    pooled/unpooled beta error ratio; GF perturbation theory at ``perturbative_loops``."""

    times: tuple[float, float] = (4.0, 6.0)
    points: int = 41
    weak: float = 3.6
    perturbative_loops: tuple[int, ...] = (1, 2, 3, 4)

    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> FigureCollection:
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        result = self.result(coupling); config = self.configuration(result)
        derivative = result.configuration.derivative
        theory = coupling.perturbative_beta_function
        curves = defaultdict(list)  # (flow, observable) -> [(g0, beta0 mean/sd, g1, beta1 mean/sd)]
        for layout in self.layouts(result):
            if len(layout.bares) < config.minimum_couplings:
                continue
            fitted = sorted(set.intersection(*({item.flow_time for item in c.fits} for c in layout.channels)))
            support = sorted(layout.channels[0].support_times or layout.channels[0].flow_times)
            targets = [t for t in np.linspace(*self.times, self.points)]
            targets = sorted({min(support, key=lambda s: abs(s - t)) for t in targets})
            probe = derivative.apply(support, [gv.gvar(0., 1.) if t in fitted else None for t in support], flow_times=targets)
            if not probe.points:
                continue
            needed = sorted({t for p in probe.points for t in p.support_times})
            pooled = _pooled(config, layout, needed)
            n, T = len(layout.bares), len(needed)
            W = np.zeros((len(probe.points), T))
            for i, p in enumerate(probe.points):
                W[i, [needed.index(t) for t in p.support_times]] = p.weights
            at = [needed.index(p.flow_time) for p in probe.points]
            for b in range(n):
                for g, C, which in ((pooled.means[b, :, 0], pooled.block("g0", "g0", b, b), 0),
                                    (pooled.g[b], pooled.block("g", "g", b, b), 1)):
                    beta = W @ g; var = np.einsum("ij,jk,ik->i", W, C, W)
                    curves[layout.flow, layout.observable].append((which, layout.bares[b], g[at], beta, np.sqrt(var)))
        if not curves:
            raise PlottingError("no layout has enough bare couplings for pooling figures")
        figures = {}
        for (flow, observable), items in curves.items():
            figure, axes = _figure(style, 2, 2)
            panels = ((axes[0, 0], None, 0, r"$\beta_{\mathrm{GF}}$"), (axes[0, 1], self.weak, 0, r"$\beta_{\mathrm{GF}}$"),
                      (axes[1, 0], self.weak, 2, r"$\beta_{\mathrm{GF}}/g^4$"))
            for axis, limit, power, ylabel in panels:
                shown = [item for item in items if limit is None or item[2][0] < limit]
                for which, _, g, beta, error in shown:
                    y, e = beta/g**power, error/g**power
                    color = AFTER if which else BEFORE
                    axis.fill_between(g, y - e, y + e, color=color, alpha=.35, linewidth=0)
                    axis.plot(g, y, color=color, linewidth=.9)
                low, high = axis.get_xlim(); ylow, yhigh = axis.get_ylim()
                grid = np.linspace(max(low, 1e-3), high, 300)
                for loops in known_loops(theory, self.perturbative_loops):
                    dash = loop_linestyle(loops, alternate=True)
                    value = np.asarray(theory.over_g4(grid, loops=loops) if power == 2 else theory(grid, loops=loops))
                    axis.plot(grid, value, linestyle=dash, color="0.3", linewidth=1, label=loop_label(loops, "GF "))
                axis.set_xlim(low, high); axis.set_ylim(ylow, yhigh)
                axis.set_xlabel(r"$g^2_{\mathrm{GF}}$", fontsize=style.label_size)
                axis.set_ylabel(ylabel, fontsize=style.label_size)
                style.decorate(axis)
            axis = axes[1, 1]
            pairs = defaultdict(dict)
            for which, bare, g, beta, error in items:
                pairs[bare][which] = (g, error)
            for bare, pair in pairs.items():
                axis.plot(pair[0][0], pair[1][1]/pair[0][1], color=AFTER, linewidth=style.line_width)
            axis.axhline(1, color="0.3", linewidth=.8)
            axis.set(xscale="log", ylim=(0, 1.1))
            axis.set_xlabel(r"$g^2_{\mathrm{GF}}$", fontsize=style.label_size)
            axis.set_ylabel(r"$\delta\beta$ pooled / unpooled", fontsize=style.label_size)
            style.decorate(axis)
            figure.suptitle(rf"{flow}/{observable}, $t/a^2$ {self.times[0]:g}--{self.times[1]:g}", fontsize=style.label_size)
            if legend:
                handles = [Patch(color=BEFORE, alpha=.5, label="per bare coupling"), Patch(color=AFTER, alpha=.5, label="pooled"),
                           *[Line2D([], [], linestyle=loop_linestyle(l, alternate=True), color="0.3", label=loop_label(l, "GF "))
                             for l in known_loops(theory, self.perturbative_loops)]]
                axes[0, 0].legend(handles=handles, frameon=False, fontsize=style.legend_size*.6)
            figures[f"{flow}-{observable}"] = figure
        return _collection(figures)


def _sizes(layout: _Layout, separator: str = "/") -> str:
    return separator.join(sorted((volume.split("l")[1] for volume in layout.volumes), key=int))


def _collection(figures: dict) -> FigureCollection:
    if not figures:
        raise PlottingError("no layout has enough bare couplings for pooling figures")
    return FigureCollection(figures)
