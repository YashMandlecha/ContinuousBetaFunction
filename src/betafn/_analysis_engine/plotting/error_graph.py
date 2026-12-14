"""gprof-style picture of the blinded alpha_s variance flow.

Left: an alluvial call graph. Every strand is one source -> component -> input
-> alpha_s path of the AlphaErrorGraph; it keeps its source's color all the way
to the result, so each node shows what it is made of. Widths are |allocation|;
hatched strands are negative (anticorrelated) covariance terms. Right: the
ensemble map (bubble area = share, one bubble per ensemble) and the flat
profile (largest leaves, split by the component they feed, with cumulative
share). Only shares of the working variance are drawn, never a value.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from .plots import Plot
from .style import PlotStyle
from .lambda_parameter import _COLORS as _REGION_COLORS

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..coupling import RunningCoupling
    from ..strong_coupling.graph import AlphaErrorGraph

_INK, _MUTED, _BAR = '#222222', '#666666', '#3A3A3A'
_SOURCE_COLORS = {'model-prior': '#4D4D4D', 'model-spread': '#9A9A9A', 'unresolved': '#7A7A7A',
                  'normalization': '#7B6F9D',
                  'model-mixture': '#8C6D31', 'scale-data': '#C9A227', 'external': '#B5B58C',
                  'systematic': '#C8C8C8', 'input': '#5F7F8F'}
_COLUMNS = {'model-prior': 0, 'model-spread': 0, 'ensemble-group': 0, 'unresolved': 0,
            'normalization': 0,
            'region': 1, 'model-mixture': 1, 'scale-data': 1, 'external': 1,
            'input': 2, 'propagation': 3, 'systematic': 3, 'result': 4}
_KIND_ORDER = ('model-prior', 'model-spread', 'normalization', 'unresolved', 'ensemble-group',
               'region', 'model-mixture', 'scale-data', 'external', 'input', 'propagation', 'systematic', 'result')


@dataclass(frozen=True, kw_only=True)
class AlphaErrorFlow(Plot):
    """Variance-flow figure for ``strong_coupling.AlphaErrorGraph``."""
    source: AlphaErrorGraph
    profile_rows: int = 16
    figure_size: tuple[float, float] = (21., 11.5)

    def __post_init__(self) -> None:
        from ..strong_coupling.graph import AlphaErrorGraph
        if not isinstance(self.source, AlphaErrorGraph):
            raise PlottingError('pass an AlphaErrorGraph as source')
        if type(self.profile_rows) is not int or self.profile_rows < 1:
            raise PlottingError('profile_rows must be a positive integer')

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle, legend: bool) -> Figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from ._display import PlotFigure
        graph = self.source
        text = _Text(style)
        colors = _colors(graph, coupling)
        with mpl.rc_context({'text.usetex': style.usetex, 'hatch.linewidth': .6}), plt.ioff():
            fig = plt.figure(FigureClass=PlotFigure, figsize=self.figure_size, layout='constrained')
            outer = fig.add_gridspec(1, 2, width_ratios=(1.8, 1.))
            flow = fig.add_subplot(outer[0])
            right = outer[1].subgridspec(2, 1, height_ratios=(1.05, 1.))
            _alluvial(flow, graph, colors, text)
            _ensemble_map(fig.add_subplot(right[0]), graph, colors, text)
            _flat_profile(fig.add_subplot(right[1]), graph, colors, text, self.profile_rows, legend)
            return fig


class _Text:
    """Typography derived from the shared style, scaled for a dense figure."""

    def __init__(self, style: PlotStyle):
        self.style = style
        self.small, self.body, self.head = .5*style.tick_size, .6*style.tick_size, .72*style.label_size

    def __call__(self, value: str) -> str:
        from .processing import _escape
        # Graph labels may already hold TeX math; escape only plain text.
        return value if '$' in value else _escape(value, usetex=self.style.usetex)

    def percent(self, fraction: float, digits: int = 1) -> str:
        sign = r'\%' if self.style.usetex else '%'
        value = 100*fraction
        if abs(value) < .5*10**-digits and value != 0:
            return ('$<$' if self.style.usetex else '<') + f'{10**-digits:.{digits}f}{sign}'
        return f'{value:.{digits}f}{sign}'


def _bare(key: str) -> Decimal:
    return Decimal(key.split('/')[-1].replace('p', '.'))


def _colors(graph, coupling) -> dict[str, tuple]:
    from matplotlib.colors import to_rgb
    from ._colors import distinct_colors
    groups = sorted((n for n in graph.nodes if n.kind == 'ensemble-group'), key=lambda n: _bare(n.key))
    encoded = dict(coupling.plot_encodings.bare_couplings) if coupling is not None else {}
    fallback = distinct_colors(max(len(groups), 1))
    out = {}
    for i, n in enumerate(groups):
        out[n.key] = tuple(encoded.get(_bare(n.key), fallback[i]))
    for n in graph.nodes:
        if n.kind == 'ensemble':
            out[n.key] = out[graph.parents(n.key)[0].parent]
        elif n.key not in out:
            out[n.key] = to_rgb(_SOURCE_COLORS.get(n.kind, _BAR))
    return out


def _strands(graph) -> dict[tuple[str, ...], float]:
    """Paths with ensembles folded into their bare-coupling groups."""
    folded: dict[tuple[str, ...], float] = defaultdict(float)
    for p in graph.paths:
        keys = p.keys
        node = graph.node(keys[0])
        if node.kind == 'ensemble':
            keys = (graph.parents(keys[0])[0].parent, *keys[1:])
        folded[keys] += p.allocation
    floor = 1e-7*graph.total_variance
    return {k: v for k, v in folded.items() if abs(v) > floor}


def _order(graph, strands) -> dict[str, tuple[int, float]]:
    used = {k for keys in strands for k in keys}
    def rank(n):
        kind = _KIND_ORDER.index(n.kind) if n.kind in _KIND_ORDER else len(_KIND_ORDER)
        if n.kind == 'ensemble-group':
            return (kind, -float(_bare(n.key)))
        if n.key.startswith('lambda/'):
            return (kind, float(n.attribute('lower')))
        if n.kind == 'region':
            return (kind, 1e9)
        return (kind, 0.)
    nodes = sorted((n for n in graph.nodes if n.key in used), key=rank)
    return {n.key: (_COLUMNS.get(n.kind, 1), i) for i, n in enumerate(nodes)}


def _spread_labels(targets: list[float], spacing: float, low: float, high: float) -> list[float]:
    """Move label centers apart (keeping order) inside [low, high]."""
    y = list(targets)
    for i in range(1, len(y)):
        y[i] = max(y[i], y[i-1] + spacing)
    if y and y[-1] > high:
        y[-1] = high
        for i in range(len(y)-2, -1, -1):
            y[i] = min(y[i], y[i+1] - spacing)
    return y


def _ribbon(ax, x0, top0, bottom0, x1, top1, bottom1, color, negative):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    m = (x0 + x1)/2
    vertices = [(x0, top0), (m, top0), (m, top1), (x1, top1), (x1, bottom1),
                (m, bottom1), (m, bottom0), (x0, bottom0), (x0, top0)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO,
             Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    patch = PathPatch(Path(vertices, codes), facecolor=(*color, .18 if negative else .5),
                      edgecolor=(*color, .9) if negative else 'none', linewidth=0,
                      hatch='////' if negative else None)
    ax.add_patch(patch)


def _alluvial(ax, graph, colors, text) -> None:
    from matplotlib.patches import FancyBboxPatch
    strands = _strands(graph)
    order = _order(graph, strands)
    total = graph.total_variance
    through: dict[str, float] = defaultdict(float)
    for keys, w in strands.items():
        for k in keys:
            through[k] += abs(w)
    columns: dict[int, list[str]] = defaultdict(list)
    for key, (column, rank) in sorted(order.items(), key=lambda kv: kv[1][1]):
        columns[column].append(key)
    scale = 1/max(sum(through[k] for k in keys) for keys in columns.values())
    gap = .012
    x = {0: 0., 1: 1.25, 2: 2.45, 3: 3.45, 4: 4.3}
    width = .055
    top: dict[str, float] = {}
    height: dict[str, float] = {}
    for column, keys in columns.items():
        y = 0.
        for k in keys:
            top[k], height[k] = y, through[k]*scale
            y += height[k] + gap
    # Slots on each node face, ordered by the neighbour's position, then origin.
    position = {k: top[k] + height[k]/2 for k in top}
    right: dict[str, list] = defaultdict(list)
    left: dict[str, list] = defaultdict(list)
    for keys, w in strands.items():
        for a, b in zip(keys, keys[1:]):
            right[a].append(((position[b], position[keys[0]]), keys, w))
            left[b].append(((position[a], position[keys[0]]), keys, w))
    slot: dict[tuple, tuple[float, float]] = {}
    for face, side in ((right, 'r'), (left, 'l')):
        for node, items in face.items():
            y = top[node]
            for _, keys, w in sorted(items, key=lambda item: item[0]):
                h = abs(w)*scale
                slot[side, node, keys] = (y, y + h)
                y += h
    for keys, w in strands.items():
        color = colors[keys[0]]
        for a, b in zip(keys, keys[1:]):
            t0, b0 = slot['r', a, keys]
            t1, b1 = slot['l', b, keys]
            _ribbon(ax, x[order[a][0]] + width/2, t0, b0, x[order[b][0]] - width/2, t1, b1, color, w < 0)
    labels: dict[int, list[tuple[float, str, str]]] = defaultdict(list)
    for key in top:
        node = graph.node(key)
        column = order[key][0]
        fill = colors[key] if column == 0 or node.kind in ('model-mixture', 'scale-data', 'external', 'systematic') else _BAR
        ax.add_patch(FancyBboxPatch((x[column] - width/2, top[key]), width, max(height[key], 1e-4),
                                    boxstyle='round,pad=0,rounding_size=0.008', facecolor=fill,
                                    edgecolor='white', linewidth=.6, zorder=3))
        label = text(node.label)
        if node.key == 'propagated':
            label = text('propagated') + '\n' + text('inputs')
        if node.key.startswith('lambda/'):
            label = (rf'$\Lambda$: {label}' + '\n' +
                     rf'$g^2\in[{float(node.attribute("lower")):.3g},\,{float(node.attribute("upper")):.3g}]$')
        labels[column].append((top[key] + height[key]/2, label, text.percent(node.allocation/total)))
    span = max(top[k] + height[k] for k in top)
    for column, items in labels.items():
        items.sort()
        size = text.small if column == 0 else text.body
        spacing = (.026 if column == 0 else .075)*size/text.body
        ys = _spread_labels([y for y, *_ in items], spacing, 0., span)
        flip = column == 0
        for (y0, label, share), y in zip(items, ys):
            anchor = x[column] + (-1 if flip else 1)*(width/2 + .03)
            ax.annotate(f'{label}  {share}' if not flip else f'{share}  {label}', (x[column] + (-1 if flip else 1)*width/2, y0),
                        xytext=(anchor, y), ha='right' if flip else 'left', va='center', fontsize=size, color=_INK,
                        bbox=None if flip else dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=.8),
                        arrowprops=dict(arrowstyle='-', color=_MUTED, linewidth=.5, shrinkA=0, shrinkB=0)
                        if abs(y - y0) > .004 else None, zorder=4)
    for column, title in ((0, 'continuum sources'), (1, 'components'), (2, 'inputs'), (3, 'budget'), (4, 'result')):
        ax.text(x[column], -.035, text(title), ha='center', va='bottom', fontsize=text.body, color=_MUTED)
    ax.text(x[0] - .05, span + .055,
            r'Strand width $=|\mathrm{Cov}(\delta_N,\delta\alpha_s)|$ as a share of the working $\mathrm{Var}(\alpha_s)$; '
            + text('color = originating source; hatched = negative (anticorrelated) term. Labels give the signed share.'),
            ha='left', va='top', fontsize=text.small, color=_MUTED)
    ax.set_xlim(-1.05, 5.25)
    ax.set_ylim(span + .07, -.06)
    ax.axis('off')
    ax.set_title(r'BLINDED $\alpha_s(M_Z)$ ' + text(f'variance flow   [blind ID {graph.blind_id}]'),
                 fontsize=text.head, color=_INK, loc='left')


def _ensemble_map(ax, graph, colors, text) -> None:
    ensembles = [n for n in graph.nodes if n.kind == 'ensemble']
    if not ensembles:
        ax.axis('off')
        ax.text(.5, .5, text('Continuum sources unresolved: pass sources= to resolve ensembles'),
                ha='center', va='center', fontsize=text.body, color=_MUTED, transform=ax.transAxes)
        return
    total = graph.total_variance
    bare = sorted({n.attribute('bare coupling') for n in ensembles}, key=lambda b: -float(_bare(b)))
    peak = max(max(n.allocation for n in ensembles), 1e-30)
    area = 520.     # points^2 for the largest ensemble; bubble AREA is proportional to share
    all_volumes=sorted({n.attribute('volume') for n in ensembles},
                       key=lambda v:int(v[1:].split('l')[0]))
    volume_column={v:i for i,v in enumerate(all_volumes)}
    sum_column=len(all_volumes)-.15
    for row, b in enumerate(bare):
        members = [n for n in ensembles if n.attribute('bare coupling') == b]
        volumes = sorted({n.attribute('volume') for n in members}, key=lambda v: int(v[1:].split('l')[0]))
        masses = sorted({n.attribute('mass') for n in members}, key=lambda m: float(m.replace('p', '.')))
        for volume in volumes:
            column=volume_column[volume]
            for k, mass in enumerate(masses):
                match = [n for n in members if (n.attribute('volume'), n.attribute('mass')) == (volume, mass)]
                if not match:
                    continue
                n = match[0]
                offset = (k - (len(masses) - 1)/2)*.28
                ax.scatter(column + offset, row, s=area*max(n.allocation, 0.)/peak, color=colors[n.key],
                           edgecolors='white', linewidths=.6, zorder=3)
                ax.scatter(column + offset, row, s=4, color=_MUTED, linewidths=0, zorder=2)
        share = sum(n.allocation for n in members)/total
        ax.text(sum_column, row, text.percent(share, 2), ha='left', va='center', fontsize=text.small, color=_INK)
    for reference in (.25*peak/total, .5*peak/total, peak/total):
        ax.scatter([], [], s=area*reference*total/peak, color=_MUTED, label=text.percent(reference,2))
    ax.legend(loc='lower left', bbox_to_anchor=(1.0, 0.), fontsize=text.small, frameon=False, labelspacing=1.1,
              title=text('area'), title_fontsize=text.small, borderaxespad=0.)
    ax.set_yticks(range(len(bare)), [rf'$\beta_b={b.replace("p", ".")}$' for b in bare], fontsize=text.small)
    columns = [r'$L/a=' + v[1:].split('l')[0] + '$' for v in all_volumes]
    ax.set_xticks(range(len(columns)), columns, fontsize=text.small)
    ax.set_xlim(-.55, sum_column+.55)
    ax.set_ylim(len(bare) - .5, -.7)
    ax.text(sum_column, -.65, text('sum'), ha='left', va='bottom', fontsize=text.small, color=_MUTED)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis='y', color=text.style.minor_grid_color, linewidth=.6)
    ax.set_axisbelow(True)
    ax.set_title(text('Ensembles: area = share of ') + r'$\mathrm{Var}(\alpha_s)$' + text('; massive rows split by am = ')
                 + ', '.join(sorted({n.attribute('mass').replace('p', '.') for n in ensembles if n.attribute('mass') != '0p00'},
                                    key=float)) + text(' (left to right)'),
                 fontsize=text.body, color=_INK, loc='left')


def _consumer(keys, graph) -> str:
    for k in keys[1:]:
        if k.startswith('lambda/') or k == 'radius/continuum':
            return k
    first = graph.node(keys[0])
    return 'systematic' if first.kind == 'systematic' else 'radius/direct' if keys[1:2] == ('input/radius',) else 'other'


def _flat_profile(ax, graph, colors, text, rows: int, legend: bool) -> None:
    total = graph.total_variance
    leaves: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for p in graph.paths:
        leaves[p.keys[0]][_consumer(p.keys, graph)] += p.allocation/total
    for n in graph.nodes:
        if n.kind == 'source' and graph.parents(n.key):
            # Sub-sources (e.g. scale-setting ensembles) replace their parent leaf.
            parent = graph.parents(n.key)[0].parent
            leaves.pop(parent, None)
            leaves[n.key]['radius/direct'] += n.allocation/total
    ranked = sorted(leaves.items(), key=lambda kv: -abs(sum(kv[1].values())))[:rows]
    consumers = [n.key for n in sorted((n for n in graph.nodes if n.key.startswith('lambda/')),
                                       key=lambda n: float(n.attribute('lower')))]
    palette = {k: _REGION_COLORS[i % len(_REGION_COLORS)] for i, k in enumerate(consumers)}
    palette.update({'radius/continuum': _REGION_COLORS[3], 'radius/direct': '#8C6D31',
                    'systematic': '#BBBBBB', 'other': '#5F7F8F'})
    names = {k: text(graph.node(k).label) for k in consumers}
    names.update({'radius/continuum': r'$t_0$ matching via $\beta$', 'radius/direct': text('t0 direct inputs'),
                  'systematic': text('systematic envelope'), 'other': text('external input')})
    cumulative = 0.
    used = set()
    for row, (key, parts) in enumerate(ranked):
        positive, negative = 0., 0.
        for consumer in (*consumers, 'radius/continuum', 'radius/direct', 'systematic', 'other'):
            value = parts.get(consumer, 0.)
            if value == 0.:
                continue
            start = positive if value > 0 else negative
            ax.barh(row, 100*value, left=100*start, height=.68, color=palette[consumer],
                    edgecolor='white', linewidth=.8, label=names[consumer] if consumer not in used else None)
            used.add(consumer)
            if value > 0:
                positive += value
            else:
                negative += value
        share = sum(parts.values())
        cumulative += share
        node = graph.node(key)
        swatch = colors.get(key, colors.get(graph.parents(key)[0].parent if graph.parents(key) else key, (0, 0, 0)))
        ax.scatter(-.015, row, s=28, color=swatch, marker='s', clip_on=False, zorder=4,
                   transform=ax.get_yaxis_transform())
        ax.text(100*positive + .6, row, f'{text.percent(share)}   ({text.percent(cumulative)} cum.)',
                va='center', ha='left', fontsize=text.small, color=_INK)
        label = node.label
        if node.kind == 'source' and key.startswith('radius/scale-data/'):
            label = f't0 data: {label}'
        if node.kind == 'ensemble':
            label = rf'$\beta_b={node.attribute("bare coupling").replace("p", ".")}$, ' + text(
                f'{node.attribute("volume")}, am={node.attribute("mass").replace("p", ".")}')
        ax.text(-.035, row, text(label), va='center', ha='right', fontsize=text.small, color=_INK,
                transform=ax.get_yaxis_transform())
    ax.axvline(0, color=_MUTED, linewidth=.8)
    ax.set_yticks([])
    ax.set_ylim(len(ranked) - .4, -.6)
    peak = max(100*sum(v for v in parts.values() if v > 0) for _, parts in ranked)
    ax.set_xlim(min(-3., 100*min(sum(v for v in p.values() if v < 0) for _, p in ranked) - 1), peak*1.45)
    ax.set_xlabel(r'share of the working $\mathrm{Var}(\alpha_s)$ ' + text('[%]'), fontsize=text.body)
    ax.tick_params(axis='x', labelsize=text.small)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.grid(axis='x', color=text.style.major_grid_color, linewidth=.6)
    ax.set_axisbelow(True)
    if legend:
        ax.legend(loc='upper right', bbox_to_anchor=(1.,-.14), ncol=2,
                  fontsize=text.small, frameon=False, title=text('fed into'),
                  title_fontsize=text.small)
    ax.set_title(text('Flat profile: largest leaves (gprof self share, cumulative)'), fontsize=text.body,
                 color=_INK, loc='left')
