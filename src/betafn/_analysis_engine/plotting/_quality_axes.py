"""Shared dual-axis layout for fit-quality figures.

chi²/E on the left axis and Q on the right axis of one panel. Each quantity has its own
color, also applied to its axis label, ticks and spine, and its own line style (chi²/E
solid, Q dashed), so the two cannot be confused. Series (operators, variations, members)
are distinguished by marker. Fixed ranges keep figures comparable: chi²/E in [0, 2],
Q in [0, 1.01] unless a narrower Q range is requested.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from .style import PlotStyle

CHI2_COLOR = "#0072B2"  # Okabe-Ito blue
Q_COLOR = "#D55E00"     # Okabe-Ito vermillion
CHI2_LINE = "-"
Q_LINE = "--"
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h")
NEUTRAL = ".3"


def marker(index: int) -> str:
    return MARKERS[index % len(MARKERS)]


def quality_axes(left: Axes) -> Axes:
    """The right (Q) axis twinned on the left (chi²/E) axis."""
    right = left.twinx()
    right._gfrg_secondary_y = True
    return right


def finish_quality_axes(left: Axes, right: Axes, style: PlotStyle, *, chi2_label: str, q_label: str,
                        q_limits: tuple[float, float] = (0., 1.01), q_reference: float | None = None) -> None:
    """Fixed ranges, reference lines and per-quantity axis coloring (after style.decorate)."""
    left.axhline(1., color=CHI2_COLOR, alpha=.5, linestyle=":", linewidth=.8)
    if q_reference is not None:
        right.axhline(q_reference, color=Q_COLOR, alpha=.5, linestyle=":", linewidth=.8)
    left.set_ylim(0., 2.)
    right.set_ylim(*q_limits)
    left.set_ylabel(chi2_label, fontsize=style.label_size, color=CHI2_COLOR)
    right.set_ylabel(q_label, fontsize=style.label_size, color=Q_COLOR)
    style.decorate(left)
    style.decorate(right)
    right.grid(False, which="both")
    left.tick_params(axis="y", which="both", colors=CHI2_COLOR)
    right.tick_params(axis="y", which="both", colors=Q_COLOR)
    right.spines["left"].set_color(CHI2_COLOR)
    right.spines["right"].set_color(Q_COLOR)
    left.spines["left"].set_color(CHI2_COLOR)
    left.spines["right"].set_color(Q_COLOR)


def legend_entries(series: list[tuple[str, str]], *, chi2_name: str, q_name: str) -> tuple[list, list[str]]:
    """Neutral marker entries for the series, then one colored entry per quantity."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=NEUTRAL, linestyle="none", marker=symbol) for _, symbol in series]
    labels = [label for label, _ in series]
    handles += [Line2D([], [], color=CHI2_COLOR, linestyle=CHI2_LINE), Line2D([], [], color=Q_COLOR, linestyle=Q_LINE)]
    labels += [chi2_name + " (left)", q_name + " (right)"]
    return handles, labels


def off_scale_note(rows: list[tuple[np.ndarray, np.ndarray]], symbol: str,
                   window: tuple[float, float] = (-np.inf, np.inf)) -> str:
    """Flow times inside the window at which any series exceeds the fixed [0, 2] axis.

    rows are (times, ratios). Each flow time counts once, however many series exceed 2.
    """
    low, high = window
    worst: dict[float, float] = {}
    for times, ratios in rows:
        for time, ratio in zip(np.asarray(times, float), np.asarray(ratios, float)):
            if low <= time <= high:
                worst[time] = max(worst.get(time, -np.inf), ratio if np.isfinite(ratio) else -np.inf)
    above = [ratio for ratio in worst.values() if ratio > 2.]
    if not above:
        return ""
    where = "" if np.isinf(low) and np.isinf(high) else f" in [{low:g}, {high:g}]"
    return f"{symbol} $>2$ at {len(above)} of {len(worst)} $t/a^2${where} (max {max(above):.3g})"


CHI2_GID = "normalized-discrepancy"
Q_GID = "quality-probability"
_PLACES = (((.98, .97), "right", "top"), ((.02, .97), "left", "top"), ((.98, .03), "right", "bottom"),
           ((.02, .03), "left", "bottom"), ((.5, .97), "center", "top"), ((.5, .03), "center", "bottom"),
           ((.98, .5), "right", "center"), ((.02, .5), "left", "center"), ((.5, .5), "center", "center"))


def _curve_points(axes: tuple[Axes, ...]) -> np.ndarray:
    """Display coordinates along every chi²/E and Q curve (segments densified)."""
    out = []
    for axis in axes:
        for line in axis.get_lines():
            if not str(line.get_gid() or "").startswith((CHI2_GID, Q_GID)):
                continue
            xy = np.asarray(line.get_xydata(), float)
            xy = xy[np.all(np.isfinite(xy), axis=1)]
            if len(xy) > 1:
                steps = np.linspace(0., 1., 8, endpoint=False)[None, :, None]
                xy = np.vstack(((xy[:-1, None, :] + steps*(xy[1:, None, :] - xy[:-1, None, :])).reshape(-1, 2), xy[-1:]))
            if len(xy):
                out.append(axis.transData.transform(xy))
    return np.vstack(out) if out else np.empty((0, 2))


def place_text(left: Axes, right: Axes, text: str, style: PlotStyle, *, size: float = .55):
    """Draw text inside the panel where it overlaps the fewest chi²/E and Q curve points."""
    if not text:
        return None
    figure = left.figure
    figure.draw_without_rendering()  # settle the constrained layout before measuring
    renderer = figure.canvas.get_renderer()
    points = _curve_points((left, right))
    inside = left.get_window_extent(renderer)
    best = None
    for order, ((x, y), ha, va) in enumerate(_PLACES):
        artist = right.text(x, y, text, transform=right.transAxes, ha=ha, va=va, fontsize=style.legend_size*size,
                            zorder=10, bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=2.))
        box = artist.get_window_extent(renderer).padded(renderer.points_to_pixels(6.))  # clearance from curves
        artist.remove()
        hits = int(np.count_nonzero((points[:, 0] >= box.x0) & (points[:, 0] <= box.x1)
                                    & (points[:, 1] >= box.y0) & (points[:, 1] <= box.y1)))
        fits = box.x0 >= inside.x0 - 1 and box.x1 <= inside.x1 + 1
        key = (not fits, hits, order)
        if best is None or key < best[0]:
            best = (key, (x, y), ha, va)
    _, (x, y), ha, va = best
    return right.text(x, y, text, transform=right.transAxes, ha=ha, va=va, fontsize=style.legend_size*size,
                      zorder=10, bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=2.))
