"""Shared single-axes renderer for finite-ensemble plot descriptions."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from ..stages.process import ProcessingResult
from ..stages.chiral import ChiralResult
from ..stages.iv import InfiniteVolumeResult
from ..stages.tree_level import LatticeGeometry
from .encoding import PlotEncodings
from ..theory import PerturbativeBetaFunction, PerturbativeError
from ._selection import _select_series
from .style import PlotStyle
from ._perturbative import loop_label

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from .plots import _ProcessedPlot


def _volume_label(volume: str | None) -> str:
    if volume is None:
        return r"$L/a\to\infty$"
    geometry = LatticeGeometry.parse(volume)
    if len(geometry.extents) == 1:
        return rf"$N_{{41}}={geometry.extents[0]}$"
    if len(geometry.extents) == 2:
        lx, ly = geometry.extents
        return rf"${lx}^2$" if lx == ly else rf"${lx}\!\times\!{ly}$"
    lx, ly, lz, temporal = geometry.extents
    if lx == ly == lz:
        return rf"${lx}^3\!\times\!{temporal}$"
    return rf"${lx}\!\times\!{ly}\!\times\!{lz}\!\times\!{temporal}$"


def _escape(text: str, *, usetex: bool) -> str:
    if not usetex:
        return text
    replacements = {"_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$"}
    return "".join(replacements.get(character, character) for character in text)


def _measurement_labels(
    measurements: list[tuple[str, str, Decimal]], *, usetex: bool, mass: bool = True,
) -> tuple[str, list[str]]:
    """Put shared metadata in the heading instead of repeating it in each key.

    mass=False (a theory without a mass) leaves the mass out altogether."""
    flows = {item[0] for item in measurements}
    operators = {item[1] for item in measurements}
    masses = {item[2] for item in measurements}
    varying: list[str] = []
    common: list[str] = []
    mass_shown = mass
    for name, values in (("flow", flows), ("operator", operators), ("am", masses)):
        if name == "am" and not mass_shown:
            continue
        if len(values) > 1:
            varying.append(name)
        else:
            value = next(iter(values))
            common.append(f"$am={value:g}$" if name == "am" else _escape(str(value), usetex=usetex))
    if len(measurements) == 1:
        return "", [", ".join(common)]
    heading = " / ".join(varying) or ("Channel / mass" if mass_shown else "Channel")
    if common:
        heading += " (" + ", ".join(common) + ")"
    labels: list[str] = []
    for flow, operator, mass in measurements:
        parts = []
        if len(flows) > 1:
            parts.append(_escape(flow, usetex=usetex))
        if len(operators) > 1:
            parts.append(_escape(operator, usetex=usetex))
        if len(masses) > 1 and mass_shown:
            parts.append(f"${mass:g}$")
        labels.append(" / ".join(parts))
    return heading, labels


def _add_legends(
    figure: Figure, groups: list[tuple[str, list[Line2D], list[str]]], style: PlotStyle,
) -> None:
    """Wrap and stack independent keys using measured text dimensions."""
    width = figure.get_figwidth()
    for title, handles, labels in groups:
        columns = len(handles)
        while True:
            key = figure.legend(
                handles, labels, title=title, ncol=columns, frameon=False,
                fontsize=style.legend_size, title_fontsize=style.legend_size,
                loc="lower center", bbox_to_anchor=(0.5, 0), borderaxespad=0,
                columnspacing=0.8, handlelength=2.0, handletextpad=0.5,
            )
            key_width = key.get_window_extent().width / figure.dpi
            if key_width <= width - 0.2 or columns == 1:
                break
            key.remove()
            columns = max(1, min(columns - 1, int(columns * (width - 0.2) / key_width)))
    heights = [key.get_window_extent().height / figure.dpi for key in figure.legends]
    gap = 0.12
    legend_height = sum(heights) + gap * (len(heights) + 1)
    height = style.panel_size[1] + legend_height
    figure.set_size_inches(width, height)
    bottom = gap
    for key, key_height in reversed(list(zip(figure.legends, heights))):
        key.set_bbox_to_anchor((0.5, bottom / height))
        bottom += key_height + gap
    figure.get_layout_engine().set(rect=(0, legend_height / height, 1, 1 - legend_height / height))


def _render_processed(
    result: ProcessingResult | ChiralResult | InfiniteVolumeResult, plot: _ProcessedPlot, *, style: PlotStyle, legend: bool,
    theory: PerturbativeBetaFunction, encodings: PlotEncodings, labels=None, xlabel: str | None = None,
    ylabel: str | None = None,
) -> Figure:
    import matplotlib as mpl
    from ..theory.systems import PlotLabels
    labels = labels or PlotLabels()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from ._display import PlotFigure

    selected = _select_series(result, plot)
    try:
        references = plot.reference_curves(theory, selected)
    except PerturbativeError as error:
        raise PlottingError(str(error)) from error
    volumes = sorted(encodings.geometries, key=lambda volume: LatticeGeometry.parse(volume).extents)
    measurements = list(encodings.measurements)
    if style.palette == "distinct":
        colors = encodings.bare_couplings
    elif style.palette in mpl.colormaps:
        colors = dict(zip(encodings.bare_couplings,
                          mpl.colormaps[style.palette](encodings.palette_positions())))
    else:
        raise PlottingError(f"unknown palette: {style.palette}")
    patterns = encodings.geometries
    markers = encodings.measurements
    shown_bare = sorted({series.key.identity[0] for series in selected})
    shown_volumes = [volume for volume in volumes if any(series.key.volume == volume for series in selected)]
    if any(series.key.volume is None for series in selected):
        shown_volumes.append(None)
    shown_measurements = sorted({series.measurement for series in selected})
    both = {series.variant for series in selected} >= {"pooled", "unpooled"}

    with mpl.rc_context({"text.usetex": style.usetex, "mathtext.default": "regular"}), plt.ioff():
        figure = plt.figure(FigureClass=PlotFigure, figsize=style.panel_size, layout="constrained")
        try:
            axis = figure.add_subplot()
            for series in selected:
                bare, volume, _ = series.key.identity
                color = colors[bare]
                x, y = gv.mean(series.x), gv.mean(series.y)
                dx, dy = series.dx, series.dy
                if both and series.variant == "unpooled":
                    # Each coupling's own volume fit beside the pooled values: thin dotted, no uncertainty.
                    line, = axis.plot(x, y, color=color, linestyle=(0, (1, 1.5)), linewidth=style.line_width*.7,
                                      alpha=.75, zorder=2)
                    line.set_gid(f"unpooled-{series.key.coupling}-{series.flow}-{series.observable}")
                    continue
                # Uncertainty is behind fully opaque mean curves, so overlap
                # does not obscure the volume's dash pattern.
                if plot.uncertainty == "bars":
                    axis.errorbar(
                        x, y, xerr=dx if np.any(dx) else None, yerr=dy, fmt="none",
                        ecolor=color, alpha=style.error_alpha, elinewidth=0.8,
                        capsize=0, errorevery=plot.error_every, zorder=1,
                    )
                elif plot.uncertainty == "band":
                    if len(x) == 1:
                        axis.errorbar(x, y, yerr=dy, fmt="none", ecolor=color,
                                      alpha=style.band_alpha, zorder=1)
                    else:
                        axis.fill_between(x, y - dy, y + dy, color=color,
                                          alpha=style.band_alpha, linewidth=0, zorder=1)
                step = max(1, len(x) // max(1, style.markers_per_curve))
                offset = measurements.index(series.measurement) % step
                marker = markers[series.measurement] if style.markers_per_curve else None
                axis.plot(
                    x, y, color=color, linestyle=patterns.get(volume, (0, ())), linewidth=style.line_width,
                    alpha=1.0, zorder=3, marker=marker if marker is not None or len(x) > 1 else "o",
                    markevery=(offset, step), markersize=style.marker_size,
                    markerfacecolor="none", markeredgewidth=0.8,
                )
            # Theory is an overlay: polynomial tails must not compress the data.
            data_xlim, data_ylim = axis.get_xlim(), axis.get_ylim()
            reference_handles: list[Line2D] = []
            for curve in references:
                line, = axis.plot(
                    curve.x, curve.y, color="0.15", linewidth=style.line_width * 1.25,
                    linestyle={1: ":", 2: "--", 3: "-", 4: (0, (5, 1.5, 1, 1.5, 1, 1.5))}[curve.loops], zorder=4,
                    label=curve.label or loop_label(curve.loops), marker="o" if len(curve.x) == 1 else None,
                )
                reference_handles.append(line)
            if references:
                axis.set_xlim(data_xlim)
                axis.set_ylim(data_ylim)
            axis.set_xlabel(xlabel or plot.default_xlabel, fontsize=style.label_size)
            axis.set_ylabel(ylabel or plot.default_ylabel, fontsize=style.label_size)
            style.decorate(axis)
            if legend:
                measurement_title, measurement_labels = _measurement_labels(shown_measurements, usetex=style.usetex,
                                                                            mass=labels.mass)
                groups = [
                    (labels.bare_title,
                     [Line2D([], [], color=colors[bare], linewidth=2) for bare in shown_bare],
                     [f"${bare:g}$" for bare in shown_bare]),
                    ("Geometry",
                     [Line2D([], [], color="0.25", linestyle=patterns.get(volume, (0, ())), linewidth=style.line_width)
                      for volume in shown_volumes],
                     [_volume_label(volume) for volume in shown_volumes]),
                    (measurement_title,
                     [Line2D([], [], color="0.25", linestyle="none", marker=markers[key],
                             markerfacecolor="none", markersize=style.marker_size + 1)
                      for key in shown_measurements], measurement_labels),
                ]
                if reference_handles:
                    reference_title = plot.reference_label
                    if labels.reference_title != PlotLabels().reference_title:
                        reference_title = reference_title.replace(PlotLabels().reference_title, labels.reference_title)
                    groups.insert(0, (reference_title, reference_handles,
                                      [line.get_label() for line in reference_handles]))
                if both:
                    groups.append(("Infinite volume",
                                   [Line2D([], [], color="0.25", linewidth=style.line_width),
                                    Line2D([], [], color="0.25", linestyle=(0, (1, 1.5)), linewidth=style.line_width*.7)],
                                   ["pooled (used downstream)", "own volumes only"]))
                _add_legends(figure, groups, style)
        except Exception:
            plt.close(figure)
            raise
    return figure
