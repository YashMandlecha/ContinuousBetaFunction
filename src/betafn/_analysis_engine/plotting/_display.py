"""Explicit figure display, independent of notebook expression auto-display."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from .plots import Plot
from .collection import FigureCollection
from .style import PlotStyle
from .types import TimeRange, PlotFormat

if TYPE_CHECKING:
    from ..coupling import RunningCoupling
    from .joint_continuum_animation import AnimationCollection


class PlotFigure(Figure):
    """A Figure whose notebook display is controlled by the plot's show flag."""

    def _ipython_display_(self) -> None:
        """Avoid a second display when the returned figure ends a notebook cell.

        The plotting adapter explicitly publishes SVG when show=True. Leaving
        expression display disabled also makes show=False actually stay quiet.
        """


def _notebook_display() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        shell = None
    else:
        shell = get_ipython()

    return shell is not None and (
        hasattr(shell, "kernel") or "matplotlib_inline" in mpl.get_backend()
    )


def _svg(figure: Figure) -> str:
    with StringIO() as stream:
        figure.savefig(stream, format="svg", bbox_inches="tight")
        return stream.getvalue()


def present_figure(figure: Figure, *, show: bool, svg: str | None = None) -> None:
    """Show SVG in notebooks, reusing an export when one is already available."""
    if not show:
        plt.close(figure)
        return
    if _notebook_display():
        from IPython.display import SVG, display

        # Detach only this figure from the inline backend's end-of-cell queue.
        # Its axes and savefig method remain usable through the returned object.
        plt.close(figure)
        display(SVG(data=svg if svg is not None else _svg(figure)))
    else:
        plt.show()


def execute_plot(
    coupling: RunningCoupling, plot: Plot, *, xlim: TimeRange | None = None,
    ylim: TimeRange | None = None, xlabel: str | None = None, ylabel: str | None = None,
    title: str | None = None, style: PlotStyle | None = None, legend: bool = True,
    save: str | Path | None = None, format: PlotFormat = "svg", show: bool = True,
) -> Figure | FigureCollection | AnimationCollection:
    """Common presentation and export policy, independent of plot type."""
    if not isinstance(plot, Plot):
        raise PlottingError("pass a plot description, for example BetaVsCoupling()")
    for name, limits in (("xlim", xlim), ("ylim", ylim)):
        if limits is not None and (
            len(limits) != 2 or any(value is not None and not np.isfinite(value) for value in limits)
            or (limits[0] is not None and limits[0] == limits[1])
        ):
            raise PlottingError(f"{name} requires two distinct finite bounds or None")
    if format not in ("svg", "pdf", "html", "gif"):
        raise PlottingError("format must be svg, pdf, html or gif")
    presentation = style if style is not None else PlotStyle()
    rendered = plot.render(coupling, style=presentation, legend=legend)
    from .joint_continuum_animation import AnimationCollection
    animated = isinstance(rendered, AnimationCollection)
    figures = ({name: value.figure for name,value in rendered.animations.items()} if animated else
               rendered.figures if isinstance(rendered, FigureCollection) else {"": rendered})
    destination = Path(save) if save is not None else None
    if animated:
        if format == "svg":
            format = destination.suffix[1:] if destination is not None and destination.suffix else "html"
        if format not in ("html","gif"):
            for figure in figures.values(): plt.close(figure)
            raise PlottingError("animations support HTML and GIF exports")
        if any(value.export_gif for value in rendered.animations.values()) and destination is None:
            for figure in figures.values(): plt.close(figure)
            raise PlottingError("export_gif=True requires a save destination")
    elif format not in ("svg","pdf"):
        for figure in figures.values(): plt.close(figure)
        raise PlottingError("static plots support SVG and PDF")
    if destination is not None:
        if destination.suffix and destination.suffix.lower() != f".{format}":
            for figure in figures.values(): plt.close(figure)
            raise PlottingError("save extension must match format; use format='pdf' for PDF")
        if not destination.suffix:
            destination=destination.with_suffix(f".{format}")
    if not figures:
        raise PlottingError("plot returned an empty figure collection")
    try:
        with mpl.rc_context({"text.usetex": presentation.usetex, "svg.fonttype": "path"}):
            for name, figure in figures.items():
                if ((not name and isinstance(rendered, FigureCollection))
                        or any(character in name for character in "/\\")):
                    raise PlottingError("figure collection names must be nonempty filename components")
                for axis in figure.axes:
                    if xlim is not None:
                        axis.set_xlim(*xlim)
                    if ylim is not None and not getattr(axis, "_gfrg_secondary_y", False):
                        axis.set_ylim(*ylim)
                    if xlabel is not None:
                        axis.set_xlabel(xlabel, fontsize=presentation.label_size)
                    if ylabel is not None and not getattr(axis, "_gfrg_secondary_y", False):
                        axis.set_ylabel(ylabel, fontsize=presentation.label_size)
                if title is not None:
                    if len(figure.axes) == 1:
                        figure.axes[0].set_title(title, fontsize=presentation.label_size)
                    else:
                        figure.suptitle(title, fontsize=presentation.label_size)
                if animated:
                    artifact=rendered.animations[name]
                    # Start the animation once, avoiding duplicate notebook
                    # display and matplotlib's unrendered-animation warning.
                    figure.canvas.draw()
                    if destination is not None:
                        path=destination.with_name(f"{destination.stem}-{name}{destination.suffix}")
                        artifact.save(path)
                        if artifact.export_gif and path.suffix!=".gif":
                            artifact.save(path.with_suffix(".gif"))
                    if show:
                        if _notebook_display():
                            from IPython.display import HTML, display
                            display(HTML(artifact.to_html()))
                        else:
                            plt.show()
                    plt.close(figure)
                    continue
                svg: str | None = None
                if destination is not None:
                    path = destination.with_name(f"{destination.stem}-{name}{destination.suffix}") if name else destination
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if format == "svg" and show and _notebook_display():
                        svg = _svg(figure)
                        path.write_text(svg, encoding="utf-8")
                    else:
                        figure.savefig(path, format=format, bbox_inches="tight")
                elif not show:
                    # Finalize layout for a returned, undisplayed figure. Other
                    # paths already draw during export or presentation.
                    figure.canvas.draw()
                if svg is None:
                    present_figure(figure, show=show)
                else:
                    present_figure(figure, show=show, svg=svg)
    except Exception:
        for figure in figures.values():
            plt.close(figure)
        raise
    return rendered
