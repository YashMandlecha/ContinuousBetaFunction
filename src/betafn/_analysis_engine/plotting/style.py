"""CTPlot's presentation defaults, without process-global matplotlib changes.

Adapted from Curtis Taylor Peterson's CTPlot, revision a82cdec4d8052f42cc8c37d04263f6cda7358177.
Copyright (c) 2024 Curtis Taylor Peterson. MIT license: LICENSES/CTPlot.txt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from betafn._analysis_engine.core.errors import PlottingError

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@dataclass(frozen=True)
class PlotStyle:
    """Shared CTPlot defaults; panel size excludes space for shared legends.

    TeX is required by default. Set ``usetex=False`` explicitly if a machine
    lacks TeX; rendering never silently substitutes a different text style.
    """

    panel_size: tuple[float, float] = (7.5, 4.5)
    label_size: float = 20.0
    tick_size: float = 17.5
    offset_size: float = 17.5
    legend_size: float = 20.0
    grid: bool = True
    major_grid_color: str = "#DDDDDD"
    minor_grid_color: str = "#EEEEEE"
    major_grid_width: float = 1.0
    minor_grid_width: float = 0.8
    usetex: bool = True
    palette: str = "distinct"
    line_width: float = 1.6
    error_alpha: float = 0.12
    band_alpha: float = 0.10
    marker_size: float = 4.0
    markers_per_curve: int = 7

    def __post_init__(self) -> None:
        sizes = (*self.panel_size, self.label_size, self.tick_size,
                 self.offset_size, self.legend_size, self.major_grid_width,
                 self.minor_grid_width, self.line_width, self.marker_size)
        if len(self.panel_size) != 2 or any(not np.isfinite(size) or size <= 0 for size in sizes):
            raise PlottingError("plot sizes and grid widths must be finite and positive")
        if any(not np.isfinite(alpha) or not 0 <= alpha <= 1 for alpha in (self.error_alpha, self.band_alpha)):
            raise PlottingError("uncertainty opacity must be between zero and one")
        if isinstance(self.markers_per_curve, bool) or not isinstance(self.markers_per_curve, int) or self.markers_per_curve < 0:
            raise PlottingError("markers_per_curve must be a non-negative integer")

    def decorate(self, axis: Axes) -> None:
        """Apply CTPlot grid and typography to an existing axes."""
        axis.set_axisbelow(True)
        axis.tick_params(axis="both", which="major", labelsize=self.tick_size)
        axis.xaxis.offsetText.set_fontsize(self.offset_size)
        axis.yaxis.offsetText.set_fontsize(self.offset_size)
        if self.grid:
            axis.minorticks_on()
            axis.grid(which="minor", color=self.minor_grid_color,
                      linestyle=":", linewidth=self.minor_grid_width)
            axis.grid(which="major", color=self.major_grid_color,
                      linestyle="-", linewidth=self.major_grid_width)
        else:
            axis.grid(False, which="both")
