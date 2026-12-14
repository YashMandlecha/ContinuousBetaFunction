"""Deterministic display-only spacing in the plotted horizontal coordinate.

Toolkit presentation policy: keep the nearest samples to evenly spaced display
positions, including endpoints. This never changes analysis inputs or fit bands.
"""
from __future__ import annotations

import numpy as np

from ..core.errors import PlottingError


def validate_thinning(thin: bool, max_points: int) -> None:
    if not isinstance(thin, bool):
        raise PlottingError("thin must be bool")
    if isinstance(max_points, bool) or not isinstance(max_points, int) or max_points < 2:
        raise PlottingError("max_points must be an integer >= 2")


def display_indices(x: np.ndarray, *, thin: bool, max_points: int) -> np.ndarray:
    """Select samples across x, leaving the full curve and uncertainty untouched."""
    validate_thinning(thin, max_points)
    x = np.asarray(x, dtype=float)
    if not thin or len(x) <= max_points:
        return np.arange(len(x))
    order = np.argsort(x)
    targets = np.linspace(x[order[0]], x[order[-1]], max_points)
    return np.sort(np.unique(order[np.abs(x[order, None] - targets).argmin(axis=0)]))
