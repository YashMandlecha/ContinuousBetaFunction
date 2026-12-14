"""Deterministic categorical colors for an arbitrary ensemble inventory."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

RGB = tuple[float, float, float]


def _oklab(rgb: NDArray[np.float64]) -> NDArray[np.float64]:
    """sRGB to Oklab, using Ottosson's published 2021-01-25 matrices.

    Source (public-domain reference implementation):
    https://bottosson.github.io/posts/oklab/#converting-from-linear-srgb-to-oklab
    """
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = linear @ np.array([
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]).T
    return np.cbrt(lms) @ np.array([
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]).T


@lru_cache(maxsize=32)
def distinct_colors(count: int) -> tuple[RGB, ...]:
    """Greedily maximize nearest-color separation in Oklab.

    Candidate lightness/chroma bounds keep lines visible against white. This
    is a presentation heuristic, not a guarantee of unlimited perceptual or
    color-vision-deficiency discrimination. No short color cycle is repeated.
    """
    if count < 1:
        return ()
    resolution = 25
    while True:
        grid = np.linspace(0, 1, resolution)
        candidates = np.stack(np.meshgrid(grid, grid, grid), axis=-1).reshape(-1, 3)
        lab = _oklab(candidates)
        chroma = np.hypot(lab[:, 1], lab[:, 2])
        keep = (lab[:, 0] >= 0.42) & (lab[:, 0] <= 0.72) & (chroma >= 0.09)
        candidates, lab = candidates[keep], lab[keep]
        if len(candidates) >= count:
            break
        resolution *= 2
    # Begin with a readable blue, then spread subsequent assignments across
    # hues and lightness instead of putting neighboring betas on a gradient.
    initial = _oklab(np.array([[0.0, 0.447, 0.698]]))[0]
    index = int(np.argmin(np.sum((lab - initial) ** 2, axis=1)))
    distances = np.full(len(lab), np.inf)
    colors: list[RGB] = []
    for _ in range(count):
        red, green, blue = candidates[index]
        colors.append((float(red), float(green), float(blue)))
        distances = np.minimum(distances, np.sum((lab - lab[index]) ** 2, axis=1))
        distances[index] = -1.0
        index = int(np.argmax(distances))
    return tuple(colors)
