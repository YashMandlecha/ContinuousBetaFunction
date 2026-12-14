"""Persistent presentation identities owned by an exploratory analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import Mapping, TYPE_CHECKING

from ._colors import RGB, distinct_colors

if TYPE_CHECKING:
    from ..stages.process import ProcessingResult
    from ..stages.chiral import ChiralResult
    from ..stages.iv import InfiniteVolumeResult

DashPattern = tuple[int, tuple[float, ...]]
Measurement = tuple[str, str, Decimal]


@dataclass(frozen=True)
class PlotEncodings:
    """Read-only colors, geometry dashes, and channel/mass markers.

    Extend on processing reruns without reassigning existing identities. These
    presentation values are separate from the immutable scientific estimates.
    """

    bare_couplings: Mapping[Decimal, RGB] = field(default_factory=dict)
    geometries: Mapping[str, DashPattern] = field(default_factory=dict)
    measurements: Mapping[Measurement, str] = field(default_factory=dict)
    channels: Mapping[tuple[str, str], str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("bare_couplings", "geometries", "measurements", "channels"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def extended(self, result: ProcessingResult | ChiralResult | InfiniteVolumeResult) -> PlotEncodings:
        from ..stages.tree_level import LatticeGeometry, TreeLevelCorrectionError
        from ..stages.process import ProcessingResult
        from ..stages.iv import InfiniteVolumeResult

        # Existing notebook objects can survive autoreload from before the
        # channel-only encoding was added; extend those without reprocessing.
        existing_channels = getattr(self, "channels", {})
        rows = result.trajectories if isinstance(result, InfiniteVolumeResult) else result.ensembles
        keys = [ensemble.key for ensemble in rows]
        if isinstance(result, ProcessingResult) and result.inventory is not None:
            keys.extend(entry.key for entry in (*result.inventory.entries, *result.inventory.missing))
        new_bare = sorted({key.identity[0] for key in keys} - self.bare_couplings.keys())
        valid_geometry: dict[str, tuple[int, int, int, int]] = {}
        for volume in {key.volume for key in keys if key.volume is not None} - self.geometries.keys():
            try:
                valid_geometry[volume] = LatticeGeometry.parse(volume).extents
            except TreeLevelCorrectionError:
                # Invalid inventory entries remain in the processing report;
                # reserving presentation styles must not undo their rejection.
                continue
        new_geometry = sorted(valid_geometry, key=valid_geometry.__getitem__)
        new_measurements = sorted({
            (channel.flow, channel.observable, ensemble.key.identity[2])
            for ensemble in rows for channel in ensemble.channels
        } - self.measurements.keys())
        new_channels = sorted({
            (channel.flow, channel.observable)
            for ensemble in rows for channel in ensemble.channels
        } - existing_channels.keys())
        if not (new_bare or new_geometry or new_measurements or new_channels):
            return self
        colors = dict(self.bare_couplings)
        palette = distinct_colors(len(colors) + len(new_bare))
        for bare in new_bare:
            colors[bare] = palette[len(colors)]
        geometries = dict(self.geometries)
        patterns: tuple[tuple[float, ...], ...] = (
            (), (6, 2), (2, 2), (6, 2, 1, 2), (1, 1), (6, 2, 1, 2, 1, 2),
        )
        for volume in new_geometry:
            index = len(geometries)
            geometries[volume] = (0, patterns[index] if index < len(patterns)
                                  else (6, 2) + (1, 2) * (index - 3))
        measurements = dict(self.measurements)
        markers = ("o", "s", "^", "v", "D", "P", "X", "<", ">", "p", "h", "*")
        for key in new_measurements:
            index = len(measurements)
            measurements[key] = markers[index] if index < len(markers) else f"${index + 1}$"
        channels = dict(existing_channels)
        for key in new_channels:
            index = len(channels)
            channels[key] = markers[index] if index < len(markers) else f"${index + 1}$"
        return PlotEncodings(colors, geometries, measurements, channels)

    def palette_positions(self) -> tuple[float, ...]:
        """Count-independent positions for an explicit colormap override."""
        positions: list[float] = []
        for index in range(1, len(self.bare_couplings) + 1):
            value, weight = 0., .5
            while index:
                value += (index % 2) * weight
                index //= 2
                weight /= 2
            positions.append(.08 + .8 * value)
        return tuple(positions)
