"""Named individual figures returned by multi-figure plot descriptions."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True)
class FigureCollection:
    """Each key is an export suffix; each value is an independent Figure."""

    figures: Mapping[str, Figure]

    def __post_init__(self) -> None:
        object.__setattr__(self, "figures", MappingProxyType(dict(self.figures)))

    def _ipython_display_(self) -> None:
        """Display is handled explicitly by plot(show=...), avoiding duplicates."""
