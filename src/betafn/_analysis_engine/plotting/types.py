"""Typed controls for RunningCoupling.plot; no rendering dependencies."""

from decimal import Decimal
from typing import Literal

NumericLabel = float | str | Decimal
TimeRange = tuple[float | None, float | None]
UncertaintyStyle = Literal["bars", "band", "none"]
VectorFormat = Literal["svg", "pdf"]
PlotFormat = Literal["svg", "pdf", "html", "gif"]
Values = tuple[object, ...]
