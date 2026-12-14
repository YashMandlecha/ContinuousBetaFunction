"""Parent-process progress output, independent of scientific results."""

from __future__ import annotations

from time import monotonic

from betafn._analysis_engine.core.errors import ConfigurationError


def validate_verbosity(verbosity: int) -> None:
    if isinstance(verbosity, bool) or not isinstance(verbosity, int) or verbosity < 0:
        raise ConfigurationError("verbosity must be a non-negative integer")


class Progress:
    """Quiet at zero, throttled at one, each result at two or higher.

    Counts refer to results collected in the parent, including rejected fits.
    Output is flushed for notebooks and redirected logs. Timings never enter
    analysis results or change fit ordering.
    """

    def __init__(self, verbosity: int, label: str, total: int | None = None,
                 unit: str = "fits") -> None:
        self.verbosity = verbosity
        self.label = label
        self.total = total
        self.unit = unit
        self.completed = 0
        self.rejected = 0
        self.flagged = 0
        self._last_output = monotonic()
        if total is not None:
            self.message(f"0/{total} {unit}")

    def message(self, message: str) -> None:
        if self.verbosity:
            print(f"[{self.label}] {message}", flush=True)
            self._last_output = monotonic()

    def _counts(self) -> str:
        counts = f"{self.completed}/{self.total} {self.unit}"
        if self.unit == "fits":
            counts += f"; {self.rejected} rejected; {self.flagged} Q flags"
        return counts

    def advance(self, *, rejected: bool = False, flagged: bool = False,
                detail: str = "") -> None:
        self.completed += 1
        self.rejected += int(rejected)
        self.flagged += int(flagged)
        if (self.verbosity >= 2 or self.completed in (1, self.total)
                or monotonic() - self._last_output >= 2.):
            suffix = f"; {detail}" if detail and self.verbosity >= 2 else ""
            self.message(self._counts() + suffix)

    def waiting(self) -> None:
        self.message(self._counts() + "; waiting for the next worker batch")
