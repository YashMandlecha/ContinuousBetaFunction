"""Deliberate opt-in release. Never imported by the ordinary analysis API."""
from typing import Any
from .blinding import BlindedValue, PersistentBlind


def unblind(value: BlindedValue, blind: PersistentBlind, *, confirmation: str) -> Any:
    """Requires 'I explicitly choose to unblind {normalization} * Lambda.'

    The normalization must match value.normalization exactly, including the
    distinction between sqrt(8t0), sqrt(8)*w0 and w0.

    This is the only public release operation. Do not put it in a routine
    analysis notebook, report, checkpoint, test on collaboration data, or export.
    """
    return blind._explicit_release(value, confirmation)
