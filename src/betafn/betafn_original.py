"""Compatibility alias for the authoritative upstream :mod:`betafn` package.

Historical notebooks imported ``betafn_original`` from this directory.  The
upstream analysis is now a package split across ``base``, ``processing``,
``fitting``, and ``stages``; duplicating its former monolithic module here
would immediately drift.  This shim preserves the old import name while
re-exporting the current public API.
"""
from __future__ import annotations

from pathlib import Path
import sys

_SRC_ROOT = str(Path(__file__).resolve().parents[1])
if _SRC_ROOT in sys.path:
    sys.path.remove(_SRC_ROOT)
sys.path.insert(0, _SRC_ROOT)

from betafn import *  # noqa: F401,F403,E402
from betafn import __all__  # noqa: E402
