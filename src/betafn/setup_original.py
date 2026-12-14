"""Compatibility alias for the authoritative upstream setup API.

New code should import from :mod:`betafn`; this module exists only so older
notebook imports resolve to the pulled implementation rather than a stale
copy.
"""
from __future__ import annotations

from pathlib import Path
import sys

_SRC_ROOT = str(Path(__file__).resolve().parents[1])
if _SRC_ROOT in sys.path:
    sys.path.remove(_SRC_ROOT)
sys.path.insert(0, _SRC_ROOT)

from betafn import (  # noqa: F401,E402
    BetaFunctionException,
    BetaFunctionLog,
    DatasetCatalog,
    EmptyEnsembleError,
    EnsembleFile,
    EnsembleKey,
    FlowWindow,
    PerturbativeBetaFunction,
    ProcessConfig,
    ProcessHooks,
    SetupBetaFunction,
    delta_finite_volume,
    delta_tln,
    gamma_method_average,
    gamma_method_covariance,
    integrated_autocorrelation_time,
)

__all__ = [name for name in globals() if not name.startswith("_") and name not in {"Path", "sys"}]
