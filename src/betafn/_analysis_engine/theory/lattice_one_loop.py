"""Compatibility alias: moved to betafn._analysis_engine.theory.lattice_pt.legacy_laplace_moments (2026-11-01).

The earlier Chebyshev/Laplace-moment representation of the one-loop artifact (superseded by
betafn._analysis_engine.theory.lattice_pt.one_loop). Kept so existing imports keep working."""
from betafn._analysis_engine.theory.lattice_pt.legacy_laplace_moments import *  # noqa: F401,F403
from betafn._analysis_engine.theory.lattice_pt.legacy_laplace_moments import LaplaceMoments, LatticeOneLoopArtifact, OneLoopArtifactError  # noqa: F401
