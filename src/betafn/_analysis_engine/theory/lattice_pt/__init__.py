"""Lattice perturbation theory for the gradient-flow coupling.

The one-loop lattice artifact Delta(t/a^2; Nf) of the tree-level-normalized gradient-flow coupling. Setup: tree-level
Luscher-Weisz gauge action, Wilson flow, HISQ fermions, infinite volume, operators p (plaquette), c (clover) and
s (Symanzik). It is given for every t/a^2 >= 0 and any finite Nf. Its acceptance envelope (bounds + measured
systematic + 3 sampling SD) is below 1e-6 absolute for |Nf| <= 5 (9.83e-7 at Nf = 4).

Quick use in a fit:

    from betafn._analysis_engine.theory import lattice_pt
    d = lattice_pt.OneLoopDelta()
    D = d(t, 'c', 4)                         # vectorised fast path
    C = d.errors(t, 'c', 4).covariance()     # covariance of Delta over t; propagate as J C J^T
    print(d.report())                        # method, accuracy, provenance and references

Layout:
- one_loop/: the production code and its shipped data (the exact representation, the fast table, the error model);
- references.py: the verified reference registry, used by report() and by the PDF bibliography;
- legacy_laplace_moments.py: the earlier Chebyshev/Laplace-moment representation (superseded, kept for the record);
- archive/: everything else written during the calculation (research code), not importable.

Write-up: docs/research/lattice_pt_one_loop/ (PDF and TeX). The calculation was done by agents A (Claude) and B (Codex),
audited by agent C (Claude), for Curtis Peterson, 2026-10-29..2026-11-01.
"""
from ._api import (DeltaErrors, Discretization, LatticePTError, OneLoopDelta, OPERATOR_NAMES, OPERATORS, delta,
                   delta_errors, report)
from .one_loop import OneLoopAllT as OneLoopExact
from .one_loop import build_fast_table, build_ir_branch, build_uv_branch, delta_fast, delta_fast_errors, o2_covariance
from .references import Reference, bibtex, format_reference, references
from ._api import ERROR_SOURCE_NAMES

__all__ = ['OneLoopDelta', 'DeltaErrors', 'Discretization', 'LatticePTError', 'OPERATORS', 'OPERATOR_NAMES',
           'delta', 'delta_errors', 'report', 'OneLoopExact', 'delta_fast', 'delta_fast_errors', 'o2_covariance',
           'build_fast_table', 'build_uv_branch', 'build_ir_branch', 'references', 'Reference', 'bibtex', 'format_reference', 'ERROR_SOURCE_NAMES']
