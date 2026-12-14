"""One-loop lattice artifact Delta(t/a^2; Nf) of the gradient-flow coupling for every t/a^2 > 0.

    beta/g^4 |_{g^2 -> 0} = -b0(Nf) + Delta(t/a^2),   Delta = -t dX1/dt + b0(Nf),   X1 = E1/E0,
    -t dX1/dt = A + B + Nf F,   A, B: gauge sector (self-energy insertion; flow and observable pieces), F: per HISQ flavour
    (one unrooted HISQ field is Nf = 4; other Nf scale the per-flavour piece, i.e. rooting is assumed).
Discretization: tree-level Luscher-Weisz gauge action, Feynman gauge, Wilson flow, HISQ sea, operators p, c, s.

Every piece is an exact identity: exact special-function reference terms (Kummer / incomplete-gamma / elementary
Gaussian-window primitives) plus RETAINED numerical remainders stored as fixed measures (geometric-interval heat
polynomials) or, for the insertion's IV radial remainder, piecewise cubics integrated by product integration.
There is no t interpolation, no per-t momentum integration and no large-t replacement. The stored measures come from
numerical infinite-volume integrations; their errors are not zero (see the artifact's 'status' fields).

Authors: agent B (flow/observable sector, HISQ insertion, tree, heat compression, compact references; modules _b_*),
agent A (gauge self-energy insertion; _a_insertion), with Curtis Peterson. lattice_pt/archive/research_2026-10-29.
Continuum limits: A -> -5/(16 pi^2), B -> -6/(16 pi^2), F -> 1/(24 pi^2) per flavour, so Delta -> 0."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._a_insertion import Insertion
from ._b_fermion import GeometricFermion
from ._b_flow import GeometricGaugeFlow
from ._b_deterministic_flow import flow_from_section
from ._b_geometric_heat import OPS
from ._b_geometric_tree import GeometricTree

from ._fast_table import build_fast_table, build_ir_branch, build_uv_branch, delta_fast, delta_fast_errors, o2_covariance

__all__ = ['OneLoopAllT', 'build_fast_table', 'build_uv_branch', 'build_ir_branch', 'delta_fast', 'delta_fast_errors', 'o2_covariance']


class OneLoopAllTError(ValueError):
    pass


@dataclass(frozen=True, eq=False)
class OneLoopAllT:
    tree: GeometricTree
    insertion: Insertion
    flow: object                                           # GeometricGaugeFlow or DeterministicFlowB
    fermion: object                                        # GeometricFermion or an A package (Insertion)
    status: str = ''

    operators = OPS

    @staticmethod
    def b0(nf: float) -> float:
        return (11 - 2*nf/3)/(16*np.pi**2)

    @lru_cache(maxsize=4096)
    def _pieces(self, t: float):
        if not (np.isfinite(t) and t > 0):
            raise OneLoopAllTError('flow time t/a^2 must be finite and positive')
        den, bden = self.tree.scaled(t)
        ea, ba = self.insertion.scaled_energy(t)
        XA = ea/den; A = ba/den - XA*bden
        XB, B = self.flow.evaluate(t)
        if isinstance(self.fermion, Insertion):              # agent A's deterministic HISQ package
            ef, bf = self.fermion.scaled_energy(t); XF = ef/den; F = bf/den - XF*bden
        else:                                                # B's GeometricFermion: DF = -t dX_f/dt - 1/(24 pi^2)
            XF, DF = self.fermion.evaluate(t); F = DF + 1/(24*np.pi**2)
        return np.array([XA, XB, XF], float), np.array([A, B, F], float)

    def _column(self, op: str) -> int:
        if op not in OPS:
            raise OneLoopAllTError(f'unknown operator {op!r}; have {OPS}')
        return OPS.index(op)

    def x1(self, t, op: str, nf: float):
        """(X1, -t dX1/dt) at t/a^2; floats for scalar t, arrays of t's shape otherwise."""
        i = self._column(op); t = np.asarray(t, float)
        rows = [self._pieces(float(tt)) for tt in t.ravel()]
        X = np.array([r[0][0, i] + r[0][1, i] + nf*r[0][2, i] for r in rows]).reshape(t.shape)
        D = np.array([r[1][0, i] + r[1][1, i] + nf*r[1][2, i] for r in rows]).reshape(t.shape)
        return (float(X), float(D)) if t.ndim == 0 else (X, D)

    def delta(self, t, op: str, nf: float):
        """Delta(t/a^2) = beta/g^4|_{g^2=0} + b0(nf)."""
        return self.x1(t, op, nf)[1] + self.b0(nf)

    @classmethod
    def from_json(cls, path) -> 'OneLoopAllT':
        d = json.loads(Path(path).read_text())
        for key in ('tree', 'insertion', 'flow', 'fermion'):
            if key not in d:
                raise OneLoopAllTError(f'missing {key!r} section')
        tree = GeometricTree(d['tree'])
        f = d['flow']
        if f.get('schema') == 'B-deterministic-flow/1':     # B's component assembly (joint, action, static, quartics)
            flow = flow_from_section(f, tree)
        else:
            flow = GeometricGaugeFlow(f['flow_banks'], tree, f['zero_bank'], sigma=f['sigma'], Ih=f['Ih'], U=f['compact_U'],
                                      m=f['compact_degree'])
        fe = d['fermion']
        if fe.get('schema', '').startswith('A-fermion-all-t'):
            fermion = Insertion(fe)
        else:
            fermion = GeometricFermion(fe['bank'], tree, {k: float(v) for k, v in fe['soft'].items()})
        return cls(tree, Insertion(d['insertion']), flow, fermion, d.get('status', ''))
