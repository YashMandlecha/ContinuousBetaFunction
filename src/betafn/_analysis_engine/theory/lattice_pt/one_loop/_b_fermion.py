# Ported verbatim (imports adapted, unused research-only parts removed) from agent B's
# lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/geometric_fermion.py (sha256 a8f4bbe9dee524e1), 2026-10-30.
# Derivations and validation: that directory (GEOMETRIC_HEAT.md, COMPACT_IR_SUBTRACTION.md, FLOW_IR_COEFFICIENTS.md).
"""Full all-positive-t fermion defining split, with numerical weights, B.

Exact compact IR kernels plus a retained fixed geometric heat measure,
divided by the independently validated production tree denominator. The
representation contains no t interpolation, per-t momentum integration,
or large-t replacement. Current weights are finite IV quadratures, so this
is explicitly not a zero-error artifact ready for the fit.
"""
from functools import lru_cache
from pathlib import Path
import sys
import mpmath as mp
import numpy as np
from ._b_compact_ir import CompactIR,fermion_reference
from ._b_geometric_heat import GeometricHeat,OPS
from ._b_geometric_tree import GeometricTree

with mp.workdps(65):BF=np.longdouble(mp.nstr(1/(24*mp.pi**2),60))


class GeometricFermion:
    ready_for_fit=False

    def __init__(self,bank,tree_bank,soft):
        self.measure=GeometricHeat(bank['segments'])
        self.tree=tree_bank if isinstance(tree_bank,GeometricTree) else GeometricTree(tree_bank)
        self.refs={op:fermion_reference(soft['R2_trace'],soft['R4_trace'],op,2.,4) for op in OPS}

    def _curve(self,t,measure,refs,subtract_bf):
        rem,brem=measure.scaled_energy(float(t));den,bden=self.tree.scaled(float(t))
        x=[];beta=[]
        for i,op in enumerate(OPS):
            e,b=refs[op].scaled_energy(float(t))
            xx=(e+rem[i])/den[i]
            bb=(b+brem[i])/den[i]-xx*bden[i]
            x.append(xx);beta.append(bb-(BF if subtract_bf else 0))
        result=np.array([x,beta],dtype=np.longdouble);result.flags.writeable=False
        return result

    @lru_cache(maxsize=1024)
    def evaluate(self,t):
        """Rows are X1 and Delta_f, columns p,c,s, per continuum flavour."""
        return self._curve(t,self.measure,self.refs,True)

