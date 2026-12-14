# Ported verbatim (imports adapted) from agent B's
# lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/geometric_tree.py (sha256 b8350ccfd31abeab), 2026-10-30.
# Derivations and validation: that directory (GEOMETRIC_HEAT.md, COMPACT_IR_SUBTRACTION.md, FLOW_IR_COEFFICIENTS.md).
"""Exact tree split with a numerical IV remainder, B 2026-10-30.

The defining tree function holds for all t>0. Finite quadrature-bank errors
are retained separately. The Wilson baseline and compact radial add-back
are exact special functions, and the full remainder is retained.
"""
from functools import lru_cache
import numpy as np
from ._b_compact_ir import CompactIR
from ._b_geometric_heat import GeometricHeat,OPS
from ._b_wilson_tree_exact import scaled_tree_s


class GeometricTree:
    def __init__(self,bank):
        self.measure=GeometricHeat(bank['segments'])
        self.reference={op:CompactIR(0.,dict(p=-1/6,c=-2/3,s=0.)[op],2.,4) for op in OPS}

    @lru_cache(maxsize=1024)
    def scaled(self,t):
        if not np.isfinite(t) or t<=0:raise ValueError('Tree-normalized coupling requires finite t>0')
        s,bs=scaled_tree_s(float(t));rem,brem=self.measure.scaled_energy(float(t))
        energies=[];betas=[]
        for i,op in enumerate(OPS):
            rr,br=self.reference[op].scaled_energy(float(t))
            den=s+rr+rem[i];beta_energy=s*bs+br+brem[i]
            if den<=0:raise ArithmeticError('Numerical tree denominator lost positivity')
            energies.append(den);betas.append(beta_energy/den)
        result=np.array([energies,betas],dtype=np.longdouble);result.flags.writeable=False
        return result
