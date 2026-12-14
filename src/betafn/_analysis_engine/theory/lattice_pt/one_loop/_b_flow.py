# Ported verbatim (imports adapted, unused research-only parts removed) from agent B's
# lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/geometric_flow.py (sha256 fe20b70d96a057be), 2026-10-30.
# Derivations and validation: that directory (GEOMETRIC_HEAT.md, COMPACT_IR_SUBTRACTION.md, FLOW_IR_COEFFICIENTS.md).
"""B gauge-flow/observable evaluator (GeometricGaugeFlow) and its compact R0 reference rules (reference_rules), agent B."""
from functools import lru_cache
import mpmath as mp
import numpy as np
from ._b_geometric_heat import GeometricHeat
from ._b_geometric_power import GeometricPowerHeat
from ._b_geometric_tree import GeometricTree
from ._b_gaussian_flow_reference import GaussianFlowReference
from ._b_compact_rate import CompactRate
from ._b_compact_ir import cutoff
LD=np.longdouble
OPS=('p','c','s')


def density_coefficients():
    with mp.workdps(65):
        l=mp.log(mp.mpf(4)/3);pi4=mp.pi**4
        c0=(-27*l/(256*pi4),mp.mpf(9)/(512*pi4))
        c2=(( (13-54*l)/(4096*pi4),3*(1+12*l)/(4096*pi4),7*(7-36*l)/(12288*pi4)),
            (-mp.mpf(9)/(16384*pi4),-mp.mpf(81)/(16384*pi4),mp.mpf(15)/(16384*pi4)))
        return tuple(mp.nstr(x,60) for x in c0),tuple(tuple(mp.nstr(x,60) for x in row) for row in c2)


def reference_rules(U=1.,m=8):
    c0,c2=density_coefficients();output=[]
    with mp.workdps(65):
        for oi in range(3):
            a=mp.fsum(mp.mpf(x) for x in c0)
            b=mp.fsum(mp.mpf(row[oi]) for row in c2)+m*a/U
            output.append((CompactRate(mp.nstr(a,60),1,U,m),CompactRate(mp.nstr(b,60),2,U,m)))
    return tuple(output)


class GeometricGaugeFlow:
    ready_for_fit=False

    def __init__(self,flow_banks,tree_bank,zero_bank=None,sigma=1.,Ih=None,U=1.,m=8):
        self.measures=tuple(GeometricPowerHeat(b['segments'],b['power']) for b in flow_banks)
        self.zero=GeometricHeat(zero_bank['segments']) if zero_bank else None
        self.tree=tree_bank if isinstance(tree_bank,GeometricTree) else GeometricTree(tree_bank)
        self.gaussian=GaussianFlowReference(sigma);self.zero_refs=reference_rules()
        with mp.workdps(65):
            if Ih is None:raise ValueError('Supply the matched hard constant Ih (artifact field)')
            value=mp.mpf(Ih)
            self.hard=CompactRate(mp.nstr(value/(64*mp.pi**2),60),1,2*U,m)

    @lru_cache(maxsize=1024)
    def scaled_energy(self,t):
        value=np.sum([np.asarray(m.scaled_energy(t)) for m in self.measures],axis=0)
        value+=np.asarray(self.gaussian.scaled_energy(t))[:,None]
        value+=np.asarray(self.hard.scaled_energy(t))[:,None]
        if self.zero is not None:
            value+=np.asarray(self.zero.scaled_energy(t))
            for i,refs in enumerate(self.zero_refs):value[:,i]+=np.sum([r.scaled_energy(t) for r in refs],axis=0)
        value.flags.writeable=False;return value

    @lru_cache(maxsize=1024)
    def evaluate(self,t):
        """Rows[X1_B,-tX1_Bprime], columns[p,c,s]; no b0 term added."""
        den,bden=self.tree.scaled(t);value,beta=self.scaled_energy(t);X=value/den
        out=np.array([X,beta/den-X*bden],dtype=np.longdouble);out.flags.writeable=False
        return out
