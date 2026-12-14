# Ported verbatim (imports adapted) from agent B's
# lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/compact_rate.py (sha256 7f555542e5f940e5), 2026-10-30.
# Derivations and validation: that directory (GEOMETRIC_HEAT.md, COMPACT_IR_SUBTRACTION.md, FLOW_IR_COEFFICIENTS.md).
"""Exact compact rate-density transforms, derived by agent B, 2026-10-30.

Density C nu**alpha (1-nu/U)**m on [0,U], optionally times log(nu).
Euler's beta integral gives the Kummer transform. The logarithmic term
uses the existing finite incomplete-gamma/Ei identity. This adapter has
NO implicit Taylor-compensation term. All coefficients are explicit.
E(t)=t**power int density exp(-t*nu) dnu; scaled_energy returns
(t² E, t²[-t E']). No per-query momentum integration or t interpolation.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import comb
import mpmath as mp
import numpy as np
from ._b_endpoint_jacobi import log_kernel_mp


@lru_cache(maxsize=2048)
def kernels(t,alpha,U,m,power,digits=65):
    if not np.isfinite(t) or t<=0 or not U>0 or alpha<0 or int(alpha)!=alpha:
        raise ValueError('Require finite t>0, U>0 and integer alpha>=0')
    if min(m,power)<0 or int(m)!=m or int(power)!=power:
        raise ValueError('Require integer m,power>=0')
    with mp.workdps(digits):
        t=mp.mpf(float(t));U=mp.mpf(float(U));z=t*U
        ordinary=[];logs=[]
        for a in (alpha,alpha+1):
            v=mp.beta(a+1,m+1)*mp.hyp1f1(a+1,a+m+2,-z)
            ordinary.append(U**(a+1)*v)
            terms=[]
            for j in range(m+1):
                a1=a+j
                term=mp.gammainc(a1+1,0,z)/z**(a1+1)
                terms.append((-1)**j*comb(m,j)*(mp.log(U)*term+log_kernel_mp(z,a1)))
            logs.append(U**(a+1)*mp.fsum(terms))
        scale=t**(power+2)
        return tuple(tuple(np.longdouble(mp.nstr(x,digits)) for x in row) for row in
            ((scale*ordinary[0],scale*(t*ordinary[1]-power*ordinary[0])),
             (scale*logs[0],scale*(t*logs[1]-power*logs[0]))))


@dataclass(frozen=True)
class CompactRate:
    coefficient: str
    alpha: int
    U: float=1.
    m: int=8
    power: int=0
    log_coefficient: str='0'

    def scaled_energy(self,t):
        plain,log=kernels(float(t),self.alpha,self.U,self.m,self.power)
        c=np.longdouble(self.coefficient);cl=np.longdouble(self.log_coefficient)
        return np.asarray(plain)*c+np.asarray(log)*cl
