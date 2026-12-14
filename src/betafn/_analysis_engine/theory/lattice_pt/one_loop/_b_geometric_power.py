# Ported verbatim (imports adapted) from agent B's
# lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/geometric_power.py (sha256 1ab35fd4bb5d7d4d), 2026-10-30.
# Derivations and validation: that directory (GEOMETRIC_HEAT.md, COMPACT_IR_SUBTRACTION.md, FLOW_IR_COEFFICIENTS.md).
"""All-t geometric heat banks with an explicit t**n prefactor, agent B.

Same entire heat expansion as GEOMETRIC_HEAT.md. The normalized bound
uses weighted variation sum TV_a*(1+a^-1+...+a^-(n+2)). Only compression
of the supplied numerical measure is certified; IV integration is separate.
"""
from functools import lru_cache
import math
import warnings
import mpmath as mp
import numpy as np
from ._b_geometric_heat import fast_heat, fast_accept, GeometricHeat,OPS,upper_float


def uniform_power_bounds(a,TV,K,power=0,eta=0.,operator='s'):
    if a<=0 or TV<0 or min(K,power,eta)<0:raise ValueError('Invalid bound input')
    with mp.workdps(65):
        a=mp.mpf(float(a));TV=mp.mpf(float(TV));eta=mp.mpf(float(eta))
        m=K+1;n=power;c=3*a/2;d=a/2;C=mp.exp(-4)/mp.pi**4
        kappa={'s':mp.mpf(3),'p':mp.mpf(9)/5,'c':mp.mpf(9)/320}[operator];B=12/kappa
        S=lambda j:(mp.mpf(j)/(mp.e*a))**j if j else mp.mpf(1)
        factor=TV*d**m/(kappa*C*mp.factorial(m));j=m+n
        x=factor*(S(j)+4*S(j+1)+4*S(j+2))
        b=factor*((j+B)*S(j)+(c+4*(j+B))*S(j+1)+(4*c+4*(j+B))*S(j+2)+4*c*S(j+3))
        fx=eta*TV/(kappa*C)*(S(n)+4*S(n+1)+4*S(n+2))
        fb=eta*TV/(kappa*C)*((n+B)*S(n)+(2*a+4*(n+B))*S(n+1)
                                         +(8*a+4*(n+B))*S(n+2)+8*a*S(n+3))
        return dict(X1_truncation=upper_float(x),beta_truncation=upper_float(b),
                    X1_moment_rounding=upper_float(fx),beta_moment_rounding=upper_float(fb))


class GeometricPowerHeat(GeometricHeat):
    def __init__(self,segments,power=0,digits=65):
        if power<0 or int(power)!=power:raise ValueError('Require nonnegative integer power')
        self.power=power;super().__init__(segments,digits=digits)

    @lru_cache(maxsize=1024)
    def scaled_energy(self,t):
        """Port modification (A, 2026-11-01): vectorised long-double path with computed rounding bound (fast_heat),
        65-digit mpmath fallback (_scaled_energy_mp) when the bound is not <= 1e-13 relative."""
        if not np.isfinite(t) or t<=0:raise ValueError('Require finite t>0')
        if self._A is not None:
            e,b,be,bb=fast_heat(self._A,self._C,t,self.power);sc=np.longdouble(t)**(self.power+2)
            if fast_accept(np.concatenate([e,b]),np.concatenate([be,bb]),sc):
                return tuple(tuple(np.longdouble(x) for x in row) for row in (sc*e,sc*b))
        return self._scaled_energy_mp(t)

    def _scaled_energy_mp(self,t):
        with mp.workdps(self.digits):
            t=mp.mpf(float(t));energy=[mp.mpf(0) for _ in OPS];beta=energy.copy();n=self.power
            for a,vectors in self.rows:
                c=3*a/2;d=a/2;z=t*d;heat=mp.exp(-t*c)
                for i,coeff in enumerate(vectors):
                    value=coeff[-1];prime=mp.mpf(0)
                    for term in reversed(coeff[:-1]):prime=prime*z+value;value=value*z+term
                    energy[i]+=heat*value
                    beta[i]+=heat*((t*c-n)*value-t*d*prime)
            scale=t**(n+2);smallest=mp.mpf(str(np.finfo(np.longdouble).smallest_subnormal))
            largest=mp.mpf(str(np.finfo(np.longdouble).max))
            def emit(v):
                v*=scale
                if not mp.isfinite(v) or abs(v)>largest:raise ArithmeticError('Heat output exceeds numerical range')
                if abs(v)<smallest/2:return np.longdouble(0)
                with warnings.catch_warnings():       # port modification (A): subnormal parse warning, value correct
                    warnings.simplefilter('ignore', RuntimeWarning)
                    return np.longdouble(mp.nstr(v,self.digits))
            return tuple(tuple(emit(v) for v in row) for row in (energy,beta))
