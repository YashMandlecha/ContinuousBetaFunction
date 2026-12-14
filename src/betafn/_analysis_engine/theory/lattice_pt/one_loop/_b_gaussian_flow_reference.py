# Ported verbatim (imports adapted) from agent B's
# lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/gaussian_flow_reference.py (sha256 c095716b74896eca), 2026-10-30.
# Derivations and validation: that directory (GEOMETRIC_HEAT.md, COMPACT_IR_SUBTRACTION.md, FLOW_IR_COEFFICIENTS.md).
"""Exact elementary Gaussian-window reference for B flow powers1/2.

Agent B derivation; FLOW_IR_COEFFICIENTS.md and flow_gaussian_primitives.json.
All dilogarithms cancel: the closed primitives contain only rational terms
and logarithms. Stabilized normalized log remainders use the exact Gauss
identity (log(1+z)-z)/z²=-2F1(1,2;3;-z)/2. No t grid, query quadrature,
or asymptotic replacement.

Window exp[-sigma(r+s+u)] for cubic diagrams, exp[-2sigma(r+s)]
for quartic contact. The full lattice difference must be added separately.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import mpmath as mp
import numpy as np


def R(z):return -mp.hyp2f1(1,2,3,-z)/2
def Rp(z):return mp.hyp2f1(2,3,4,-z)/3


def F1_at_a(b):
    return (mp.mpf(45)/4*(mp.log1p(b/2)-mp.log1p(-b/2))
            -mp.mpf(9)/4*mp.hyp2f1(1,1,2,b*b/4))


def f1_at_a(b):
    return 9*(b-10)/(2*(4-b*b))+9*b/8*R(-b*b/4)


def F2(x):
    z=-x/4;D=2-x
    return (-mp.mpf(3)/4*R(z)-12*mp.log1p(z)/D**2
            -3*x*(4-x)/D**2*mp.log(x)-mp.mpf(39)/4*mp.log(4-x))


def f2(x):
    return (mp.hyp2f1(2,3,4,x/4)/16
            -24*(mp.log(x)+mp.log1p(-x/4))/(2-x)**3
            +3*(2-9*x)/(4*(4-x)*(2-x)))


def F3_low(x):
    h=mp.log(x)+mp.log1p(-x/4)
    return mp.mpf(39)/4*(mp.log(x)-mp.log(4-x))-3/(x-2)-12*h/(x-2)**3-18/(x-4)


def F3_high(delta):
    x=2-delta
    return (mp.mpf(39)/4*(mp.log1p(-delta/2)-mp.log1p(delta/2))
            +3*delta/4*R(-delta*delta/4)+18/(2+delta))


def xF3_low(x):
    coefficient=mp.mpf(3)/2*x*x*(x-6)/(x-2)**3
    return (coefficient*mp.log(x)+(coefficient-21)*mp.log1p(-x/4)
            -39*mp.log(2)-6/(x-2)-72/(x-4))


def xF3_high(delta):
    x=2-delta
    return (mp.mpf(9)/2+(3*delta/2-9*delta*delta/8)*R(-delta*delta/4)
            +72/(2+delta)+mp.mpf(3)/2*mp.log(x)-mp.mpf(39)/2*mp.log(2+delta))


def F4(x):
    z=-x/4;w=-x*x/4
    return ((9-18*x)*mp.log(x)+63*mp.log(2)+18*x*(mp.log1p(w)-mp.log1p(z))
            +12*mp.log1p(x/2)+36*mp.log1p(z)-21*mp.log1p(-x/2)
            +mp.mpf(9)/2*R(z)-3*x*R(w))


def f4(x):
    z=-x/4;w=-x*x/4
    return (9/x-18*mp.log(x)-18+18*(mp.log1p(w)-mp.log1p(z))
            +18*x*((-x/2)/(1+w)+mp.mpf(1)/4/(1+z))
            +6/(1+x/2)-9/(1+z)+mp.mpf(21)/2/(1-x/2)
            -mp.mpf(9)/8*Rp(z)-3*R(w)+mp.mpf(3)/2*x*x*Rp(w))


@dataclass(frozen=True)
class GaussianFlowReference:
    sigma: float=1.
    digits: int=65

    @lru_cache(maxsize=2048)
    def scaled_energy(self,t):
        """Return t² E_ref and t²[-t E_ref'] for powers1/2 together."""
        if not np.isfinite(t) or t<=0 or not np.isfinite(self.sigma) or self.sigma<=0:
            raise ValueError('Require finite t,sigma>0')
        extra=max(0,int(-3*(math.log10(t)-math.log10(self.sigma))))
        with mp.workdps(self.digits+extra):
            t=mp.mpf(float(t));sigma=mp.mpf(float(self.sigma));T=t+sigma;a=t/T;b=sigma/T
            L2=mp.log(2);L3=mp.log(3)
            F10=mp.mpf(81)/4*L3-18*L2
            F21=48*L2-mp.mpf(135)/4*L3-3
            F31=9+mp.mpf(9)/4*L3-24*L2
            xF31=30-mp.mpf(27)/2*L3-12*L2
            F41=6+72*L3-48*L2
            f3b=F3_low(b);f3c=F3_high(b)
            J1=F1_at_a(b)-F10+F21-F2(b)
            J3=xF31-F31+(b*f3b-xF3_low(b)+(2-b)*f3c-xF3_high(b))/2
            J4=F41-F4(b)
            J=J1+J3+J4/2
            endpoint=f1_at_a(b)+f2(b)+(f3c-f3b)/2+f4(b)/2
            factor=a*a/(256*mp.pi**4)
            result=(factor*J,factor*(2*a*J-a*b*endpoint))
            return tuple(np.longdouble(mp.nstr(v,self.digits)) for v in result)


def exact_leading_constants():
    """Dimensionless endpoint constants, all in rational/log(2)/log(3)."""
    with mp.workdps(65):
        c1=(-mp.mpf(45)/8+mp.mpf(171)/2*mp.log(2)-54*mp.log(3))/(512*mp.pi**4)
        e3=(-mp.mpf(3)/4+mp.mpf(81)/2*mp.log(2)-mp.mpf(63)/4*mp.log(3))/(256*mp.pi**4)
        e4=(mp.mpf(33)/4+72*mp.log(3)-102*mp.log(2))/(512*mp.pi**4)
        return dict(C1_cont=mp.nstr(c1,60),E3=mp.nstr(e3,60),E4_G=mp.nstr(e4,60))
