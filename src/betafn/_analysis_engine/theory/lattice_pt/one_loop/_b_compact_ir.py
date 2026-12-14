# Ported verbatim (imports adapted) from agent B's
# lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/compact_ir.py (sha256 ad10755a5b5aff1f), 2026-10-30.
# Derivations and validation: that directory (GEOMETRIC_HEAT.md, COMPACT_IR_SUBTRACTION.md, FLOW_IR_COEFFICIENTS.md).
"""Exact compact radial IR counterterms; B derivation, 2026-10-30.

With h=2sin(p/2), u=h^2 and U<4, the ball u<U lies wholly inside
the momentum cube. Its normalized four-dimensional measure is u du/(16pi^2).
Multiply the pointwise soft coefficients by w(u)=(1-u/U)^m on [0,U]:

    C(u)=[Q0+u*(Q2+m*Q0/U)] w(u).

This is an exact add/subtract identity. C=Q0+Q2*u+O(u^2), and the
whole remainder is retained. The transform is a Kummer 1F1 function via
its Euler integral (verified earlier in ENDPOINT_JACOBI.md, DLMF13.4.1).
No numerical momentum integral or large-flow-time expansion is evaluated
per query. Unknown coefficient and remainder errors remain unknown.
"""
from dataclasses import dataclass
from functools import lru_cache
import mpmath as mp
import numpy as np


def cutoff(u,U=1.,m=8):
    u=np.asarray(u)
    if not (0<U<4 and isinstance(m,int) and m>=2):
        raise ValueError('Require 0<U<4 and integer m>=2')
    return np.maximum(1-u/U,0)**m


def pointwise_counterterm(u,phi0,phi2,U=1.,m=8):
    return (phi0+u*(phi2+m*phi0/U))*cutoff(u,U,m)


@lru_cache(maxsize=1024)
def radial_kernels(t,U=1.,m=8,digits=60):
    """Return t^2 I_n and t^2*(-t dI_n/dt), n=0,1, stably.

    I_n=int_0^U u^(n+1)(1-u/U)^m exp(-2tu) du.
    Scaling is performed before conversion, allowing arbitrarily large
    finite float64 t without spurious underflow in the normalized kernel.
    """
    if not np.isfinite(t) or t<0 or not 0<U<4 or not isinstance(m,int) or m<2:
        raise ValueError('Require finite t>=0, 0<U<4, integer m>=2')
    with mp.workdps(digits):
        t=mp.mpf(float(t));U=mp.mpf(float(U));z=2*t*U
        ints=[U**(n+2)*mp.beta(n+2,m+1)*mp.hyp1f1(n+2,n+m+3,-z)
              for n in range(3)]
        values=[t*t*ints[n] for n in (0,1)]
        beta=[2*t**3*ints[n+1] for n in (0,1)]
        return tuple(tuple(np.longdouble(mp.nstr(v,digits)) for v in row)
                     for row in (values,beta))


@dataclass(frozen=True)
class CompactIR:
    Q0: float
    Q2: float
    U: float=1.
    m: int=8

    def scaled_energy(self,t):
        """Return t^2 E_CT and t^2*(-t E_CT'), without t differentiation."""
        a,b=radial_kernels(float(t),self.U,self.m)
        coeff=np.array([self.Q0,self.Q2+self.m*self.Q0/self.U],dtype=np.longdouble)
        with mp.workdps(60):norm=np.longdouble(mp.nstr(16*mp.pi**2,60))
        return np.dot(a,coeff)/norm,np.dot(b,coeff)/norm

    def evaluate(self,t):
        """Return E_CT,E_CT'; t=0 handled by the exact beta integrals."""
        if t==0:
            with mp.workdps(60):
                U=mp.mpf(float(self.U));m=self.m
                c=[mp.mpf(float(self.Q0)),mp.mpf(float(self.Q2))+m*mp.mpf(float(self.Q0))/U]
                value=sum(c[n]*U**(n+2)*mp.beta(n+2,m+1) for n in (0,1))/(16*mp.pi**2)
                derivative=-2*sum(c[n]*U**(n+3)*mp.beta(n+3,m+1) for n in (0,1))/(16*mp.pi**2)
                return tuple(np.longdouble(mp.nstr(v,60)) for v in (value,derivative))
        value,beta=self.scaled_energy(t);tt=np.longdouble(t)
        return value/tt**2,-beta/tt**3


@lru_cache(maxsize=1024)
def radial_log_kernels(t,U=1.,m=8,digits=70):
    """Exact transforms with an extra log(u), scaled like radial_kernels.

    Finite polynomial expansion keeps every incomplete-gamma/Ei term.
    This is a special-function evaluation, not per-t momentum cubature.
    """
    from math import comb
    from ._b_endpoint_jacobi import log_kernel_mp
    if not np.isfinite(t) or t<0 or not 0<U<4 or not isinstance(m,int) or m<2:
        raise ValueError('Require finite t>=0, 0<U<4, integer m>=2')
    with mp.workdps(digits):
        t=mp.mpf(float(t));U=mp.mpf(float(U));z=2*t*U
        ints=[]
        for n in range(3):
            terms=[]
            for j in range(m+1):
                alpha=n+j+1
                ordinary=(mp.gammainc(alpha+1,0,z)/z**(alpha+1)
                          if z else 1/mp.mpf(alpha+1))
                terms.append((-1)**j*comb(m,j)*
                             (mp.log(U)*ordinary+log_kernel_mp(z,alpha)))
            ints.append(U**(n+2)*mp.fsum(terms))
        return tuple(tuple(np.longdouble(mp.nstr(v,digits)) for v in row)
                     for row in ([t*t*ints[n] for n in (0,1)],
                                 [2*t**3*ints[n+1] for n in (0,1)]))


@dataclass(frozen=True)
class CompactLogIR:
    constant: CompactIR
    logarithm: CompactIR

    def __post_init__(self):
        if (self.constant.U,self.constant.m)!=(self.logarithm.U,self.logarithm.m):
            raise ValueError('Constant and logarithm require the same cutoff')

    def scaled_energy(self,t):
        value,beta=self.constant.scaled_energy(t)
        term=self.logarithm;a,b=radial_log_kernels(float(t),term.U,term.m)
        coeff=np.array([term.Q0,term.Q2+term.m*term.Q0/term.U],dtype=np.longdouble)
        with mp.workdps(60):norm=np.longdouble(mp.nstr(16*mp.pi**2,60))
        return value+np.dot(a,coeff)/norm,beta+np.dot(b,coeff)/norm


def fermion_reference(R2_trace,R4_trace,operator,U=1.,m=8):
    """Exact compact reference, with supplied finite-precision UV constants.

    R4_trace is the p-coordinate angular average. The coefficients originate
    from t-independent 4D integrals; their uncertainty is not set to zero.
    """
    with mp.workdps(60):
        bf=1/(24*mp.pi**2)
        cPV=((mp.log(3)-3*mp.log(2))/6+mp.mpf(5)/18)/(4*mp.pi**2)
        dPV=11/(720*mp.pi**2)
        cR=mp.mpf(float(R2_trace))/3;R4=mp.mpf(float(R4_trace))
        multiplicity={'s':1,'p':2,'c':5}[operator]
        a=mp.mpf(1-multiplicity)/6+mp.mpf(3)/8
        Q0=-3*(cPV+cR)
        Q2=-R4+cR*(mp.mpf(multiplicity)/6-mp.mpf(1)/2)-cPV*a-3*dPV+bf/8
        log0=3*bf;log2=bf*a
        return CompactLogIR(CompactIR(float(Q0),float(Q2),U,m),
                            CompactIR(float(log0),float(log2),U,m))
