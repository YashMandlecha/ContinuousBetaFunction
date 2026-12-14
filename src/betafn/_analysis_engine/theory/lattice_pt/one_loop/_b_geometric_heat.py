# Ported verbatim (imports adapted) from agent B's
# lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/geometric_heat.py (sha256 26eafbe81344e3fa), 2026-10-30.
# Derivations and validation: that directory (GEOMETRIC_HEAT.md, COMPACT_IR_SUBTRACTION.md, FLOW_IR_COEFFICIENTS.md).
"""Uniform-in-t heat compression on geometric rate intervals, B derivation.

For nu in [a,2a], a>0, c=3a/2,d=a/2, expand exp(-t*nu) about c.
The coefficients are the fixed moments int[(nu-c)/d]^j dR. This is an
entire heat expansion with an ALL-t weighted remainder bound, not a
large-t asymptotic replacement or interpolation. GEOMETRIC_HEAT.md proves
the bounds, including the exact s-tree normalization. Integration error in
the supplied measure is completely separate from compression error.
"""
from functools import lru_cache
import math
import warnings
import mpmath as mp
import numpy as np
OPS=('p','c','s')
LD_EPS=np.finfo(np.longdouble).eps
FAST_REL_TOL=1e-13      # fast path accepted when its a-priori rounding bound is <= this x |result| (else 65-digit mpmath)


def fast_heat(A,C,t,power=0):
    """Vectorised long-double evaluation of sum_rows exp(-t c) P_row(t d), c = 3a/2, d = a/2 (agent A, 2026-11-01).

    A [R] lower endpoints, C [R, 3, K+1] Taylor coefficients (as in GeometricHeat.rows). Returns (energy[3], beta[3],
    bound_e[3], bound_b[3]) WITHOUT the t^(power+2) scale: energy = sum heat P, beta = sum heat ((t c - n) P - t d P'),
    and the a-priori rounding bounds eps (2K+4) sum heat (sum |c_j| z^j [+ derivative terms]) of Horner's rule, the
    standard backward-error bound |p - fl(p)| <= gamma_2K sum |c_j||z|^j for degree-K Horner evaluation (N. J. Higham,
    Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM 2002, doi:10.1137/1.9780898718027, the chapter on
    polynomials; equation number not checked). On each geometric interval the coefficients are moments of
    [(nu - c)/d]^j/j!, so sum |c_j| z^j <= TV e^z and heat x that <= TV e^(-2z): the bound is small for every t, and is
    computed, not assumed. Toolkit choice (agent A, 2026-11-01) replacing 65-digit evaluation for speed."""
    t=np.longdouble(t);z=(t*A/2)[:,None];heat=np.exp(-t*3*A/2)[:,None]
    K=C.shape[-1]-1;value=C[...,K].copy();prime=np.zeros_like(value);av=np.abs(C[...,K]);ap=np.zeros_like(av)
    absC=np.abs(C)
    with np.errstate(over='ignore',invalid='ignore'):
        for j in range(K-1,-1,-1):
            prime=prime*z+value;value=value*z+C[...,j];ap=ap*z+av;av=av*z+absC[...,j]
        n=power;tc=(t*3*A/2)[:,None];td=z
        energy=np.sum(heat*value,axis=0);beta=np.sum(heat*((tc-n)*value-td*prime),axis=0)
        g=LD_EPS*(2*K+4)
        bound_e=g*np.sum(heat*av,axis=0);bound_b=g*np.sum(heat*(np.abs(tc-n)*av+td*ap),axis=0)
    return energy,beta,bound_e,bound_b


def _rows_to_arrays(rows):
    A=np.array([np.longdouble(mp.nstr(a,40)) for a,_ in rows],dtype=np.longdouble)
    K=max(len(c) for _,v in rows for c in v)
    C=np.zeros((len(rows),len(OPS),K),dtype=np.longdouble)
    for r,(_,vectors) in enumerate(rows):
        for i,coeff in enumerate(vectors):
            C[r,i,:len(coeff)]=[np.longdouble(mp.nstr(c,40)) for c in coeff]
    return A,C


def fast_accept(values,bounds,scale):
    """True when every scaled value is finite and every scaled rounding bound <= FAST_REL_TOL x |scaled value| (or the
    bound itself is below the long-double underflow scale)."""
    v=np.asarray(values)*scale;b=np.asarray(bounds)*scale
    return bool(np.all(np.isfinite(v))and np.all(np.isfinite(b))and np.all(b<=FAST_REL_TOL*np.abs(v)+np.finfo(np.longdouble).tiny))


def upper_float(value):
    return math.nextafter(float(value),math.inf) if value else 0.


def uniform_bounds(a,TV,K,coefficient_radius=0.,operator='s'):
    """Real-arithmetic bounds, evaluated at65digits then rounded outward.

    TV bounds the supplied measure on [a,2a]. coefficient_radius bounds
    every normalized monomial moment error by that number times TV.
    Full IV quadrature errors are not covered by this function.
    """
    if a<=0 or TV<0 or K<0 or coefficient_radius<0:raise ValueError('Invalid geometric interval bound')
    with mp.workdps(65):
        a=mp.mpf(float(a));TV=mp.mpf(float(TV));eta=mp.mpf(float(coefficient_radius))
        m=K+1;c=3*a/2;d=a/2;C=mp.exp(-4)/mp.pi**4
        kappa={'s':mp.mpf(3),'p':mp.mpf(9)/5,'c':mp.mpf(9)/320}[operator]
        B=12/kappa
        S=lambda n:(mp.mpf(n)/(mp.e*a))**n if n else mp.mpf(1)
        factor=TV*d**m/(kappa*C*mp.factorial(m))
        x=factor*(S(m)+4*S(m+1)+4*S(m+2))
        b=factor*((m+B)*S(m)+(c+4*(m+B))*S(m+1)
                  +(4*c+4*(m+B))*S(m+2)+4*c*S(m+3))
        fx=eta*TV/(kappa*C)*(1+4*S(1)+4*S(2))
        fb=eta*TV/(kappa*C)*(B+(2*a+4*B)*S(1)+(8*a+4*B)*S(2)+8*a*S(3))
        return dict(X1_truncation=upper_float(x),beta_truncation=upper_float(b),
                    X1_moment_rounding=upper_float(fx),beta_moment_rounding=upper_float(fb))


class GeometricHeat:
    """Immutable numerical heat polynomial banks; no t-dependent sampling."""
    def __init__(self,segments,field='moments',digits=65):
        self.digits=digits;self.rows=[]
        with mp.workdps(digits):
            for segment in segments:
                raw=segment['lower']
                a=mp.mpf(float(raw)) if isinstance(raw,(float,int)) else mp.mpf(raw)
                if a<=0:raise ValueError('Geometric intervals require positive lower endpoints')
                vectors=[]
                for op in OPS:
                    mu=segment[field][op]
                    vectors.append(tuple((-1)**j*mp.mpf(str(value))/mp.factorial(j) for j,value in enumerate(mu)))
                self.rows.append((a,tuple(vectors)))
        self.rows=tuple(self.rows)
        self._A,self._C=_rows_to_arrays(self.rows) if self.rows else (None,None)

    @lru_cache(maxsize=1024)
    def scaled_energy(self,t):
        """Return t²E and t²(-t E') for all three operators at the same t.

        Port modification (A, 2026-11-01): vectorised long-double Horner evaluation with its computed rounding bound
        (fast_heat); the original 65-digit mpmath evaluation below is used only when that bound is not <= 1e-13
        relative (or a value is non-finite). Numbers agree with the mpmath path to that bound."""
        if not np.isfinite(t) or t<0:raise ValueError('Require finite t>=0')
        if self._A is not None and t>0:
            e,b,be,bb=fast_heat(self._A,self._C,t,0);tt=np.longdouble(t)
            # beta row of this class is -t^3 sum heat (d P' - c P) = t^2 (heat ((tc) P - td P')) with power 0
            if fast_accept(np.concatenate([e,b]),np.concatenate([be,bb]),tt*tt):
                return tuple(tuple(np.longdouble(x) for x in row) for row in (tt*tt*e,tt*tt*b))
        return self._scaled_energy_mp(t)

    def _scaled_energy_mp(self,t):
        with mp.workdps(self.digits):
            t=mp.mpf(float(t));energy=[mp.mpf(0) for _ in OPS];derivative=energy.copy()
            for a,vectors in self.rows:
                c=3*a/2;d=a/2;z=t*d;heat=mp.exp(-t*c)
                for i,coeff in enumerate(vectors):
                    value=coeff[-1];prime=mp.mpf(0)
                    for term in reversed(coeff[:-1]):
                        prime=prime*z+value;value=value*z+term
                    energy[i]+=heat*value
                    derivative[i]+=heat*(d*prime-c*value)
            smallest=mp.mpf(str(np.finfo(np.longdouble).smallest_subnormal))
            largest=mp.mpf(str(np.finfo(np.longdouble).max))
            def emit(v):
                if not mp.isfinite(v) or abs(v)>largest:
                    raise ArithmeticError('Geometric heat value exceeds the output range')
                if abs(v)<smallest/2:
                    return np.longdouble(0)  # Exact round-to-nearest underflow.
                # Port modification (A, 2026-10-30): numpy flags parsing a SUBNORMAL long double (|v| ~ 1e-4940, from
                # heat factors at huge t) as an 'overflow' RuntimeWarning although the returned value is correct.
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    return np.longdouble(mp.nstr(v,self.digits))
            return tuple(tuple(emit(v) for v in row)
                         for row in ([t*t*v for v in energy],[-t**3*v for v in derivative]))
