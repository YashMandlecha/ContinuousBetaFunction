# Ported verbatim (imports adapted) from agent B's
# lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/endpoint_jacobi.py (sha256 ae288065df4c6590), 2026-10-30.
# Derivations and validation: that directory (GEOMETRIC_HEAT.md, COMPACT_IR_SUBTRACTION.md, FLOW_IR_COEFFICIENTS.md).
"""Endpoint-weighted Laplace transforms; B derivation, 2026-10-30.

On s=nu/Lambda in [0,1], use dR=s**alpha sum a_k P_k^(0,alpha)(2s-1) ds,
with alpha=n+1 for a t**n piece AFTER its infrared log is subtracted.
This module does not assert that any actual lattice remainder is bounded,
nor that a finite projection has a certified density error.

Rodrigues: DLMF18.5.5, Table18.5.1 (checked 2026-10-30).
Euler-Kummer integral: DLMF13.4.1 (its bold M equals 1F1/Gamma(b)).
Integrating Rodrigues by parts k times gives the exact transform below.
No time interpolation, lattice integral per t, or large-t expansion is used.
"""
from fractions import Fraction
from functools import lru_cache
from math import factorial
import mpmath as mp
import numpy as np


def ld(x):
    if isinstance(x, Fraction):
        return np.longdouble(x.numerator)/np.longdouble(x.denominator)
    return np.longdouble(x)


@lru_cache(maxsize=16)
def jacobi_chebyshev(alpha, K):
    """Exact coefficients of P_k^(0,alpha)(y) in T_j(y), k,j<=K."""
    alpha = Fraction(alpha)
    if alpha < 0 or K < 0:
        raise ValueError('Require alpha>=0 and K>=0')
    polynomials = [[Fraction(1)]]
    if K:
        polynomials.append([-alpha/2, (alpha+2)/2])
    for n in range(2, K+1):
        # Standard Jacobi recurrence, parameters (a,b)=(0,alpha).
        den = 2*n*(n+alpha)*(2*n+alpha-2)
        cx = (2*n+alpha-1)*(2*n+alpha)*(2*n+alpha-2)/den
        c0 = -(2*n+alpha-1)*alpha**2/den
        cm = -2*(n-1)*(n+alpha-1)*(2*n+alpha)/den
        p, q = polynomials[-1], polynomials[-2]
        new = [Fraction(0)]*(n+1)
        for j,c in enumerate(p):
            new[j] += c0*c
            if j == 0:
                new[1] += cx*c
            else:
                new[j-1] += cx*c/2
                new[j+1] += cx*c/2
        for j,c in enumerate(q):
            new[j] += cm*c
        polynomials.append(new)
    return tuple(tuple(v) for v in polynomials)


def project(moments, alpha):
    """Jacobi density coefficients from Chebyshev measure moments.

    Exact norm on [0,1] is integral s^alpha P_k^2 ds=1/(2k+alpha+1).
    Error/regularity of the density is NOT inferred from this finite transform.
    """
    mu = np.array(moments, dtype=np.longdouble)
    rows = jacobi_chebyshev(alpha, len(mu)-1)
    return np.array([(2*k+alpha+1)*sum((ld(c)*mu[j] for j,c in enumerate(p)), np.longdouble(0))
                     for k,p in enumerate(rows)], dtype=np.longdouble)


@lru_cache(maxsize=16)
def shifted_chebyshev(K):
    """Integer coefficients of T_k(2s-1), in monomial powers s^j."""
    rows = [[1]]
    if K:
        rows.append([-1,2])
    for k in range(1,K):
        a,b = rows[-1], rows[-2]
        new = [0]*(k+2)
        for j,c in enumerate(a):
            new[j] -= 2*c
            new[j+1] += 4*c
        for j,c in enumerate(b):
            new[j] -= c
        rows.append(new)
    return tuple(tuple(v) for v in rows)


@lru_cache(maxsize=16)
def log_moments(alpha, K):
    """Exact int_0^1 s^alpha log(s) T_k(2s-1) ds, alpha integer>=0."""
    if int(alpha) != alpha or alpha < 0:
        raise ValueError('Nonnegative integer alpha required')
    return tuple(sum((Fraction(-c, (j+alpha+1)**2) for j,c in enumerate(p)), Fraction(0))
                 for p in shifted_chebyshev(K))


@lru_cache(maxsize=512)
def kernel_table(z, alpha, K, digits=50):
    """Exact special-function kernels and their analytic z derivatives.

    I_k(z)=(-z)^k/k! B(k+alpha+1,k+1) 1F1(k+alpha+1;2k+alpha+2;-z).
    The hypergeometric factor is positive for real z>=0; it is evaluated
    directly at higher precision, avoiding polynomial cancellation.
    """
    if not np.isfinite(z) or z < 0 or alpha < 0:
        raise ValueError('Finite z>=0 and alpha>=0 required')
    with mp.workdps(digits):
        z = mp.mpf(float(z)); alpha = mp.mpf(alpha)
        values=[]; derivatives=[]
        for k in range(K+1):
            a=mp.mpf(k)+alpha+1; b=2*k+alpha+2
            if z == 0:
                value=1/(alpha+1) if k==0 else mp.mpf(0)
                derivative=(-1/(alpha+2) if k==0 else
                            -1/((alpha+2)*(alpha+3)) if k==1 else mp.mpf(0))
            else:
                pref=(-z)**k/mp.factorial(k)*mp.beta(a,k+1)
                value=pref*mp.hyp1f1(a,b,-z)
                derivative=k/z*value-pref*a/b*mp.hyp1f1(a+1,b+1,-z)
            values.append(np.longdouble(mp.nstr(value,digits)))
            derivatives.append(np.longdouble(mp.nstr(derivative,digits)))
    return np.array(values),np.array(derivatives)


def log_kernel_mp(z, alpha):
    """Integral s^alpha log(s) exp(-z*s) ds for integer alpha>=0.

    Small z uses an entire 2F2 function. For z>1, exact integration-by-parts
    recurrence starts from [Ei(-z)-EulerGamma-log(z)]/z. It is not an
    asymptotic recurrence and drops no exponential term.
    """
    if int(alpha)!=alpha or alpha<0:
        raise ValueError('Nonnegative integer alpha required')
    alpha=int(alpha);z=mp.mpf(z)
    if z<=1:
        a=mp.mpf(alpha+1)
        return -mp.hyper([a,a],[a+1,a+1],-z)/a**2
    value=(mp.ei(-z)-mp.euler-mp.log(z))/z
    for m in range(1,alpha+1):
        ordinary=mp.gammainc(m,0,z)/z**m
        value=(m*value+ordinary)/z
    return value


def evaluate(coefficients, alpha, power, t, support, log_coefficient=0):
    """Transform a polynomial weighted density plus exact log reference."""
    coeff=np.asarray(coefficients,dtype=np.longdouble)
    result=[]
    for tt in np.atleast_1d(np.asarray(t,float)):
        a,b=kernel_table(float(tt*support),alpha,len(coeff)-1)
        value=a@coeff;derivative=b@coeff
        if log_coefficient:
            with mp.workdps(50):
                z=mp.mpf(float(tt))*support
                value += ld(log_coefficient)*np.longdouble(mp.nstr(log_kernel_mp(z,alpha),50))
                derivative -= ld(log_coefficient)*np.longdouble(mp.nstr(log_kernel_mp(z,alpha+1),50))
        derivative *= support
        result.append([np.longdouble(tt)**power*value,
                       np.longdouble(tt)**power*derivative+
                       (power*np.longdouble(tt)**(power-1)*value if power else 0)])
    return np.array(result,dtype=np.longdouble).T


def bounded_density_error(epsilon, alpha, power, t, support):
    """Conditional exact bound when |delta density(s)|<=epsilon*s^alpha.

    Returns energy/derivative upper bounds. Supplying epsilon asserts an
    external density bound; moment envelopes alone do not establish it.
    """
    if epsilon<0 or support<=0 or t<0:
        raise ValueError('Require epsilon>=0,support>0,t>=0')
    with mp.workdps(50):
        z=mp.mpf(t)*support
        def positive(m):
            return 1/mp.mpf(m+1) if z==0 else mp.gammainc(m+1,0,z)/z**(m+1)
        a=positive(alpha);b=positive(alpha+1)
        value=epsilon*mp.mpf(t)**power*a
        derivative=epsilon*(mp.mpf(t)**power*support*b+
                            (power*mp.mpf(t)**(power-1)*a if power else 0))
        return float(value),float(derivative)
