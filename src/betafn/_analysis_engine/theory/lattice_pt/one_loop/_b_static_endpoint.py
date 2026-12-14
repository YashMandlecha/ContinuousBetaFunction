# Ported verbatim (imports adapted, modules merged) from agent B's lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/
#   compact_spectral_counter.py (sha256 0cf70881f6818487), endpoint_soft_basis.multiply/monomials (f90463b6dc18d3fc),
#   compact_angular_control.py (f9db18f4c77d115e), flow_endpoint_all_t.py (b31e22cadf7c27ce),
#   density_outer_control.py (b9d71befa1f1ec38), 2026-10-31. Module docstrings retained as comments below.
# Derivations and validation: that directory (DETERMINISTIC_FLOW_ASSEMBLY.md, B_flow_completed_components_target1e6_handoff.json).
"""Static endpoint flow component (B's exact mu-endpoint split): IV IR sources + finite-volume UV banks + exact compact
spectral counterterm + retained outer-density control with independent 4D heat addback, derived by agent B.
No t interpolation and no query-time momentum integration."""
from fractions import Fraction
from functools import lru_cache
from math import comb, factorial
import mpmath as mp
import numpy as np
from ._b_endpoint_jacobi import log_kernel_mp
from ._b_geometric_heat import GeometricHeat
from ._b_geometric_tree import GeometricTree
LD = np.longdouble


# --- compact_spectral_counter.py ---
# Exact heat transforms of a compact polynomial/log auxiliary density.
# 
# Full (1-(u/U)^j)^m partition is retained. This auxiliary is subtracted at
# every positive source node and added analytically; it never replaces the
# physical remainder. Large powers require additional working precision in
# the exact logarithmic recurrence near z=1 (upward recurrence is ill
# conditioned there). No time grid or queried momentum integration is used.
class CompactSpectralCounter:
    def __init__(self, coefficients, U=1., j=4, m=16):
        self.coefficients=tuple(tuple((int(k),int(e),str(c)) for k,e,c in row) for row in coefficients)
        if len(self.coefficients)!=3 or U<=0 or j<1 or m<1:
            raise ValueError('Require three operator rows and a positive compact partition')
        if any(k<0 or e not in (0,1) for row in self.coefficients for k,e,c in row):
            raise ValueError('Require nonnegative integer powers and log degrees0/1')
        self.U=U;self.j=j;self.m=m

    def density(self,u):
        u=LD(u)
        if u<=0:raise ValueError('Require positive radial invariant')
        return np.array([sum((LD(c)*u**k*(np.log(u) if e else 1)
                             for k,e,c in row),LD(0)) for row in self.coefficients])

    @lru_cache(maxsize=1024)
    def scaled_energy(self,t):
        if not np.isfinite(t) or t<=0:raise ValueError('Require finite positive t')
        maximum=max(k+2+self.j*self.m for row in self.coefficients for k,e,c in row)
        # A priori amplification bound for the upward recurrence at z>1:
        # alpha! / z^alpha <= alpha!. Keep100 significant digits beyond it.
        digits=100+int(mp.loggamma(maximum+1)/mp.log(10))+2
        with mp.workdps(digits):
            tt=mp.mpf(float(t));U=mp.mpf(str(self.U));z=2*tt*U
            if z<=1:
                ordinary=[mp.hyp1f1(a+1,a+2,-z)/(a+1) for a in range(maximum+1)]
                logarithm=[log_kernel_mp(z,a) for a in range(maximum+1)]
            else:
                # Exact integration-by-parts recurrences, including the
                # COMPLETE exp(-z) endpoint. Avoid mpmath's lower-gamma
                # hypercomb path, which stalls for some huge arguments.
                # Working precision above covers worst upward amplification.
                end=mp.exp(-z);ordinary=[-mp.expm1(-z)/z]
                logarithm=[(mp.ei(-z)-mp.euler-mp.log(z))/z]
                for a in range(1,maximum+1):
                    logarithm.append((a*logarithm[-1]+ordinary[-1])/z)
                    ordinary.append((a*ordinary[-1]-end)/z)
            memo={}
            def integral(a,e):
                # Port modification (A, 2026-11-01): memoised within one call (identical arithmetic, ~160x fewer calls).
                if (a,e) not in memo:
                    v=ordinary[a] if not e else mp.log(U)*ordinary[a]+logarithm[a]
                    memo[(a,e)]=U**(a+1)*v
                return memo[(a,e)]
            values=np.zeros((2,3),dtype=LD)
            for op,row in enumerate(self.coefficients):
                for derivative in (0,1):
                    terms=[]
                    for k,e,c in row:
                        for i in range(self.m+1):
                            a=k+1+self.j*i+derivative
                            terms.append(mp.mpf(c)*(-1)**i*comb(self.m,i)/U**(self.j*i)*integral(a,e))
                    value=tt**2*(2*tt if derivative else 1)*mp.fsum(terms)/(16*mp.pi**2)
                    smallest=mp.mpf(str(np.finfo(LD).smallest_subnormal))
                    values[derivative,op]=LD(0) if abs(value)<smallest/2 else LD(mp.nstr(value,75))
        return values


# --- endpoint_soft_basis.py ---
# Finite hypercubic auxiliary bases for even endpoint soft coefficients.
# 
# Agent B degree counting: degree2m uses symmetric polynomials in v_mu²
# of weighted degree<=2m+3, with sum(v_mu²)=1. The free invariant ring in
# four dimensions is generated by s2,s3,s4. This is a source counterterm
# construction; the full physical remainder is always kept.
def multiply(left,right):
    out={}
    for a,c in left.items():
        for b,d in right.items():
            e=tuple(x+y for x,y in zip(a,b));out[e]=out.get(e,0)+c*d
    return out


@lru_cache(maxsize=None)
def monomials(power):
    result={(0,0,0,0):1}
    for exponent,count in zip((2,3,4),power):
        factor={tuple(exponent if mu==nu else 0 for mu in range(4)):1 for nu in range(4)}
        for _ in range(count):result=multiply(result,factor)
    return result


# --- compact_angular_control.py ---
# Complete compact angular/log control transforms and exact repartitioning.
# 
# Agent B Dirichlet derivation. For v on S3, v_mu² has Dirichlet(1/2,...).
# The Taylor coefficients of <g(v) prod(1-u v_mu²/4)^-1/2> are exact
# rationals. The positive common Jacobian tail bounds every basis function
# used here, since |g|<=1. This is a uniformly bounded numerical series,
# not a physical large-time expansion. All radial heat transforms are complete.
@lru_cache(maxsize=None)
def pattern_coefficients(exponents,N):
    result=[Fraction(1)]+[Fraction(0)]*N
    for e in exponents:
        a=[Fraction(1)]
        for j in range(e):a[0]*=Fraction(2*j+1,2)
        for n in range(N):a.append(a[-1]*Fraction((2*n+1)*(2*n+2*e+1),4*(n+1)))
        result=[sum((result[k]*a[n-k] for k in range(n+1)),Fraction(0)) for n in range(N+1)]
    D=sum(exponents)
    return tuple(result[n]/factorial(n+D+1)/4**n for n in range(N+1))


@lru_cache(maxsize=None)
def invariant_coefficients(power,N):
    patterns={}
    for exponents,c in monomials(power).items():
        key=tuple(sorted(exponents));patterns[key]=patterns.get(key,0)+c
    return tuple(sum((c*pattern_coefficients(e,N)[n] for e,c in patterns.items()),Fraction(0)) for n in range(N+1))


@lru_cache(maxsize=None)
def angular_coefficients(count,N=48):
    powers=((0,0,0),(1,0,0),(0,1,0),(2,0,0),(0,0,1),(1,1,0),
            (0,2,0),(1,0,1),(3,0,0),(0,1,1),(2,1,0))
    if count not in (3,5,9,11):raise ValueError('Unsupported invariant control basis')
    rows=[list(invariant_coefficients(p,N)) for p in powers[:count]]
    rows[1]=[x-y/2 for x,y in zip(rows[1],rows[0])]
    rows[2]=[x-Fraction(5,16)*y for x,y in zip(rows[2],rows[0])]
    return tuple(tuple(row) for row in rows)


def exact_ld(x):
    return mp.mpf(np.format_float_scientific(LD(x),precision=36,unique=False))


def radial_coefficients(d,N=48):
    angular=angular_coefficients(d['angles'],N);result=[]
    with mp.workdps(100):
        G=[[mp.mpf(v.numerator)/v.denominator for v in row] for row in angular]
        for op in range(3):
            sums={}
            def add(k,e,value):sums[k,e]=sums.get((k,e),mp.mpf(0))+value
            for n in range(N+1):
                add(n,1,exact_ld(d['A0'])*G[0][n]);add(n,0,exact_ld(d['B0'])*G[0][n])
            index=0
            for k in range(1,d['order']+1):
                for e in (1,0):
                    for g in range(d['angles']):
                        # JSON coefficients enter the vectorized source as
                        # binaryfloat64; mpmath(float) preserves that value.
                        c=mp.mpf(d['coefficients'][op][index]);index+=1
                        for n in range(N+1):add(n+k,e,c*G[g][n])
            result.append([(k,e,mp.nstr(v,90)) for (k,e),v in sorted(sums.items())])
    return result


class CompactAngularControl:
    def __init__(self,d,j=4,m=16,N=48):
        self.sigma=LD(d['sigma']);self.reference=CompactSpectralCounter(radial_coefficients(d,N),j=j,m=m)
        with mp.workdps(85):
            tail=(N+2)*mp.mpf('.25')**(N+1)/mp.mpf('.75')**2;bounds=[]
            for op in range(3):
                size=abs(exact_ld(d['B0']))+abs(exact_ld(d['A0']))/(mp.e*(N+1));index=0
                for k in range(1,d['order']+1):
                    for e in (1,0):
                        for g in range(d['angles']):
                            size+=abs(mp.mpf(d['coefficients'][op][index]))*(1/(mp.e*k) if e else 1);index+=1
                kappa=(mp.mpf(9)/5,mp.mpf(9)/40,mp.mpf(3))[op]
                bounds.append(mp.nstr(tail*size*(4+12/kappa)/kappa,75))
            self.conditional_uniform_beta_tail_bounds=tuple(bounds)

    def scaled_energy(self,t):
        s=float(t)+float(self.sigma)/2;q=LD(t)/LD(s);e,b=self.reference.scaled_energy(s)
        return np.array((q*q*e,q*q*q*b))


class CompactControlRepartition:
    def __init__(self,d,j_from=4,j_to=8,m=16,N=48):
        self.first=CompactAngularControl(d,j_from,m,N);self.second=CompactAngularControl(d,j_to,m,N)

    def scaled_energy(self,t):
        return self.first.scaled_energy(t)-self.second.scaled_energy(t)


# --- flow_endpoint_all_t.py ---
# All-t static endpoint from IV IR sources plus finite-volume UV banks.
# 
# No interpolation and no physical series replacement. Auxiliary soft
# coefficients only move contributions between an exact counterterm and a
# fully retained remainder. Readiness requires independent source/rule/FV
# evidence; merely constructing this function never establishes it.
class FlowEndpointAllT:
    def __init__(self,package,variant='central'):
        if package['schema']!='B-static-endpoint-all-t/1':raise ValueError('Unrecognized endpoint package')
        v=package['variants'][variant]
        self.ir=GeometricHeat(package['IR_bank']['segments'])
        self.counter=CompactSpectralCounter(package['counter_coefficients'],
                                            j=package.get('partition_j',4),m=package.get('partition_m',16))
        self.uv=tuple((LD(str(c)),GeometricHeat(package['UV_banks'][str(L)]['segments']))
                      for L,c in zip(v['volumes'],v['coefficients']))
        self.tree=GeometricTree(package['tree_bank'])

    @lru_cache(maxsize=1024)
    def scaled_energy(self,t):
        value=np.asarray(self.ir.scaled_energy(t))+self.counter.scaled_energy(t)
        for c,bank in self.uv:value+=c*np.asarray(bank.scaled_energy(t))
        return value

    @lru_cache(maxsize=1024)
    def evaluate(self,t):
        e,b=self.scaled_energy(t);den,den_beta=self.tree.scaled(t)
        return np.array((e/den,(b-e*den_beta)/den))


# --- density_outer_control.py ---
# Full retained outer-density control with independent4D heat addback.
# 
# The loop is never replaced by its fitted auxiliary. For each volume the
# entire UV loop bank remains, the same finite-L control is subtracted, and
# the independently integrated control is added. All derivatives are analytic.
class DensityOuterControlledEndpoint(FlowEndpointAllT):
    def __init__(self,package,variant='central'):
        super().__init__(package,variant);d=package['outer_density_control'];j=package.get('partition_j',4)
        if d['partition_j']!=j:raise ValueError('Control and loop partitions differ')
        self.reference=GeometricHeat(d['IV_heat_bank']['segments']);v=package['variants'][variant]
        r=d.get('compact_repartition')
        self.repartition=(CompactControlRepartition(r['control_parameters'],r['j_from'],r['j_to'],N=r['N']) if r else None)
        self.controls=tuple((np.longdouble(str(c)),GeometricHeat(d['finite_L_banks'][str(L)]['segments']))
                            for L,c in zip(v['volumes'],v['coefficients']))

    @lru_cache(maxsize=1024)
    def scaled_energy(self,t):
        value=super().scaled_energy(t).copy();reference=np.array(self.reference.scaled_energy(t))
        if self.repartition is not None:reference+=self.repartition.scaled_energy(t)
        for c,bank in self.controls:value+=c*(reference-np.array(bank.scaled_energy(t)))
        return value
