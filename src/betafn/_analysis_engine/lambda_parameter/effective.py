"""Integral-matched effective four-loop GF continuation and pure-gauge Lambda.

Hasenfratz, Peterson, van Sickle & Witzel, Phys. Rev. D 108 (2023)
014502, DOI 10.1103/PhysRevD.108.014502, Sec. IV A, Eqs. (8)--(9):
match integrals of 1/beta over a declared finite interval, with three fixed
GF coefficients and one fitted u**5 coefficient. Lambda uses their Eq. (2).

Cubic interpolation between sequential continuum knots is an explicit toolkit
choice, not another continuum fit. It is linear in knot values; all covariance
and the implicit matching-coefficient response are retained to first order.
Gauss--Legendre quadrature (NumPy leggauss) is checked by doubling its order.

Unblinded final normalization is exposed ONLY by PureGaugeLambda, which rejects
nf!=0 before evaluating inputs. The existing blinded LambdaParameter API and
nf4 behavior are unchanged. No blind object or release operation is used here.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import json
import math
import gvar as gv
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
from ..core.artifact_metadata import load_npz, save_npz
from ..theory import PerturbativeBetaFunction
from ..fitting.source_covariance import source_covariance
from .beta import LambdaError
from .schemes import LambdaMatching


_ARCHIVE_KIND = 'betafn._analysis_engine.tabulated-beta'


def _minimum_polynomial(coefficients, lower, upper):
    c = np.asarray(coefficients, dtype=float)
    roots = np.polynomial.polynomial.polyroots(np.arange(1,len(c))*c[1:])
    points = [lower,upper,*[r.real for r in roots if abs(r.imag)<1e-12 and lower<r.real<upper]]
    return float(np.min(np.polynomial.polynomial.polyval(points,c)))


@dataclass(frozen=True)
class TabulatedBeta:
    """Finite-domain cubic beta curve with correlated knots and explicit theory."""
    theory: PerturbativeBetaFunction
    couplings: tuple[float,...]
    values: tuple[object,...]
    provenance: tuple[str,...] = ()
    _basis: CubicSpline = field(init=False,repr=False,compare=False)
    _central: CubicSpline = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        self.theory.require_gradient_flow()
        x = np.asarray(self.couplings,dtype=float)
        values = tuple(v if isinstance(v,gv.GVar) else gv.gvar(float(v),0.) for v in self.values)
        if (x.ndim!=1 or len(x)<4 or len(values)!=len(x) or not np.isfinite(x).all()
                or x[0]<=0 or np.any(np.diff(x)<=64*np.finfo(float).eps*max(1.,float(np.max(np.abs(x)))))):
            raise LambdaError('tabulated beta needs >=4 ordered positive coupling knots and matching values')
        means = np.asarray(gv.mean(values),dtype=float)
        covariance = np.asarray(gv.evalcov(values),dtype=float)
        if not np.isfinite(means).all() or not np.isfinite(covariance).all() or np.any(means>=0):
            raise LambdaError('tabulated beta must be finite and strictly negative')
        object.__setattr__(self,'couplings',tuple(map(float,x)))
        object.__setattr__(self,'values',values)
        object.__setattr__(self,'provenance',tuple(self.provenance))
        basis = CubicSpline(x,np.eye(len(x)),extrapolate=False)
        central = CubicSpline(x,means,extrapolate=False)
        # Check every cubic extremum, not only sampled grid points.
        for i,width in enumerate(np.diff(x)):
            if _minimum_polynomial(-central.c[:,i][::-1],0.,width)<=0:
                raise LambdaError('cubic beta has a zero or sign change between knots')
        object.__setattr__(self,'_basis',basis)
        object.__setattr__(self,'_central',central)

    @property
    def domain(self):
        return self.couplings[0],self.couplings[-1]

    def _coordinates(self,u):
        x = np.asarray(u,dtype=float)
        if not np.isfinite(x).all() or np.any(x<self.domain[0]) or np.any(x>self.domain[1]):
            raise LambdaError('coupling outside tabulated beta domain; no extrapolation')
        return x

    def evaluate(self,u):
        x = self._coordinates(u)
        weights = self._basis(x).reshape(-1,len(self.values))
        means = self._central(x).ravel()
        return np.asarray([gv.gvar_function(self.values,m,w) for m,w in zip(means,weights)],dtype=object).reshape(x.shape)

    def moments(self,u):
        x = self._coordinates(u)
        weights = self._basis(x).reshape(-1,len(self.values))
        covariance = np.asarray(gv.evalcov(self.values))
        variance = np.einsum('ij,jk,ik->i',weights,covariance,weights)
        return self._central(x),np.sqrt(np.maximum(0.,variance)).reshape(x.shape)

    @classmethod
    def from_continuum(cls, result, *, theory, region='all', flow='zeuthen', observable='s', compact=False):
        from ..stages.continuum import ContinuumResult
        if not isinstance(result,ContinuumResult):
            raise LambdaError('tabulation requires a completed sequential ContinuumResult')
        channels = [c for c in result.channels if (c.region,c.flow,c.observable)==(region,flow,observable)]
        if len(channels)!=1:
            raise LambdaError('select exactly one sequential continuum channel')
        channel = channels[0]
        values = tuple(p.beta for p in channel.points)
        provenance = (f'sequential continuum: {region}/{flow}/{observable}',
                      f'time window={result.configuration.times}; model={result.configuration.model}',
                      'cubic spline between fixed-coupling continuum knots; no extrapolation')
        if compact:
            values = tuple(gv.gvar(gv.mean(values),source_covariance(values)))
            provenance += ('exact knot covariance retained on new primaries; upstream ancestry cut explicitly',)
        return cls(theory,tuple(p.coupling for p in channel.points),values,provenance)

    def save(self,path):
        metadata = json.dumps(dict(version=1,nf=self.theory.nf,nc=self.theory.nc,provenance=self.provenance),sort_keys=True)
        save_npz(path, _ARCHIVE_KIND, compressed=True, metadata=metadata, couplings=self.couplings,
                 mean=gv.mean(self.values), covariance=gv.evalcov(self.values))

    @classmethod
    def load(cls,path):
        with load_npz(path, _ARCHIVE_KIND, allow_pickle=False) as d:
            m=json.loads(str(d['metadata']))
            if m['version']!=1: raise LambdaError('unsupported tabulated beta archive version')
            return cls(PerturbativeBetaFunction(m['nf'],m['nc']),tuple(d['couplings']),
                       tuple(gv.gvar(d['mean'],d['covariance'])),tuple(m['provenance']))

    def inverse_integral(self,lower,upper,*,order=32):
        self._coordinates([lower,upper])
        if not lower<upper: raise LambdaError('inverse-beta integration needs increasing limits')
        nodes,weights=leggauss(order)
        cuts=np.r_[lower,[x for x in self.couplings if lower<x<upper],upper]
        half=np.diff(cuts)/2
        x=((cuts[:-1]+cuts[1:])[:,None]/2+half[:,None]*nodes).ravel()
        w=(half[:,None]*weights).ravel()
        beta=self._central(x)
        mean=np.sum(w/beta)
        response=(-w/beta**2) @ self._basis(x)
        return gv.gvar_function(self.values,float(mean),response)


@dataclass(frozen=True)
class EffectiveFourLoopMatching:
    interval: tuple[float,float] = (1.4,1.8)
    quadrature_order: int = 32
    tolerance: float = 1e-9

    def __post_init__(self):
        a,b=self.interval
        if not np.isfinite([a,b]).all() or not 0<a<b:
            raise LambdaError('matching interval needs positive increasing finite endpoints')
        if type(self.quadrature_order) is not int or self.quadrature_order<8:
            raise LambdaError('quadrature order must be an integer >=8')
        if not np.isfinite(self.tolerance) or not 0<self.tolerance<.001:
            raise LambdaError('invalid matching tolerance')
        object.__setattr__(self,'interval',(float(a),float(b)))

    def run(self,source: TabulatedBeta):
        if not isinstance(source,TabulatedBeta): raise LambdaError('matching requires a typed tabulated beta curve')
        b0,b1,b2=source.theory.coefficients
        if b0<=0: raise LambdaError('matching requires asymptotic freedom')
        a,b=self.interval
        target=source.inverse_integral(a,b,order=self.quadrature_order)
        check=source.inverse_integral(a,b,order=2*self.quadrature_order)
        if max(abs(float(gv.mean(check-target))),float(gv.sdev(check-target)))>self.tolerance:
            raise LambdaError('nonperturbative matching quadrature did not converge')
        nodes,weights=leggauss(2*self.quadrature_order)
        x=(a+b)/2+(b-a)/2*nodes; w=(b-a)/2*weights
        def integral(bp): return float(np.sum(-w/(x*x*(b0+b1*x+b2*x*x+bp*x**3))))
        # q/u³ is minimized at endpoints or roots of 3b0+2b1*u+b2*u².
        roots=np.polynomial.polynomial.polyroots([3*b0,2*b1,b2])
        candidates=[b,*[r.real for r in roots if abs(r.imag)<1e-12 and 0<r.real<b]]
        floor=-min((b0+b1*u+b2*u*u)/u**3 for u in candidates)
        if _minimum_polynomial((b0,b1,b2,0.),0.,b)<=0:
            raise LambdaError('three-loop GF input has a zero below the matching endpoint')
        lower=floor+max(1.,abs(floor))*1e-13
        upper=max(1.,abs(floor))
        mean=float(gv.mean(target))
        while integral(upper)<mean:
            upper*=2
            if not np.isfinite(upper): raise LambdaError('failed to bracket matching coefficient')
        if integral(lower)>mean: raise LambdaError('no admissible integral-matching root')
        bp=brentq(lambda p:integral(p)-mean,lower,upper,xtol=1e-15,rtol=1e-13)
        poly=(b0,b1,b2,bp)
        if _minimum_polynomial(poly,0.,b)<=0: raise LambdaError('matched beta has a finite-coupling zero')
        beta=-x*x*(b0+b1*x+b2*x*x+bp*x**3)
        derivative=float(np.sum(w*x**5/beta**2))
        coefficient=bp+(target-mean)/derivative
        return EffectiveFourLoopResult(self,source,coefficient,target,integral(bp)-mean)


@dataclass(frozen=True)
class EffectiveFourLoopResult:
    configuration: EffectiveFourLoopMatching
    source: TabulatedBeta
    coefficient: object
    inverse_integral: object
    matching_residual: float

    @property
    def splice(self): return self.configuration.interval[0]

    def evaluate(self,u):
        x=np.asarray(u,dtype=float)
        if not np.isfinite(x).all() or np.any(x<0) or np.any(x>self.source.domain[1]):
            raise LambdaError('matched coupling outside [0, measured upper endpoint]')
        b0,b1,b2=self.source.theory.coefficients
        return np.asarray([(-v*v*(b0+b1*v+b2*v*v+self.coefficient*v**3)
                            if v<self.splice else self.source.evaluate(v).item()) for v in x.ravel()],dtype=object).reshape(x.shape)

    def integrand(self,u):
        x=np.asarray(u,dtype=float)
        if not np.isfinite(x).all() or np.any(x<0) or np.any(x>self.source.domain[1]):
            raise LambdaError('integrand coupling outside matched domain')
        b0,b1,b2=self.source.theory.coefficients
        values=[]
        for v in x.ravel():
            if v<self.splice:
                h=-b2-self.coefficient*v
                normalized=-b0-b1*v+v*v*h
                values.append(((b0-b1*v)*h+b1*b1)/(2*b0*b0*normalized))
            else:
                values.append(1/(2*self.source.evaluate(v).item())+1/(2*b0*v*v)-b1/(2*b0*b0*v))
        return np.asarray(values,dtype=object).reshape(x.shape)

    def report(self):
        return '\n'.join(('Effective four-loop integral matching',
            f'nf={self.source.theory.nf}, Nc={self.source.theory.nc}; beta_GF=-t du/dt',
            f'matching interval={self.configuration.interval}; splice={self.splice}',
            f'b_p={self.coefficient}; inverse-integral residual={self.matching_residual:.3g}',
            'b0,b1,b2 fixed to GF perturbation theory; b_p fitted by finite-interval running.',
            'Matching shares the original knot covariance with the nonperturbative beta.',
            'The splice need not be pointwise continuous; no blending is added.',
            'Source: https://doi.org/10.1103/PhysRevD.108.014502, Sec. IV A.'))


@dataclass(frozen=True)
class PureGaugeLambda:
    """Explicitly unblinded published-data analysis; restricted to nf=0.

    There is deliberately no switch or identity-blind path on LambdaParameter.
    This separate API cannot release a fermionic analysis normalization.
    """
    energy_density_target: float = .3
    quadrature_order: int = 32
    tolerance: float = 1e-8

    def __post_init__(self):
        if not np.isfinite(self.energy_density_target) or self.energy_density_target<=0:
            raise LambdaError('reference energy density must be positive finite')
        EffectiveFourLoopMatching(quadrature_order=self.quadrature_order,tolerance=self.tolerance)

    def run(self,matched: EffectiveFourLoopResult):
        if not isinstance(matched,EffectiveFourLoopResult): raise LambdaError('pure-gauge Lambda requires matched input')
        theory=matched.source.theory
        if theory.nf!=0:
            raise LambdaError('unblinded Lambda is restricted to nf=0; use blinded LambdaParameter for fermionic theories')
        reference=128*np.pi**2*self.energy_density_target/(3*(theory.nc**2-1))
        if not matched.splice<reference<=matched.source.domain[1]:
            raise LambdaError('reference coupling must lie in measured nonperturbative support above the splice')
        b0,b1,b2=theory.coefficients
        def logarithm(order):
            nodes,weights=leggauss(order)
            x=matched.splice*(nodes+1)/2; w=matched.splice*weights/2
            # Stable UV subtraction: h=-b2-bp*u. No cancellation at zero.
            bp=float(gv.mean(matched.coefficient))
            q=b0+b1*x+b2*x*x+bp*x**3
            h=-b2-bp*x
            value=((b0-b1*x)*h+b1*b1)/(-2*b0*b0*q)
            derivative=x/(2*q*q)  # d I / d bp
            uv=gv.gvar_function((matched.coefficient,),float(w@value),np.array([w@derivative]))
            finite=matched.source.inverse_integral(matched.splice,reference,order=order)/2
            subtraction=(1/(2*b0))*(1/matched.splice-1/reference)-b1/(2*b0*b0)*math.log(reference/matched.splice)
            prefactor=-1/(2*b0*reference)-b1/(2*b0*b0)*math.log(b0*reference)
            return prefactor-uv-finite-subtraction
        first,second=logarithm(self.quadrature_order),logarithm(2*self.quadrature_order)
        difference=second-first
        error=max(abs(float(gv.mean(difference))),float(gv.sdev(difference)))
        if error>self.tolerance: raise LambdaError('pure-gauge Lambda quadrature did not converge')
        value=gv.exp(second)
        return PureGaugeLambdaResult(self,matched,float(reference),value,
            value*LambdaMatching(0,theory.nc).msbar_over_gf,error)


@dataclass(frozen=True)
class PureGaugeLambdaResult:
    configuration: PureGaugeLambda
    matching: EffectiveFourLoopResult
    reference_coupling: float
    gradient_flow: object
    msbar: object
    quadrature_log_error: float

    def report(self):
        return '\n'.join(('Pure-gauge Lambda (nf=0; explicitly UNBLINDED)',
            f'g²(t0)={self.reference_coupling:.12g}',
            f'sqrt(8t0) Lambda_GF = {self.gradient_flow}',
            f'sqrt(8t0) Lambda_MSbar = {self.msbar}',
            f'quadrature change in log Lambda <= {self.quadrature_log_error:.3g}',
            'First-order correlated statistical errors; systematic variations must be reported separately.',
            'Source: https://doi.org/10.1103/PhysRevD.108.014502, Eq. (2), Sec. IV.'))

    def save(self,path):
        values=(self.gradient_flow,self.msbar,self.matching.coefficient)
        data=dict(schema='gfrg-pure-gauge-lambda-v1',nf=0,nc=self.matching.source.theory.nc,
                  normalization='sqrt(8t0) Lambda',blinded=False,
                  matching_interval=self.matching.configuration.interval,reference_coupling=self.reference_coupling,
                  labels=['GF','MSbar','effective_b_p'],mean=np.asarray(gv.mean(values)).tolist(),
                  covariance=np.asarray(gv.evalcov(values)).tolist(),
                  quadrature_log_error=self.quadrature_log_error,provenance=self.matching.source.provenance)
        Path(path).write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
