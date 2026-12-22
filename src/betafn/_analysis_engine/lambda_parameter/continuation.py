"""Direct UV continuation of exactly matched compactified continuum fits.

The compactification is fitting.compactified. Sequential continuum evaluation
uses a traditional diagonal-weight linear or quadratic a²/t intercept at fixed coupling,
with full correlated sampling covariance and fixed estimated fit weights:
Bruno & Sommer, CPC 285 (2023) 108643, Appendix A. Fitting the UV remainder
instead of beta is an algebraically equivalent rescaling, preserving all three
fixed coefficients even at u=0. It adds no effective-four-loop matching.
Lambda follows Hasenfratz et al., PRD 108 (2023) 014502, Eq. (2).
Unblinded normalization is restricted to nf=0 before any integration.
"""
from __future__ import annotations
from dataclasses import dataclass,field
from pathlib import Path
import json,math
import numpy as np
import gvar as gv
from numpy.polynomial.legendre import leggauss
from ..core.artifact_metadata import load_npz, save_npz
from ..theory import PerturbativeBetaFunction
from ..fitting.compactified import CompactifiedPolynomialModel
from ..fitting.source_covariance import source_factor
from scipy import sparse
from ..stages.continuum import ContinuumExtrapolation, select_times
from ..stages.interpolation import InterpolationResult
from ..fitting.covariance import UncorrelatedFit, ShiftedErrors
from .beta import ContinuumBetaFunctions, LambdaError, _matching
from .schemes import LambdaMatching
from .model_uv import PureGaugeModelBeta


_ARCHIVE_KIND = 'betafn._analysis_engine.sequential-continuum-beta'


@dataclass(frozen=True)
class SequentialContinuumBeta:
    """Continuous traditional continuum estimator, with declared UV extension.

    Interpolation coefficients are re-expressed jointly on fresh primaries:
    all time covariance is preserved, external ensemble ancestry is cut.
    At every u, all supported times are used; below each slice's measured
    lower endpoint, its exactly matched compactified model is authorized.
    There is no extension above its measured upper endpoint.
    """
    theory: PerturbativeBetaFunction
    models: tuple[CompactifiedPolynomialModel,...]
    times: tuple[float,...]
    measured_domains: tuple[tuple[float,float],...]
    means: tuple[tuple[float,...],...]
    fluctuations: tuple[object,...]=field(repr=False)
    configuration: ContinuumExtrapolation
    provenance: tuple[str,...]=()
    response: object=field(default=None,repr=False,compare=False)
    input_response: object=field(default=None,repr=False,compare=False)
    _covariance: np.ndarray=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        self.theory.require_gradient_flow()
        if (len(self.times)<=self.configuration.model.parameter_count or not len(self.times)==len(self.models)==len(self.means)==len(self.measured_domains)
                or any(m.matching_loops<3 for m in self.models)
                or self.configuration.model.powers not in ((0,1),(0,1,2))
                or not isinstance(self.configuration.covariance,(UncorrelatedFit,ShiftedErrors))):
            raise LambdaError('sequential UV continuation requires compactified slices with at least three exact loops, positive continuum dof and a diagonal-weight linear or quadratic continuum fit')
        if (not np.isfinite(self.times).all() or min(self.times)<=0 or np.any(np.diff(self.times)<=0)
                or any(len(p)!=m.parameter_count or not np.isfinite(p).all() for m,p in zip(self.models,self.means))
                or any(len(d)!=2 or not np.isfinite(d).all() or not 0<d[0]<d[1] for d in self.measured_domains)):
            raise LambdaError('invalid sequential continuum times, means or measured domains')
        if self.configuration.time_support!='available':
            raise LambdaError('this continuation requires explicit available time support')
        parameter_count=sum(m.parameter_count for m in self.models)
        if self.response is None and len(self.fluctuations)!=parameter_count:
            raise LambdaError('sequential continuum parameter dimensions do not agree')
        response_rows=parameter_count if self.input_response is None else self.input_response.shape[1]
        if self.input_response is not None and self.input_response.shape[0]!=parameter_count:
            raise LambdaError('sequential input response dimensions do not agree')
        if self.response is not None and self.response.shape!=(response_rows,len(self.fluctuations)):
            raise LambdaError('sequential continuum response dimensions do not agree')
        # A sparse primary factor retains small positive prediction variances
        # that would be lost by forming a rounded, ill-scaled parameter C first.
        covariance=None if self.response is not None else np.asarray(gv.evalcov(self.fluctuations))
        if covariance is not None:covariance.setflags(write=False)
        object.__setattr__(self,'_covariance',covariance)

    @classmethod
    def from_interpolation(cls,source,configuration,*,theory,region='all',flow='zeuthen',observable='s',minimum_q=.1):
        if not isinstance(source,InterpolationResult):raise LambdaError('expected an InterpolationResult')
        if (source.theory.nf,source.theory.nc,source.theory.coefficients)!=(theory.nf,theory.nc,theory.coefficients):
            raise LambdaError('continuation theory must equal the interpolation theory; flavour identity cannot be relabelled')
        channel=source.region(region).channel(flow,observable)
        times=select_times(channel.flow_times,configuration)
        fits=tuple(channel.at(t) for t in times)
        if not 0<minimum_q<1 or any(f.q_value is None or f.q_value<minimum_q or f.dof<=0 for f in fits):
            raise LambdaError(f'sequential UV continuation requires every selected interpolation Q >= {minimum_q:g} and positive dof')
        if any(not isinstance(f.bound.model,CompactifiedPolynomialModel) for f in fits):
            raise LambdaError('sequential UV continuation currently supports individual compactified polynomial fits')
        inputs=tuple(v for f in fits for v in f.uncertainty_inputs)
        input_response=sparse.block_diag([sparse.csr_matrix(f.parameter_response[:f.bound.parameter_count]) for f in fits],format='csr')
        factor=source_factor(inputs)
        noise=tuple(gv.gvar(np.zeros(factor.shape[1]),np.ones(factor.shape[1])))
        return cls(theory,tuple(f.bound.model for f in fits),times,tuple(f.domain for f in fits),
                   tuple(tuple(f.parameter_means) for f in fits),noise,configuration,
                   (source.configuration.report(),configuration.report(),
                    'UV continuation of fixed-time compactified models authorized to u=0; no effective matching',
                    'All parameter/time covariance retained as a sparse primary factor; external ancestry cut',
                    'Regularized slices, when present: independent prior pseudo-observation risks across time; original data/time covariance retained',
                    'Weights fixed at estimated covariance; no uncertainty in covariance estimation inferred'),factor,input_response)

    @property
    def domain(self):
        return 0.,sorted(d[1] for d in self.measured_domains)[-self.configuration.model.parameter_count-1]

    @property
    def measured_domain(self):return max(d[0] for d in self.measured_domains),self.domain[1]

    @property
    def breakpoints(self):return tuple(sorted(set(d[1] for d in self.measured_domains)))

    def _x(self,u):
        x=np.asarray(u,dtype=float)
        if not np.isfinite(x).all() or np.any(x<0) or np.any(x>self.domain[1]):
            raise LambdaError('coupling outside the supported sequential continuum/UV domain')
        return x

    def _local(self,u):
        self._x(u)
        selected=[i for i,d in enumerate(self.measured_domains) if u<=d[1]]
        values=[];jacobian=np.zeros((len(selected),sum(m.parameter_count for m in self.models)))
        offsets=np.cumsum([0,*[m.parameter_count for m in self.models]])
        for row,i in enumerate(selected):
            m=self.models[i]
            values.append(float(m.third_remainder(u,self.theory.coefficients,np.asarray(self.means[i]))))
            jacobian[row,offsets[i]:offsets[i+1]]=m.third_gradient([u])[:,0]
        if self.response is not None:
            if self.input_response is not None:
                jacobian=np.asarray(jacobian.astype(np.longdouble)@self.input_response.astype(np.longdouble),dtype=float)
            jacobian=np.asarray(jacobian@self.response)
            covariance=jacobian@jacobian.T
        else:
            covariance=jacobian@self._covariance@jacobian.T
        # Full parameter covariance governs sampling; only its diagonal weights
        # enter the fit objective, exactly as the traditional continuum stage.
        variances=np.diag(covariance)
        if np.any(variances<=0):raise LambdaError('zero sequential remainder variance prevents diagonal weighting')
        inverse=1/np.asarray([self.times[i] for i in selected]);scale=max(inverse)
        design=np.column_stack([(inverse/scale)**p for p in self.configuration.model.powers])
        weighted=design/np.sqrt(variances)[:,None]
        gain,_,rank,_=np.linalg.lstsq(weighted,np.diag(1/np.sqrt(variances)),rcond=None)
        if rank!=self.configuration.model.parameter_count:raise LambdaError('rank-deficient sequential continuum design')
        return np.asarray(values),jacobian,covariance,design,weighted,gain,variances

    def _k(self,u):
        values,jacobian,covariance,design,weighted,gain,variances=self._local(u)
        weights=gain[0]
        return gv.gvar_function(self.fluctuations,float(weights@values),weights@jacobian)

    def quality(self,u):
        """Conditional general-weight Q for the linear continuum intercept at u."""
        from ..fitting.covariance import projected_quality
        values,jacobian,covariance,design,weighted,gain,variances=self._local(float(u))
        residual=(design@(gain@values)-values)/np.sqrt(variances)
        normalized=covariance/np.sqrt(variances[:,None]*variances[None,:])
        return projected_quality(float(residual@residual),weighted,normalized)

    def uv_remainder(self,u):
        x=self._x(u);b2=self.theory.coefficients[2]
        return np.asarray([-b2+v*self._k(v) for v in x.ravel()],dtype=object).reshape(x.shape)

    def over_g4(self,u):
        x=self._x(u);b0,b1,_=self.theory.coefficients
        return -b0-b1*x+x*x*self.uv_remainder(x)

    def evaluate(self,u):
        x=self._x(u);return x*x*self.over_g4(x)

    def save(self,path):
        from dataclasses import asdict
        meta=dict(version=2,nf=self.theory.nf,nc=self.theory.nc,models=[asdict(m) for m in self.models],
                  times=self.times,domains=self.measured_domains,means=self.means,
                  window=self.configuration.times,powers=self.configuration.model.powers,provenance=self.provenance)
        payload = {"metadata": json.dumps(meta, sort_keys=True)}
        if self.response is None:
            payload["covariance"] = self._covariance
        else:
            r=self.response.tocsr()
            payload.update(data=r.data, indices=r.indices, indptr=r.indptr, shape=r.shape)
            if self.input_response is not None:
                p=self.input_response.tocsr()
                payload.update(input_data=p.data, input_indices=p.indices,
                               input_indptr=p.indptr, input_shape=p.shape)
        save_npz(path, _ARCHIVE_KIND, compressed=True, **payload)

    @classmethod
    def load(cls,path):
        import betafn._analysis_engine as gf
        with load_npz(path, _ARCHIVE_KIND, allow_pickle=False) as d:
            m=json.loads(str(d['metadata']))
            if m['version']!=2:raise LambdaError('unsupported sequential UV archive')
            config=ContinuumExtrapolation(model=gf.PolynomialModel(1,max(m['powers'])),covariance=gf.ShiftedErrors(),
                times=None if m['window'] is None else tuple(m['window']),time_support='available')
            factor=None if 'covariance' in d else sparse.csr_matrix((d['data'],d['indices'],d['indptr']),shape=tuple(d['shape']))
            input_response=(None if 'input_data' not in d else sparse.csr_matrix(
                (d['input_data'],d['input_indices'],d['input_indptr']),shape=tuple(d['input_shape'])))
            n=len(d['covariance']) if factor is None else factor.shape[1]
            noise=tuple(gv.gvar(np.zeros(n),d['covariance'] if factor is None else np.ones(n)))
            return cls(PerturbativeBetaFunction(m['nf'],m['nc']),tuple(CompactifiedPolynomialModel(**v) for v in m['models']),
                       tuple(m['times']),tuple(tuple(v) for v in m['domains']),tuple(tuple(v) for v in m['means']),
                       noise,config,tuple(m['provenance']),factor,input_response)


@dataclass(frozen=True)
class PureGaugeUVLambda:
    """Integrate an exactly matched continuum model directly; nf=0 only."""
    energy_density_target: float=.3
    tolerance: float=1e-8
    initial_order: int=32
    maximum_order: int=512

    def run(self,source,*,key=None):
        # Theory check precedes curve evaluation or normalization integration.
        if isinstance(source,(SequentialContinuumBeta,PureGaugeModelBeta)):
            theory=source.theory;curve=source
        elif isinstance(source,ContinuumBetaFunctions):
            theory=PerturbativeBetaFunction(source.nf,source.nc)
            if theory.nf!=0:raise LambdaError('unblinded continuum Lambda is restricted to nf=0')
            if key is None:
                if len(source.curves)!=1:raise LambdaError('select a unique continuum curve')
                curve=source.curves[0]
            else:curve=source.curve(*key)
            if not curve.ultraviolet or any(_matching(m.bound)<3 for m in curve.members):
                raise LambdaError('direct UV integration requires exact three-loop coefficients')
        else:raise LambdaError('expected a typed UV continuum curve/archive')
        if theory.nf!=0:raise LambdaError('unblinded continuum Lambda is restricted to nf=0')
        if not np.isfinite(self.energy_density_target) or self.energy_density_target<=0 or not 0<self.tolerance<.001:
            raise LambdaError('invalid reference target or quadrature tolerance')
        if type(self.initial_order)!=int or self.initial_order<8 or self.maximum_order<2*self.initial_order:
            raise LambdaError('quadrature needs initial order >=8 and a doubled-order check')
        reference=128*np.pi**2*self.energy_density_target/(3*(theory.nc**2-1))
        if reference>curve.domain[1]:raise LambdaError('reference coupling exceeds continuum support')
        if isinstance(curve,PureGaugeModelBeta):curve.validate_negative_path(reference)
        if isinstance(source,ContinuumBetaFunctions):
            # Isolate roots in a stable Chebyshev representation, rather than
            # relying on quadrature nodes to notice a zero of beta between them.
            from numpy.polynomial import Chebyshev
            for member in curve.members:
                model=member.bound.model
                if not isinstance(model,CompactifiedPolynomialModel):
                    raise LambdaError('direct unblinded UV continuation requires compactified polynomials')
                w=Chebyshev([.5,.5])
                fixed=model.fixed_coefficients(member.bound.theory)
                polynomial=sum(b*w**i for i,b in enumerate(fixed))
                free=(Chebyshev(member.parameters) if model.free_basis=='chebyshev' else
                      sum(b*w**i for i,b in enumerate(member.parameters)))
                polynomial+=w**model.matching_loops*free
                upper=2*reference/(reference+model.pole_scale)-1
                if any(abs(z.imag)<1e-8 and -1<=z.real<=upper for z in polynomial.roots()):
                    raise LambdaError('continuum beta has a zero on the integration path')
        b0,b1,b2=curve.uv_coefficients if isinstance(curve,PureGaugeModelBeta) else theory.coefficients
        # H contains the exact Taylor subtraction, not cancellation of 1/u².
        def integrand(u):
            h=curve.uv_remainder(u)
            normalized=-b0-b1*u+u*u*h
            if np.any(np.asarray(gv.mean(normalized))>=0):raise LambdaError('nonnegative beta on integration path')
            return ((b0-b1*u)*h+b1*b1)/(2*b0*b0*normalized)
        cuts=[0.,*[v for v in getattr(curve,'breakpoints',()) if 0<v<reference],reference]
        def integrate(order):
            nodes,weights=leggauss(order);total=0.
            for a,b in zip(cuts,cuts[1:]):
                x=(a+b)/2+(b-a)*nodes/2
                values=integrand(x)
                total+=sum(w*v for w,v in zip((b-a)*weights/2,values))
            return total
        first=integrate(self.initial_order);order=2*self.initial_order
        while order<=self.maximum_order:
            second=integrate(order);difference=second-first
            error=max(abs(float(gv.mean(difference))),float(gv.sdev(difference)))
            if error<self.tolerance:break
            first=second;order*=2
        else:raise LambdaError('direct continuum Lambda quadrature did not converge')
        prefactor=-1/(2*b0*reference)-b1/(2*b0*b0)*math.log(b0*reference)
        value=gv.exp(prefactor-second)
        return PureGaugeUVLambdaResult(value,value*LambdaMatching(0,theory.nc).msbar_over_gf,float(reference),error,order,
            b1,curve.b1_fixed if isinstance(curve,PureGaugeModelBeta) else True)


@dataclass(frozen=True)
class PureGaugeUVLambdaResult:
    gradient_flow: object
    msbar: object
    reference_coupling: float
    quadrature_log_error: float
    quadrature_order: int
    uv_b1: object | None = None
    uv_b1_fixed: bool = True

    def report(self):
        return '\n'.join(('nf=0 direct interpolant UV continuation; UNBLINDED; no effective-four-loop matching',
            f'sqrt(8t0) Lambda_GF = {self.gradient_flow}',f'sqrt(8t0) Lambda_MSbar = {self.msbar}',
            f'g²(t0)={self.reference_coupling:.12g}; quadrature change <= {self.quadrature_log_error:.3g}',
            f'UV b1={self.uv_b1}; fixed={self.uv_b1_fixed}; the same coefficient enters subtraction and prefactor',
            'Errors are locally propagated covariance, including source Gaussian-prior risk when present; model/cutoff variations are separate.'))

    def save(self,path):
        values=(self.gradient_flow,self.msbar)
        data=dict(schema='nf0-direct-continuum-lambda-v1',nf=0,blinded=False,method='direct interpolant continuation',
                  uncertainty='local propagated covariance, including source Gaussian-prior Bayes-risk when present',
                  reference=self.reference_coupling,mean=np.asarray(gv.mean(values)).tolist(),
                  covariance=np.asarray(gv.evalcov(values)).tolist(),quadrature_log_error=self.quadrature_log_error,
                  quadrature_order=self.quadrature_order)
        if self.uv_b1 is not None:
            data.update(uv_b1_fixed=self.uv_b1_fixed,uv_b1_mean=float(gv.mean(self.uv_b1)),uv_b1_sd=float(gv.sdev(self.uv_b1)))
        Path(path).write_text(json.dumps(data,indent=2)+'\n')
