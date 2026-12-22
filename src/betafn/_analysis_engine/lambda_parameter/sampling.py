"""Direct nf0 Lambda pushforward of explicit continuum-parameter samples.

Hasenfratz et al., PRD 108 (2023) 014502, Eq.(2), with exact-three-loop
compactified UV continuation rather than effective-loop matching. Samples
retain their supplied uncertainty interpretation; this adapter does not call
a local perturbation law an exact posterior. Invalid paths remain explicit.
All nf!=0 inputs reject before parameter processing or normalization.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from numpy.polynomial import Chebyshev
from numpy.polynomial.legendre import leggauss
from ..core.artifact_metadata import save_npz
from .model_uv import PureGaugeModelBeta
from .beta import LambdaError
from .schemes import LambdaMatching


@dataclass(frozen=True)
class PureGaugeUVSampleResult:
    log_gradient_flow: np.ndarray
    log_msbar: np.ndarray
    failures: tuple[str | None,...]
    reference_coupling: float
    quadrature_order: int
    maximum_log_change: float

    def __post_init__(self):
        for name in ('log_gradient_flow','log_msbar'):
            a=np.array(getattr(self,name),dtype=float,copy=True);a.setflags(write=False)
            object.__setattr__(self,name,a)

    @property
    def valid(self):return np.array([f is None for f in self.failures])

    @property
    def msbar(self):return np.exp(self.log_msbar)

    def save(self,path):
        meta=dict(schema='nf0-direct-UV-parameter-samples-v1',nf=0,blinded=False,
            reference_coupling=self.reference_coupling,quadrature_order=self.quadrature_order,
            maximum_log_change=self.maximum_log_change,failures=self.failures,
            uncertainty='pushforward of caller-supplied parameter samples; no uncertainty law inferred')
        save_npz(path, 'betafn._analysis_engine.nf0-uv-parameter-samples', compressed=True,
                 metadata=json.dumps(meta, sort_keys=True),
                 log_gradient_flow=self.log_gradient_flow, log_msbar=self.log_msbar)


@dataclass(frozen=True)
class PureGaugeUVSampling:
    energy_density_target: float=.3
    tolerance: float=1e-8
    initial_order: int=64
    maximum_order: int=512

    def __post_init__(self):
        if not (np.isfinite(self.energy_density_target) and self.energy_density_target>0
                and np.isfinite(self.tolerance) and self.tolerance>0):
            raise LambdaError('sampled UV integration needs a positive finite target and tolerance')
        if any(isinstance(v,bool) or not isinstance(v,int) or v<2 for v in (self.initial_order,self.maximum_order)):
            raise LambdaError('quadrature orders must be integers >=2')
        if self.maximum_order<2*self.initial_order:
            raise LambdaError('maximum quadrature order must permit an independent doubling check')

    def run(self,source,parameters):
        if not isinstance(source,PureGaugeModelBeta) or source.theory.nf!=0:
            raise LambdaError('unblinded sampled UV continuation is restricted to nf=0 model curves')
        source.theory.require_gradient_flow()
        model=source.model;theory=source.theory
        if model.matching_loops<3 or model.free_basis!='power':
            raise LambdaError('sampled UV continuation currently requires at least three exact loops in power coordinates')
        p=np.asarray(parameters,float)
        if p.ndim!=2 or p.shape[1]!=model.parameter_count or not len(p) or not np.isfinite(p).all():
            raise LambdaError('expected finite continuum-parameter samples with shape (draws, coefficients)')
        reference=128*np.pi**2*self.energy_density_target/(3*(theory.nc**2-1))
        source._x(reference)
        failures=[None]*len(p)
        rule=model.four_loop_constraint(theory.coefficients)
        if rule is not None:
            h,offset=rule
            for i in np.flatnonzero(p@h+offset < -1e-12):failures[i]='negative four-loop coefficient'
        fixed=model.fixed_coefficients(theory.coefficients)
        full=np.c_[np.broadcast_to(fixed,(len(p),len(fixed))),p]
        # Stable roots on the compact interval through v=2w-1.
        w=Chebyshev([.5,.5]);mapping=np.zeros((model.degree+1,model.degree+1))
        for j in range(model.degree+1):
            column=(w**j).coef;mapping[:len(column),j]=column
        chebyshev=full@mapping.T
        top=2*reference/(reference+model.pole_scale)-1
        for i,coefficient in enumerate(chebyshev):
            if failures[i] is not None:continue
            roots=Chebyshev(coefficient).roots()
            if any(abs(z.imag)<1e-8 and -1<=z.real<=top for z in roots):
                failures[i]='beta zero on the integration path'
        valid=np.array([f is None for f in failures]);indices=np.flatnonzero(valid)
        logs=np.full(len(p),np.nan);order=self.initial_order;maximum_change=0.
        b0,b1,_=theory.coefficients
        prefactor=-1/(2*b0*reference)-b1/(2*b0*b0)*np.log(b0*reference)
        def integrate(n):
            nodes,weights=leggauss(n);x=reference*(nodes+1)/2;weights=reference*weights/2
            baseline=model.remainder(x,theory.coefficients,np.zeros(model.parameter_count))
            gradient=model.gradient(x,remainder=True)
            h=baseline[None,:]+p[indices]@gradient
            normalized=-b0-b1*x+x*x*h
            integrand=((b0-b1*x)*h+b1*b1)/(2*b0*b0*normalized)
            values=prefactor-integrand@weights
            values[np.any(normalized>=0,axis=1)]=np.nan
            return values
        if len(indices):
            first=integrate(order);converged=np.zeros(len(indices),bool)
            while order*2<=self.maximum_order:
                order*=2;second=integrate(order)
                change=abs(second-first);converged=np.isfinite(second)&(change<self.tolerance)
                if np.all(converged):break
                first=second
            maximum_change=float(np.max(change[converged])) if np.any(converged) else float('inf')
            logs[indices[converged]]=second[converged]
            for i in indices[~converged]:failures[i]='sampled Lambda quadrature failed to converge or beta became nonnegative'
        return PureGaugeUVSampleResult(logs,logs+np.log(LambdaMatching(0,theory.nc).msbar_over_gf),
            tuple(failures),float(reference),order,maximum_change)
