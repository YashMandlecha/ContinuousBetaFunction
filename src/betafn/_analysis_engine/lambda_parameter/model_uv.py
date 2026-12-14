"""Explicit nf0-only continuation using a fit's own UV coefficients.

Lambda follows Hasenfratz et al., PRD 108 (2023) 014502, Eq.(2). When only
b0 is fixed, the fitted b1 is used in BOTH the logarithmic prefactor and UV
subtraction. This defines the scale of the fitted running; the fitted b1 is
reported rather than silently replaced by its known perturbative value.
No effective-loop or finite-interval matching is performed. Internal continuum
covariance includes data and Gaussian-prior risk; external ancestry is cut.
"""
from __future__ import annotations
from dataclasses import dataclass,field,asdict
from pathlib import Path
import json
import numpy as np
import gvar as gv
from ..core.artifact_metadata import load_npz, save_npz
from ..theory import PerturbativeBetaFunction
from ..fitting.compactified import CompactifiedPolynomialModel,taylor_matrix
from .beta import LambdaError


_ARCHIVE_KIND = 'betafn._analysis_engine.pure-gauge-model-beta'


@dataclass(frozen=True)
class PureGaugeModelBeta:
    theory: PerturbativeBetaFunction
    model: CompactifiedPolynomialModel
    means: tuple[float,...]
    covariance: np.ndarray=field(repr=False,compare=False)
    measured_domain: tuple[float,float]
    quality_q: float
    provenance: tuple[str,...]=()
    minimum_q: float=.1
    parameters: tuple[gv.GVar,...]=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if self.theory.nf!=0:
            raise LambdaError('unblinded model UV continuation is restricted to nf=0')
        self.theory.require_gradient_flow()
        if not isinstance(self.model,CompactifiedPolynomialModel) or self.model.matching_loops<1:
            raise LambdaError('model continuation requires at least the exact b0 coefficient')
        k=self.model.parameter_count
        rule=self.model.four_loop_constraint(self.theory.coefficients)
        if rule is not None and len(self.means)==k:
            h,offset=rule
            if h@np.asarray(self.means)+offset < -1e-12:
                raise LambdaError('positive-four-loop model has a negative central Taylor coefficient')
        c=np.array(self.covariance,dtype=float,copy=True)
        if (len(self.means)!=k or not np.isfinite(self.means).all() or c.shape!=(k,k)
                or not np.isfinite(c).all() or not np.allclose(c,c.T,rtol=1e-12,atol=1e-15)):
            raise LambdaError('invalid continuum coefficient means/covariance')
        if not np.isfinite(self.minimum_q) or not 0<=self.minimum_q<1:
            raise LambdaError('minimum_q must be finite in [0,1)')
        if not (0<self.measured_domain[0]<self.measured_domain[1]<np.inf) or not self.minimum_q<=self.quality_q<=1:
            raise LambdaError(f'model requires positive measured support and Q>={self.minimum_q:.2f}')
        c=(c+c.T)/2;c.setflags(write=False)
        object.__setattr__(self,'covariance',c)
        object.__setattr__(self,'parameters',tuple(gv.gvar(np.asarray(self.means),c)))

    @classmethod
    def from_joint(cls,result,model_index,*,curve_index=0,minimum_q=.1):
        from ..stages.joint_average import JointAverageResult
        if not isinstance(result,JointAverageResult) or result.theory.nf!=0:
            raise LambdaError('model continuation requires an nf=0 joint model-average record')
        members=[m for m in result.curves[curve_index].members if m.model_index==model_index]
        if len(members)!=1:raise LambdaError('select one unique joint member')
        m=members[0];model=m.bound.model.continuum;k=model.parameter_count
        covariance=np.array(m.prediction_covariance[:k,:k],copy=True)
        return cls(result.theory,model,tuple(m.evidence.means[:k]),covariance,m.domain,m.evidence.quality.q_value,
            (f'Single joint candidate; declared minimum Q={minimum_q:g}; not a validated final physical result',
             'Data-plus-prior continuum covariance retained; external ancestry cut',
             'Fitted b1 used consistently when only one loop is fixed; no effective matching'),minimum_q)

    @property
    def domain(self):return 0.,self.measured_domain[1]

    @property
    def b1_fixed(self):return self.model.matching_loops>=2

    @property
    def uv_coefficients(self):
        coefficients=self.model.coefficients(self.theory.coefficients,np.asarray(self.parameters,dtype=object))
        size=max(3,self.model.degree+1)
        coefficients=np.r_[coefficients,np.zeros(size-len(coefficients))]
        matrix=taylor_matrix(self.model.pole_scale,self.model.envelope,size)
        b0=self.theory.coefficients[0]
        b1=self.theory.coefficients[1] if self.b1_fixed else sum(a*b for a,b in zip(matrix[1],coefficients))
        b2=sum(a*b for a,b in zip(matrix[2],coefficients))
        return b0,b1,b2

    def _x(self,u):
        x=np.asarray(u,dtype=float)
        if not np.isfinite(x).all() or np.any(x<0) or np.any(x>self.domain[1]):
            raise LambdaError('coupling outside declared nf0 model/UV domain')
        return x

    def uv_remainder(self,u):
        return self.model.remainder(self._x(u),self.theory.coefficients,np.asarray(self.parameters,dtype=object))

    def over_g4(self,u):
        x=self._x(u);b0,b1,_=self.uv_coefficients
        return -b0-b1*x+x*x*self.uv_remainder(x)

    def evaluate(self,u):
        x=self._x(u);return x*x*self.over_g4(x)

    def validate_negative_path(self,upper):
        from numpy.polynomial import Chebyshev
        w=Chebyshev([.5,.5]);b=self.model.coefficients(self.theory.coefficients,np.asarray(self.means))
        polynomial=sum(float(a)*w**j for j,a in enumerate(b))
        top=2*upper/(upper+self.model.pole_scale)-1
        if any(abs(z.imag)<1e-8 and -1<=z.real<=top for z in polynomial.roots()):
            raise LambdaError('continuum beta has a zero on the integration path')

    def save(self,path):
        meta=dict(schema=1,nf=0,nc=self.theory.nc,model=asdict(self.model),means=self.means,
            measured_domain=self.measured_domain,quality_q=self.quality_q,minimum_q=self.minimum_q,provenance=self.provenance)
        save_npz(path, _ARCHIVE_KIND, compressed=True, metadata=json.dumps(meta, sort_keys=True),
                 covariance=self.covariance)

    @classmethod
    def load(cls,path):
        with load_npz(path, _ARCHIVE_KIND, allow_pickle=False) as data:
            m=json.loads(str(data['metadata']))
            if m['schema']!=1 or m['nf']!=0:raise LambdaError('expected an nf=0 model continuation archive')
            return cls(PerturbativeBetaFunction(0,m['nc']),CompactifiedPolynomialModel(**m['model']),tuple(m['means']),
                data['covariance'],tuple(m['measured_domain']),m['quality_q'],tuple(m['provenance']),m.get('minimum_q',.1))
