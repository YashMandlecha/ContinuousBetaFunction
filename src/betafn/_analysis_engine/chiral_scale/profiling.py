"""Conditional likelihood profiles and declared linear deformation diagnostics.

Profile construction: Cowan et al., arXiv:1007.1727, Eq. (7).
No Wilks calibration, posterior probabilities, or total errors are inferred.
The local tangent projection is a QR Schur complement of the Gaussian design;
it retains every nuisance direction and is not a covariance eigenmode cut.
"""
from dataclasses import dataclass, asdict, replace
import hashlib
import json
import numpy as np
import gvar as gv
from scipy import linalg, optimize

from .api import ChiralScalePlan, ChiralScaleError, FitMetric, _DataView
from ._joint import Problem
from ._numerics import covariance_factor


@dataclass(frozen=True)
class FlowDeformation:
    """Fixed additive coupling shape, shared by ensembles, with a free amplitude.

    Supply one value at EVERY PhysicalFlowData time, in the same order.
    This defines a diagnostic alternative, not a distribution of theory error.
    A shape frozen at a reference coupling must declare that in provenance.
    """
    name: str
    values: tuple[float, ...]
    provenance: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, 'values', tuple(float(x) for x in self.values))
        object.__setattr__(self, 'provenance', tuple(self.provenance))
        if not self.name or not self.provenance or not self.values or not np.isfinite(self.values).all() or not any(self.values):
            raise ChiralScaleError('deformation requires a name, finite nonzero shape, and provenance')


@dataclass(frozen=True)
class ProfilePoint:
    t0_fm2: float
    loss: float | None
    delta_loss: float | None
    parameters: tuple[float, ...]
    converged: bool
    spacing_at_boundary: bool
    evaluations: int
    message: str


@dataclass(frozen=True)
class ChiralScaleProfileResult:
    best_t0_fm2: float
    minimum_loss: float
    points: tuple[ProfilePoint, ...]
    _record: str

    def to_record(self):
        return json.loads(self._record)


def _remaining_information(design, nuisance):
    """Squared signal norm after unconstrained nuisance adjustment, all modes."""
    signal = design[:, 0]
    if not len(nuisance):
        return float(signal@signal)
    a = design[:, nuisance]
    norms = np.linalg.norm(a, axis=0)
    if np.any(norms == 0):
        raise ValueError('unidentified zero nuisance column')
    scaled = a/norms
    if np.linalg.matrix_rank(scaled) != len(nuisance):
        raise ValueError('nuisance tangent is numerically rank deficient; no direction removed')
    q, _ = linalg.qr(scaled, mode='economic')
    residual = signal-q@(q.T@signal)
    return float(residual@residual)


def _geometry(problem, parameters):
    design = problem.W@problem.jac(parameters)
    power = list(range(1, 1+problem.np))
    cutoff = list(range(1+problem.np, problem.k))
    spacings = list(range(problem.k, len(parameters)))
    groups = [('all_held', []), ('cutoff_and_spacing_free', cutoff+spacings),
              ('power_and_spacing_free', power+spacings), ('all_nuisance_free', power+cutoff+spacings)]
    values = {name:_remaining_information(design, ix) for name,ix in groups}
    return dict(information_log_t0=values,
        surviving_fraction=values['all_nuisance_free']/values['all_held'],
        tangent_sd_log_t0=None if values['all_nuisance_free']==0 else 1/np.sqrt(values['all_nuisance_free']),
        interpretation='local Gauss-Newton geometry in the declared metric; not residual-curvature/source propagation or an error interval')


def _fixed_fit(problem, logt0, reference_parameters):
    """Fix log(t0), profile linear amplitudes, optimize measured spacings."""
    starts = [problem.mu[:problem.n], reference_parameters[problem.k:]]
    solutions = []
    for initial in starts:
        def residual(z):
            return problem.profile(np.r_[logt0,z],problem.mu)[0]
        sol = optimize.least_squares(residual, initial,
            jac=lambda z:problem.profile_jac(np.r_[logt0,z],problem.mu)[:,1:],
            bounds=(np.zeros(problem.n),np.full(problem.n,np.inf)),
            x_scale=problem.sigma[:problem.n],ftol=2e-11,xtol=2e-11,gtol=1e-8,max_nfev=1000)
        if not sol.success:
            sol = optimize.least_squares(residual, sol.x,
                jac=lambda z:problem.profile_jac(np.r_[logt0,z],problem.mu)[:,1:],
                bounds=(np.zeros(problem.n),np.full(problem.n,np.inf)),
                x_scale=problem.sigma[:problem.n],ftol=2e-11,xtol=2e-11,gtol=1e-8,max_nfev=12000)
        r,p = problem.profile(np.r_[logt0,sol.x],problem.mu)
        solutions.append((float(r@r),sol,p))
    successful = [x for x in solutions if x[1].success and not np.any(x[1].active_mask)]
    loss, sol, p = min(successful or solutions,key=lambda x:x[0])
    return ProfilePoint(float(np.exp(logt0)),loss,None,tuple(map(float,p)),bool(sol.success),
        bool(np.any(sol.active_mask)),int(sol.nfev),str(sol.message))


@dataclass(frozen=True)
class ChiralScaleProfiler:
    plan: ChiralScalePlan = ChiralScalePlan()

    def run(self,physical,beta,*,masses,coefficients=None,weighting_covariance,
            t0_values_fm2=None,deformations=()):
        """Profile an explicit fixed full Gaussian metric, with no error claims.

        By default scan the supported domain on 41 log-spaced points plus a
        local tangent-based grid. Failed points remain visible with no delta
        loss. Additional shapes have unconstrained amplitudes, no BAIC weights.
        """
        plan = self.plan
        if plan.metric is not FitMetric.FULL:
            raise ChiralScaleError('likelihood profiling requires a full Gaussian metric')
        if beta.validation.status!='validated' and not plan.allow_exploratory:
            raise ChiralScaleError('exploratory beta input requires allow_exploratory=True')
        deformations = tuple(deformations)
        if any(not isinstance(s,FlowDeformation) or len(s.values)!=len(physical.times_fm2) for s in deformations):
            raise ChiralScaleError('deformation must cover every supplied physical time')
        if len({s.name for s in deformations}) != len(deformations):
            raise ChiralScaleError('deformation names must be distinct')
        try:
            tr = plan._trajectory(beta, masses, coefficients)
            selected=(np.asarray(physical.times_fm2)>=plan.low_fm2)&(np.asarray(physical.times_fm2)<=plan.high_fm2)
            shapes=np.column_stack([np.asarray(s.values)[selected] for s in deformations]) if deformations else None
            p=Problem(_DataView(physical,beta,masses),tr,low=plan.low_fm2,high=plan.high_fm2,spacings=plan.spacings,
                degree=plan.cutoff_degree,cutoff=plan.cutoff,family=plan.power_family,wilson=plan.wilson_order,
                channel=physical.convention.channel,extra_power=shapes)
            covariance=np.asarray(weighting_covariance,dtype=float)
            if covariance.shape!=(len(p.mu),len(p.mu)):
                raise ChiralScaleError('profile covariance must cover exactly the selected data')
            p.W,whitening_error=covariance_factor(covariance,inverse=True)
            fit=p.fit()
            if not fit['success']:
                raise ChiralScaleError('profile reference optimization did not converge')
            geometry=_geometry(p,fit['p'])
            lo,hi=p.bounds
            if t0_values_fm2 is None:
                width=geometry['tangent_sd_log_t0'] or hi-lo
                local=np.clip(fit['p'][0]+width*np.array([-4,-3,-2,-1,-.5,0,.5,1,2,3,4]),lo+2e-6,hi-2e-6)
                grid=np.unique(np.r_[np.linspace(lo+2e-6,hi-2e-6,41),local,fit['p'][0]])
            else:
                values=np.asarray(t0_values_fm2,dtype=float)
                if values.ndim!=1 or len(values)<2 or not np.isfinite(values).all() or np.any(values<=0) or np.any(np.diff(values)<=0):
                    raise ChiralScaleError('profile times must be finite, positive and strictly increasing')
                grid=np.log(values)
                if min(grid)<lo or max(grid)>hi:
                    raise ChiralScaleError('profile times leave the supported trajectory domain')
            points=[]
            for logt in grid:
                try:point=_fixed_fit(p,float(logt),fit['p'])
                except (ValueError,linalg.LinAlgError) as error:
                    point=ProfilePoint(float(np.exp(logt)),None,None,(),False,False,0,str(error))
                points.append(point)
            valid=[x for x in points if x.converged and not x.spacing_at_boundary]
            if valid and min(x.loss for x in valid)<fit['loss']-1e-7:
                best=min(valid,key=lambda x:x.loss)
                fit=p.fit(start=np.array(best.parameters))
                if not fit['success'] or fit['loss']>best.loss+1e-7:
                    raise ChiralScaleError('scan found a lower solution not recovered by the reference fit')
                geometry=_geometry(p,fit['p'])
            points=tuple(replace(x,delta_loss=x.loss-fit['loss']) if x.converged and not x.spacing_at_boundary else x for x in points)
        except (ValueError,linalg.LinAlgError) as error:
            if isinstance(error,ChiralScaleError):raise
            raise ChiralScaleError(str(error)) from error
        best=float(np.exp(fit['p'][0]))
        payload=dict(schema_version=1,status='conditional profile diagnostic',plan=asdict(plan),
            best_t0_fm2=best,minimum_loss=fit['loss'],reference_at_boundary=fit['at_boundary'],
            best_parameters=fit['p'].tolist(),prediction=fit['prediction'].tolist(),
            parameter_layout=dict(power_count=p.np,extra_power_count=len(deformations),cutoff_count=p.nc,spacing_start=p.k),
            times_fm2=p.ts.tolist(),supported_t0_domain_fm2=list(np.exp(p.bounds)),
            points=[asdict(x) for x in points],geometry=geometry,deformations=[asdict(s) for s in deformations],
            covariance_sha256=hashlib.sha256(np.asarray(covariance,dtype='<f8').tobytes()).hexdigest(),
            whitening_error=whitening_error,beta_validation=asdict(beta.validation),
            provenance=list(physical.provenance + beta.provenance + masses.provenance
                            + (tr.table.provenance if tr.table is not None else ())),
            limitations=['Fixed central beta/masses and fixed metric; source covariance is not re-estimated or replaced.',
                'Loss-rise thresholds are diagnostics, not calibrated confidence or posterior intervals.',
                'Extra shapes have unrestricted amplitudes; no probability model or BMA weight is assigned.',
                'Successful minimization does not prove global uniqueness; failed points and domain boundaries remain explicit.'])
        return ChiralScaleProfileResult(best,fit['loss'],points,json.dumps(payload,sort_keys=True,allow_nan=False))
