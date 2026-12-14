"""Correlated physical-channel continuum and withheld-block diagnostics.

The continuum is independent at every supplied time, without SFTX or a beta
input. Channel-dependent powers of a^2/t vanish at the common intercept.
Covariance and train/test correlations are retained in invertible difference
coordinates; no statistical modes or unidentified model directions are cut.

Sources. Polynomial continuum extrapolation in a²/t at fixed physical flow time with
channel-dependent cutoff terms and a common intercept: toolkit choice, the same form as the
toolkit's sequential continuum stage (docs/continuum-and-joint.md). Withheld-block (train/test) diagnostics: Stone, J. R. Stat.
Soc. B 36 (1974) 111–133, https://doi.org/10.1111/j.2517-6161.1974.tb00994.x (cross-validation).
"""
from dataclasses import dataclass, asdict
import json
import numpy as np
import gvar as gv
from scipy import linalg, optimize, stats

from .api import PhysicalFlowData, ChiralScaleError, FitMetric
from ._constants import TREF
from ._numerics import covariance_factor, record


@dataclass(frozen=True)
class CommonContinuumData:
    channels: tuple[PhysicalFlowData, ...]

    def __post_init__(self):
        object.__setattr__(self, 'channels', tuple(self.channels))
        if not self.channels or any(not isinstance(d, PhysicalFlowData) for d in self.channels):
            raise ChiralScaleError('common continuum requires PhysicalFlowData channels')
        first=self.channels[0]
        if len({d.convention.channel for d in self.channels})!=len(self.channels):
            raise ChiralScaleError('duplicate physical channel')
        for d in self.channels[1:]:
            if d.ensembles!=first.ensembles or d.times_fm2!=first.times_fm2:
                raise ChiralScaleError('channels must share ensemble and time coordinates')
            diff=np.array(d.spacings_fm)-np.array(first.spacings_fm)
            if np.any(gv.mean(diff)!=0) or np.any(gv.sdev(diff)!=0):
                raise ChiralScaleError('channels must share the same correlated spacing inputs')
            if d.convention.step_size!=first.convention.step_size:
                raise ChiralScaleError('integration-step alternatives require a separate comparison')


@dataclass(frozen=True)
class FlowHoldout:
    channel: str
    ensemble: str


@dataclass(frozen=True)
class CommonContinuumPlan:
    low_fm2: float = .008
    high_fm2: float = .020
    cutoff: str = 'free2log2'
    shared: bool = True
    holdouts: tuple[FlowHoldout, ...] = ()
    metric: FitMetric = FitMetric.FULL
    metric_reason: str = ''
    quality_trials: int = 8192

    def __post_init__(self):
        object.__setattr__(self,'holdouts',tuple(self.holdouts))
        if not np.isfinite([self.low_fm2,self.high_fm2]).all() or not 0<self.low_fm2<=self.high_fm2:
            raise ChiralScaleError('invalid continuum window')
        if self.cutoff not in ('linear','quadratic','cubic','free2log0','free2log1','free2log2'):
            raise ChiralScaleError('unsupported physical cutoff family')
        if not isinstance(self.shared,bool) or any(not isinstance(h,FlowHoldout) for h in self.holdouts):
            raise ChiralScaleError('invalid sharing or withheld-block specification')
        if len(set(self.holdouts))!=len(self.holdouts):
            raise ChiralScaleError('duplicate withheld block')
        if not isinstance(self.metric,FitMetric):raise ChiralScaleError('explicit FitMetric required')
        if self.metric is FitMetric.BRUNO_SOMMER and not self.metric_reason:
            raise ChiralScaleError('general weights require an explicit reason')
        if not isinstance(self.quality_trials,int) or self.quality_trials<256:
            raise ChiralScaleError('at least 256 quality trials required')


@dataclass(frozen=True)
class CommonContinuumResult:
    times_fm2: tuple[float, ...]
    continuum_labels: tuple[str, ...]
    continuum: tuple[tuple[object, ...], ...]
    held_residuals: tuple[object, ...]
    _record: str

    def to_record(self):
        return json.loads(self._record)


class _CommonProblem:
    def __init__(self,data,plan):
        self.data,self.plan=data,plan
        first=data.channels[0];times=np.array(first.times_fm2)
        selected=np.flatnonzero((times>=plan.low_fm2)&(times<=plan.high_fm2))
        if not len(selected):raise ChiralScaleError('empty physical continuum window')
        self.ts=times[selected];self.nt=len(selected);self.n=len(first.ensembles);self.nc=len(data.channels)
        self.labels=tuple(d.convention.channel for d in data.channels)
        valid={FlowHoldout(c,e) for c in self.labels for e in first.ensembles}
        if any(h not in valid for h in plan.holdouts):raise ChiralScaleError('unknown withheld block')
        self.Z=[np.eye(self.nt)]
        if plan.cutoff!='linear':self.Z.append(np.eye(self.nt))
        if plan.cutoff=='cubic':self.Z.append(np.eye(self.nt))
        if plan.cutoff.startswith('free2log'):
            self.Z.append(np.vander(np.log(self.ts/TREF),int(plan.cutoff[-1])+1,increasing=True))
        self.ncont=self.nt*(1 if plan.shared else self.nc)
        self.percut=sum(z.shape[1] for z in self.Z)
        self.k=self.ncont+self.nc*self.percut
        self.coords=[(c,e,t) for c in range(self.nc) for e in range(self.n) for t in range(self.nt)]
        a=np.array(first.spacings_fm)
        self.values=np.r_[a*a/TREF,np.array([data.channels[c].couplings[e][selected[t]] for c,e,t in self.coords])]
        self.mean=gv.mean(self.values)
        self.held=np.array([self.n+i for i,(c,e,t) in enumerate(self.coords)
            if FlowHoldout(self.labels[c],first.ensembles[e]) in plan.holdouts],int)
        self.train=np.array([i for i in range(len(self.values)) if i not in set(self.held)],int)
        if len(self.train)<=self.k+self.n:raise ChiralScaleError('no residual degrees of freedom in training data')
        # Construct an invertible observation basis using TRAINING rows only.
        # A held value must never appear in a training-channel difference.
        self.B=np.eye(len(self.train));lookup={full:j for j,full in enumerate(self.train)}
        for e in range(self.n):
            for t in range(self.nt):
                rows=[lookup[self.n+(c*self.n+e)*self.nt+t] for c in range(self.nc)
                      if self.n+(c*self.n+e)*self.nt+t in lookup]
                for j in rows[1:]:self.B[j,rows[0]]=-1
        self.observed=self.B@self.values[self.train]
        self.mu=gv.mean(self.observed);self.C=gv.evalcov(self.observed)
        if plan.metric is FitMetric.FULL:
            self.W,self.whitening_error=covariance_factor(self.C,inverse=True)
        else:
            # Marginal weights are defined in PHYSICAL LEVEL coordinates;
            # differences are only an arithmetic basis, not a new fit metric.
            self.W=np.diag(1/gv.sdev(self.values[self.train]))@linalg.inv(self.B)
            self.whitening_error=None
        self.sigma=np.asarray(gv.sdev(self.values[:self.n]))
        # Structural rank is tested BEFORE weighting. In particular, adding
        # channels cannot identify a shared cubic extrapolation at only 3 a's.
        _,A=self.design(self.mean[:self.n]);A=A[self.train]
        norms=np.linalg.norm(A,axis=0)
        if np.any(norms==0) or np.linalg.matrix_rank(A/norms)!=self.k:
            raise ChiralScaleError('unidentified cutoff/continuum direction; no mode removed')

    def design(self,z):
        A=np.zeros((len(self.values),self.k));b=np.r_[z,np.zeros(len(self.coords))]
        for i,(c,e,t) in enumerate(self.coords,self.n):
            A[i,t+(0 if self.plan.shared else c*self.nt)]=1
            start=self.ncont+c*self.percut;x=z[e]*TREF/self.ts[t]
            for d,Z in enumerate(self.Z,1):
                A[i,start:start+Z.shape[1]]=x**d*Z[t];start+=Z.shape[1]
        return b,A

    def derivative_design(self,z,e,order=1):
        D=np.zeros((len(self.values),self.k))
        for i,(c,ee,t) in enumerate(self.coords,self.n):
            if ee!=e:continue
            start=self.ncont+c*self.percut;x=z[e]*TREF/self.ts[t];q=TREF/self.ts[t]
            for d,Z in enumerate(self.Z,1):
                factor=(d*x**(d-1)*q if order==1 else (d*(d-1)*x**(d-2)*q*q if d>=2 else 0))
                D[i,start:start+Z.shape[1]]=factor*Z[t];start+=Z.shape[1]
        return D

    def jac(self,p):
        z=p[self.k:];_,A=self.design(z)
        J=np.column_stack((A,np.zeros((len(self.values),self.n))))
        J[:self.n,self.k:]=np.eye(self.n)
        for e in range(self.n):J[:,self.k+e]+=self.derivative_design(z,e)@p[:self.k]
        return J

    def profile(self,z,observed=None):
        observed=self.mu if observed is None else observed
        b,A=self.design(z);A=self.B@A[self.train];b=self.B@b[self.train]
        WA=self.W@A;norms=np.linalg.norm(WA,axis=0)
        coeff,_,rank,_=linalg.lstsq(WA/norms,self.W@(observed-b),lapack_driver='gelsy')
        if rank!=self.k:raise ChiralScaleError('weighted linear design is unidentified; no mode removed')
        coeff/=norms;p=np.r_[coeff,z];res=self.W@(b+A@coeff-observed)
        q,r=linalg.qr(WA/norms,mode='economic')
        V=self.W@self.B@self.jac(p)[self.train,self.k:]
        jac=V-q@(q.T@V)
        for e in range(self.n):
            D=self.W@self.B@self.derivative_design(z,e)[self.train]
            jac[:,e]-=q@linalg.solve_triangular(r.T,D.T@res/norms,lower=True)
        return res,p,jac

    def fit(self):
        sol=optimize.least_squares(lambda z:self.profile(z)[0],self.mean[:self.n],
            jac=lambda z:self.profile(z)[2],bounds=(np.zeros(self.n),np.full(self.n,np.inf)),
            x_scale=self.sigma,ftol=2e-11,xtol=2e-11,gtol=1e-8,max_nfev=2000)
        res,p,_=self.profile(sol.x)
        if not sol.success or np.any(sol.active_mask):raise ChiralScaleError('common continuum optimization unresolved or at boundary')
        return p,res,sol

    def response(self,p,res):
        Jall=self.jac(p);J=self.B@Jall[self.train];WJ=self.W@J
        scales=np.linalg.norm(WJ,axis=0)
        q,r=linalg.qr(WJ/scales,mode='economic')
        if np.linalg.matrix_rank(WJ/scales)!=len(p):raise ChiralScaleError('unidentified full tangent; no direction removed')
        wr=self.W.T@res;curv=np.zeros((len(p),len(p)))
        for e in range(self.n):
            D=self.B@self.derivative_design(p[self.k:],e)[self.train]
            curv[:self.k,self.k+e]=D.T@wr
            curv[self.k+e,:self.k]=curv[:self.k,self.k+e]
            D2=self.B@self.derivative_design(p[self.k:],e,2)[self.train]
            curv[self.k+e,self.k+e]=(D2@p[:self.k])@wr
        # Solve in QR parameter coordinates: avoids squaring the tangent's
        # condition number in a rounded normal matrix. No rank truncation.
        invr=linalg.solve_triangular(r,np.eye(len(p)))
        H=np.eye(len(p))+invr.T@(curv/scales[:,None]/scales[None,:])@invr
        H=(H+H.T)/2;minimum=float(np.linalg.eigvalsh(H)[0])
        if minimum<=0:raise ChiralScaleError('nonpositive residual-curvature Hessian')
        eta_response=linalg.solve(H,q.T@self.W,assume_a='pos')
        parameter_basis=invr/scales[:,None]
        response=parameter_basis@eta_response
        prediction_response=(Jall@parameter_basis)@eta_response
        return response,prediction_response,dict(qr_hessian_min=minimum,
            scaled_tangent_condition=float(np.linalg.cond(r)),
            scaled_score_norm=float(np.linalg.norm(WJ.T@res/scales)))

    def quality(self,p,loss):
        dof=len(self.train)-len(p)
        if self.plan.metric is FitMetric.FULL:
            return dict(training_Q=float(stats.chi2.sf(loss,dof)),expected_loss=float(dof),
                        Q_method='local full-Gaussian chi-square',Q_trials=None,Q_zero_upper95=None)
        J=self.W@self.B@self.jac(p)[self.train]
        q,_=linalg.qr(J/np.linalg.norm(J,axis=0),mode='economic')
        root=covariance_factor(self.C)
        projected=(np.eye(len(self.train))-q@q.T)@self.W@root
        draws=np.random.default_rng(47021).normal(size=(self.plan.quality_trials,len(self.train)))@projected.T
        Q=float(np.mean(np.sum(draws**2,axis=1)>=loss))
        return dict(training_Q=Q,expected_loss=float(np.sum(projected**2)),
                    Q_method='Bruno-Sommer projected original covariance',Q_trials=self.plan.quality_trials,
                    Q_zero_upper95=3/self.plan.quality_trials if Q==0 else None)


@dataclass(frozen=True)
class CommonContinuumCalculation:
    plan: CommonContinuumPlan = CommonContinuumPlan()

    def run(self,data: CommonContinuumData):
        if not isinstance(data,CommonContinuumData):raise ChiralScaleError('CommonContinuumData is required')
        try:
            problem=_CommonProblem(data,self.plan);p,res,sol=problem.fit()
            response,prediction_response,diagnostics=problem.response(p,res)
            source=problem.observed-problem.mu
            cont=p[:problem.ncont]+response[:problem.ncont]@source
            b,A=problem.design(p[problem.k:]);prediction=b+A@p[:problem.k]
            predicted=prediction+prediction_response@source
            held=problem.values[problem.held]-predicted[problem.held]
            held_record=None
            if len(held):
                hc=gv.evalcov(held)
                if self.plan.metric is FitMetric.FULL:
                    hw,he=covariance_factor(hc,inverse=True)
                else:
                    hw=np.diag(1/gv.sdev(held));he=None
                r=hw@gv.mean(held);loss=float(r@r)
                if self.plan.metric is FitMetric.FULL:
                    held_quality=dict(Q=float(stats.chi2.sf(loss,len(held))),
                        Q_method='local full-Gaussian chi-square',Q_trials=None,Q_zero_upper95=None)
                else:
                    factor=hw@covariance_factor(hc)
                    draws=np.random.default_rng(47021).normal(size=(self.plan.quality_trials,len(held)))@factor.T
                    Q=float(np.mean(np.sum(draws**2,axis=1)>=loss))
                    held_quality=dict(Q=Q,Q_method='marginal residual weights with full prediction-residual covariance',
                        Q_trials=self.plan.quality_trials,Q_zero_upper95=3/self.plan.quality_trials if Q==0 else None)
                held_record=dict(residual=record(held),prediction=record(predicted[problem.held]),
                    observed=record(problem.values[problem.held]),loss=loss,dof=len(held),
                    **held_quality,whitening_error=he)
            labels=('common',) if self.plan.shared else problem.labels
            rows=cont.reshape(len(labels),problem.nt)
            dof=len(problem.train)-len(p);loss=float(res@res)
            payload=dict(schema_version=1,status='conditional physical continuum diagnostic',plan=asdict(self.plan),
                channels=problem.labels,ensembles=data.channels[0].ensembles,times_fm2=problem.ts.tolist(),
                continuum_labels=labels,continuum=record(cont),parameters=p.tolist(),training_loss=loss,
                training_dof=dof,**problem.quality(p,loss),held=held_record,
                held_coordinates=[dict(channel=problem.labels[c],ensemble=data.channels[0].ensembles[e],t_fm2=float(problem.ts[t]))
                    for i,(c,e,t) in enumerate(problem.coords,problem.n) if i in set(problem.held)],
                whitening_error=problem.whitening_error,maximum_spacing_pull=float(max(abs(p[problem.k:]-problem.mean[:problem.n])/problem.sigma)),
                evaluations=sol.nfev,diagnostics=diagnostics,
                provenance=[list(d.provenance) for d in data.channels],
                limitations=['No SFTX or beta input; independent continuum value at each time.',
                    'Declared working metric; original covariance propagated without modification.',
                    'Local residual-curvature response includes original train/test cross-covariance.',
                    'Held flow measurements are excluded; measured lattice spacings remain available.',
                    'Q uses the local projected original covariance; no nonlinear coverage calibration.',
                    'No BMA weight or final physical-window acceptance is assigned.'])
        except (ValueError,linalg.LinAlgError) as error:
            if isinstance(error,ChiralScaleError):raise
            raise ChiralScaleError(str(error)) from error
        return CommonContinuumResult(tuple(problem.ts),labels,tuple(tuple(row) for row in rows),
            tuple(held),json.dumps(payload,sort_keys=True,allow_nan=False))
