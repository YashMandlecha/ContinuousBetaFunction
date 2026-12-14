"""One positive Taylor coefficient in a diagonal-weight Gaussian-prior joint fit.

User-requested toolkit restriction: b3 >= 0, with the first hybrid Gaussian
prior restricted to its positive half. Empirical Bayes includes its nonzero
mean and centered covariance, with the half-normal third/fourth cumulants in
score uncertainty (empirical_bayes.positive_scores). These are moment equations
rather than half-normal marginal-likelihood scores.

The fit-quality null is simulated for the constrained MAP estimator, not a
Gaussian tangent with the bound ignored. In the fixed tangent model the
one-inequality solution is an exact precision-metric projection. Noise retains
the full empirical covariance. Risk optimism is the active-set Stein trace.
This extends the Bruno--Sommer general-weight construction (CPC 285 (2023)
108643, Appendix A); the half-normal restriction/projection is toolkit algebra.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
import numpy as np
from scipy import linalg
from .covariance import FitQuality
from .polynomial import FitError


@dataclass(frozen=True)
class PositiveCoefficientEvidence:
    """Unconstrained tangent parent and one-inequality projection geometry.

    Parent data response and prior factor retain the toolkit's local
    data-plus-prior-risk perturbation law. Projecting draws preserves support
    at a boundary, unlike symmetric Gaussian errors. This is a local sampling
    approximation, not an exact nonlinear posterior or a coverage guarantee.
    """
    row: np.ndarray
    offset: float
    direction: np.ndarray
    parent_means: np.ndarray
    parent_response: np.ndarray
    parent_prior_factor: np.ndarray
    active: bool

    def __post_init__(self):
        object.__setattr__(self,'active',bool(self.active))
        for name in ('row','direction','parent_means','parent_response','parent_prior_factor'):
            a=np.array(getattr(self,name),dtype=float,copy=True)
            if not np.isfinite(a).all():raise FitError('nonfinite positive-coefficient geometry')
            a.setflags(write=False);object.__setattr__(self,name,a)
        if not np.isclose(self.row@self.direction,1.,rtol=1e-10,atol=1e-12):
            raise FitError('positive projection direction does not normalize its constraint')

    def project(self, parameters):
        p=np.asarray(parameters,float)
        amount=np.maximum(0.,-(p@self.row+self.offset))
        return p+amount[...,None]*self.direction

    def covariance(self,source_covariance):
        r=self.parent_response;f=self.parent_prior_factor
        c=r@source_covariance@r.T+f@f.T
        return (c+c.T)/2

    def sample(self,source_covariance=None,*,source_factor=None,draws=4096,seed=20261116):
        if source_factor is not None:
            # Contract exact primary factors before forming a covariance.
            # Row scaling and QR preserve small constrained variances beside
            # much larger nuisance variances without squaring the condition.
            data=np.asarray(self.parent_response@source_factor)
            factor=np.column_stack((data,self.parent_prior_factor))
            scales=np.linalg.norm(factor,axis=1);scales=np.where(scales>0,scales,1.)
            _,triangular=linalg.qr((factor/scales[:,None]).T,mode='economic')
            root=triangular.T*scales[:,None]
        else:
            covariance=self.covariance(source_covariance)
            eigen,vectors=linalg.eigh(covariance)
            tolerance=128*len(eigen)*np.finfo(float).eps*max(1.,float(linalg.norm(covariance,np.inf)))
            if eigen[0]<-tolerance:raise FitError('positive coefficient parent covariance is not positive semidefinite')
            root=vectors*np.sqrt(np.maximum(0,eigen))
        rng=np.random.default_rng(seed)
        return self.project(self.parent_means+rng.standard_normal((draws,root.shape[1]))@root.T)


def constraint(bound):
    method=getattr(bound.model.continuum,'four_loop_constraint',None)
    value=None if method is None else method(bound.theory)
    if value is None:return None
    h,o=value
    return np.r_[h,np.zeros(bound.parameter_count-len(h))],o


def aligned_change(change,row):
    """Rotate an invertible preconditioner so the first coordinate carries h p."""
    vector=row@change
    norm=float(linalg.norm(vector))
    if not norm>0:raise FitError('unidentified positive Taylor direction')
    unit=vector/norm
    # Complete an orthonormal basis, fixing its first vector's sign.
    orthogonal=linalg.qr(np.column_stack((unit,np.eye(len(unit)))),mode='full')[0]
    if orthogonal[:,0]@unit<0:orthogonal[:,0]*=-1
    return change@orthogonal,norm


def null_draws(whitened,prior,residual_covariance,row,prior_sd,*,draws=32768,seed=20261022,batch=256):
    """Yield constrained-MAP residual samples in the per-point residual space.

    Only the first hybrid prior coordinate is half normal; all others are
    Gaussian. Derivation uses (I-H) F Sigma = X A^-1 R' and the same QR
    factors as the production solver, avoiding ill-scaled prior inversion.
    """
    n,k=whitened.shape
    scales=np.linalg.norm(np.vstack((whitened,prior)),axis=0)
    orthogonal,triangular=linalg.qr(np.vstack((whitened,prior))/scales[None,:],mode='economic')
    full=linalg.solve_triangular(triangular,orthogonal.T)/scales[:,None]
    gain,extra=full[:,:n],full[:,n:]
    qdata=orthogonal[:n]
    factor=qdata@orthogonal[n:].T
    v=(full@full.T)@row;variance=float(row@v)
    if not variance>0:raise FitError('positive Taylor direction has zero posterior tangent variance')
    direction=whitened@v/variance
    aprior=-row@extra;aprior[0]+=prior_sd
    anoise=row@gain
    eigen,vectors=linalg.eigh((residual_covariance+residual_covariance.T)/2)
    tolerance=128*n*np.finfo(float).eps*max(1.,float(linalg.norm(residual_covariance,np.inf)))
    if eigen[0]<-tolerance:raise FitError('positive-fit noise covariance is not positive semidefinite')
    keep=eigen>tolerance;root=vectors[:,keep]*np.sqrt(eigen[keep])
    rng=np.random.default_rng(seed)
    for first in range(0,draws,batch):
        size=min(batch,draws-first)
        z=rng.standard_normal((size,prior.shape[0]));z[:,0]=abs(z[:,0])
        noise=rng.standard_normal((size,root.shape[1]))@root.T
        unconstrained=-(z@factor.T+noise-(noise@qdata)@qdata.T)
        ahat=z@aprior+noise@anoise
        yield unconstrained+np.maximum(0.,-ahat)[:,None]*direction


def positive_quality(statistic,whitened,prior,residual_covariance,row,prior_sd,
                     active,*,saturated_trace=0.,draws=32768,seed=20261022):
    n,k=whitened.shape
    scales=np.linalg.norm(np.vstack((whitened,prior)),axis=0)
    q,r=linalg.qr(np.vstack((whitened,prior))/scales[None,:],mode='economic')
    full=linalg.solve_triangular(r,q.T)/scales[:,None]
    gain=full[:,:n];hat=whitened@gain
    if active:
        v=(full@full.T)@row
        hat-=np.outer(whitened@v,row@gain)/float(row@v)
    optimism=float(np.einsum('ij,ji->',hat,residual_covariance))+saturated_trace
    exceed=0;expected=0.
    for residual in null_draws(whitened,prior,residual_covariance,row,prior_sd,draws=draws,seed=seed):
        loss=np.sum(residual*residual,axis=1)
        exceed+=int(np.count_nonzero(loss>=statistic));expected+=float(loss.sum())
    qvalue=exceed/draws
    return FitQuality(statistic,n-(k-len(prior)),expected/draws,qvalue,
        float(np.sqrt(qvalue*(1-qvalue)/draws)),
        f'half-normal prior, one-inequality constrained Gaussian tangent null; {exceed}/{draws}, seed={seed}',
        1.,1.,draws,exceed,fitted_optimism=optimism)


def positive_time_quality(problem,solution,*,label,window,draws,seed):
    """Resolve the SAME constrained null by time, with joint multiplicity accounting."""
    from ._uncorrelated_joint import _partials
    from ..stages.joint_time_quality import summarize_time_quality
    n,k=len(problem.x),problem.bound.parameter_count
    covariance=problem.covariance
    errors=np.sqrt(np.diag(covariance))
    if problem.quadrature_weights is not None:
        errors/=np.sqrt(np.tile(problem.quadrature_weights,2 if problem.options.coupling_errors else 1))
    latent=problem.options.coupling_errors
    sx,sy=(errors[:n],errors[n:]) if latent else (np.zeros(n),errors)
    x=solution.fitted_coordinates if latent else problem.x
    prediction,fp,fx=_partials(problem,x,solution.means)
    loss=((prediction-problem.means[-n:])/sy)**2
    if latent:loss+=((x-problem.means[:n])/sx)**2
    if not np.isclose(loss.sum(),solution.quality.statistic,rtol=1e-6,atol=1e-10):
        raise FitError('positive per-time loss does not equal the stored fit statistic')
    d=np.sqrt(sy**2+(sx*fx)**2)
    if latent:
        xx,xy,yy=covariance[:n,:n],covariance[:n,n:],covariance[n:,n:]
        residual_cov=(yy+fx[:,None]*xx*fx[None,:]-fx[:,None]*xy-xy.T*fx[None,:])/np.outer(d,d)
    else:residual_cov=covariance/np.outer(d,d)
    root,_=problem.bound.gaussian_prior
    prior=np.c_[root,np.zeros((len(root),k-root.shape[1]))]
    row,_=constraint(problem.bound)
    times=np.unique(problem.times)
    indicator=np.array([problem.times==t for t in times],dtype=float).T
    samples=np.empty((draws,len(times)))
    first=0
    for residual in null_draws(fp/d[:,None],prior,residual_cov,row,
            problem.bound.model.continuum.taylor_width,draws=draws,seed=seed):
        size=len(residual);samples[first:first+size]=(residual**2)@indicator;first+=size
    return summarize_time_quality(times,loss@indicator,samples.mean(axis=0),samples,
        label=label,window=window,seed=seed)
