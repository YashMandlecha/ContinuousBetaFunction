"""Full-covariance interpolation with a declared Gaussian coefficient prior.

Same Gaussian-prior marginal null and Bayes-risk propagation as the existing
joint solver (_uncorrelated_joint.py; covariance.smoother_quality). Gaussian
linear conditioning: Rasmussen & Williams, Gaussian Processes for Machine
Learning (2006), Sec. 2.1. Original-input response: Bruno & Sommer, CPC 285
(2023) 108643, Appendix A. TRF: Branch, Coleman & Li, SISC 21 (1999) 1–23.
The prior is never silently omitted. Empirical Bayes and regularized sequential
model-selection scores are intentionally unsupported by this vertical slice.
"""
from dataclasses import replace
import numpy as np
from scipy import linalg,optimize
from .interpolation_fit import NumericFitSolution,whitening,_prediction,_prediction_jacobian
from .polynomial import FitError


def solve_regularized_interpolation(problem):
    model=problem.bound.model
    if model.positive_four_loop:
        raise FitError('positive four-loop priors currently require the joint constrained solver')
    if model.empirical_bayes:
        raise FitError('sequential Gaussian priors require fixed hyperparameters')
    n,k=len(problem.x),problem.bound.parameter_count
    if n<=k:raise FitError('regularized interpolation retains the positive points-minus-parameters dof requirement')
    if n<2 or not np.isfinite(problem.x).all() or np.any(problem.x<=0) or np.ptp(problem.x)<=0:
        raise FitError('regularized interpolation needs distinct positive finite coupling coordinates')
    root,target=model.gaussian_prior(problem.bound.theory)
    m=len(target);count=k+(n if problem.options.coupling_errors else 0)
    if root.shape!=(m,k) or m<k:
        raise FitError('regularized interpolation requires a proper Gaussian prior on all physical coefficients')
    transform,condition=whitening(problem.covariance)
    prior=np.column_stack((root,np.zeros((m,count-k))))
    initial=np.r_[np.zeros(k),problem.x/problem.bound.scale] if problem.options.coupling_errors else np.zeros(k)
    baseline,derivative=_prediction_jacobian(problem,initial)
    design=transform@derivative[:,:k]
    initial[:k]=linalg.lstsq(np.vstack((design,root)),np.r_[transform@(problem.means-baseline),target])[0]
    _,derivative=_prediction_jacobian(problem,initial)
    augmented=np.vstack((transform@derivative[:,:k],root))
    scales=np.linalg.norm(augmented,axis=0)
    if np.any(scales==0):raise FitError('unidentified regularized interpolation parameter')
    _,triangular=linalg.qr(augmented/scales,mode='economic')
    change=linalg.solve_triangular(triangular,np.eye(k))/scales[:,None]
    start=initial.copy()
    coordinate=np.r_[np.zeros(k),initial[k:]]
    lower,upper=np.full(count,-np.inf),np.full(count,np.inf)
    if count>k:lower[k:],upper[k:]=0.,1.

    def unpack(z):
        return np.r_[start[:k]+change@z[:k],z[k:]]

    def residual(z):
        p=unpack(z)
        return np.r_[transform@(_prediction(problem,p)-problem.means),prior@p-target]

    def jacobian(z):
        p=unpack(z);_,j=_prediction_jacobian(problem,p)
        output=np.vstack((transform@j,prior))
        output[:,:k]=output[:,:k]@change
        return output

    options=problem.options
    result=optimize.least_squares(residual,coordinate,jac=jacobian,bounds=(lower,upper),
        x_scale='jac',max_nfev=options.maximum_evaluations,ftol=options.tolerance,
        xtol=options.tolerance,gtol=options.tolerance)
    if not result.success or np.any(result.active_mask):
        raise FitError('regularized interpolation failed or reached a latent-coupling boundary')
    parameters=unpack(result.x)
    prediction,derivative=_prediction_jacobian(problem,parameters)
    data_design=transform@derivative
    augmented=np.vstack((data_design,prior))
    scales=np.linalg.norm(augmented,axis=0)
    singular=linalg.svdvals(augmented/scales)
    if singular[-1]<=max(augmented.shape)*np.finfo(float).eps*singular[0]:
        raise FitError('rank-deficient regularized interpolation design')
    q,r=linalg.qr(augmented/scales,mode='economic')
    gain=linalg.solve_triangular(r,q.T)/scales[:,None]
    d=len(problem.means)
    sensitivity=gain[:,:d]@transform
    extra=gain[:,d:]
    covariance=sensitivity@problem.covariance@sensitivity.T+extra@extra.T
    data_residual=transform@(prediction-problem.means)
    statistic=float(data_residual@data_residual)
    from .covariance import smoother_quality
    # Whitened original covariance is I. Latent x directions are included in
    # this small full tangent space; no nuisance elimination is necessary.
    quality=smoother_quality(statistic,None,q[:d]@q[d:].T,transform@problem.covariance@transform.T,n,
                            smoother_factors=(q[:d],q[:d].T))
    quality=replace(quality,q_method=quality.q_method.replace('Gaussian-process','Gaussian-prior'),
                    covariance_condition=condition,design_condition=float(singular[0]/singular[-1]))
    return NumericFitSolution(parameters,sensitivity,covariance,prediction,derivative,statistic,n,
        quality.q_value,condition,quality.design_condition,result.nfev,extra,quality)
