"""Residual diagnostics in point-count units, separate from integrated risk.

The fit's normalized flow-time measure and generalized Q are never changed.
Pointwise sums are descriptive residual diagnostics for the SAME solution;
their chi-square calibration must not be inferred for correlated data.
"""
from dataclasses import replace
import numpy as np
import gvar as gv
import weakref

_RESIDUAL_CACHE={}


def residual_summary(residual, quadrature, *, beta_points, coefficients,
                     latent, prior_count, prior_penalty):
    r=np.asarray(residual,float)
    n=int(beta_points);k=int(coefficients);m=int(prior_count)
    if r.shape != (n*(2 if latent else 1),) or not np.isfinite(r).all():
        raise ValueError('Residual vector must contain every fitted data observation')
    weights=np.ones(n) if quadrature is None else np.asarray(quadrature,float)
    if weights.shape!=(n,) or np.any(weights<=0):raise ValueError('Invalid time quadrature')
    full=np.tile(weights,2 if latent else 1)
    data=float(r@r)
    return dict(pointwise_data_chi2=data,pointwise_augmented_chi2=data+prior_penalty,
                data_dof=n-k,augmented_dof=n+m-k,
                observation_count=len(r),fitted_parameter_count=k+(n if latent else 0),
                prior_count=m,prior_penalty=float(prior_penalty),
                integrated_data_loss=float(np.sum(full*r*r)))


def solution_residual_summary(problem, fitted_x, parameters):
    n=len(problem.x);latent=problem.options.coupling_errors
    errors=np.sqrt(np.diag(problem.covariance))
    prediction=problem.bound.evaluate(fitted_x,1/problem.times,parameters,problem.observables)
    r=(prediction-problem.means[-n:])/errors[-n:]
    if latent:r=np.r_[(fitted_x-problem.means[:n])/errors[:n],r]
    root,target=problem.bound.gaussian_prior
    penalty=float(np.sum((root@parameters[:root.shape[1]]-target)**2)) if len(target) else 0.
    return residual_summary(r,problem.quadrature_weights,beta_points=n,
        coefficients=problem.bound.parameter_count,latent=latent,
        prior_count=len(target),prior_penalty=penalty)


def _recover_old_summary(result,curve,member):
    """Old fits: profile only latent x at FIXED coefficients, not a model refit.

    Reconstructing the original observations/measure is mandatory. Validate the
    recovered objective against the retained loss before using any new number.
    """
    from scipy import optimize,sparse
    from ._analysis_engine.stages.joint import select_times
    from ._analysis_engine.fitting.joint import JointProblem
    from ._analysis_engine.fitting._uncorrelated_joint import _partials
    cfg=result.configuration
    region=next(r for r in cfg.regions if r.name==curve.region)
    average=region.model or cfg.model
    window=getattr(member,'window',cfg.times)
    explicit=None if cfg.flow_times is None else tuple(t for t in cfg.flow_times if window[0]<=t<=window[1])
    cfg=replace(cfg,model=member.bound.model,regions=(replace(region,model=None),),
        times=window,flow_times=explicit,time_measure=getattr(average,'measure',cfg.time_measure),verbosity=0)
    inputs=[]
    for trajectory in result.source.trajectories:
        bare=trajectory.key.identity[0]
        if not region.includes(bare):continue
        for channel in trajectory.channels:
            if channel.flow==curve.flow and (channel.observable in curve.observables
                                            if curve.observable=='common' else channel.observable==curve.observable):
                inputs.append((float(bare),channel))
    inputs.sort(key=lambda pair:(pair[0],pair[1].observable))
    if not inputs:raise ValueError('Cannot reconstruct original joint-fit observations')
    available=set.intersection(*(set(c.beta_flow_times)&set(c.flow_times) for _,c in inputs))
    times=select_times(available,cfg)
    maps=[(dict(zip(c.flow_times,c.coupling)),dict(zip(c.beta_flow_times,c.beta))) for _,c in inputs]
    x=np.array(gv.mean([g[t] for t in times for g,_ in maps]))
    values=np.asarray(gv.mean(member.sources))
    expected=[g[t] for t in times for g,_ in maps]+[b[t] for t in times for _,b in maps]
    if not cfg.fit.coupling_errors:expected=expected[len(x):]
    if not np.array_equal(values,np.asarray(gv.mean(expected))):
        raise ValueError('Residual audit source ordering differs from the original fit')
    measure=getattr(average,'measure',cfg.time_measure)
    quadrature=None if measure is None else np.repeat(measure.weights(np.asarray(times)),len(inputs))/max(1,len(member.bound.observables))
    # Only marginal errors are needed. Do not reconstruct the expensive full
    # primary-source covariance for this presentation-only audit.
    covariance=np.diag(np.asarray(gv.sdev(member.sources))**2)
    ops=tuple(c.observable for _ in times for _,c in inputs) if member.bound.observables else None
    problem=JointProblem(member.bound,x,np.repeat(times,len(inputs)),values,covariance,
        cfg.fit,cfg.covariance,ops,quadrature)
    if not np.array_equal(problem.means,np.asarray(gv.mean(member.sources))):
        raise ValueError('Residual audit source ordering differs from the original fit')
    p=member.evidence.means;n=len(problem.x);x=problem.x
    if problem.options.coupling_errors:
        sx,sy=np.sqrt(np.diag(problem.covariance)).reshape(2,n)
        def residual(x):
            y=problem.bound.evaluate(x,1/problem.times,p,problem.observables)
            return np.r_[(x-problem.x)/sx,(y-problem.means[-n:])/sy]
        def jac(x):
            _,_,slope=_partials(problem,x,p)
            return sparse.vstack((sparse.diags(1/sx),sparse.diags(slope/sy)),format='csr')
        fit=optimize.least_squares(residual,x,jac=jac,bounds=(0,member.bound.scale),
            x_scale=sx,ftol=1e-12,xtol=1e-12,gtol=1e-10,max_nfev=100)
        if not fit.success:raise ValueError('Fixed-coefficient latent residual audit did not converge')
        x=fit.x
    summary=solution_residual_summary(problem,x,p)
    if not np.isclose(summary['integrated_data_loss'],member.evidence.quality.statistic,rtol=2e-5,atol=1e-8):
        raise ValueError('Recovered residuals do not reproduce saved joint loss; rerun the model fit')
    return summary


def joint_quality_row(member, *, observable=None, result=None, curve=None):
    from .compactified_diagnostics import member_diagnostics
    q=member.evidence.quality
    summary=dict(getattr(member.evidence,'residual_diagnostics',()))
    if not summary:
        if result is None or curve is None:
            raise ValueError('Old evidence needs the live result to recover pointwise residuals')
        key=id(member);cached=_RESIDUAL_CACHE.get(key)
        if cached is not None and cached[0]() is member:
            summary=cached[1]
        else:
            summary=_recover_old_summary(result,curve,member)
            try:
                reference=weakref.ref(member,lambda _,k=key:_RESIDUAL_CACHE.pop(k,None))
                _RESIDUAL_CACHE[key]=(reference,summary)
            except TypeError:pass
    _,_,_,penalty=member_diagnostics(member,observable)
    if not np.isclose(penalty,summary['prior_penalty'],rtol=2e-6,atol=1e-8):
        raise ValueError('Reported priors do not match fitted residual diagnostics')
    nu=summary['data_dof'];nua=summary['augmented_dof']
    return dict(summary,data_chi2=summary['pointwise_data_chi2'],nominal_dof=nu,
        data_chi2_over_nominal_dof=summary['pointwise_data_chi2']/nu if nu>0 else np.nan,
        augmented_loss=summary['pointwise_augmented_chi2'],
        augmented_chi2_over_dof=summary['pointwise_augmented_chi2']/nua if nua>0 else np.nan,
        integrated_augmented_loss=q.statistic+penalty,
        loss_over_expected=q.normalized_statistic,Q_percent=100*q.q_value,
        Q_mc_error_percent=100*q.q_mc_error,
        diagnostic_definition='Pointwise standardized residual sum; descriptive, not a calibrated correlated chi-square',
        Q_definition='Original integrated-loss Bruno-Sommer Q; unchanged')
