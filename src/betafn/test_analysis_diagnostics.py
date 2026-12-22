"""Independent residual-count and source-variance closure tests, no real-data fits."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import gvar as gv
import pytest


@pytest.fixture(scope='module')
def engine():
    from betafn.toolkit_support import load_analysis_engine
    return load_analysis_engine(qcdevol_directory=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))


def problem(engine,latent,prior):
    from betafn._analysis_engine.fitting.joint import BoundJointModel,JointProblem
    model=engine.CompactifiedPolynomialModel(degree=5,pole_scale=8.,prior_width=.05 if prior else None)
    bound=BoundJointModel(engine.JointModel(model,engine.CutoffPolynomial((0,1),(1,))),engine.PerturbativeBetaFunction(4).coefficients,12.)
    x=np.tile(np.linspace(.7,9,8),3);t=np.repeat([3.,4.,5.],8)
    p=np.array([.04,-.02,.01,.002,-.001])
    y=bound.evaluate(x,1/t,p)+.001*np.sin(np.arange(len(x)))
    sd=np.full(len(x),.002)
    means=np.r_[x,y] if latent else y
    sds=np.r_[sd/10,sd] if latent else sd
    return JointProblem(bound,x,t,means,np.diag(sds*sds),
        engine.InterpolationFitOptions(coupling_errors=latent),engine.UncorrelatedFit(),
        quadrature_weights=np.repeat([.25,.5,.25],8))


@pytest.mark.parametrize('latent',[False,True])
@pytest.mark.parametrize('prior',[False,True])
def test_pointwise_statistics_are_raw_sums_with_priors_counted_once(engine,latent,prior):
    from betafn._analysis_engine.fitting.joint import solve_joint
    from betafn.joint_fit_reporting import joint_quality_row
    data=problem(engine,latent,prior);fit=solve_joint(data)
    assert not isinstance(fit,str),fit
    n=len(data.x);k=data.bound.parameter_count;m=data.bound.gaussian_prior_count
    x=fit.fitted_coordinates
    residual=(data.bound.evaluate(x,1/data.times,fit.means)-data.means[-n:])/.002
    if latent:residual=np.r_[(x-data.x)/.0002,residual]
    expected=residual@residual
    saved=dict(fit.residual_diagnostics)
    assert saved['pointwise_data_chi2']==pytest.approx(expected,rel=1e-10)
    assert saved['data_dof']==n-k
    assert saved['augmented_dof']==n+m-k
    assert saved['observation_count']==n*(2 if latent else 1)
    assert saved['integrated_data_loss']==pytest.approx(fit.quality.statistic,rel=1e-10)
    assert expected>1.5*fit.quality.statistic
    covariance=fit.response@data.covariance@fit.response.T
    if fit.prior_covariance is not None:covariance+=fit.prior_covariance
    member=SimpleNamespace(bound=data.bound,evidence=fit,prediction_covariance=covariance)
    row=joint_quality_row(member,observable='s')
    assert row['data_chi2_over_nominal_dof']==pytest.approx(expected/(n-k))
    assert row['augmented_chi2_over_dof']==pytest.approx((expected+row['prior_penalty'])/(n+m-k))
    assert row['Q_percent']==100*fit.quality.q_value


def test_two_combined_figures_keep_each_coefficient_prior_and_cell_executes(engine,tmp_path,monkeypatch):
    import json
    from betafn import BetaFunction,nf4_notebook_plots
    from betafn._analysis_engine.fitting.joint import solve_joint
    from betafn import compactified_diagnostics as diagnostic
    data=problem(engine,False,True);fit=solve_joint(data)
    member=SimpleNamespace(bound=data.bound,evidence=fit,
        prediction_covariance=fit.response@data.covariance@fit.response.T+fit.prior_covariance)
    result=SimpleNamespace(curves=tuple(SimpleNamespace(observable=op,members=(member,)) for op in ('p','c','s')))
    seen=[]
    def check(fig,**kw):seen.append(fig)
    diagnostic.write_parameter_diagnostics(result,tmp_path,show=False,figure_hook=check)
    means,widths=diagnostic.fitted_prior_marginals(member)
    assert len(seen)==2
    continuum_patches=seen[0].axes[0].patches
    expected=[(mean-sd,2*sd) for _ in range(3) for mean,sd in zip(means,widths) if np.isfinite(sd)]
    assert len(continuum_patches)==len(expected)
    for patch,bounds in zip(continuum_patches,expected):
        np.testing.assert_allclose((patch.get_x(),patch.get_width()),bounds)
        assert patch.get_alpha()==.20
    assert len({tuple(p.get_facecolor()) for p in continuum_patches})==data.bound.continuum.parameter_count
    assert not seen[1].axes[0].patches # flat cutoff coefficients acquire no bands
    assert len(seen[0].axes[0].get_yticks())==3*data.bound.continuum.parameter_count
    assert len(seen[1].axes[0].get_yticks())==3*data.bound.model.artifacts.parameter_count
    # Execute the actual cell, catching wrong keyword arguments to the table audit.
    real=diagnostic.write_parameter_diagnostics
    def quiet(*a,**kw):return real(*a,**kw,show=False)
    monkeypatch.setattr(diagnostic,'write_parameter_diagnostics',quiet)
    cell=next(c for c in json.loads(Path('nf4_notebook.ipynb').read_text())['cells'] if c.get('id')=='compactified-parameter-figures')
    scope=dict(ANALYSIS_METHOD='compactified',compactified_result=result,METHOD_OUTPUT_ROOT=tmp_path/'cell',
        bf=BetaFunction(nf=4),nf4_plots=nf4_notebook_plots,_nf4_plot_details=lambda:'Synthetic diagnostic',display=lambda *a:None)
    import matplotlib as mpl
    with mpl.rc_context({'text.usetex':True}):
        exec(compile(''.join(cell['source']),'parameter cell','exec'),scope)
    assert 'compactified_eb_audit' in scope
    # Prior-units figure plus the two raw-unit coefficient figures.
    assert len(list((tmp_path/'cell').glob('*.pdf')))==3
    assert (tmp_path/'cell'/'compactified_prior_vs_fit.pdf').exists()


def test_lambda_and_alpha_error_flows_close_and_keep_shared_covariance(engine,tmp_path):
    from betafn.synthetic_scale_fixture import example
    from betafn._analysis_engine import lambda_parameter as lp
    from betafn._analysis_engine.strong_coupling import StrongCouplingAnalysis
    from betafn._analysis_engine.strong_coupling.graph import ContinuumSourcePartition,SourceGroup
    from betafn._analysis_engine.fitting.source_covariance import source_covariance
    from betafn.analysis_error_flow import lambda_variance_flow,alpha_variance_flow,write_variance_flow,check_alpha_flow
    functions,configuration,_=example(tmp_path)
    scale=configuration.run(functions)
    normalization=lp.LambdaParameter(blind=lp.PersistentBlind.open_or_create(tmp_path/'synthetic.blind')).run(functions)
    alpha=StrongCouplingAnalysis(perturbative_uncertainty=False).run(normalization,scale)
    coordinates=functions.coordinates()
    group=SourceGroup('ensemble/7p25/l24l24l24t48/0p001','synthetic strong ensemble','ensemble',
        (('bare coupling','7p25'),('volume','l24l24l24t48'),('mass','0p001')))
    partition=ContinuumSourcePartition((group,),np.array([source_covariance(coordinates)]),np.asarray(gv.mean(coordinates)))
    lam=lambda_variance_flow(normalization,partition,systematics=(dict(name='volume sensitivity',relative_sd_percent=.5,provenance='synthetic assessed variation',covers=('volume',)),))
    alf=alpha_variance_flow(alpha,normalization,scale,partition)
    assert check_alpha_flow(alf, alpha) is alf
    with pytest.raises(ValueError, match='earlier result'):
        check_alpha_flow(replace(alf, alpha_result_id='older-run-with-same-blind'), alpha)
    assert lam.propagated_variance==pytest.approx(normalization.fractional_error**2,rel=2e-5)
    assert lam.total_variance==pytest.approx(lam.propagated_variance+.005**2)
    assert 'Infinite-volume extrapolation form' not in lam.unassessed
    assert alf.propagated_variance==pytest.approx(gv.var(alpha.alpha_s_mz.value)/gv.mean(alpha.alpha_s_mz.value)**2,rel=2e-5)
    for flow,name in ((lam,'lambda_flow'),(alf,'alpha_flow')):
        assert all(key in flow.nodes for key in ('mass','volume','joint'))
        assert sum(a for _,a in flow.paths)==pytest.approx(flow.total_variance,rel=2e-5)
        assert flow.to_record()['blind_id']==normalization.gradient_flow.blind_id
        for stage in ('mass','volume'):
            assert flow.allocations()[stage]==pytest.approx(flow.allocations()['bare/7p25'])
        write_variance_flow(flow,tmp_path,name=name,details='Synthetic verification only',show=False)
        assert (tmp_path/f'{name}.pdf').is_file()
        assert (tmp_path/f'{name}.json').is_file()
        assert 'partial error' not in (tmp_path/f'{name}.json').read_text() # no fitted central values


@pytest.mark.parametrize('latent',[False,True])
def test_old_live_fit_residual_recovery_needs_no_model_refit(engine,tmp_path,monkeypatch,latent):
    from betafn import BetaFunction
    from betafn.toolkit_analysis import make_joint_configuration,run_joint_analysis
    from betafn.joint_fit_reporting import joint_quality_row
    bf=BetaFunction(nf=4)
    bf.infinite_volume.model=SimpleNamespace(evaluate=lambda _,p:p['intercept'])
    model=engine.CompactifiedPolynomialModel(degree=5,pole_scale=8.)
    theory=engine.PerturbativeBetaFunction(4).coefficients
    for j,x in enumerate(np.linspace(1,17,10)):
        bare=f'{j+7}p00'
        bf.iv_fits[bare]={kind:{'wilson':{'c':{}}} for kind in ('g2','beta')}
        for t in (3.,4.,5.):
            beta=model.evaluate(np.array([x]),theory,np.array([.04,-.02,.01]))[0]
            beta+=.01/t+.001*np.sin(j+t)
            bf.iv_fits[bare]['g2']['wilson']['c'][str(t)]={'intercept':gv.gvar(x,.0001)}
            bf.iv_fits[bare]['beta']['wilson']['c'][str(t)]={'intercept':gv.gvar(beta,.002)}
    cfg=make_joint_configuration(engine,windows=((3,5),),time_spacing=1.,degrees=(5,),prior_mode='fixed',
        coupling_errors=latent,cutoff_coupling_powers=(0,),operators=('c',),model_averaging=False)
    result=run_joint_analysis(bf,engine,cfg,flow='wilson',operators=('c',),couplings=tuple(bf.iv_fits))
    curve=result.curves[0];member=curve.members[0]
    original=joint_quality_row(member,observable='c')
    old=replace(member,evidence=replace(member.evidence,residual_diagnostics=()))
    # This recovery may only profile latent x at the existing coefficients.
    import betafn._analysis_engine.fitting.joint as joint
    monkeypatch.setattr(joint,'solve_joint',lambda *a,**k:pytest.fail('Unexpected model fit'))
    recovered=joint_quality_row(old,observable='c',result=result,curve=curve)
    for name in ('pointwise_data_chi2','pointwise_augmented_chi2','data_dof','augmented_dof','Q_percent'):
        assert recovered[name]==pytest.approx(original[name],rel=2e-6,abs=1e-9)
