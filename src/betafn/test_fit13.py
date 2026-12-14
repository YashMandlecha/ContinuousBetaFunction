"""Fit13 recovers independent-time models and preserves source covariance."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import gvar as gv
import pytest
from betafn import BetaFunction
from betafn.toolkit_support import load_toolkit
from betafn.nf0_theory import zero_coefficients
from betafn.fit13 import run_interpolations,run_continuum,fit_continuum_point


@pytest.fixture(scope='module')
def toolkit():
    return load_toolkit(Path('/Users/yaman/Downloads/GradientFlowRGToolkit'),Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))


def example(toolkit,mode='none',coupling_errors=False,workers=1):
    from betafn._analysis_engine.fitting.compactified import CompactifiedPolynomialModel
    bf=BetaFunction(nf=0)
    bf.infinite_volume.model=SimpleNamespace(evaluate=lambda x,p:p)
    times=(2.,3.,4.);x=np.linspace(1.,25.,12);couplings=tuple(f'{k}p00' for k in range(10,22))
    truth=CompactifiedPolynomialModel(degree=5,pole_scale=8.,matching_loops=3,strong_power=1)
    theory=tuple(zero_coefficients());base=np.array([.1,-.15,.2]);slope=np.array([.02,.01,-.03])
    common=gv.gvar(0.,.0005)
    for i,coupling in enumerate(couplings):
        bf.iv_fits[coupling]={'g2':{'Zflow':{'s':{}}},'beta':{'Zflow':{'s':{}}}}
        for t in times:
            bf.iv_fits[coupling]['g2']['Zflow']['s'][str(t)]=gv.gvar(x[i],.0001)
            central=truth.evaluate(np.array([x[i]]),theory,base+slope/t)[0]
            bf.iv_fits[coupling]['beta']['Zflow']['s'][str(t)]=gv.gvar(central,.002)+common
    options=dict(degrees=(5,),pole_scales=(8.,),matching_loops=3,strong_power=1,
        prior_mode=mode,prior_basis='hybrid',taylor_orders=1,prior_width=.5,
        prior_decay=1.,taylor_width=.01,taylor_decay=.5,coupling_errors=coupling_errors,
        workers=workers,time_spacing=1.,covariance='bruno_sommer',model_averaging=False,
        common_continuum=False)
    return bf,options,couplings,truth,base,slope


def test_flat_fits_recover_separate_coefficients_and_cross_time_covariance(toolkit):
    bf,options,couplings,truth,base,slope=example(toolkit)
    result=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    for record in result.records:
        np.testing.assert_allclose(gv.mean(record['parameters']),base+slope/record['key'][2],atol=2e-8)
    a,b=result.records[:2]
    source=bf.iv_fits[couplings[0]]['beta']['Zflow']['s']['2.0']
    assert np.max(abs(gv.evalcov([*a['parameters'],*b['parameters']])[:3,3:]))>0
    assert np.max(abs(gv.evalcov([*a['parameters'],source])[:3,-1]))>0
    assert all(r['quality'].normalized_statistic<1e-8 for r in result.records)
    # Aliases/model are usable by the unchanged native interpolation API.
    grid,values,datum=bf.interpolation_curve('Zflow','s','2')
    np.testing.assert_allclose(gv.mean(values),truth.evaluate(grid,result.theory,base+slope/2),atol=1e-8)


def test_fixed_hybrid_prior_matches_analytic_gaussian_fit(toolkit):
    bf,options,couplings,_,_,_=example(toolkit,'fixed')
    result=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    r=result.records[0];x=gv.mean(r['input'].x);y=gv.mean(r['input'].y);sigma=gv.sdev(r['input'].y)
    model=result.model;k=model.parameter_count;baseline=model.evaluate(x,result.theory,np.zeros(k))
    design=np.column_stack([model.evaluate(x,result.theory,np.eye(k)[i])-baseline for i in range(k)])
    root,target=model.gaussian_prior(result.theory)
    h=(design/sigma[:,None]).T@(design/sigma[:,None])+root.T@root
    expected=np.linalg.solve(h,design.T@((y-baseline)/sigma**2)+root.T@target)
    np.testing.assert_allclose(gv.mean(r['parameters']),expected,rtol=1e-6,atol=1e-8)
    inverse=np.linalg.inv(h)
    response=inverse@(design.T/sigma**2)
    expected_cov=response@gv.evalcov(r['input'].y)@response.T+inverse@root.T@root@inverse.T
    np.testing.assert_allclose(gv.evalcov(r['parameters']),expected_cov,rtol=2e-5,atol=1e-10)


def test_latent_couplings_and_parallel_numeric_workers(toolkit):
    bf,options,couplings,_,base,slope=example(toolkit,coupling_errors=True,workers=2)
    result=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    for r in result.records:np.testing.assert_allclose(gv.mean(r['parameters']),base+slope/r['key'][2],atol=2e-6)
    options['workers']=1
    serial=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    for a,b in zip(result.records,serial.records):
        np.testing.assert_allclose(gv.evalcov(a['parameters']),gv.evalcov(b['parameters']),rtol=1e-9)


def test_sequential_continuum_recovers_intercept_and_preserves_ancestry(toolkit):
    bf,options,couplings,truth,base,_=example(toolkit)
    result=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    continuum=run_continuum(result,windows=((2.,4.),),g2_grid=(1.5,20.,.5),flows=('Zflow',),operators=('s',),diagonal_comparison=False)
    r=continuum['Zflow'][((2.,4.),'correlated')];x=r.model_variance_by_choice['s']['g2']
    np.testing.assert_allclose(gv.mean(r.averages['s'].prediction),truth.evaluate(x,result.theory,base),atol=2e-6)
    assert np.any(np.isclose(x,8*np.pi**2/5,atol=1e-12,rtol=0))
    assert np.max(abs(gv.evalcov(r.averages['s'].prediction)-np.diag(gv.sdev(r.averages['s'].prediction)**2)))>0


def test_failed_eb_fit_is_not_published(toolkit,monkeypatch):
    import betafn._analysis_engine.fitting.empirical_bayes as eb
    from betafn._analysis_engine.fitting.polynomial import FitError
    calls=[]
    def fail(problem):calls.append(problem);raise FitError('empirical-Bayes hyperparameters did not settle')
    monkeypatch.setattr(eb,'solve_empirical_bayes',fail)
    bf,options,couplings,_,_,_=example(toolkit,'empirical_bayes')
    bf.ntrp_fits['old']={}
    with pytest.raises(RuntimeError,match='did not settle'):
        run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    assert calls and not bf.ntrp_fits


def test_time_polynomial_and_full_covariance_response(toolkit):
    times=np.arange(2.,4.01,.2);design=np.column_stack((np.ones(len(times)),4/times,(4/times)**2))
    truth=np.array([-1.,.1,-.01]);c=np.eye(len(times))*.002**2+np.ones((len(times),len(times)))*.001**2
    values=gv.gvar(design@truth,c)
    for weighting in ('bruno_sommer','full'):
        p,q=fit_continuum_point(values,times,time_powers=(1,2),weighting=weighting)
        np.testing.assert_allclose(gv.mean(p),truth,atol=1e-10)
        assert q.p_value>.99 and np.all(gv.sdev(p)>0)


def test_fixed_function_prior_is_supported(toolkit):
    bf,options,couplings,*_=example(toolkit,'fixed')
    options.update(prior_basis='smooth',taylor_orders=1)
    result=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    assert result.model.prior_basis=='smooth'
    assert all(np.isfinite(gv.sdev(r['parameters'])).all() for r in result.records)


def test_real_empirical_bayes_propagates_hyperparameter_response(toolkit):
    bf,options,couplings,*_=example(toolkit,'empirical_bayes')
    options.update(prior_basis='w',taylor_orders=0)
    result=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    for r in result.records:
        report=dict(r['hyperparameters'])
        assert report['hyperparameter_response_propagated']==1.
        assert report['prior_width']>0 and report['prior_decay']>0


@pytest.mark.parametrize('loops', (0, 1))
def test_low_matching_releases_only_requested_coefficients(toolkit, loops):
    from dataclasses import asdict
    from betafn.fit13_low_matching import Fit13LowMatchingModel
    from betafn.fit13 import configuration
    bf,options,couplings,*_=example(toolkit)
    options.update(degrees=(3,),matching_loops=loops)
    model,_,times=configuration(toolkit,options,((2.,4.),),('Zflow',),('s',))
    assert isinstance(model,Fit13LowMatchingModel)
    assert model.parameter_count==4-loops
    theory=tuple(zero_coefficients())
    assert len(model.fixed_coefficients(theory))==loops
    # Deliberately deviate from known PT coefficients wherever they are free.
    full=np.array([.085,.18,-.04,.12])
    if loops:full[0]=theory[0]
    parameters=full[loops:]
    assert type(model)(**asdict(model))==model
    for coupling in couplings:
        for t in times:
            x=gv.mean(bf.iv_fits[coupling]['g2']['Zflow']['s'][str(t)])
            y=model.evaluate(np.array([x]),theory,parameters)[0]
            bf.iv_fits[coupling]['beta']['Zflow']['s'][str(t)]=gv.gvar(y,.002)
    result=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    for record in result.records:
        np.testing.assert_allclose(gv.mean(record['parameters']),parameters,atol=2e-8)
    # Existing cancellation-free remainder assumes two-loop matching: reject
    # accidental use; the native Lambda stage supplies a separate UV completion.
    with pytest.raises(ValueError,match='separate'):
        model.remainder(np.array([0.]),theory,parameters)
    with pytest.raises(ValueError,match='separate'):
        model.gradient(np.array([0.]),remainder=True)


@pytest.mark.parametrize('loops', (2, 3))
def test_two_three_matching_keep_original_toolkit_model(toolkit, loops):
    from dataclasses import asdict
    from betafn.fit13 import configuration
    from betafn.toolkit_analysis import make_joint_configuration
    from betafn._analysis_engine.fitting.compactified import CompactifiedPolynomialModel
    _,options,*_=example(toolkit,'fixed')
    options['matching_loops']=loops
    model,fit,times=configuration(toolkit,options,((2.,4.),),('Zflow',),('s',))
    baseline=make_joint_configuration(toolkit,windows=((2.,4.),),flow='Zflow',operators=('s',),
                                      **dict(options,weighting='equal',time_coordinate='time'))
    old=baseline.model.models[0].continuum
    assert type(model) is CompactifiedPolynomialModel
    assert asdict(model)==asdict(old) and fit==baseline.fit and times==baseline.flow_times
    x=np.linspace(.1,25,20);theory=tuple(zero_coefficients())
    parameters=np.linspace(.02,.05,model.parameter_count)
    np.testing.assert_array_equal(model.evaluate(x,theory,parameters),old.evaluate(x,theory,parameters))
    for a,b in zip(model.gaussian_prior(theory),old.gaussian_prior(theory)):
        np.testing.assert_array_equal(a,b)


def test_low_matching_parallel_latent_couplings_and_fixed_prior(toolkit):
    bf,options,couplings,*_=example(toolkit,'fixed',coupling_errors=True,workers=2)
    options.update(degrees=(3,),matching_loops=1)
    parallel=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    options['workers']=1
    serial=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    for a,b in zip(parallel.records,serial.records):
        np.testing.assert_allclose(gv.mean(a['parameters']),gv.mean(b['parameters']),rtol=1e-10)
        np.testing.assert_allclose(gv.evalcov(a['parameters']),gv.evalcov(b['parameters']),rtol=1e-10)


@pytest.mark.parametrize('loops', (0, 1))
def test_low_matching_empirical_bayes_and_joint_route_guard(toolkit, loops):
    from betafn.toolkit_analysis import make_joint_configuration
    bf,options,couplings,*_=example(toolkit,'empirical_bayes')
    options.update(degrees=(3,),matching_loops=loops,prior_basis='w',taylor_orders=0)
    result=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    assert all(dict(r['hyperparameters'])['hyperparameter_response_propagated']==1. for r in result.records)
    # The external toolkit's joint Lambda model still rejects these new modes.
    with pytest.raises(ValueError,match='matching_loops'):
        make_joint_configuration(toolkit,windows=((2.,4.),),flow='Zflow',operators=('s',),**options)


def test_available_time_selection_reaches_t0_without_extrapolation(toolkit,tmp_path,monkeypatch):
    # Regression: the shortest-time interpolation stops below t0, while
    # four later measured times still support it. Three points are required
    # for a linear continuum with a positive residual degree of freedom.
    bf,options,couplings,truth,base,slope=example(toolkit)
    options['time_spacing']=.5
    bf.iv_fits.clear()
    times=(2.,2.5,3.,3.5,4.)
    high=(15.,19.,22.,25.,28.)
    theory=tuple(zero_coefficients())
    for i,coupling in enumerate(couplings):
        bf.iv_fits[coupling]={'g2':{'Zflow':{'s':{}}},'beta':{'Zflow':{'s':{}}}}
        for t,upper in zip(times,high):
            x=np.linspace(1.,upper,len(couplings))[i]
            bf.iv_fits[coupling]['g2']['Zflow']['s'][str(t)]=gv.gvar(x,.0001)
            y=truth.evaluate(np.array([x]),theory,base+slope/t)[0]
            bf.iv_fits[coupling]['beta']['Zflow']['s'][str(t)]=gv.gvar(y,.002)
    interpolation=run_interpolations(bf,toolkit,options,((2.,4.),),flows=('Zflow',),operators=('s',),couplings=couplings)
    curve=interpolation.curves[0];evaluate=curve.evaluate
    bounds={r['key'][2]:r['input'].bounds() for r in interpolation.records}
    def checked(x,*,inverse_time,observable=None):
        low,upper=bounds[round(1/inverse_time,10)]
        assert np.min(x)>=low and np.max(x)<=upper
        return evaluate(x,inverse_time=inverse_time,observable=observable)
    curve.evaluate=checked
    args=dict(windows=((2.,4.),),g2_grid=(1.5,20.5,1.),flows=('Zflow',),operators=('s',),diagonal_comparison=False)
    available=run_continuum(interpolation,**args)['Zflow'][((2.,4.),'correlated')]
    x=available.model_variance_by_choice['s']['g2']
    reference=8*np.pi**2/5;idx=np.flatnonzero(x==reference).item()
    assert available.panels['s'].point_times[idx]==(2.5,3.,3.5,4.)
    assert len(available.panels['s'].point_data[idx])==4
    np.testing.assert_allclose(gv.mean(available.averages['s'].prediction[idx]),truth.evaluate(np.array([reference]),theory,base)[0],atol=2e-6)
    assert all(row['n_times']>=3 for row in available.quality_rows)
    strict=run_continuum(interpolation,domain_policy='common_times',**args)['Zflow'][((2.,4.),'correlated')]
    assert max(strict.model_variance_by_choice['s']['g2'])<=15.
    assert not any(np.isclose(row['g2'],reference) and row['used'] for row in strict.support_rows)
    # Plotting must use the ragged time/data sets too, not all five times.
    import matplotlib.pyplot as plt
    from betafn.fit13_plots import continuum_outputs
    monkeypatch.setattr(plt,'show',lambda:None)
    continuum_outputs({'Zflow':{((2.,4.),'correlated'):available}},tmp_path,
                      bf.perturbative_beta_function,target_g2=(reference,))
    import pandas as pd
    saved=pd.read_csv(tmp_path/'Zflow/t_2_4/correlated/fit13_continuum_support.csv')
    assert saved.loc[np.isclose(saved.g2,reference),'n_supported_times'].item()==4
    assert (tmp_path/'Zflow/t_2_4/correlated/fit13_continuum_a2_over_t_beta.png').exists()
