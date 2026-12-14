from pathlib import Path
from types import SimpleNamespace
import numpy as np
import gvar as gv
import pytest
from betafn.toolkit_support import load_toolkit, load_rundec
from betafn.toolkit_analysis import make_joint_configuration, run_joint_analysis
from betafn.provisional_scale import parse_clover_history, physical_radius_estimate
from betafn.alpha_s_analysis import provisional_alpha_s

ROOT=Path('/Users/yaman/Downloads/GradientFlowRGToolkit')
QCD=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol')

@pytest.fixture(scope='module')
def toolkit():
    return load_toolkit(ROOT,QCD)


def test_engine_is_local_without_a_reference_checkout():
    engine=load_toolkit('/nonexistent/external-analysis-checkout',QCD)
    assert Path(engine.__file__).resolve().parent==Path(__file__).parent/'_analysis_engine'

@pytest.mark.parametrize('mode',['none','fixed','empirical_bayes'])
def test_valid_configuration(toolkit,mode):
    cfg=make_joint_configuration(toolkit,windows=((5,6),),prior_mode=mode)
    assert cfg.flow_times[0]==5 and cfg.flow_times[-1]==6
    assert len(cfg.model.models)==1
    assert cfg.model.models[0].continuum.empirical_bayes == (mode=='empirical_bayes')

@pytest.mark.parametrize('kw',[
 dict(degrees=(4,5)),dict(covariance='full',prior_mode='empirical_bayes'),
 dict(prior_basis='smooth',prior_mode='empirical_bayes'),dict(time_spacing=0),
])
def test_bad_combinations_reject(toolkit,kw):
    with pytest.raises(ValueError):make_joint_configuration(toolkit,windows=((5,6),),**kw)


def test_new_compactified_options_are_explicit_and_off_by_default(toolkit):
    base=make_joint_configuration(toolkit,windows=((5,6),)).model.models[0].continuum
    assert base.free_basis=='power' and base.prior_start is None
    assert not base.positive_four_loop and base.empirical_bayes_decay
    chebyshev=make_joint_configuration(toolkit,windows=((5,6),),prior_mode='none',
        prior_basis='w',free_basis='chebyshev').model.models[0].continuum
    assert chebyshev.free_basis=='chebyshev'
    positive=make_joint_configuration(toolkit,windows=((5,6),),prior_mode='fixed',
        positive_four_loop=True,empirical_bayes_decay=False).model.models[0].continuum
    assert positive.positive_four_loop and not positive.empirical_bayes_decay
    released=make_joint_configuration(toolkit,windows=((5,6),),prior_mode='fixed',
        matching_loops=2,prior_start=3).model.models[0].continuum
    assert released.matching_loops==2 and released.prior_start==3


def test_cutoff_empirical_bayes_estimates_width_and_propagates_response(toolkit):
    from betafn._analysis_engine.fitting.joint import (
        CutoffPolynomial, JointModel, BoundJointModel, JointProblem, solve_joint)
    from betafn._analysis_engine.fitting.interpolation_fit import InterpolationFitOptions
    from betafn._analysis_engine.fitting.covariance import UncorrelatedFit
    from betafn._analysis_engine.fitting.empirical_bayes import with_prior
    x=np.tile(np.linspace(.8,12.,12),3)
    times=np.repeat((3.,4.,5.),12)
    continuum=toolkit.CompactifiedPolynomialModel(degree=5,pole_scale=8.,
        prior_basis='w',empirical_bayes=True,empirical_bayes_decay=False)
    cutoff=toolkit.CutoffPolynomial(coupling_powers=(1,2),
        prior_widths=(.05,.05),empirical_bayes=True)
    bound=BoundJointModel(JointModel(continuum,cutoff),
        tuple(toolkit.PerturbativeBetaFunction(4).coefficients),15.,('c',))
    truth=np.array([.1,-.1,.03,.1,-.01])
    labels=tuple('c' for _ in x)
    y=np.asarray(bound.evaluate(x,1/times,truth,labels),float)
    y+=1e-4*np.sin(np.arange(len(x)))
    problem=JointProblem(bound,x,times,y,np.eye(len(x))*1e-8,
        InterpolationFitOptions(coupling_errors=False),UncorrelatedFit(),labels)
    solution=solve_joint(problem)
    assert not isinstance(solution,str),solution
    hyper=dict(solution.hyperparameters)
    assert 0<hyper['cutoff_width']<10
    assert hyper['hyperparameter_response_propagated']==1
    assert np.isfinite(solution.response).all()
    fixed=solve_joint(with_prior(problem,prior_width=hyper['prior_width'],
                                 cutoff_width=hyper['cutoff_width']))
    np.testing.assert_allclose(solution.means,fixed.means,rtol=1e-5,atol=1e-7)
    from betafn.compactified_diagnostics import member_diagnostics, fitted_prior_marginals
    member=SimpleNamespace(bound=bound,evidence=solution,
        prediction_covariance=solution.response@problem.covariance@solution.response.T)
    _,_,coordinates,penalty=member_diagnostics(member,'c')
    assert len(coordinates)==bound.parameter_count and np.isfinite(penalty)
    _,prior_sdev=fitted_prior_marginals(member)
    assert np.isfinite(prior_sdev).sum()==bound.parameter_count


def test_cutoff_prior_selection_is_opt_in_and_none_is_flat(toolkit):
    for mode,expected in (('none',False),('fixed',True),('empirical_bayes',True)):
        cfg=make_joint_configuration(toolkit,windows=((3,5),),prior_mode=mode,
            cutoff_coupling_powers=(1,2),cutoff_prior_width=.05)
        artifact=cfg.model.models[0].artifacts
        assert (artifact.prior_widths is not None)==expected
        assert artifact.empirical_bayes==(mode=='empirical_bayes')
    default=make_joint_configuration(toolkit,windows=((3,5),),prior_mode='fixed')
    assert default.model.models[0].artifacts.prior_widths is None

    # A finite-spacing constant can remain flat while the continuum widths
    # are determined by empirical Bayes; no cutoff-width hyperparameter enters.
    flat_cutoff=make_joint_configuration(toolkit,windows=((3,5),),
        prior_mode='empirical_bayes',cutoff_coupling_powers=(0,1,2),
        cutoff_prior_width=None)
    selected=flat_cutoff.model.models[0]
    assert selected.continuum.empirical_bayes
    assert selected.artifacts.powers==((0,1),(1,1),(2,1))
    assert selected.artifacts.prior_widths is None
    assert not selected.artifacts.empirical_bayes


def test_flat_constant_cutoff_with_continuum_empirical_bayes_converges_on_synthetic_data(toolkit):
    from betafn._analysis_engine.fitting.joint import BoundJointModel, JointProblem, solve_joint
    from betafn._analysis_engine.fitting.interpolation_fit import InterpolationFitOptions
    from betafn._analysis_engine.fitting.covariance import UncorrelatedFit
    cfg=make_joint_configuration(toolkit,windows=((3,5),),degrees=(6,),
        prior_mode='empirical_bayes',prior_basis='hybrid',taylor_orders=1,
        cutoff_coupling_powers=(0,1,2),cutoff_prior_width=None)
    model=cfg.model.models[0]
    x=np.tile(np.linspace(.8,12.,12),3)
    times=np.repeat((3.,4.,5.),12)
    labels=tuple('c' for _ in x)
    bound=BoundJointModel(model,tuple(toolkit.PerturbativeBetaFunction(4).coefficients),
                          15.,('c',))
    coefficients=np.zeros(bound.parameter_count)
    coefficients[0]=.01
    coefficients[-3:]=(.005,-.005,.002)
    y=np.asarray(bound.evaluate(x,1/times,coefficients,labels),float)
    y+=1e-4*np.sin(np.arange(len(y)))
    problem=JointProblem(bound,x,times,y,np.eye(len(y))*1e-8,
                         InterpolationFitOptions(coupling_errors=False),
                         UncorrelatedFit(),labels)
    solution=solve_joint(problem)
    assert not isinstance(solution,str),solution
    assert 'cutoff_width' not in dict(solution.hyperparameters)


def test_empirical_bayes_iteration_reuses_current_widths(toolkit,monkeypatch):
    import betafn._analysis_engine.fitting.empirical_bayes as eb
    from betafn._analysis_engine.fitting.joint import BoundJointModel, JointProblem
    from betafn._analysis_engine.fitting.interpolation_fit import InterpolationFitOptions
    from betafn._analysis_engine.fitting.covariance import UncorrelatedFit
    cfg=make_joint_configuration(toolkit,windows=((3,5),),degrees=(6,),
        prior_mode='empirical_bayes',prior_basis='hybrid',taylor_orders=1,
        cutoff_coupling_powers=(0,1,2),cutoff_prior_width=None)
    bound=BoundJointModel(cfg.model.models[0],
        tuple(toolkit.PerturbativeBetaFunction(4).coefficients),15.,('c',))
    x=np.tile(np.linspace(.8,12.,12),3)
    times=np.repeat((3.,4.,5.),12)
    labels=tuple('c' for _ in x)
    coefficients=np.zeros(bound.parameter_count)
    coefficients[0]=.01
    coefficients[-3:]=(.005,-.005,.002)
    y=np.asarray(bound.evaluate(x,1/times,coefficients,labels),float)
    y+=1e-4*np.sin(np.arange(len(y)))
    problem=JointProblem(bound,x,times,y,np.eye(len(y))*1e-8,
                         InterpolationFitOptions(coupling_errors=False),
                         UncorrelatedFit(),labels)
    original=eb.solve_hyperparameters
    starts=[];estimates=[]
    def recorded(state,model):
        starts.append({name:model.value(name) for name in model.hyperparameter_names})
        estimate=original(state,model)
        estimates.append(dict(estimate.values))
        return estimate
    monkeypatch.setattr(eb,'solve_hyperparameters',recorded)
    eb.solve_empirical_bayes(problem,propagate=False)
    assert len(starts)>1
    for start,previous in zip(starts[1:],estimates[:-1]):
        for name in start:
            assert start[name]==pytest.approx(previous[name],rel=1e-12)


@pytest.mark.parametrize('workers',[1,2])
@pytest.mark.parametrize('prior_mode',['none','fixed'])
def test_native_projection_fit_and_covariance(toolkit,monkeypatch,tmp_path,workers,prior_mode):
    from betafn import BetaFunction
    bf=BetaFunction(nf=4)
    theory=toolkit.PerturbativeBetaFunction(4).coefficients
    model=toolkit.CompactifiedPolynomialModel(degree=5,pole_scale=8.)
    coeff=np.array([.04,.02,.01])
    x=np.linspace(.9,16.5,15)
    base=model.evaluate(x,theory,coeff)
    common=gv.gvar(0.,.0001)
    bf.iv_fits={}
    bf.infinite_volume.model=SimpleNamespace(evaluate=lambda x,p:p['intercept'])
    for j,xx in enumerate(x):
        key=f'{j+7}p00';bf.iv_fits[key]={v:{'wilson':{'c':{}}} for v in ('g2','beta')}
        for t in (5.,5.5,6.):
            bf.iv_fits[key]['g2']['wilson']['c'][str(t)]={'intercept':gv.gvar(xx,1e-5)}
            yy=base[j]+(.01+.02*xx/(4*np.pi))/t
            bf.iv_fits[key]['beta']['wilson']['c'][str(t)]={'intercept':gv.gvar(yy,.0001)+common}
    cfg=make_joint_configuration(toolkit,windows=((5,6),),time_spacing=.5,prior_mode=prior_mode,
          cutoff_coupling_powers=(0,1),coupling_errors=False,operators=('c',),workers=workers)
    result=run_joint_analysis(bf,toolkit,cfg,flow='wilson',operators=('c',),couplings=tuple(bf.iv_fits))
    pred=result.curves[0].evaluate(x)
    np.testing.assert_allclose(gv.mean(pred),base,rtol=1e-5 if prior_mode=='none' else .01,atol=1e-6)
    assert np.all(gv.sdev(pred)>0)
    assert np.any(np.abs(gv.evalcov(np.r_[pred,common])[:-1,-1])>0)
    # End-to-end Lambda adapter on synthetic data only; never access the real secret.
    import betafn.blinding as blind
    from betafn.toolkit_analysis import toolkit_lambda_results,write_toolkit_lambda_outputs
    monkeypatch.setattr(blind,'load_lambda_blinding_factor',lambda:1.1)
    functions,outputs=toolkit_lambda_results(result,reference_g2=2.)
    table=write_toolkit_lambda_outputs(outputs,tmp_path,show=False)
    assert table.blinded.all()
    assert (tmp_path/'compactified_lambda_c_blinded.json').exists()
    from betafn.compactified_diagnostics import write_parameter_diagnostics
    diagnostic=write_parameter_diagnostics(result,tmp_path/'parameters',show=False)
    assert diagnostic.prior_mode.iloc[0]==prior_mode
    assert np.isfinite(diagnostic.augmented_loss).all()
    from betafn.compactified_diagnostics import write_parameter_convergence, fitted_prior_marginals
    member=result.curves[0].members[0]
    trace=np.asarray(member.evidence.parameter_trace)
    assert trace.ndim==2 and trace.shape[1]==len(member.evidence.means)
    np.testing.assert_allclose(trace[-1],member.evidence.means,rtol=1e-10,atol=1e-12)
    prior_mean,prior_sd=fitted_prior_marginals(member)
    assert np.isfinite(prior_sd).sum()==(model.parameter_count if prior_mode=='fixed' else 0)
    if workers==1:
        iterations=write_parameter_convergence(result,tmp_path/'trace',show=False)
        assert not iterations.empty


def test_exact_one_loop_assets_preflight(toolkit, tmp_path, monkeypatch):
    from betafn.toolkit_analysis import check_exact_one_loop_assets
    import hashlib, json
    fake_toolkit = SimpleNamespace(__file__=str(tmp_path/'betafn._analysis_engine/__init__.py'))
    with pytest.raises(FileNotFoundError, match='one_loop_all_t_fast_table.npz'):
        check_exact_one_loop_assets(fake_toolkit)
    data = tmp_path/'betafn._analysis_engine/theory/lattice_pt/one_loop/data'
    data.mkdir(parents=True)
    artifact = data/'one_loop_all_t_lw_hisq.json'
    artifact.write_text(json.dumps({'ready_for_fit':True}))
    table = data/'one_loop_all_t_fast_table.npz'
    np.savez(table,meta=json.dumps({'artifact_sha256':'invalid'}))
    with pytest.raises(ValueError, match='different artifact'):
        check_exact_one_loop_assets(fake_toolkit)
    np.savez(table,meta=json.dumps({'artifact_sha256':hashlib.sha256(artifact.read_bytes()).hexdigest()}))
    check_exact_one_loop_assets(fake_toolkit)


def test_exact_one_loop_cutoff_is_checked_and_fitted(toolkit, monkeypatch, tmp_path):
    from betafn import BetaFunction
    from betafn.base.catalog import ProcessConfig
    from betafn._analysis_engine.fitting.joint import BoundJointModel
    import betafn.toolkit_analysis as adapter
    import betafn._analysis_engine.fitting.cutoff_compactified as cutoff_module
    # The reference numerical artifact is not shipped in this checkout. Test
    # the adapter and shared-curve fit with a known synthetic time dependence.
    monkeypatch.setattr(adapter, 'check_exact_one_loop_assets', lambda _gf: None)
    monkeypatch.setattr(cutoff_module, '_one_loop_delta',
                        lambda: lambda t, op, nf: 0.002 * {'p':1, 'c':2, 's':3}[op] / np.asarray(t))
    bf=BetaFunction(nf=4)
    bf._process_config=ProcessConfig(correction='tln',combine={'s':{'p':5/3,'s':-2/3}})
    bf.os=['p','c','s']
    bf.infinite_volume.model=SimpleNamespace(evaluate=lambda _,p:p['intercept'])
    operators=('p','c','s');times=(3.,3.5,4.);couplings=np.linspace(1.2,9.,7)
    volume='l24l24l24t48'
    continuum=toolkit.CompactifiedPolynomialModel(degree=5,pole_scale=8.)
    cutoff=toolkit.CutoffCompactified(degree=2,level='beta',strong_power=1,
                                     one_loop=toolkit.OneLoopArtifact(4))
    theory=toolkit.PerturbativeBetaFunction(4).coefficients
    bound=BoundJointModel(toolkit.JointModel(continuum,cutoff),theory,11.,operators)
    truth=np.r_[.03,-.01,.004,.02,-.005,-.015,.003,.01,.006]
    bf.data={};bf.avg_data={};bf.iv_fits={}
    for index,x in enumerate(couplings):
        coupling=f'{index+7}p00'
        bf.data[coupling]={volume:{'0p00':{'wilson':{}}}}
        processed={f'{quantity}_{op}':{} for quantity in ('g2','beta') for op in operators}
        bf.avg_data[coupling]={volume:{'0p00':{'wilson':processed}}}
        bf.iv_fits[coupling]={quantity:{'wilson':{op:{} for op in operators}}
                              for quantity in ('g2','beta')}
        for op in operators:
            for time in times:
                beta=float(bound.evaluate(np.array([x]),np.array([1/time]),truth,op)[0])
                bf.iv_fits[coupling]['g2']['wilson'][op][str(time)]={'intercept':gv.gvar(x,.0001)}
                bf.iv_fits[coupling]['beta']['wilson'][op][str(time)]={'intercept':gv.gvar(beta,.0003)}
                processed[f'g2_{op}'][str(time)]=gv.gvar(x,.0001)
                processed[f'beta_{op}'][str(time)]=gv.gvar(beta,.0003)
    with pytest.raises(ValueError,match='common_continuum=True'):
        make_joint_configuration(toolkit,windows=((3.,4.),),exact_one_loop_cutoff=True)
    config=make_joint_configuration(toolkit,windows=((3.,4.),),degrees=(5,),pole_scales=(8.,),
        prior_mode='none',exact_one_loop_cutoff=True,one_loop_cutoff_degree=2,
        common_continuum=True,time_spacing=.5,coupling_errors=False,
        operators=operators,maximum_covariance_points=500)
    result=run_joint_analysis(bf,toolkit,config,flow='wilson',operators=operators,
                              couplings=tuple(bf.iv_fits))
    assert len(result.curves)==1 and result.curves[0].observable=='common'
    assert result.curves[0].members[0].bound.model.artifacts.one_loop.nf==4
    assert np.isfinite(gv.mean(result.curves[0].evaluate(np.array([4.])))).all()
    from betafn.nf4_notebook_plots import compactified_cutoff_slope_outputs
    compactified_cutoff_slope_outputs(result,tmp_path,bf,details='synthetic',show=False)
    assert (tmp_path/'compactified_cutoff_slope_vs_g2.pdf').is_file()
    bf._process_config=ProcessConfig(correction='finite-volume',combine={'s':{'p':5/3,'s':-2/3}})
    with pytest.raises(ValueError,match='tree-level-normalized'):
        run_joint_analysis(bf,toolkit,config,flow='wilson',operators=operators,
                           couplings=tuple(bf.iv_fits))


def test_raw_parser_and_duplicate_guard():
    text='nx 24\nny 24\nnz 24\nnt 48\n'+'\n'.join(f'GFLOW: {i/10} 0.1 0.2 3 3 3 3 0' for i in range(8))
    t,e,g=parse_clover_history(text+'\nGFLOW: 0.70000000000001 0.1 0.2 3 3 3 3 0')
    assert len(t)==8 and g==(24,24,24,48)
    np.testing.assert_allclose(e,.3)
    with pytest.raises(ValueError):parse_clover_history(text+'\nGFLOW: 0.7 0.5 0.2 3 3 3 3 0')
    quda=text.replace('GFLOW:', 'performWFlowQuda:')+'\nperformWFlowQuda: flow t, Energy_t, Energy_s\n'
    np.testing.assert_array_equal(parse_clover_history(quda)[1],e)


@pytest.mark.parametrize('prefix', ['GFLOW:', 'performWFlowQuda:'])
def test_raw_parser_retains_nul_prefixed_measurements(prefix):
    text = 'nx 96\nny 96\nnz 96\nnt 192\n' + '\n'.join(
        f'{prefix} {i*.025:.15f} 0.1 0.2 3 3 3 3 0' for i in range(9))
    expected = parse_clover_history(text)
    padded = text.replace(f'{prefix} 0.125', '\x00'*40 + f'{prefix} 0.125')
    actual = parse_clover_history(padded)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2] == expected[2]
    # Padding inside a value is corruption, not something to erase/repair.
    with pytest.raises(ValueError):
        parse_clover_history(text.replace('0.1 0.2', '0.1\x00 0.2', 1))


def test_raw_archive_common_support_and_scale_roots(toolkit,tmp_path):
    from zipfile import ZipFile
    from betafn.provisional_scale import extract_physical_scales
    archive=tmp_path/'raw.zip';rng=np.random.default_rng(17)
    name='l3248f211b580m002426m06730m8447'
    energies=.2*(1+rng.normal(0,.01,24))
    with ZipFile(archive,'w') as z:
        for i,e in enumerate(energies):
            t=np.arange(41+(i%2))*.05
            prefix='GFLOW:' if i%2 else 'performWFlowQuda:'
            text='nx 32\nny 32\nnz 32\nnt 48\n'+'\n'.join(
                f'{prefix} {u:.8f} {e/2:.12f} {e/2:.12f} 0 0 0 0 0' for u in t)
            if i == 0:
                text = text.replace(f'{prefix} 1.20000000', '\x00'*40 + f'{prefix} 1.20000000')
            z.writestr(f'flow_data/{name}/a/wil20/wflow_dt0.05.lat.{10*i}',text)
    scales=extract_physical_scales(archive,toolkit,variant='wil20',maximum_lag=2)
    result=scales[name]
    assert result.statistics.configuration_count==24
    assert float(gv.mean(result.estimates[0].t0_over_a2))==pytest.approx(np.sqrt(.3/energies.mean()),rel=1e-8)
    assert gv.cov(result.estimates[0].t0_over_a2,result.estimates[0].w0_over_a)>0


def test_physical_scale_proxy_preserves_calibration():
    w=gv.gvar(.17,.001)
    scales={'coarse':SimpleNamespace(estimates=(SimpleNamespace(t0_over_a2=gv.gvar(2.,.01),w0_over_a=gv.gvar(1.5,.01)),)),
            'fine':SimpleNamespace(estimates=(SimpleNamespace(t0_over_a2=gv.gvar(8.,.01),w0_over_a=gv.gvar(3.,.01)),))}
    result=physical_radius_estimate(scales,w)
    assert result['ensembles']==('fine',)
    assert not result['chiral_correction_applied']
    assert gv.evalcov([w,result['radius_fm']])[0,1]>0


def test_rundec_alpha_and_source_covariance():
    rd=load_rundec(QCD.parent)
    lam,radius=gv.gvar([.7,.42],[[.0001,.00002],[.00002,.000025]])
    mass=gv.gvar(4.195,.014)
    proxy=dict(radius_fm=radius,scale_convention='physical_2p1p1_t0_proxy',method='finest')
    actual=provisional_alpha_s(lam,proxy,bottom_mass_gev=mass,normalization_blinded=True)
    assert .10 < gv.mean(actual['alpha_s_mz']) < .14
    # Independent RG reverse-evolution closure for the central result.
    runner=rd.CRunDec()
    a4=runner.AlphasLam(.1973269804*.7/.42,4.195,4,5)
    a5=runner.DecAsUpMS(a4,4.195,4.195,4,5)
    back=runner.AlphasExact(float(gv.mean(actual['alpha_s_mz'])),91.1876,4.195,5,5)
    assert back==pytest.approx(a5,rel=2e-7)
    assert actual['provisional'] and actual['blinded'] and actual['running_backend']=='RunDec'
    # A common multiplicative input fluctuation cancels exactly in Lambda/radius.
    common=gv.gvar(1.,.03)
    cancel=provisional_alpha_s(.7*common,dict(proxy,radius_fm=.42*common),
                              bottom_mass_gev=4.195,normalization_blinded=True)
    assert gv.sdev(cancel['alpha_s_mz'])<1e-9
    with pytest.raises(ValueError):provisional_alpha_s(lam,proxy,bottom_mass_gev=mass)
