"""Small synthetic checks only: never process the production data or blind."""
from pathlib import Path
from types import SimpleNamespace
import json
import gvar as gv
import numpy as np
import pandas as pd
import pytest

from betafn.lambda_systematics import (build_scan_plan,case_options,prepare_scan_data,
    validate_scan_plan,run_lambda_scan,compare_lambda_scan,filter_t0_support)


@pytest.fixture(scope='module')
def engine():
    from betafn.toolkit_support import load_analysis_engine
    return load_analysis_engine(qcdevol_directory=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))


def test_plan_has_sixty_distinct_cases_and_two_correct_cutoffs():
    plan=build_scan_plan()
    assert len(plan)==60 and len({c['case_id'] for c in plan})==60
    assert {c['window'] for c in plan}=={(lo,hi) for lo in range(2,6) for hi in range(lo+1,7)}
    assert {c['cutoff_coupling_powers'] for c in plan}=={(2,),(1,2)}
    base={'degrees':(9,),'prior_mode':'none','pole_scales':(8.,)}
    options=case_options(base,plan[0])
    assert base['degrees']==(9,)
    assert options['cutoff_time_powers']==(1,)
    assert options['degrees']==(5,) and options['model_averaging'] is False
    for kw in (dict(mass_forms=('quadratic',)),dict(uv_methods=('IR',)),dict(covariance_methods=('RBF',))):
        with pytest.raises(ValueError):build_scan_plan(**kw)


def synthetic_processed(engine,count=12):
    from betafn import BetaFunction
    bf=BetaFunction(nf=4);bf.os=['c'];bf.data={};bf.avg_data={}
    model=engine.CompactifiedPolynomialModel(degree=5,pole_scale=8.)
    theory=engine.PerturbativeBetaFunction(4).coefficients
    volumes=('l24l24l24t48','l32l32l32t64','l40l40l40t80')
    for index,x in enumerate(np.linspace(.9,18.,count)):
        bare=f'{index+7}p00';bf.data[bare]={};bf.avg_data[bare]={}
        for vi,volume in enumerate(volumes):
            inv=(24,32,40)[vi]**-4/2
            g={};b={}
            for t in (2.,3.,4.,5.,6.):
                g[str(t)]=gv.gvar(x+.005*t+2000*inv,.0001)
                beta=model.evaluate(np.array([x+.005*t]),theory,np.array([.5,.4,.3]))[0]
                b[str(t)]=gv.gvar(beta+.01/t+10000*inv,.001)
            bf.data[bare][volume]={'0p00':{}}
            bf.avg_data[bare][volume]={'0p00':{'wilson':{'g2_c':g,'beta_c':b,'flow_times':list(g)}}}
    return bf


def test_preparation_preserves_central_objects_and_primary_ancestry(engine):
    bf=synthetic_processed(engine,count=3)
    # Include one finite-mass ensemble and a pre-existing narrow synthetic row.
    bare=next(iter(bf.data));volume=next(iter(bf.data[bare]))
    original=bf.avg_data[bare][volume]['0p00']['wilson']
    bf.data[bare][volume]={m:{} for m in ('0p001','0p0025','0p005')}
    for mass in bf.data[bare][volume]:
        bf.avg_data[bare][volume][mass]={'wilson':{
            'g2_c':{t:gv.gvar(gv.mean(value)+float(mass.replace('p','.')),.0001)
                    for t,value in original['g2_c'].items()},
            'beta_c':{t:gv.gvar(gv.mean(value)+float(mass.replace('p','.')),.001)
                      for t,value in original['beta_c'].items()},'flow_times':list(original['flow_times'])}}
    central_massless=bf.avg_data[bare][volume]['0p00'];central_stage=bf.infinite_volume
    source=bf.avg_data[bare][volume]['0p001']['wilson']['g2_c']['2.0']
    plan=build_scan_plan(windows=((2.,6.),),degrees=(5,),cutoff_powers=((2,),))
    scan=prepare_scan_data(bf,plan,time_spacing=1.,flow='wilson',operators=('c',),couplings=tuple(bf.data),verbosity=0)
    assert scan is not bf and bf.infinite_volume is central_stage and not bf.iv_fits
    assert bf.avg_data[bare][volume]['0p00'] is central_massless
    assert scan.avg_data[bare][volume]['0p001']['wilson']['g2_c']['2.0'] is source
    assert gv.cov(scan.avg_data[bare][volume]['0p00']['wilson']['g2_c']['2.0'],source)!=0
    assert prepare_scan_data(scan,plan,time_spacing=1.,flow='wilson',operators=('c',),couplings=tuple(bf.data)) is scan


@pytest.mark.parametrize('shared',[False,True])
def test_real_synthetic_case_saves_complete_figures_and_blinded_comparison(engine,tmp_path,monkeypatch,shared):
    from betafn._analysis_engine import lambda_parameter as lp
    from betafn import toolkit_analysis
    blind=lp.PersistentBlind.open_or_create(tmp_path/'synthetic.blind')
    def legacy():
        if shared:pytest.fail('Shared scan fell back to the legacy blind')
        return blind
    monkeypatch.setattr(toolkit_analysis,'native_blind_adapter',legacy)
    bf=synthetic_processed(engine)
    plan=build_scan_plan(windows=((3.,5.),),degrees=(5,),cutoff_powers=((2,),))
    options=dict(prior_mode='none',time_spacing=1.,coupling_errors=False,workers=1)
    validate_scan_plan(engine,plan,options,flow='wilson',operators=('c',))
    prepared=prepare_scan_data(bf,plan,time_spacing=1.,flow='wilson',operators=('c',),couplings=tuple(bf.data),verbosity=0)
    run=run_lambda_scan(prepared,engine,plan,options,tmp_path/'scan',flow='wilson',operators=('c',),
                        couplings=tuple(bf.data),target_g2=(1.,4.,10.),run_label='test',show=False,
                        blind=blind if shared else None)
    assert list(run.statuses.status)==['complete'],run.statuses.to_dict('records')
    case=run.root/plan[0]['case_id']
    marker=json.loads((case/'RUN_COMPLETE.json').read_text())
    for stem in ('compactified_joint_bruno_sommer_quality.pdf','compactified_continuum_parameters_with_priors.pdf',
                 'compactified_cutoff_parameters_with_priors.pdf',
                 'compactified_continuum_beta.pdf','compactified_cutoff_slope_vs_g2.pdf',
                 'compactified_uv_continuation_beta_over_g4.pdf','compactified_lambda_blinded.csv'):
        assert (case/stem).is_file() and stem in marker['artifacts']
    assert list((case/'parameter_convergence').glob('*.pdf'))
    assert list((case/'lambda_error_budget').glob('*_all_sources_01.pdf'))
    assert list((case/'t_3_5').glob('*a2_over_t*.pdf'))
    reference=dict(window=(3.,5.),degree=5,cutoff_powers_tag='2',covariance='bruno_sommer')
    comparison,envelopes=compare_lambda_scan(run,reference,show=False)
    np.testing.assert_allclose(comparison.reference_relative_shift_percent,0)
    assert not envelopes.varied.any()
    assert len(run.results)==2 and run.results.blinded.all()
    assert set(run.results.blind_id)=={blind.identity}
    assert (run.root/'lambda_systematics_comparison_GF.pdf').is_file()
    assert (run.root/'lambda_scan_assessed_uncertainty_blinded.csv').is_file()
    assert (run.root/'shared_preparation'/'t_3_5'/'infinite_volume_beta_t_3.pdf').is_file()


def test_controlled_envelopes_do_not_mix_axes_or_add_them_as_errors(tmp_path):
    rows=[]
    for lo,hi,degree,cutoff,value in ((3,5,6,'1_2',1.),(2,5,6,'1_2',1.02),(3,5,7,'1_2',1.03),
                                    (3,5,6,'2',.99),(2,5,7,'2',1.10)):
        rows.append(dict(operator='c',scheme='GF',lower=lo,upper=hi,degree=degree,cutoff_powers_tag=cutoff,
                         covariance='bruno_sommer',mean=value,sdev=.01,minimum_Q_percent=50.))
    scan=SimpleNamespace(root=tmp_path,results=pd.DataFrame(rows),plan=rows,
                         statuses=pd.DataFrame([dict(status='complete')]*len(rows)))
    _,envelopes=compare_lambda_scan(scan,dict(window=(3,5),degree=6,cutoff_powers_tag='1_2',covariance='bruno_sommer'),show=False)
    actual=dict(zip(envelopes.choice,envelopes.maximum_absolute_shift_percent))
    assert actual['window']==pytest.approx(2.) and actual['degree']==pytest.approx(3.)
    assert actual['cutoff_powers_tag']==pytest.approx(1.) and actual['combined']==pytest.approx(10.)
    assessed=pd.read_csv(tmp_path/'lambda_scan_assessed_uncertainty_blinded.csv').iloc[0]
    assert assessed.scan_systematic_percent==pytest.approx(10.)
    assert assessed.combined_percent==pytest.approx(np.hypot(1.,10.))


def test_all_eb_cases_validate_without_running_and_full_weights_reject_with_priors(engine):
    assert validate_scan_plan(engine,build_scan_plan(),dict(prior_mode='empirical_bayes'),
                              flow='wilson',operators=('p','c','s'))==60
    with pytest.raises(ValueError,match='bruno_sommer'):
        validate_scan_plan(engine,build_scan_plan(covariance_methods=('full',)),
            dict(prior_mode='empirical_bayes'),flow='wilson',operators=('c',))


def test_failed_cases_are_explicit_and_never_marked_complete(engine,tmp_path,monkeypatch):
    monkeypatch.setattr('betafn.systematics_preparation_plots.write_preparation_outputs',lambda *a,**k:None)
    def fail(*args,**kwargs):raise RuntimeError('synthetic optimizer failure')
    monkeypatch.setattr('betafn.toolkit_analysis.run_joint_analysis',fail)
    plan=build_scan_plan(windows=((3.,5.),),degrees=(5,),cutoff_powers=((2,),(1,2)))
    bf=SimpleNamespace(iv_fits={'7p00':{q:{'wilson':{'c':{str(t):{} for t in (3.,4.,5.)}}}
                                     for q in ('g2','beta')}})
    run=run_lambda_scan(bf,engine,plan,dict(prior_mode='none',time_spacing=1.),tmp_path,
                        flow='wilson',operators=('c',),couplings=('7p00',),run_label='failures')
    assert list(run.statuses.status)==['failed','failed']
    assert not list(run.root.rglob('RUN_COMPLETE.json'))
    assert len(list(run.root.rglob('failure.txt')))==2
    assert not json.loads((run.root/'SCAN_FINISHED.json').read_text())['all_cases_complete']


def test_t0_screen_accepts_one_point_from_one_operator_without_extra_criteria():
    plan=build_scan_plan(windows=((2.,3.),(3.,5.),(4.,6.)),degrees=(5,),cutoff_powers=((2,),(1,2)))
    times=np.arange(2.,6.01,.5)
    g={str(t):gv.gvar(4*t+2,.2) for t in times}
    low={str(t):gv.gvar(1.,.01) for t in times}
    beta={str(t):gv.gvar(-1.,.01) for t in times}
    bf=SimpleNamespace(iv_fits={bare:{'g2':{'wilson':{'c':series,'s':series}},
                                    'beta':{'wilson':{'c':beta,'s':beta}}}
                               for bare,series in (('7p00',g),('20p0',low))},
                       infinite_volume=SimpleNamespace(model=SimpleNamespace(evaluate=lambda x,p:p)))
    eligible,audit=filter_t0_support(bf,plan,time_spacing=.5,flow='wilson',operators=('c','s'),
                                     couplings=('7p00','20p0'),minimum_required_g2=15.9)
    assert (audit.required_g2==15.9).all()
    assert {c['window'] for c in eligible}=={(3.,5.),(4.,6.)}
    assert not audit.query('lower==2').accepted.any()
    bf.iv_fits['7p00']['g2']['wilson']['s']=low
    eligible,audit=filter_t0_support(bf,plan,time_spacing=.5,flow='wilson',operators=('c','s'),
                                     couplings=('7p00','20p0'),minimum_required_g2=15.9)
    assert {c['window'] for c in eligible}=={(3.,5.),(4.,6.)}
    assert not audit.query("operator=='s'").operator_reaches_threshold.any()
    bf.iv_fits['7p00']['g2']['wilson']['c']={str(t):gv.gvar(15.9 if t==4.5 else 1.,100.) for t in times}
    eligible,audit=filter_t0_support(bf,plan,time_spacing=.5,flow='wilson',operators=('c','s'),
                                     couplings=('7p00','20p0'),minimum_required_g2=15.9)
    assert {c['window'] for c in eligible}=={(3.,5.),(4.,6.)}
    assert audit.query("lower==3 and operator=='c'").first_reaching_time.iloc[0]==4.5
    bf.iv_fits['7p00']['g2']['wilson']['c']=low
    eligible,audit=filter_t0_support(bf,plan,time_spacing=.5,flow='wilson',operators=('c','s'),
                                     couplings=('7p00','20p0'),minimum_required_g2=15.9)
    assert not eligible and not audit.accepted.any()
    assert len(build_scan_plan(excluded_windows=((2.,3.),)))==54
