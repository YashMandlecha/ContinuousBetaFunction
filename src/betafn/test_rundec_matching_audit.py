"""Independent RG/threshold checks of the Lambda-to-alpha uncertainty path."""
from dataclasses import replace
import numpy as np
import gvar as gv
import pytest


@pytest.fixture(autouse=True)
def engine():
    from betafn.toolkit_support import load_analysis_engine,load_rundec
    load_analysis_engine()
    load_rundec('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages')


def inputs():
    from betafn._analysis_engine.strong_coupling import StrongCouplingInputs,SmearingRadius
    from betafn._analysis_engine.lambda_parameter import BlindedValue
    # Explicit synthetic normalization, not a production unblinding operation.
    f=gv.gvar_factory();radius=.5;lam=.4
    return StrongCouplingInputs(BlindedValue(f(lam*radius/.1973269804,.01),'MSbar','synthetic','sqrt(8t0)'),
        SmearingRadius(f(radius,.002),'sqrt(8*t0)'),'sqrt(8*t0)',f(4.195,.014),
        provenance=('Synthetic joint inputs; normalization/radius/mb independent.',))


@pytest.mark.parametrize('nf',(4,5))
@pytest.mark.parametrize('order',(1,2,4,5))
def test_canonical_integral_obeys_native_rundec_rg_and_inverse(nf,order):
    import rundec
    from betafn.full_strong_coupling import RunDecStrongCouplingCalculation
    c=RunDecStrongCouplingCalculation(loops=order)
    low=c.alpha_from_lambda(.3,4.195,nf);high=c.alpha_from_lambda(.3,20.,nf)
    assert rundec.CRunDec().AlphasExact(high,20.,4.195,nf,order)==pytest.approx(low,abs=2e-9)
    assert c.lambda_from_alpha(low,4.195,nf)==pytest.approx(.3,rel=2e-11)
    if order==1:
        analytic=4*np.pi/((11-2*nf/3)*np.log((4.195/.3)**2))
        assert low==pytest.approx(analytic,rel=1e-12)


def test_asymptotic_legacy_center_and_independent_matching_scale():
    import rundec
    from betafn.full_strong_coupling import RunDecStrongCouplingCalculation
    inp=inputs();rd=rundec.CRunDec();c=RunDecStrongCouplingCalculation(lambda_conversion='asymptotic')
    a4=rd.AlphasLam(.4,4.195,4,5)
    expected=rd.AlphasExact(rd.DecAsUpSI(a4,4.195,4.195,4,5),4.195,91.1876,5,5)
    assert gv.mean(c.run(inp).alpha_s_mz.value)==pytest.approx(expected,abs=1e-12)
    c=replace(c,bottom_scale_ratio=.5)
    a4low=rd.AlphasExact(a4,4.195,4.195*.5,4,5)
    expected=rd.AlphasExact(rd.DecAsUpSI(a4low,4.195,4.195*.5,4,5),4.195*.5,91.1876,5,5)
    actual=gv.mean(c.run(inp).alpha_s_mz.value)
    assert actual==pytest.approx(expected,abs=1e-12)
    # Regression: changing the conversion point along with the threshold
    # contaminates the scale variation with the low-scale 1/log expansion.
    coupled=rd.AlphasLam(.4,4.195*.5,4,5)
    old=rd.AlphasExact(rd.DecAsUpSI(coupled,4.195,4.195*.5,4,5),4.195*.5,91.1876,5,5)
    assert abs(actual-old)>1e-6


def test_native_si_mass_and_loop_conventions():
    import rundec
    rd=rundec.CRunDec();a=.22;m=4.195
    # At mu=m_b(m_b), MS and SI masses coincide. The two-loop threshold
    # inverse contains -11/72*(alpha/pi)^2 and starts at nloops=3.
    assert rd.DecAsUpSI(a,m,m,4,3)==pytest.approx(a*(1-11/72*(a/np.pi)**2),rel=1e-13)
    for order in (1,2,3,4,5):
        assert rd.DecAsUpSI(a,m,m,4,order)==pytest.approx(rd.DecAsUpMS(a,m,m,4,order),abs=1e-14)


def test_perturbative_envelope_counts_scenarios_once_and_preserves_representation_check():
    from betafn.full_strong_coupling import RunDecStrongCouplingCalculation
    result=RunDecStrongCouplingCalculation().run(inputs())
    record=result.error_budget(perturbative_checks=True).to_record()
    d=record['perturbative_diagnostics']
    assert set(d['one_step_order_shifts'])=={'four-flavor Lambda conversion','four-flavor running',
                                            'bottom matching','five-flavor running'}
    assert d['one_step_order_shifts']['four-flavor running']==0.
    assert max(abs(row['shift']) for row in d['conversion_scale_checks'])<1e-8
    assert not any('lambda_conversion_scale' in row['name'] for row in d['scenarios'])
    assert d['lambda_representation_check']['alternative']=='asymptotic'
    estimates=record['systematic_estimates']
    assert len(estimates)==1 and estimates[0]['name']=='QCD conversion, running and matching'
    assert estimates[0]['magnitude']==pytest.approx(max(
        abs(d['route_difference_mean']),*(abs(row['shift']) for row in d['scenarios'])))


def test_asymptotic_inverse_and_jacobian_close_at_lower_order():
    from betafn.full_strong_coupling import RunDecStrongCouplingCalculation
    c=RunDecStrongCouplingCalculation(loops=4,lambda_conversion='asymptotic')
    for nf in (4,5):
        a=c.alpha_from_lambda(.3,4.195,nf)
        assert c.lambda_from_alpha(a,4.195,nf)==pytest.approx(.3,rel=1e-11)
    # Includes inverse Lambda5 and its mb derivative, not just the MZ endpoint.
    r=c.run(inputs())
    assert np.isfinite(r.propagation_jacobian).all()


def test_mean_only_scenarios_do_not_repeat_error_propagation(monkeypatch):
    from betafn.full_strong_coupling import RunDecStrongCouplingCalculation
    def forbidden(*args,**kwargs):
        raise AssertionError('Central diagnostic shifts do not need a new covariance propagation')
    monkeypatch.setattr(RunDecStrongCouplingCalculation,'run',forbidden)
    d=RunDecStrongCouplingCalculation().sensitivities(inputs())
    assert d['lambda_representation_check']['included_in_envelope']
    assert all(np.isfinite(s['shift']) for s in d['scenarios'])


def test_saved_joint_audit_retains_covariance_and_does_not_replace_production(tmp_path):
    import json
    from betafn.full_strong_coupling import RunDecStrongCouplingCalculation
    from betafn._analysis_engine.strong_coupling import InputCovarianceComponent
    from betafn.run_records import atomic
    from betafn.running_matching_audit import audit_saved_running
    original=tmp_path/'production';out=tmp_path/'audit'
    inp=inputs();inp.save(original/'joint-inputs-blinded.json')
    prediction=RunDecStrongCouplingCalculation(lambda_conversion='asymptotic').run(inp)
    component=InputCovarianceComponent('synthetic complete source','statistical',inp.to_record()['covariance'])
    budget=prediction.error_budget(components=(component,)).to_record()
    budget['source_covariances']=[dict(name=component.name,category=component.category,covariance=component.covariance)]
    budget['physical_input_limitations']=['Synthetic metadata must survive the audit.']
    atomic(original/'error-budget-blinded.json',budget)
    atomic(original/'alpha-s-blinded.json',prediction.to_record())
    scale=tmp_path/'scale.json'
    atomic(scale,dict(central=dict(smearing_radius_fm=dict(mean=[.5])),
                     scale_variations=[dict(xi=1.5,result=dict(smearing_radius_fm=dict(mean=[.501]))) ]))
    before={p.name:p.read_bytes() for p in original.iterdir()}
    r=audit_saved_running(original,scale,out)
    assert not r['upstream_statistics_recomputed'] and not r['physical_fit_recomputed']
    assert {p.name:p.read_bytes() for p in original.iterdir()}==before
    for method in ('asymptotic','canonical'):
        b=json.loads((out/method/'error-budget-blinded.json').read_text())
        assert b['source_covariances']==json.loads(json.dumps(budget['source_covariances']))
        assert b['physical_input_limitations']==budget['physical_input_limitations']
        assert b['category_sd']['statistical']==pytest.approx(b['input_sd'],rel=1e-10)
    assert r['results']['asymptotic']['budget']['mean']==pytest.approx(budget['mean'],abs=1e-12)
