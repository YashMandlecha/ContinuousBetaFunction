"""Small analytic/synthetic checks; no production fits or data processing."""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import pickle
import gvar as gv
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def engine():
    from betafn.toolkit_support import load_analysis_engine
    load_analysis_engine()


@pytest.mark.parametrize('n,lag',[(5,0),(8,3),(16,15)])
def test_psd_factor_dense_kernel_oracle_and_iid_centering(n,lag):
    from betafn.processing.robust import bartlett_factor
    rng=np.random.default_rng(18);X=rng.normal(size=(n,4))
    F,correction=bartlett_factor(X,lag)
    K=np.maximum(1-np.abs(np.arange(n)[:,None]-np.arange(n)[None,:])/(lag+1),0.)
    Z=X-X.mean(0)
    np.testing.assert_allclose(F.T@F,Z.T@K@Z/(n*n*correction),rtol=1e-13,atol=1e-14)
    oracle,_=bartlett_factor(np.eye(n),lag)
    assert np.sum(oracle*oracle)==pytest.approx(1/n) # exact IID expectation


@pytest.mark.parametrize('tau,share,slow',[(.5,0.,10.),(1.5,.1,20.),(8.,.25,50.)])
def test_fast_deficit_matches_original_cholesky_quadratic_form(tau,share,slow):
    from betafn._analysis_engine.stages.statistics.slow_mode import (
        _deficit,_toeplitz_covariance,_bartlett_variance_of_mean)
    n,lag=40,7
    gamma=_toeplitz_covariance(n,tau,share,slow)
    C=gamma[np.abs(np.arange(n)[:,None]-np.arange(n)[None,:])]
    root=np.linalg.cholesky(C)
    expected=_bartlett_variance_of_mean(root.T,lag).sum()
    exact=C.sum()/n**2
    assert _deficit(n,tau,lag,share,slow)==pytest.approx(expected/exact,rel=2e-13)


def test_factor_average_preserves_joint_covariance_and_slow_congruence():
    from betafn.processing.robust import factor_average,bartlett_factor,calibrate
    rng=np.random.default_rng(81);X=rng.normal(size=(64,4));X[:,1]=X[:,0]+.05*X[:,1]
    data=dict(zip(('a','b','c','d'),X.T))
    result,diag=factor_average(data,bandwidth=8)
    F,_=bartlett_factor(X,8)
    np.testing.assert_allclose(gv.evalcov(tuple(result.values())),F.T@F,rtol=1e-12,atol=1e-15)
    assert not diag.psd_adjusted
    slow=calibrate([],dict(slow_share=.08,slow_time=20.,error_of_error=False))
    result,diag=factor_average(data,method=slow)
    F,_=bartlett_factor(X,slow.lag_for(len(X)));scale=np.sqrt(slow.variance_factors(X))
    np.testing.assert_allclose(gv.evalcov(tuple(result.values())),scale[:,None]*(F.T@F)*scale[None,:],rtol=1e-12)
    assert diag.slow_share==.08 and not diag.psd_adjusted


def test_error_of_error_requires_real_calibration_and_rejects_empty_lengths():
    from betafn.processing.robust import calibrate
    from betafn._analysis_engine.stages.statistics.slow_mode import calibrate_error_of_error
    method=calibrate([],dict(slow_share=.1,slow_time=20.))
    with pytest.raises(ValueError,match='cannot calibrate'):
        calibrate_error_of_error([],method)
    histories=[np.random.default_rng(k).normal(size=(64,2)) for k in range(3)]
    table=calibrate_error_of_error(histories,method,minimum_length=60,lengths=(8,16,32))
    assert np.isfinite(table.values).all()
    assert np.all(table.factors(16,np.array([.5,2.]))>=1)
    with pytest.raises(ValueError,match='no calibration pieces'):
        calibrate_error_of_error(histories,method,minimum_length=60,lengths=(8,80))


def test_history_identity_audit_rejects_stale_manifest_and_bad_order(tmp_path):
    from betafn.processing.history import audit_history
    p=tmp_path/'input.bin';p.write_bytes(b'example')
    r,layout=audit_history({},p,5)
    assert r['history_status']=='conditional' and layout is None
    with pytest.raises(ValueError,match='Unresolved history'):
        audit_history({},p,5,dict(history_policy='raise'))
    metadata=dict(configuration_ids=[10,20,30,40,50],cadence=10,
                  thermalization_provenance='synthetic stationary independent history')
    r,layout=audit_history(dict(history_metadata=metadata),p,5,dict(history_policy='raise'))
    assert r['history_status']=='verified-layout-and-declared-cut'
    bad=dict(metadata,configuration_ids=[10,20,20,40,50])
    with pytest.raises(ValueError,match='duplicate'):
        audit_history(dict(history_metadata=bad),p,5)
    manifest=tmp_path/'layout.json'
    manifest.write_text(json.dumps(dict(schema='betafn.history-layout.v1',files={p.name:dict(metadata,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest())})))
    audit_history({},p,5,dict(history_manifest=str(manifest)))
    p.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Stale'):
        audit_history({},p,5,dict(history_manifest=str(manifest)))


def test_physical_projection_audit_does_not_erase_unresolved_status():
    from betafn.processing.autocorrelation_audit import physical_projection_audit
    path=Path(__file__).parent/'physical_point_projection/physical-channels.json'
    report=physical_projection_audit(path)
    assert len(report['unresolved_ensembles'])==3
    with pytest.raises(ValueError,match='unresolved'):
        physical_projection_audit(path,require_resolved=True)


def test_gap_replica_factor_does_not_invent_neighbours():
    from betafn.processing.robust import factor_average
    from betafn._analysis_engine.stages.statistics.replicas import Replica,ReplicaLayout,ReplicaBartlett
    rng=np.random.default_rng(31);X=rng.normal(size=(16,3))
    layout=[dict(name='a',coordinates=[0,1,2,4,5,6,8,9],cadence=1),
            dict(name='b',coordinates=list(range(8)),cadence=1)]
    data=dict(zip(('a','b','c'),X.T))
    with pytest.raises(ValueError,match='explicit Bartlett lag'):
        factor_average(data,layout=layout)
    values,diag=factor_average(data,layout=layout,bandwidth=2)
    typed=ReplicaLayout(tuple(Replica(r['name'],tuple(r['coordinates']),1) for r in layout))
    expected=ReplicaBartlett(typed,2).estimate_numeric(X).factor
    np.testing.assert_allclose(gv.evalcov(tuple(values.values())),expected.T@expected,rtol=1e-12,atol=1e-15)
    assert 'never' not in diag.fallback_reason and not diag.psd_adjusted


@pytest.mark.parametrize('estimator',('bartlett-factor','slow-bartlett'))
def test_native_pipeline_new_estimators_and_metadata(tmp_path,estimator):
    from betafn import BetaFunction,AnalysisConfig,InterpolationSpec
    rng=np.random.default_rng(78);times=np.linspace(1.5,7.,56);n=64
    raw={k:(.02+rng.normal(0,.001,size=(len(times),n))).tolist() for k in ('Ep','Es','Ec')}
    raw['Q']=rng.normal(size=(len(times),n)).tolist();raw['flow_times']=[str(t) for t in times]
    raw['history_metadata']=dict(configuration_ids=list(range(n)),cadence=1,
                                 thermalization_provenance='synthetic stationary input')
    path=tmp_path/'8p00_l32l32l32t64_0p00_wilson.bin'
    path.write_bytes(pickle.dumps(raw))
    config=AnalysisConfig(str(tmp_path),InterpolationSpec(lambda x,p:x,{}),(3.,6.),(1.,2.,.1),
        observables=('p',),covariance_estimator=estimator,process_window=(1.5,7.),verbosity=0,
        autocorrelation_options=dict(slow_share=.1,slow_time=20.,history_policy='raise'))
    bf=BetaFunction(nf=4);bf.run_processing(config)
    diag=next(iter(bf.covariance_estimator_diagnostics.values()))
    assert diag['estimator'] in ('bartlett-factor','slow-bartlett-factor')
    assert diag['history_status']=='verified-layout-and-declared-cut'
    assert not diag['psd_adjusted'] and bf.avg_data
    assert bool(bf.autocorrelation_calibration)==(estimator=='slow-bartlett')
    strict=replace(config,autocorrelation_options=dict(config.autocorrelation_options,
                   autocorrelation_policy='raise',relative_tolerance=1e-12))
    with pytest.raises(Exception,match='Unresolved Bartlett bandwidth'):
        BetaFunction(nf=4).run_processing(strict)


def test_unknown_option_cannot_be_silently_ignored():
    from betafn.processing.robust import validate_options
    with pytest.raises(ValueError,match='Unknown autocorrelation'):
        validate_options(dict(slow_share_typo=.1))
