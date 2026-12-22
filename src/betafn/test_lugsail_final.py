import numpy as np
import gvar as gv
import pytest
from betafn.processing.bartlett import bartlett_spectral_covariance,centering_correction
from betafn.processing.robust import bartlett_factor
from betafn.processing.lugsail_scan import scan_history,normalized_histories


def test_corrected_lugsail_dense_kernel_and_iid_expectation():
    n,lag,r,c=128,7,2.,.5
    x=np.random.default_rng(51).normal(size=(n,3))
    f,_=bartlett_factor(x,lag);g,_=bartlett_factor(x,3)
    expected=(f.T@f-c*g.T@g)/(1-c)
    _,actual,diagnostics=bartlett_spectral_covariance(x,bandwidth=lag,lugsail_r=r,lugsail_c=c,psd_adjust=False)
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-14)
    assert diagnostics.finite_sample_correction and diagnostics.lugsail_inner_bandwidth==3
    f,_=bartlett_factor(np.eye(n),lag);g,_=bartlett_factor(np.eye(n),3)
    assert np.trace((f.T@f-c*g.T@g)/(1-c))==pytest.approx(1/n)


def test_lugsail_replica_covariance_and_constant_channel():
    from betafn.toolkit_support import load_analysis_engine
    load_analysis_engine()
    from betafn.processing.robust import history_bartlett_factor
    x=np.random.default_rng(2).normal(size=(40,2));x=np.column_stack([x,np.ones(40)])
    layout=[dict(name='a',coordinates=list(range(20)),cadence=1),dict(name='b',coordinates=list(range(20)),cadence=1)]
    f,_=history_bartlett_factor(x,3,layout);g,_=history_bartlett_factor(x,1,layout)
    _,actual,d=bartlett_spectral_covariance(x,bandwidth=3,lugsail_r=2,lugsail_c=.25,layout=layout,psd_adjust=False)
    np.testing.assert_allclose(actual,(f.T@f-.25*g.T@g)/.75,atol=1e-14)
    assert np.all(actual[-1]==0) and d.autocorrelation_status.startswith('unresolved')
    with pytest.raises(ValueError,match='explicit lag'):
        bartlett_spectral_covariance(x,layout=layout)


def test_scan_covariance_matches_production_and_rejects_unbounded_parameters():
    x=np.random.default_rng(7).normal(size=(100,4))
    rows,variances,_=scan_history(x,bandwidth=8,r_values=(1,2,3),c_values=(0,.5),bandwidth_scales=(1,))
    for row,var in zip(rows,variances):
        if row['covariance_psd']:
            _,cov,_=bartlett_spectral_covariance(x,bandwidth=8,lugsail_r=row['r'],lugsail_c=row['c'],psd_adjust=False)
            np.testing.assert_allclose(var,np.diag(cov),atol=1e-14)
    with pytest.raises(ValueError,match='Require finite'):
        scan_history(x,c_values=(1.,))


def test_normalized_beta_histories_preserve_propagated_joint_covariance():
    from betafn.setup import SetupBetaFunction
    bf=SetupBetaFunction(nf=4);bf.os=['p']
    bf._configure_processing('none',{},0,8,float('-inf'),float('inf'))
    grid=np.arange(2.9,3.101,.01);rng=np.random.default_rng(13)
    energy=.2+rng.normal(size=(len(grid),80))*.01
    channels={'flow_times':list(map(str,grid)),'Ep':energy,'Q':energy*0}
    out=normalized_histories(bf,channels,bare='8p00',volume='l32l32l32t64',mass='0p00',flow='wilson')
    _,cov,_=bartlett_spectral_covariance(energy.T,bandwidth=4,lugsail_r=1,psd_adjust=False)
    ev=gv.gvar(energy.mean(axis=1),cov)
    gv_beta=bf._dxdlogt(bf._norm(grid,'l32l32l32t64','wilson','p')*ev,grid)
    raw_beta=np.array(list(out['beta_p'].values())).T
    f,_=bartlett_factor(raw_beta,4)
    np.testing.assert_allclose(gv.evalcov(gv_beta),f.T@f,rtol=2e-10,atol=1e-9)
