import numpy as np
import pytest
import betafn.processing.bartlett as spectral


@pytest.mark.parametrize('unit',[1.,1e-7])
def test_small_indefinite_covariance_cannot_bypass_psd_adjustment(monkeypatch,unit):
    history=np.random.default_rng(13).normal(size=(64,2))*unit
    # Correlation eigenvalue -1e-8; at small units its covariance eigenvalue
    # is far smaller than the former absolute 1e-12 gate.
    invalid=np.array([[1.,1.+1e-8],[1.+1e-8,1.]])*unit**2
    def estimate(centered,bandwidth,**kwargs):
        return invalid*len(centered),np.eye(2)*unit**2*len(centered),2
    monkeypatch.setattr(spectral,'_lugsail_long_run_covariance',estimate)
    _,covariance,diagnostics=spectral.bartlett_spectral_covariance(
        history,bandwidth=4,bandwidth_method='self-consistent',psd_adjust=True)
    assert diagnostics.psd_adjusted
    assert diagnostics.psd_adjusted_eigenvalues>=1
    scaled=covariance/unit**2
    assert np.linalg.eigvalsh(scaled)[0]>0
    np.testing.assert_allclose(np.diag(scaled),1.,atol=1e-12)
    with pytest.raises(ValueError,match='indefinite'):
        spectral.bartlett_spectral_covariance(
            history,bandwidth=4,bandwidth_method='self-consistent',psd_adjust=False)


def test_real_lugsail_history_has_unit_invariant_psd_policy():
    history=np.random.default_rng(13).normal(size=(64,30))
    outputs=[]
    for unit in (1.,1e-7):
        _,covariance,diagnostics=spectral.bartlett_spectral_covariance(
            unit*history,bandwidth=12,bandwidth_method='self-consistent',psd_adjust=True,
            lugsail_r=2.,lugsail_c=.5)
        assert diagnostics.raw_min_eigenvalue<0
        assert diagnostics.psd_adjusted
        outputs.append(covariance/unit**2)
    np.testing.assert_allclose(*outputs,rtol=1e-10,atol=1e-13)
