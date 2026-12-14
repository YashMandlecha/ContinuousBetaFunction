import numpy as np
import pytest
from betafn.toolkit_support import load_analysis_engine


@pytest.fixture(scope='module')
def factor():
    load_analysis_engine(qcdevol_directory='/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol')
    from betafn._analysis_engine.fitting.model_average import _primary_covariance_factor
    return _primary_covariance_factor


def test_singular_covariance_is_invariant_under_unit_changes(factor):
    correlation=np.array([[1.,1.,.3],[1.,1.,.3],[.3,.3,1.]])
    scale=np.array([1e-14,1.,1e12])
    covariance=scale[:,None]*correlation*scale[None,:]
    root=factor(covariance)
    np.testing.assert_allclose((root@root.T)/scale[:,None]/scale[None,:],correlation,
                               atol=2e-14,rtol=2e-14)


def test_genuinely_negative_mode_is_not_clipped(factor):
    with pytest.raises(ValueError,match='minimum correlation eigenvalue'):
        factor(np.array([[1.,1.1],[1.1,1.]]))


def test_corrupt_asymmetric_covariance_is_not_hidden(factor):
    with pytest.raises(ValueError,match='asymmetric'):
        factor(np.array([[1.,.1],[.2,1.]]))
