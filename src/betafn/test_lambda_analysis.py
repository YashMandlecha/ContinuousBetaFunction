"""Small synthetic checks; no ensemble processing or real blinding secrets."""
from types import SimpleNamespace
from unittest.mock import patch

import gvar as gv
import numpy as np
import pytest

from betafn.blinding import blind_lambda_estimate
from betafn.lambda_analysis import continuum_lambda_analysis, write_hybrid_lambda_outputs
from betafn.perturbative import PerturbativeBetaFunction


def fixture():
    pt = PerturbativeBetaFunction(4, 3)
    x = np.round(np.arange(.9, 2.01, .1), 8)
    y = pt(x) - 1e-5*x**5
    sd = abs(y)*.01
    covariance = np.outer(sd, sd)*(.7*np.eye(len(x)) + .3)
    average = SimpleNamespace(prediction=gv.gvar(y, covariance),
                              within_covariance=.8*covariance,
                              between_covariance=.2*covariance)
    return pt, x, average


def test_same_estimator_budget_and_ancestry():
    pt, x, average = fixture()
    result = continuum_lambda_analysis(x, average, pt, reference_g2=2,
                                      integration_points=101, relative_tolerance=1e-3)
    budget = result['relative_budget']
    assert np.isclose(budget['within_model_partial_percent']/budget['between_model_partial_percent'], 2)
    assert np.isclose(budget['total_relative_percent']**2,
                      budget['within_model_partial_percent']**2+budget['between_model_partial_percent']**2)
    value = result['estimate']['lambda_gf_over_mu']
    assert gv.evalcov([value, average.prediction[0]])[0, 1] != 0


def test_unsupported_reference_rejected():
    pt, x, average = fixture()
    with pytest.raises(ValueError, match='support'):
        continuum_lambda_analysis(x, average, pt, reference_g2=3)


def test_nonconverged_quadrature_rejected():
    pt, x, average = fixture()
    with pytest.raises(RuntimeError, match='converged'):
        continuum_lambda_analysis(x, average, pt, reference_g2=2,
                                  integration_points=101, relative_tolerance=1e-16)


def test_public_blinding_preserves_covariance_and_drops_private_fields():
    value = gv.gvar(.2, .01)
    estimate = dict(lambda_gf_over_mu=value, lambda_msbar_over_mu=2*value,
                    lambda_msbar_over_lambda_gf=2., regular_integral=123.,
                    within_model_variance=456.)
    with patch('betafn.blinding.load_lambda_blinding_factor', return_value=1.2):
        report = blind_lambda_estimate(estimate)
        assert 'regular_integral' not in report
        assert 'within_model_variance' not in report
        assert gv.sdev(report['lambda_gf_over_mu']-1.2*value) == 0
        with pytest.raises(ValueError, match='already blinded'):
            blind_lambda_estimate(report)


def test_all_window_exports(tmp_path):
    pt, x, average = fixture()
    result = SimpleNamespace(averages={'p': average}, model_variance_by_choice={'p': {'g2': x}})
    with patch('betafn.blinding.load_lambda_blinding_factor', return_value=1.2):
        table, private = write_hybrid_lambda_outputs(
            {((4., 5.), 'correlated'): result, ((5., 6.), 'correlated'): result},
            pt, tmp_path, ('p',), {'p': 'plaquette'}, {'p': 'C0'},
            reference_g2=2., integration_points=101, relative_tolerance=1e-3,
            show=False, central_window=(5., 6.),
        )
    assert len(table) == len(private) == 2
    assert 'within_model_variance' not in table.columns
    for tag in ('t_4_5', 't_5_6'):
        assert (tmp_path/tag/'correlated'/'hybrid_bma_lambda_regular_integrand.pdf').is_file()
    assert (tmp_path/'hybrid_bma_lambda_blinded.pdf').is_file()
