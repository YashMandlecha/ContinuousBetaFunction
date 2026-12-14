"""Native budget reads correlated precomputed integrals without rerunning analysis."""
import numpy as np
import gvar as gv
import pytest
from betafn.nf0_lambda import native_lambda_partial_errors
from betafn.perturbative import PerturbativeBetaFunction


def _result():
    # Positive cross-region covariance: marginal errors do not add in quadrature.
    a,b=gv.gvar([.1,-.2],[[.03**2,.0002],[.0002,.02**2]])
    estimate=dict(weak_regular_integral=a,continuum_regular_integral=b,
                  lambda_gf_over_mu=gv.exp(-.6-.5*(a+b)),
                  blend_window=(1.4,1.8),reference_g2=8*np.pi**2/5)
    return {'estimate':estimate}


def test_native_budget_has_actual_bounds_factor_and_covariance():
    analysis=_result()
    table=native_lambda_partial_errors({'Zflow':{((2.,4.),'s'):analysis}},PerturbativeBetaFunction(0,3))
    np.testing.assert_allclose(table.partial_error_percent,[1.5,1.])
    assert list(table.lower)==[0,1.4] and table.upper.iloc[-1]==8*np.pi**2/5
    value=analysis['estimate']['lambda_gf_over_mu']
    expected=100*gv.sdev(value)/gv.mean(value)
    np.testing.assert_allclose(table.total_relative_percent,expected)
    assert expected>np.hypot(1.5,1.)
    assert not table.lambda_values_blinded.any()


def test_native_budget_rejects_wrong_theory_or_inconsistent_total():
    with pytest.raises(ValueError,match='Nf=0'):
        native_lambda_partial_errors({'Zflow':{((2.,4.),'s'):_result()}},PerturbativeBetaFunction(4,3))
    bad=_result();bad['estimate']['lambda_gf_over_mu']=gv.gvar(.6,.1)
    with pytest.raises(ValueError,match='do not reproduce'):
        native_lambda_partial_errors({'Zflow':{((2.,4.),'s'):bad}},PerturbativeBetaFunction(0,3))


def test_budget_cell_uses_current_fit13_results_without_toolkit_file(tmp_path):
    import json
    from pathlib import Path
    namespace=dict(pd=__import__('pandas'),ANALYSIS_METHOD='native_single_fit',SINGLE_FIT_FAMILY='fit13',
        OUTPUT_ROOT=tmp_path,FLOW='Zflow',bf=type('B',(),{'perturbative_beta_function':PerturbativeBetaFunction(0,3)})(),
        fit13_lambda_results_by_flow={'Zflow':{((2.,4.),'s'):_result()}},display=lambda *args:None)
    notebook=json.loads((Path(__file__).parent/'nf0_yang_mills_analysis.ipynb').read_text())
    code=next(''.join(c['source']) for c in notebook['cells'] if c.get('id')=='84e77211-8803-4f5c-ba1d-5efc9726db9c')
    exec(compile(code,'budget-cell','exec'),namespace)
    assert (tmp_path/'fit13_lambda_partial_errors.csv').exists()
    assert len(namespace['budget'])==2
