"""Bounded regression checks for reusable covariance/source accounting."""
from dataclasses import replace
from types import SimpleNamespace
import gvar as gv
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def engine():
    from betafn.toolkit_support import load_analysis_engine
    load_analysis_engine()


@pytest.mark.parametrize('size', (30, 2200))
def test_block_qr_matches_original_pseudoinverse_with_redundant_coordinates(size):
    from betafn.compact_source_budget import CompactSourceSpace
    from betafn._analysis_engine.strong_coupling.graph import _Linear, _archive_basis
    rng = np.random.default_rng(631)
    primary = gv.gvar_factory()(np.zeros(size), np.ones(size))
    D = rng.normal(size=(5, size)) / np.sqrt(size)
    coordinates = tuple(D @ primary)
    # Singular compact coordinates, including an exact zero, remain supported.
    coordinates += (2*coordinates[0]-coordinates[1], primary[0]*0)
    A = rng.normal(size=(4, len(coordinates)))
    outputs = tuple(A @ coordinates)
    space = CompactSourceSpace(coordinates)
    response = space.responses(outputs)
    linear = _Linear({str(i):v for i,v in enumerate(outputs)}, coordinates)
    archive = _archive_basis(coordinates, linear, np.arange(len(linear.index)))
    old = np.asarray([archive @ row for row in linear.rows.values()])
    C = gv.evalcov(coordinates)
    np.testing.assert_allclose(response @ C @ response.T, old @ C @ old.T, rtol=2e-12, atol=1e-12)
    np.testing.assert_allclose(response @ C @ response.T, gv.evalcov(outputs), rtol=2e-12, atol=1e-12)
    assert space.responses(outputs) is response


def test_restriction_keeps_correlations_and_rejects_unrepresented_responses():
    from betafn.compact_source_budget import CompactSourceSpace
    factory = gv.gvar_factory()
    x = factory([0.,0.], [[1.,.4],[.4,2.]])
    external = factory(0.,3.)
    space = CompactSourceSpace(tuple(x))
    outputs = (2*x[0]-3*x[1]+external, 4*x[0]+external)
    response = space.responses(outputs, restrict=True)
    np.testing.assert_allclose(response, [[2.,-3.],[4.,0.]], atol=1e-14)
    with pytest.raises(ValueError, match='outside'):
        space.responses(outputs)
    incomplete = CompactSourceSpace((x[0]+x[1],))
    with pytest.raises(ValueError, match='derivative closure'):
        incomplete.responses((x[0],), restrict=True)
    with pytest.raises(ValueError, match='different primary'):
        space.responses((gv.gvar_factory()(0.,1.),), restrict=True)


def test_large_primary_factors_are_released_without_losing_checked_responses(monkeypatch):
    from betafn.compact_source_budget import CompactSourceSpace
    monkeypatch.setattr(CompactSourceSpace, '_MAX_FACTOR_BYTES', 0)
    values = tuple(gv.gvar_factory()([0.,0.], [[1.,.2],[.2,2.]]))
    space = CompactSourceSpace(values)
    assert space.evaluator._basis is None
    outputs = (2*values[0]-values[1],)
    response = space.responses(outputs)
    assert space.evaluator._basis is None
    assert space.responses(outputs) is response
    np.testing.assert_allclose(response @ space.covariance @ response.T,
                               gv.evalcov(outputs), rtol=1e-14)


def test_workspace_reuses_validation_and_rejects_changed_sources(monkeypatch):
    from betafn.compact_source_budget import budget_workspace
    from betafn._analysis_engine.strong_coupling.graph import ContinuumSourcePartition, SourceGroup
    from betafn._analysis_engine.fitting.source_covariance import SourceCovarianceEvaluator
    primary = tuple(gv.gvar_factory()([0.,0.], [[1.,.2],[.2,2.]]))
    partition = ContinuumSourcePartition((SourceGroup('data','data','ensemble'),),
        np.array([gv.evalcov(primary)]), np.zeros(2))
    functions = SimpleNamespace(coordinates=lambda: primary)
    workspace = budget_workspace(partition, functions)
    def forbidden(*args, **kwargs):
        raise AssertionError('An unchanged fit must not rebuild the primary factors')
    with monkeypatch.context() as m:
        m.setattr(SourceCovarianceEvaluator, '__call__', forbidden)
        assert budget_workspace(partition, functions) is workspace
    partition.covariances[...] *= .9
    with pytest.raises(ValueError, match='different continuum'):
        budget_workspace(partition, functions)
    partition.covariances[...] /= .9
    functions = SimpleNamespace(coordinates=lambda: (primary[0]*2, primary[1]))
    with pytest.raises(ValueError, match='different continuum'):
        budget_workspace(partition, functions)


def test_rundec_compact_budget_matches_original_and_keeps_live_ancestry():
    from betafn.toolkit_support import load_rundec
    load_rundec('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages')
    from betafn.full_strong_coupling import _ReusableStrongCouplingInputs, RunDecStrongCouplingCalculation
    from betafn._analysis_engine.lambda_parameter import BlindedValue
    from betafn._analysis_engine.strong_coupling import SmearingRadius, InputCovarianceComponent
    from betafn._analysis_engine.strong_coupling.budget import error_budget
    from betafn._analysis_engine.strong_coupling.api import StrongCouplingResult
    factory = gv.gvar_factory()
    norm, radius = factory([.8,.48], [[.02**2, 2e-5],[2e-5,.003**2]])
    inputs = _ReusableStrongCouplingInputs(BlindedValue(norm,'MSbar','synthetic','sqrt(8t0)'),
        SmearingRadius(radius,'sqrt(8*t0)'), 'sqrt(8*t0)',factory(4.195,.014),
        provenance=('Synthetic correlated normalization and radius; original covariance retained.',))
    calculation = RunDecStrongCouplingCalculation()
    result = calculation.run(inputs)
    assert result.inputs.normalization.value is norm
    assert result.inputs.radius.fm is radius
    components = (InputCovarianceComponent('MC','statistical',.7*np.asarray(inputs.to_record()['covariance'])),
                  InputCovarianceComponent('priors','model',.3*np.asarray(inputs.to_record()['covariance'])))
    original = error_budget(result, components=components, perturbative_checks=False).to_record()
    compact = result.error_budget(components=components, perturbative_checks=False).to_record()
    for key in ('mean','input_sd','input_variance','working_combined_sd','jacobian'):
        np.testing.assert_allclose(compact[key], original[key], rtol=2e-12, atol=1e-20)
    assert compact['source_terms'] == original['source_terms']
    np.testing.assert_allclose(result.to_record()['covariance'],
                               StrongCouplingResult.to_record(result)['covariance'], rtol=2e-10, atol=1e-20)
    snapshot = inputs.to_record(); snapshot['covariance'][0][0] = -1.
    assert inputs.to_record()['covariance'][0][0] > 0
    changed = replace(inputs, radius=SmearingRadius(2*radius,'sqrt(8*t0)'))
    assert changed.to_record()['covariance'][1][1] == pytest.approx(4*inputs.to_record()['covariance'][1][1])


def test_repeated_lambda_summary_does_not_repeat_source_work(tmp_path, monkeypatch):
    from betafn.test_statistical_budget import fixture
    from betafn.lambda_source_budget import lambda_source_breakdown
    from betafn.compact_source_budget import CompactSourceSpace
    n, _, partition, _ = fixture(tmp_path)
    original = lambda_source_breakdown(n, partition)
    def forbidden(*args, **kwargs):
        raise AssertionError('A repeated summary must reuse its checked breakdown')
    monkeypatch.setattr(CompactSourceSpace, 'responses', forbidden)
    repeated = lambda_source_breakdown(n, partition)
    assert original == repeated
    repeated['sources'][0]['relative_variance'] = -1.
    assert lambda_source_breakdown(n, partition) == original
