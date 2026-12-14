"""Bounded adapter tests: analytic divisors, never native lattice calculations."""
from pathlib import Path
from types import SimpleNamespace

import gvar as gv
import numpy as np
import pytest

from betafn import BetaFunction
from betafn.base.catalog import ProcessConfig
from betafn.one_loop_processing import OneLoopProcessor
from betafn.toolkit_support import load_analysis_engine


@pytest.fixture
def normalization(monkeypatch, tmp_path):
    load_analysis_engine(qcdevol_directory=Path(
        '/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))
    from betafn._analysis_engine.stages.one_loop import oln
    monkeypatch.setattr(oln, 'native_library', lambda: object())
    calls = []

    def analytic(requests, options, atol, strata):
        calls.append(requests)
        return tuple(oln.ConstantModeDivisor(
            r.flow_times, r.observable, r.beta, np.sqrt(10/r.beta),
            np.ones(len(r.flow_times)), 1 + .02*np.asarray(r.flow_times),
            ((('shared normalization test', 0), np.full(len(r.flow_times), .002)),),
        ) for r in requests)

    monkeypatch.setattr(oln, '_constant_mode_rows', analytic)
    opts = dict(cache_dir=tmp_path/'divisors', allow_compute=True)
    return oln, opts, calls


def test_normalizes_before_differentiating_and_preserves_shared_errors(normalization):
    oln, opts, calls = normalization
    processor = OneLoopProcessor(3, 4, 's', {}, opts)
    times = np.linspace(2., 3., 9)
    measurement = gv.gvar(2., .01)
    data = {'wilson': {'Ep': np.array([measurement]*len(times)),
                       'Q': np.zeros(len(times))}}
    reference = {'wilson': {f'Ep_{t}': [] for t in times}}
    bf = BetaFunction(nf=4)
    bf._process_config = ProcessConfig(correction='one-loop-normalization')
    bf._one_loop_processor = processor
    bf.os = ['p']
    result = bf.get_g2GF_betaGF_and_Q(data, reference, 'wilson', 'l4l4l4t8', '7p125', '0p001')
    sources = processor.cache[('numerical sources',)]
    numerical = sources['shared normalization test', 0]
    corrected = times**2 * measurement / (1+.02*times+.002*numerical)
    expected = np.r_[corrected[2:-2], bf._dxdlogt(corrected, times)]
    actual = np.r_[list(result['g2_p'].values()), list(result['beta_p'].values())]
    np.testing.assert_allclose(gv.mean(actual), gv.mean(expected), rtol=1e-13)
    np.testing.assert_allclose(gv.evalcov(actual), gv.evalcov(expected), rtol=1e-12, atol=1e-15)
    assert calls[0][0].beta == 7.125
    assert calls[0][0].sea[0].mass == .001
    assert bf.normalization_evidence


def test_cache_only_replays_without_computing_and_rejects_missing_coverage(normalization):
    oln, opts, calls = normalization
    original = OneLoopProcessor(3, 4, 's', {}, opts)
    times = np.linspace(2., 3., 9)
    args = dict(coupling='8p00', volume='l4l4l4t8', mass='0p00', flow='wilson', operators=('p',))
    energy = np.full((1, len(times)), 2.)
    expected = original.apply(energy, times, **args)
    cached = OneLoopProcessor(3, 4, 's', {}, dict(opts, allow_compute=False))
    replay = cached.apply(energy, times, **args)
    assert len(calls) == 1
    np.testing.assert_array_equal(gv.mean(expected[0][0]), gv.mean(replay[0][0]))
    np.testing.assert_array_equal(gv.evalcov(expected[0][0]), gv.evalcov(replay[0][0]))
    with pytest.raises(RuntimeError, match='coverage is missing'):
        cached.apply(energy, times + 10., **args)
    assert len(calls) == 1


def test_missing_backend_rejects_before_reading_histories(monkeypatch, normalization):
    oln, opts, _ = normalization
    monkeypatch.setattr(oln, 'native_library', lambda: None)
    bf = BetaFunction(nf=4)
    bf.avg_data = {'retained': 'existing prepared results'}
    with pytest.raises(RuntimeError, match='compiled ABI-3'):
        bf.process_data({}, correction='one-loop-normalization', one_loop_options=opts)
    assert 'retained' in bf.avg_data


def test_shared_normalization_has_one_source_owner(normalization):
    from betafn._analysis_engine.strong_coupling.graph import _ensemble_pieces
    from betafn._analysis_engine.setup import EnsembleKey
    a, b, norm = (gv.gvar(0., sd) for sd in (1., 2., .3))
    values = [a + norm, b + 2*norm]
    ensembles = tuple(SimpleNamespace(
        key=EnsembleKey(str(i+7), 'l4l4l4t8', '0p001'),
        channels=(SimpleNamespace(coupling=(v,), beta=()),),
    ) for i, v in enumerate(values))
    groups, pieces = _ensemble_pieces(SimpleNamespace(
        ensembles=ensembles, normalization_sources=(norm,)), values)
    total = np.zeros((2, 2))
    for rows, covariance in pieces:
        total[np.ix_(rows, rows)] += covariance
    np.testing.assert_allclose(total, gv.evalcov(values))
    assert sum(g.kind == 'normalization' for g in groups) == 1
    assert sum(g.kind == 'ensemble' for g in groups) == 2


def test_wrong_flow_rejected_by_request_contract(normalization):
    from betafn._analysis_engine.core.errors import ConfigurationError
    _, opts, _ = normalization
    processor = OneLoopProcessor(3, 4, 's', {}, opts)
    with pytest.raises(ConfigurationError, match='requires Wilson flow'):
        processor.validate_entries({'8p00': {'l4l4l4t8': {'0p00': ('symanzik',)}}}, ('p',))
