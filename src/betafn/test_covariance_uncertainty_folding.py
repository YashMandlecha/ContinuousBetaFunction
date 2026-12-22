"""Fixed-b covariance-uncertainty folding, PSD marginal Lugsail and Birge scaling.

All tests use synthetic data; no production data, fits or blinding secrets.
"""
import numpy as np
import gvar as gv
import pytest


def _ar1(rng, n, phi, columns=1, burn=500):
    e = rng.standard_normal((n + burn, columns))
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, len(e)):
        x[i] = phi * x[i - 1] + e[i]
    return x[burn:]


def test_exact_fixed_b_factor_matches_monte_carlo_and_satterthwaite():
    from betafn.processing.covariance_uncertainty import covariance_uncertainty
    from betafn.processing.robust import bartlett_factor
    rng = np.random.default_rng(3)
    n, lag = 127, 12
    exact = covariance_uncertainty(n, lag)
    draws = [1 / (n * np.sum(bartlett_factor(rng.standard_normal((n, 1)), lag)[0] ** 2))
             for _ in range(6000)]
    assert abs(np.mean(draws) / exact.kappa - 1) < 0.01
    nu = exact.satterthwaite_dof
    assert abs(exact.kappa - nu / (nu - 2)) < 0.02
    # Longer windows and Lugsail kernels carry fewer effective dof.
    assert covariance_uncertainty(n, 20).kappa > exact.kappa
    lug = covariance_uncertainty(n, lag, inner_lag=5, lugsail_c=.5)
    assert lug.satterthwaite_dof < nu and lug.kappa > exact.kappa
    with pytest.raises(ValueError, match='effective degrees of freedom'):
        covariance_uncertainty(12, 9)


def test_folded_factor_average_is_psd_scaled_and_recorded():
    from betafn.processing.robust import factor_average
    rng = np.random.default_rng(5)
    x = _ar1(rng, 300, .8, columns=6) + np.linspace(0, 1, 6)
    data = {f'k{i}': x[:, i] for i in range(6)}
    plain, d0 = factor_average(data, bandwidth=12)
    robust, d1 = factor_average(data, bandwidth=12, marginal_lugsail=(2., .5),
                                covariance_uncertainty='fixed-b')
    keys = sorted(data)
    c0 = gv.evalcov([plain[k] for k in keys])
    c1 = gv.evalcov([robust[k] for k in keys])
    np.testing.assert_allclose(gv.mean([plain[k] for k in keys]), gv.mean([robust[k] for k in keys]))
    # Correlations unchanged (Bartlett), variances never smaller, PSD exactly.
    r0 = c0 / np.sqrt(np.outer(np.diag(c0), np.diag(c0)))
    r1 = c1 / np.sqrt(np.outer(np.diag(c1), np.diag(c1)))
    np.testing.assert_allclose(r0, r1, atol=1e-12)
    assert np.all(np.diag(c1) >= d1.covariance_kappa * np.diag(c0) * (1 - 1e-12))
    assert np.linalg.eigvalsh(c1).min() > -1e-14 * np.trace(c1)
    assert d1.covariance_uncertainty == 'fixed-b' and d1.covariance_kappa > 1
    assert d1.marginal_lugsail_r == 2. and d1.marginal_variance_ratio_min >= 1
    # Bandwidth-stability diagnostics compare the UNSCALED selected estimate.
    assert d1.scan_lower_median_se_ratio == pytest.approx(d0.scan_lower_median_se_ratio)


def test_robust_layers_restore_nominal_coverage_on_autocorrelated_histories():
    from betafn.processing.robust import factor_average
    rng = np.random.default_rng(11)
    hits = {'plain': [], 'robust': []}
    for _ in range(800):
        x = _ar1(rng, 127, .7)[:, 0]
        for name, options in (('plain', {}), ('robust', dict(marginal_lugsail=(2., .5),
                                                             covariance_uncertainty='fixed-b'))):
            value, _ = factor_average({'a': x}, **options)
            hits[name].append(abs(gv.mean(value['a']) / gv.sdev(value['a'])) < 1)
    plain, robust = np.mean(hits['plain']), np.mean(hits['robust'])
    assert plain < 0.66            # plain plug-in Bartlett under-covers (nominal 0.683)
    assert 0.66 < robust < 0.78    # folded estimator restores (slightly conservative) coverage


def test_tau_floor_never_produces_an_unusable_covariance():
    from betafn.processing.robust import factor_average
    rng = np.random.default_rng(2)
    x = _ar1(rng, 300, .97)[:, 0]
    _, base = factor_average({'a': x}, marginal_lugsail=(2., .5), covariance_uncertainty='fixed-b')
    _, diag = factor_average({'a': x}, marginal_lugsail=(2., .5), covariance_uncertainty='fixed-b',
                             minimum_lag_tau_multiple=4.)
    # The floor never pushes the dof below min(8, dof of the plug-in lag).
    assert diag.covariance_dof >= min(8., base.covariance_dof) - 1e-9
    assert 'tau' in diag.bandwidth_method and 'NOT met' in diag.lag_rule_detail


def test_welch_satterthwaite_and_coverage_factor():
    from betafn.processing.covariance_uncertainty import welch_satterthwaite, coverage_factor
    assert welch_satterthwaite([1., 1.], [10., 10.]) == pytest.approx(20.)
    assert welch_satterthwaite([1., 0.], [10., np.inf]) == pytest.approx(10.)
    assert welch_satterthwaite([1.], [np.inf]) == np.inf
    assert coverage_factor(np.inf) == pytest.approx(1.0, abs=1e-6)
    assert 0.9 < coverage_factor(10.) < 1.0  # folded SD: t tails vs larger variance


def test_iv_birge_scaling_widens_only_inconsistent_trajectories_and_keeps_correlations():
    from types import SimpleNamespace
    from betafn.stages.iv import InfiniteVolumeMixin
    from betafn.fitting.containers import StageStore

    class Fake(InfiniteVolumeMixin):
        pass
    bf = Fake()
    bf.infinite_volume = StageStore('infinite_volume')
    a, b = gv.gvar(['1.0(1)', '2.0(2)'])
    good = {'0.3': gv.BufferDict({'k': a}), '0.4': gv.BufferDict({'k': a + b})}
    bad = {'0.3': gv.BufferDict({'k': b}), '0.4': gv.BufferDict({'k': 2 * b})}
    bf.iv_fits = {'7p00': {'g2': {'wilson': {'p': good, 'c': bad}}}}
    bf.iv_qof = {'7p00': {'g2': {'wilson': {
        'p': {'0.3': dict(chi2=.5, dof=1), '0.4': dict(chi2=1., dof=1)},
        'c': {'0.3': dict(chi2=8., dof=2), '0.4': dict(chi2=10., dof=2)}}}}}
    bf.scale_iv_errors('birge-pooled', v=0)
    S = np.sqrt(18 / 4)
    assert bf.iv_fits['7p00']['g2']['wilson']['p']['0.3']['k'] is a
    scaled = bf.iv_fits['7p00']['g2']['wilson']['c']
    assert gv.sdev(scaled['0.3']['k']) == pytest.approx(S * gv.sdev(b))
    assert gv.mean(scaled['0.4']['k']) == pytest.approx(gv.mean(2 * b))
    # Still a linear function of the same primary: full correlation retained.
    assert abs(gv.evalcorr([scaled['0.3']['k'], b])[0, 1] - 1) < 1e-12
    unscaled = bf.infinite_volume.metadata['unscaled_fits']['7p00']['g2']['wilson']['c']['0.3']['k']
    assert gv.sdev(unscaled) == pytest.approx(gv.sdev(b))
    with pytest.raises(Exception, match='already scaled'):
        bf.scale_iv_errors('birge-pooled', v=0)
