"""Politis flat-top lag, full flat-top matrix, cross-ensemble pooling and the
Bayesian scale-mixture interval.  Synthetic data only; no production data,
fits or blinding secrets.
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


def test_politis_lag_tracks_autocorrelation_and_keeps_m_hat_flat():
    from betafn.processing.robust import politis_flat_top_lag
    rng = np.random.default_rng(1)
    white, info_w = politis_flat_top_lag(rng.standard_normal((400, 3)))
    slow, info_s = politis_flat_top_lag(_ar1(rng, 400, .9, 3))
    assert white < slow
    # The inner (flat) lag of the window equals the largest channel's m_hat.
    for lag, info in ((white, info_w), (slow, info_s)):
        if not info['capped']:
            assert max(0, (lag + 1) // 2 - 1) == info['m_hat_max']


def test_politis_rule_through_factor_average_records_and_respects_dof():
    from betafn.processing.robust import factor_average
    x = _ar1(np.random.default_rng(2), 200, .8, 2)
    _, d = factor_average({'a': x[:, 0], 'b': x[:, 1]}, bandwidth_method='politis',
                          marginal_lugsail=(2., .5), covariance_uncertainty='fixed-b')
    assert d.bandwidth_method == 'politis' and 'Politis flat-top' in d.lag_rule_detail
    assert d.covariance_dof >= 8


def test_full_flat_top_matrix_is_psd_floored_and_matches_marginal_for_one_channel():
    from betafn.processing.robust import factor_average
    rng = np.random.default_rng(4)
    x = _ar1(rng, 300, .85)[:, 0]
    rm, _ = factor_average({'a': x}, marginal_lugsail=(2., .5))
    rf, df = factor_average({'a': x}, full_lugsail=(2., .5))
    assert np.isclose(gv.var(rf['a']), gv.var(rm['a']), rtol=1e-10)
    # Many channels, few configurations: the signed matrix is indefinite; the
    # repaired one is PSD by construction and never below Bartlett per channel.
    z = _ar1(rng, 60, .7, 3) @ rng.standard_normal((3, 40)) + .3 * rng.standard_normal((60, 40))
    data = {f'c{j:02d}': z[:, j] for j in range(40)}
    rb, db = factor_average(data)
    rf, df = factor_average(data, full_lugsail=(2., .5))
    cov = gv.evalcov([rf[k] for k in sorted(rf)])
    assert np.linalg.eigvalsh(cov).min() > -1e-12 * np.trace(cov)
    vb = np.array([gv.var(rb[k]) for k in sorted(rb)])
    vf = np.diag(cov)
    assert np.all(vf >= vb * (1 - 1e-10))
    assert df.lugsail_mode == 'full' and df.full_lugsail_negative_mass is not None
    with pytest.raises(ValueError):
        factor_average(data, full_lugsail=(2., .5), marginal_lugsail=(2., .5))


def _synthetic_pool(rng, scatter=0.05, k=40):
    from scipy import special
    beta = rng.choice([7., 8., 9., 10., 11.], k)
    logL = np.log(rng.choice([20., 24., 32., 40.], k))
    mass = rng.choice([0., .001, .005], k)
    nu = rng.uniform(8, 60, k)
    theta = 1.0 + .2 * (beta - 9) + .5 * (logL - 3.3) + scatter * rng.standard_normal(k)
    q = rng.chisquare(nu) / nu
    y = theta + np.log(q)
    return [f'e{i}' for i in range(k)], np.column_stack([beta, logL, mass]), y, nu, theta


def test_hierarchical_pooling_recovers_trend_and_limits():
    from betafn.processing.pooling import hierarchical_inflation
    rng = np.random.default_rng(5)
    labels, cov, y, nu, theta = _synthetic_pool(rng)
    res = hierarchical_inflation(labels, cov, y, nu, floor='none')
    # Pooling sharpens: posterior variance below the own measurement variance.
    from scipy import special
    assert np.all(res.posterior_variance < special.polygamma(1, nu / 2))
    assert np.all(res.pooled_dof > res.own_dof)
    assert 0.4 < res.loo_mean_z2 < 1.8
    # Better estimate of the true log inflation than each ensemble alone.
    own = y - (special.digamma(nu / 2) - np.log(nu / 2))
    assert np.mean((res.posterior_mean - theta) ** 2) < np.mean((own - theta) ** 2)
    # Floor: never below the ensemble's own unfolded estimate.
    floored = hierarchical_inflation(labels, cov, y, nu)
    assert np.all(floored.multipliers >= 1.0)
    # No-pooling limit reproduces the fixed-b factor nu/(nu-2) to O(1/nu^2).
    assert np.allclose(res.unpooled_multipliers, nu / (nu - 2), rtol=0.06)


def test_pooled_multiplier_is_calibrated_in_expectation():
    """E[true variance / pooled variance] ~ 1 when the model holds."""
    from betafn.processing.pooling import hierarchical_inflation
    rng = np.random.default_rng(6)
    ratios = []
    for _ in range(60):
        labels, cov, y, nu, theta = _synthetic_pool(rng, scatter=.1)
        res = hierarchical_inflation(labels, cov, y, nu, floor='none')
        # reported variance = exp(y) * m ; true = exp(theta)
        ratios.extend(np.exp(theta) / (np.exp(y) * res.multipliers))
    assert abs(np.mean(ratios) - 1) < 0.05


def test_rescale_deviations_scales_every_gvar_and_keeps_correlations():
    from betafn.processing.pooling import rescale_deviations
    latent = gv.gvar([0., 0.], [1., 1.])
    tree = {'wilson': {'g2_p': {'3.0': 1 + latent[0], '4.0': 2 + latent[0] + latent[1]},
                       'flow_times': ['3.0', '4.0']}}
    out = rescale_deviations(tree, 2.0)
    a, b = out['wilson']['g2_p']['3.0'], out['wilson']['g2_p']['4.0']
    assert np.isclose(gv.mean(a), 1) and np.isclose(gv.sdev(a), 2)
    assert np.isclose(gv.evalcorr([a, b])[0, 1], 1 / np.sqrt(2))
    assert out['wilson']['flow_times'] == ['3.0', '4.0']


def test_setup_applies_pooling_to_processed_ensembles():
    from betafn.setup import SetupBetaFunction
    from betafn.base.catalog import EnsembleKey
    rng = np.random.default_rng(7)
    labels, cov, y, nu, _ = _synthetic_pool(rng, k=12)
    bf = SetupBetaFunction(nf=4)
    bf.avg_data = {}
    expected = {}
    for i in range(12):
        key = EnsembleKey(coupling=f'{cov[i,0]:g}p0'.replace('.0p0', 'p0'),
                          volume=f'l{int(round(np.exp(cov[i,1])))}l20l20t40', mass=f'0p00{i}')
        kappa = nu[i] / (nu[i] - 2)
        value = 1 + gv.gvar(0, np.sqrt(kappa))
        bf.avg_data.setdefault(key.coupling, {}).setdefault(key.volume, {})[key.mass] = {'wilson': {'g2_p': {'3.0': value}}}
        bf.covariance_estimator_diagnostics[key] = dict(log_inflation_median=float(y[i]),
                                                        covariance_dof=float(nu[i]), covariance_kappa=kappa)
        expected[key] = kappa
    bf._apply_autocorrelation_pooling()
    record = bf.autocorrelation_pooling
    assert record['floor'] == 'unfolded' and len(record['ensembles']) == 12
    for key in expected:
        var = gv.var(bf.avg_data[key.coupling][key.volume][key.mass]['wilson']['g2_p']['3.0'])
        assert np.isclose(var, bf.covariance_estimator_diagnostics[key]['pooled_variance_multiplier'])
        assert var >= 1 - 1e-12


def test_scale_mixture_interval_limits_and_variance():
    from betafn.processing.covariance_uncertainty import scale_mixture_interval, coverage_factor
    gauss = scale_mixture_interval([1., 2.], [np.inf, 1e9])
    assert abs(gauss['half_width_68.27'] - 1) < 0.01 and abs(gauss['half_width_95.45'] - 2) < 0.02
    heavy = scale_mixture_interval([1.], [6.])
    assert abs(heavy['mean_variance_ratio'] - 1) < 0.03
    # Heavy tails at fixed variance: narrower core, wider 95% interval.
    assert heavy['half_width_68.27'] < 1 < heavy['half_width_95.45'] / 2
    # Same ballpark as the Student-t factor for one source.
    assert abs(heavy['half_width_95.45'] - coverage_factor(6., .9545)) < 0.25
    with pytest.raises(ValueError):
        scale_mixture_interval([1.], [2.])


def test_final_covariance_estimation_interval_matches_ensemble_groups():
    from types import SimpleNamespace
    from betafn.statistical_budget import covariance_estimation_interval
    partition = SimpleNamespace(groups=(
        SimpleNamespace(kind='ensemble', label='ens A', attributes=(('covariance dof', '12.0'),)),
        SimpleNamespace(kind='ensemble', label='ens B', attributes=(('covariance dof', 'inf'),)),
        SimpleNamespace(kind='prior', label='prior', attributes=())))
    summary = dict(sources=[dict(name='ens A', variance=1.0), dict(name='ens B', variance=1.0),
                            dict(name='prior', variance=0.5), dict(name='w0 calibration', variance=0.2)])
    record = covariance_estimation_interval(summary, partition)
    assert record['matched_ensemble_sources'] == 1
    assert abs(record['bayesian_interval']['mean_variance_ratio'] - 1) < 0.02
    assert record['effective_dof'] > 12
    none = covariance_estimation_interval(dict(sources=[dict(name='prior', variance=1.)]), partition)
    assert none is None
