"""19 Dec 2026 ansatz updates: massive NNLO (D2 all flavours, mixed D11), the
flow-energy bound, cutoff (2,3,4) with four-loop matching, fast report."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import gvar as gv
import pytest


@pytest.fixture(scope='module')
def engine():
    from betafn.toolkit_support import load_analysis_engine
    return load_analysis_engine(qcdevol_directory=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))


def _polarization_reference(rho):
    import mpmath as mp
    mp.mp.dps = 30
    r = mp.mpf(rho)
    return float(4*mp.quad(lambda x: x*(1-x)*mp.log(1+r/(x*(1-x))), [0, mp.mpf('0.5'), 1]))


def test_polarization_closed_form_matches_high_precision_quadrature():
    from betafn._analysis_engine.theory.flow_matching import massive_polarization
    rho = np.array([1e-10, 1e-6, 1e-3, .3, 1., 7., 99., 999., 1e3, 1e4, 1e9])
    got = massive_polarization(rho)
    want = np.array([_polarization_reference(r) for r in rho])
    assert np.max(np.abs(got/want-1)) < 1e-10
    with pytest.raises(ValueError):
        massive_polarization(np.array([0.]))


def test_nlo_normalization_and_mixed_terms_against_adaptive_quadrature():
    from scipy import integrate
    from betafn._analysis_engine.theory.flow_matching import (
        massive_polarization, mixed_mass_sum, smooth_shape)
    shape = smooth_shape()
    for z in (.05, .3, 1., 2.5):
        # D1 = int y e^-y dPi equals the code's -(2/3) omega up to its fixed-order quadrature.
        d1 = integrate.quad(lambda s: np.exp(2*s-np.exp(s))*massive_polarization(np.array([2*z/np.exp(s)]))[0],
                            -60, 6, limit=500, epsabs=1e-14, epsrel=1e-12)[0]
        assert d1 == pytest.approx(-(2/3)*float(shape(np.array([z]))[0]), rel=1e-4)

    def d11(z1, z2):
        f = lambda s: (np.exp(2*s-np.exp(s))*massive_polarization(np.array([2*z1/np.exp(s)]))[0]
                       * massive_polarization(np.array([2*z2/np.exp(s)]))[0])
        return 2*integrate.quad(f, -60, 6, limit=500, epsabs=1e-15, epsrel=1e-12)[0]
    z = np.array([[.5, 1.4], [.004, .01], [3e-6, 1e-5], [3e-6, 1e-5]])
    expected = [sum(d11(z[q, k], z[r, k]) for q in range(4) for r in range(q+1, 4)) for k in range(2)]
    assert mixed_mass_sum(z) == pytest.approx(expected, rel=1e-10)
    # A single massive flavour has no mixed term.
    assert mixed_mass_sum(np.array([[.5], [1e-12]]))[0] == pytest.approx(0., abs=1e-10)


def test_e20_continuation_is_smooth_and_equals_the_table_on_its_support():
    from betafn._analysis_engine.chiral_scale.api import EnergyCoefficients
    from betafn._analysis_engine.theory.flow_constants import C20
    table = EnergyCoefficients.bundled()
    low = table.domain[0]
    inside = np.geomspace(low, 2., 25)
    assert np.array_equal(table.e20_extended(inside), table.e20_vector(inside))
    h = 1e-9*low
    assert table.e20_extended(np.array([low-h]))[0] == pytest.approx(table.e20_vector(np.array([low]))[0], abs=1e-8)
    left = (table.e20_extended(np.array([low-h]))[0]-table.e20_extended(np.array([low-1e-6*low]))[0])/(1e-6*low-h)
    right = (table.e20_vector(np.array([low*(1+1e-6)]))[0]-table.e20_vector(np.array([low]))[0])/(1e-6*low)
    assert left == pytest.approx(right, rel=1e-3)
    tiny = table.e20_extended(np.array([1e-12, 1e-6, 1e-5]))-C20
    assert np.all(np.abs(tiny) < 5e-3) and abs(tiny[0]) < 1e-7  # ~ z ln^2 z -> 0
    with pytest.raises(Exception):
        table.e20_extended(np.array([0.]))


def test_massive_correction_keeps_charm_and_adds_light_and_mixed_nnlo():
    from betafn._analysis_engine.chiral_scale.api import EnergyCoefficients
    from betafn._analysis_engine.chiral_scale._constants import MC, RATIO, LIGHT_OVER_STRANGE
    from betafn._analysis_engine.theory.flow_matching import (
        massive_energy_correction, smooth_running, smooth_shape)
    from betafn._analysis_engine.theory.flow_constants import B0, C20, HBARC_GEV_FM
    rg, shape, table = smooth_running(), smooth_shape(), EnergyCoefficients.bundled()
    times = np.array([.008, .012, .016, .020])
    a, a3, xi = np.array([.027, .030, .033, .036]), .02, 2.
    L = np.euler_gamma+np.log(xi*xi/4)
    m = massive_energy_correction(a, a3, times, mc=MC, ratio=RATIO, light_over_strange=LIGHT_OVER_STRANGE,
                                  xi=xi, order=2, rg=rg, shape=shape, table=table, logarithm=L)
    # The earlier one-heavy formula, unchanged for charm.
    charm = MC*np.exp(rg.H(np.log(a))-rg.H(np.log(a3)))
    zc = times*(charm/HBARC_GEV_FM)**2
    d1c = -(2/3)*shape(zc)
    old = 16*np.pi**2*a**3*(table.e20_vector(zc)-C20
                            + 2*(16/3+4*np.log(xi**2/(8*zc)))*zc*(-2/3)*shape.derivative(zc)+2*B0*d1c*L)
    assert m['mass_nnlo_charm'] == pytest.approx(old, rel=1e-13)
    assert m['mass_nnlo'] == pytest.approx(m['mass_nnlo_charm']+m['mass_nnlo_light']+m['mass_nnlo_mixed'], rel=1e-13)
    assert np.all(m['mass_nnlo_mixed'] > 0) and np.all(m['mass_nnlo_light'] > 0)
    # Light and mixed terms are corrections to the charm term, not a reorganization.
    assert np.all(m['mass_nnlo_light'] < .2*m['mass_nnlo_charm'])
    assert np.all(m['mass_nnlo_mixed'] < .02*m['mass_nnlo_charm'])
    nlo = massive_energy_correction(a, a3, times, mc=MC, ratio=RATIO, light_over_strange=LIGHT_OVER_STRANGE,
                                    xi=xi, order=1, rg=rg, shape=shape, table=table, logarithm=L)
    assert np.all(nlo['mass_nnlo'] == 0) and nlo['delta'] == pytest.approx(m['mass_nlo'], rel=1e-14)


def test_report_formats_errors_like_gvar():
    from betafn._analysis_engine.strong_coupling.api import _covariance
    x = gv.gvar([1.2, 3.4], [[.01, .002], [.002, .04]])
    values = (x[0], x[1], x[0]*x[1], x[1]-x[0])
    sd = np.sqrt(np.diag(_covariance(values)))
    display = gv.gvar_factory()
    assert [str(display(float(gv.mean(v)), float(s))) for v, s in zip(values, sd)] == [str(v) for v in values]


def _synthetic(engine, **options):
    from betafn import BetaFunction
    from betafn.toolkit_analysis import make_joint_configuration, run_joint_analysis
    bf = BetaFunction(nf=4)
    bf.infinite_volume.model = SimpleNamespace(evaluate=lambda _, p: p['intercept'])
    theory = engine.PerturbativeBetaFunction(4)
    truth = engine.CompactifiedPolynomialModel(degree=5, pole_scale=8., matching_loops=4,
                                               four_loop_coefficient=theory.four_loop_coefficient)
    for j, x in enumerate(np.linspace(1, 17, 10)):
        bare = f'{j+7}p00'
        bf.iv_fits[bare] = {kind: {'wilson': {'c': {}}} for kind in ('g2', 'beta')}
        for t in (3., 4., 5.):
            beta = (truth.evaluate(np.array([x]), theory.coefficients, np.array([-.02, .01]))[0]
                    + 1e-4*(x/8)**2*(1+.3*x/8)/t)  # an O(g^4) artifact
            bf.iv_fits[bare]['g2']['wilson']['c'][str(t)] = {'intercept': gv.gvar(x, .0001)}
            bf.iv_fits[bare]['beta']['wilson']['c'][str(t)] = {'intercept': gv.gvar(beta, .002)}
    cfg = make_joint_configuration(engine, windows=((3, 5),), time_spacing=1., degrees=(5,),
                                   operators=('c',), model_averaging=False, **options)
    return run_joint_analysis(bf, engine, cfg, flow='wilson', operators=('c',), couplings=tuple(bf.iv_fits))


def test_baseline_beta_fit_settings_four_loops_cutoff_234_and_flow_energy_bound(engine):
    from betafn._analysis_engine.lambda_parameter import ContinuumBetaFunctions
    from betafn.compactified_diagnostics import flow_energy_bound_check
    result = _synthetic(engine, matching_loops=4, cutoff_coupling_powers=(2, 3, 4),
                        prior_mode='empirical_bayes', prior_basis='hybrid')
    member = result.curves[0].members[0]
    assert member.bound.model.continuum.matching_loops == 4
    assert member.bound.model.artifacts.coupling_powers == (2, 3, 4)
    functions = ContinuumBetaFunctions.from_joint(result, uv_region='all', minimum_uv_loops=2)
    table = flow_energy_bound_check(functions, points=21)
    assert len(table) == 1
    row = table.iloc[0]
    assert row['measured_domain_ok'] and row['asymptote_ok']
    assert row['minimum_ratio'] > -2 and np.isfinite(row['asymptotic_slope_central'])
    # beta(u)/u from the table is the continuum curve divided by u.
    u = row['coupling_at_minimum']
    curve = functions.curves[0]
    assert row['minimum_ratio'] == pytest.approx(float(gv.mean(curve.evaluate(np.array([u]))[0]))/u, rel=1e-12)


def test_rundec_report_record_and_scalar_summary_fast_paths_match_gvar():
    from betafn.toolkit_support import load_rundec
    load_rundec(Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages'))
    from betafn._analysis_engine.strong_coupling import (StrongCouplingInputs, SmearingRadius,
                                                         InputCovarianceComponent)
    from betafn._analysis_engine.lambda_parameter import BlindedValue
    from betafn.full_strong_coupling import RunDecStrongCouplingCalculation
    from betafn.statistical_budget import scalar_source_summary, _same_fluctuation
    x = gv.gvar([1., .9], [[4e-4, 1e-4], [1e-4, 9e-4]])
    inputs = StrongCouplingInputs(BlindedValue(.5*x[0], 'MSbar', 'synthetic', 'sqrt(8t0)'),
        SmearingRadius(.4*x[1], 'sqrt(8*t0)'), 'sqrt(8*t0)', gv.gvar(4.195, .014),
        provenance=('Synthetic correlated inputs',))
    result = RunDecStrongCouplingCalculation().run(inputs)
    lines = result.report().splitlines()
    shown = (inputs.radius.fm, result.alpha_s_mz.value, result.alpha_s_mz_direct.value,
             result.value('alpha_s_complex_pole').value, result.value('alpha_s_complex_pole_direct').value,
             result.route_difference.value)
    text = '\n'.join(lines)
    for value in shown:
        assert str(value) in text   # identical to gvar's own formatting
    record = result.to_record()
    expected = gv.evalcov([p.value for p in result.predictions])
    assert np.allclose(record['covariance'], expected, rtol=1e-9, atol=1e-18)
    assert record['report'] == text
    budget = result.error_budget(perturbative_checks=False).to_record()
    C = np.asarray(inputs.to_record()['covariance'])
    parts = (InputCovarianceComponent('a', 'statistical', C*.25), InputCovarianceComponent('b', 'model', C*.75))
    slow = scalar_source_summary(result.alpha_s_mz.value, parts, budget['jacobian'], label='alpha')
    fast = scalar_source_summary(result.alpha_s_mz.value, parts, budget['jacobian'], label='alpha',
                                 inputs=inputs.values)
    assert fast['propagated_sd'] == pytest.approx(slow['propagated_sd'], rel=1e-6)
    assert fast['statistical_sd'] == pytest.approx(slow['statistical_sd'], rel=1e-12)
    # A wrong jacobian fails the derivative identity, falls back to gvar's variance
    # and then fails the source closure instead of being accepted silently.
    with pytest.raises(ValueError, match='does not close'):
        scalar_source_summary(result.alpha_s_mz.value, parts, np.asarray(budget['jacobian'])*1.1,
                              label='alpha', inputs=inputs.values)
    assert _same_fluctuation(inputs.values[0], .5*x[0]) and not _same_fluctuation(inputs.values[0], .5*x[1])


def _old_cache_check(outputs, groups, averages):
    """The pre-19-Dec-evening per-output gvar route, verbatim in substance."""
    from scipy import sparse
    from betafn._analysis_engine.strong_coupling.graph import _sparse
    from betafn._analysis_engine.fitting.source_covariance import source_covariance
    responses = []; centered_groups = []
    for g in groups:
        indices = np.unique(np.concatenate([_sparse(v)[0] for v in g]))
        rows = []; cols = []; data = []
        for i, v in enumerate(g):
            ix, d = _sparse(v); rows.extend([i]*len(ix)); cols.extend(np.searchsorted(indices, ix)); data.extend(d)
        D = sparse.csr_matrix((data, (rows, cols)), shape=(len(g), len(indices)))
        norm = np.sqrt(np.asarray(D.multiply(D).sum(axis=1)).ravel()); norm = np.where(norm > 0, norm, 1.)
        B = sparse.diags(1/norm)@D
        inverse = np.linalg.pinv((B@B.T).toarray(), rcond=1e-13, hermitian=True)
        response = np.empty((len(outputs), len(g)))
        for i, v in enumerate(outputs):
            ix, d = _sparse(v); where = np.searchsorted(indices, ix)
            ok = where < len(indices); ok[ok] &= indices[where[ok]] == ix[ok]
            row = sparse.csr_matrix((d[ok], (np.zeros(np.count_nonzero(ok), int), where[ok])), shape=(1, len(indices)))
            response[i] = np.asarray((row@B.T).toarray())[0]@inverse/norm
        centered_groups.append(np.asarray(g, dtype=object)-gv.mean(g)); responses.append(response)
    kept = {}
    for i, output in enumerate(outputs):
        residual = output
        for response, centered in zip(responses, centered_groups): residual = residual-response[i]@centered
        if i in set(averages): kept[i] = residual
        elif float(gv.var(residual)) > 2e-8*max(float(gv.var(output)), 1e-300):
            raise ValueError('Fitted member has residual sources not represented by cache inputs')
    return responses, np.asarray(gv.sdev(outputs))**2, source_covariance(tuple(kept[i] for i in averages))


def _cache_problem(seed=3, extra=False):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(12, 12)); data = gv.gvar(rng.normal(size=12), A@A.T/12)  # one correlated block
    coordinates = tuple(np.exp(.1*data[:6]) + data[6:9].sum()*np.arange(6)/10)       # derived, correlated
    second = tuple(gv.gvar(np.ones(3), [[.01, .002, 0], [.002, .02, .001], [0, .001, .03]]))  # independent block
    masses = tuple(gv.gvar([1.27, .093], [.02, .001]))
    groups = (coordinates, second, masses)
    inputs = np.array(coordinates + second + masses, dtype=object)
    members = [sum(c*x for c, x in zip(rng.normal(size=len(inputs)), inputs)) for _ in range(7)]
    mixture = gv.gvar(np.zeros(4), np.ones(4))                                         # outside the inputs
    averages = [len(members), len(members)+1]
    outputs = members + [sum(members[:3])/3 + .01*mixture[0], sum(members[3:])/4 + .02*mixture[1]+.01*mixture[2]]
    if extra:
        outputs[2] = outputs[2] + 1e-2*gv.gvar(0, 1)  # a fitted member with an unrepresented source
    return outputs, groups, averages


def test_fast_cache_response_pass_equals_the_per_output_gvar_route():
    from betafn.chiral_scale_cache import _linear_responses
    outputs, groups, averages = _cache_problem()
    old_responses, old_variance, old_noise = _old_cache_check(outputs, groups, averages)
    responses, covariances, variance, noise = _linear_responses(outputs, groups, averages, lambda m: None,
                                                                chunk_bytes=8*40*3)  # several chunks
    for a, b in zip(responses, old_responses):
        assert np.allclose(a, b, rtol=1e-10, atol=1e-12)
    assert np.allclose(variance, old_variance, rtol=1e-10, atol=0)
    assert np.allclose(noise, old_noise, rtol=1e-9, atol=1e-15)
    closure = sum(np.einsum('ij,jk,ik->i', A, C, A) for A, C in zip(responses, covariances))
    closure[averages] += np.diag(noise)
    assert np.allclose(closure, variance, rtol=1e-8)  # independent groups: the cache's closure holds
    bad = _cache_problem(extra=True)
    with pytest.raises(ValueError, match='residual sources'):
        _old_cache_check(*bad)
    with pytest.raises(ValueError, match='residual sources'):
        _linear_responses(*bad, lambda m: None)


def test_fast_block_decomposition_is_bit_identical_to_gvar():
    """The engine's port of gv.evalcov_blocks(compress=True) must stay bit-identical
    (it feeds every source covariance, including the chiral-cache fingerprint)."""
    from betafn._analysis_engine.fitting.model_average import _evalcov_blocks_compressed as fast

    def same(a, b):
        return len(a) == len(b) and all(
            np.array_equal(i1, i2) and np.array_equal(c1, c2) and c1.dtype == c2.dtype and i1.dtype == i2.dtype
            for (i1, c1), (i2, c2) in zip(a, b))
    rng = np.random.default_rng(11)
    for trial in range(25):
        f = gv.gvar_factory()
        n1 = int(rng.integers(0, 200))
        pieces = [f(np.zeros(n1), rng.uniform(.1, 1, n1))] if n1 else []
        for _ in range(int(rng.integers(0, 5))):
            m = int(rng.integers(2, 15)); A = rng.normal(size=(m, m)); C = A@A.T
            if rng.random() < .4:
                C[:m//2, m//2:] = 0; C[m//2:, :m//2] = 0
            pieces.append(f(np.zeros(m), C))
        prims = np.concatenate(pieces) if pieces else np.array([f(0, 1)])
        deps = gv.reassemble(gv.disassemble(gv.dependencies(list(prims), all=True)), cov=prims[0].cov)
        rng.shuffle(deps)
        for arr in (deps, deps[:1], deps[:2]):
            assert same(gv.evalcov_blocks(arr, compress=True), fast(arr))
    x = gv.gvar(np.zeros(50), np.ones(50))
    derived = np.array([x[i]+x[i+1] for i in range(0, 48, 3)]+[x[49]])
    assert same(gv.evalcov_blocks(derived, compress=True), fast(derived))
