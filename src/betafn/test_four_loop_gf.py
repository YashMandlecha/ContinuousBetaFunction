"""Four-loop GF coefficient: normalization, theory objects, 4-loop matching, plots, prior figure."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import gvar as gv
import pytest
from scipy.special import zeta


@pytest.fixture(scope='module')
def engine():
    from betafn.toolkit_support import load_analysis_engine
    return load_analysis_engine(qcdevol_directory=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))


def test_note_normalization_matches_our_coefficients():
    from betafn._analysis_engine.theory import four_loop_gf
    # K = b3 - 2 c1 b2 + c1^2 b1 + b0 (4 c1^3 - 6 c1 c2) at nf=0 (note p. ii) with our c1, c2, MSbar b_j.
    c1 = 3*(52/9 + 22/3*np.log(2) - 3*np.log(3)); c2 = 9*27.9786
    b3 = 149753/6 + 3564*zeta(3)
    K = b3 - 2*c1*2857/2 + c1**2*102 + 11*(4*c1**3 - 6*c1*c2)
    assert K == pytest.approx(154099.889078, abs=1e-5)
    assert four_loop_gf.b3_gf(4) == (167122., 214.2)
    # Part A and Part B agree within the quoted sampling errors.
    for nf, (mean, se) in four_loop_gf.PART_B.items():
        assert abs(four_loop_gf.part_a_polynomial(nf) - mean) < 2*se + 300
    assert not four_loop_gf.available(1) and not four_loop_gf.available(4, 2)


def test_theory_objects_keep_three_coefficients_and_add_loop_four(engine):
    from betafn.perturbative import PerturbativeBetaFunction as Native
    theory, native = engine.PerturbativeBetaFunction(4), Native(4, 3)
    assert len(theory.coefficients) == 3 and len(native.b) == 3
    assert theory.max_loops == native.max_loops == 4
    x = np.linspace(0., 12., 7)
    for loops in (1, 2, 3, 4):
        assert np.allclose(theory(x, loops=loops), native(x, loops=loops), rtol=1e-13, atol=1e-15)
    assert theory.series(4)[3] == pytest.approx(167122./(16*np.pi**2)**4, rel=1e-14)
    assert np.allclose(theory(x, loops=4) - theory(x, loops=3), -theory.four_loop_coefficient*x**5)
    assert engine.PerturbativeBetaFunction(1).max_loops == 3
    with pytest.raises(Exception):
        engine.PerturbativeBetaFunction(1)(1., loops=4)


def test_four_loop_matching_is_exact_and_remainders_consistent(engine):
    from betafn._analysis_engine.fitting.compactified import taylor_matrix
    theory = engine.PerturbativeBetaFunction(4)
    model = engine.CompactifiedPolynomialModel(degree=7, pole_scale=8., matching_loops=4,
                                               four_loop_coefficient=theory.four_loop_coefficient)
    p = np.random.default_rng(3).normal(0, 1e-3, model.parameter_count)
    b = model.coefficients(theory.coefficients, p)
    assert np.allclose((taylor_matrix(8., 1, 8)@b)[:4], theory.series(4), rtol=1e-12, atol=0)
    u = np.array([.3, 2., 9.])
    beta = model.evaluate(u, theory.coefficients, p)
    b0, b1, b2 = theory.coefficients
    assert np.allclose(model.remainder(u, theory.coefficients, p), (beta/u**2 + b0 + b1*u)/u**2, rtol=1e-10)
    assert np.allclose(model.third_remainder(u, theory.coefficients, p), (beta + b0*u**2 + b1*u**3 + b2*u**4)/u**5, rtol=1e-9)
    assert model.third_remainder(np.array([1e-7]), theory.coefficients, p)[0] == pytest.approx(-theory.four_loop_coefficient, rel=1e-4)
    for bad in (dict(matching_loops=4), dict(matching_loops=3, four_loop_coefficient=1e-4)):
        with pytest.raises(Exception):
            engine.CompactifiedPolynomialModel(degree=7, **bad)


def _synthetic(engine, matching_loops):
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
            beta = truth.evaluate(np.array([x]), theory.coefficients, np.array([-.02, .01]))[0] + .01/t
            bf.iv_fits[bare]['g2']['wilson']['c'][str(t)] = {'intercept': gv.gvar(x, .0001)}
            bf.iv_fits[bare]['beta']['wilson']['c'][str(t)] = {'intercept': gv.gvar(beta, .002)}
    cfg = make_joint_configuration(engine, windows=((3, 5),), time_spacing=1., degrees=(5,), prior_mode='fixed',
                                   matching_loops=matching_loops, cutoff_coupling_powers=(0,),
                                   operators=('c',), model_averaging=False)
    return bf, cfg, run_joint_analysis(bf, engine, cfg, flow='wilson', operators=('c',), couplings=tuple(bf.iv_fits))


def test_joint_fit_with_four_matched_loops_and_prior_figure(engine, tmp_path):
    from betafn.toolkit_analysis import check_four_loop_matching
    from betafn.compactified_diagnostics import prior_coordinate_table, write_prior_coordinate_figure
    _, cfg, result = _synthetic(engine, 4)
    member = result.curves[0].members[0]
    assert member.bound.model.continuum.matching_loops == 4
    assert member.evidence.means[:2] == pytest.approx([-.02, .01], abs=3e-3)
    with pytest.raises(ValueError, match='b3'):
        check_four_loop_matching(cfg, engine.PerturbativeBetaFunction(0))
    table, _ = write_prior_coordinate_figure(result, tmp_path, show=False)
    assert table['coordinate'].iloc[0] == '5-loop' and table['four_loop_theory_z'].isna().all()
    assert (tmp_path/'compactified_prior_vs_fit.pdf').exists()
    _, _, three = _synthetic(engine, 3)
    t3 = prior_coordinate_table(three)
    model = three.curves[0].members[0].bound.model.continuum
    assert t3['coordinate'].tolist()[:2] == ['4-loop', 'w^4']
    assert t3['four_loop_theory_z'].iloc[0] == pytest.approx(
        engine.PerturbativeBetaFunction(4).four_loop_coefficient/model.prior_scales()[0])
    # Prior units: z = (Taylor a3)/sigma, reproduced from the raw coefficients.
    from betafn._analysis_engine.fitting.compactified import taylor_matrix
    theta = np.asarray(three.curves[0].members[0].evidence.means[:model.parameter_count])
    a = taylor_matrix(8., 1, 6)@model.coefficients(three.theory.coefficients, theta)
    assert t3['posterior_mean_over_prior_sd'].iloc[0] == pytest.approx(a[3]/model.prior_scales()[0], rel=1e-9)


def test_overlays_draw_the_four_loop_curve(engine):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from betafn.perturbative import PerturbativeBetaFunction
    from betafn.nf4_notebook_plots import overlay_perturbative
    fig, ax = plt.subplots(); ax.set_xlim(0, 10); ax.set_ylim(-1, 0)
    overlay_perturbative(ax, PerturbativeBetaFunction(4, 3))
    labels = [line.get_label() for line in ax.lines]
    assert labels[-1] == '4-loop GF (prelim.)' and len(labels) == 4
    from betafn._analysis_engine.plotting._perturbative import known_loops, loop_label
    assert known_loops(engine.PerturbativeBetaFunction(4), (1, 2, 3, 4)) == (1, 2, 3, 4)
    assert known_loops(engine.PerturbativeBetaFunction(1), (1, 2, 3, 4)) == (1, 2, 3)
    assert loop_label(4) == '4-loop (prelim.)'
    plt.close(fig)
