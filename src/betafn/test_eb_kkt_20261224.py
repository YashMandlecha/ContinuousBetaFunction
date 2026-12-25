"""Empirical-Bayes hyperparameters: verified KKT solutions and the boundary-avoiding penalty.

Synthetic compactified-polynomial data with known coefficients; no collaboration data.
Before 2026-12-24 a least-squares minimum of the moment-equation scores was
accepted even when it was not a solution (real fits: scores of -0.3).
"""
import numpy as np
import pytest

import betafn._analysis_engine as gf
from betafn._analysis_engine.core.errors import ConfigurationError
from betafn._analysis_engine.fitting.compactified import CompactifiedPolynomialModel
from betafn._analysis_engine.fitting.empirical_bayes import KKT_TOLERANCE
from betafn._analysis_engine.fitting.joint import BoundJointModel, JointProblem, solve_joint

NONZERO = np.array([.04, -.03, .02, -.015, .005, .003])


def problem(free, penalty=None, decay_eb=False, means_shift=None):
    theory = gf.PerturbativeBetaFunction(4).coefficients
    x = np.tile(np.linspace(.7, 9., 12), 3)
    times = np.repeat([3., 5., 8.], 12)
    model = gf.JointModel(CompactifiedPolynomialModel(
        degree=8, pole_scale=6., prior_width=.05, prior_decay=1., empirical_bayes=True,
        empirical_bayes_decay=decay_eb, hyperparameter_penalty=penalty), gf.CutoffPolynomial((0, 1), (1,)))
    bound = BoundJointModel(model, theory, 10.)
    y = bound.evaluate(x, 1/times, np.r_[free, [.002, -.001]])+np.random.default_rng(8).normal(size=len(x))*.002
    if means_shift is not None:
        y = y+means_shift
    sd = np.full(len(x), .002)
    common = np.linspace(-.1, .1, len(sd))*sd
    return JointProblem(bound, x, times, y, np.diag(sd**2)+np.outer(common, common),
                        gf.InterpolationFitOptions(coupling_errors=False, tolerance=1e-12), gf.UncorrelatedFit())


def hyper(fit):
    assert not isinstance(fit, str), fit
    return dict(fit.hyperparameters)


def test_interior_solution_is_a_root():
    h = hyper(solve_joint(problem(NONZERO)))
    assert not h['prior_width_at_bound']
    assert abs(h['normalized_score_prior_width']) < KKT_TOLERANCE
    assert h['hyperparameter_boundary_solution'] == 0


def test_collapsing_width_is_reported_as_a_boundary_solution():
    # No free-coefficient signal: the unpenalized estimate switches the free
    # coefficients off. It must be the exact boundary KKT point, flagged.
    fit = solve_joint(problem(np.zeros(6)))
    h = hyper(fit)
    assert h['prior_width_at_bound'] == 1 and h['prior_width'] == pytest.approx(1e-8)
    assert h['normalized_score_prior_width'] < 0          # points out of the box
    assert h['hyperparameter_boundary_solution'] == 1


def test_gamma2_penalty_keeps_an_interior_width():
    fit = solve_joint(problem(np.zeros(6), penalty='gamma2'))
    h = hyper(fit)
    assert h['hyperparameter_penalty_gamma2'] == 1
    assert not h['prior_width_at_bound'] and h['prior_width'] > 1e-5
    assert abs(h['normalized_score_prior_width']) < KKT_TOLERANCE
    # With informative data the penalty widens, never narrows, the width.
    plain, penalized = (hyper(solve_joint(problem(NONZERO, penalty=p)))['prior_width'] for p in (None, 'gamma2'))
    assert penalized >= plain


def test_gamma2_response_matches_complete_refits():
    base = problem(NONZERO, penalty='gamma2')
    fit = solve_joint(base)
    hyper(fit)
    direction = np.random.default_rng(21).normal(size=len(base.means))*np.sqrt(np.diag(base.covariance))
    epsilon = .003
    estimates = [solve_joint(problem(NONZERO, penalty='gamma2', means_shift=s*epsilon*direction)).means
                 for s in (1, -1)]
    oracle = (estimates[0]-estimates[1])/(2*epsilon)
    assert np.linalg.norm(fit.response@direction-oracle) < 2e-3*np.linalg.norm(oracle)


def test_penalty_validation():
    with pytest.raises(ConfigurationError):
        CompactifiedPolynomialModel(degree=8, prior_width=.05, empirical_bayes=True, hyperparameter_penalty='flat')
    from betafn.toolkit_analysis import make_joint_configuration
    with pytest.raises(ValueError):
        make_joint_configuration(gf, windows=((2, 6),), degrees=(7,), prior_mode='fixed',
                                 hyperparameter_penalty='gamma2')


def hybrid_problem(free, *, eb_taylor, penalty, means_shift=None):
    theory = gf.PerturbativeBetaFunction(4).coefficients
    x = np.tile(np.linspace(.7, 9., 12), 3)
    times = np.repeat([3., 5., 8.], 12)
    model = gf.JointModel(CompactifiedPolynomialModel(
        degree=8, pole_scale=6., prior_basis='hybrid', taylor_orders=1, taylor_width=3e-4, taylor_decay=.5,
        prior_width=.05, prior_decay=1., empirical_bayes=True, empirical_bayes_decay=False,
        empirical_bayes_taylor=eb_taylor, hyperparameter_penalty=penalty), gf.CutoffPolynomial((0, 1), (1,)))
    bound = BoundJointModel(model, theory, 10.)
    y = bound.evaluate(x, 1/times, np.r_[free, [.002, -.001]])+np.random.default_rng(8).normal(size=len(x))*.002
    if means_shift is not None:
        y = y+means_shift
    sd = np.full(len(x), .002)
    return JointProblem(bound, x, times, y, np.diag(sd**2),
                        gf.InterpolationFitOptions(coupling_errors=False, tolerance=1e-12), gf.UncorrelatedFit())


def test_gamma2_is_refused_for_a_one_coefficient_width():
    # One coordinate: score -> -1 as the width grows, +1 cancels it, no maximum.
    with pytest.raises(Exception, match='improper'):
        fit = solve_joint(hybrid_problem(NONZERO, eb_taylor=True, penalty='gamma2'))
        if isinstance(fit, str):
            raise RuntimeError(fit)


def test_fixed_taylor_width_with_gamma2_on_the_coefficient_block():
    fit = solve_joint(hybrid_problem(NONZERO, eb_taylor=False, penalty='gamma2'))
    h = hyper(fit)
    assert 'taylor_width' not in h and 'normalized_score_taylor_width' not in h
    assert abs(h['normalized_score_prior_width']) < KKT_TOLERANCE and not h['prior_width_at_bound']
    base = hybrid_problem(NONZERO, eb_taylor=False, penalty='gamma2')
    direction = np.random.default_rng(5).normal(size=len(base.means))*np.sqrt(np.diag(base.covariance))
    epsilon = .003
    estimates = [solve_joint(hybrid_problem(NONZERO, eb_taylor=False, penalty='gamma2',
                                            means_shift=s*epsilon*direction)).means for s in (1, -1)]
    oracle = (estimates[0]-estimates[1])/(2*epsilon)
    assert np.linalg.norm(fit.response@direction-oracle) < 2e-3*np.linalg.norm(oracle)


def test_empirical_bayes_taylor_validation():
    with pytest.raises(ConfigurationError):
        CompactifiedPolynomialModel(degree=8, pole_scale=6., prior_width=.05, empirical_bayes=True,
                                    empirical_bayes_taylor=False)  # 'w' basis has no Taylor block


def test_one_dimensional_bracketing_finds_and_selects_all_solutions():
    from betafn._analysis_engine.fitting.empirical_bayes import _one_dimensional
    # Integrated estimating function with two local maxima (v=1 lower, v=4 higher).
    def F_prime(v):
        return (-2*(v-1)*np.exp(-(v-1)**2) - 4*(v-4)*np.exp(-(v-4)**2))
    raw = lambda z: (np.array([F_prime(z[0])]), np.array([1.]))
    z, count = _one_dimensional(0, np.array([0.]), np.array([-5.]), np.array([8.]), raw)
    assert count == 2
    assert z[0] == pytest.approx(4., abs=1e-3)
    # Monotone decreasing score everywhere: the only admissible point is the lower bound.
    z, count = _one_dimensional(0, np.array([0.]), np.array([-5.]), np.array([8.]),
                                lambda z: (np.array([-1.-z[0]**2]), np.array([1.])))
    assert count == 1 and z[0] == -5.
