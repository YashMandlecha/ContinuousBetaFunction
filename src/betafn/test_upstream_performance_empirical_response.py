# Adapted from Curtis Taylor Peterson, GradientFlowRGToolkit 5d07b1d; MIT, see _analysis_engine/LICENSE.
"""Empirical-prior response checked against independent complete estimator refits.

No collaboration data: the truth is a synthetic compactified polynomial with
known coefficients. The sampling covariance is held fixed in both calculations.
"""
from dataclasses import replace

import gvar as gv
import numpy as np
import pytest

import betafn._analysis_engine as gf
from betafn._analysis_engine.fitting.compactified import CompactifiedPolynomialModel
from betafn._analysis_engine.fitting.empirical_bayes import (
    _score_derivatives, general_scores, linearize, with_prior,
)
from betafn._analysis_engine.fitting.joint import BoundJointModel, JointProblem, solve_joint
from betafn._analysis_engine.fitting._uncorrelated_joint import solve_uncorrelated_joint


def example(latent: bool) -> JointProblem:
    theory = gf.PerturbativeBetaFunction(4).coefficients
    x = np.tile(np.linspace(.7, 9., 12), 3)
    times = np.repeat([3., 5., 8.], 12)
    model = gf.JointModel(CompactifiedPolynomialModel(degree=8, pole_scale=6.,
        prior_width=.05, prior_decay=.7, empirical_bayes=True), gf.CutoffPolynomial((0, 1), (1,)))
    bound = BoundJointModel(model, theory, 10.)
    parameters = np.r_[[.04, -.03, .02, -.015, .005, .003], [.002, -.001]]
    y = bound.evaluate(x, 1/times, parameters)+np.random.default_rng(8).normal(size=len(x))*.002
    sd = np.r_[np.full(len(x), .0001), np.full(len(x), .002)] if latent else np.full(len(x), .002)
    # A shared component tests that the correction uses the full covariance,
    # including x-y cross terms, rather than adding an independent variance.
    common = np.linspace(-.1, .1, len(sd))*sd
    covariance = np.diag(sd**2)+np.outer(common, common)
    return JointProblem(bound, x, times, np.r_[x, y] if latent else y, covariance,
                        gf.InterpolationFitOptions(coupling_errors=latent, tolerance=1e-12), gf.UncorrelatedFit())


@pytest.mark.parametrize('latent', [False, True])
def test_complete_refit_response_and_correlated_propagation(latent):
    problem = example(latent)
    fit = solve_joint(problem)
    assert not isinstance(fit, str), fit
    chosen = dict(fit.hyperparameters)
    assert chosen['hyperparameter_response_propagated'] == 1
    assert not chosen['prior_width_at_bound'] and not chosen['prior_decay_at_bound']
    fixed = with_prior(problem, prior_width=chosen['prior_width'], prior_decay=chosen['prior_decay'])
    conditional = solve_uncorrelated_joint(fixed)
    correction = fit.response-conditional.response
    assert np.linalg.norm(correction) > .01*np.linalg.norm(conditional.response)
    np.testing.assert_allclose(fit.prior_covariance, conditional.prior_covariance, rtol=1e-10)
    for seed in (12, 24):
        direction = np.random.default_rng(seed).normal(size=len(problem.means))*np.sqrt(np.diag(problem.covariance))
        epsilon = .003
        estimates = []
        for sign in (1, -1):
            means = problem.means+sign*epsilon*direction
            shifted = replace(problem, means=means,
                              x=means[:len(problem.x)] if latent else problem.x)
            result = solve_joint(shifted)
            assert not isinstance(result, str), result
            estimates.append(result.means)
        oracle = (estimates[0]-estimates[1])/(2*epsilon)
        # Existing Bruno--Sommer GN response is tangent, not the observed
        # nonlinear residual Hessian when x is fitted. At these small x errors
        # its difference from complete refits is below 0.2% in norm.
        assert np.linalg.norm(fit.response@direction-oracle) < (.002 if latent else 2e-5)*np.linalg.norm(oracle)
    C = problem.covariance
    total = fit.response@C@fit.response.T
    cross = conditional.response@C@correction.T+correction@C@conditional.response.T
    expected = conditional.response@C@conditional.response.T+correction@C@correction.T+cross
    np.testing.assert_allclose(total, expected, rtol=1e-11, atol=1e-18)
    assert np.linalg.norm(cross) > 1e-5*np.linalg.norm(total)
    # GVar ancestry supplies exactly the same covariance with observed inputs.
    data = gv.gvar(problem.means, C)
    coefficients = fit.means+fit.response@(data-gv.mean(data))
    np.testing.assert_allclose(gv.evalcov(np.r_[coefficients, data])[:len(fit.means), len(fit.means):],
                               fit.response@C, rtol=1e-10, atol=1e-17)


def test_score_residual_gradient_against_finite_differences():
    problem = example(False)
    fit = solve_joint(problem)
    chosen = dict(fit.hyperparameters)
    fixed = with_prior(problem, prior_width=chosen['prior_width'], prior_decay=chosen['prior_decay'])
    state = linearize(fixed, fit)
    model = fixed.bound.model.continuum
    _, response = _score_derivatives(state, model)
    direction = np.random.default_rng(44).normal(size=len(state.residual))
    step = 1e-5
    scores = []
    for sign in (1, -1):
        value, sd = general_scores(replace(state, residual=state.residual+sign*step*direction),
                                  model.prior_scales(), model.prior_log_derivatives())
        scores.append(value/sd)
    np.testing.assert_allclose(response@direction, (scores[0]-scores[1])/(2*step), rtol=2e-8, atol=1e-9)


def test_hybrid_response_with_active_bound_and_unused_decay():
    # The production-style one-Taylor-coefficient block has no Taylor-decay
    # direction. The other decay hits a bound in this synthetic example; since
    # 2026-12-24 the remaining widths are verified roots (KKT system), not a
    # least-squares minimum of nonzero scores.
    problem = example(False)
    model = problem.bound.model
    continuum = replace(model.continuum, prior_basis='hybrid', taylor_orders=1,
                        taylor_width=.001, prior_width=.05)
    problem = replace(problem, bound=replace(problem.bound, model=replace(model, continuum=continuum)))
    fit = solve_joint(problem)
    assert not isinstance(fit, str), fit
    chosen = dict(fit.hyperparameters)
    assert chosen['normalized_score_taylor_decay'] == 0
    assert chosen['prior_decay_at_bound'] == 1
    assert abs(chosen['normalized_score_taylor_width']) < 1e-6 and abs(chosen['normalized_score_prior_width']) < 1e-6
    direction = np.random.default_rng(12).normal(size=len(problem.means))*np.sqrt(np.diag(problem.covariance))
    estimates = []
    epsilon = .003
    for sign in (1, -1):
        shifted = solve_joint(replace(problem, means=problem.means+sign*epsilon*direction))
        assert not isinstance(shifted, str), shifted
        assert dict(shifted.hyperparameters)['prior_decay_at_bound'] == 1
        estimates.append(shifted.means)
    oracle = (estimates[0]-estimates[1])/(2*epsilon)
    assert np.linalg.norm(fit.response@direction-oracle) < .002*np.linalg.norm(oracle)


def test_all_active_hyperparameters_have_zero_local_adaptation():
    # The upstream dataset's assumed all-active optimum is not the local
    # estimator's optimum, before or after this performance port. Exercise the
    # declared active-set branch explicitly; do not change optimizer policy.
    from betafn._analysis_engine.fitting.empirical_bayes import propagate_hyperparameters
    problem = example(False)
    values=dict(prior_width=1e-8,prior_decay=.02)
    fixed = solve_uncorrelated_joint(with_prior(problem, **values))
    fit=propagate_hyperparameters(problem,fixed,values,(True,True))
    np.testing.assert_allclose(fit.response, fixed.response, rtol=1e-12)


