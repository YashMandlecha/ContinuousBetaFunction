"""Neil–Sitison PPIC, Eq. (89), with optimally truncated NLO corrections.

Source: Neil and Sitison, Phys. Rev. D 109 (2024) 014510,
https://doi.org/10.1103/PhysRevD.109.014510, Eq. (89).

The model Jacobian is differentiated by gvar. Higher derivatives used only
for the information criterion are finite differences of that Jacobian, with
a step-halving check. These numerical gvars never leave the fitting worker.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg

from .interpolation_fit import NumericFitProblem, NumericFitSolution, _prediction_jacobian
from .polynomial import FitError


def nlo_ppic(
    problem: NumericFitProblem, solution: NumericFitSolution, observations: np.ndarray,
) -> tuple[float, int]:
    parameters = solution.parameters
    count = len(parameters)
    precision = linalg.cho_solve(linalg.cho_factor(problem.covariance), np.eye(len(problem.means)))

    def value_gradient(point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        value, jacobian = _prediction_jacobian(problem, point)
        return value, jacobian.T @ precision @ (value - problem.means)

    # H = Hessian(chi²/2). Retain residual-curvature terms here, since PPIC
    # explicitly uses the Laplace expansion of the posterior objective.
    steps = np.cbrt(np.finfo(float).eps)*np.maximum(1., np.abs(parameters))
    hessian = np.empty((count, count))
    for j, step in enumerate(steps):
        offset = np.eye(count)[j]*step
        hessian[:, j] = (value_gradient(parameters+offset)[1] - value_gradient(parameters-offset)[1])/(2*step)
    hessian = (hessian+hessian.T)/2
    try:
        covariance = linalg.cho_solve(linalg.cho_factor(hessian), np.eye(count))
        root = linalg.cholesky(covariance, lower=True)
    except linalg.LinAlgError as error:
        raise FitError('PPIC posterior Hessian is not positive definite') from error
    value, gradient = value_gradient(parameters)
    sample_precision = precision/len(observations)
    residuals = value-observations
    gradients = 2*residuals @ sample_precision @ solution.prediction_jacobian
    base_trace = 2*np.trace(solution.prediction_jacobian.T @ sample_precision
                            @ solution.prediction_jacobian @ covariance)

    def corrections(step: float) -> np.ndarray:
        laplacian_value = np.zeros(len(value))
        laplacian_gradient = np.zeros(count)
        for direction in root.T:
            plus, grad_plus = value_gradient(parameters+step*direction)
            minus, grad_minus = value_gradient(parameters-step*direction)
            laplacian_value += (plus-2*value+minus)/step**2
            laplacian_gradient += (grad_plus-2*gradient+grad_minus)/step**2
        traces = base_trace + 2*residuals @ sample_precision @ laplacian_value
        # T_abc=chi²_,abc/6, Sigma2_abcd=3 Sigma_ab Sigma_cd.
        # The contracted vector T:Sigma2 is Sigma @ laplacian(gradient(chi²/2)).
        skew = covariance @ laplacian_gradient
        return (.125*np.einsum('ia,ab,ib->i', gradients, covariance, gradients)
                - .25*traces + .25*gradients @ skew)

    coarse, fine = corrections(.004), corrections(.002)
    if not np.all(np.isfinite(fine)) or not np.allclose(coarse, fine, rtol=5e-3, atol=2e-6):
        raise FitError('PPIC higher derivatives did not pass the step-halving check')
    keep = np.abs(fine) < 1
    score = solution.chi2 + 2*count - 2*np.log1p(fine[keep]).sum()
    return float(score), int(np.count_nonzero(~keep))
