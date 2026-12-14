"""Joint (x,beta) Gaussian fits; only numeric sensitivities cross process boundaries.

Sources. Same joint (x, beta) Gaussian fit as fitting/joint.py: Bruno and Sommer, Comput.
Phys. Commun. 285 (2023) 108643, https://doi.org/10.1016/j.cpc.2022.108643, Appendix A
(response); Branch, Coleman and Li, SIAM J. Sci. Comput. 21 (1999) 1–23 (TRF solver);
rational interpolation in g²: Hasenfratz, Peterson, van Sickle and Witzel, Phys. Rev. D 108
(2023) 014502, Eq. (7).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .covariance import FitQuality

import gvar as gv
import numpy as np
from scipy import linalg, optimize
from scipy.stats import chi2

from .polynomial import FitError
from .interpolation_models import BoundInterpolationModel, RationalModel


@dataclass(frozen=True)
class InterpolationFitOptions:
    coupling_errors: bool = True
    maximum_evaluations: int = 2000
    tolerance: float = 1e-10

    def __post_init__(self) -> None:
        if not isinstance(self.coupling_errors, bool):
            raise ValueError("coupling_errors must be bool")
        if isinstance(self.maximum_evaluations, bool) or not isinstance(self.maximum_evaluations,int) or self.maximum_evaluations < 1:
            raise ValueError("maximum_evaluations must be a positive integer")
        if not np.isfinite(self.tolerance) or not 1e-14 <= self.tolerance < 1e-2:
            raise ValueError("tolerance must lie in [1e-14, 1e-2)")


@dataclass(frozen=True)
class NumericFitProblem:
    bound: BoundInterpolationModel
    x: np.ndarray
    means: np.ndarray
    covariance: np.ndarray
    options: InterpolationFitOptions


@dataclass(frozen=True)
class NumericFitSolution:
    parameters: np.ndarray
    sensitivity: np.ndarray
    covariance: np.ndarray
    prediction: np.ndarray
    prediction_jacobian: np.ndarray
    chi2: float
    dof: int
    q_value: float | None
    covariance_condition: float
    design_condition: float
    evaluations: int
    prior_factor: np.ndarray | None = None
    quality: FitQuality | None = None


def _prediction(problem: NumericFitProblem, parameters: np.ndarray) -> np.ndarray:
    count = problem.bound.parameter_count
    x = parameters[count:]*problem.bound.scale if problem.options.coupling_errors else problem.x
    beta = problem.bound.evaluate(x,parameters[:count])
    return np.concatenate((x,beta)) if problem.options.coupling_errors else np.asarray(beta)


def _prediction_jacobian(problem: NumericFitProblem, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Scratch derivatives must not append primaries to the process-wide store.
    # This private factory dies with the numerical Jacobian, in workers too.
    local = gv.gvar_factory()(parameters,np.ones(len(parameters)))
    output = _prediction(problem,local)
    return np.asarray(gv.mean(output),dtype=float), np.asarray(gv.deriv(output,local),dtype=float)


def whitening(covariance: np.ndarray) -> tuple[np.ndarray, float]:
    if not np.all(np.isfinite(covariance)) or np.any(np.diag(covariance) <= 0):
        raise FitError("fit covariance must have finite, positive variances")
    errors = np.sqrt(np.diag(covariance))
    correlation = covariance/errors[:,None]/errors[None,:]
    eigenvalues = linalg.eigvalsh(correlation)
    if eigenvalues[0] <= len(errors)*np.finfo(float).eps*eigenvalues[-1]:
        raise FitError("singular joint fit covariance; no regularization is applied")
    root = linalg.cholesky(correlation,lower=True)
    return linalg.solve_triangular(root,np.diag(1/errors),lower=True), float(eigenvalues[-1]/eigenvalues[0])


def solve_interpolation(problem: NumericFitProblem) -> NumericFitSolution | str:
    try:
        from .compactified import CompactifiedPolynomialModel
        base=problem.bound.base.model
        if isinstance(base,CompactifiedPolynomialModel) and (base.prior_width is not None or base.prior_basis=='smooth'):
            if problem.bound.model is not base:
                raise FitError('regularized sequential fits require an unwrapped compactified model')
            from ._regularized_interpolation import solve_regularized_interpolation
            return solve_regularized_interpolation(problem)
        from .gaussian_process import GaussianProcessRemainder
        if isinstance(problem.bound.model, GaussianProcessRemainder):
            raise FitError("the Gaussian-process remainder is a joint (continuum) stage model; "
                           "fixed-time interpolation has no cutoff coordinate for it")
        n, k = len(problem.x), problem.bound.parameter_count
        # Uncertain x supplies n observations AND n latent fit coordinates.
        # With flat model-parameter priors the residual dof is n-k in either mode.
        if n <= k:
            raise FitError(f"model requires at least {k+1} bare couplings for positive degrees of freedom; "
                           f"found {n}, model parameters={k}, dof={n-k}")
        if n < 2 or np.ptp(problem.x) <= 0 or not np.all(np.isfinite(problem.means)):
            raise FitError("interpolation requires at least two distinct finite coupling coordinates")
        transform, condition = whitening(problem.covariance)
        initial = problem.bound.initial(problem.x,problem.means[-n:])
        if problem.options.coupling_errors:
            initial = np.concatenate((initial,problem.x/problem.bound.scale))
        lower, upper = np.full(len(initial),-np.inf), np.full(len(initial),np.inf)
        base = problem.bound.base
        if isinstance(base.model,RationalModel):
            base_count = base.parameter_count
            free = base_count-base.model.denominator_degree
            if base.model.denominator_basis == "positive-bernstein":
                lower[free:base_count], upper[free:base_count] = -30., 30.
            if base.model.strong_sign is not None:
                lower[free-1], upper[free-1] = -30., 30.
        if problem.options.coupling_errors:
            lower[k:], upper[k:] = 0., 1.

        if not len(initial):
            prediction = np.asarray(_prediction(problem,initial),dtype=float)
            residual = transform@(prediction-problem.means)
            statistic = float(residual@residual)
            return NumericFitSolution(initial,np.empty((0,n)),np.empty((0,0)),prediction,
                                      np.empty((n,0)),statistic,n,float(chi2.sf(statistic,n)),
                                      condition,1.,0)

        def residual(parameters: np.ndarray) -> np.ndarray:
            values = np.asarray(_prediction(problem,parameters),dtype=float)
            return transform@(values-problem.means)

        def jacobian(parameters: np.ndarray) -> np.ndarray:
            return transform@_prediction_jacobian(problem,parameters)[1]

        starts = [initial]
        power_ratio = isinstance(base.model,RationalModel) and base.model.denominator_basis == "power"
        if power_ratio:
            from math import comb
            # Deterministic pole-free starts for the SAME flat-prior ratio.
            # The best admissible local minimum is retained, never a pole fit.
            for rate in (1., 5., 20.):
                trial = initial.copy()
                free = base.model.numerator_degree+1
                trial[free:k] = [comb(base.model.denominator_degree,j)*rate**j for j in range(1,base.model.denominator_degree+1)]
                numerator_zero = trial[:k].copy(); numerator_zero[:free] = 0.
                baseline = np.asarray(problem.bound.evaluate(problem.x,numerator_zero),dtype=float)
                design = np.column_stack([np.asarray(problem.bound.evaluate(problem.x,numerator_zero+np.eye(k)[i]),dtype=float)-baseline for i in range(free)])
                trial[:free] = np.linalg.lstsq(design,problem.means[-n:]-baseline,rcond=None)[0]
                starts.append(trial)
        candidates = []
        last = None
        for start in starts:
            candidate = optimize.least_squares(residual,start,jac=jacobian,bounds=(lower,upper),
                                            x_scale='jac',max_nfev=problem.options.maximum_evaluations,
                                            ftol=problem.options.tolerance,xtol=problem.options.tolerance,
                                            gtol=problem.options.tolerance)
            last = candidate
            if power_ratio:
                denominator = np.asarray(problem.bound.denominator_coefficients(candidate.x[:k]),dtype=float)
                roots = np.polynomial.polynomial.polyroots(denominator)
                if any(abs(r.imag)<=1e-7*max(1.,abs(r.real)) and 0<=r.real<=1 for r in roots): continue
            if candidate.success: candidates.append(candidate)
        if power_ratio and not candidates:
            raise FitError("no converged pole-free polynomial-ratio solution among declared starts")
        result = min(candidates,key=lambda r:float(r.fun@r.fun)) if candidates else last
        if not result.success:
            raise FitError(f"interpolation did not converge: {result.message}")
        if np.any(result.active_mask):
            raise FitError("interpolation reached a parameter boundary; Gaussian errors are not valid there")
        if not np.all(np.isfinite(result.fun)) or not np.all(np.isfinite(result.jac)):
            raise FitError("non-finite interpolation solution")
        # Column equilibration avoids defining numerical rank by arbitrary
        # coefficient units. For the legacy power ratio the polynomial columns
        # span many scales. No singular mode is cut beyond floating-point rank.
        equilibrate = isinstance(base.model,RationalModel) and base.model.denominator_basis == "power"
        column_scale = np.linalg.norm(result.jac,axis=0) if equilibrate else np.ones(len(result.x))
        if np.any(column_scale==0): raise FitError("rank-deficient interpolation fit; zero Jacobian column")
        sensitivity, _, rank, singular = linalg.lstsq(result.jac/column_scale,transform,cond=max(result.jac.shape)*np.finfo(float).eps)
        sensitivity = sensitivity/column_scale[:,None]
        if rank != len(result.x):
            raise FitError("rank-deficient interpolation fit; reduce model complexity")
        covariance = sensitivity@problem.covariance@sensitivity.T
        prediction, derivative = _prediction_jacobian(problem,result.x)
        statistic = float(result.fun@result.fun)
        dof = len(problem.means)-len(result.x)
        if isinstance(base.model,RationalModel):
            numerator = np.asarray(problem.bound.numerator_coefficients(result.x[:k]),dtype=float)
            denominator = np.asarray(problem.bound.denominator_coefficients(result.x[:k]),dtype=float)
            if base.model.denominator_basis == "power":
                roots = np.polynomial.polynomial.polyroots(denominator)
                if any(abs(r.imag)<=1e-7*max(1.,abs(r.real)) and 0<=r.real<=1 for r in roots):
                    raise FitError("polynomial-ratio denominator has a pole in the declared [0, scale] domain")
            for coefficients, name in ((numerator,'numerator'),(denominator,'denominator')):
                if abs(coefficients[-1]) <= 1e-12*max(1.,np.max(np.abs(coefficients))):
                    raise FitError(f"rational {name} degree collapsed; declared asymptotic power is not identified")
            if abs(numerator[0]) <= 1e-12*max(1.,np.max(np.abs(numerator))):
                raise FitError("rational weak-coupling leading coefficient vanished")
        return NumericFitSolution(result.x,sensitivity,covariance,prediction,derivative,statistic,dof,
                                  float(chi2.sf(statistic,dof)) if dof else None,
                                  condition,float(singular[0]/singular[-1]),result.nfev)
    except (FitError, ValueError, linalg.LinAlgError, FloatingPointError, OverflowError) as error:
        return str(error)


@dataclass(frozen=True)
class InterpolationFit:
    bound: BoundInterpolationModel
    coordinates: tuple[gv.GVar, ...]
    values: tuple[gv.GVar, ...]
    # Numerical local response to the ORIGINAL input GVars. Keeping this small
    # matrix avoids expanding every saved fit into thousands of primary-source
    # derivatives while a scan is still running. No new primary GVars are needed.
    _means: np.ndarray = field(repr=False, compare=False)
    _sensitivity: np.ndarray = field(repr=False, compare=False)
    parameter_covariance: np.ndarray = field(repr=False, compare=False)
    options: InterpolationFitOptions
    chi2: float
    dof: int
    q_value: float | None
    covariance_condition: float
    design_condition: float
    evaluations: int
    _prior_response: np.ndarray | None = field(default=None,repr=False,compare=False)
    _prior_noise: tuple[gv.GVar,...] = field(default=(),repr=False,compare=False)
    quality: FitQuality | None = None

    @property
    def uncertainty_inputs(self):
        data=(*self.coordinates,*self.values) if self.options.coupling_errors else self.values
        return (*data,*self._prior_noise)

    @property
    def parameter_response(self):
        return self._sensitivity if self._prior_response is None else np.column_stack((self._sensitivity,self._prior_response))

    @property
    def prior_covariance(self):
        k=self.bound.parameter_count
        return None if self._prior_response is None else self._prior_response[:k]@self._prior_response[:k].T

    @property
    def parameter_means(self) -> np.ndarray:
        return self._means[:self.bound.parameter_count]

    def _correlated_parameters(self, start: int, stop: int) -> tuple[gv.GVar, ...]:
        inputs = self.uncertainty_inputs
        return tuple(gv.gvar_function(inputs, float(mean), response)
                     for mean, response in zip(self._means[start:stop], self.parameter_response[start:stop]))

    @property
    def parameters(self) -> tuple[gv.GVar, ...]:
        """Correlated coefficients, assembled on demand from the original inputs."""
        return self._correlated_parameters(0, self.bound.parameter_count)

    @property
    def latent_coupling(self) -> tuple[gv.GVar, ...]:
        return tuple(value*self.bound.scale for value in
                     self._correlated_parameters(self.bound.parameter_count, len(self._means)))

    @property
    def domain(self) -> tuple[float, float]:
        return float(min(gv.mean(self.coordinates))), float(max(gv.mean(self.coordinates)))

    @property
    def parameter_count(self) -> int:
        return len(self._means)

    @property
    def pole_free_domain(self) -> tuple[float, float] | None:
        return (0.,self.bound.scale) if isinstance(self.bound.base.model,RationalModel) else None

    def evaluate(self, x: float | Sequence[float]) -> gv.GVar | np.ndarray:
        coordinates = np.asarray(x,dtype=float)
        if not np.all(np.isfinite(coordinates)) or np.any(coordinates < self.domain[0]) or np.any(coordinates > self.domain[1]):
            raise FitError(f"requested coupling outside interpolation domain {self.domain}")
        from .compactified import CompactifiedPolynomialModel
        if isinstance(self.bound.model,CompactifiedPolynomialModel):
            # The model is linear in its coefficients. Contract its derivative
            # with the fit response BEFORE constructing correlated coefficients.
            # Extended-precision accumulation protects cancellations in a high
            # degree polynomial; it changes neither weights nor covariance.
            model=self.bound.model
            mean=np.asarray(model.evaluate(coordinates,self.bound.theory,self.parameter_means)).reshape(-1)
            gradient=model.gradient(coordinates).T.astype(np.longdouble)
            response=np.asarray(gradient@self.parameter_response[:model.parameter_count].astype(np.longdouble),dtype=float)
            inputs=self.uncertainty_inputs
            output=np.asarray([gv.gvar_function(inputs,float(v),r) for v,r in zip(mean,response)],dtype=object).reshape(coordinates.shape)
            return output.item() if output.ndim==0 else output
        parameters = self.parameters
        output = self.bound.evaluate(coordinates,np.asarray(parameters,dtype=object))
        if not parameters:
            output = np.asarray(output,dtype=float) + 0.*self.values[0]
        if not np.all(np.isfinite(gv.mean(output))) or not np.all(np.isfinite(gv.sdev(output))):
            raise FitError("non-finite interpolation prediction")
        return output.item() if np.ndim(output)==0 and isinstance(output,np.ndarray) else output


def assemble_fit(
    problem: NumericFitProblem, solution: NumericFitSolution,
    x: tuple[gv.GVar, ...], y: tuple[gv.GVar, ...],
) -> InterpolationFit:
    count = problem.bound.parameter_count
    means = np.array(solution.parameters, copy=True)
    sensitivity = np.array(solution.sensitivity, copy=True)
    covariance = np.array(solution.covariance[:count, :count], copy=True)
    for array in (means, sensitivity, covariance):
        array.setflags(write=False)
    prior=solution.prior_factor
    if prior is not None:
        prior=np.array(prior,copy=True);prior.setflags(write=False)
    noise=() if prior is None else tuple(gv.gvar_factory(x[0].cov)(np.zeros(prior.shape[1]),np.ones(prior.shape[1])))
    return InterpolationFit(problem.bound,x,y,means,sensitivity,covariance,problem.options,
                            solution.chi2,solution.dof,solution.q_value,solution.covariance_condition,
                            solution.design_condition,solution.evaluations,prior,noise,solution.quality)
