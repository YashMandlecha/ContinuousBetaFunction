"""Joint beta(g²,a²/t) models and numeric TRF solves with source sensitivities.

Continuum perturbative constraints belong only to the continuum component.
Artifact polynomials vanish identically at a²/t=0. This is a toolkit ansatz,
not a claim that Symanzik corrections contain no logarithms.

Sources. The continuous-beta-function method, with its continuum extrapolation in a²/t at
fixed renormalized coupling, is Hasenfratz and Witzel, Phys. Rev. D 101 (2020) 034514,
https://doi.org/10.1103/PhysRevD.101.034514; the joint (all times, all couplings at once) form
with polynomial cutoff coefficients is a toolkit construction (docs/continuum-and-joint.md).
Uncorrelated weights with full-covariance
(Gauss–Newton) parameter response: Bruno and Sommer, Comput. Phys. Commun. 285 (2023)
108643, https://doi.org/10.1016/j.cpc.2022.108643, Appendix A. Trust-region reflective
solver: Branch, Coleman and Li, SIAM J. Sci. Comput. 21 (1999) 1–23,
https://doi.org/10.1137/S1064827595289108, via scipy.optimize.least_squares(method='trf').
Latent uncertain x (the measured couplings) as additional parameters: standard
errors-in-variables treatment, toolkit implementation. Continuum families: fitting/
compactified.py and the model modules.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import gvar as gv
import numpy as np
from scipy import linalg, optimize
from .polynomial import FitError
from .cutoff_rational import CutoffRational
from .cutoff_compactified import CutoffCompactified
from .cutoff_marginal import CutoffMarginal
from .interpolation_models import (InterpolationModel, BoundInterpolationModel,
                                   AdditivePerturbativeModel, RationalModel)
from .interpolation_fit import InterpolationFitOptions, whitening
from .covariance import (CovariancePolicy, UncorrelatedFit, ShiftedErrors, WeightEvidence, FitQuality,
                         weight_covariance, quality)


@dataclass(frozen=True)
class CutoffPolynomial:
    """Sum c_ij * (g²/scale)**i * (reference_time/t)**j, j strictly positive.

    Default i=(2,3) gives an affine artifact in beta/g^4. i=0 permits a
    finite-spacing beta offset, still forced to vanish in the continuum.
    """
    coupling_powers: tuple[int,...] = (2,3)
    time_powers: tuple[int,...] = (1,)
    reference_time: float = 4.
    # Optional zero-centred Gaussian prior widths, one per entry of `powers`
    # (time power outer, coupling power inner); inf leaves a coefficient flat.
    # Requires UncorrelatedFit. Empirical Bayes can estimate a shared width.
    prior_widths: tuple[float,...] | None = None
    empirical_bayes: bool = False
    # Leading-log Symanzik power: every term is multiplied by [gbar^2(1/a)]^Gamma,
    # with 1/gbar^2(1/a) = 1/g^2 + b0 ln(8t/a^2) (one-loop running from 1/sqrt(8t)
    # to 1/a). Husung, Marquard, Sommer, arXiv:1912.08498; staggered Nf=4 powers in
    # arXiv:2501.17036 (min about -0.3). 0 is the plain polynomial.
    anomalous_dimension: float = 0.

    def __post_init__(self) -> None:
        for name,minimum in (('coupling_powers',0),('time_powers',1)):
            values = tuple(getattr(self,name))
            if not values or any(isinstance(x,bool) or not isinstance(x,int) or x<minimum for x in values) or tuple(sorted(set(values)))!=values:
                raise ValueError(f'{name} must be increasing distinct integers >= {minimum}')
            object.__setattr__(self,name,values)
        if not np.isfinite(self.reference_time) or self.reference_time<=0:
            raise ValueError('reference_time must be positive and finite')
        if not np.isfinite(self.anomalous_dimension) or self.anomalous_dimension <= -2:
            raise ValueError('anomalous_dimension must be finite and above -2 (cutoff terms must vanish at g^2 = 0)')
        if self.prior_widths is not None:
            widths = tuple(float(w) for w in self.prior_widths)
            if len(widths) != len(self.powers) or any(not w > 0 for w in widths):
                raise ValueError('prior_widths needs one positive width (or inf) per (time, coupling) power')
            object.__setattr__(self,'prior_widths',widths)
        if self.empirical_bayes and (self.prior_widths is None or not all(np.isfinite(self.prior_widths))):
            raise ValueError('empirical-Bayes cutoff needs finite initial prior widths')

    def __repr__(self) -> str:
        # Unchanged for flat cutoffs, so existing configurations keep their identity.
        text = (f'CutoffPolynomial(coupling_powers={self.coupling_powers!r}, time_powers={self.time_powers!r}, '
                f'reference_time={self.reference_time!r}')
        if self.prior_widths is not None:
            text += f', prior_widths={self.prior_widths!r}'
        if self.empirical_bayes:
            text += ', empirical_bayes=True'
        if self.anomalous_dimension:
            text += f', anomalous_dimension={self.anomalous_dimension!r}'
        return text + ')'

    def log_factor(self, coupling, inverse_time, b0: float):
        """[gbar^2(1/a)]^Gamma from the coupling at 1/sqrt(8t) and a^2/t; 1 when Gamma = 0."""
        if not self.anomalous_dimension:
            return 1.
        cutoff = coupling/(1 + b0*coupling*np.log(8/inverse_time))
        return cutoff**self.anomalous_dimension

    @property
    def prior_count(self) -> int:
        return 0 if self.prior_widths is None else sum(np.isfinite(w) for w in self.prior_widths)

    @property
    def powers(self) -> tuple[tuple[int,int],...]:
        return tuple((i,j) for j in self.time_powers for i in self.coupling_powers)

    @property
    def parameter_count(self) -> int:
        return len(self.powers)

    @property
    def linear_indices(self) -> tuple[int, ...]:
        return tuple(range(self.parameter_count))

    @property
    def bounded_indices(self) -> tuple[int, ...]:
        return ()

    def evaluate(self, z: np.ndarray, scaled_inverse_time: np.ndarray,
                 parameters: np.ndarray) -> np.ndarray:
        return np.asarray(sum(c*z**i*scaled_inverse_time**j for c,(i,j) in zip(parameters,self.powers)))

    def gradient(self, z: np.ndarray, scaled_inverse_time: np.ndarray,
                 parameters: np.ndarray) -> np.ndarray:
        return np.column_stack([np.broadcast_to(z**i*scaled_inverse_time**j,np.shape(z)).ravel()
                                for i,j in self.powers])


@dataclass(frozen=True)
class JointModel:
    continuum: InterpolationModel = field(default_factory=lambda: AdditivePerturbativeModel(loops=2,terms=1))
    artifacts: CutoffPolynomial | CutoffRational | CutoffCompactified | CutoffMarginal = field(default_factory=CutoffPolynomial)

    def __post_init__(self) -> None:
        from ..stages.interpolation import _validate_model
        from .compactified import CompactifiedPolynomialModel
        _validate_model(self.continuum)
        if (not isinstance(self.artifacts,(CutoffPolynomial,CutoffRational,CutoffCompactified,CutoffMarginal))
                or not hasattr(self.continuum,'parameter_count')):
            raise ValueError('JointModel needs a single continuum fit model and a polynomial, rational or compactified cutoff model')
        if isinstance(self.artifacts, CutoffCompactified) and not isinstance(self.continuum, CompactifiedPolynomialModel):
            raise ValueError('CutoffCompactified needs a compactified-polynomial continuum (its scale and derivative)')

    @property
    def parameter_count(self) -> int:
        return self.continuum.parameter_count+self.artifacts.parameter_count


@dataclass(frozen=True)
class BoundJointModel:
    model: JointModel
    theory: tuple[float,float,float]
    scale: float
    observables: tuple[str, ...] = ()

    @property
    def parameter_count(self) -> int:
        return self.continuum.parameter_count+max(1, len(self.observables))*self.model.artifacts.parameter_count

    @property
    def linear(self) -> bool:
        artifacts = self.model.artifacts
        return self.continuum.linear and (isinstance(artifacts,(CutoffPolynomial,CutoffMarginal)) or
            isinstance(artifacts,CutoffCompactified) and artifacts.level == 'beta' and not artifacts.curvature)

    @property
    def linear_start(self) -> bool:
        """A linear least-squares start is useful: true also for the bilinear coupling-level cutoff."""
        return self.continuum.linear and not isinstance(self.model.artifacts,CutoffRational)

    @property
    def artifact_linear_indices(self) -> tuple[int, ...]:
        k,size = self.continuum.parameter_count,self.model.artifacts.parameter_count
        return tuple(k+block*size+i for block in range(max(1,len(self.observables)))
                     for i in self.model.artifacts.linear_indices)

    @property
    def gaussian_prior(self) -> tuple[np.ndarray, np.ndarray]:
        """(R, t): R p[:R.shape[1]] - t ~ N(0, 1), one row per prior pseudo-observation.

        Empty arrays when every parameter has a flat prior. Gaussian-process modes
        are standard normal (R = 1, t = 0); compactified-polynomial priors may be
        correlated with a non-zero mean (Taylor-coefficient basis). Without cutoff
        priors R acts on the leading continuum block only. Cutoff prior widths
        (CutoffPolynomial or CutoffCompactified prior_widths) add one zero-centred row per prior-ed
        cutoff coefficient of every operator block, and R then spans every parameter.
        """
        from .gaussian_process import GaussianProcessRemainder
        from .compactified import CompactifiedPolynomialModel
        model = self.model.continuum
        if isinstance(model, GaussianProcessRemainder):
            k = self.continuum.parameter_count
            root, target = np.eye(k), np.zeros(k)
        elif isinstance(model, CompactifiedPolynomialModel):
            root, target = model.gaussian_prior(self.theory)
        else:
            root, target = np.empty((0, 0)), np.empty(0)
        artifacts = self.model.artifacts
        ultraviolet = getattr(artifacts, 'ultraviolet', None)
        if not isinstance(artifacts, (CutoffPolynomial, CutoffCompactified)) or not (artifacts.prior_count or ultraviolet):
            return root, target
        if getattr(model, 'empirical_bayes', False) and not getattr(artifacts, 'empirical_bayes', False):
            raise FitError('cutoff priors are not combined with an empirical-Bayes continuum')
        k, kc, size = self.parameter_count, self.continuum.parameter_count, artifacts.parameter_count
        rows = [np.c_[root, np.zeros((len(target), k-root.shape[1]))]] if len(target) else []
        targets = [target] if len(target) else []
        blocks = self.observables or (None,)
        for block, observable in enumerate(blocks):
            for i, width in enumerate(artifacts.prior_widths or ()):
                if np.isfinite(width):
                    row = np.zeros((1, k)); row[0, kc+block*size+i] = 1/width
                    rows.append(row); targets.append(np.zeros(1))
            if ultraviolet is not None:
                scale = artifacts.pole_scale or self.model.continuum.pole_scale
                try:
                    indices, local, values = artifacts.ultraviolet_prior(observable, scale)
                except ValueError as error:
                    raise FitError(str(error)) from error
                block_rows = np.zeros((len(values), k))
                block_rows[:, [kc+block*size+i for i in indices]] = local
                rows.append(block_rows); targets.append(values)
        return np.vstack(rows), np.concatenate(targets)

    @property
    def gaussian_prior_count(self) -> int:
        """Prior pseudo-observations: one per Gaussian-prior coefficient."""
        return len(self.gaussian_prior[1])

    @property
    def bounded_indices(self) -> tuple[int, ...]:
        k,size = self.continuum.parameter_count,self.model.artifacts.parameter_count
        indices = [k+block*size+i for block in range(max(1,len(self.observables)))
                   for i in self.model.artifacts.bounded_indices]
        base = self.continuum.base
        from .compactified import CompactifiedPolynomialModel
        if isinstance(base.model,CompactifiedPolynomialModel) and base.model.theory_adapted:
            indices.extend(base.model.bounded_indices)
        from .one_sided import OneSidedModel
        if isinstance(base.model,OneSidedModel):
            indices.extend(range(base.parameter_count))
        if isinstance(base.model,RationalModel):
            if base.model.denominator_basis == "power":
                raise FitError("paper polynomial ratio is supported by sequential interpolation only")
            free = base.parameter_count-base.model.denominator_degree
            indices.extend(range(free,base.parameter_count))
            if base.model.strong_sign is not None:
                indices.append(free-1)
        return tuple(indices)

    @property
    def continuum(self) -> BoundInterpolationModel:
        return BoundInterpolationModel(self.model.continuum,self.theory,self.scale)

    def evaluate(self, x: np.ndarray, inverse_time: np.ndarray, parameters: np.ndarray,
                 observable: str | np.ndarray | None = None) -> np.ndarray:
        k = self.continuum.parameter_count
        y = self.continuum.evaluate(x,parameters[:k])
        if len(parameters) != self.parameter_count:
            raise FitError('joint parameter count does not match the declared operator blocks')
        if np.all(np.asarray(inverse_time) == 0):
            return np.asarray(y)
        if self.observables:
            if observable is None or not np.all(np.isin(observable, self.observables)):
                raise FitError('finite-spacing common-continuum predictions require a fitted observable')
            selectors = [np.asarray(observable) == op for op in self.observables]
        else:
            selectors = [1.]
        size = self.model.artifacts.parameter_count
        artifacts = self.model.artifacts
        factor = (artifacts.log_factor(x, inverse_time, self.theory[0])
                  if isinstance(artifacts, (CutoffPolynomial, CutoffCompactified)) else 1.)
        continuum_beta = y
        for block, selector in enumerate(selectors):
            coefficients = parameters[k+block*size:k+(block+1)*size]
            if isinstance(self.model.artifacts,CutoffPolynomial):
                # Retain the established accumulation order for frozen fits.
                for c,(i,j) in zip(coefficients,self.model.artifacts.powers):
                    y = y+selector*c*(x/self.scale)**i*(self.model.artifacts.reference_time*inverse_time)**j*factor
            elif isinstance(artifacts,CutoffCompactified):
                if block == 0:
                    beta, slope = ((continuum_beta, self.model.continuum.derivative(np.asarray(x), self.theory, parameters[:k]))
                                   if artifacts.level == 'coupling' else (None, None))
                scale = artifacts.pole_scale or self.model.continuum.pole_scale
                y = y+selector*artifacts.evaluate(x, artifacts.reference_time*inverse_time, coefficients,
                                                  scale, beta, slope)*factor
                if artifacts.one_loop is not None:
                    try:
                        y = y+selector*artifacts.one_loop_term(
                            x, artifacts.reference_time*np.broadcast_to(np.asarray(inverse_time, float),
                                np.broadcast_shapes(np.shape(x), np.shape(inverse_time))), scale,
                            self.observables[block] if self.observables else None)
                    except ValueError as error:
                        raise FitError(str(error)) from error
            elif isinstance(artifacts,CutoffMarginal):
                y = y+selector*artifacts.evaluate(x, artifacts.reference_time*np.broadcast_to(
                    np.asarray(inverse_time, float), np.broadcast_shapes(np.shape(x), np.shape(inverse_time))),
                    coefficients, self.scale)
            else:
                y = y+selector*self.model.artifacts.evaluate(x/self.scale,
                    self.model.artifacts.reference_time*inverse_time,coefficients)
        return np.asarray(y)


def initialize_rational_cutoff(problem: JointProblem, start: np.ndarray,
                               errors: np.ndarray) -> np.ndarray:
    """Initialize numerator coefficients with Q=1; no nonlinear prior is added."""
    if not isinstance(problem.bound.model.artifacts,CutoffRational):
        return start
    columns = list(problem.bound.artifact_linear_indices)
    if problem.bound.continuum.linear:
        columns = list(range(problem.bound.continuum.parameter_count))+columns
    local = gv.gvar_factory()(start,np.ones(len(start)))
    prediction = problem.bound.evaluate(problem.x,1/problem.times,local,problem.observables)
    design = np.asarray(gv.deriv(prediction,local),dtype=float)[:,columns]
    result = start.copy()
    result[columns] += linalg.lstsq(design/errors[:,None],
        (problem.means[-len(problem.x):]-gv.mean(prediction))/errors)[0]
    return result


@dataclass(frozen=True)
class JointProblem:
    bound: BoundJointModel
    x: np.ndarray
    times: np.ndarray
    means: np.ndarray
    covariance: np.ndarray
    options: InterpolationFitOptions
    policy: CovariancePolicy
    observables: tuple[str, ...] | None = None
    quadrature_weights: np.ndarray | None = None


@dataclass(frozen=True)
class JointSolution:
    means: np.ndarray
    response: np.ndarray
    quality: FitQuality
    weights: WeightEvidence
    evaluations: int
    shifted_parameters: np.ndarray | None
    optimality: float
    response_method: str = 'residual-Hessian local response'
    fitted_coordinates: np.ndarray | None = None
    # Bayes-risk (shrinkage) covariance of a Gaussian-prior fit: the response to
    # the unit-variance prior pseudo-observations, squared. None for flat priors.
    prior_covariance: np.ndarray | None = None
    # Data-determined prior hyperparameters (empirical Bayes), as (name, value) pairs.
    hyperparameters: tuple[tuple[str, float], ...] = ()
    parameter_trace: tuple[tuple[float, ...], ...] = ()
    positive: object | None = field(default=None,repr=False,compare=False)
    residual_diagnostics: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        for name in ('means','response','shifted_parameters','fitted_coordinates','prior_covariance'):
            value = getattr(self,name)
            if value is not None:
                copy = np.array(value,copy=True)
                copy.setflags(write=False)
                object.__setattr__(self,name,copy)


def _prediction(problem: JointProblem, parameters: np.ndarray) -> np.ndarray:
    k = problem.bound.parameter_count
    x = parameters[k:]*problem.bound.scale if problem.options.coupling_errors else problem.x
    y = problem.bound.evaluate(x,1/problem.times,parameters[:k], problem.observables)
    return np.concatenate((x,y)) if problem.options.coupling_errors else y


def _jacobian(problem: JointProblem, p: np.ndarray) -> np.ndarray:
    local = gv.gvar_factory()(p,np.ones(len(p)))
    return np.asarray(gv.deriv(_prediction(problem,local),local),dtype=float)


def _residual_hessian(problem: JointProblem, p: np.ndarray, weighted_residual: np.ndarray) -> np.ndarray:
    """Residual curvature, including latent-coordinate terms (not just J'WJ).

    Differentiate the analytic AD Jacobian centrally. Model outputs depend on
    their own latent coordinate only: perturbing all latent coordinates at
    once recovers their diagonal second derivatives in two calls.
    """
    k = problem.bound.parameter_count
    hessian = np.zeros((len(p),len(p)))
    steps = np.cbrt(np.finfo(float).eps)*np.maximum(abs(p),1.)
    for j in range(k):
        delta = np.zeros(len(p)); delta[j] = steps[j]
        hessian[:,j] = (_jacobian(problem,p+delta)-_jacobian(problem,p-delta)).T@weighted_residual/(2*steps[j])
    if len(p)>k:
        hessian[:k,k:] = hessian[k:,:k].T
        delta = np.r_[np.zeros(k),steps[k:]]
        change = (_jacobian(problem,p+delta)-_jacobian(problem,p-delta))/(2*steps[None,:])
        hessian[k:,k:] = np.diag(np.sum(change[:,k:]*weighted_residual[:,None],axis=0))
    return (hessian+hessian.T)/2


def solve_joint(problem: JointProblem) -> JointSolution | str:
    try:
        if problem.quadrature_weights is not None and not isinstance(problem.policy, UncorrelatedFit):
            raise FitError('continuous-time quadrature currently requires UncorrelatedFit')
        if isinstance(problem.policy, UncorrelatedFit):
            from ._uncorrelated_joint import solve_uncorrelated_joint
            if getattr(problem.bound.model.continuum, 'empirical_bayes', False):
                from .empirical_bayes import solve_empirical_bayes
                return solve_empirical_bayes(problem)
            return solve_uncorrelated_joint(problem)
        if problem.bound.gaussian_prior_count:
            raise FitError('a Gaussian-prior continuum requires UncorrelatedFit (Bruno-Sommer weights)')
        n,k = len(problem.x),problem.bound.parameter_count
        if n<=k:
            raise FitError('joint fit requires positive residual dof = points - physical parameters')
        coords = np.column_stack((np.log(problem.times),problem.x))
        # RBF extension: separate x and beta weight blocks. Their TRUE cross-
        # covariance remains in the parent source response and null calculation.
        blocks = None
        if problem.options.coupling_errors:
            coords = np.vstack((coords,coords)); blocks = np.repeat((0,1),n)
        if problem.observables is not None:
            operator_blocks = np.array([problem.bound.observables.index(op) for op in problem.observables])
            blocks = (np.r_[operator_blocks, operator_blocks+len(problem.bound.observables)]
                      if problem.options.coupling_errors else operator_blocks)
        weight,evidence = weight_covariance(problem.covariance,coords,problem.policy,blocks)
        transform,condition = whitening(weight)
        initial = np.r_[problem.bound.continuum.initial(problem.x,problem.means[-n:]),
                        np.zeros(k-problem.bound.continuum.parameter_count)]
        if problem.bound.linear:
            baseline = problem.bound.evaluate(problem.x,1/problem.times,np.zeros(k), problem.observables)
            design = np.column_stack([problem.bound.evaluate(problem.x,1/problem.times,np.eye(k)[j], problem.observables)-baseline for j in range(k)])
            initial = linalg.lstsq(design,problem.means[-n:]-baseline)[0]
        initial = initialize_rational_cutoff(problem,initial,np.sqrt(np.diag(problem.covariance)[-n:]))
        if problem.options.coupling_errors:
            initial = np.r_[initial,problem.x/problem.bound.scale]
        lower,upper = np.full(len(initial),-np.inf),np.full(len(initial),np.inf)
        base = problem.bound.continuum.base
        for index in problem.bound.bounded_indices:
            lower[index],upper[index] = -30.,30.
        if problem.options.coupling_errors:
            lower[k:],upper[k:] = 0.,1.

        def fit(means: np.ndarray, start: np.ndarray) -> optimize.OptimizeResult:
            trace = []
            def jac(p):
                point = tuple(float(v) for v in p[:k])
                if not trace or point != trace[-1]:
                    trace.append(point)
                return transform@_jacobian(problem,p)
            result = optimize.least_squares(lambda p: transform@(_prediction(problem,p)-means),start,
                jac=jac,bounds=(lower,upper),method='trf',x_scale='jac',
                ftol=problem.options.tolerance,xtol=problem.options.tolerance,gtol=problem.options.tolerance,
                max_nfev=problem.options.maximum_evaluations)
            if not result.success or np.any(result.active_mask):
                raise FitError('joint TRF failed or reached a parameter boundary: '+str(result.message))
            result.parameter_trace = tuple(trace)
            return result

        result = fit(problem.means,initial)
        if isinstance(base.model,RationalModel):
            numerator = np.asarray(base.numerator_coefficients(result.x[:base.parameter_count]),dtype=float)
            denominator = np.asarray(base.denominator_coefficients(result.x[:base.parameter_count]),dtype=float)
            for coefficients,name in ((numerator,'numerator'),(denominator,'denominator')):
                if abs(coefficients[-1])<=1e-12*max(1.,np.max(abs(coefficients))):
                    raise FitError(f'rational {name} degree collapsed; declared asymptote is not identified')
            if abs(numerator[0])<=1e-12*max(1.,np.max(abs(numerator))):
                raise FitError('rational weak-coupling leading coefficient vanished')
        derivative = _jacobian(problem,result.x)
        jacobian = transform@derivative
        q = quality(result.fun,jacobian,transform,problem.covariance,problem.policy,condition)
        hessian = jacobian.T@jacobian + _residual_hessian(problem,result.x,transform.T@result.fun)
        # Scale the exact local Hessian before solving; no spectral truncation.
        scales = np.sqrt(np.sum(jacobian**2,axis=0))
        scaled = hessian/np.outer(scales,scales)
        root = linalg.cho_factor(scaled,lower=True)
        response = linalg.cho_solve(root,(jacobian.T@transform)/scales[:,None])/scales[:,None]
        shift = None
        if isinstance(problem.policy,ShiftedErrors):
            errors = np.sqrt(np.diag(problem.covariance))
            shift = np.stack((fit(problem.means+errors,result.x).x[:k],
                              fit(problem.means-errors,result.x).x[:k]))
        return JointSolution(result.x[:k],response[:k],q,evidence,result.nfev,shift,
                             float(np.max(abs(jacobian.T@result.fun)/scales)),
                             parameter_trace=result.parameter_trace)
    except (ValueError,linalg.LinAlgError,FloatingPointError,OverflowError) as error:
        return str(error)
