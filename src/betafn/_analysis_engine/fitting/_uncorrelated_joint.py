"""Diagonal-weight joint fits with Bruno--Sommer errors and fit quality.

DOI 10.1016/j.cpc.2022.108643, Appendix A (A.2)-(A.3) and Appendix C.
The Gauss--Newton response matches mbruno46/chiexp's Python/MATLAB derfit.
Latent x directions are eliminated algebraically in the tangent calculation;
the TRF objective still fits every latent x, with its original marginal error.
No inversion, smoothing, or statistical truncation of the source C is needed.

A Gaussian-process continuum adds its standard-normal prior as unit-variance
pseudo-observations of the leading coefficients. They enter the objective and
the parameter response like data, but they carry no sampling covariance: the
response to them, squared, is the data-independent shrinkage (Bayes-risk)
covariance, reported separately. The fit quality then uses the non-projecting
smoother null of covariance.smoother_quality.
"""
from __future__ import annotations

from dataclasses import replace
import gvar as gv
import numpy as np
from scipy import linalg, optimize, sparse

from .covariance import WeightEvidence, projected_quality, smoother_quality
from .cutoff_compactified import CutoffCompactified
from .interpolation_models import RationalModel
from .joint import JointProblem, JointSolution, initialize_rational_cutoff
from .positive_joint import constraint,aligned_change,PositiveCoefficientEvidence,positive_quality
from .polynomial import FitError


# Selected operator-block AD evaluation adapted from Peterson,
# GradientFlowRGToolkit 5d07b1d (MIT); same bound evaluator and derivatives.
def _ad_prediction(problem: JointProblem, x: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    bound = problem.bound
    artifacts = bound.model.artifacts
    inverse_time = 1/problem.times
    if (type(artifacts) is not CutoffCompactified or artifacts.level != 'beta'
            or artifacts.basis != 'power' or artifacts.curvature or artifacts.spacing is not None
            or artifacts.anomalous_dimension or len(bound.observables) < 2
            or np.shape(problem.observables) != x.shape or inverse_time.shape != x.shape
            or np.all(inverse_time == 0) or not np.all(np.isfinite(inverse_time))):
        return bound.evaluate(x, inverse_time, parameters, problem.observables)
    if len(parameters) != bound.parameter_count:
        raise FitError('joint parameter count does not match the declared operator blocks')
    observed = np.asarray(problem.observables)
    if not np.all(np.isin(observed, bound.observables)):
        raise FitError('finite-spacing common-continuum predictions require a fitted observable')

    count = bound.continuum.parameter_count
    y = bound.continuum.evaluate(x, parameters[:count])
    scale = artifacts.pole_scale or bound.model.continuum.pole_scale
    times = artifacts.reference_time*inverse_time
    size = artifacts.parameter_count
    for i, operator in enumerate(bound.observables):
        selected = observed == operator
        coefficients = parameters[count+i*size:count+(i+1)*size]
        # Each cutoff block affects only one operator. The full evaluator's
        # disjoint selectors discard all other rows after tracing their gvars.
        y[selected] = y[selected]+artifacts.evaluate(x[selected], times[selected], coefficients, scale)
        if artifacts.one_loop is not None:
            # Evaluate the table on the original time grid, including its
            # domain checks, before applying the same operator selector.
            try:
                delta = artifacts.one_loop.delta(times, artifacts.reference_time, operator)
                delta = np.broadcast_to(delta, x.shape)
            except ValueError as error:
                raise FitError(str(error)) from error
            y[selected] = y[selected]+artifacts._one_loop_shape(x[selected], scale)*delta[selected]
    return y


def _partials(problem: JointProblem, x: np.ndarray, p: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Each output depends only on its own x. A shared AD shift recovers all
    # diagonal x derivatives without allocating n additional AD variables.
    local = gv.gvar_factory()(np.r_[p, 0.], np.ones(len(p)+1))
    y = _ad_prediction(problem, x+local[-1], local[:-1])
    derivative = np.asarray(gv.deriv(y, local), dtype=float)
    return np.asarray(gv.mean(y)), derivative[:, :-1], derivative[:, -1]


def _physical_condition(design: np.ndarray) -> float:
    """Check identifiability before a change of coordinates can hide its loss."""
    norms = np.linalg.norm(design, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise FitError('rank-deficient physical joint fit design')
    singular = linalg.svdvals(design/norms)
    if singular[-1] <= max(design.shape)*np.finfo(float).eps*singular[0]:
        raise FitError('rank-deficient physical joint fit design')
    return float(singular[0]/singular[-1])


def solve_uncorrelated_joint(problem: JointProblem, *, quality: bool = True) -> JointSolution:
    # quality=False skips the fit-quality spectrum (quality=None): for intermediate
    # empirical-Bayes iterations, whose quality is never used.
    n, k = len(problem.x), problem.bound.parameter_count
    m = problem.bound.gaussian_prior_count
    # Flat-prior parameters alone consume nominal degrees of freedom; prior
    # pseudo-observations identify the Gaussian block whatever the data do.
    if n <= k-m:
        raise FitError('joint fit requires positive residual dof = points - flat-prior parameters')
    covariance = problem.covariance
    if not np.all(np.isfinite(covariance)) or np.any(np.diag(covariance) <= 0):
        raise FitError('finite positive input variances required')
    errors = np.sqrt(np.diag(covariance))
    latent = problem.options.coupling_errors
    if problem.quadrature_weights is not None:
        quadrature = np.asarray(problem.quadrature_weights)
        if quadrature.shape != (n,) or not np.all(np.isfinite(quadrature)) or np.any(quadrature <= 0):
            raise FitError('quadrature needs one positive finite weight per joint point')
        errors = errors / np.sqrt(np.tile(quadrature, 2 if latent else 1))
    sx, sy = (errors[:n], errors[n:]) if latent else (np.zeros(n), errors)
    bound = problem.bound
    root, target = bound.gaussian_prior
    width = root.shape[1] if m else 0
    prior = np.c_[root, np.zeros((m, k-width))]   # unit-variance pseudo-observations R b = t
    start = np.r_[bound.continuum.initial(problem.x, problem.means[-n:]),
                  np.zeros(k-bound.continuum.parameter_count)]
    if bound.linear or bound.linear_start:
        # Bilinear (coupling-level) cutoffs: the linearization at zero is a Gauss-Newton start.
        baseline, design, _ = _partials(problem, problem.x, np.zeros(k))
        start = linalg.lstsq(np.vstack((design/sy[:, None], prior)),
                             np.r_[(problem.means[-n:]-baseline)/sy, target])[0]
    start = initialize_rational_cutoff(problem,start,sy)
    _, design, slope = _partials(problem, problem.x, start)
    effective = design/np.sqrt(sy**2+(sx*slope)**2)[:, None]
    augmented = np.vstack((effective, prior))
    # A fixed, invertible change of parameter coordinates improves the TRF
    # linear solves. It changes neither the objective nor the fitted model.
    if bound.linear:
        _physical_condition(augmented)
        _, triangular = linalg.qr(augmented, mode='economic')
        change = linalg.solve_triangular(triangular, np.eye(k))
    else:
        norms = np.linalg.norm(augmented,axis=0)
        if np.any(norms == 0) or not np.all(np.isfinite(norms)):
            raise FitError('unidentified joint parameter at initial point')
        change = np.diag(1/norms)
        # Keep finite box bounds in their declared units. Scaling a weakly
        # identified log coefficient by 1/||J_i|| can shrink its entire allowed
        # interval below TRF's absolute feasibility/active-bound tolerance.
        # x_scale='jac' still handles its internal trust-region scaling.
        # This changes coordinates, not the objective, bounds, or covariance.
        for i in bound.bounded_indices:
            change[i,i] = 1.
        # The cutoff block is linear even for a rational continuum. Its QR
        # coordinates reduce collinearity without mixing any bounded nonlinear
        # parameters. The objective, bounds, initial physical point and TRF
        # method are unchanged; physical conditioning is still reported below.
        columns = np.asarray(bound.artifact_linear_indices)
        if bound.continuum.linear:
            # Include the continuum and its prior pseudo-observations in the
            # same QR. Scaling high-degree continuum columns individually left
            # them nearly collinear and made LSMR/outer convergence expensive.
            columns = np.r_[np.arange(bound.continuum.parameter_count), columns]
        _physical_condition(augmented[:,columns])
        _, triangular = linalg.qr(augmented[:,columns], mode='economic')
        change[np.ix_(columns,columns)] = linalg.solve_triangular(triangular, np.eye(len(columns)))
    positive=constraint(bound)
    if positive is not None:
        h,offset=positive
        change,positive_scale=aligned_change(change,h)
    initial = np.r_[np.zeros(k), problem.x/bound.scale] if latent else np.zeros(k)
    lower, upper = np.full(len(initial), -np.inf), np.full(len(initial), np.inf)
    base = bound.continuum.base
    for i in bound.bounded_indices:
        lower[i], upper[i] = (-30.-start[i])/change[i,i], (30.-start[i])/change[i,i]
    if latent:
        lower[k:], upper[k:] = 0., 1.
    if positive is not None:
        lower[0]=-(float(h@start)+offset)/positive_scale
        initial[0]=max(initial[0],lower[0]+.1)

    def unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (z[k:]*bound.scale if latent else problem.x), start+change@z[:k]

    def residual(z: np.ndarray) -> np.ndarray:
        x, p = unpack(z)
        y = bound.evaluate(x, 1/problem.times, p, problem.observables)
        ry = (y-problem.means[-n:])/sy
        r = np.r_[(x-problem.means[:n])/sx, ry] if latent else ry
        return np.r_[r, root@p[:width]-target] if m else r

    parameter_trace = []

    def jacobian(z: np.ndarray) -> sparse.csr_matrix:
        x, p = unpack(z)
        # TRF evaluates this analytic Jacobian at its initial and accepted
        # iterates. Rejected trial residuals and finite-difference probes are
        # excluded. Store only the small physical coefficient vector.
        point = tuple(float(v) for v in p)
        if not parameter_trace or point != parameter_trace[-1]:
            parameter_trace.append(point)
        _, fp, fx = _partials(problem, x, p)
        physical = sparse.csr_matrix((fp@change)/sy[:, None])
        rows = [[physical]]
        if latent:
            rows = [[sparse.csr_matrix((n, k)), sparse.diags(bound.scale/sx)],
                    [physical, sparse.diags(bound.scale*fx/sy)]]
        if m:
            rows.append([sparse.csr_matrix(root@change[:width, :])] + ([sparse.csr_matrix((m, n))] if latent else []))
        return sparse.bmat(rows, format='csr') if len(rows) > 1 or latent else physical

    options = problem.options
    result = optimize.least_squares(residual, initial, jac=jacobian, bounds=(lower, upper),
        method='trf', tr_solver='lsmr', tr_options={'atol': 1e-12, 'btol': 1e-12},
        x_scale='jac', ftol=options.tolerance, xtol=options.tolerance, gtol=options.tolerance,
        max_nfev=options.maximum_evaluations)
    if not result.success:
        raise FitError('joint TRF failed or reached a parameter boundary: '+str(result.message))
    x, p = unpack(result.x)
    positive_active=(positive is not None and
        (result.active_mask[0]!=0 or result.x[0]-lower[0]<=1e-7*max(1.,abs(lower[0]))))
    # SciPy's active_mask is expressed in optimization coordinates. Assess
    # the declared bounds instead, independently of translation/preconditioning.
    tolerance = options.tolerance
    at_parameter_bound = any(abs(p[i]) >= 30.-30.*tolerance for i in bound.bounded_indices)
    at_coordinate_bound = latent and (np.any(x/bound.scale <= tolerance)
                                      or np.any(x/bound.scale >= 1.-tolerance))
    if at_parameter_bound or at_coordinate_bound:
        raise FitError('joint TRF failed or reached a parameter boundary: '+str(result.message))
    if isinstance(base.model, RationalModel):
        numerator = np.asarray(base.numerator_coefficients(p[:base.parameter_count]), dtype=float)
        denominator = np.asarray(base.denominator_coefficients(p[:base.parameter_count]), dtype=float)
        for coefficients, name in ((numerator, 'numerator'), (denominator, 'denominator')):
            if abs(coefficients[-1]) <= 1e-12*max(1., np.max(abs(coefficients))):
                raise FitError(f'rational {name} degree collapsed; declared asymptote is not identified')
        if abs(numerator[0]) <= 1e-12*max(1., np.max(abs(numerator))):
            raise FitError('rational weak-coupling leading coefficient vanished')
    _, fp, fx = _partials(problem, x, p)
    d = np.sqrt(sy**2+(sx*fx)**2)
    whitened = fp/d[:, None]
    physical_condition = _physical_condition(np.vstack((whitened, prior)))
    # Optimization coordinates are fixed at the starting point. They can be
    # badly scaled at the solution when a log-denominator coefficient changes
    # by many orders of magnitude. Re-equilibrate the FINAL tangent design;
    # this invertible column scaling removes no statistical or parameter mode.
    final_scales = np.linalg.norm(np.vstack((whitened, prior)),axis=0)
    effective = whitened/final_scales[None,:]
    augmented = np.vstack((effective, prior/final_scales[None,:]))
    orthogonal, triangular = linalg.qr(augmented, mode='economic')
    full = linalg.solve_triangular(triangular, orthogonal.T)          # scaled parameters <- [data; prior]
    gain = full[:, :n]/final_scales[:,None]
    response = np.c_[gain*(-fx/d)[None, :], gain/d[None, :]] if latent else gain/d[None, :]
    prior_covariance = None
    if m:
        extra = full[:, n:]/final_scales[:, None]
        prior_covariance = extra@extra.T
    positive_evidence=None
    if positive is not None:
        # The unconstrained quadratic tangent supplies both the exact
        # one-inequality projection and the parent perturbation law.
        v=(full@full.T/final_scales[:,None]/final_scales[None,:])@h
        variance=float(h@v)
        if not variance>0:raise FitError('positive Taylor coefficient is unidentified')
        direction=v/variance
        gradient=fp.T@((bound.evaluate(x,1/problem.times,p,problem.observables)-problem.means[-n:])/sy**2)
        gradient+=prior.T@(root@p[:width]-target)
        parent=p-(full@full.T/final_scales[:,None]/final_scales[None,:])@gradient
        positive_evidence=PositiveCoefficientEvidence(h,offset,direction,parent,response,extra,positive_active)
        if positive_active:
            projection=np.eye(k)-np.outer(direction,h)
            response=projection@response
            extra=projection@extra
            prior_covariance=extra@extra.T
    q = None
    if quality:
        # Orthonormal complement to the nuisance direction in each (x_i,y_i)
        # residual pair: [-fx*sx/d, sy/d]. After original whitening this is
        # [-fx/d, 1/d]. This retains the x-y covariance, including its sign.
        if latent:
            cxx, cxy, cyy = covariance[:n, :n], covariance[:n, n:], covariance[n:, n:]
            residual_covariance = (cyy + fx[:, None]*cxx*fx[None, :]
                                   - fx[:, None]*cxy - cxy.T*fx[None, :])/np.outer(d, d)
        else:
            residual_covariance = covariance/np.outer(d, d)
        input_norm = float(np.max((np.abs(covariance)@(1/errors))/errors))
        roundoff_bound = 128*len(errors)*np.finfo(float).eps*max(1., input_norm)
        data = result.fun[:len(result.fun)-m] if m else result.fun
        statistic = float(data@data)
        if positive is not None:
            saturated=float(np.sum(np.diag(covariance)/errors**2))-float(np.trace(residual_covariance))
            q=positive_quality(statistic,whitened,prior,residual_covariance,h,
                bound.model.continuum.taylor_width,positive_active,saturated_trace=saturated)
        elif m:
            # Retain the exact rank-k smoother factors instead of an n-by-n hat.
            # (I-H) F R^-1 = X A^-1 [R^T; 0]: the fitted values' response to the prior
            # pseudo-observations. Exact for this linear smoother, and accurate even
            # when the prior covariance F (R^T R)^-1 F^T spans many orders of magnitude.
            # Augmented QR: H=Q_data Q_data^T, Z=Q_data Q_prior^T.
            # These orthogonal factors avoid cancellation through R^-1.
            factor = orthogonal[:n]@orthogonal[n:].T
            # tr(W C) over every weighted observation minus its part in these residual
            # coordinates is the exactly fitted (saturated) latent-coupling block. Flat-prior
            # members count it through tr(W C) - E[loss]; count it here the same way.
            saturated = float(np.sum(np.diag(covariance)/errors**2))-float(np.trace(residual_covariance))
            q = smoother_quality(statistic, None, factor, residual_covariance, n-(k-m),
                                 saturated_trace=saturated, roundoff_bound=roundoff_bound,
                                 smoother_factors=(orthogonal[:n], orthogonal[:n].T))
        else:
            q = projected_quality(statistic, effective, residual_covariance, roundoff_bound=roundoff_bound)
    q = None if q is None else replace(q, design_condition=physical_condition)
    jac = jacobian(result.x)
    column_norms = np.sqrt(np.asarray(jac.power(2).sum(axis=0)).ravel())
    score = float(np.max(abs(jac.T@result.fun)/column_norms))
    if positive_active:score=float(result.optimality)
    # Keep point-count residual diagnostics apart from time-integrated risk.
    # This read-only summary changes neither the optimizer nor generalized Q.
    from betafn.joint_fit_reporting import solution_residual_summary
    diagnostics=tuple(solution_residual_summary(problem,x,p).items()) if quality else ()
    return JointSolution(p, response, q,
        WeightEvidence(('continuous-time quadrature; ' if problem.quadrature_weights is not None else '')
                       + ('Gaussian prior pseudo-observations; ' if m else '')
                       + 'uncorrelated weights; full source covariance in errors and Q'),
        result.nfev, None, score, 'Bruno-Sommer Gauss-Newton response, Appendix A (A.2)-(A.3)', x,
        prior_covariance, parameter_trace=tuple(parameter_trace), positive=positive_evidence,
        residual_diagnostics=diagnostics)
