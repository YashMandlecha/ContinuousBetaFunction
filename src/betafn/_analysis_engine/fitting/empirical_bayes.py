"""Empirical-Bayes prior widths for linear Gaussian-prior continuum fits.

A compactified-polynomial member with empirical_bayes=True has zero-mean
Gaussian priors on its prior coordinates z (w coefficients, Taylor coefficients,
or both in blocks), s_j = width * decay^j within each block, and the data choose
every width and decay. Textbook empirical Bayes maximizes the marginal likelihood, which needs
the inverse of the full data covariance C, the matrix the Bruno--Sommer fits are
designed never to invert. Here the hyperparameters instead solve moment
equations that use C only linearly.

In the whitened coordinates of the fit (diagonal working weight W = 1), with
prior covariance K = F Sigma F^T of the prior-carrying columns F, flat-prior
columns G and data residual r, let

    Q = (K + 1)^-1,     Q_R = Q - Q G (G^T Q G)^-1 G^T Q,     M = K + C.

Q_R G = 0, so any flat-prior terms drop out exactly, as in REML. Cutoff
coefficients enter F when their shared width is estimated, and G otherwise. For
each hyperparameter a, with dK/da = F D_a F^T,

    s_a = 1/2 r^T Q_R F D_a F^T Q_R r - 1/2 tr(D_a F^T Q_R M Q_R F)

has zero expectation under y ~ N(fixed effects, M): the observed weighted
quadratic form is matched to its expectation. When C equals the working weight
inverse these are exactly the REML score equations; otherwise they are unbiased
estimating equations that never invert C. Everything reduces to k x k matrices
through the low rank of K, k being the number of prior coefficients.

The chosen values remain point estimates. Their local sampling response is
propagated by implicit differentiation of the coupled coefficient fit and
bounded score-estimation stationarity equations. The data covariance remains
fixed; original data ancestry and the direct/adaptation cross term are retained.
Active hyperparameter bounds are treated with a fixed active set, not as a
claim about nonlinear or one-sided uncertainty coverage.

The opt-in positive-four-loop branch replaces the first hybrid Gaussian by
a half-normal. Its moment equations include the nonzero prior mean, centered
variance, and third/fourth cumulants; bounded score equations use projected
complementarity. This is user-requested toolkit algebra, not a half-normal
marginal-likelihood calculation. See docs/positive-compactified-joint.md.

Sources. REML: Patterson and Thompson, Biometrika 58 (1971) 545–554,
https://doi.org/10.1093/biomet/58.3.545; with matched weights the moment equations above
are exactly the REML score equations (tested against a numerical REML gradient), otherwise
unbiased estimating equations (Godambe, Ann. Math. Stat. 31 (1960) 1208–1211). Constrained
curve fitting with Gaussian priors: Lepage et al., Nucl. Phys. B Proc. Suppl. 106 (2002)
12–20, arXiv:hep-lat/0110175. Fit response: Bruno and Sommer, Comput. Phys. Commun. 285
(2023) 108643. The linear-in-C moment equations are a toolkit choice; see
docs/compactified-continuum.md.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import linalg, optimize

from .joint import JointProblem, JointSolution
from .polynomial import FitError

BOUNDS = {'width': (1e-8, 10.), 'decay': (.02, 2.5)}


@dataclass(frozen=True)
class Linearization:
    """Whitened prior columns F (in prior coordinates z), flat columns G, residual r, covariance C."""
    prior: np.ndarray
    flat: np.ndarray
    residual: np.ndarray
    covariance: np.ndarray


@dataclass(frozen=True)
class PriorModel:
    """Continuum EB coordinates plus one shared cutoff-coefficient SD."""
    continuum: object
    cutoff_count: int = 0
    cutoff_width: float = .05

    @property
    def hyperparameter_names(self):
        return self.continuum.hyperparameter_names+(('cutoff_width',) if self.cutoff_count else ())

    @property
    def positive_four_loop(self):
        return self.continuum.positive_four_loop

    def prior_scales(self):
        base=self.continuum.prior_scales()
        return np.r_[base,np.full(self.cutoff_count,self.cutoff_width)]

    def prior_log_derivatives(self):
        original=self.continuum.prior_log_derivatives()
        return tuple(np.r_[d,np.zeros(self.cutoff_count)] for d in original)+(
            (np.r_[np.zeros(len(self.continuum.prior_scales())),np.ones(self.cutoff_count)],)
            if self.cutoff_count else ())

    def value(self,name):
        return self.cutoff_width if name=='cutoff_width' else getattr(self.continuum,name)

    def with_values(self,values):
        width=values.get('cutoff_width',self.cutoff_width)
        continuum=replace(self.continuum,**{k:v for k,v in values.items() if k!='cutoff_width'})
        return replace(self,continuum=continuum,cutoff_width=width)


def _prior_model(problem):
    artifacts=problem.bound.model.artifacts
    count=(artifacts.parameter_count*max(1,len(problem.bound.observables))
           if getattr(artifacts,'empirical_bayes',False) else 0)
    return PriorModel(problem.bound.model.continuum,count,
                      artifacts.prior_widths[0] if count else .05)


def linearize(problem: JointProblem, solution: JointSolution) -> Linearization:
    """Tangent quantities at a solution, in the eliminated residual coordinates of the solver."""
    from ._uncorrelated_joint import _partials
    n, k = len(problem.x), problem.bound.parameter_count
    m = problem.bound.gaussian_prior_count
    covariance = problem.covariance
    errors = np.sqrt(np.diag(covariance))
    latent = problem.options.coupling_errors
    if problem.quadrature_weights is not None:
        errors = errors/np.sqrt(np.tile(np.asarray(problem.quadrature_weights), 2 if latent else 1))
    sx, sy = (errors[:n], errors[n:]) if latent else (np.zeros(n), errors)
    x = problem.x
    baseline, design, _ = _partials(problem, x, np.zeros(k))
    _, _, fx = _partials(problem, x, np.asarray(solution.means))
    d = np.sqrt(sy**2+(sx*fx)**2)
    if latent:
        cxx, cxy, cyy = covariance[:n, :n], covariance[:n, n:], covariance[n:, n:]
        residual_covariance = (cyy+fx[:, None]*cxx*fx[None, :]-fx[:, None]*cxy-cxy.T*fx[None, :])/np.outer(d, d)
    else:
        residual_covariance = covariance/np.outer(d, d)
    whitened = design/d[:, None]
    prior, residual = whitened[:, :m], (problem.means[-n:]-baseline)/d
    # Express the prior columns in the prior coordinates z = T b + o, z ~ N(0, S^2):
    # F b = (F T^-1) z - (F T^-1) o, so the residual absorbs the prior-mean offset.
    transform, offset = problem.bound.model.continuum.prior_coordinates(problem.bound.theory)
    # T is lower triangular (identity in the w basis): a backward-stable triangular solve.
    continuum_count=transform.shape[0]
    if m<continuum_count:
        raise FitError('empirical-Bayes prior coordinates do not cover the continuum')
    continuum_prior=linalg.solve_triangular(transform,prior[:,:continuum_count].T,
                                            trans='T',lower=True).T
    prior=np.c_[continuum_prior,prior[:,continuum_count:]]
    return Linearization(prior, whitened[:, m:], residual+continuum_prior@offset,
                         (residual_covariance+residual_covariance.T)/2)


def general_scores(state: Linearization, scales: np.ndarray,
                   log_derivatives: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Moment-equation scores for log hyperparameters and their null standard deviations.

    Works in prior-whitened coordinates zeta = z/s (unit prior), where
    K = Fh Fh^T with Fh = F diag(s) and dK/dlog h = Fh diag(2 dlog s/dlog h) Fh^T. With the SVD Fh = U S V^T,
    Q = (K+1)^-1 = 1 - U diag(S^2/(1+S^2)) U^T and Fh^T Q = V diag(S/(1+S^2)) U^T:
    exact, and stable even when the columns of Fh span many orders of magnitude.
    """
    b,fh=_moment_projection(state,scales)
    v = b@state.residual
    bf = b@fh
    s_mat = bf@bf.T+b@state.covariance@b.T                            # Fh^T Q_R (K + C) Q_R Fh
    values, sdevs = [], []
    for derivative in (2.*np.asarray(d) for d in log_derivatives):
        values.append(.5*(v@(derivative*v)-np.sum(derivative*np.diag(s_mat))))
        weighted = derivative[:, None]*s_mat
        sdevs.append(np.sqrt(max(.5*np.sum(weighted*weighted.T), 1e-300)))
    return np.array(values), np.array(sdevs)


def _moment_projection(state: Linearization, scales: np.ndarray):
    """Fh' Q_R without squaring a poorly conditioned flat design.

    For an orthonormal complement Z of G, Q_R = Z [Z'(I+K)Z]^-1 Z'.
    Projecting Fh off G before its SVD is the same identity without allocating
    Z. It preserves all physical flat directions and avoids G' Q G, whose
    Gram formation squares the condition number of high-degree cutoffs.
    """
    fh=state.prior*np.asarray(scales)[None,:]
    projected=fh
    qg=None
    if state.flat.shape[1]:
        norms=np.linalg.norm(state.flat,axis=0)
        if np.any(norms==0):raise FitError('unidentified flat direction in empirical Bayes')
        qg,triangular=linalg.qr(state.flat/norms,mode='economic')
        singular=linalg.svdvals(triangular)
        if singular[-1]<=max(state.flat.shape)*np.finfo(float).eps*singular[0]:
            raise FitError('rank-deficient empirical-Bayes flat design')
        projected=fh-qg@(qg.T@fh)
    u,singular,vt=linalg.svd(projected,full_matrices=False)
    b=vt.T@((singular/(1+singular**2))[:,None]*u.T)
    if qg is not None:b-= (b@qg)@qg.T
    return b,fh


def positive_scores(state: Linearization, model):
    """Mean-aware EB equations for a half-normal first hybrid coordinate.

    Its mean is sigma*sqrt(2/pi), covariance sigma²*(1-2/pi), and its third
    and fourth cumulants are known. The general-weight covariance score is
    supplemented by the prior-mean score. Exact score variances retain both
    half-normal cumulants; C is never inverted. This is a toolkit moment
    extension, verified against direct half-normal draws.
    """
    scales=model.prior_scales();centered=scales.copy()
    a=np.sqrt(2/np.pi);v=1-a*a
    centered[0]*=np.sqrt(v)
    b,fh=_moment_projection(state,centered)
    residual=state.residual-state.prior[:,0]*(a*scales[0])
    z=b@residual
    bf=b@fh;s=bf@bf.T+b@state.covariance@b.T
    h=b@(state.prior[:,0]*scales[0])
    third=a*(4/np.pi-1);fourth=8/np.pi-24/np.pi**2
    values=[];deviations=[];gradients=[]
    for derivative in model.prior_log_derivatives():
        if not np.any(derivative):
            values.append(0.);deviations.append(1.);gradients.append(np.zeros(len(state.residual)))
            continue
        d=2*np.asarray(derivative);linear=a/np.sqrt(v)*derivative[0]
        value=linear*z[0]+.5*(z@(d*z)-np.sum(d*np.diag(s)))
        quadratic=float(h@(d*h))
        variance=(.5*np.sum((d[:,None]*s)*(d[:,None]*s).T)
            +.25*fourth*quadratic**2+linear**2*s[0,0]+linear*third*h[0]*quadratic)
        if variance<=0 or not np.isfinite(variance):raise FitError('invalid half-normal empirical score variance')
        values.append(value);deviations.append(np.sqrt(variance))
        gradients.append((linear*b[0]+(d*z)@b)/np.sqrt(variance))
    return np.asarray(values),np.asarray(deviations),np.asarray(gradients)


def scores(state: Linearization, width: float, decay: float) -> tuple[np.ndarray, np.ndarray]:
    """Single-block scores for (log width, log decay): s_j = width * decay^j."""
    m = state.prior.shape[1]
    return general_scores(state, width*decay**np.arange(m), (np.ones(m), np.arange(m, dtype=float)))


@dataclass(frozen=True)
class Hyperparameters:
    values: tuple[tuple[str, float], ...]
    normalized_scores: tuple[float, ...]
    at_bound: tuple[bool, ...]
    optimizer_success: bool = True
    optimizer_optimality: float = float("nan")


def _bounds(name: str) -> tuple[float, float]:
    return BOUNDS['width' if name.endswith('width') else 'decay']


def solve_hyperparameters(state: Linearization, continuum: object) -> Hyperparameters:
    """Root of the normalized moment equations for every declared hyperparameter, inside bounds."""
    names = continuum.hyperparameter_names
    lower = np.log([_bounds(n)[0] for n in names]); upper = np.log([_bounds(n)[1] for n in names])
    positive=continuum.positive_four_loop
    unused=np.array([not np.any(d) for d in continuum.prior_log_derivatives()])

    def model(z: np.ndarray) -> object:
        return continuum.with_values({n:float(np.exp(v)) for n,v in zip(names,z)})

    def normalized(z):
        candidate = model(z)
        if candidate.positive_four_loop:value,sd,_=positive_scores(state,candidate)
        else:value, sd = general_scores(state, candidate.prior_scales(), candidate.prior_log_derivatives())
        return value/sd

    def equations(z: np.ndarray) -> np.ndarray:
        score=normalized(z)
        # Complementarity for positive-prior widths: a negative scale score
        # at its lower bound (or positive at its upper bound) is an admissible
        # boundary solution. It must not distort the other moment equations.
        return z-np.clip(z+score,lower,upper) if positive else score

    start = np.clip(np.log([continuum.value(n) for n in names]), lower+1e-9, upper-1e-9)
    if positive:
        selected=np.flatnonzero(~unused)
        def complete(free):
            z=start.copy();z[selected]=free;return z
        result=optimize.least_squares(lambda free:equations(complete(free))[selected],
            start[selected],bounds=(lower[selected],upper[selected]),xtol=1e-10,ftol=1e-12,gtol=1e-12)
        z=complete(result.x)
    else:
        result = optimize.least_squares(equations, start, bounds=(lower, upper), xtol=1e-10, ftol=1e-12, gtol=1e-12)
        z = result.x
    if not result.success:
        raise FitError(f'empirical-Bayes hyperparameter optimizer failed: {result.message}')
    at_bound = tuple(bool(abs(z[i]-lower[i]) < 1e-6 or abs(z[i]-upper[i]) < 1e-6) for i in range(len(names)))
    return Hyperparameters(tuple((n, float(np.exp(v))) for n, v in zip(names, z)),
                           tuple(float(e) for e in normalized(z)), at_bound, bool(result.success), float(result.optimality))


def with_prior(problem: JointProblem, **values: float) -> JointProblem:
    model = problem.bound.model
    cutoff_width=values.pop('cutoff_width',None)
    continuum = replace(model.continuum, empirical_bayes=False, **values)
    artifacts=model.artifacts
    if cutoff_width is not None:
        artifacts=replace(artifacts,prior_widths=(cutoff_width,)*artifacts.parameter_count)
    return replace(problem,bound=replace(problem.bound,model=replace(
        model,continuum=continuum,artifacts=artifacts)))


def _score_derivatives(state: Linearization, model: object) -> tuple[np.ndarray, np.ndarray]:
    """Normalized scores and their exact residual gradients (no data covariance inverse)."""
    # Reuse the same small-matrix projection as general_scores. The score
    # normalization depends on the design/covariance, not the residual.
    if model.positive_four_loop:
        values,sd,gradients=positive_scores(state,model)
        return values/sd,gradients
    scales = model.prior_scales()
    b,fh=_moment_projection(state,scales)
    v = b@state.residual
    bf = b@fh
    smat = bf@bf.T+b@state.covariance@b.T
    normalized, gradients = [], []
    for derivative in model.prior_log_derivatives():
        d = 2*np.asarray(derivative)
        raw = .5*(v@(d*v)-np.sum(d*np.diag(smat)))
        weighted = d[:,None]*smat
        sd = np.sqrt(max(.5*np.sum(weighted*weighted.T), 1e-300))
        normalized.append(raw/sd)
        gradients.append((d*v)@b/sd)
    return np.asarray(normalized), np.asarray(gradients)


def propagate_hyperparameters(problem: JointProblem, solution: JointSolution,
                              values: dict[str, float], active: tuple[bool, ...]) -> JointSolution:
    """Implicit response of the actual alternating estimating-equation fit.

    Let g(theta,h,y)=0 be the free-coordinate stationarity equations of the
    bounded normalized-score least-squares problem, with log hyperparameters h.
    Differentiating the fixed point gives
    (g_h + g_theta theta_h) h_y = -(g_y + g_theta theta_y).
    The returned data response is theta_y + theta_h h_y. This retains the
    cross term automatically in R C R.T. The measured covariance is held fixed.
    Active bounds have zero local derivative; no one-sided uncertainty claim.
    Coefficient-prior Bayes risk remains conditional on the selected prior.
    """
    from ._uncorrelated_joint import solve_uncorrelated_joint
    names = tuple(values)
    # A one-coefficient block has no decay dependence at all. Its unused
    # hyperparameter is a structural constant, not a singular statistical mode.
    continuum = _prior_model(problem)
    unused = np.array([not np.any(d) for d in continuum.prior_log_derivatives()])
    free = np.flatnonzero(~(np.asarray(active, dtype=bool) | unused))
    if not len(free):
        return replace(solution, response_method=solution.response_method + '; EB active-set response (all bounds/unused coordinates fixed)')
    h = np.log([values[n] for n in names])
    step = 2e-4  # log coordinates; central derivatives avoid optimizer stopping noise
    fixed = with_prior(problem, **values)
    base_state = linearize(fixed, solution)

    def model_at(z: np.ndarray) -> object:
        return continuum.with_values({n:float(np.exp(v)) for n,v in zip(names,z)})

    def stationarity(state: Linearization, z: np.ndarray, residual_gradient: bool = False
                     ) -> tuple[np.ndarray, np.ndarray]:
        q, qr = _score_derivatives(state, model_at(z))
        if continuum.positive_four_loop:
            masked=np.ones(len(names),bool);masked[free]=False
            q[masked]=0.;qr[masked]=0.
        gradients, residuals = [], []
        for j in free:
            plus, minus = z.copy(), z.copy(); plus[j] += step; minus[j] -= step
            qp, rp = _score_derivatives(state, model_at(plus))
            qm, rm = _score_derivatives(state, model_at(minus))
            if continuum.positive_four_loop:
                qp[masked]=0.;qm[masked]=0.;rp[masked]=0.;rm[masked]=0.
            qh = (qp-qm)/(2*step)
            gradients.append(qh@q)
            if residual_gradient:
                residuals.append(qh@qr + q@((rp-rm)/(2*step)))
        return np.asarray(gradients), np.asarray(residuals)

    k, n = len(solution.means), len(problem.x)
    # Derivative through coefficient estimates in the tangent/moment equations.
    gtheta = np.zeros((len(free), k))
    if problem.options.coupling_errors:
        for j in range(k):
            delta = step*max(abs(solution.means[j]), 1e-3)
            p, m = solution.means.copy(), solution.means.copy(); p[j] += delta; m[j] -= delta
            gtheta[:,j] = (stationarity(linearize(fixed, replace(solution, means=p)), h)[0]
                           -stationarity(linearize(fixed, replace(solution, means=m)), h)[0])/(2*delta)
    gh = np.zeros((len(free), len(free)))
    theta_h = np.zeros((k, len(free)))
    parent_theta_h = np.zeros((k,len(free))) if solution.positive is not None else None
    for column, j in enumerate(free):
        plus, minus = h.copy(), h.copy(); plus[j] += step; minus[j] -= step
        gh[:,column] = (stationarity(base_state, plus)[0]-stationarity(base_state, minus)[0])/(2*step)
        fits = [solve_uncorrelated_joint(with_prior(problem, **{name:float(np.exp(v))
                for name,v in zip(names,z)}), quality=False) for z in (plus,minus)]
        theta_h[:,column] = (fits[0].means-fits[1].means)/(2*step)
        if parent_theta_h is not None:
            parent_theta_h[:,column]=(fits[0].positive.parent_means-fits[1].positive.parent_means)/(2*step)
    # Direct measured-y derivative is analytic. Only measured-x dependence
    # needs row perturbations; it includes the changing design and covariance
    # of the eliminated residual, not just a horizontal shift of beta.
    _, gr = stationarity(base_state, h, residual_gradient=True)
    errors = np.sqrt(np.diag(problem.covariance))
    if problem.quadrature_weights is not None:
        errors /= np.sqrt(np.tile(problem.quadrature_weights, 2 if problem.options.coupling_errors else 1))
    from ._uncorrelated_joint import _partials
    _, _, fx = _partials(fixed, fixed.x, solution.means)
    sx, sy = (errors[:n],errors[n:]) if problem.options.coupling_errors else (np.zeros(n),errors)
    d = np.sqrt(sy**2+(sx*fx)**2)
    gy = gr/d[None,:]
    if problem.options.coupling_errors:
        gx = np.empty((len(free), n))
        for j in range(n):
            delta = step*max(abs(problem.x[j]), 1e-3)
            xp, xm = fixed.x.copy(), fixed.x.copy(); xp[j] += delta; xm[j] -= delta
            yp, ym = fixed.means.copy(), fixed.means.copy(); yp[j] += delta; ym[j] -= delta
            sp = linearize(replace(fixed, x=xp, means=yp), solution)
            sm = linearize(replace(fixed, x=xm, means=ym), solution)
            gx[:,j] = (stationarity(sp,h)[0]-stationarity(sm,h)[0])/(2*delta)
        gy = np.c_[gx, gy]
    matrix = gh+gtheta@theta_h
    # No pseudo-inverse or arbitrary regularization of an unidentified response.
    scales = np.maximum(np.linalg.norm(matrix, axis=0), 1e-300)
    singular = linalg.svdvals(matrix/scales[None,:])
    if singular[-1] <= 1e-9*singular[0]:
        raise FitError('unidentified empirical-Bayes hyperparameter response')
    hy = linalg.solve(matrix/scales[None,:], -(gy+gtheta@solution.response))/scales[:,None]
    response = solution.response+theta_h@hy
    if not np.isfinite(response).all():
        raise FitError('nonfinite empirical-Bayes hyperparameter response')
    positive=solution.positive
    if positive is not None:
        positive=replace(positive,parent_response=positive.parent_response+parent_theta_h@hy)
    return replace(solution, response=response,positive=positive,
                   response_method=solution.response_method+'; EB implicit active-set hyperparameter response')


def solve_empirical_bayes(problem: JointProblem, *, iterations: int = 30, propagate: bool = True) -> JointSolution:
    """Alternate the Bruno--Sommer fit and the hyperparameter equations until both settle."""
    from ._uncorrelated_joint import solve_uncorrelated_joint
    continuum = _prior_model(problem)
    values = {n: continuum.value(n) for n in continuum.hyperparameter_names}
    for outer_iteration in range(iterations):
        fixed = with_prior(problem, **values)
        solution = solve_uncorrelated_joint(fixed, quality=False)
        # Start each moment solve from the widths of the current coefficient
        # fit. Reusing the original model here restarts every iteration from
        # its initial widths and can prevent the alternating fit from settling.
        estimate = solve_hyperparameters(linearize(fixed, solution), _prior_model(fixed))
        new = dict(estimate.values)
        settled = all(abs(np.log(new[n]/values[n])) < 1e-7 for n in values)
        values = new
        if settled:
            break
    else:
        raise FitError('empirical-Bayes hyperparameters did not settle')
    solution = solve_uncorrelated_joint(with_prior(problem, **values))
    if propagate:
        solution = propagate_hyperparameters(problem, solution, values, estimate.at_bound)
    else:
        solution=replace(solution,response_method=solution.response_method+'; EB adaptation response deferred (screening only)')
    report = [*estimate.values]
    report += [('hyperparameter_optimizer_success', float(estimate.optimizer_success)),
               ('hyperparameter_optimizer_optimality', estimate.optimizer_optimality),
               ('hyperparameter_outer_iterations', float(outer_iteration+1))]
    derivatives = continuum.prior_log_derivatives()
    for name,derivative in zip(values, derivatives):
        lower,upper=_bounds(name)
        distance=min(abs(np.log(values[name]/lower)),abs(np.log(values[name]/upper)))
        report.append((f'{name}_near_bound',float(distance<1e-3)))
        report.append((f'{name}_structurally_unused',float(not np.any(derivative))))
    report += [(f'normalized_score_{n}', z) for n, z in zip(values, estimate.normalized_scores)]
    report += [(f'{n}_at_bound', float(b)) for n, b in zip(values, estimate.at_bound)]
    if solution.quality is not None:
        solution = replace(solution, quality=replace(solution.quality,
            q_method=solution.quality.q_method+'; Q/score conditional on selected EB hyperparameters'))
    report.append(('hyperparameter_response_propagated', float(propagate)))
    return replace(solution, hyperparameters=tuple(report))
