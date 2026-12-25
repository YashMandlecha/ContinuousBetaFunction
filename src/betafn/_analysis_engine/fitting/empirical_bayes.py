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

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
from scipy import linalg, optimize

from .joint import JointProblem, JointSolution
from .polynomial import FitError

# Width upper bound raised from 10 to 1e3 (24 Dec 2026): compactified w-basis
# coefficients are themselves O(1-10), so 10 could bind without a reason; a
# width at 1e3 is a flat prior (data-determined coefficients), never a switch-off.
BOUNDS = {'width': (1e-8, 1e3), 'decay': (.02, 2.5)}


@dataclass(frozen=True)
class Linearization:
    """Whitened prior columns F (in prior coordinates z), flat columns G, residual r, covariance C."""
    prior: np.ndarray
    flat: np.ndarray
    residual: np.ndarray
    covariance: np.ndarray


    def covariance_contraction(self, projection):
        return projection@self.covariance@projection.T

    @cached_property
    def flat_basis(self):
        if not self.flat.shape[1]:return None
        norms=np.linalg.norm(self.flat,axis=0)
        if np.any(norms==0):raise FitError('unidentified flat direction in empirical Bayes')
        q,triangular=linalg.qr(self.flat/norms,mode='economic')
        singular=linalg.svdvals(triangular)
        if singular[-1]<=max(self.flat.shape)*np.finfo(float).eps*singular[0]:
            raise FitError('rank-deficient empirical-Bayes flat design')
        return q


# Exact low-rank row contractions adapted from Peterson's
# GradientFlowRGToolkit 5d07b1d (MIT), retaining the local prior/solver policy.
@dataclass(frozen=True)
class _RowBasis:
    """Orthonormal basis Q of the base design span [F, G], with C Q and Q' C Q, built once per base state."""
    q: np.ndarray
    cq: np.ndarray
    qcq: np.ndarray


def _row_basis(state: Linearization) -> _RowBasis:
    q, _ = linalg.qr(np.hstack((state.prior, state.flat)), mode='economic')
    cq = state.covariance@q
    qcq = q.T@cq
    return _RowBasis(q, cq, (qcq+qcq.T)/2)


@dataclass(frozen=True)
class _OneRowLinearization(Linearization):
    """A change in one row and column of the symmetric base covariance.

    The design changes only in the same row, so every moment projection b of
    this state has rows in span(Q, e_i), Q the base design basis. With the
    orthonormal Z = [Q, e], e = (e_i - Q Q_i')/|.|, b C' b' = (b Z)(Z' C' Z)(b Z)'
    exactly, and Z' C' Z is a rank-two update of cached Q' C Q: O(n k p) per
    row instead of O(k n^2). The span condition is checked; outside it (or
    for a near-unit-leverage row) the direct contraction is used.
    """
    index: int
    covariance_row: np.ndarray
    basis: _RowBasis | None = field(default=None, repr=False, compare=False)

    def _direct(self, projection: np.ndarray) -> np.ndarray:
        index = self.index
        difference = self.covariance_row-self.covariance[index]
        product = projection@self.covariance
        product += projection[:, index, None]*difference[None, :]
        # For the replaced column, evaluate the dot product directly.
        product[:, index] = projection@self.covariance_row
        return product@projection.T

    def covariance_contraction(self, projection: np.ndarray) -> np.ndarray:
        if self.basis is None:
            return self._direct(projection)
        i, q, cq, qcq = self.index, self.basis.q, self.basis.cq, self.basis.qcq
        qi = q[i]
        e = -(q@qi); e[i] += 1.
        norm = np.sqrt(max(1.-qi@qi, 0.))
        if norm < 1e-4:
            return self._direct(projection)
        e /= norm
        pq, pe = projection@q, projection@e
        outside = projection-pq@q.T-np.outer(pe, e)
        if np.linalg.norm(outside) > 1e-10*np.linalg.norm(projection):
            return self._direct(projection)
        ce = (self.covariance[i]-cq@qi)/norm                          # C e, C symmetric
        p = len(qi)
        zcz = np.empty((p+1, p+1))
        zcz[:p, :p] = qcq; zcz[:p, p] = zcz[p, :p] = q.T@ce; zcz[p, p] = e@ce
        delta = self.covariance_row-self.covariance[i]
        zi = np.append(qi, e[i]); zd = np.append(q.T@delta, e@delta)
        zcz += np.outer(zi, zd)+np.outer(zd, zi)-delta[i]*np.outer(zi, zi)
        pz = np.hstack((pq, pe[:, None]))
        return pz@zcz@pz.T


@dataclass(frozen=True)
class _LinearizedRows:
    prior: np.ndarray
    flat: np.ndarray
    residual: np.ndarray
    slope: np.ndarray
    scale: np.ndarray


def _measurement_errors(problem: JointProblem) -> np.ndarray:
    errors = np.sqrt(np.diag(problem.covariance))
    if problem.quadrature_weights is not None:
        errors = errors/np.sqrt(np.tile(problem.quadrature_weights, 2 if problem.options.coupling_errors else 1))
    return errors


def _latent_covariance(covariance: np.ndarray, fx: np.ndarray, d: np.ndarray,
                       rows: slice = slice(None), cols: slice = slice(None)) -> np.ndarray:
    n = len(fx)
    cxx, cxy, cyy = covariance[:n, :n], covariance[:n, n:], covariance[n:, n:]
    return (cyy[rows, cols]+fx[rows, None]*cxx[rows, cols]*fx[None, cols]
            -fx[rows, None]*cxy[rows, cols]-cxy.T[rows, cols]*fx[None, cols])/np.outer(d[rows], d[cols])


def _linearization(problem: JointProblem, rows: _LinearizedRows) -> Linearization:
    if problem.options.coupling_errors:
        covariance = _latent_covariance(problem.covariance, rows.slope, rows.scale)
    else:
        covariance = problem.covariance/np.outer(rows.scale, rows.scale)
    return Linearization(rows.prior, rows.flat, rows.residual, (covariance+covariance.T)/2)


def _perturb_row(problem: JointProblem, state: Linearization, base: _LinearizedRows,
                 alternative: _LinearizedRows, index: int, basis: _RowBasis | None = None) -> Linearization:
    # The alternatives contain the independently evaluated perturbation for
    # every row. For this score use only the change at the selected source.
    prior, flat, residual = state.prior.copy(), state.flat.copy(), state.residual.copy()
    prior[index] = alternative.prior[index]
    flat[index] = alternative.flat[index]
    residual[index] = alternative.residual[index]
    fx, d = base.slope.copy(), base.scale.copy()
    fx[index], d[index] = alternative.slope[index], alternative.scale[index]
    axis = slice(index, index+1)
    row = _latent_covariance(problem.covariance, fx, d, rows=axis)
    column = _latent_covariance(problem.covariance, fx, d, cols=axis)
    return _OneRowLinearization(prior, flat, residual, state.covariance, index, (row[0]+column[:, 0])/2, basis)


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

    @property
    def hyperparameter_penalty(self):
        penalty = getattr(self.continuum, 'hyperparameter_penalty', None)
        if penalty == 'gamma2':
            # Proper only for widths shared by >= 2 coordinates (see the model field).
            sizes = {width: size for width, _, size in self.continuum._estimated_blocks()}
            if self.cutoff_count:
                sizes['cutoff_width'] = self.cutoff_count
            small = sorted(name for name, size in sizes.items() if size < 2)
            if small:
                raise FitError(f'hyperparameter_penalty="gamma2" is improper for {", ".join(small)}: a width '
                               'estimated from one coordinate has no penalized maximum. Hold it fixed '
                               '(empirical_bayes_taylor=False for the Taylor block).')
        return penalty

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


def _linearized_rows(problem: JointProblem, parameters: np.ndarray, errors: np.ndarray) -> _LinearizedRows:
    from ._uncorrelated_joint import _partials
    n, k = len(problem.x), problem.bound.parameter_count
    m = problem.bound.gaussian_prior_count
    latent=problem.options.coupling_errors
    sx, sy = (errors[:n], errors[n:]) if latent else (np.zeros(n), errors)
    x = problem.x
    baseline, design, _ = _partials(problem, x, np.zeros(k))
    _, _, fx = _partials(problem, x, np.asarray(parameters))
    d = np.sqrt(sy**2+(sx*fx)**2)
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
    return _LinearizedRows(prior, whitened[:, m:], residual+continuum_prior@offset,fx,d)


def linearize(problem: JointProblem, solution: JointSolution) -> Linearization:
    return _linearization(problem,_linearized_rows(problem,solution.means,_measurement_errors(problem)))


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
    s_mat = bf@bf.T+state.covariance_contraction(b)                            # Fh^T Q_R (K + C) Q_R Fh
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
    qg=state.flat_basis
    if qg is not None:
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
    bf=b@fh;s=bf@bf.T+state.covariance_contraction(b)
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
    # One estimated hyperparameter: number of admissible (KKT) points found by
    # the exhaustive bracketing scan; >1 means the moment equations are not
    # unique and the selection rule (largest integrated estimating function) applied.
    solutions: int = 1


def _bounds(name: str) -> tuple[float, float]:
    return BOUNDS['width' if name.endswith('width') else 'decay']


# Largest admissible residual of the bound-constrained (KKT) moment equations,
# in units of the score's null standard deviation. A converged root is ~1e-10.
KKT_TOLERANCE = 1e-6


def penalty_scores(names: tuple[str, ...], penalty: str | None) -> np.ndarray:
    """d log p(h) / d log h of the declared hyperprior, added to the raw scores."""
    if penalty is None:
        return np.zeros(len(names))
    if penalty == 'gamma2':
        # Gamma(2, rate->0) on a width s: log p = log s + const, d/dlog s = 1.
        # Decays carry no penalty (a decay is not a variance component).
        return np.array([1. if n.endswith('width') else 0. for n in names])
    raise FitError(f'unknown empirical-Bayes hyperparameter penalty {penalty!r}')


def solve_hyperparameters(state: Linearization, continuum: object) -> Hyperparameters:
    """Solve the moment equations for every declared hyperparameter inside bounds.

    The bounded problem is a nonlinear complementarity problem: an interior
    hyperparameter has a zero score, one at its lower (upper) bound a score <= 0
    (>= 0). It is solved as the root of z - clip(z + score(z)) (projected
    equation), and the root is VERIFIED: if no point satisfies these conditions
    to KKT_TOLERANCE the fit fails. Before 2026-12-24 a least-squares minimum of
    the scores was accepted silently even when it was not a solution.
    """
    names = continuum.hyperparameter_names
    lower = np.log([_bounds(n)[0] for n in names]); upper = np.log([_bounds(n)[1] for n in names])
    positive=continuum.positive_four_loop
    penalty=penalty_scores(names, getattr(continuum, 'hyperparameter_penalty', None))
    if positive and np.any(penalty):
        raise FitError('the hyperparameter penalty is not defined for the half-normal four-loop branch')
    unused=np.array([not np.any(d) for d in continuum.prior_log_derivatives()])

    def model(z: np.ndarray) -> object:
        return continuum.with_values({n:float(np.exp(v)) for n,v in zip(names,z)})

    def raw(z):
        candidate = model(z)
        if candidate.positive_four_loop:value,sd,_=positive_scores(state,candidate)
        else:value, sd = general_scores(state, candidate.prior_scales(), candidate.prior_log_derivatives())
        return value+penalty, sd

    def normalized(z):
        value, sd = raw(z)
        return value/sd

    def equations(z: np.ndarray) -> np.ndarray:
        # Complementarity: a score pointing out of the box at an active bound
        # is an admissible boundary solution and does not distort the others.
        return z-np.clip(z+normalized(z),lower,upper)

    start = np.clip(np.log([continuum.value(n) for n in names]), lower+1e-9, upper-1e-9)
    selected=np.flatnonzero(~unused)

    def solve(z0, free):
        if not len(free):
            return z0, None
        def complete(values):
            z=z0.copy();z[free]=values;return z
        result=optimize.least_squares(lambda values:equations(complete(values))[free],
            z0[free],bounds=(lower[free],upper[free]),xtol=1e-12,ftol=1e-14,gtol=1e-14)
        return complete(result.x), result

    if len(selected) == 1:
        # Exact for one estimated hyperparameter: scan the whole bounded range,
        # bracket every root and keep all admissible (KKT) points. A gradient
        # solver can stall between a sign change and leave a solvable problem
        # unsolved (seen on real data, 24 Dec 2026).
        z, count = _one_dimensional(selected[0], start, lower, upper, raw)
        residual = np.abs(equations(z)[selected])
        if np.max(residual) > KKT_TOLERANCE:
            raise FitError(f'empirical-Bayes bracketing returned a non-solution (KKT residual {np.max(residual):.2e})')
        at_bound = tuple(bool(abs(z[i]-lower[i]) < 1e-6 or abs(z[i]-upper[i]) < 1e-6) for i in range(len(names)))
        return Hyperparameters(tuple((n, float(np.exp(v))) for n, v in zip(names, z)),
                               tuple(float(e) for e in normalized(z)), at_bound, True,
                               float(np.max(residual)), count)
    z, result = solve(start, selected)
    # Active-set completion. A width whose score keeps one sign as it shrinks
    # has a flat normalized score (value and SD both scale with width^2), so a
    # gradient solver stalls on the plateau instead of reaching the bound where
    # the complementarity condition holds. Move every coordinate that is not
    # solved to the bound its score points to and re-solve the others; the
    # result is accepted only if the full KKT system then holds.
    active = np.zeros(len(names), bool)
    for _ in range(len(selected)):
        residual = np.abs(equations(z))
        pending = [i for i in selected if not active[i] and residual[i] > KKT_TOLERANCE]
        if not pending:
            break
        score = normalized(z)
        worst = max(pending, key=lambda i: residual[i])
        active[worst] = True
        z = z.copy(); z[worst] = lower[worst] if score[worst] < 0 else upper[worst]
        z, polished = solve(z, np.array([i for i in selected if not active[i]], dtype=int))
        if polished is not None:
            result = polished
    scores_at = normalized(z)
    residual = np.abs(equations(z)[selected])
    if (result is not None and not result.success) or not len(residual) or np.max(residual) > KKT_TOLERANCE:
        detail = ', '.join(f'{n}={np.exp(v):.3g} (score {sc:+.2e})'
                           for n, v, sc, u in zip(names, z, scores_at, unused) if not u)
        raise FitError('empirical-Bayes moment equations have no solution inside the bounds '
                       f'(largest KKT residual {np.max(residual) if len(residual) else np.nan:.2e} > {KKT_TOLERANCE:g}; '
                       f'{detail}). Use a fixed prior, prior_mode="none", fewer EB hyperparameters '
                       '(empirical_bayes_decay=False) or the boundary-avoiding hyperparameter_penalty="gamma2".')
    at_bound = tuple(bool(abs(z[i]-lower[i]) < 1e-6 or abs(z[i]-upper[i]) < 1e-6) for i in range(len(names)))
    return Hyperparameters(tuple((n, float(np.exp(v))) for n, v in zip(names, z)),
                           tuple(float(e) for e in scores_at), at_bound, True,
                           float(np.max(residual)))


ONE_DIMENSIONAL_GRID = 241   # log-spaced points over the bounds (spacing ~ x1.11 in width)


def _one_dimensional(i, start, lower, upper, raw):
    """All KKT points of one bounded log-hyperparameter, and the selected one.

    Admissible points: interior roots where the score changes sign from + to -
    (local maxima of the integrated estimating function F(v) = int score dv,
    which is the restricted log-likelihood when the working weights equal the
    covariance), the lower bound if its score is <= 0, the upper bound if >= 0.
    The selected point maximizes F (trapezoid on the scan plus the candidates).
    """
    def score(v):
        z = start.copy(); z[i] = v
        return float(raw(z)[0][i])
    grid = np.linspace(lower[i], upper[i], ONE_DIMENSIONAL_GRID)
    values = np.array([score(v) for v in grid])
    candidates = []
    if values[0] <= 0:
        candidates.append(grid[0])
    if values[-1] >= 0:
        candidates.append(grid[-1])
    for k in np.flatnonzero((values[:-1] > 0) & (values[1:] <= 0)):
        if values[k+1] == 0:
            candidates.append(grid[k+1]); continue
        candidates.append(optimize.brentq(score, grid[k], grid[k+1], xtol=1e-13, rtol=1e-14, maxiter=200))
    if not candidates:   # cannot happen for a continuous score; kept as a guard
        raise FitError('empirical-Bayes bracketing found no admissible point')
    points = np.unique(np.r_[grid, candidates])
    point_values = np.array([values[np.flatnonzero(grid == v)[0]] if np.any(grid == v) else score(v) for v in points])
    integral = np.r_[0., np.cumsum(.5*(point_values[1:]+point_values[:-1])*np.diff(points))]
    objective = [integral[np.searchsorted(points, c)] for c in candidates]
    z = start.copy(); z[i] = candidates[int(np.argmax(objective))]
    return z, len(candidates)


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
    penalty = penalty_scores(model.hyperparameter_names, getattr(model, 'hyperparameter_penalty', None))
    scales = model.prior_scales()
    b,fh=_moment_projection(state,scales)
    v = b@state.residual
    bf = b@fh
    smat = bf@bf.T+state.covariance_contraction(b)
    normalized, gradients = [], []
    for derivative, extra in zip(model.prior_log_derivatives(), penalty):
        d = 2*np.asarray(derivative)
        raw = .5*(v@(d*v)-np.sum(d*np.diag(smat)))+extra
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
    errors = _measurement_errors(fixed)
    base_rows = _linearized_rows(fixed,solution.means,errors)
    base_state = _linearization(fixed,base_rows)
    base_state.covariance.setflags(write=False)

    def model_at(z: np.ndarray) -> object:
        return continuum.with_values({n:float(np.exp(v)) for n,v in zip(names,z)})

    def stationarity(state: Linearization, z: np.ndarray, residual_gradient: bool = False
                     ) -> tuple[np.ndarray, np.ndarray]:
        # The estimator solves the KKT system: the normalized (penalized) scores
        # of the FREE hyperparameters vanish, active/unused ones stay fixed.
        # Its implicit response therefore differentiates q[free] = 0 (before
        # 2026-12-24 the least-squares stationarity sum_i q_i dq_i/dh was used,
        # which matched the old least-squares estimator, not a root).
        q, qr = _score_derivatives(state, model_at(z))
        return q[free], (qr[free] if residual_gradient else None)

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
        # Pointwise x dependence: evaluate all +/- row changes in two calls.
        delta=step*np.maximum(np.abs(fixed.x),1e-3)
        yp,ym=fixed.means.copy(),fixed.means.copy()
        yp[:n]+=delta;ym[:n]-=delta
        plus=_linearized_rows(replace(fixed,x=fixed.x+delta,means=yp),solution.means,errors)
        minus=_linearized_rows(replace(fixed,x=fixed.x-delta,means=ym),solution.means,errors)
        gx=np.empty((len(free),n));basis=_row_basis(base_state)
        for j in range(n):
            sp=_perturb_row(fixed,base_state,base_rows,plus,j,basis)
            sm=_perturb_row(fixed,base_state,base_rows,minus,j,basis)
            gx[:,j]=(stationarity(sp,h)[0]-stationarity(sm,h)[0])/(2*delta[j])
        gy=np.c_[gx,gy]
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


def solve_empirical_bayes(problem: JointProblem, *, iterations: int = 100, propagate: bool = True) -> JointSolution:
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
               ('hyperparameter_outer_iterations', float(outer_iteration+1)),
               ('hyperparameter_solutions', float(estimate.solutions))]
    derivatives = continuum.prior_log_derivatives()
    for name,derivative in zip(values, derivatives):
        lower,upper=_bounds(name)
        distance=min(abs(np.log(values[name]/lower)),abs(np.log(values[name]/upper)))
        report.append((f'{name}_near_bound',float(distance<1e-3)))
        report.append((f'{name}_structurally_unused',float(not np.any(derivative))))
    report += [(f'normalized_score_{n}', z) for n, z in zip(values, estimate.normalized_scores)]
    report += [(f'{n}_at_bound', float(b)) for n, b in zip(values, estimate.at_bound)]
    report.append(('hyperparameter_penalty_gamma2', float(getattr(continuum, 'hyperparameter_penalty', None) == 'gamma2')))
    report.append(('hyperparameter_boundary_solution', float(any(estimate.at_bound))))
    if solution.quality is not None:
        solution = replace(solution, quality=replace(solution.quality,
            q_method=solution.quality.q_method+'; Q/score conditional on selected EB hyperparameters'))
    report.append(('hyperparameter_response_propagated', float(propagate)))
    return replace(solution, hyperparameters=tuple(report))
