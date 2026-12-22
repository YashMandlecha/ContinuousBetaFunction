"""Full-covariance mixture moments with retained upstream gvar dependencies.

Mixture moments: Curtis Peterson, user-supplied Thesis Appendix D,
Eqs. (D.34)-(D.35); digest in docs/intermediate-interpolation.md.
BAIC/BPIC/PPIC: Neil and Sitison, https://doi.org/10.1103/PhysRevD.109.014510,
Eqs. (65), (75), (83), (89). The ancestor-preserving construction and
cross-time extension are toolkit choices documented in
docs/adr/0001-model-average-dependencies.md.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

import gvar as gv
import numpy as np
from scipy import linalg
from scipy.special import logsumexp

from betafn._analysis_engine.core.errors import ConfigurationError
from .polynomial import FitError
from .interpolation_models import InterpolationModel
from .interpolation_fit import InterpolationFit, NumericFitProblem, NumericFitSolution


class InformationCriterion(Enum):
    Automatic = "automatic"
    BAIC = "BAIC"
    BPIC = "BPIC"
    PPIC = "PPIC"
    Equal = "equal"


@dataclass(frozen=True)
class PredictiveSamples:
    """Independent observation vectors, not bootstrap replicas of the mean.

    Columns match [x_1..x_n, beta_1..beta_n] when coupling_errors=True,
    otherwise beta alone. Their sample covariance/N must describe the input
    mean covariance. Raw autocorrelated MCMC histories are not eligible.
    """
    observations: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        array = np.asarray(self.observations,dtype=float)
        if array.ndim != 2 or len(array)<2 or not array.shape[1] or not np.all(np.isfinite(array)):
            raise ConfigurationError("predictive samples require at least two finite observation vectors")
        object.__setattr__(self,'observations',tuple(tuple(float(v) for v in row) for row in array))


@dataclass(frozen=True)
class ModelAverage:
    models: tuple[InterpolationModel, ...]
    criterion: InformationCriterion = InformationCriterion.Automatic
    prior_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        from .interpolation_models import AdditivePerturbativeModel, MultiplicativePerturbativeModel, RationalModel, ConstantOffsetModel
        from .polynomial import PolynomialModel
        object.__setattr__(self,'models',tuple(self.models))
        if not self.models or any(not isinstance(model,(PolynomialModel,AdditivePerturbativeModel,MultiplicativePerturbativeModel,RationalModel,ConstantOffsetModel)) for model in self.models):
            raise ConfigurationError("ModelAverage requires one or more supported fit models; nesting is not supported")
        if not isinstance(self.criterion,InformationCriterion):
            raise ConfigurationError("criterion must be an InformationCriterion")
        if self.prior_weights is not None:
            weights = tuple(self.prior_weights)
            if len(weights)!=len(self.models) or not np.all(np.isfinite(weights)) or min(weights)<=0:
                raise ConfigurationError("prior_weights must contain one positive finite value per model")
            object.__setattr__(self,'prior_weights',weights)


@dataclass(frozen=True)
class ModelWeightEvidence:
    criterion: InformationCriterion
    score: float
    detail: str


def information_score(
    problem: NumericFitProblem, solution: NumericFitSolution,
    criterion: InformationCriterion, samples: PredictiveSamples | None,
) -> ModelWeightEvidence:
    if solution.prior_factor is not None and criterion is not InformationCriterion.Equal:
        raise FitError('regularized interpolation requires a prior-aware model score; flat-prior BAIC/BPIC/PPIC are not applicable')
    chosen = criterion
    if chosen is InformationCriterion.Automatic:
        chosen = InformationCriterion.PPIC if samples is not None else InformationCriterion.BAIC
    k = len(solution.parameters)
    if chosen is InformationCriterion.Equal:
        return ModelWeightEvidence(chosen,0.,'equal model probabilities before optional prior weights')
    if chosen is InformationCriterion.BAIC:
        reason = 'no independent predictive observations supplied; automatic BAIC' if criterion is InformationCriterion.Automatic else 'Neil–Sitison Eq. (65)'
        return ModelWeightEvidence(chosen,solution.chi2+2*k,reason)
    if chosen is InformationCriterion.BPIC:
        return ModelWeightEvidence(chosen,solution.chi2+3*k,'Neil–Sitison Eq. (75), flat coefficient priors; measured x is joint likelihood data')
    if samples is None:
        raise FitError("PPIC requires independent observation vectors; means and covariance alone are insufficient")
    observations = np.asarray(samples.observations)
    n, dimension = observations.shape
    if dimension != len(problem.means):
        raise FitError("predictive sample columns do not match the joint likelihood vector")
    sample_covariance = np.atleast_2d(np.cov(observations,rowvar=False,ddof=1))
    if not np.allclose(observations.mean(axis=0),problem.means,rtol=1e-7,atol=1e-10):
        raise FitError("predictive sample means do not match the fitted means")
    if not np.allclose(sample_covariance/n,problem.covariance,rtol=1e-5,atol=1e-12*np.max(np.diag(problem.covariance))):
        raise FitError("predictive sample covariance/N does not match the fitted mean covariance")
    if not problem.bound.linear or problem.options.coupling_errors:
        from ._predictive import nlo_ppic
        score, truncated = nlo_ppic(problem,solution,observations)
        return ModelWeightEvidence(chosen,score,
                                   f'Neil–Sitison Eq. (89), optimally truncated NLO Laplace; {truncated}/{n} corrections truncated')
    # For a linear model with known x, integrate Eq. (83) exactly instead of
    # expanding the Gaussian integral. The common data-only constant cancels
    # from model weights and puts the score on the same scale as Eq. (89).
    predictive_covariance = sample_covariance + solution.prediction_jacobian@solution.covariance@solution.prediction_jacobian.T
    root = linalg.cholesky(predictive_covariance,lower=True)
    residual = linalg.solve_triangular(root,(observations-solution.prediction).T,lower=True)
    logdet = 2*np.log(np.diag(root)).sum()-np.linalg.slogdet(sample_covariance)[1]
    score = float(np.sum(residual**2)+n*logdet-(n-1)*dimension+2*k)
    return ModelWeightEvidence(chosen,score,'Neil–Sitison Eq. (83), exact Gaussian posterior predictive integral')


def model_weights(evidence: Sequence[ModelWeightEvidence], priors: Sequence[float]) -> tuple[float, ...]:
    logs = -.5*np.array([item.score for item in evidence])+np.log(priors)
    if not np.all(np.isfinite(logs)):
        raise FitError("non-finite model scores")
    return tuple(float(value) for value in np.exp(logs-logsumexp(logs)))


@dataclass(frozen=True)
class _NoiseBasis:
    positions: dict[int, int]
    blocks: tuple[tuple[np.ndarray, np.ndarray], ...]
    size: int

    def coefficients(self, value: gv.GVar) -> np.ndarray:
        """Whiten one sparse derivative without forming an output covariance."""
        derivative = gv.disassemble([value])[0][1]
        gradient = np.zeros(self.size)
        gradient[[self.positions[int(i)] for i in derivative.indices()]] = derivative.values()
        output = np.empty(self.size)
        for indices, root in self.blocks:
            output[indices] = gradient[indices]*root if root.ndim == 1 else gradient[indices] @ root
        return output


def _primary_covariance_factor(covariance):
    """Factor in dimensionless correlation units, retaining all positive modes.

    Scaling is an invertible change of units, not shrinkage or a statistical
    eigenvalue cutoff. Only negative eigenvalues consistent with eigensolver
    roundoff can be set to zero. Invalid source covariances still reject.
    """
    covariance=np.asarray(covariance,float)
    diagonal=np.diag(covariance)
    if not np.isfinite(covariance).all() or np.any(diagonal<=0):
        raise FitError('source covariance has nonfinite entries or nonpositive primary variances')
    scales=np.sqrt(diagonal)
    correlation=covariance/scales[:,None]/scales[None,:]
    symmetry_tolerance=64*len(scales)*np.finfo(float).eps*max(1.,np.max(np.abs(correlation)))
    asymmetry=float(np.max(np.abs(correlation-correlation.T)))
    if asymmetry>symmetry_tolerance:
        raise FitError(f'source covariance is asymmetric in correlation units: '
                       f'asymmetry={asymmetry:.6g}, tolerance={symmetry_tolerance:.6g}, '
                       f'block size={len(scales)}; inspect the upstream covariance')
    correlation=(correlation+correlation.T)/2
    try:
        root=linalg.cholesky(correlation,lower=True)
    except linalg.LinAlgError:
        eigenvalues,vectors=linalg.eigh(correlation)
        tolerance=64*len(scales)*np.finfo(float).eps*max(1.,np.max(np.abs(eigenvalues)))
        if eigenvalues[0]<-tolerance:
            raise FitError('model-average source covariance is not positive semidefinite: '
                           f'minimum correlation eigenvalue={eigenvalues[0]:.6g}, '
                           f'roundoff tolerance={tolerance:.6g}, block size={len(scales)}; '
                           'disabling model averaging or the source diagram does not repair it')
        root=vectors*np.sqrt(np.maximum(eigenvalues,0.))
    return scales[:,None]*root


def _evalcov_blocks_compressed(g):
    """gv.evalcov_blocks(g, compress=True), line-for-line (gvar 13.1.7 _utilities.pyx),
    except that each connected component's members are taken from one stable argsort
    of the component labels instead of scanning all variables per component
    (`allvar[key == ib]`), which is quadratic: ~4 min for 8e5 singleton primaries.
    The returned index arrays, block order, matrices and SDs are identical.
    """
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix
    varlist = np.array(g).flat[:]
    nvar = len(varlist)
    if nvar <= 0:
        return [(np.array([], dtype=np.intp), np.array([]))]
    if nvar == 1:
        return [(np.array([0], dtype=np.intp), np.array([varlist[0].sdev]))]
    cov = varlist[0].cov
    ivlist_id = {}
    ivlist_idset = {}
    ivset_iv = [set() for _ in range(nvar)]
    nzeros = 0
    for iv, gi in enumerate(varlist):
        if gi.cov is not cov:
            raise ValueError('Incompatible GVars.')
        idset = frozenset(cov.blockid(int(i)) for i in gi.internaldata[1].indices())
        if idset not in ivlist_idset:
            for id_ in idset:
                if id_ not in ivlist_id:
                    ivlist_id[id_] = [iv]
                else:
                    ivlist_id[id_].append(iv)
                ivset_iv[iv].update(ivlist_id[id_])
            ivlist_idset[idset] = list(ivset_iv[iv])
        else:
            ivlist_idset[idset].append(iv)
            ivset_iv[iv] = set(ivlist_idset[idset])
        nzeros += iv - len(ivset_iv[iv]) + 1
    nvalmax = nvar*(nvar+1)//2
    if nzeros <= nvalmax/2:
        return gv.evalcov_blocks_dense(varlist, compress=True, verify=False)
    counts = np.fromiter((len(s) for s in ivset_iv), dtype=np.intp, count=nvar)
    rows = np.repeat(np.arange(nvar, dtype=np.intp), counts)
    cols = np.fromiter((j for s in ivset_iv for j in s), dtype=np.intp, count=int(counts.sum()))
    graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)))
    nb, key = connected_components(graph, directed=False)
    order = np.argsort(key, kind='stable')
    bounds = np.searchsorted(key[order], np.arange(nb+1))
    blocks = [([], [])]
    for ib in range(nb):
        idx = order[bounds[ib]:bounds[ib+1]]
        if len(idx) == 1:
            i = idx[0]
            blocks[0][0].append(i)
            blocks[0][1].append(varlist[i].sdev)
        else:
            bcov = gv.evalcov(varlist[idx], verify=False)
            allbcov = np.arange(bcov.shape[0])
            snb, skey = connected_components(bcov != 0, directed=False, connection='strong')
            for sib in range(snb):
                sidx = idx[skey == sib]
                if len(sidx) == 1:
                    i = sidx[0]
                    blocks[0][0].append(i)
                    blocks[0][1].append(varlist[i].sdev)
                else:
                    bidx = allbcov[skey == sib]
                    sbcov = np.array(bcov[bidx[:, None], bidx])
                    blocks.append((np.array(sidx, dtype=np.intp), sbcov))
    blocks[0] = (np.array(blocks[0][0], dtype=np.intp), np.array(blocks[0][1], dtype=float))
    return blocks


@dataclass(frozen=True)
class IndependentFluctuations:
    """Lazy independent model worlds, sharing one factorization of source blocks.

    No uncertainty sources are allocated while fitting or drawing bands. On
    scientific evaluation, each world needs only independent unit Gaussians,
    not another dense covariance or copies of every model's parameters. Private
    memoization fixes their identities across calls/times without changing any
    scientific value. All returned noises belong to the ancestors' GVar store.
    """
    sources: tuple[gv.GVar, ...]
    _basis_cache: list[_NoiseBasis] = field(default_factory=list, init=False, repr=False, compare=False)
    _worlds: dict[int, np.ndarray] = field(default_factory=dict, init=False, repr=False, compare=False)
    _spread: dict[int, gv.GVar] = field(default_factory=dict, init=False, repr=False, compare=False)

    def _basis(self) -> _NoiseBasis:
        if self._basis_cache:
            return self._basis_cache[0]
        # gvar 13's dependencies() binds reconstructed primaries to its default
        # store. Explicitly rebind their derivative vectors to the source store
        # before reading covariance (also supports user-owned GVar factories).
        dependencies = gv.reassemble(gv.disassemble(gv.dependencies(self.sources, all=True)),
                                     cov=self.sources[0].cov)
        positions = {int(item[1].indices()[0]): i for i, item in enumerate(gv.disassemble(dependencies))}
        blocks: list[tuple[np.ndarray, np.ndarray]] = []
        for indices, covariance in _evalcov_blocks_compressed(dependencies):
            if not len(indices):
                continue
            if covariance.ndim == 1:
                # In compress=True's singleton block these are standard deviations.
                root = covariance
            else:
                root = _primary_covariance_factor(covariance)
            blocks.append((indices, root))
        basis = _NoiseBasis(positions, tuple(blocks), len(dependencies))
        self._basis_cache.append(basis)
        return basis

    def copy(self, values: np.ndarray, *, world: int) -> np.ndarray:
        """Copy centered fluctuations, retaining joint covariance within a world."""
        basis = self._basis()
        if not basis.size:
            return values*0.
        if world not in self._worlds:
            factory = gv.gvar_factory(self.sources[0].cov)
            self._worlds[world] = factory(np.zeros(basis.size), np.ones(basis.size))
        noise = self._worlds[world]
        output = [gv.gvar_function(noise, 0., basis.coefficients(value)) for value in values.flat]
        return np.asarray(output, dtype=object).reshape(values.shape)

    def spread(self, world: int) -> gv.GVar:
        if world not in self._spread:
            self._spread[world] = gv.gvar_factory(self.sources[0].cov)(0., 1.)
        return self._spread[world]


def independent_copy(values: Sequence[gv.GVar]) -> tuple[gv.GVar, ...]:
    """Independent joint copy without duplicating dense primary covariance blocks."""
    if not values:
        return ()
    noise = IndependentFluctuations(tuple(values))
    return tuple(gv.mean(values) + noise.copy(np.asarray(values, dtype=object), world=0))


@dataclass(frozen=True)
class AveragedInterpolationFit:
    members: tuple[InterpolationFit, ...]
    weights: tuple[float, ...]
    weight_evidence: tuple[ModelWeightEvidence, ...]
    member_indices: tuple[int, ...]
    fluctuations: IndependentFluctuations

    @property
    def domain(self) -> tuple[float, float]:
        return max(fit.domain[0] for fit in self.members),min(fit.domain[1] for fit in self.members)

    def evaluate(self, x: float | Sequence[float]) -> gv.GVar | np.ndarray:
        predictions = [np.asarray(fit.evaluate(x), dtype=object) for fit in self.members]
        average = sum(weight*value for weight,value in zip(self.weights,predictions))
        mean = gv.mean(average)
        # Save the original estimator: later corrections must not enter residuals.
        estimator = average
        if sum(weight > 0. for weight in self.weights) == 1:
            return np.asarray(average).item() if np.ndim(average) == 0 else average
        for index, (world, weight) in enumerate(zip(self.member_indices, self.weights)):
            if weight == 0.:
                continue
            residual = np.asarray(predictions[index] - estimator, dtype=object)
            average = average + np.sqrt(weight)*self.fluctuations.copy(residual, world=world)
            average = average + np.sqrt(weight)*(gv.mean(predictions[index])-mean)*self.fluctuations.spread(world)
        return np.asarray(average).item() if np.ndim(average) == 0 else average
