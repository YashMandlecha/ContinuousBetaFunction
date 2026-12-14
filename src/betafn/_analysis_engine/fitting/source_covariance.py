"""Evaluate derived covariance through primary factors to avoid cancellation.

Differentiated flow observables can involve large cancelling coefficients.
Factoring the primary covariance before applying those derivatives preserves
positive semidefiniteness to floating-point precision. This is a numerical
evaluation strategy, not a statistical covariance estimator or regulator.
"""
from __future__ import annotations

from collections.abc import Sequence
import gvar as gv
import numpy as np
from scipy import sparse

from .model_average import IndependentFluctuations


def source_distribution(values, *, coordinates, source_id, provenance, memory_limit_mib=512):
    """Joint Gaussian snapshot of supplied GVars through primary factors.

    Keeps all supplied cross-correlations, including singular derived supports.
    Cuts external GVar ancestry: import related quantities together and select
    views afterward. This does not infer covariance-estimation uncertainty.
    Uses the existing primary-factor roundoff policy, with no positive-mode cut.
    """
    from ..core.distributions import JointDistribution, DistributionError
    values = tuple(values)
    if not values or any(not isinstance(v, gv.GVar) for v in values):
        raise DistributionError('Supply a nonempty joint vector of GVars')
    if any(v.cov is not values[0].cov for v in values):
        raise DistributionError('Import GVars sharing one primary covariance store')
    used = set()
    for value in values:
        used.update(map(int, value.internaldata[1].indices()))
    n, d = len(used), len(values)
    # Primary factorization, derivative vectors and immutable output copy.
    estimate = 32*n*n + 24*d*n + 16*d
    if not np.isfinite(memory_limit_mib) or memory_limit_mib <= 0 or estimate > memory_limit_mib*1024**2:
        raise DistributionError('GVar source-factor extraction exceeds memory budget')
    basis = IndependentFluctuations(values)._basis()
    factor = np.empty((d, basis.size))
    for i, value in enumerate(values):
        factor[i] = basis.coefficients(value)
    return JointDistribution(tuple(coordinates), gv.mean(values)[None], [0.], factor[None],
                             source_id, tuple(provenance) + (
                                 'Gaussian snapshot of supplied GVars; external ancestry cut',
                                 'Primary-factor policy retains all positive modes; negative roundoff bounded by 64*n*eps*scale',
                             ), memory_limit_mib=memory_limit_mib)


def source_covariance(values: Sequence[gv.GVar]) -> np.ndarray:
    """Full original covariance, without allocating new uncertainty sources.

    Use the same primary-block factorization as ancestry-preserving model averages.
    All positive modes are retained. Only negative primary-covariance roundoff
    within its documented numerical bound is removed; larger violations reject.
    """
    values = tuple(values)
    if not values:
        return np.empty((0, 0))
    basis = IndependentFluctuations(values)._basis()
    data: list[float] = []
    columns: list[int] = []
    pointers = [0]
    for value in values:
        derivative = gv.disassemble([value])[0][1]
        columns.extend(basis.positions[int(i)] for i in derivative.indices())
        data.extend(derivative.values())
        pointers.append(len(data))
    design = sparse.csr_matrix((data, columns, pointers), shape=(len(values), basis.size))
    covariance = np.zeros((len(values), len(values)))
    for indices, root in basis.blocks:
        block = design[:, indices]
        rows = np.flatnonzero(np.diff(block.indptr))
        if not len(rows):
            continue
        derivatives = block[rows].toarray()
        factor = derivatives*root if root.ndim == 1 else derivatives@root
        covariance[np.ix_(rows, rows)] += factor@factor.T
    return covariance


def source_factor(values: Sequence[gv.GVar]):
    """Sparse primary factor F with C=F F.T, without first rounding C.

    Uses the identical primary-block policy as source_covariance. Keeping F is
    essential for cancellations among poorly scaled fitted coefficients: forming
    their dense covariance first can destroy small positive prediction variances.
    This is a numerical representation, with no statistical mode cut.
    """
    values=tuple(values)
    if not values:return sparse.csr_matrix((0,0))
    basis=IndependentFluctuations(values)._basis()
    data=[];columns=[];pointers=[0]
    for value in values:
        derivative=value.internaldata[1]
        columns.extend(basis.positions[int(i)] for i in derivative.indices())
        data.extend(derivative.values());pointers.append(len(data))
    design=sparse.csr_matrix((data,columns,pointers),shape=(len(values),basis.size))
    factors=[]
    for indices,root in basis.blocks:
        block=design[:,indices]
        rows=np.flatnonzero(np.diff(block.indptr))
        if not len(rows):continue
        derivatives=block[rows].toarray()
        factor=derivatives*root if root.ndim==1 else derivatives@root
        coo=sparse.coo_matrix(factor)
        factors.append(sparse.csr_matrix((coo.data,(rows[coo.row],coo.col)),shape=(len(values),len(indices))))
    return sparse.hstack(factors,format='csr')


class SourceCovarianceEvaluator:
    """Reuse exact primary factors across related covariance evaluations.

    The numerical primary factorization is independent of evaluation coordinates.
    New primary support triggers an explicit rebuild from the union; no mode,
    cross-correlation, or upstream ancestry is removed. The owner is one stage,
    not process-global state.
    """
    def __init__(self):
        self._basis = None
        self._seeds = ()
        self._store = None

    def __call__(self, values):
        values = tuple(values)
        if not values: return np.empty((0,0))
        if any(v.cov is not values[0].cov for v in values):
            raise ValueError('covariance evaluation requires a shared primary store')
        if self._store is not values[0].cov:
            self._basis, self._seeds, self._store = None, (), values[0].cov
        if self._basis is None or any(int(i) not in self._basis.positions
                for v in values for i in v.internaldata[1].indices()):
            self._seeds = (*self._seeds,*values)
            self._basis = IndependentFluctuations(self._seeds)._basis()
        return self._evaluate(values)

    def _evaluate(self, values):
        values = tuple(values)
        if not values:
            return np.empty((0, 0))
        basis = self._basis
        data: list[float] = []
        columns: list[int] = []
        pointers = [0]
        for value in values:
            derivative = gv.disassemble([value])[0][1]
            columns.extend(basis.positions[int(i)] for i in derivative.indices())
            data.extend(derivative.values())
            pointers.append(len(data))
        design = sparse.csr_matrix((data, columns, pointers), shape=(len(values), basis.size))
        covariance = np.zeros((len(values), len(values)))
        for indices, root in basis.blocks:
            block = design[:, indices]
            rows = np.flatnonzero(np.diff(block.indptr))
            if not len(rows):
                continue
            derivatives = block[rows].toarray()
            factor = derivatives*root if root.ndim == 1 else derivatives@root
            covariance[np.ix_(rows, rows)] += factor@factor.T
        return covariance
