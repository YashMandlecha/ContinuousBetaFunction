"""Reusable, bounded-memory source responses for downstream uncertainty budgets.

These are deterministic linear-algebra workspaces, not new uncertainty sources.
They keep the original GVar ancestry and primary-factor covariance policy. The
cache is tied to live coordinate identities and the numerical source partition;
it is never written to disk or reused for a different fit.
"""
from collections import OrderedDict
from copy import deepcopy
import hashlib
import weakref

import gvar as gv
import numpy as np
from scipy import linalg, sparse


def primary_indices(values):
    from ._analysis_engine.strong_coupling.graph import _sparse
    return np.unique(np.concatenate([np.empty(0, dtype=np.intp),
                                     *(_sparse(v)[0] for v in values)]))


def _design(values, indices, *, restrict):
    from ._analysis_engine.strong_coupling.graph import _sparse
    data, columns, pointers = [], [], [0]
    for value in values:
        ix, derivative = _sparse(value)
        where = np.searchsorted(indices, ix)
        keep = where < len(indices)
        keep[keep] &= indices[where[keep]] == ix[keep]
        if not restrict and np.any(derivative[~keep] != 0):
            raise ValueError('Quantity depends on sources outside this continuum partition')
        columns.extend(where[keep]); data.extend(derivative[keep])
        pointers.append(len(data))
    return sparse.csr_matrix((data, columns, pointers), shape=(len(values), len(indices)))


class CompactSourceSpace:
    """Contract many outputs together; never form a dense primary covariance.

    Tall-skinny QR reduces sparse derivative blocks to a small least-squares
    problem, without forming normal equations (which square the condition
    number). The old pseudoinverse rank tolerance is retained. Both the actual
    derivatives and their primary-factor covariance must reproduce the outputs.
    """
    _MAX_FACTOR_BYTES = 64*1024**2

    def __init__(self, values):
        from ._analysis_engine.fitting.source_covariance import SourceCovarianceEvaluator
        self.values = tuple(values)
        stores = {id(v.cov): v.cov for v in self.values if isinstance(v, gv.GVar)}
        if len(stores) > 1:
            raise ValueError('Source coordinates must share one primary covariance store')
        self.store = next(iter(stores.values()), None)
        self.indices = primary_indices(self.values)
        self.design = _design(self.values, self.indices, restrict=False)
        self.evaluator = SourceCovarianceEvaluator()
        self.covariance = self.evaluator(self.values)
        self.covariance.setflags(write=False)
        self._responses = OrderedDict()
        self._trim_primary_factors()

    def _trim_primary_factors(self):
        # The inherited primary-factor evaluation can itself be large. Keep
        # compact results, not gigabytes of upstream factors, between cells.
        basis = self.evaluator._basis
        if basis is not None and sum(root.nbytes + indices.nbytes
                for indices, root in basis.blocks) > self._MAX_FACTOR_BYTES:
            from ._analysis_engine.fitting.source_covariance import SourceCovarianceEvaluator
            self.evaluator = SourceCovarianceEvaluator()

    def responses(self, outputs, *, restrict=False):
        from gvar._svec_smat import svec
        outputs = tuple(outputs)
        if any(isinstance(v, gv.GVar) and v.cov is not self.store for v in outputs):
            raise ValueError('Source response uses a different primary covariance store')
        key = (tuple(id(v) for v in outputs), restrict)
        cached = self._responses.get(key)
        if cached is not None and all(a is b for a, b in zip(cached[0], outputs)):
            self._responses.move_to_end(key)
            return cached[1]
        Y = _design(outputs, self.indices, restrict=restrict)
        # Keep memory proportional to one primary block, not N_primary squared
        # or a full N_primary-by-N_coordinate dense pseudoinverse.
        n = len(self.values)
        R, rhs = np.empty((0, n)), np.empty((0, len(outputs)))
        block_size = max(1, min(2048, (16*1024**2)//max(8*(n+len(outputs)), 8)))
        for start in range(0, len(self.indices), block_size):
            stop = start + block_size
            A = np.vstack((R, self.design[:, start:stop].T.toarray()))
            B = np.vstack((rhs, Y[:, start:stop].T.toarray()))
            Q, R = linalg.qr(A, mode='economic', check_finite=False)
            rhs = Q.T @ B
        if not len(self.indices):
            gradient = np.zeros((len(outputs), n))
        else:
            gradient = linalg.lstsq(R, rhs, cond=1e-13, check_finite=False,
                                    lapack_driver='gelsd')[0].T
        residual = sparse.csr_matrix(gradient) @ self.design - Y
        norm = np.sqrt(np.asarray(Y.multiply(Y).sum(axis=1)).ravel())
        error = np.sqrt(np.asarray(residual.multiply(residual).sum(axis=1)).ravel())
        if np.any(error > 2e-6*np.maximum(norm, 1e-300)):
            raise ValueError('Source-coordinate response failed derivative closure')
        # Evaluate the selected outputs together through the SAME cached primary
        # factors. This replaces one dense covariance product per output pair.
        selected = []
        if self.store is not None:
            for row in Y:
                derivative = svec(row.nnz)
                derivative.assign(np.ascontiguousarray(row.data), self.indices[row.indices])
                selected.append(gv.GVar(0., derivative, self.store))
        expected = self.evaluator(selected) if selected else np.zeros((len(outputs), len(outputs)))
        self._trim_primary_factors()
        actual = gradient @ self.covariance @ gradient.T
        scale = max(float(np.max(np.abs(expected), initial=0.)), 1e-300)
        if not np.allclose(actual, expected, rtol=2e-5, atol=2e-5*scale):
            raise ValueError('Source-coordinate response failed covariance closure')
        gradient.setflags(write=False)
        self._responses[key] = (outputs, gradient)
        while len(self._responses) > 8:
            self._responses.popitem(last=False)
        return gradient


class _BudgetWorkspace:
    def __init__(self, coordinates):
        self.space = CompactSourceSpace(coordinates)
        self.lambda_breakdowns = OrderedDict()

    def cached_breakdown(self, result):
        cached = self.lambda_breakdowns.get(id(result))
        if cached is not None and cached[0] is result:
            self.lambda_breakdowns.move_to_end(id(result))
            return deepcopy(cached[1])
        return None

    def save_breakdown(self, result, breakdown):
        self.lambda_breakdowns[id(result)] = (result, deepcopy(breakdown))
        while len(self.lambda_breakdowns) > 8:
            self.lambda_breakdowns.popitem(last=False)


_WORKSPACES = OrderedDict()


def budget_workspace(partition, functions):
    """Validate once for an unchanged live result; reject changed partitions.

    Weak ownership and a four-result bound prevent a notebook's sequence of
    fits from retaining every old primary-factor workspace. The partition's
    numeric contents are checked on every access, including in-place edits.
    """
    from ._analysis_engine.theory.msbar import StrongCouplingError
    coordinates = functions.coordinates()
    digest = hashlib.sha256()
    for array in (partition.mean, partition.covariances):
        a = np.ascontiguousarray(array, dtype=float)
        digest.update(str(a.shape).encode()); digest.update(memoryview(a).cast('B'))
    key = id(partition)
    signature = (tuple(id(v) for v in coordinates), digest.digest())
    cached = _WORKSPACES.get(key)
    if cached is not None and cached[0]() is partition and cached[1] == signature:
        _WORKSPACES.move_to_end(key)
        return cached[2]
    workspace = _BudgetWorkspace(coordinates)
    total = workspace.space.covariance
    sd = np.sqrt(np.maximum(np.diag(total), 0.)); sd = np.where(sd > 0, sd, 1.)
    if (len(coordinates) != len(partition.mean)
            or not np.allclose(gv.mean(coordinates), partition.mean, rtol=1e-10, atol=1e-14)
            or np.max(np.abs((partition.covariances.sum(0)-total)/sd[:, None]/sd[None, :]), initial=0.) > 2e-6):
        raise StrongCouplingError('source partition belongs to a different continuum archive')
    def discard(reference):
        entry = _WORKSPACES.get(key)
        if entry is not None and entry[0] is reference:
            _WORKSPACES.pop(key, None)
    _WORKSPACES[key] = (weakref.ref(partition, discard), signature, workspace)
    while len(_WORKSPACES) > 4:
        _WORKSPACES.popitem(last=False)
    return workspace
