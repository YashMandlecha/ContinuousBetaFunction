"""Standard deviations for many GVars in one sparse pass.

gv.sdev evaluates d^T C d separately for every value, walking each value's
primaries block by block. Late-stage curves have tens of thousands of points
that each depend on over a thousand primaries, so that walk dominated figure
and derivative time (up to a minute per figure). Here all values are stacked
into one sparse derivative matrix D and Var = diag(D C D^T) is evaluated over
C's blocks: identical to gv.sdev, at a fraction of the cost.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import gvar as gv
import numpy as np
from gvar._svec_smat import smask, svec
from scipy import sparse


def standard_deviations(curves: Sequence[Sequence[object]]) -> list[np.ndarray]:
    """gv.sdev of each curve; non-GVar entries have zero uncertainty."""
    flat = [value for curve in curves for value in curve]
    variance = np.zeros(len(flat))
    stores: dict[int, tuple[object, list[int]]] = {}
    for position, value in enumerate(flat):
        if isinstance(value, gv.GVar):
            stores.setdefault(id(value.cov), (value.cov, []))[1].append(position)
    for store, positions in stores.values():
        variance[positions] = _variances(store, [flat[position] for position in positions])
    splits = np.cumsum([len(curve) for curve in curves])[:-1]
    return np.split(np.sqrt(variance), splits)


def _variances(store, values: list[gv.GVar]) -> np.ndarray:
    indices, derivatives, lengths = [], [], []
    for value in values:
        d = value.internaldata[1]
        indices.append(np.asarray(d.indices(), dtype=np.intp))
        derivatives.append(np.asarray(d.values(), dtype=float))
        lengths.append(len(indices[-1]))
    size = len(store)
    index = np.concatenate(indices)
    derivative = np.concatenate(derivatives)
    row = np.repeat(np.arange(len(values)), lengths)
    used = np.flatnonzero(np.bincount(index, minlength=size))
    blocks: defaultdict[int, list[int]] = defaultdict(list)
    for primary in used:
        blocks[store.blockid(int(primary))].append(int(primary))
    single = np.sort(np.array([members[0] for members in blocks.values() if len(members) == 1], dtype=np.intp))
    variance = np.zeros(len(values))
    if len(single):
        # Only one used primary per block, so C|e> at that primary is its variance.
        indicator = svec(len(single))
        indicator.assign(np.ones(len(single)), single)
        product = store.dot(indicator)
        column = np.zeros(size)
        column[np.asarray(product.indices(), dtype=np.intp)] = np.asarray(product.values(), dtype=float)
        diagonal = np.zeros(size)
        diagonal[single] = column[single]
        variance += np.bincount(row, weights=derivative**2 * diagonal[index], minlength=len(values))
    shared = [members for members in blocks.values() if len(members) > 1]
    if shared:
        columns = np.concatenate(shared)
        keep = np.isin(index, columns)
        jacobian = sparse.csc_matrix((derivative[keep], (row[keep], index[keep])), shape=(len(values), size))
        for members in shared:
            mask = np.zeros(size, dtype=np.int8)
            mask[members] = 1
            covariance = np.asarray(store.masked_mat(smask(mask)), dtype=float)
            local = jacobian[:, sorted(members)].toarray()
            variance += np.einsum("ij,jk,ik->i", local, covariance, local)
    return variance


def paired_moments(left: Sequence[gv.GVar], right: Sequence[gv.GVar]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Var(left_i), Var(right_i) and Cov(left_i, right_i) for every i, in one sparse pass.

    For figures that transform correlated pairs (e.g. beta/g^4): build fresh two-variable values from
    these moments instead of propagating lineage-heavy GVars through the transform (AGENTS.md, cost
    of correlated values). Identical to gv.evalcov of each pair."""
    if len(left) != len(right):
        raise ValueError("paired_moments needs equally long sequences")
    if not len(left):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    stores = {id(value.cov) for value in (*left, *right)}
    if len(stores) != 1:
        raise ValueError("paired_moments needs values from one covariance store")
    store = left[0].cov
    size = len(store)

    def jacobian(values: Sequence[gv.GVar]) -> sparse.csr_matrix:
        rows, columns, data = [], [], []
        for i, value in enumerate(values):
            d = value.internaldata[1]
            index = np.asarray(d.indices(), dtype=np.intp)
            rows.append(np.full(len(index), i)); columns.append(index); data.append(np.asarray(d.values(), dtype=float))
        return sparse.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(columns))),
                                 shape=(len(values), size))

    A, B = jacobian(left), jacobian(right)
    used = np.flatnonzero(np.asarray((abs(A).sum(0) + abs(B).sum(0))).ravel())
    blocks: defaultdict[int, list[int]] = defaultdict(list)
    for primary in used:
        blocks[store.blockid(int(primary))].append(int(primary))
    out = np.zeros((3, len(left)))
    single = np.sort(np.array([members[0] for members in blocks.values() if len(members) == 1], dtype=np.intp))
    if len(single):
        indicator = svec(len(single))
        indicator.assign(np.ones(len(single)), single)
        product = store.dot(indicator)
        column = np.zeros(size)
        column[np.asarray(product.indices(), dtype=np.intp)] = np.asarray(product.values(), dtype=float)
        diagonal = sparse.diags(np.where(np.isin(np.arange(size), single), column, 0.))
        for k, (P, Q) in enumerate(((A, A), (B, B), (A, B))):
            out[k] += np.asarray(P.multiply(Q @ diagonal).sum(1)).ravel()
    A, B = A.tocsc(), B.tocsc()
    for members in (members for members in blocks.values() if len(members) > 1):
        mask = np.zeros(size, dtype=np.int8)
        mask[members] = 1
        covariance = np.asarray(store.masked_mat(smask(mask)), dtype=float)
        a, b = A[:, sorted(members)].toarray(), B[:, sorted(members)].toarray()
        out[0] += np.einsum("ij,jk,ik->i", a, covariance, a)
        out[1] += np.einsum("ij,jk,ik->i", b, covariance, b)
        out[2] += np.einsum("ij,jk,ik->i", a, covariance, b)
    return out[0], out[1], out[2]
