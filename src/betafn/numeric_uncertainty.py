"""Standard deviations for many GVars in one sparse pass.

gv.sdev evaluates d^T C d separately for every value, walking each value's
primaries block by block. Late-stage curves have tens of thousands of points
that each depend on over a thousand primaries, so that walk dominated figure
and derivative time (up to a minute per figure). Here all values are stacked
into one sparse derivative matrix D and Var = diag(D C D^T) is evaluated over
C's blocks: identical to gv.sdev, at a fraction of the cost.

Adapted from Peterson's GradientFlowRGToolkit, revision 5d07b1d (MIT).
Local performance correction (2026-12-18): singleton covariance products
use masked_dot, so unrelated rows in a large live source store are skipped.
All covariance terms and the original summation for selected rows are retained.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import gvar as gv
import numpy as np
from gvar._svec_smat import smask, svec
from scipy import sparse


def marginal_sd(values):
    """Scalar/array GVar SDs with bounded sparse scratch and no new sources."""
    array=np.asarray(values,dtype=object)
    result=standard_deviations([array.ravel()])[0].reshape(array.shape)
    return result.item() if not array.ndim else result


def standard_deviations(curves: Sequence[Sequence[object]]) -> list[np.ndarray]:
    """gv.sdev of each curve; non-GVar entries have zero uncertainty."""
    flat = [value for curve in curves for value in curve]
    variance = np.zeros(len(flat))
    stores: dict[int, tuple[object, list[int]]] = {}
    for position, value in enumerate(flat):
        if isinstance(value, gv.GVar):
            stores.setdefault(id(value.cov), (value.cov, []))[1].append(position)
    for store, positions in stores.values():
        # A dense plot grid need not retain all derivative rows at once.
        # Pointwise SDs do not require cross-output covariance; input covariance
        # inside every output is still contracted in full.
        for start in range(0,len(positions),256):
            selected=positions[start:start+256]
            variance[selected] = _variances(store, [flat[position] for position in selected])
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
        # Only one used primary per block, so its variance is the stored diagonal
        # element C_pp. Read it with one length-1 expval per primary: linear in
        # the number of primaries. (store.masked_dot over all singles returns the
        # same numbers but is quadratic: 216 s for the 8.3e5 BAIC-noise primaries
        # of an averaged t0.)
        diagonal = np.zeros(size)
        unit = svec(1)
        one = np.ones(1)
        for primary in single:
            unit.assign(one, np.array([primary], dtype=np.intp))
            diagonal[primary] = store.expval(unit)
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
        # Stored diagonal C_pp of each used singleton primary, one length-1
        # expval each (linear; masked_dot over all singles is quadratic).
        column = np.zeros(size)
        unit = svec(1)
        one = np.ones(1)
        for primary in single:
            unit.assign(one, np.array([primary], dtype=np.intp))
            column[primary] = store.expval(unit)
        diagonal = sparse.diags(column)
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
