"""Variance-flow graph: blinded alpha_s error traced to its independent sources.

Every node carries a linear alpha_s fluctuation d_N, and its allocation is
the Euler share Cov(d_N, d_alpha). Children of a node sum to it exactly, so
allocations add up the graph and may be negative where inputs anticorrelate.
Independent sources (ensembles, external inputs, model-average coordinates)
are shared leaves: an edge (N, g) is Cov(d_N restricted to g, d_alpha), and a
source's edges sum to its own nonnegative variance. Declared systematic
envelopes enter only at the root, in quadrature, as in the error budget.

Ensemble resolution needs the LIVE joint fit: the continuum archive keeps only
its compact coordinates. ``ContinuumSourcePartition`` splits the archive
covariance into exact per-source pieces once; downstream stages run cheaply on
the reloaded archive. Only variances and ratios are reported, never a value.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
import json

import gvar as gv
import numpy as np
from gvar._svec_smat import smask

from ..core.artifact_metadata import load_npz, save_npz
from ..fitting.source_covariance import source_covariance
from ..lambda_parameter import ContinuumBetaFunctions, LambdaResult, LambdaScheme
from ..theory.msbar import StrongCouplingError
from .analysis import StrongCouplingAnalysisResult

_TOLERANCE = 2e-6
_ARCHIVE_KIND = 'betafn._analysis_engine.continuum-source-partition'


def _sparse(value: object) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(value, gv.GVar):
        return np.zeros(0, dtype=np.intp), np.zeros(0)
    d = value.internaldata[1]
    return np.asarray(d.indices(), dtype=np.intp), np.asarray(d.values(), dtype=float)


def _store(values) -> object:
    stores = {id(v.cov): v.cov for v in values if isinstance(v, gv.GVar)}
    if len(stores) != 1:
        raise StrongCouplingError('graph quantities must share one GVar source store')
    return next(iter(stores.values()))


def _block(store, indices: np.ndarray) -> np.ndarray:
    """Primary covariance for sorted global indices (gvar's own storage)."""
    if not len(indices):
        return np.zeros((0, 0))
    # gvar's masked_mat/masked_vec index the mask by every stored column of each
    # selected row without bounds checks, so the mask must span the whole store,
    # not just the largest index used here; a short mask is read (and its map
    # written) out of bounds, which segfaulted StatisticalProjection.build.
    mask = np.zeros(max(len(store), int(indices[-1]) + 1), dtype=np.int8)
    mask[indices] = 1
    return np.asarray(store.masked_mat(smask(mask)), dtype=float)


def _processing(result) -> object:
    """The finite-ensemble processing result upstream of any stage order."""
    from ..stages.process import ProcessingResult
    seen, stage = [], result
    while not isinstance(stage, ProcessingResult):
        seen.append(type(stage).__name__)
        stage = getattr(stage, 'source', None)
        if stage is None:
            raise StrongCouplingError('no ProcessingResult upstream of ' + ' <- '.join(seen)
                                      + '; ensembles cannot be identified')
    return stage


def _joint_layout(result, functions: ContinuumBetaFunctions) -> list[tuple]:
    """(curve, archive offset, k, weight, joint member) for each compact member.

    A UV curve keeps an ordered subset of its joint members (from_joint), so
    members are matched by curve key and fitted coefficients, in order.
    """
    layout, start = [], 0
    for c, curve in enumerate(functions.curves):
        joint = [j for j in result.curves if (j.region, j.flow, j.observable) == curve.key]
        if len(joint) != 1:
            raise StrongCouplingError('functions were not built from this joint result')
        candidates = iter(joint[0].members)
        for member in curve.members:
            k = len(member.fluctuation)
            original = next((m for m in candidates
                             if np.array_equal(np.asarray(m.evidence.means[:k], float), member.parameters)), None)
            if original is None:
                raise StrongCouplingError('functions were not built from this joint result')
            layout.append((c, start, k, member.weight, original))
            start += k + 1
    return layout


def _pooling(result) -> object:
    """The finite-volume pooling record of the infinite-volume stage upstream, or None."""
    from ..stages.iv import InfiniteVolumeResult
    stage = result
    while stage is not None and not isinstance(stage, InfiniteVolumeResult):
        stage = getattr(stage, 'source', None)
    return None if stage is None else stage.pooling


def _ensemble_pieces(processing, source_values, pooling=None) -> tuple[list[SourceGroup], list[tuple[np.ndarray, np.ndarray]]]:
    """Each ensemble's covariance of the joint inputs, J_e C_e J_e^T, on its nonzero rows.

    Ensembles are independent primary blocks, so the pieces sum to the full
    joint-input covariance; any primary outside the ensembles is rejected.
    Finite-volume pooling re-expresses each ensemble's contribution on fresh
    primaries registered to it (``pooling.lineage``); its prior primaries form
    one model-prior group.
    """
    store = _store(source_values)
    registered = defaultdict(list)
    if pooling is not None:
        for key, primaries in pooling.lineage:
            registered[key].extend(_sparse(v)[0] for v in primaries)
    owners: list[tuple[str, str, str, tuple, np.ndarray]] = []
    # Local normalization adapter: divisor quadrature/interpolation sources may
    # be shared by several otherwise independent ensembles. Give them one owner,
    # rather than counting their covariance once per ensemble.
    normalization = tuple(getattr(processing, 'normalization_sources', ()))
    normalization_indices = np.unique(np.concatenate(
        [_sparse(v)[0] for v in normalization] + [np.zeros(0, dtype=np.intp)]))
    for ensemble in processing.ensembles:
        indices = np.unique(np.concatenate([_sparse(v)[0] for channel in ensemble.channels
                                            for v in (*channel.coupling, *channel.beta)] + registered[ensemble.key]))
        indices = np.setdiff1d(indices, normalization_indices)
        key = ensemble.key
        owners.append((f'ensemble/{key.coupling}/{key.volume}/{key.mass}', f'{key.coupling} {key.volume} m={key.mass}', 'ensemble',
                       (('bare coupling', key.coupling), ('volume', key.volume), ('mass', key.mass)), indices))
    if len(normalization_indices):
        owners.append(('normalization/numerical', 'one-loop normalization numerical uncertainty',
                       'normalization', (), normalization_indices))
    if pooling is not None and pooling.prior:
        owners.append(('infinite-volume/pooling', 'finite-volume slope pooling prior', 'model-prior', (),
                       np.unique(np.concatenate([_sparse(v)[0] for v in pooling.prior]))))
    identities: list[SourceGroup] = []
    blocks: dict[str, np.ndarray] = {}
    pieces: list[tuple[np.ndarray, np.ndarray]] = []
    for name, label, kind, attributes, indices in owners:
        # Derivatives of every joint-fit source w.r.t. this group's primaries.
        response = np.zeros((len(source_values), len(indices)))
        for row, v in enumerate(source_values):
            i, d = _sparse(v)
            take = np.isin(i, indices)
            response[row, np.searchsorted(indices, i[take])] = d[take]
        used = np.flatnonzero(np.any(response != 0, axis=0))
        if not len(used):
            continue
        rows = np.flatnonzero(np.any(response[:, used] != 0, axis=1))
        blocks[name] = indices[used]
        local = response[np.ix_(rows, used)]
        pieces.append((rows, local @ _block(store, indices[used]) @ local.T))
        identities.append(SourceGroup(name, label, kind, attributes))
    _check_blocks(store, blocks)
    claimed = np.concatenate([np.zeros(0, dtype=np.intp), *blocks.values()])
    ancestry = np.unique(np.concatenate([_sparse(v)[0] for v in source_values]))
    if len(np.unique(claimed)) != len(claimed) or len(np.setdiff1d(ancestry, claimed)):
        raise StrongCouplingError('joint-fit sources depend on primaries outside the processed ensembles')
    return identities, pieces


def _scatter(response: np.ndarray, member_sources, positions: dict[int, int], size: int) -> np.ndarray:
    full = np.zeros((len(response), size))
    np.add.at(full, (slice(None), np.array([positions[id(v)] for v in member_sources])), response)
    return full


def _archive_covariances(layout, responses, pieces, priors, spreads, size: int) -> np.ndarray:
    """Archive-coordinate covariance per source group (ADR 0001 mixture, exact).

    Member fluctuations are w_i R_i d_src + sqrt(w_i) xi_i. Within one curve
    the mixture noise cancels the cross-member terms; across separately
    averaged curves they are w_i w_j R_i C_e R_j^T. The last two groups are
    the fixed-prior Bayes risk w_i P_i and the between-model spread.
    """
    covariances = np.zeros((len(pieces) + 2, size, size))
    for g, (rows, block) in enumerate(pieces):
        local = [r[:, rows] for r in responses]
        for a, (ca, oa, ka, wa, _) in enumerate(layout):
            for b, (cb, ob, kb, wb, _) in enumerate(layout):
                if b < a or (ca == cb and a != b):
                    continue
                factor = wa if a == b else wa*wb
                value = factor*(local[a] @ block @ local[b].T)
                covariances[g, oa:oa+ka, ob:ob+kb] = value
                covariances[g, ob:ob+kb, oa:oa+ka] = value.T
    prior, spread = len(pieces), len(pieces) + 1
    for (_, offset, k, weight, _), p, v in zip(layout, priors, spreads):
        if p is not None:
            covariances[prior, offset:offset+k, offset:offset+k] = weight*p
        covariances[spread, offset+k, offset+k] = v
    return covariances


def _check_blocks(store, groups: dict[str, np.ndarray]) -> None:
    # A correlated primary block shared by two groups would make them dependent.
    owner: dict[int, str] = {}
    for name, indices in groups.items():
        for i in indices:
            block = store.blockid(int(i))
            if owner.setdefault(block, name) != name:
                raise StrongCouplingError(f'sources {owner[block]!r} and {name!r} share a correlated primary block')


@dataclass(frozen=True)
class SourceGroup:
    """One independent source; attributes are display identities, not physics."""
    key: str
    label: str
    kind: str
    attributes: tuple[tuple[str, str], ...] = ()

    def attribute(self, name: str) -> str | None:
        return dict(self.attributes).get(name)


def _member_label(member) -> str:
    model = member.bound.model
    continuum = getattr(model, 'continuum', model)
    pole = getattr(continuum, 'pole_scale', None)
    cutoff = getattr(model, 'artifacts', None)
    degree = max(cutoff.coupling_powers) if cutoff is not None else None
    parts = [type(continuum).__name__.replace('Model', '')]
    if pole is not None:
        parts.append(f'c={pole:g}')
    if degree is not None:
        parts.append(f'k{degree}')
    return ' '.join(parts)


@dataclass(frozen=True, repr=False)
class ContinuumSourcePartition:
    """Exact split of the continuum-archive covariance by independent source.

    ``covariances[g]`` is the archive-coordinate covariance generated by source
    group g alone. Ensembles are independent Monte Carlo blocks; the mixture
    fluctuation and between-model spread are the model-average coordinates of
    ADR 0001. The groups sum to the archive covariance (checked on creation).
    """
    groups: tuple[SourceGroup, ...]
    covariances: np.ndarray = field(repr=False)
    mean: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        c, m = np.asarray(self.covariances, float), np.asarray(self.mean, float)
        if c.ndim != 3 or c.shape[0] != len(self.groups) or c.shape[1:] != (len(m), len(m)):
            raise StrongCouplingError('one archive-coordinate covariance per source group')
        if len({g.key for g in self.groups}) != len(self.groups):
            raise StrongCouplingError('source group keys must be distinct')

    def __repr__(self) -> str:
        kinds: dict[str, int] = defaultdict(int)
        for g in self.groups:
            kinds[g.kind] += 1
        return f'ContinuumSourcePartition({len(self.mean)} coordinates; {dict(kinds)})'

    @classmethod
    def from_joint(cls, result, functions: ContinuumBetaFunctions, *, processing=None) -> ContinuumSourcePartition:
        """Partition LIVE compact functions built by ``from_joint(result)``.

        Member fluctuations are w_i R_i d_src + sqrt(w_i) xi_i, where the
        mixture noise xi supplies sum_i w_i P_i - C_estimator with
        P_i = R_i C R_i^T + prior_i (ADR 0001). Since C is block diagonal
        over independent ensembles, the archive covariance splits EXACTLY into
        ensemble terms w_i w_j R_i C_e R_j^T (off-diagonal only across
        separately averaged curves), the fixed-prior Bayes risk w_i prior_i,
        and the between-model spread. The ensembles therefore carry their full
        model-averaged statistical variance, not only the weighted estimator's.
        """
        from ..stages.joint_average import JointAverageResult
        if not isinstance(result, JointAverageResult) or not isinstance(functions, ContinuumBetaFunctions):
            raise StrongCouplingError('ensemble attribution needs the live JointAverageResult (ADR 0001 mixture) '
                                      'and the ContinuumBetaFunctions built from it; other model averages are '
                                      'not decomposed, so pass sources=None for an unresolved continuum node')
        values = functions.coordinates()
        if not any(len(_sparse(v)[0]) for v in values):
            raise StrongCouplingError('continuum coordinates carry no source ancestry; pass LIVE functions')
        layout = _joint_layout(result, functions)
        if processing is not None:
            # Native preparation already carries original primary ancestry.
            # Contract to the few continuum coefficients BEFORE partitioning;
            # this avoids a large dense joint-observation covariance per ensemble.
            source_values=[];slices=[]
            for _,_,k,_,original in layout:
                start=len(source_values)
                source_values.extend(gv.gvar_function(original.sources,0.,row)
                                     for row in original.prediction_response[:k])
                slices.append((start,k))
            identities,pieces=_ensemble_pieces(processing,source_values)
            responses=[]
            for start,k in slices:
                response=np.zeros((k,len(source_values)))
                response[:,start:start+k]=np.eye(k)
                responses.append(response)
        else:
            sources: dict[int, int] = {}
            source_values: list[object] = []
            for *_, original in layout:
                for v in original.sources:
                    if id(v) not in sources:
                        sources[id(v)] = len(source_values); source_values.append(v)
            identities, pieces = _ensemble_pieces(_processing(result), source_values, _pooling(result))
            responses = [_scatter(original.prediction_response[:k], original.sources, sources, len(source_values))
                         for _, _, k, _, original in layout]
        priors = [None if original.prior_covariance is None else original.prior_covariance[:k, :k]
                  for _, _, k, _, original in layout]
        spreads = [float(gv.var(values[offset+k])) for _, offset, k, _, _ in layout]
        covariances = _archive_covariances(layout, responses, pieces, priors, spreads, len(values))
        empirical = [dict(original.evidence.hyperparameters) for *_, original in layout
                     if original.evidence.hyperparameters]
        propagated = bool(empirical) and all(h.get('hyperparameter_response_propagated') == 1 for h in empirical)
        prior_label = ('continuum coefficient priors (conditional Bayes risk)' if propagated else
                       'continuum priors (Bayes risk; fitted hyperparameters held fixed)' if empirical else
                       'continuum fixed priors (Bayes risk)')
        attributes = (('hyperparameter response', 'propagated through ensemble sources' if propagated
                       else 'not propagated'),) if empirical else ()
        identities.append(SourceGroup('continuum/prior', prior_label, 'model-prior', attributes))
        identities.append(SourceGroup('continuum/spread', 'continuum between-model spread', 'model-spread',
                                      (('members', str(len(layout))),)))
        total = source_covariance(values)
        scale = np.sqrt(np.maximum(np.diag(total), 0.)); scale = np.where(scale > 0, scale, 1.)
        if np.max(np.abs((covariances.sum(0) - total)/scale[:, None]/scale[None, :])) > _TOLERANCE:
            raise StrongCouplingError('source groups do not reconstruct the continuum covariance')
        return cls(tuple(identities), covariances, np.asarray(gv.mean(values), float))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        if path.suffix != '.npz':
            raise StrongCouplingError('source partitions are saved as .npz')
        meta = dict(schema=_ARCHIVE_KIND, version=1,
                    groups=[dict(key=g.key, label=g.label, kind=g.kind, attributes=g.attributes)
                            for g in self.groups])
        save_npz(path, _ARCHIVE_KIND, compressed=True, metadata=np.asarray(json.dumps(meta)),
                 mean=self.mean, covariances=self.covariances)

    @classmethod
    def load(cls, path: str | Path) -> ContinuumSourcePartition:
        with load_npz(path, _ARCHIVE_KIND, allow_pickle=False) as archive:
            meta = json.loads(str(archive['metadata']))
            if meta.get('schema') != _ARCHIVE_KIND or meta.get('version') != 1:
                raise StrongCouplingError('expected a continuum source-partition archive')
            groups = tuple(SourceGroup(g['key'], g['label'], g['kind'], tuple(tuple(a) for a in g['attributes']))
                           for g in meta['groups'])
            return cls(groups, archive['covariances'], archive['mean'])

    def check(self, functions: ContinuumBetaFunctions) -> None:
        """Reject a partition of a different continuum (means and covariance)."""
        values = functions.coordinates()
        total = source_covariance(values)
        scale = np.sqrt(np.maximum(np.diag(total), 0.)); scale = np.where(scale > 0, scale, 1.)
        if (len(values) != len(self.mean)
                or not np.allclose(gv.mean(values), self.mean, rtol=1e-10, atol=1e-14)
                or np.max(np.abs((self.covariances.sum(0) - total)/scale[:, None]/scale[None, :])) > _TOLERANCE):
            raise StrongCouplingError('source partition belongs to a different continuum archive')


@dataclass(frozen=True)
class ErrorNode:
    """A quantity, intermediate component, or source in the alpha_s budget.

    ``allocation`` is Cov(d_N, d_alpha); ``marginal`` is Var(d_N), both in
    alpha_s units squared. ``level`` orders nodes from sources (0) to result.
    """
    key: str
    label: str
    kind: str
    level: int
    allocation: float
    marginal: float
    attributes: tuple[tuple[str, str], ...] = ()

    def attribute(self, name: str) -> str | None:
        return dict(self.attributes).get(name)


@dataclass(frozen=True)
class ErrorEdge:
    """Allocation flowing from ``child`` into ``parent`` (signed)."""
    child: str
    parent: str
    allocation: float


@dataclass(frozen=True)
class ErrorPath:
    """One source-to-result strand; strands of a node sum to its allocation."""
    keys: tuple[str, ...]
    allocation: float


@dataclass(frozen=True, repr=False)
class AlphaErrorGraph:
    """Immutable variance-flow DAG for the blinded alpha_s(MZ) prediction."""
    nodes: tuple[ErrorNode, ...]
    edges: tuple[ErrorEdge, ...]
    paths: tuple[ErrorPath, ...]
    total_variance: float
    input_variance: float
    blind_id: str
    provenance: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        keys = [n.key for n in self.nodes]
        if len(set(keys)) != len(keys):
            raise StrongCouplingError('graph node keys must be distinct')
        known = set(keys)
        if any(e.child not in known or e.parent not in known for e in self.edges):
            raise StrongCouplingError('graph edge refers to an unknown node')

    def node(self, key: str) -> ErrorNode:
        for n in self.nodes:
            if n.key == key:
                return n
        raise StrongCouplingError(f'unknown graph node {key!r}')

    def children(self, key: str) -> tuple[ErrorEdge, ...]:
        return tuple(e for e in self.edges if e.parent == key)

    def parents(self, key: str) -> tuple[ErrorEdge, ...]:
        return tuple(e for e in self.edges if e.child == key)

    def share(self, key: str) -> float:
        """Fraction of the working alpha_s variance allocated to a node."""
        return self.node(key).allocation/self.total_variance

    def report(self, *, threshold: float = 0.) -> str:
        """gprof-style call graph: each node with its parents and children."""
        lines = [f'BLINDED alpha_s(MZ) variance flow; blind ID={self.blind_id}',
                 f'working SD={np.sqrt(self.total_variance):.6g}; propagated input SD={np.sqrt(self.input_variance):.6g}',
                 'share = Cov(d_N, d_alpha)/Var_working (signed); marginal = SD of d_N alone', '']
        for n in sorted(self.nodes, key=lambda n: (-n.level, -abs(n.allocation))):
            if abs(n.allocation) < threshold*self.total_variance and n.key != 'alpha':
                continue
            lines.append(f'[{n.key}] {n.label}: share {100*self.share(n.key):.3f}%, marginal SD {np.sqrt(max(n.marginal, 0.)):.4g}')
            for e in sorted(self.parents(n.key), key=lambda e: -abs(e.allocation)):
                lines.append(f'    -> {e.parent}: {100*e.allocation/self.total_variance:.3f}%')
            for e in sorted(self.children(n.key), key=lambda e: -abs(e.allocation)):
                if abs(e.allocation) >= threshold*self.total_variance:
                    lines.append(f'    <- {e.child}: {100*e.allocation/self.total_variance:.3f}%')
        lines.append('Allocations sum over children; sources are independent and their edges sum to their variance.')
        return '\n'.join(lines)

    def __repr__(self) -> str:
        return (f'AlphaErrorGraph({len(self.nodes)} nodes, {len(self.edges)} edges; '
                f'BLINDED working SD={np.sqrt(self.total_variance):.4g}; blind_id={self.blind_id})')

    def to_record(self) -> dict:
        return dict(schema='betafn._analysis_engine.blinded-alpha-error-graph', version=1, blinded=True,
                    blind_id=self.blind_id, total_variance=self.total_variance,
                    input_variance=self.input_variance, provenance=list(self.provenance),
                    nodes=[dict(key=n.key, label=n.label, kind=n.kind, level=n.level, allocation=n.allocation,
                                marginal=n.marginal, attributes=n.attributes) for n in self.nodes],
                    edges=[dict(child=e.child, parent=e.parent, allocation=e.allocation) for e in self.edges],
                    paths=[dict(keys=p.keys, allocation=p.allocation) for p in self.paths],
                    policy='Euler allocations Cov(d_N, d_alpha) of the local linear propagation; '
                           'systematic envelopes are root-level quadrature terms.')

    def save(self, path: str | Path) -> None:
        from .api import _save
        _save(path, self.to_record())

    @classmethod
    def build(cls, alpha: StrongCouplingAnalysisResult, normalization: LambdaResult, scale, *,
              sources: ContinuumSourcePartition | None = None) -> AlphaErrorGraph:
        """Trace the propagated alpha_s fluctuation through every live stage."""
        return _build(alpha, normalization, scale, sources)


class _Linear:
    """Dense derivatives of named fluctuations over one sorted primary universe."""

    def __init__(self, values: dict[str, object], extra=()):
        self.store = _store((*values.values(), *extra))
        self.index = np.unique(np.concatenate([_sparse(v)[0] for v in (*values.values(), *extra)]))
        self.rows: dict[str, np.ndarray] = {}
        for name, value in values.items():
            self.add(name, value)
        self._blocks: dict[tuple, np.ndarray] = {}

    def add(self, name: str, value: object) -> None:
        i, d = _sparse(value)
        row = np.zeros(len(self.index))
        position = np.searchsorted(self.index, i)
        if len(i) and (np.any(position >= len(self.index)) or np.any(self.index[position] != i)):
            raise StrongCouplingError(f'{name} depends on a primary outside the alpha_s ancestry')
        row[position] = d
        self.rows[name] = row

    def positions(self, indices) -> np.ndarray:
        indices = np.intersect1d(np.asarray(indices, dtype=np.intp), self.index)
        return np.searchsorted(self.index, indices)

    def covariance(self, a: str, b: str, group: np.ndarray, rows: np.ndarray | None = None) -> float:
        """Cov restricted to one independent group; ``rows`` subsets a's side."""
        if not len(group):
            return 0.
        key = tuple(group)
        if key not in self._blocks:
            self._blocks[key] = _block(self.store, self.index[group])
        block = self._blocks[key]
        left = self.rows[a][group]
        if rows is not None:
            left = np.where(np.isin(group, rows), left, 0.)
        return float(left @ block @ self.rows[b][group])


def _region_key(name: str) -> str:
    return 'lambda/' + name.lower().replace(' ', '-').replace('(', '').replace(')', '')


def _build(alpha, normalization, scale, sources) -> AlphaErrorGraph:
    from ..chiral_scale import ChiralScaleAnalysisResult
    if (not isinstance(alpha, StrongCouplingAnalysisResult) or not isinstance(normalization, LambdaResult)
            or not isinstance(scale, ChiralScaleAnalysisResult)):
        raise StrongCouplingError('pass the live alpha_s, Lambda and chiral-scale analysis results')
    if normalization.functions is not scale.continuum:
        raise StrongCouplingError('Lambda and scale must descend from the same continuum object')
    inputs = alpha.prediction.inputs
    budget = alpha.budget.to_record()
    jacobian = np.asarray(budget['jacobian'], float)
    if inputs.normalization.blind_id != normalization.gradient_flow.blind_id:
        raise StrongCouplingError('alpha_s was not computed from this Lambda result')
    for name, actual, expected in (
            ('Lambda normalization', inputs.normalization.value, normalization.value(LambdaScheme.MSbar).value),
            ('chiral scale', inputs.radius.fm, scale.central.smearing_radius_fm)):
        if (not np.isclose(gv.mean(actual), gv.mean(expected), rtol=1e-12, atol=0)
                or (isinstance(actual, gv.GVar) and isinstance(expected, gv.GVar)
                    and actual.cov is not expected.cov)
                or gv.sdev(actual-expected) > 1e-9*max(gv.sdev(actual), gv.sdev(expected), 1e-30)):
            raise StrongCouplingError(f'alpha_s was not computed from this live {name}')
    functions = normalization.functions
    z = functions.coordinates()

    # Input-level fluctuations d_i = J_i (x_i - <x_i>); their sum is d_alpha.
    names = ('lambda', 'radius', 'bottom', 'z-mass', 'z-width')
    labels = (r'$\sqrt{8t_0}\,\Lambda_{\overline{\rm MS}}$', r'$\sqrt{8t_0}$ [fm]',
              r'$m_b(m_b)$', r'$M_Z$', r'$\Gamma_Z$')
    fluctuations = {n: j*(x - gv.mean(x)) for n, j, x in zip(names, jacobian, inputs.values)
                    if isinstance(x, gv.GVar)}
    if 'lambda' not in fluctuations or 'radius' not in fluctuations:
        raise StrongCouplingError('Lambda normalization and radius must carry uncertainty')
    value = alpha.alpha_s_mz.value
    fluctuations['alpha'] = value - gv.mean(value)
    # Ln(normalization) = constant - sum_R I_R; the blind and matching are constants.
    scale_lambda = jacobian[0]*float(gv.mean(inputs.normalization.value))
    for region in normalization.regions:
        fluctuations[_region_key(region.name)] = -scale_lambda*(region.integral - gv.mean(region.integral))
    linear = _Linear(fluctuations, z)
    total_input = sum(linear.rows[n] for n in names if n in linear.rows)
    _agree(total_input, linear.rows['alpha'], 'input Jacobian does not reproduce the propagated alpha_s')
    _agree(sum(linear.rows[_region_key(r.name)] for r in normalization.regions), linear.rows['lambda'],
           'Lambda regions do not reproduce the normalization fluctuation')

    # Independent primary groups of the compact store.
    group_of: dict[str, np.ndarray] = {}
    z_positions = linear.positions(np.concatenate([_sparse(v)[0] for v in z]))
    group_of['continuum'] = z_positions
    physical_labels: dict[str, np.ndarray] = {}
    physical = getattr(scale, 'physical', None)
    if physical is not None:
        for name, spacing, row in zip(physical.ensembles, physical.spacings_fm, physical.couplings):
            physical_labels[name] = linear.positions(np.concatenate([_sparse(v)[0] for v in (spacing, *row)]))
        group_of['scale-data'] = np.unique(np.concatenate(list(physical_labels.values())))
    masses = getattr(scale, 'masses', None)
    mass_labels: dict[str, np.ndarray] = {}
    if masses is not None:
        for name, v in zip(('m_c(3 GeV)', 'm_c/m_s'), masses.values):
            mass_labels[name] = linear.positions(_sparse(v)[0])
        group_of['quark-masses'] = np.unique(np.concatenate(list(mass_labels.values())))
    external = {n: linear.positions(_sparse(inputs.values[i])[0]) for i, n in enumerate(names) if i >= 2}
    for n, p in external.items():
        if len(p):
            group_of[n] = p
    claimed = np.concatenate(list(group_of.values()))
    if len(np.unique(claimed)) != len(claimed):
        raise StrongCouplingError('alpha_s source groups overlap')
    residual = np.setdiff1d(np.flatnonzero(linear.rows['radius']), claimed)
    unexplained = np.setdiff1d(np.flatnonzero(linear.rows['alpha']), np.r_[claimed, residual])
    if len(unexplained):
        raise StrongCouplingError('alpha_s depends on primaries outside every declared source')
    if physical is None or masses is None or (len(residual) and len(scale.central.members) == 1):
        mixture, mixture_label = 'scale-other', 'scale-setting inputs (unresolved)'
    else:
        # What remains in the radius is the candidate mixture's added coordinates.
        mixture, mixture_label = 'scale-mixture', '$t_0$ candidate mixture'
    group_of[mixture] = residual
    _check_blocks(linear.store, {k: linear.index[v] for k, v in group_of.items()})
    cov = lambda a, b, g, rows=None: linear.covariance(a, b, group_of[g], rows)

    nodes: list[ErrorNode] = []
    edges: list[ErrorEdge] = []
    paths: list[ErrorPath] = []
    marginal = lambda name, groups: sum(cov(name, name, g) for g in groups)
    every = tuple(group_of)

    systematic = [(s['name'], float(s['magnitude'])**2) for s in budget['systematic_estimates']]
    input_variance = float(budget['input_variance'])
    total = input_variance + sum(v for _, v in systematic)
    nodes.append(ErrorNode('alpha', r'$\alpha_s(M_Z)$', 'result', 5, total, total))
    nodes.append(ErrorNode('propagated', 'propagated inputs', 'propagation', 4, input_variance, input_variance))
    edges.append(ErrorEdge('propagated', 'alpha', input_variance))
    for name, v in systematic:
        key = 'systematic/' + name.replace(' ', '-')
        nodes.append(ErrorNode(key, name, 'systematic', 4, v, v))
        edges.append(ErrorEdge(key, 'alpha', v))
        paths.append(ErrorPath((key, 'alpha'), v))
    for name, label in zip(names, labels):
        if name not in linear.rows:
            continue
        a = sum(cov(name, 'alpha', g) for g in every)
        if not np.any(linear.rows[name]):
            continue
        nodes.append(ErrorNode(f'input/{name}', label, 'input', 3, a, marginal(name, every)))
        edges.append(ErrorEdge(f'input/{name}', 'propagated', a))
    chain = lambda input_: (f'input/{input_}', 'propagated', 'alpha')

    # Components of the inputs: Lambda regions, then the radius' sources.
    components: list[tuple[str, str]] = []
    for region in normalization.regions:
        key = _region_key(region.name)
        a = sum(cov(key, 'alpha', g) for g in every)
        nodes.append(ErrorNode(key, region.name, 'region', 2, a, marginal(key, every),
                               (('lower', f'{region.lower:.6g}'), ('upper', f'{region.upper:.6g}'))))
        edges.append(ErrorEdge(key, 'input/lambda', a))
        components.append((key, 'lambda'))
    linear.rows['radius/continuum'] = np.where(np.isin(np.arange(len(linear.index)), z_positions),
                                               linear.rows['radius'], 0.)
    a = cov('radius/continuum', 'alpha', 'continuum')
    nodes.append(ErrorNode('radius/continuum', r'$\beta(g^2)$ in the $t_0$ matching', 'region', 2, a,
                           cov('radius/continuum', 'radius/continuum', 'continuum')))
    edges.append(ErrorEdge('radius/continuum', 'input/radius', a))
    components.append(('radius/continuum', 'radius'))
    leaves = []
    if physical is not None:
        leaves.append(('scale-data', 'scale-setting data', 'scale-data', physical_labels))
    if masses is not None:
        leaves.append(('quark-masses', 'charm/strange masses', 'external', mass_labels))
    leaves.append((mixture, mixture_label, 'model-mixture', {}))
    for group, label_, kind, members in leaves:
        a = cov('radius', 'alpha', group)
        key = f'radius/{group}'
        nodes.append(ErrorNode(key, label_, kind, 2, a, cov('radius', 'radius', group)))
        edges.append(ErrorEdge(key, 'input/radius', a))
        paths.append(ErrorPath((key, *chain('radius')), a))
        for member, rows in members.items():
            share = cov('radius', 'alpha', group, rows)
            sub = f'{key}/{member}'
            nodes.append(ErrorNode(sub, member, 'source', 1, share, 0.))
            edges.append(ErrorEdge(sub, key, share))
    for n in ('bottom', 'z-mass', 'z-width'):
        if n in group_of:
            paths.append(ErrorPath(chain(n), cov(n, 'alpha', n)))

    # Continuum sources: shared leaves feeding every continuum component.
    rows = {key: linear.rows[key][z_positions] for key, _ in components}
    rows['alpha'] = linear.rows['alpha'][z_positions]
    if sources is None:
        flows = {('continuum/unresolved', key): cov(key, 'alpha', 'continuum') for key, _ in components}
        groups = (SourceGroup('continuum/unresolved', 'continuum (unresolved; pass sources=)', 'unresolved'),)
    else:
        sources.check(functions)
        archive = _archive_basis(z, linear, z_positions)
        projected = {key: archive @ row for key, row in rows.items()}
        flows = {(g.key, key): float(projected[key] @ sources.covariances[i] @ projected['alpha'])
                 for i, g in enumerate(sources.groups) for key, _ in components}
        groups = sources.groups
        for key, _ in components:
            _close(sum(flows[g.key, key] for g in groups), cov(key, 'alpha', 'continuum'),
                   input_variance, f'source partition does not reproduce the continuum allocation of {key}')
    hierarchy = _hierarchy(groups)
    for group in groups:
        a = sum(flows[group.key, key] for key, _ in components)
        parent = hierarchy.get(group.key)
        nodes.append(ErrorNode(group.key, group.label, group.kind, 0 if parent else 1, a, a, group.attributes))
        for key, input_ in components:
            paths.append(ErrorPath((group.key, key, *chain(input_)), flows[group.key, key]))
    aggregate: dict[tuple[str, str], float] = defaultdict(float)
    for group in groups:
        parent = hierarchy.get(group.key)
        if parent is None:
            for key, _ in components:
                edges.append(ErrorEdge(group.key, key, flows[group.key, key]))
            continue
        edges.append(ErrorEdge(group.key, parent[0], sum(flows[group.key, key] for key, _ in components)))
        for key, _ in components:
            aggregate[parent[0], key] += flows[group.key, key]
    for parent, label_ in {p for p in hierarchy.values()}:
        a = sum(aggregate[parent, key] for key, _ in components)
        nodes.append(ErrorNode(parent, label_, 'ensemble-group', 1, a, a, (('bare coupling', parent.split('/')[-1]),)))
        for key, _ in components:
            edges.append(ErrorEdge(parent, key, aggregate[parent, key]))
    graph = AlphaErrorGraph(tuple(nodes), tuple(edges), tuple(paths), float(total), input_variance,
                            inputs.normalization.blind_id,
                            ('Linear propagation of the live blinded alpha_s; Euler covariance allocations.',
                             *(('Continuum sources from the live joint fit.',) if sources is not None else
                               ('Continuum archive coordinates not resolved into ensembles.',))))
    _validate(graph)
    return graph


def _archive_basis(z, linear: _Linear, z_positions: np.ndarray) -> np.ndarray:
    """Pseudo-inverse map from compact-primary to archive-coordinate gradients."""
    basis = np.zeros((len(z), len(z_positions)))
    for k, v in enumerate(z):
        i, d = _sparse(v)
        basis[k, np.searchsorted(linear.index[z_positions], i)] = d
    # Gradients w.r.t. unit primaries u map to archive coordinates as u A^+.
    return np.linalg.pinv(basis, rcond=1e-13).T


def _hierarchy(groups) -> dict[str, tuple[str, str]]:
    """Group ensembles by bare coupling, so every volume and mass stays visible."""
    out = {}
    for g in groups:
        if g.kind == 'ensemble':
            bare = g.attribute('bare coupling')
            out[g.key] = (f'bare/{bare}', rf'$\beta_b={bare.replace("p", ".")}$')
    return out


def _agree(a: np.ndarray, b: np.ndarray, message: str) -> None:
    if np.linalg.norm(a - b) > _TOLERANCE*max(np.linalg.norm(b), 1e-300):
        raise StrongCouplingError(message)


def _close(a: float, b: float, scale: float, message: str) -> None:
    if abs(a - b) > _TOLERANCE*max(abs(scale), 1e-300):
        raise StrongCouplingError(message)


def _validate(graph: AlphaErrorGraph) -> None:
    """Children sum to parents; sources' edges sum to their variance."""
    for n in graph.nodes:
        children = graph.children(n.key)
        if children:
            _close(sum(e.allocation for e in children), n.allocation, graph.total_variance,
                   f'children of {n.key} do not sum to its allocation')
    for p in graph.paths:
        if p.keys[-1] != 'alpha':
            raise StrongCouplingError('every strand must end at alpha_s')
    _close(sum(p.allocation for p in graph.paths), graph.total_variance, graph.total_variance,
           'strands do not sum to the working variance')


def massive_onset(joint, bare_couplings) -> float:
    """Smallest fitted g^2 among the given (chirally extrapolated) bare couplings."""
    wanted = {Decimal(str(b)) for b in bare_couplings}
    low, high = joint.configuration.times or (-np.inf, np.inf)
    values = [float(gv.mean(c)) for t in joint.source.trajectories if t.key.identity[0] in wanted
              for ch in t.channels for time, c in zip(ch.flow_times, ch.coupling) if low <= time <= high]
    if not values:
        raise StrongCouplingError('none of the requested bare couplings entered the joint fit')
    return min(values)
