"""Retained normalized configuration curves, independent of inference method.

Uses the existing operator-combination and tree-level normalization helpers.
Bartlett supplies an optional observational Gaussian approximation; spline
evaluation and differentiation are fixed linear maps of a shared distribution.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import BadZipFile, ZipFile

import numpy as np

from ..core.artifact_metadata import load_npz, save_npz
from ..core.curves import SplineChannel, SplineRepresentation, ContinuousDistribution, NativeSplineRepresentation, representation_metadata, representation_from_metadata
from ..core.distributions import DistributionError, JointDistribution, _frozen, _budget
from .statistics.replicas import Replica, ReplicaLayout


_ARTIFACT_KIND = 'continuous-histories'


def _history_digest(representation, layout, provenance, values, residual):
    header = dict(channels=[(c.flow, c.observable, c.times) for c in representation.channels],
                  boundary=representation.boundary,
                  layout=[(r.name, r.coordinates, r.cadence) for r in layout.replicas],
                  provenance=provenance)
    if isinstance(representation, NativeSplineRepresentation):
        header['native_representation'] = representation_metadata(representation)
    digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
    digest.update(memoryview(np.ascontiguousarray(values, dtype=float)).cast('B'))
    if residual is not None:
        digest.update(memoryview(np.ascontiguousarray(residual, dtype=float)).cast('B'))
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class ContinuousHistories:
    representation: SplineRepresentation
    values: np.ndarray
    layout: ReplicaLayout
    provenance: tuple[str, ...]
    reconstruction_residual: np.ndarray | None = None

    def __post_init__(self):
        x = np.asarray(self.values,dtype=float)
        if (not isinstance(self.layout,ReplicaLayout) or
                x.shape != (self.layout.configuration_count,len(self.representation.coordinates))
                or not np.isfinite(x).all() or not self.provenance):
            raise DistributionError('Finite normalized histories, matching layout and provenance required')
        _budget(2*x.nbytes,self.representation.memory_limit_mib)
        object.__setattr__(self,'values',_frozen(x))
        object.__setattr__(self,'provenance',tuple(self.provenance))
        if self.reconstruction_residual is not None:
            residual=np.asarray(self.reconstruction_residual,dtype=float)
            if (not isinstance(self.representation,NativeSplineRepresentation)
                    or residual.shape!=(len(x),sum(len(c.normalization_times) for c in self.representation.channels))
                    or not np.isfinite(residual).all()):
                raise DistributionError('Malformed retained native reconstruction residual')
            _budget(2*(x.nbytes+residual.nbytes),self.representation.memory_limit_mib)
            object.__setattr__(self,'reconstruction_residual',_frozen(residual))

    def bartlett(self, method):
        """Exact existing estimator; unresolved status remains advisory."""
        if hasattr(method,'layout') and method.layout != self.layout:
            raise DistributionError('Bartlett and history layouts disagree')
        if not hasattr(method,'layout'):
            r = self.layout.replicas
            if len(r)!=1 or r[0].missing_count:
                from .statistics.bartlett import BartlettLongRunCovariance
                from .statistics.replicas import ReplicaBartlett
                selected=method.method_for(len(self.values)) if hasattr(method,'method_for') else method
                if not isinstance(selected,BartlettLongRunCovariance):
                    raise DistributionError('Use ReplicaBartlett for independent replicas or gaps')
                method=ReplicaBartlett(self.layout,selected.maximum_lag,selected.stability,selected.on_unresolved)
        return method.estimate_numeric(self.values)

    def observational_distribution(self, method):
        estimate = self.bartlett(method)
        joint = JointDistribution(self.representation.coordinates,estimate.means[None,:],
            np.zeros(1),estimate.factor.T[None,:,:],self.digest,
            self.provenance+('Bartlett Gaussian observational approximation; not a temporal posterior',),
            memory_limit_mib=self.representation.memory_limit_mib)
        return ContinuousDistribution(self.representation,joint)

    @property
    def digest(self):
        return _history_digest(self.representation, self.layout, self.provenance,
                               self.values, self.reconstruction_residual)

    def save(self, path):
        metadata=dict(version=1,channels=[dict(flow=c.flow,observable=c.observable,times=c.times)
            for c in self.representation.channels],boundary=self.representation.boundary,
            replicas=[dict(name=r.name,coordinates=r.coordinates,cadence=r.cadence)
                      for r in self.layout.replicas],provenance=self.provenance,digest=self.digest)
        arrays=dict(values=self.values)
        if isinstance(self.representation,NativeSplineRepresentation):
            metadata['representation']=representation_metadata(self.representation)
        if self.reconstruction_residual is not None:arrays['reconstruction_residual']=self.reconstruction_residual
        path = Path(path)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory)/'histories.npz'
            save_npz(temporary, _ARTIFACT_KIND,
                     details=dict(history_id=metadata['digest'], replicas=[r.name for r in self.layout.replicas],
                                  configuration_count=self.layout.configuration_count, complete=True),
                     metadata=np.array(json.dumps(metadata, sort_keys=True)), **arrays)
            temporary.replace(path)

    @classmethod
    def load(cls, path, *, memory_limit_mib=512):
        try:
            with Path(path).open('rb') as stream:
                with ZipFile(stream) as archive:
                    _budget(sum(i.file_size for i in archive.infolist()), memory_limit_mib/3)
                stream.seek(0)
                with load_npz(stream, _ARTIFACT_KIND) as data:
                    meta = json.loads(str(data['metadata']))
                    if meta['version'] != 1:
                        raise DistributionError('Unsupported continuous history checkpoint')
                    values = data['values']
                    residual = data['reconstruction_residual'] if 'reconstruction_residual' in data.files else None
            rep = representation_from_metadata(meta.get('representation', meta),
                                               memory_limit_mib=memory_limit_mib)
            layout = ReplicaLayout(tuple(Replica(**r) for r in meta['replicas']))
            provenance = tuple(meta['provenance'])
            if _history_digest(rep, layout, provenance, values, residual) != meta['digest']:
                raise DistributionError('Continuous histories checksum mismatch')
            return cls(rep, values, layout, provenance, residual)
        except (KeyError, OSError, TypeError, ValueError, EOFError, BadZipFile) as exc:
            if isinstance(exc, DistributionError):
                raise
            raise DistributionError(f'Invalid continuous history checkpoint: {exc}') from exc

    @classmethod
    def from_entry(cls, entry, configuration, *, nc=3, gauge_action='s',
                   boundary='not-a-knot', layout=None, memory_limit_mib=512, native=None):
        """Read normalized histories with actual IDs and source-aware curve geometry.

        Recorded IDs are authoritative. Ordinary original-point inputs need an
        explicit layout when IDs are absent. Native interpolation metadata selects
        its exact coefficient space automatically; native=False is an explicit
        legacy point-space comparison, never the production default.
        """
        from .process import _entry_task, _read_entry_histories, _entry_normalizations
        from .native_input import recorded_layout,native_representation
        from .one_loop.oln import FiniteVolumeOneLoopNormalization
        from ..core.errors import ConfigurationError
        if isinstance(configuration.correction.method, FiniteVolumeOneLoopNormalization):
            raise ConfigurationError("one-loop normalization requires file-based processing of joint energy means")
        task=_entry_task(entry,configuration,nc,gauge_action)
        t,x,extra=_read_entry_histories(task,metadata=True)
        layout=recorded_layout(extra['configuration_ids'],len(x),layout)
        normalization,corrections=_entry_normalizations(task,t)
        x=x*np.concatenate(normalization)[None,:]
        metadata=extra['metadata']
        use_native=(metadata.get('interpolation')=='natural cubic spline' and 'manifest' in metadata) if native is None else native
        residual=None;additional=()
        if use_native:
            rep,geometry_evidence=native_representation(task,t,normalization,metadata,memory_limit_mib=memory_limit_mib)
            x,residual=rep.encode(x)
            additional=(json.dumps(geometry_evidence,sort_keys=True),
                        'All native cubic information retained; dense reconstruction residual stored as numerical evidence')
        else:
            rep=SplineRepresentation(tuple(SplineChannel(entry.flow,o,tuple(t)) for o in task.observables),boundary,memory_limit_mib)
        evidence=('Normalized coupling histories; operators combined before reduction',
                  str(entry.path),str(entry.key.identity),
                  json.dumps(dict(times=task.times,observables=task.observables,combine=task.combine,
                                  nc=nc,gauge_action=gauge_action),sort_keys=True),
                  *(repr(c) for c in corrections),*additional,
                  'Configuration coordinates: recorded IDs' if extra['configuration_ids'] is not None else 'Configuration coordinates: explicit caller layout')
        return cls(rep,x,layout,evidence,residual)
