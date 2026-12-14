"""Continuous flow curves as fixed linear maps of a shared joint distribution.

Interpolating cubic splines: scipy.interpolate.CubicSpline (de Boor's spline
construction). No smoothing, discarded coefficients, or independent point errors.
The reconstruction/boundary condition is a declared toolkit approximation.
The shared-distribution maps preserve joint covariance across evaluations and
derivatives. No covariance prior or temporal inference method is selected here.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.interpolate import CubicSpline

from ._artifact_bundle import open_member, publish_bundle
from .artifact_metadata import file_sha256, json_sha256, make_manifest, verify_manifest
from .distributions import JointDistribution, DistributionError, _budget


_ARTIFACT_KIND = 'continuous-distribution'


@dataclass(frozen=True)
class SplineChannel:
    flow: str
    observable: str
    times: tuple[float, ...]

    def __post_init__(self):
        t = np.asarray(self.times, dtype=float)
        if (not isinstance(self.flow,str) or not isinstance(self.observable,str)
                or not self.flow or not self.observable or t.ndim != 1 or len(t) < 4
                or not np.isfinite(t).all() or np.any(t < 0) or np.any(np.diff(t) <= 0)):
            raise DistributionError('Spline channel requires labels and >=4 increasing nonnegative times')
        object.__setattr__(self, 'times', tuple(float(x) for x in t))


@dataclass(frozen=True)
class SplineRepresentation:
    """Full-knot cardinal cubic interpolant of normalized coupling values.

    The stochastic coordinates are the original knot values, in channel order.
    Boundary conditions affect derivatives; they are not uncertainty estimates.
    Output-grid refinement does not alter these coordinates or their prior.
    """
    channels: tuple[SplineChannel, ...]
    boundary: str = 'not-a-knot'
    memory_limit_mib: float = 512

    def __post_init__(self):
        channels = tuple(self.channels)
        if (not channels or any(not isinstance(c, SplineChannel) for c in channels)
                or len({(c.flow, c.observable) for c in channels}) != len(channels)):
            raise DistributionError('Declare distinct spline channels')
        if self.boundary not in ('natural', 'not-a-knot'):
            raise DistributionError('Spline boundary must be natural or not-a-knot')
        _budget(0, self.memory_limit_mib)
        object.__setattr__(self, 'channels', channels)

    @property
    def coordinates(self):
        return tuple(json.dumps((c.flow,c.observable,t),separators=(',',':'))
                     for c in self.channels for t in c.times)

    def matrix(self, coordinates, *, quantity='coupling'):
        """Map original knot values to requested values, d/dt, or beta=-t*d/dt."""
        queries = tuple(tuple(q) for q in coordinates)
        if not queries or quantity not in ('coupling', 'derivative', 'beta'):
            raise DistributionError('Declare queries and coupling/derivative/beta quantity')
        d = len(self.coordinates)
        largest = max(len(c.times) for c in self.channels)
        _budget(8*(len(queries)*d + 8*largest*largest), self.memory_limit_mib)
        result = np.zeros((len(queries),d)); offset = 0
        known = {(c.flow,c.observable) for c in self.channels}
        for q in queries:
            if len(q)!=3 or tuple(q[:2]) not in known or not np.isfinite(float(q[2])):
                raise DistributionError('Unknown channel or invalid flow-time query')
        for c in self.channels:
            rows = [i for i,q in enumerate(queries) if tuple(q[:2])==(c.flow,c.observable)]
            n = len(c.times)
            if rows:
                t = np.asarray([queries[i][2] for i in rows],dtype=float)
                if np.any(t < c.times[0]) or np.any(t > c.times[-1]):
                    raise DistributionError('Spline extrapolation is disabled')
                spline = CubicSpline(c.times,np.eye(n),bc_type=self.boundary,extrapolate=False)
                block = spline(t,nu=int(quantity!='coupling'))
                if quantity=='beta': block *= -t[:,None]
                result[np.asarray(rows),offset:offset+n] = block
            offset += n
        return result

    def apply(self, distribution, coordinates, *, quantity='coupling'):
        if distribution.coordinates != self.coordinates:
            raise DistributionError('Distribution does not use this representation knot coordinates')
        queries = tuple(tuple(q) for q in coordinates)
        labels = tuple(json.dumps((quantity,*q),separators=(',',':')) for q in queries)
        return distribution.affine(self.matrix(queries,quantity=quantity),coordinates=labels)


@dataclass(frozen=True)
class ContinuousDistribution:
    """One joint knot distribution, evaluated and differentiated without refitting."""
    representation: SplineRepresentation
    knots: JointDistribution

    def __post_init__(self):
        if self.knots.coordinates != self.representation.coordinates:
            raise DistributionError('Joint law and spline coordinates disagree')

    def evaluate(self, coordinates, *, quantity='coupling'):
        return self.representation.apply(self.knots,coordinates,quantity=quantity)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        data = dict(version=2, **representation_metadata(self.representation))
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            staged = Path(staging)
            self.knots.save(staged/'knots.npz')
            data['artifact_metadata'] = make_manifest(
                _ARTIFACT_KIND, {'spline.json': json_sha256(data),
                                 'knots.npz': file_sha256(staged/'knots.npz')},
                details=dict(source_id=self.knots.source_id,
                             coordinate_count=len(self.knots.coordinates), complete=True),
            )
            (staged/'spline.json').write_text(
                json.dumps(data, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8',
            )
            members = ('knots.npz',)
            publish_bundle(staged, directory, 'spline.json', data, members, lambda _: members)

    @classmethod
    def load(cls, directory, *, memory_limit_mib=512):
        directory = Path(directory)
        try:
            _budget(0, memory_limit_mib)
            with (directory/'spline.json').open('rb') as stream:
                _budget(os.fstat(stream.fileno()).st_size, memory_limit_mib)
                data = json.load(stream)
            if not isinstance(data, dict):
                raise DistributionError('Invalid spline checkpoint metadata')
            with open_member(directory, 'spline.json', data, 'knots.npz') as knots:
                if 'artifact_metadata' in data:
                    manifest = data.pop('artifact_metadata')
                    verify_manifest(manifest, _ARTIFACT_KIND, {
                        'spline.json': json_sha256(data), 'knots.npz': file_sha256(knots),
                    })
                elif data.get('version') == 2:
                    raise DistributionError('Missing spline checkpoint artifact metadata')
                if data.get('version') not in (1, 2):
                    raise DistributionError('Unsupported spline checkpoint version')
                representation = representation_from_metadata(data, memory_limit_mib=memory_limit_mib)
                distribution = JointDistribution.load(knots, memory_limit_mib=memory_limit_mib)
            return cls(representation, distribution)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            if isinstance(exc, DistributionError):
                raise
            raise DistributionError(f'Invalid continuous distribution checkpoint: {exc}') from exc




@dataclass(frozen=True, eq=False)
class NativeSplineChannel:
    """Complete native cubic energy space, multiplied by known normalization.

    Free endpoint slopes retain the restriction of the source's global spline;
    no natural boundary condition is imposed at a selected subwindow. Greville
    sites label rescaled coefficients, not additional observed flow values.
    """
    flow: str
    observable: str
    breaks: tuple[float, ...]
    normalization_times: tuple[float, ...]
    normalization_values: np.ndarray

    def __post_init__(self):
        from .distributions import _frozen
        b=np.asarray(self.breaks,dtype=float);t=np.asarray(self.normalization_times,dtype=float)
        n=np.asarray(self.normalization_values,dtype=float)
        if (not isinstance(self.flow,str) or not self.flow or not isinstance(self.observable,str) or not self.observable
                or b.ndim!=1 or len(b)<2 or not np.isfinite(b).all() or np.any(np.diff(b)<=0)
                or t.ndim!=1 or len(t)<len(b)+2 or np.any(np.diff(t)<=0)
                or not np.isfinite(t).all() or not np.isfinite(n).all() or n.shape!=t.shape
                or np.any(n<=0) or b[0]<=0 or t[0]!=b[0] or t[-1]!=b[-1]):
            raise DistributionError('Invalid native breaks, positive normalization or selected domain')
        object.__setattr__(self,'breaks',tuple(map(float,b)))
        object.__setattr__(self,'normalization_times',tuple(map(float,t)))
        object.__setattr__(self,'normalization_values',_frozen(n))

    @property
    def knot_vector(self):
        return np.r_[np.repeat(self.breaks[0],4),self.breaks[1:-1],np.repeat(self.breaks[-1],4)]

    @property
    def times(self):
        knots=self.knot_vector
        return tuple(float(np.mean(knots[j+1:j+4])) for j in range(len(knots)-4))

    def basis(self,query,*,derivative=False):
        from scipy.interpolate import BSpline
        t=np.asarray(query,dtype=float)
        if t.ndim!=1 or not np.isfinite(t).all() or np.any(t<self.breaks[0]) or np.any(t>self.breaks[-1]):
            raise DistributionError('Native spline extrapolation is disabled')
        spline=BSpline(self.knot_vector,np.eye(len(self.times)),3,extrapolate=False)
        normalizer=CubicSpline(self.normalization_times,self.normalization_values,bc_type='not-a-knot',extrapolate=False)
        scale=normalizer(self.times)
        result=normalizer(t)[:,None]*spline(t)
        if derivative:
            result=normalizer(t,1)[:,None]*spline(t)+normalizer(t)[:,None]*spline(t,1)
        return result/scale[None,:]


@dataclass(frozen=True)
class NativeSplineRepresentation:
    """One full native spline space; dense resampling never adds observations.

    Native knot locations come from audited source integration grids. Encoding
    is a fixed QR coordinate change, not a data-selected rank or smoother.
    Source floating reconstruction residuals must be retained by ingestion.
    """
    channels: tuple[NativeSplineChannel, ...]
    memory_limit_mib: float = 768
    boundary: str = 'native_free'

    def __post_init__(self):
        channels=tuple(self.channels)
        if (not channels or any(not isinstance(c,NativeSplineChannel) for c in channels)
                or len({(c.flow,c.observable) for c in channels})!=len(channels) or self.boundary!='native_free'):
            raise DistributionError('Declare distinct native spline channels with free window endpoints')
        object.__setattr__(self,'channels',channels);_budget(0,self.memory_limit_mib)

    @property
    def coordinates(self):
        return tuple(json.dumps(('native_coefficient',c.flow,c.observable,i,t),separators=(',',':'))
                     for c in self.channels for i,t in enumerate(c.times))

    def matrix(self,coordinates,*,quantity='coupling'):
        queries=tuple(tuple(q) for q in coordinates)
        if not queries or quantity not in ('coupling','derivative','beta'):
            raise DistributionError('Declare queries and coupling/derivative/beta quantity')
        _budget(16*len(queries)*len(self.coordinates),self.memory_limit_mib)
        known={(c.flow,c.observable) for c in self.channels}
        if any(len(q)!=3 or q[:2] not in known for q in queries):raise DistributionError('Unknown native channel')
        result=np.zeros((len(queries),len(self.coordinates)));offset=0
        for c in self.channels:
            rows=[i for i,q in enumerate(queries) if q[:2]==(c.flow,c.observable)]
            if rows:
                t=np.asarray([queries[i][2] for i in rows],dtype=float)
                block=c.basis(t,derivative=quantity!='coupling')
                if quantity=='beta':block*=-t[:,None]
                result[np.asarray(rows),offset:offset+len(c.times)]=block
            offset+=len(c.times)
        return result

    def apply(self,distribution,coordinates,*,quantity='coupling'):
        if distribution.coordinates!=self.coordinates:raise DistributionError('Native coefficient law coordinates disagree')
        queries=tuple(tuple(q) for q in coordinates)
        return distribution.affine(self.matrix(queries,quantity=quantity),
            coordinates=tuple(json.dumps((quantity,*q),separators=(',',':')) for q in queries))

    def encode(self,values,*,relative_tolerance=1e-12):
        from scipy.linalg import solve_triangular
        x=np.asarray(values,dtype=float)
        dense=sum(len(c.normalization_times) for c in self.channels)
        if x.ndim!=2 or x.shape[1]!=dense or not np.isfinite(x).all():raise DistributionError('Native encoding input shape mismatch')
        _budget(32*(x.size+len(x)*len(self.coordinates)),self.memory_limit_mib)
        coefficients=[];residuals=[];offset=0
        for c in self.channels:
            count=len(c.normalization_times);data=x[:,offset:offset+count]
            design=c.basis(c.normalization_times)
            q,r=np.linalg.qr(design,mode='reduced')
            coef=solve_triangular(r,(data@q).T,lower=False).T
            residual=data-coef@design.T
            error=np.linalg.norm(residual)/max(np.linalg.norm(data),np.finfo(float).tiny)
            if error>relative_tolerance:raise DistributionError(f'Input is not in declared native spline space: residual {error:g}')
            coefficients.append(coef);residuals.append(residual);offset+=count
        return np.concatenate(coefficients,axis=1),np.concatenate(residuals,axis=1)


def representation_metadata(representation):
    """Versioned numeric description of either actual supported curve map."""
    if isinstance(representation,NativeSplineRepresentation):
        return dict(kind='native_normalized_bspline',boundary=representation.boundary,
            channels=[dict(flow=c.flow,observable=c.observable,breaks=c.breaks,
                           normalization_times=c.normalization_times,
                           normalization_values=c.normalization_values.tolist()) for c in representation.channels])
    if isinstance(representation,SplineRepresentation):
        return dict(kind='point_spline',boundary=representation.boundary,
                    channels=[dict(flow=c.flow,observable=c.observable,times=c.times) for c in representation.channels])
    raise DistributionError('Unsupported curve representation')


def representation_from_metadata(data,*,memory_limit_mib=768):
    if data.get('kind','point_spline')=='native_normalized_bspline':
        return NativeSplineRepresentation(tuple(NativeSplineChannel(**c) for c in data['channels']),memory_limit_mib,data['boundary'])
    if data.get('kind','point_spline')=='point_spline':
        return SplineRepresentation(tuple(SplineChannel(**c) for c in data['channels']),data['boundary'],memory_limit_mib)
    raise DistributionError('Unsupported curve representation checkpoint')
