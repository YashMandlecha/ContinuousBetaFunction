"""Audited source geometry and actual Monte Carlo labels for continuous input.

The production reparser (2026-10-22/reparse_flow.py:parse_flow) constructs natural
cubic ENERGY curves before tree-level normalization. Native cubic coefficients
retain this entire information space; derived dense samples are not extra data.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from ..core.curves import NativeSplineChannel,NativeSplineRepresentation
from ..core.distributions import DistributionError
from .statistics.replicas import Replica,ReplicaLayout
from .tree_level import CorrectionRequest


def recorded_layout(ids,count,declared=None):
    if ids is None:
        if declared is None:raise DistributionError('Declare configuration layout when input has no recorded IDs')
        return declared
    labels=np.asarray(ids)
    if (labels.shape!=(count,) or labels.dtype.kind not in 'iu' or not np.isfinite(labels).all()):
        raise DistributionError('Recorded configuration IDs disagree with history rows')
    labels=tuple(int(x) for x in labels)
    if declared is not None:
        existing=tuple(x for r in declared.replicas for x in r.coordinates)
        if labels!=existing:raise DistributionError('Declared layout contradicts recorded configuration IDs')
        return declared
    differences=np.diff(labels)
    if np.any(differences<=0):raise DistributionError('Declare independent replica boundaries for non-increasing recorded IDs')
    cadence=int(np.gcd.reduce(differences))
    return ReplicaLayout((Replica('recorded-configuration-ids',labels,cadence),))


def _source_path(value,entry_path):
    value=Path(value)
    if value.is_absolute() and value.is_file():return value
    for root in (Path.cwd(),*Path(entry_path).resolve().parents):
        candidate=root/value
        if candidate.is_file():return candidate
    raise DistributionError(f'Audited native source path unavailable: {value}')


def native_representation(task,times,normalizations,metadata,*,memory_limit_mib=768):
    if metadata.get('interpolation')!='natural cubic spline' or 'manifest' not in metadata:
        raise DistributionError('Native representation requires declared source interpolation and manifest')
    manifest_path=_source_path(metadata['manifest'],task.entry.path)
    manifest=json.loads(manifest_path.read_text())
    sources=manifest.get('source_logs',())
    if not sources:raise DistributionError('Native source manifest has no source flow logs')
    source=next((s for s in sources if s.get('retained')),sources[0])
    path=_source_path(source['file'],task.entry.path)
    with path.open('rb') as stream:source_hash=hashlib.file_digest(stream,'sha256').hexdigest()
    if source_hash!=source['sha256']:raise DistributionError('Audited native flow log changed since its manifest')
    native=np.loadtxt(path,usecols=(1,),ndmin=1)
    breaks=native[(native>=times[0])&(native<=times[-1])]
    if len(breaks)<2 or breaks[0]!=times[0] or breaks[-1]!=times[-1]:
        raise DistributionError('Selected window endpoints must be native knots for exact restriction')
    channels=tuple(NativeSplineChannel(task.entry.flow,o,tuple(breaks),tuple(times),n)
                   for o,n in zip(task.observables,normalizations))
    rep=NativeSplineRepresentation(channels,memory_limit_mib)
    # This interpolation concerns a KNOWN deterministic normalization only.
    # Validate values and product-rule derivatives against direct correction calls.
    width=times[-1]-times[0]
    query=np.linspace(times[0]+width/51,times[-1]-width/51,19)
    step=min(.0005,times[0]/100)
    checks=[]
    for channel,nvalues in zip(channels,normalizations):
        def exact(t):
            result=task.correction.estimate(CorrectionRequest(tuple(map(float,t)),task.entry.key.volume,
                task.entry.flow,task.gauge_action,channel.observable))
            return 128*np.pi**2/(3*(task.nc**2-1))*np.asarray(t)**2/(1+result.delta)
        n=CubicSpline(times,nvalues,bc_type='not-a-knot')
        reference=exact(query)
        derivative=(exact(query-2*step)-8*exact(query-step)+8*exact(query+step)-exact(query+2*step))/(12*step)
        value_error=float(np.max(abs(n(query)/reference-1)))
        derivative_error=float(np.max(abs(n(query,1)-derivative)/np.maximum(abs(derivative),1e-30)))
        if value_error>1e-10 or derivative_error>1e-7:
            raise DistributionError('Deterministic normalization interpolation exceeds accuracy budget')
        checks.append(dict(observable=channel.observable,value_relative_error=value_error,
                           derivative_relative_error=derivative_error))
    evidence=dict(native_manifest=str(manifest_path),native_grid_source=str(path),native_grid_source_sha256=source_hash,
        native_breaks=len(breaks),coefficients_per_channel=len(channels[0].times),dense_points=len(times),
        normalization_interpolation_checks=checks,representation='complete native cubic energy space times known normalization',
        selected_endpoint_rule='free endpoints retain original source spline restriction')
    return rep,evidence
