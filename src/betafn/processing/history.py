"""Explicit history identity, cadence and replica audit; no guessed MC labels."""
from pathlib import Path
import hashlib
import json
import numpy as np


def audit_history(payload, path, count, options=None):
    """Return a recorded audit and an optional explicit replica layout.

    Older .bin files contain no IDs. Row order is then an assumption, not an
    audited trajectory history. A user-supplied manifest must identify the
    exact file by SHA256 before it can supply missing IDs/cadence/cut evidence.
    """
    options = options or {}; path = Path(path)
    policy = options.get('history_policy','record')
    if policy not in ('record','raise'): raise ValueError('history_policy must be record or raise')
    metadata = payload.get('history_metadata', {})
    if not isinstance(metadata,dict): raise ValueError('history_metadata must be a mapping')
    origin = 'embedded history_metadata'
    manifest = options.get('history_manifest')
    if manifest is not None:
        m = json.loads(Path(manifest).read_text())
        if m.get('schema') != 'betafn.history-layout.v1': raise ValueError('Unknown history manifest schema')
        metadata = m.get('files',{}).get(path.name)
        if metadata is None: raise ValueError(f'History manifest missing {path.name}')
        expected = metadata.get('sha256')
        if not expected: raise ValueError('History manifest must bind each file by SHA256')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2),b''): digest.update(block)
        if digest.hexdigest() != expected: raise ValueError(f'Stale history manifest for {path.name}')
        origin = f'SHA256-verified {manifest}'
    ids = metadata.get('configuration_ids',payload.get('configuration_ids'))
    replicas = metadata.get('replicas')
    if replicas is None and ids is not None:
        replicas = [dict(name='stream',coordinates=ids,cadence=metadata.get('cadence'))]
    unresolved = []
    if replicas is None:
        unresolved.append('configuration IDs/cadence/replica boundaries not supplied; stored row order assumed')
    else:
        total = 0
        normalized=[]
        for replica in replicas:
            ids = list(replica.get('coordinates',()))
            cadence = replica.get('cadence')
            if (not ids or any(isinstance(x,bool) or int(x)!=x for x in ids)
                    or cadence is None or isinstance(cadence,bool) or int(cadence)!=cadence or cadence<1):
                raise ValueError(f'Explicit ordered integer configuration labels and cadence required: {path.name}')
            if any(b<=a or (b-a)%cadence for a,b in zip(ids,ids[1:])):
                raise ValueError(f'Unordered, duplicate or off-cadence labels: {path.name}')
            total += len(ids)
            normalized.append(dict(name=replica.get('name','stream'),coordinates=[int(x) for x in ids],cadence=int(cadence)))
        if total != count: raise ValueError(f'History label count differs from data rows: {path.name}')
        if len({r['name'] for r in normalized})!=len(normalized): raise ValueError('Replica names must be distinct')
        replicas=normalized
    if not metadata.get('thermalization_provenance'):
        unresolved.append('thermalization cut/stationarity evidence not supplied')
    if policy == 'raise' and unresolved:
        raise ValueError(f'Unresolved history audit for {path.name}: '+ '; '.join(unresolved))
    return dict(file=path.name,n_configurations=count,source=origin,
                history_status='verified-layout-and-declared-cut' if not unresolved else 'conditional',
                thermalization_provenance=metadata.get('thermalization_provenance'),
                unresolved=unresolved), replicas


def probe_histories(dataset, path, times, *, observables=('Ep','Es','Ec','Q'), options=None):
    """Stream one trusted file at a time; retain only calibration-time probes.

    The calibrated slow model assumes a regular single stream. Files whose
    explicit metadata say otherwise are excluded from its calibration, and
    are reported; they still can use the gap-aware Bartlett-factor estimator.
    """
    import pickle
    histories, evidence = [], []
    for bare, volumes in dataset.items():
        for volume,masses in volumes.items():
            for mass,flows in masses.items():
                parts = []
                layouts = []
                for flow in flows:
                    file = Path(path)/f'{bare}_{volume}_{mass}_{flow}.bin'
                    with file.open('rb') as stream: raw = pickle.load(stream)
                    grid = np.asarray(raw.get('flow_times',()),float)
                    if not len(grid): continue
                    if min(times)<grid[0] or max(times)>grid[-1]:
                        raise ValueError(f'Calibration times outside measured support: {file.name}')
                    rows = [int(np.argmin(abs(grid-t))) for t in times]
                    columns = [np.asarray(raw[k],float)[rows].T for k in observables if k in raw]
                    X = np.column_stack(columns)
                    audit,layout = audit_history(raw,file,len(X),options)
                    evidence.append(audit); layouts.append(layout)
                    parts.append(X)
                if not parts: continue
                if len({len(x) for x in parts}) != 1 or any(l != layouts[0] for l in layouts):
                    raise ValueError('Calibration requires aligned flow histories, never independent concatenation')
                layout = layouts[0]
                if layout is not None and (len(layout)!=1 or np.any(np.diff(layout[0]['coordinates'])!=layout[0]['cadence'])):
                    evidence[-1]['calibration_exclusion']='slow model requires a single regular stream'
                    continue
                histories.append(np.column_stack(parts))
    return histories,evidence
