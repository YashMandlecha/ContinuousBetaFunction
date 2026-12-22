"""Lugsail sensitivity from aligned MC histories, with reusable small kernels.

The scan evaluates declared r/c grids and bandwidths. It records unresolved
estimates explicitly and leaves central-estimator selection to a stability review.
References: Vats and Flegal, arXiv:1809.04541; Schaefer et al., arXiv:1009.5228.
"""
from pathlib import Path
import json
import numpy as np
from .bartlett import plugin_bartlett_bandwidth, centering_correction
from .robust import history_bartlett_factor

DEFAULT_R = (1., 1.5, 2., 2.5, 3., 4., 5.)
DEFAULT_C = (0., .1, .25, 1/3, .5, 2/3, .75, .9)
DEFAULT_SCALES = (.5, 1., 1.5, 2., 3., 4.)


def normalized_histories(bf, channels, *, bare, volume, mass, flow):
    """Use the production normalization and derivative on each configuration."""
    import gvar as gv
    grid = np.asarray(channels['flow_times'], float)
    result = {}
    operators = tuple(op for op in bf.os if 'E'+op in channels)
    if bf._correction in ('one-loop-normalization', 'finite-volume-one-loop-normalization'):
        factors = bf._one_loop_processor.apply(tuple(np.ones(len(grid)) for _ in operators), grid,
            coupling=bare, volume=volume, mass=mass, flow=flow, operators=operators)
        normalizations = [np.asarray(gv.mean(factor),float) for factor,_ in factors]
    else:
        normalizations = [bf._norm(grid,volume,flow,op) for op in operators]
    for op, norm in zip(operators,normalizations):
        measured = np.asarray(channels['E'+op],float)*norm[:,None]
        beta = np.column_stack([bf._dxdlogt(column,grid) for column in measured.T])
        result['g2_'+op] = dict(zip(map(str,grid[2:-2]),measured[2:-2]))
        result['beta_'+op] = dict(zip(map(str,grid[2:-2]),beta))
    return result


def scan_history(values, *, r_values=DEFAULT_R, c_values=DEFAULT_C,
                 bandwidth_scales=DEFAULT_SCALES, max_fraction=.25,
                 bandwidth=None, layout=None):
    """Evaluate covariance on a declared probe vector, retaining failed candidates.

    A continuum of parameters cannot be exhausted. Each distinct floor((M+1)/r)
    kernel is evaluated once. All r/c requests are recorded for reproducibility.
    Covariance eigenvalues are assessed in correlation units with no PSD repair.
    """
    x = np.asarray(values, float)
    if x.ndim != 2 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError('Finite aligned histories with N>=4 are required')
    if not 0 < max_fraction < 1:
        raise ValueError('max_fraction must be between zero and one')
    if (not r_values or not c_values or not bandwidth_scales or
            any(not np.isfinite(r) or r < 1 for r in r_values) or
            any(not np.isfinite(c) or not 0 <= c < 1 for c in c_values) or
            any(not np.isfinite(s) or s <= 0 for s in bandwidth_scales)):
        raise ValueError('Require finite r>=1, 0<=c<1 and positive bandwidth scales')
    n, p = x.shape
    irregular = layout is not None and (len(layout) != 1 or
        np.any(np.diff(layout[0]['coordinates']) != layout[0]['cadence']))
    if irregular and bandwidth is None:
        raise ValueError('Supply an explicit pilot lag for replicas or missing configurations')
    pilot = plugin_bartlett_bandwidth(x, max_fraction=max_fraction)[0] if bandwidth is None else bandwidth
    if isinstance(pilot, bool) or int(pilot) != pilot or not 1 <= pilot < n:
        raise ValueError('Pilot lag must be an integer between one and N-1')
    maximum = min(n-2, max(1, int(n*max_fraction)))
    lags = sorted({min(maximum, max(1, int(round(pilot*s)))) for s in bandwidth_scales})
    cache = {}
    def kernel(lag):
        if lag not in cache:
            f, correction = history_bartlett_factor(x, lag, layout)
            cache[lag] = (f.T @ f, correction)
        return cache[lag]
    base, _ = kernel(min(pilot, maximum))
    baseline = np.diag(base)
    sample_variance = np.var(x, axis=0, ddof=1)
    active = sample_variance > 0
    rows, variances = [], []
    for lag in lags:
        outer, correction = kernel(lag)
        for r in r_values:
            for c in c_values:
                inner_lag = lag if r == 1 or c == 0 else max(0, int(np.floor((lag+1)/r))-1)
                inner, _ = kernel(inner_lag)
                covariance = (outer-c*inner)/(1-c)
                variance = np.diag(covariance).copy()
                positive = bool(np.all(variance[active] > 0))
                minimum = None
                if positive and active.any():
                    sd = np.sqrt(variance[active])
                    corr = covariance[np.ix_(active, active)]/sd[:,None]/sd[None,:]
                    eigenvalues = np.linalg.eigvalsh((corr+corr.T)/2)
                    minimum = float(eigenvalues[0])
                    tolerance = 64*p*np.finfo(float).eps*max(1., float(abs(eigenvalues).max()))
                    psd = minimum >= -tolerance
                else:
                    psd = False
                ratio = np.sqrt(np.maximum(variance[active], 0)/baseline[active])
                effective = np.divide(sample_variance[active], variance[active],
                    out=np.full(active.sum(), np.nan), where=variance[active]>0)
                rows.append(dict(lag=lag, inner_lag=inner_lag, r=float(r), c=float(c),
                    block_length=lag+1, effective_r=(lag+1)/(inner_lag+1),
                    pilot_lag=int(pilot), n=n, observable_count=p,
                    bias_coefficient=(1-c*(lag+1)/(inner_lag+1))/(1-c),
                    iid_centering_correction=correction,
                    positive_variances=positive, covariance_psd=bool(psd),
                    minimum_correlation_eigenvalue=minimum,
                    se_ratio_min=float(ratio.min()) if ratio.size else None,
                    se_ratio_median=float(np.median(ratio)) if ratio.size else None,
                    se_ratio_max=float(ratio.max()) if ratio.size else None,
                    effective_count_min=float(np.nanmin(effective)) if positive and effective.size else None,
                    effective_blocks=n/(lag+1), bandwidth_at_cap=lag==maximum,
                    status='finite-probe-estimate' if positive and psd else 'invalid-covariance'))
                variances.append(variance)
    return rows, np.asarray(variances), dict(pilot_lag=int(pilot), lags=lags,
        independent_history_count=1, history_count=n, finite_sample_correction=True,
        mean=x.mean(0).tolist(), iid_mean_variance=(sample_variance/n).tolist(),
        note='Probe covariance and marginal stability require subsequent full-vector and final-observable checks.')


def scan_prepared_histories(bf, output, *, times=(3.,4.5,6.), **options):
    """Scan the measured normalized g² and beta histories already in bf.data."""
    import pandas as pd
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    all_rows = []
    ensembles = [(b,v,m,flows) for b,volumes in bf.data.items()
                 for v,masses in volumes.items() for m,flows in masses.items()]
    for number, (bare,volume,mass,flows) in enumerate(ensembles, 1):
        arrays, labels, layouts = [], [], []
        for flow, channels in sorted(flows.items()):
            name=f'{bare}_{volume}_{mass}_{flow}.bin'
            layouts.append(bf._history_layouts.get(name))
            channels = normalized_histories(bf,channels,bare=bare,volume=volume,mass=mass,flow=flow)
            for quantity in sorted(k for k in channels if k.startswith(('g2_', 'beta_'))):
                grid = np.array([float(t) for t in channels[quantity]])
                keys = list(channels[quantity])
                for t in times:
                    index = int(np.argmin(abs(grid-t)))
                    if not np.isclose(grid[index], t, atol=1e-8, rtol=0):
                        raise ValueError(f'Measured flow time {t} missing in {name}')
                    arrays.append(np.asarray(channels[quantity][keys[index]], float))
                    labels.append(f'{flow}/{quantity}/t={grid[index]:g}')
        if any(layout != layouts[0] for layout in layouts):
            raise ValueError('Flow channels have different history identities')
        rows, variances, metadata = scan_history(np.column_stack(arrays), layout=layouts[0], **options)
        tag=f'{bare}_{volume}_{mass}'
        for row in rows:
            row.update(coupling=bare, volume=volume, mass=mass)
        np.savez_compressed(root/f'{tag}.npz', variances=variances, labels=np.array(labels))
        metadata.update(labels=labels, options=options, times=list(times),
            history_audits={name:a for name,a in bf.history_audits.items() if name.startswith(tag+'_')})
        (root/f'{tag}.json').write_text(json.dumps(metadata, indent=2)+'\n')
        pd.DataFrame(rows).to_csv(root/f'{tag}.csv', index=False)
        all_rows.extend(rows)
        print(f'[LUGSAIL SCAN] {number}/{len(ensembles)} {tag}', flush=True)
    result=pd.DataFrame(all_rows)
    result.to_csv(root/'lugsail_scan.csv', index=False)
    return result
