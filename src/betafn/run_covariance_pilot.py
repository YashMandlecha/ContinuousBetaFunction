"""Bounded real-history pilot; diagnostic linear responses, NOT final Lambda fits.

Streams ensembles in isolated workers, reselects covariance bandwidth for each
paired resample, and preserves channel/time alignment. No notebook execution.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
import pandas as pd
from .processing.resampling import block_indices, paired_variance_decomposition
from .processing.bartlett import bartlett_spectral_covariance
from .processing.bartlett import plugin_bartlett_bandwidth
from .processing.robust import history_bartlett_factor
from types import SimpleNamespace


def probe_covariance(x,r,c,layout):
    if r=='robust':
        # Production 'bartlett-factor' with Lugsail-marginal variances and the
        # fixed-b covariance-uncertainty fold (the final-analysis setting).
        import gvar as gv
        from .processing.robust import factor_average
        values,diag=factor_average({f'{i:04d}':x[:,i] for i in range(x.shape[1])},layout=layout,
            marginal_lugsail=(2.,.5),covariance_uncertainty='fixed-b')
        ordered=[values[f'{i:04d}'] for i in range(x.shape[1])]
        return x.mean(0),gv.evalcov(ordered),SimpleNamespace(psd_adjusted=False,
            psd_relative_frobenius_change=0.,bandwidth=diag.bandwidth,kappa=diag.covariance_kappa)
    if r==1 and c==0:
        lag=plugin_bartlett_bandwidth(x,max_fraction=.25)[0]
        factor,_=history_bartlett_factor(x,lag,layout)
        return x.mean(0),factor.T@factor,SimpleNamespace(
            psd_adjusted=False,psd_relative_frobenius_change=0.,bandwidth=lag)
    return bartlett_spectral_covariance(x,bandwidth_method='plugin',
        lugsail_r=r,lugsail_c=c,layout=layout)


def linear_response(mean,covariance,times):
    # Probe the response to estimated diagonal working weights while propagating
    # the full covariance (sandwich). These are diagnostic time regressions only.
    design=np.column_stack((np.ones(len(times)),np.asarray(times)-np.mean(times)))
    blocks=[]
    for start in range(0,len(mean),len(times)):
        positions=np.arange(start,start+len(times))
        variance=np.diag(covariance)[positions]
        if np.any(variance<=0):raise ValueError('Nonpositive probe variance')
        weighted=design.T/variance
        response=np.linalg.solve(weighted@design,weighted)
        full=np.zeros((2,len(mean)));full[:,positions]=response;blocks.append(full)
    response=np.vstack(blocks)
    return response@mean,response@covariance@response.T


def pilot_ensemble(task):
    from .setup import SetupBetaFunction
    from .base.catalog import EnsembleKey
    from .processing.lugsail_scan import normalized_histories
    started=time.monotonic()
    record,settings=task
    key=EnsembleKey(**record); tag='_'.join(record.values())
    bf=SetupBetaFunction(nf=4); times=settings['times']
    bf._configure_processing(settings['correction'],{'s':{'p':5/3,'s':-2/3}},
                            min(times)-.1,max(times)+.1,float('-inf'),float('inf'))
    raw=bf._load_ensemble_raw_data(key,[settings['flow']],bf._build_process_hooks(),settings['data_dir'])
    rearranged=bf._precombine_rearranged(bf._rearrange(raw))
    measured=bf._build_unaveraged_output([settings['flow']],raw,rearranged)
    normalized=normalized_histories(
        bf,measured[settings['flow']],bare=key.coupling,volume=key.volume,mass=key.mass,flow=settings['flow'])
    arrays=[];labels=[]
    for quantity in sorted(normalized):
        grid=np.asarray(list(normalized[quantity]),float);keys=list(normalized[quantity])
        for t in times:
            i=int(np.argmin(abs(grid-t)))
            if not np.isclose(grid[i],t,atol=1e-8,rtol=0):raise ValueError('Requested time not measured')
            arrays.append(normalized[quantity][keys[i]]);labels.append(f'{quantity}/t={t:g}')
    x=np.column_stack(arrays)
    del raw,rearranged,measured,normalized,arrays
    layout=bf._history_layouts.get(f'{tag}_{settings["flow"]}.bin')
    seed=int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8],'little')
    results={}; means=x.mean(0)
    for name,r,c in (('bartlett',1.,0.),('robust_lugsail_marginal_fixed_b','robust',None),
                     ('lugsail_r2_c0p5',2.,.5),('lugsail_r3_c0p5',3.,.5)):
        try:
            _,base,diag=probe_covariance(x,r,c,layout)
        except ValueError as error:
            results[name]={'status':'original covariance failed','reason':str(error)};continue
        _,analytic=linear_response(means,base,times)
        cases={}
        for length in settings['block_lengths']:
            fixed=[];estimated=[];variances=[];failures=[];repaired=0;lags=[];repairs=[]
            for b in range(settings['replicas']):
                rng=np.random.default_rng(np.random.SeedSequence([settings['seed'],seed,length,b]))
                try:
                    indices,blocks=block_indices(len(x),length,rng,layout)
                    sample=x[indices];mean=sample.mean(0)
                    _,cov,diagnostic=probe_covariance(sample,r,c,layout)
                    a,_=linear_response(mean,base,times);v,_=linear_response(mean,cov,times)
                    fixed.append(a);estimated.append(v);variances.append(np.diag(cov))
                    repaired+=int(diagnostic.psd_adjusted);lags.append(diagnostic.bandwidth)
                    repairs.append(diagnostic.psd_relative_frobenius_change)
                except (ValueError,np.linalg.LinAlgError) as error:
                    failures.append({'replica':b,'reason':str(error)})
            case=dict(requested_replicas=settings['replicas'],successful_replicas=len(fixed),failures=failures,
                      repaired_replicas=repaired,original_psd_repaired=diag.psd_adjusted,minimum_blocks=len(x)/length,
                      maximum_psd_relative_change=max(repairs,default=0.))
            # Never report a selected subset of successful fits as a complete bootstrap.
            if not failures:
                case.update(paired_variance_decomposition(fixed,estimated))
                sd=np.sqrt(np.diag(case['total_statistical_covariance']))
                case['bootstrap_to_conditional_se_ratio']=(sd/np.sqrt(np.diag(analytic))).tolist()
                case['point_se_ratio_quantiles']=np.quantile(np.sqrt(np.asarray(variances)/np.diag(base)),[.05,.5,.95],axis=0).tolist()
                case['lag_range']=[min(lags),max(lags)]
            cases[str(length)]=case
        results[name]=cases
    result=dict(ensemble=record,n=len(x),labels=labels,settings=settings,results=results,
        elapsed_seconds=time.monotonic()-started,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if __import__('sys').platform=='darwin' else 1024),
        scope='Real-history covariance and diagnostic time-regression pilot; not a Lambda uncertainty estimate',
        history_assumptions='Stored order and stationarity conditional unless an audited layout is supplied')
    destination=Path(settings['output'])/f'{tag}.json'
    tmp=destination.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(destination)
    return {'ensemble':tag,'seconds':result['elapsed_seconds'],'peak_rss_bytes':result['peak_rss_bytes']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--replicas',type=int,default=64)
    # Pilot (18 Dec 2026): L=8 is shorter than the slowest modes (bootstrap SE
    # ratios 0.6--0.95); 16 and 32 bracket the plateau on long histories.
    parser.add_argument('--block-lengths',nargs='+',type=int,default=[16,32])
    parser.add_argument('--times',nargs='+',type=float,default=[3.,4.5,6.])
    parser.add_argument('--flow',default='wilson')
    parser.add_argument('--correction',default='tln',choices=['tln','finite-volume','none'])
    parser.add_argument('--seed',type=int,default=182026)
    args=parser.parse_args()
    if not 1<=args.workers<=max(1,(os.cpu_count() or 1)-2):raise ValueError('Reserve at least two local CPUs')
    if args.replicas<3:raise ValueError('At least three replicas required')
    args.output.mkdir(parents=True,exist_ok=True)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    inventory=pd.read_csv(args.inventory)[['coupling','volume','mass']].drop_duplicates()
    tasks=[(r,settings) for r in inventory.to_dict('records')]
    started=time.monotonic();completed=[]
    # spawn isolates GVar state and avoids inheriting a notebook's memory.
    import multiprocessing
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending=[pool.submit(pilot_ensemble,t) for t in tasks]
        for future in as_completed(pending):
            row=future.result();completed.append(row)
            print(f'[PILOT {len(completed)}/{len(tasks)}] {row}',flush=True)
    (args.output/'PILOT_COMPLETE.json').write_text(json.dumps(dict(ensembles=completed,settings=settings,
        elapsed_seconds=time.monotonic()-started),indent=2)+'\n')


if __name__=='__main__':main()
