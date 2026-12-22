"""Paired block-bootstrap refits through blinded Lambda for an explicit configuration.

Each task runs one replica with fixed or re-estimated ensemble covariance.
Use --collect only after every declared pair completes. Physical-scale input
resampling must be supplied separately for a complete alpha_s study.
"""
import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import numpy as np
import time


def source_identity():
    """Reject accidental mixing of results from different analysis implementations."""
    root=Path(__file__).parent
    digest=hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        if any(part.startswith('.') for part in path.relative_to(root).parts):continue
        digest.update(str(path.relative_to(root)).encode());digest.update(path.read_bytes())
    return digest.hexdigest()


def task_identity(spec,index):
    return (spec['block_lengths'][index//(2*spec['replicas'])],
            (index//2)%spec['replicas'],('fixed','reestimated')[index%2])


def export_study(path, config, *, compactified_options, windows, flow, operators,
                 couplings, replicas=100, block_lengths=(16,32), seed=182026,
                 reference_g2=8*np.pi**2/5, tolerance=1e-8, blind_identity=None):
    """Capture notebook scientific choices without starting any refit."""
    preparation={f.name:getattr(config,f.name) for f in fields(config)
                 if f.name not in ('interpolation','history_resampling')}
    options=dict(compactified_options)
    # Every replica must be fitted from its own observations.
    options.update(checkpoint_path=None,load_checkpoint=False,save_checkpoint=False)
    payload=dict(schema='betafn.paired-covariance-study.v1',preparation=preparation,
        compactified=options,windows=windows,flow=flow,operators=operators,couplings=couplings,
        replicas=replicas,block_lengths=block_lengths,seed=seed,reference_g2=reference_g2,
        tolerance=tolerance,blind_identity=blind_identity,endpoint='dimensionless Lambda',
        resampled_sources='Nf=4 configuration histories, including finite-mass chiral inputs',
        source_sha256=source_identity())
    validate_study(payload)
    destination=Path(path)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(payload,indent=2,default=str)+'\n')
    return destination


def validate_study(spec):
    if spec.get('schema')!='betafn.paired-covariance-study.v1':
        raise ValueError('Unknown covariance-study schema')
    if not isinstance(spec['replicas'],int) or spec['replicas']<3:
        raise ValueError('Declare at least three replicas')
    lengths=spec['block_lengths']
    if not lengths or len(set(lengths))!=len(lengths) or any(type(x)!=int or x<1 for x in lengths):
        raise ValueError('Declare distinct positive integer block lengths')
    if spec['preparation']['covariance_estimator'] not in ('bartlett-factor','bartlett','lugsail'):
        raise ValueError('Covariance study requires a supported spectral estimator')
    return len(lengths)*spec['replicas']*2


def collect(spec,root,digest):
    from .processing.resampling import paired_variance_decomposition
    expected=validate_study(spec)
    missing=[i for i in range(expected) if not (root/f'task_{i:05d}.json').is_file()]
    if missing:
        raise RuntimeError(f'{len(missing)} missing/failed tasks; first IDs {missing[:12]}')
    records=[json.loads((root/f'task_{i:05d}.json').read_text()) for i in range(expected)]
    keys=records[0]['quantities']
    for index,row in enumerate(records):
        if row['configuration_sha256']!=digest or row['quantities']!=keys or row['blind_identity']!=records[0]['blind_identity']:
            raise ValueError('Replica settings, output order or blind identity differ')
        if row.get('task')!=index or (row['block_length'],row['replica'],row['mode'])!=task_identity(spec,index):
            raise ValueError('Replica task identity differs from declared array index')
        if row.get('source_sha256')!=spec.get('source_sha256'):
            raise ValueError('Replica code versions differ')
    report={}
    for length in spec['block_lengths']:
        pairs=[r for r in records if r['block_length']==length]
        fixed=sorted((r for r in pairs if r['mode']=='fixed'),key=lambda r:r['replica'])
        estimated=sorted((r for r in pairs if r['mode']=='reestimated'),key=lambda r:r['replica'])
        for a,b in zip(fixed,estimated):
            if a['history_indices']!=b['history_indices']:
                raise ValueError('Fixed and reestimated tasks used different resampled histories')
        report[str(length)]=paired_variance_decomposition([r['values'] for r in fixed],[r['values'] for r in estimated])
        report[str(length)]['minimum_blocks']=min(r['minimum_blocks'] for r in pairs)
    summary=dict(configuration_sha256=digest,quantities=keys,by_block_length=report,
        blinded=True,blind_identity=records[0]['blind_identity'],
        scope=spec['resampled_sources'],
        interpretation='Bootstrap covariance replaces the corresponding analytic MC covariance. Priors, physical data and model systematics require their separately propagated joint contributions.')
    (root/'paired_covariance_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('All replica pairs verified. Saved paired_covariance_summary.json',flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--task',type=int)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--collect',action='store_true')
    parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args(argv)
    from .batch_resources import resolve_workers, require_batch_threads
    resolve_workers(args.workers);require_batch_threads()
    spec=json.loads(args.config.read_text());count=validate_study(spec)
    # Data path is a relocation, scientific choices retain the same portable hash.
    digest=hashlib.sha256(args.config.read_bytes()).hexdigest()
    if args.validate_only:
        print(f'{count} tasks: {spec["replicas"]} paired replicas for {spec["block_lengths"]}. No refits started.')
        return
    root=args.output;root.mkdir(parents=True,exist_ok=True)
    if args.collect:
        collect(spec,root,digest);return
    if spec.get('source_sha256')!=source_identity():
        raise ValueError('Analysis code changed since export; export a new study, keeping old results separate')
    if args.task is None or not 0<=args.task<count:
        raise ValueError('Supply a task index within the declared study')
    length,replica,mode=task_identity(spec,args.task)
    destination=root/f'task_{args.task:05d}.json'
    # A lock prevents concurrent retries from writing the same replica.
    import fcntl
    with (root/f'task_{args.task:05d}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if destination.exists():
            record=json.loads(destination.read_text())
            if record['configuration_sha256']!=digest:
                raise ValueError('Existing task belongs to different settings')
            print('Compatible task already complete');return
        started=time.monotonic();stage_times={}
        def timed(name,call):
            begin=time.monotonic();print(f'[START] {name}',flush=True)
            value=call();stage_times[name]=time.monotonic()-begin
            print(f'[DONE] {name}: {stage_times[name]:.1f}s',flush=True)
            return value
        from . import BetaFunction,AnalysisConfig,InterpolationSpec
        from .toolkit_support import load_analysis_engine
        from .toolkit_analysis import make_joint_configuration,run_joint_analysis,toolkit_lambda_results
        from .blinding import open_shared_lambda_blind
        import gvar as gv
        gf=load_analysis_engine()
        preparation=dict(spec['preparation'])
        if args.data_dir:preparation['data_path']=str(args.data_dir)
        preparation['history_resampling']=dict(mode=mode,replica=replica,seed=spec['seed'],block_length=length)
        config=AnalysisConfig(interpolation=InterpolationSpec(lambda x,p:x,{}),**preparation)
        bf=BetaFunction(nf=4)
        timed('processing',lambda:bf.run_processing(config))
        timed('chiral',lambda:bf.run_chiral(config))
        timed('infinite_volume',lambda:bf.run_infinite_volume(config))
        options=dict(spec['compactified']);options['workers']=args.workers
        joint=make_joint_configuration(gf,windows=spec['windows'],flow=spec['flow'],operators=spec['operators'],**options)
        fitted=timed('joint_fit',lambda:run_joint_analysis(bf,gf,joint,flow=spec['flow'],operators=spec['operators'],couplings=spec['couplings']))
        blind=open_shared_lambda_blind(expected_identity=spec['blind_identity'])
        _,results=timed('lambda',lambda:toolkit_lambda_results(fitted,reference_g2=spec['reference_g2'],tolerance=spec['tolerance'],blind=blind))
        quantities=[];values=[]
        for operator,result in sorted(results.items()):
            for scheme in ('GF','MSbar'):
                value=result.value(scheme)
                quantities.append(f'{operator}/{scheme}');values.append(float(gv.mean(value.value)))
        record=dict(configuration_sha256=digest,task=args.task,replica=replica,mode=mode,block_length=length,
            quantities=quantities,values=values,blinded=True,blind_identity=blind.identity,
            history_indices={'/'.join(k):v['indices_sha256'] for k,v in bf.resampling_evidence.items()},
            minimum_blocks=min(v['minimum_resampled_blocks'] for v in bf.resampling_evidence.values()),
            scope=spec['resampled_sources'],source_sha256=spec['source_sha256'],
            stage_seconds=stage_times,total_seconds=time.monotonic()-started,
            covariance_diagnostics={str(k):v for k,v in bf.covariance_estimator_diagnostics.items()})
        temporary=destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(record,indent=2,default=str)+'\n');temporary.replace(destination)
        print(f'Completed paired study task {args.task}',flush=True)


if __name__=='__main__':
    main()
