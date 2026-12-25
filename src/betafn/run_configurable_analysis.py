"""Batch execution of the maintained notebook, without a second copied pipeline.

python -m betafn.run_configurable_analysis --validate-only
python -m betafn.run_configurable_analysis --config choices.json --data-dir DATA --output-dir OUTPUT

JSON keys are notebook control names; unknown keys are rejected. Validation
compiles every code cell and runs configuration/candidate checks, never data
processing, scale extraction or fitting. Full runs use the notebook cell order.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import time
from .batch_resources import resolve_workers, apply_worker_budget, require_batch_threads

NOTEBOOK = Path(__file__).with_name('nf4_notebook.ipynb')
CONTROL_IDS = ('3926651e', 'preparation-controls', 'analysis-control-panel', 'c1e4668c')
EXTRA_OPTIONS = {
    'DATA_DIR', 'HYBRID_OUTPUT_ROOT', 'SINGLE_OUTPUT_ROOT', 'COMPACTIFIED_OUTPUT_ROOT', 'CORRECTION', 'VOLUMES',
    'RUN_LAMBDA_SYSTEMATICS',
    'HYBRID_WEAK_ORDERS_BY_FAMILY', 'HYBRID_PADE_ORDERS', 'HYBRID_EXPLICIT_MODELS',
    'HYBRID_PRIOR_WIDTHS', 'HYBRID_MAX_WORKERS', 'HYBRID_CONTINUUM_WORKERS',
    'HYBRID_UV_MATCH_WINDOW', 'HYBRID_UV_CORRECTION_POWERS',
    'HYBRID_LAMBDA_INTEGRATION_POINTS', 'HYBRID_LAMBDA_QUADRATURE_TOLERANCE',
    'HYBRID_LAMBDA_SHOW_MSBAR',
    'RUN_ALL_VOLUME_STATISTICS',  # diagnostic-only figure; studies may skip its extra processing
}
PATH_OPTIONS = {'DATA_DIR', 'PREPARATION_OUTPUT_ROOT', 'RUN_RECORD_ROOT', 'CHIRAL_SCALE_CACHE_ROOT', 'HYBRID_OUTPUT_ROOT', 'SINGLE_OUTPUT_ROOT', 'COMPACTIFIED_OUTPUT_ROOT', 'TOOLKIT_ROOT', 'EXISTING_QCD_SITE',
                'RUNDEC_MODULE_DIR', 'QCDEVOL_PACKAGE_DIR', 'PHYSICAL_ARCHIVE',
                'PHYSICAL_FLOW_PROJECTION_NPZ', 'PHYSICAL_FLOW_PROJECTION_JSON',
                'ENERGY_COEFFICIENT_COEFFICIENT_FILE'}


def cell_tree(cell):
    source = ''.join(cell['source'])
    # Only the three known interactive setup magics are omitted in batch mode.
    lines = source.splitlines()
    for i, line in enumerate(lines):
        if line.strip() in ('%load_ext autoreload', '%autoreload 2', '%matplotlib inline'):
            lines[i] = ''
    return ast.parse('\n'.join(lines), filename=f"notebook:{cell['id']}")


def compile_cells(notebook, overrides):
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    allowed = set(EXTRA_OPTIONS)
    for control in (c for c in cells if c['id'] in CONTROL_IDS):
        for node in cell_tree(control).body:
            if isinstance(node, ast.Assign):
                allowed.update(n.id for target in node.targets for n in ast.walk(target) if isinstance(n, ast.Name))
    unknown = set(overrides)-allowed
    if unknown:
        raise ValueError(f'Unknown notebook options: {sorted(unknown)}')
    prepared = []
    for cell in cells:
        tree = cell_tree(cell)
        if cell['id'] in CONTROL_IDS or any(name in overrides for name in EXTRA_OPTIONS):
            # Substitute top-level option assignments only; never rewrite function bodies.
            for node in tree.body:
                if isinstance(node, ast.Assign) and len(node.targets)==1:
                    target=node.targets[0]
                    if (isinstance(target, ast.Name) and target.id in overrides
                            and (cell['id'] in CONTROL_IDS or target.id in EXTRA_OPTIONS)):
                        replacement=ast.parse(f"_RUN_OVERRIDES[{target.id!r}]",mode='eval').body
                        if target.id in ('COMPACTIFIED_OPTIONS', 'ONE_LOOP_PROCESSING_OPTIONS', 'AUTOCORRELATION_OPTIONS'):
                            # A worker-only or checkpoint-only override must not
                            # reset the notebook's scientific model settings.
                            node.value=ast.Dict(keys=[None,None],values=[node.value,replacement])
                        else:
                            node.value=replacement
                    elif cell['id'] in CONTROL_IDS and isinstance(target, ast.Tuple):
                        if any(isinstance(t,ast.Name) and t.id in overrides for t in target.elts):
                            if not isinstance(node.value,ast.Tuple):
                                raise ValueError('Unsupported tuple option assignment')
                            for i,t in enumerate(target.elts):
                                if isinstance(t,ast.Name) and t.id in overrides:
                                    node.value.elts[i]=ast.parse(f"_RUN_OVERRIDES[{t.id!r}]",mode='eval').body
        prepared.append((cell['id'],compile(ast.fix_missing_locations(tree),f"notebook:{cell['id']}",'exec')))
    return prepared


def validate_candidates(namespace):
    if namespace['ANALYSIS_METHOD'] == 'native_single_fit':
        from . import BetaFunction
        from .single_fit import interpolation_spec
        spec = interpolation_spec(
            BetaFunction(nf=4), namespace['SINGLE_FIT_FAMILY'],
            namespace['SINGLE_FIT_ORDER'],
            fit4_prior_width=namespace['SINGLE_FIT4_PRIOR_WIDTH'],
        )
        if not spec.p0:
            raise ValueError('Single-fit interpolation has no coefficients')
        print(f"Validated one full-range {namespace['SINGLE_FIT_FAMILY']} "
              f"order {namespace['SINGLE_FIT_ORDER']} ansatz.", flush=True)
        return
    if namespace['ANALYSIS_METHOD'] != 'native_hybrid':
        return
    from . import default_hybrid_candidates, HybridInterpolationCandidate
    n=namespace
    candidates=(tuple(HybridInterpolationCandidate(**s) for s in n['HYBRID_EXPLICIT_MODELS'])
        if n['HYBRID_EXPLICIT_MODELS'] is not None else default_hybrid_candidates(
        weak_orders_by_family=n['HYBRID_WEAK_ORDERS_BY_FAMILY'], pade_orders=n['HYBRID_PADE_ORDERS'],
        match_fractions=n['HYBRID_MATCH_FRACTIONS'], match_bounds=n['HYBRID_MATCH_BOUNDS'],
        continuities=n['HYBRID_CONTINUITIES'], strong_form=n['HYBRID_STRONG_FORM']))
    if not candidates or len({c.name for c in candidates})!=len(candidates):
        raise ValueError('Empty or duplicated native candidate selection')
    if not n['NATIVE_BMA'] and len(candidates)!=1:
        raise ValueError('NATIVE_BMA=False requires exactly one candidate')
    print(f'Validated {len(candidates)} native candidates per operator/time.',flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,help='JSON notebook option overrides')
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--export-covariance-study',type=Path,
                        help='Export current compactified settings; validate only, never fit')
    parser.add_argument('--workers', type=int, help='Default workers per stage; SLURM allocation by default, 1 locally')
    parser.add_argument('--toolkit-root', type=Path)
    parser.add_argument('--notebook', type=Path, default=NOTEBOOK,
                        help='Pipeline notebook to execute (default: the maintained nf4_notebook.ipynb); '
                             'analysis_scripts use a frozen snapshot so the live notebook is never read mid-study')
    args=parser.parse_args(argv)
    notebook_path=args.notebook.expanduser().resolve()
    if args.export_covariance_study:
        args.validate_only=True
    overrides=json.loads(args.config.read_text()) if args.config else {}
    if not isinstance(overrides,dict):parser.error('JSON configuration must be an object')
    if args.data_dir:overrides['DATA_DIR']=args.data_dir
    if args.toolkit_root:overrides['TOOLKIT_ROOT']=args.toolkit_root
    if args.output_dir:
        overrides['HYBRID_OUTPUT_ROOT']=args.output_dir
        overrides['SINGLE_OUTPUT_ROOT']=args.output_dir
        overrides['COMPACTIFIED_OUTPUT_ROOT']=args.output_dir
    # A notebook may be saved with an interactive scan enabled. Batch execution
    # requires an explicit JSON opt-in for its additional nonlinear fit grid.
    overrides.setdefault('RUN_LAMBDA_SYSTEMATICS',False)
    # Slide exports are independent of the scientific diagnostics. Request
    # them explicitly in a batch config; all standard analysis plots remain.
    overrides.setdefault('RUN_PRESENTATION_PLOTS',False)
    for key in PATH_OPTIONS & overrides.keys():
        if overrides[key] is not None:
            overrides[key]=Path(overrides[key]).expanduser().resolve()
    def _as_tuple(value):
        return tuple(_as_tuple(v) for v in value) if isinstance(value,list) else value
    for _name in ('COMPACTIFIED_OPTIONS', 'AUTOCORRELATION_OPTIONS'):
        if isinstance(overrides.get(_name),dict):
            # JSON has no tuples; the notebook declares these options as tuples.
            overrides[_name]={k:_as_tuple(v) for k,v in overrides[_name].items()}
    if isinstance(overrides.get('PHYSICAL_CADENCES'),list):
        records=overrides['PHYSICAL_CADENCES']
        overrides['PHYSICAL_CADENCES']={(r['ensemble'],r['stream']):r['cadence'] for r in records}
        if len(overrides['PHYSICAL_CADENCES'])!=len(records):
            parser.error('Duplicated physical cadence records')
    workers, cpu_budget = resolve_workers(args.workers)
    require_batch_threads()
    for name in ('HYBRID_MAX_WORKERS', 'HYBRID_CONTINUUM_WORKERS', 'CHIRAL_SCALE_WORKERS'):
        overrides.setdefault(name, workers)
    overrides.setdefault('COMPACTIFIED_OPTIONS', {})
    overrides['COMPACTIFIED_OPTIONS'].setdefault('workers', workers)
    os.environ.setdefault('MPLBACKEND','Agg')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    payload=notebook_path.read_bytes()
    notebook=json.loads(payload)
    prepared=compile_cells(notebook,overrides)
    cell_sources={cell['id']:''.join(cell['source']) for cell in notebook['cells']
                  if cell['cell_type']=='code'}
    del notebook  # Large embedded figures are not part of batch execution.
    namespace={'__name__':'__main__','_RUN_OVERRIDES':overrides,'_VALIDATE_ONLY':args.validate_only,'_BATCH_MODE':True}
    from .run_records import RunRecorder
    recorder=RunRecorder(notebook_path)
    original_cwd=Path.cwd()
    started=time.monotonic()
    output_lock = None
    try:
        os.chdir(NOTEBOOK.parent)  # same working directory as the notebook, even for a snapshot
        for cell_id,code in prepared:
            if args.validate_only and cell_id not in CONTROL_IDS and not (
                    args.export_covariance_study and cell_id=='880a3a98'):
                continue
            print(f'[CELL START] {cell_id}',flush=True)
            source=cell_sources[cell_id]
            if not args.validate_only:recorder.begin(namespace,cell_id,source)
            try:
                exec(code,namespace)
            except BaseException as error:
                if not args.validate_only:recorder.end(namespace,cell_id,source,error=error)
                raise
            if not args.validate_only:recorder.end(namespace,cell_id,source)
            if cell_id==CONTROL_IDS[0]:
                plt.rcParams.update({'text.usetex':False,'font.serif':['DejaVu Serif']})
                plt.show=lambda *a,**kw:None
            if cell_id==CONTROL_IDS[-1]:
                apply_worker_budget(namespace, workers, cpu_budget)
                validate_candidates(namespace)
                if args.export_covariance_study:
                    if namespace['ANALYSIS_METHOD']!='compactified':
                        raise ValueError('Paired Lambda study currently supports the compactified route')
                    from .run_covariance_study import export_study
                    export_study(args.export_covariance_study,namespace['config'],
                        compactified_options=namespace['COMPACTIFIED_OPTIONS'],
                        windows=namespace['COMPACTIFIED_FLOW_WINDOWS'],flow=namespace['FLOW'],
                        operators=namespace['OBSERVABLES'],couplings=namespace['COUPLINGS'],
                        reference_g2=namespace['G2_T0'],
                        tolerance=namespace['COMPACTIFIED_LAMBDA_TOLERANCE'],
                        blind_identity=namespace['SHARED_LAMBDA_BLIND_ID'])
                    print(f'Exported paired covariance study: {args.export_covariance_study}',flush=True)
                if not Path(namespace['DATA_DIR']).is_dir():
                    raise FileNotFoundError(f"Dataset directory missing: {namespace['DATA_DIR']}")
                if not args.validate_only:
                    from .blinding import load_lambda_blinding_factor
                    load_lambda_blinding_factor()  # Verify accessibility; never log the secret.
                print(f'Resources: {cpu_budget} CPUs available; default stage workers={workers}; one node/task', flush=True)
                if not args.validate_only:
                    root=namespace['METHOD_OUTPUT_ROOT']
                    import fcntl
                    output_lock=(root/'.configurable_analysis.lock').open('a')
                    try:
                        fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        raise RuntimeError(f'Another analysis owns the output directory: {root}')
                    # Remove only our own stale completion marker before starting this run.
                    (root/'CONFIGURABLE_RUN_COMPLETE.json').unlink(missing_ok=True)
                    effective={key:value for key,value in namespace.items() if key.isupper()
                               and isinstance(value,(str,int,float,bool,tuple,list,dict,Path,type(None)))}
                    # Tuple-keyed cadence mappings need an explicit JSON representation.
                    for mapping in (effective,overrides):
                        if 'PHYSICAL_CADENCES' in mapping:
                            mapping['PHYSICAL_CADENCES']=[dict(ensemble=k[0],stream=k[1],cadence=v)
                                                        for k,v in namespace['PHYSICAL_CADENCES'].items()]
                    (root/'configurable_run_options.json').write_text(json.dumps({
                        'notebook_sha256':hashlib.sha256(payload).hexdigest(),
                        'overrides':overrides,'effective_options':effective,
                        'analysis_method':namespace['ANALYSIS_METHOD'],
                        'resources':{'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
                                     'cpu_budget':cpu_budget, 'default_workers':workers,
                                     'native_interpolation_workers':namespace['HYBRID_MAX_WORKERS'],
                                     'native_continuum_workers':namespace['HYBRID_CONTINUUM_WORKERS'],
                                     'compactified_workers':namespace['COMPACTIFIED_OPTIONS']['workers'],
                                     'chiral_workers':namespace['CHIRAL_SCALE_WORKERS']},
                        'alpha_s_backend':namespace['ALPHA_S_BACKEND'],
                        'windows':namespace['WINDOWS']},default=str,indent=2)+'\n')
            print(f'[CELL DONE] {cell_id}',flush=True)
        if args.validate_only:
            print('All code cells compile; configuration validated. No data analysis executed.')
        else:
            marker=namespace['METHOD_OUTPUT_ROOT']/'CONFIGURABLE_RUN_COMPLETE.json'
            temporary=marker.with_suffix('.json.tmp')
            temporary.write_text(json.dumps({
                'notebook_sha256':hashlib.sha256(payload).hexdigest(),
                'elapsed_seconds':time.monotonic()-started,'alpha_s_backend':'RunDec',
                'physical_scale_mode':namespace['PHYSICAL_SCALE_MODE'],
                'provisional_physical_scale':namespace['RUN_PHYSICAL_SCALE'] and
                    namespace['PHYSICAL_SCALE_MODE']=='physical_proxy'},indent=2)+'\n')
            temporary.replace(marker)
    finally:
        if output_lock is not None:
            output_lock.close()
        os.chdir(original_cwd)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
