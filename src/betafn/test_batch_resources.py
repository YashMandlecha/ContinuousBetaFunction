import json
import pytest
from pathlib import Path
from betafn.batch_resources import resolve_workers, apply_worker_budget, require_batch_threads
from betafn.run_configurable_analysis import NOTEBOOK, compile_cells


def test_allocation_and_thread_guards():
    env={'SLURM_CPUS_PER_TASK':'12','SLURM_NTASKS':'1','SLURM_JOB_NUM_NODES':'1'}
    assert resolve_workers(None,env)==(12,12)
    assert resolve_workers(4,env)==(4,12)
    for change in ({'SLURM_NTASKS':'2'},{'SLURM_JOB_NUM_NODES':'2'}):
        with pytest.raises(ValueError): resolve_workers(None,dict(env,**change))
    with pytest.raises(ValueError): resolve_workers(13,env)
    with pytest.raises(ValueError): require_batch_threads({'SLURM_JOB_ID':'123'})


def test_worker_overrides_and_no_science_changes():
    namespace={'_RUN_OVERRIDES':{'HYBRID_MAX_WORKERS':3,'COMPACTIFIED_OPTIONS':{'workers':2}},
               'COMPACTIFIED_OPTIONS':{'degrees':(7,),'workers':1,'prior_mode':'fixed'},
               'ANALYSIS_METHOD':'native_hybrid'}
    apply_worker_budget(namespace,8,8)
    assert namespace['HYBRID_MAX_WORKERS']==3
    assert namespace['HYBRID_CONTINUUM_WORKERS']==8
    assert namespace['COMPACTIFIED_OPTIONS']=={'degrees':(7,),'workers':2,'prior_mode':'fixed'}
    namespace['_RUN_OVERRIDES']['HYBRID_MAX_WORKERS']=9
    with pytest.raises(ValueError):apply_worker_budget(namespace,8,8)


def test_partial_compactified_options_preserve_saved_models():
    notebook=json.loads(NOTEBOOK.read_text())
    baseline={'Path':Path,'REPO_ROOT':NOTEBOOK.parents[2],'_RUN_OVERRIDES':{}}
    exec(dict(compile_cells(notebook,{}))['analysis-control-panel'],baseline)
    prepared=dict(compile_cells(notebook,{'COMPACTIFIED_OPTIONS':{'workers':4}}))
    namespace={'Path':Path,'REPO_ROOT':NOTEBOOK.parents[2],
               '_RUN_OVERRIDES':{'COMPACTIFIED_OPTIONS':{'workers':4}}}
    exec(prepared['analysis-control-panel'],namespace)
    assert namespace['COMPACTIFIED_OPTIONS']['workers']==4
    expected=dict(baseline['COMPACTIFIED_OPTIONS'],workers=4)
    assert namespace['COMPACTIFIED_OPTIONS']==expected


def test_explicit_scan_override_applies_to_its_own_control_cell():
    notebook=dict(cells=[dict(cell_type='code',id='lambda-systematics-controls',
        source=['RUN_LAMBDA_SYSTEMATICS = True\nif RUN_LAMBDA_SYSTEMATICS:\n    raise RuntimeError("unexpected expensive scan")\n'])])
    prepared=compile_cells(notebook,{'RUN_LAMBDA_SYSTEMATICS':False})
    ns={'_RUN_OVERRIDES':{'RUN_LAMBDA_SYSTEMATICS':False}}
    exec(prepared[0][1],ns)
    assert ns['RUN_LAMBDA_SYSTEMATICS'] is False
