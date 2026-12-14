from pathlib import Path
import json
from types import SimpleNamespace
import gvar as gv
import numpy as np
from betafn.run_records import RunRecorder


def test_records_are_immutable_complete_and_blind_safe(tmp_path):
    notebook=tmp_path/'analysis.ipynb';notebook.write_text(json.dumps(dict(cells=[])))
    ns=dict(RECORD_NOTEBOOK_RUNS=True,RUN_RECORD_ROOT=tmp_path/'records',DATA_DIR=tmp_path,
            COMPACTIFIED_OPTIONS=dict(degrees=(7,),prior_mode='none'),
            SHARED_LAMBDA_BLIND_ID='public-id',SECRET_BLIND_FACTOR=1.1234,
            UNRELATED_OBJECT=SimpleNamespace(secret_blind_factor=1.1234))
    recorder=RunRecorder(notebook)
    recorder.begin(ns,'analysis-control-panel','x=1');recorder.end(ns,'analysis-control-panel','x=1')
    first=recorder.root
    r=json.loads((first/'run.json').read_text())
    assert r['options']['COMPACTIFIED_OPTIONS']['degrees']==[7]
    assert r['options']['SHARED_LAMBDA_BLIND_ID']=='public-id'
    assert 'SECRET_BLIND_FACTOR' not in r['options'] and 'UNRELATED_OBJECT' not in r['options']
    ns['bf']=SimpleNamespace(avg_data={'x':np.array([gv.gvar(1.,.1),gv.gvar(2.,.2)],dtype=object), 'fit':gv.BufferDict(a=gv.gvar(0.,.1))},covariance_estimator_diagnostics={'ensemble':{'bandwidth':32,'effective_count':100}})
    recorder.begin(ns,'926de912','process()');recorder.end(ns,'926de912','process()')
    snapshot=json.loads((first/'run.json').read_text())['stages']['926de912']['path']
    saved=Path(snapshot).read_bytes()
    recorder.begin(ns,'926de912','process()');recorder.end(ns,'926de912','process()')
    assert Path(snapshot).read_bytes()==saved
    assert recorder.identify('# ANALYSIS CONTROL PANEL — unsaved edited choices\nDEGREES=(8,)')=='analysis-control-panel'
    ns['COMPACTIFIED_OPTIONS']['degrees']=(8,)
    recorder.begin(ns,'analysis-control-panel','x=2');recorder.end(ns,'analysis-control-panel','x=2')
    assert recorder.root!=first and recorder.run['parent_run']==str(first/'run.json')
    recorder.begin(ns,'failed','raise ValueError()');recorder.end(ns,'failed','raise ValueError()',error=ValueError('test'))
    assert json.loads((recorder.root/'run.json').read_text())['status']=='failed'


def test_validation_never_creates_run_records(tmp_path):
    ns=dict(RECORD_NOTEBOOK_RUNS=True,RUN_RECORD_ROOT=tmp_path/'records',_VALIDATE_ONLY=True)
    r=RunRecorder(tmp_path/'missing.ipynb')
    r.begin(ns,'test','pass');r.end(ns,'test','pass')
    assert not (tmp_path/'records').exists()
