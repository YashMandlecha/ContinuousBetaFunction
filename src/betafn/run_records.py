"""Append-only notebook run ledger: options, stage outputs, failures and provenance.

Only declared public summaries are captured. Blind objects/factors, Lambda
integral means and private files are never inspected. Large preparation summaries
live in compressed numeric sidecars; JSON records identify every retained file.
"""
from pathlib import Path
from dataclasses import asdict,is_dataclass
from datetime import datetime,timezone
from enum import Enum
from collections.abc import Mapping
import hashlib
import importlib.metadata
import json
import os
import shutil
import platform
import tempfile
import time
import uuid
import numpy as np
import gvar as gv


def public(value):
    if isinstance(value,Path): return str(value.expanduser().resolve())
    if isinstance(value,Enum): return value.value
    if isinstance(value,np.generic): return public(value.item())
    if isinstance(value,float): return value if np.isfinite(value) else str(value)
    if isinstance(value,(str,int,bool,type(None))): return value
    if isinstance(value,dict): return {str(k):public(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [public(v) for v in value]
    if isinstance(value,np.ndarray): return public(value.tolist())
    # No arbitrary __dict__ traversal: it could include a persistent blind secret.
    return {'type':type(value).__name__,'not_serialized':True}


def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.json')
    with os.fdopen(fd,'w') as stream:json.dump(public(data),stream,indent=2,allow_nan=False);stream.write('\n')
    os.replace(tmp,path)


def _options(namespace):
    return {name:public(value) for name,value in namespace.items()
        if name.isupper() and not name.startswith('_')
        and isinstance(value,(str,int,float,bool,tuple,list,dict,Path,type(None)))
        and ('BLIND' not in name or name.endswith(('_ID','_FILE')))}


def _stat(path, *, content=False):
    p=Path(path);record=dict(path=str(p.resolve()),exists=p.is_file())
    if p.is_file():
        s=p.stat();record.update(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
        if content:record['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    return record


class RunRecorder:
    def __init__(self, notebook):
        self.notebook=Path(notebook).resolve();self.root=None;self.run=None
        self.seen=set();self.parent=None;self.pending=None
        self._cell_ids={}

    def start(self,namespace,*,reason):
        root=Path(namespace.get('RUN_RECORD_ROOT',self.notebook.parent/'notebook_run_records'))
        now=datetime.now(timezone.utc);identifier=now.strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:8]
        self.parent=str(self.root/'run.json') if self.root else None
        self.root=root/identifier;self.root.mkdir(parents=True,exist_ok=False)
        self.seen=set()
        versions={}
        for name in ('numpy','scipy','gvar','lsqfit','qcdevol'):
            try: versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:versions[name]='not installed'
        self.run=dict(schema='betafn.notebook-run',version=1,run_id=identifier,created_utc=now.isoformat(),
            reason=reason,parent_run=self.parent,status='in progress',notebook=_stat(self.notebook,content=True),
            python=platform.python_version(),platform=platform.platform(),versions=versions,
            options=_options(namespace),cells=[],stages={},
            blinding_policy='Only blinded Lambda/alpha values and public blind IDs. No secret contents or integral means.',
            limitations=['A run ledger is provenance, not an independent proof of correctness.',
                         'Raw data remain external. Inventory records sizes/mtimes; full multi-GB rehash is not repeated.',
                         'Preparation sidecars retain all marginal means/errors; joint covariance is reconstructed by the recorded pipeline, not from marginal summaries.'])
        # The betafn package itself (identical to the notebook folder for nf4_notebook.ipynb;
        # a frozen snapshot elsewhere must still record the code that actually ran).
        source_root=Path(__file__).resolve().parent
        self.run['implementation_sha256']={str(p.relative_to(source_root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source_root.glob('*.py'))}
        self.run['implementation_sha256'].update({str(p.relative_to(source_root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((source_root/'_analysis_engine').rglob('*.py'))})
        for directory in ('processing','base','stages'):
            self.run['implementation_sha256'].update({str(p.relative_to(source_root)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((source_root/directory).rglob('*.py'))})
        atomic(root/'latest.json',dict(run_id=identifier,record=str(self.root/'run.json')))

    def identify(self,source):
        # Edited control cells may be executed before Jupyter autosaves them.
        # Keep their stage identity so an unsaved new model starts a new run.
        first=source.lstrip().splitlines()[0] if source.strip() else ''
        if first.startswith('# ANALYSIS CONTROL PANEL'):return 'analysis-control-panel'
        if first.startswith(('# RUN RECORDING AND PHYSICAL-SCALE REUSE','# SHARED DATA PREPARATION')):
            return 'preparation-controls'
        # Existing notebook recorder instances survive a plotting/helper reload.
        if not hasattr(self,'_cell_ids'):self._cell_ids={}
        normalized=source.strip()
        if normalized in self._cell_ids:return self._cell_ids[normalized]
        try:
            n=json.loads(self.notebook.read_text())
            for c in n['cells']:
                if c.get('cell_type')=='code':
                    self._cell_ids.setdefault(''.join(c['source']).strip(),c.get('id'))
            if normalized in self._cell_ids:return self._cell_ids[normalized]
        except (OSError,ValueError):pass
        cell_id='interactive-'+hashlib.sha256(source.encode()).hexdigest()[:12]
        self._cell_ids[normalized]=cell_id
        return cell_id

    def begin(self,namespace,cell_id,source):
        if not namespace.get('RECORD_NOTEBOOK_RUNS',False) or namespace.get('_VALIDATE_ONLY'):return
        if self.run is None or cell_id=='preparation-controls' or (cell_id=='analysis-control-panel' and cell_id in self.seen):
            self.start(namespace,reason='new preparation' if cell_id=='preparation-controls' else 'analysis selection')
        self.pending=(cell_id,source,time.monotonic())
        self.run['active_cell']=cell_id;self.run['status']='in progress'
        atomic(self.root/'run.json',self.run)

    def end(self,namespace,cell_id,source,*,error=None):
        if not namespace.get('RECORD_NOTEBOOK_RUNS',False) or namespace.get('_VALIDATE_ONLY'):return
        if self.run is None:self.start(namespace,reason='attached to existing live notebook')
        if cell_id=='analysis-control-panel' and cell_id in self.seen:
            self.start(namespace,reason='analysis selection changed')
        started=self.pending[2] if self.pending and self.pending[:2]==(cell_id,source) else time.monotonic()
        self.pending=None
        serial=len(self.run['cells'])+1
        source_path=self.root/'cells'/f'{serial:04d}_{cell_id}.py';source_path.parent.mkdir(parents=True,exist_ok=True);source_path.write_text(source)
        entry=dict(cell_id=cell_id,executed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
                   source=_stat(source_path,content=True),status='failed' if error else 'completed')
        if error is not None:
            import traceback
            entry['exception_type']=type(error).__name__
            entry['traceback_locations']=[dict(file=f.filename,line=f.lineno,function=f.name)
                for f in traceback.extract_tb(error.__traceback__)]
        self.run['cells'].append(entry);self.run['options']=_options(namespace);self.run.pop('active_cell',None)
        self.run['status']='failed' if error else 'in progress'
        capture_started=time.monotonic()
        if not error:self.capture(namespace,cell_id)
        entry['recording_seconds']=time.monotonic()-capture_started
        if cell_id=='full-strong-rundec-cell' and not error:
            self.run['status']='final alpha stage completed; diagnostics may follow'
        self.seen.add(cell_id)
        atomic(self.root/'run.json',self.run)
        return self.root/'run.json'

    def capture(self,ns,cell_id):
        folder=self.root/'stages'/f"{len(self.run['cells']):04d}_{cell_id}";folder.mkdir(parents=True,exist_ok=True)
        data={}
        if cell_id=='preparation-controls':
            root=Path(ns['DATA_DIR'])
            # Inventory only; do not read or transfer any raw measurement files.
            if root.is_dir():
                atomic(folder/'raw_inventory.json',[_stat(p) for p in sorted(root.glob('*.bin'))])
        if cell_id in ('926de912','7997e199','hybrid-stage-3-iv-run') and ns.get('bf') is not None:
            bf=ns['bf'];label={'926de912':'processing','7997e199':'chiral','hybrid-stage-3-iv-run':'infinite_volume'}[cell_id]
            from .numeric_uncertainty import standard_deviations
            arrays={};pending_scalar=[]
            def pack(value,path):
                if isinstance(value,gv.GVar):
                    pending_scalar.append((path,value));return {'array':path,'fields':['mean','sd']}
                if isinstance(value,(Mapping,gv.BufferDict)):
                    return {str(k):pack(v,path+'/'+str(k)) for k,v in value.items()}
                if isinstance(value,(list,tuple,np.ndarray)):
                    a=np.asarray(value,dtype=object)
                    if a.size and all(isinstance(v,(gv.GVar,float,int,np.number)) for v in a.flat):
                        arrays[path+'/mean']=np.asarray(gv.mean(a),float)
                        arrays[path+'/sd']=standard_deviations([a.ravel()])[0].reshape(a.shape)
                        return {'mean_array':path+'/mean','sd_array':path+'/sd','shape':a.shape}
                    return [pack(v,path+'/'+str(i)) for i,v in enumerate(value)]
                return public(value)
            target=bf.iv_fits if label=='infinite_volume' else bf.avg_data
            data['values']=pack(target,label)
            if label=='infinite_volume':data['quality']=public(getattr(bf,'iv_qof',{}))
            if label=='processing':
                data['covariance_diagnostics']=public(getattr(bf,'covariance_estimator_diagnostics',{}))
                data['history_audits']=public(getattr(bf,'history_audits',{}))
                data['autocorrelation_calibration']=public(getattr(bf,'autocorrelation_calibration',None))
            if label=='chiral':
                data['fit_coefficients']=pack(getattr(bf,'ch_fits',{}),'chiral/fits')
                data['fit_quality']=pack(getattr(bf,'ch_qof',{}),'chiral/quality')
                chiral=getattr(bf,'chiral',None)
                for name in ('fits','qof','fit_params','p','fit_results'):
                    if hasattr(chiral,name):data[name]=pack(getattr(chiral,name),'chiral/'+name)
            # Bound derivative scratch while batching scalar fit dictionaries.
            for start in range(0,len(pending_scalar),256):
                chunk=pending_scalar[start:start+256]
                errors=standard_deviations([[v for _,v in chunk]])[0]
                for (key,value),sd in zip(chunk,errors):arrays[key]=np.array([float(gv.mean(value)),sd])
            np.savez_compressed(folder/f'{label}_values.npz',**arrays)
            data['numeric_sidecar']=_stat(folder/f'{label}_values.npz',content=True)
        if cell_id=='toolkit-run-cell' and ns.get('compactified_result') is not None:
            r=ns['compactified_result'];data['report']=r.report();data['curves']=[]
            for c in r.curves:
                curve=dict(region=c.region,flow=c.flow,operator=c.observable,weights=c.weights,members=[])
                for m in c.members:
                    curve['members'].append(dict(window=m.window,model_index=m.model_index,window_index=m.window_index,
                        domain=m.domain,bound_model=repr(m.bound),evidence=public(asdict(m.evidence)),
                        parameter_sampling_covariance=public(np.asarray(m.parameter_covariance)),
                        prior_covariance=None if m.prior_covariance is None else public(np.asarray(m.prior_covariance)),
                        prediction_within_covariance=public(np.asarray(m.prediction_covariance))))
                data['curves'].append(curve)
        if cell_id=='toolkit-lambda-computation' and ns.get('toolkit_lambda'):
            from .numeric_uncertainty import standard_deviations
            data['lambda']={}
            for op,r in ns['toolkit_lambda'].items():
                def moments(scheme):
                    if hasattr(r,'marginal_stats'):mean,sd=r.marginal_stats(scheme)
                    else:
                        value=r.value(scheme).value
                        mean=float(gv.mean(value));sd=float(standard_deviations([[value]])[0][0])
                    return dict(mean=mean,sd=sd)
                data['lambda'][op]=dict(blind_id=r.gradient_flow.blind_id,reference_coupling=r.reference_coupling,
                    tolerance=r.configuration.tolerance,integration_steps=r.integration_steps,
                    values={scheme:moments(scheme) for scheme in ('GF','MSbar')},
                    regional_covariance=np.asarray(r.regional_covariance).tolist())
        if cell_id=='toolkit-chiral-cell' and ns.get('chiral_result') is not None:
            source=ns.get('_chiral_exported_path')
            if (ns.get('_chiral_exported_result') is ns['chiral_result'] and source is not None
                    and Path(source).is_file() and hashlib.sha256(Path(source).read_bytes()).hexdigest()==ns.get('_chiral_exported_sha256')):
                shutil.copyfile(source,folder/'physical_scale.json')
                data['export_reused']=True
            else:
                ns['chiral_result'].save(folder/'physical_scale.json')
                data['export_reused']=False
            data['physical_scale']=_stat(folder/'physical_scale.json',content=True)
            data['source']=ns.get('CHIRAL_SCALE_RESULT_SOURCE','unknown')
            data['cache_record']=public(ns.get('chiral_cache_record'))
        if cell_id=='full-strong-rundec-cell' and ns.get('strong_result') is not None:
            import sys
            data['prediction']=ns['strong_result'].prediction.to_record()
            data['budget']=ns['strong_result'].budget.to_record()
            data['running_backend_files']=[_stat(sys.modules[name].__file__,content=True)
                for name in ('rundec','_rundec') if getattr(sys.modules.get(name),'__file__',None)]
        if cell_id=='final-statistical-results' and ns.get('FINAL_STATISTICAL_SUMMARY') is not None:
            data['final_uncertainties']=ns['FINAL_STATISTICAL_SUMMARY']
            start=datetime.fromisoformat(self.run['created_utc']).timestamp()
            artifacts=[]
            for key in ('METHOD_OUTPUT_ROOT','PRESENTATION_ROOT'):
                root=ns.get(key)
                if root is None or not Path(root).is_dir():continue
                for p in sorted(Path(root).rglob('*')):
                    if p.is_file() and p.stat().st_mtime>=start:
                        artifacts.append(_stat(p,content=p.suffix in ('.json','.npz') and p.stat().st_size<8*1024**2))
            atomic(folder/'generated_artifacts.json',artifacts)
            data['artifacts']=_stat(folder/'generated_artifacts.json',content=True)
        if data:
            version=sum(x['cell_id']==cell_id for x in self.run['cells'])
            path=folder/f'{cell_id}_{version:03d}.json';atomic(path,data)
            self.run['stages'][cell_id]=_stat(path,content=True)


def install_notebook_recorder(shell,notebook):
    """Install once; observe normal cell execution, including failed cells."""
    old=getattr(shell,'_betafn_run_recorder',None)
    if old is not None:
        shell.events.unregister('pre_run_cell',old[1]);shell.events.unregister('post_run_cell',old[2])
    recorder=RunRecorder(notebook)
    def before(info):
        ns=shell.user_ns;source=info.raw_cell
        recorder.begin(ns,recorder.identify(source),source)
    def after(result):
        ns=shell.user_ns;source=result.info.raw_cell
        error=result.error_before_exec or result.error_in_exec
        try:recorder.end(ns,recorder.identify(source),source,error=error)
        except Exception as exc:
            # A failed journal must be visible; never change a fitted result.
            ns['RUN_RECORDING_ERROR']=f'{type(exc).__name__}: {exc}'
            print('Run recording failed:',ns['RUN_RECORDING_ERROR'])
    shell.events.register('pre_run_cell',before);shell.events.register('post_run_cell',after)
    shell._betafn_run_recorder=(recorder,before,after)
    return recorder
