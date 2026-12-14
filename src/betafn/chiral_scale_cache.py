"""Exact-configuration, covariance-preserving chiral-scale cache (NPZ/JSON).

No pickle, no blind object and no numerical Lambda/integral means are stored.
The cache keeps linear responses to continuum, physical and mass inputs, plus
independent BAIC mixture noise. A new beta curve requires a new physical fit.
"""
from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import json
import os
import tempfile
import numpy as np
import gvar as gv


def _plain(x):
    from enum import Enum
    if isinstance(x, Enum): return x.value
    if isinstance(x, Path): return str(x.resolve())
    if isinstance(x, dict): return {str(k):_plain(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)): return [_plain(v) for v in x]
    if isinstance(x,np.generic): return x.item()
    return x


def _configuration(configuration):
    c=configuration
    return _plain(dict(model=asdict(c.model),scale_variations=c.scale_variations,
        shrinkage_sensitivity=c.shrinkage_sensitivity,region=c.region,flow=c.flow,
        observable=c.observable,beta_extension=c.beta_extension,weighting_covariance=c.weighting_covariance,
        convention=asdict(c.data.convention),coefficient_degree=None if c.coefficients is None else c.coefficients.degree,
        coefficient_sha256=None if c.coefficients is None else c.coefficients.sha256,
        projection=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (c.data.archive,c.data.metadata)]))


def require_fitted_configuration(result, selected):
    """Do not relabel an old fit after editing controls but skipping its fit cell."""
    from dataclasses import fields
    ignored={'workers','verbosity','maximum_covariance_points','checkpoint_path','load_checkpoint','save_checkpoint'}
    fitted=result.configuration
    mismatched=[f.name for f in fields(selected)
                if f.name not in ignored and getattr(selected,f.name)!=getattr(fitted,f.name)]
    if mismatched:
        raise RuntimeError('The fitted beta function does not match the active controls ('
            + ', '.join(mismatched)+'). Rerun the beta fit and dependent UV/Lambda stages; '
            'a cached physical scale cannot override a changed beta selection.')


def fingerprint(configuration, functions, partition=None):
    """All scientific settings/functions/data identity, not scheduling or plot limits."""
    from ._analysis_engine.fitting.source_covariance import source_covariance
    from ._analysis_engine.data.beta_archive import _encode_model
    curves=[]
    for c in functions.curves:
        curves.append(dict(key=c.key,domain=c.measured_domain,uv=c.ultraviolet,
            provenance=c.provenance,members=[dict(bound=_encode_model(m.bound),parameters=m.parameters,
            weight=m.weight,denominator=m.denominator) for m in c.members]))
    coordinates=functions.coordinates()
    payload=dict(schema=1,configuration=_configuration(configuration),nf=functions.nf,nc=functions.nc,
        curves=curves,validation=asdict(functions.validation),provenance=functions.provenance,
        mean=np.asarray(gv.mean(coordinates)).tolist(),covariance=source_covariance(coordinates).tolist())
    # Numeric source partition is part of the statistical contract as well as C_beta.
    if partition is not None:
        partition.check(functions)
        payload['source_partition']=dict(groups=[asdict(g) for g in partition.groups],
                                        covariances=partition.covariances.tolist())
    root=Path(__file__).parent
    files=[root/'chiral_scale_cache.py',root/'toolkit_chiral_bridge.py']
    files+=sorted((root/'_analysis_engine').rglob('*.py'))
    payload['implementation']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    encoded=json.dumps(_plain(payload),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest(),payload


def _factor(C):
    """Retain all covariance modes resolvable at machine precision; fail on non-PSD."""
    from .statistical_budget import _psd
    from scipy.linalg import eigh
    C=_psd(C,'Cache source covariance');sd=np.sqrt(np.maximum(np.diag(C),0.))
    live=sd>0
    if not np.any(live): return np.zeros((len(C),0))
    R=C[np.ix_(live,live)]/sd[live,None]/sd[None,live]
    e,V=eigh((R+R.T)/2)
    # Only negative floating-point roundoff is zeroed; every positive mode is retained.
    root=np.zeros((len(C),len(e)));root[live]=sd[live,None]*V*np.sqrt(np.maximum(e,0))[None,:]
    if not np.allclose(root@root.T,C,rtol=2e-8,atol=2e-10*max(np.max(abs(C)),1e-300)):
        raise ValueError('Cache factorization did not preserve the source covariance')
    return root


def save_chiral_cache(result, directory, *, partition=None):
    from ._analysis_engine.strong_coupling.graph import _Linear,_sparse,_archive_basis
    from ._analysis_engine.fitting.source_covariance import source_covariance
    from .statistical_budget import _close
    functions=result.continuum
    key,contract=fingerprint(result.configuration,functions,partition)
    root=Path(directory)/key;root.mkdir(parents=True,exist_ok=True)
    outputs=[];averages=[]
    def put(value): outputs.append(value); return len(outputs)-1
    def pack_average(a):
        record=a.to_record();record['live_t0']=put(a.t0_fm2);averages.append(record['live_t0'])
        for record_m,m in zip(record['members'],a.members):
            record_m['live_t0']=put(m.t0_fm2)
            record_m['live_parameters']=[put(v) for v in m.parameters]
        return record
    central=pack_average(result.central)
    variations=[dict(xi=xi,result=pack_average(a)) for xi,a in result.scale_variations]
    shrinkages=[dict(shrinkage=x,result=pack_average(a)) for x,a in result.shrinkage_scenarios]
    physical=result.physical;masses=result.masses
    groups=(functions.coordinates(),(*physical.spacings_fm,*(x for r in physical.couplings for x in r)),tuple(masses.values))
    if len({id(v.cov) for v in (*outputs,*(v for g in groups for v in g)) if isinstance(v,gv.GVar)})!=1:
        raise ValueError('Checkpoint quantities must share the original GVar source store')
    # Work on sparse derivative maps, not outputs x the entire processing store.
    # The latter can allocate gigabytes after a large native data preparation.
    from scipy import sparse
    from ._analysis_engine.strong_coupling.graph import _sparse
    responses=[];covariances=[];covered=[]
    residuals=list(outputs)
    for g in groups:
        indices=np.unique(np.concatenate([_sparse(v)[0] for v in g]))
        covered.extend(indices)
        rows=[];cols=[];data=[]
        for i,v in enumerate(g):
            ix,d=_sparse(v);rows.extend([i]*len(ix));cols.extend(np.searchsorted(indices,ix));data.extend(d)
        D=sparse.csr_matrix((data,(rows,cols)),shape=(len(g),len(indices)))
        norm=np.sqrt(np.asarray(D.multiply(D).sum(axis=1)).ravel());norm=np.where(norm>0,norm,1.)
        B=sparse.diags(1/norm)@D
        gram=(B@B.T).toarray()
        inverse=np.linalg.pinv(gram,rcond=1e-13,hermitian=True)
        response=np.empty((len(outputs),len(g)))
        for i,v in enumerate(outputs):
            ix,d=_sparse(v);where=np.searchsorted(indices,ix)
            ok=where<len(indices)
            ok[ok] &= indices[where[ok]]==ix[ok]
            row=sparse.csr_matrix((d[ok],(np.zeros(np.count_nonzero(ok),int),where[ok])),shape=(1,len(indices)))
            response[i]=np.asarray((row@B.T).toarray())[0]@inverse/norm
        centered=np.asarray(g,dtype=object)-gv.mean(g)
        for i in range(len(outputs)):residuals[i]=residuals[i]-response[i]@centered
        responses.append(response);covariances.append(source_covariance(g))
    if len(np.unique(covered))!=len(covered):raise ValueError('Cache input groups overlap')
    for i,residual in enumerate(residuals):
        if i not in averages and float(gv.var(residual))>2e-8*max(float(gv.var(outputs[i])),1e-300):
            raise ValueError('Fitted member has residual sources not represented by cache inputs')
    # Only one residual coordinate per averaged scenario, all positive modes retained.
    noise=source_covariance(tuple(residuals[i] for i in averages))
    arrays={'responses':np.concatenate(responses,axis=1),'output_mean':np.asarray(gv.mean(outputs)),
            'output_variance':np.asarray(gv.sdev(outputs))**2,'mixture_covariance':(noise+noise.T)/2}
    for i,(g,C) in enumerate(zip(groups,covariances)):
        arrays[f'mean_{i}']=np.asarray(gv.mean(g));arrays[f'covariance_{i}']=C
    variance=np.zeros(len(outputs))
    for A,C in zip(responses,covariances): variance+=np.einsum('ij,jk,ik->i',A,C,A)
    variance[averages]+=np.diag(noise)
    _close(variance,arrays['output_variance'],'Cache variance closure failed')
    record=dict(schema='betafn.chiral-scale-cache',version=1,fingerprint=key,contract=contract,
        central=central,scale_variations=variations,shrinkage_sensitivity=shrinkages,average_positions=averages,
        physical=_plain(dict(ensembles=physical.ensembles,times_fm2=physical.times_fm2,
             convention=asdict(physical.convention),provenance=physical.provenance,limitations=physical.limitations)),
        masses_provenance=masses.provenance,
        policy='Joint linear response and BAIC mixture covariance; no frozen-scale approximation. No blind secret.')
    fd,tmp=tempfile.mkstemp(dir=root,suffix='.npz');os.close(fd)
    try:
        np.savez_compressed(tmp,**arrays);os.replace(tmp,root/'joint.npz')
    finally:
        if Path(tmp).exists():Path(tmp).unlink()
    record['npz_sha256']=hashlib.sha256((root/'joint.npz').read_bytes()).hexdigest()
    _atomic_json(root/'record.json',record)
    _atomic_json(Path(directory)/'latest.json',dict(fingerprint=key,record=str(root/'record.json')))
    return root/'record.json'


def _atomic_json(path,record):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.json')
    with os.fdopen(fd,'w') as f: json.dump(record,f,indent=2,allow_nan=False);f.write('\n')
    os.replace(tmp,path)


def load_chiral_cache(configuration, functions, directory, *, partition=None):
    """Restore an exactly matching continuum+scale together; caller must reintegrate Lambda."""
    from ._analysis_engine.chiral_scale import (ChiralScalePlan,PhysicalFlowData,FlowConvention,MassInputs)
    from ._analysis_engine.chiral_scale.api import ChiralScaleResult,FitDiagnostics
    from ._analysis_engine.chiral_scale.analysis import ChiralScaleAnalysisResult
    from ._analysis_engine.chiral_scale.averaging import ChiralScaleAverageResult,CandidateExclusion
    from ._analysis_engine.fitting.model_average import ModelWeightEvidence,InformationCriterion
    from ._analysis_engine.data.beta_archive import BetaFunctionValidation
    from .statistical_budget import _close
    key,_=fingerprint(configuration,functions,partition)
    root=Path(directory)/key
    if not (root/'record.json').is_file(): return None
    record=json.loads((root/'record.json').read_text())
    if record.get('schema')!='betafn.chiral-scale-cache' or record.get('version')!=1 or record['fingerprint']!=key:
        raise ValueError('Invalid chiral-scale cache contract')
    if hashlib.sha256((root/'joint.npz').read_bytes()).hexdigest()!=record['npz_sha256']:
        raise ValueError('Chiral-scale cache content digest mismatch')
    with np.load(root/'joint.npz',allow_pickle=False) as d: arrays={k:d[k] for k in d.files}
    factory=gv.gvar_factory();groups=[]
    for i in range(3):
        from .statistical_budget import _psd
        C=_psd(arrays[f'covariance_{i}'], 'Cached base input covariance')
        groups.append(factory(arrays[f'mean_{i}'],(C+C.T)/2))
    base=np.concatenate(groups);means=np.concatenate([arrays[f'mean_{i}'] for i in range(3)])
    outputs=arrays['output_mean']+arrays['responses']@(base-means)
    root_factor=_factor(arrays['mixture_covariance'])
    noise=root_factor@factory(np.zeros(root_factor.shape[1]),np.ones(root_factor.shape[1]))
    for i,v in zip(record['average_positions'],noise): outputs[i]+=v
    _close(np.asarray(gv.sdev(outputs))**2,arrays['output_variance'],'Reloaded chiral variances changed')
    start=0;curves=[]
    for c in functions.curves:
        members=[]
        for m in c.members:
            k=len(m.fluctuation);members.append(replace(m,fluctuation=tuple(groups[0][start:start+k]),spread=groups[0][start+k]));start+=k+1
        curves.append(replace(c,members=tuple(members)))
    restored=replace(functions,curves=tuple(curves))
    if partition is not None:partition.check(restored)
    def unpack(a):
        members=[]
        for m in a['members']:
            members.append(ChiralScaleResult(outputs[m['live_t0']],tuple(outputs[m['live_parameters']]),
                ChiralScalePlan(**m['plan']),FitDiagnostics(**m['diagnostics']),
                BetaFunctionValidation(**m['beta_validation']),tuple(m['provenance']),tuple(m['limitations']),
                json.dumps({k:v for k,v in m.items() if not k.startswith('live_')})))
        return ChiralScaleAverageResult(outputs[a['live_t0']],tuple(members),tuple(a['weights']),tuple(a['prior_probabilities']),
            tuple(ModelWeightEvidence(InformationCriterion(s['criterion']),s['score'],s['detail']) for s in a['scores']),
            a['common_covariance_sha256'],a['within_model_sd_fm2'],a['between_model_sd_fm2'],
            tuple(CandidateExclusion(x['index'],replace(next(p for p in configuration.model.plans if
                p.low_fm2==x['low_fm2'] and p.cutoff==x['cutoff'] and p.power_family==x['power_family']),
                xi=members[0].plan.xi),
                x['residual_dof'],x['reason']) for x in a['excluded']),a.get('weighting',''))
    p=record['physical'];n=len(p['ensembles']);nt=len(p['times_fm2'])
    physical=PhysicalFlowData(tuple(p['ensembles']),tuple(p['times_fm2']),tuple(groups[1][:n]),
        tuple(tuple(row) for row in groups[1][n:].reshape(n,nt)),FlowConvention(**p['convention']),tuple(p['provenance']),tuple(p['limitations']))
    masses=MassInputs(*groups[2],tuple(record['masses_provenance']))
    result=ChiralScaleAnalysisResult(configuration,restored,unpack(record['central']),
        tuple((s['xi'],unpack(s['result'])) for s in record['scale_variations']),physical,masses,
        tuple((s['shrinkage'],unpack(s['result'])) for s in record['shrinkage_sensitivity']))
    return result
