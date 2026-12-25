"""Exact-configuration, covariance-preserving chiral-scale cache (NPZ/JSON).

No pickle, no blind object and no numerical Lambda/integral means are stored.
The cache keeps linear responses to continuum, physical and mass inputs, plus
independent BAIC mixture noise. A new beta curve requires a new physical fit.

The fit identity excludes report/plot code and the cache reader itself. Its
format version is checked separately. All original numeric inputs, their full
covariance/source partition and the scientific engine implementation still match
exactly. Legacy records are compared under this same dependency policy.
"""
from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import json
import os
import tempfile
import numpy as np
import gvar as gv


# Neither module computes the physical-scale fit: the bridge constructs the
# explicitly recorded configuration; Lambda integration is downstream of it.
# Including these files made adding a plot invalidate an otherwise identical fit.
_NON_FIT_IMPLEMENTATION = frozenset({
    'chiral_scale_cache.py', 'toolkit_chiral_bridge.py',
    '_analysis_engine/lambda_parameter/api.py',
    # Upstream covariance estimation is already an explicit numeric input to
    # this fit. This optional processing module does not run in the scale fit.
    '_analysis_engine/stages/statistics/slow_mode.py',
})


def _fit_implementation(path):
    return path not in _NON_FIT_IMPLEMENTATION and not path.startswith('_analysis_engine/plotting/')


def _equivalent_implementation_hashes():
    """Only explicitly audited old/new byte digests share a scientific identity.

    An arbitrary later edit is not covered. Mathematical equivalence and
    covariance/quality regression evidence are recorded with each port.
    """
    path=Path(__file__).parent/'documentation/PERFORMANCE_EQUIVALENCE_20261218.json'
    if not path.is_file():return {}
    record=json.loads(path.read_text())
    if record.get('schema')!='betafn.performance-equivalence' or not record.get('validated'):
        return {}
    return record['files']


def _canonical_hash(path,digest,review):
    entry=review.get(path)
    if entry is not None and digest in entry['equivalent_sha256']:
        return entry['scientific_sha256']
    return digest


def _implementation_hashes():
    root=Path(__file__).parent
    review=_equivalent_implementation_hashes()
    return {str(p.relative_to(root)):_canonical_hash(str(p.relative_to(root)),hashlib.sha256(p.read_bytes()).hexdigest(),review)
            for p in sorted((root/'_analysis_engine').rglob('*.py'))
            if _fit_implementation(str(p.relative_to(root)))}


def _comparison_contract(payload):
    """Normalize the reviewed v1 dependency mistake, without relaxing inputs."""
    payload=dict(payload)
    if payload.get('schema') not in (1,2):
        raise ValueError('Unsupported chiral-scale fingerprint schema')
    payload['schema']=2
    review=_equivalent_implementation_hashes()
    payload['implementation']={k:_canonical_hash(k,v,review) for k,v in payload['implementation'].items()
                               if _fit_implementation(k)}
    return _plain(payload)


def _flat(value, path=''):
    """Leaf values of a JSON-like tree keyed by path."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(_flat(item, f'{path}/{key}' if path else str(key)))
        return out
    if isinstance(value, list) and value and all(isinstance(v, (dict, list)) for v in value):
        out = {}
        for i, item in enumerate(value):
            out.update(_flat(item, f'{path}[{i}]'))
        return out
    return {path: value}


def _numeric_change(old, new):
    try:
        a, b = np.asarray(old, float), np.asarray(new, float)
    except (TypeError, ValueError):
        return None
    if a.shape != b.shape:
        return f'size {a.shape} -> {b.shape}'
    scale = np.maximum(np.abs(a), 1e-300)
    return f'max relative change {float(np.max(np.abs(a - b) / scale)):.2e}' if a.size else None


def describe_contract_changes(old, new, *, limit=12):
    """Plain-language list of what differs between a saved and the current contract.

    Reports model settings (e.g. the beta-function degree), sizes and the size of
    numerical changes; never protected final values.
    """
    lines = []
    old_curves, new_curves = old.get('curves', []), new.get('curves', [])
    if len(old_curves) != len(new_curves):
        lines.append(f'beta-function curves: {len(old_curves)} -> {len(new_curves)}')
    for a, b in zip(old_curves, new_curves):
        label = '/'.join(map(str, b.get('key', ())))
        fa = _flat([m.get('bound', {}) for m in a.get('members', [])])
        fb = _flat([m.get('bound', {}) for m in b.get('members', [])])
        settings = [f'{k.split("/")[-1]} {fa.get(k)!r} -> {fb.get(k)!r}' for k in sorted(set(fa) | set(fb))
                    if '/arguments/' in k and fa.get(k) != fb.get(k)]
        if settings:
            lines.append(f'beta-function model ({label}): ' + ', '.join(dict.fromkeys(settings)))
        if len(a.get('members', [])) != len(b.get('members', [])):
            lines.append(f'beta-function members ({label}): {len(a["members"])} -> {len(b["members"])}')
        change = _numeric_change(a.get('domain'), b.get('domain'))
        if a.get('domain') != b.get('domain') and change:
            lines.append(f'measured coupling range ({label}): {change}')
    if old.get('mean') != new.get('mean'):
        change = _numeric_change(old.get('mean'), new.get('mean'))
        lines.append('beta-function coefficients: ' + (change or 'changed'))
    if old.get('covariance') != new.get('covariance'):
        change = _numeric_change(old.get('covariance'), new.get('covariance'))
        lines.append('beta-function covariance: ' + (change or 'changed'))
    if old.get('source_partition') != new.get('source_partition'):
        ga = [g.get('kind') for g in old.get('source_partition', {}).get('groups', [])]
        gb = [g.get('kind') for g in new.get('source_partition', {}).get('groups', [])]
        kinds = sorted(set(ga) ^ set(gb))
        lines.append(f'error-source partition: {len(ga)} -> {len(gb)} groups'
                     + (f'; kinds added/removed: {", ".join(map(str, kinds))}' if kinds else ''))
    fa, fb = _flat(old.get('configuration', {})), _flat(new.get('configuration', {}))
    changed = [k for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)]
    if changed:
        lines.append('t0-fit settings: ' + ', '.join(changed[:6]) + (' ...' if len(changed) > 6 else ''))
    ia, ib = old.get('implementation', {}), new.get('implementation', {})
    files = sorted(k for k in set(ia) | set(ib) if ia.get(k) != ib.get(k))
    if files:
        lines.append('fit code changed: ' + ', '.join(files[:6]) + (' ...' if len(files) > 6 else ''))
    for key in ('nf', 'nc', 'validation', 'provenance', 'schema'):
        if old.get(key) != new.get(key):
            lines.append(f'{key} changed')
    return lines[:limit]


def mismatch_report(diagnostics):
    """Readable reason a saved t0 checkpoint was not reused (newest saved run first)."""
    candidates = sorted(diagnostics.get('candidates', ()), key=lambda c: c.get('saved', ''), reverse=True)
    if not candidates:
        return 'No saved t0 checkpoint exists for this analysis.'
    newest = candidates[0]
    text = [f'Newest saved t0 checkpoint ({newest.get("saved", "unknown date")}) differs from the current analysis:']
    text += ['  - ' + line for line in newest.get('details') or newest.get('changed_sections', ())]
    if len(candidates) > 1:
        text.append(f'{len(candidates) - 1} older checkpoint(s) also differ '
                    '(see chiral_cache_diagnostics["candidates"]).')
    return '\n'.join(text)


def _contract_digest(payload):
    encoded=json.dumps(_plain(payload),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _contract_changes(old,new):
    """Report changed sections, never protected final values or covariance data."""
    return [name for name in sorted(set(old)|set(new)) if old.get(name)!=new.get(name)]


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
    payload=dict(schema=2,configuration=_configuration(configuration),nf=functions.nf,nc=functions.nc,
        curves=curves,validation=asdict(functions.validation),provenance=functions.provenance,
        mean=np.asarray(gv.mean(coordinates)).tolist(),covariance=source_covariance(coordinates).tolist())
    # Numeric source partition is part of the statistical contract as well as C_beta.
    if partition is not None:
        partition.check(functions)
        payload['source_partition']=dict(groups=[asdict(g) for g in partition.groups],
                                        covariances=partition.covariances.tolist())
    payload['implementation']=_implementation_hashes()
    return _contract_digest(payload),payload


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


def save_chiral_cache(result, directory, *, partition=None, verbose=True):
    """Persist the joint linear responses; prints stage progress when verbose.

    Every output depends on all processing primaries (~1e5), so this step
    takes minutes and several GB; progress lines show it is not stuck.
    """
    from time import perf_counter
    started=perf_counter()
    def say(message):
        if verbose:print(f'[Chiral cache] {message} ({perf_counter()-started:.0f} s)',flush=True)
    from ._analysis_engine.strong_coupling.graph import _Linear,_sparse,_archive_basis
    from ._analysis_engine.fitting.source_covariance import source_covariance
    from .statistical_budget import _close
    functions=result.continuum
    say('fingerprinting the fit inputs')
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
    say(f'responses of {len(outputs)} outputs to {sum(map(len,groups))} inputs')
    responses,covariances,output_variance,noise=_linear_responses(outputs,groups,averages,say)
    arrays={'responses':np.concatenate(responses,axis=1),'output_mean':np.asarray(gv.mean(outputs)),
            'output_variance':output_variance,'mixture_covariance':(noise+noise.T)/2}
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
    say('writing the checkpoint')
    fd,tmp=tempfile.mkstemp(dir=root,suffix='.npz');os.close(fd)
    try:
        np.savez_compressed(tmp,**arrays);os.replace(tmp,root/'joint.npz')
    finally:
        if Path(tmp).exists():Path(tmp).unlink()
    record['npz_sha256']=hashlib.sha256((root/'joint.npz').read_bytes()).hexdigest()
    _atomic_json(root/'record.json',record)
    _atomic_json(Path(directory)/'latest.json',dict(fingerprint=key,record=str(root/'record.json')))
    say('done')
    return root/'record.json'


def _primary_lookup(basis):
    """Array map primary index -> basis position (-1: not in the basis)."""
    keys=np.fromiter(basis.positions.keys(),dtype=np.intp,count=len(basis.positions))
    values=np.fromiter(basis.positions.values(),dtype=np.intp,count=len(basis.positions))
    lookup=np.full(int(keys.max(initial=-1))+1,-1,dtype=np.intp);lookup[keys]=values
    return lookup


def _factor_variances(rows,blocks):
    """Row variances d^T S d through the exact primary factors S=root root^T
    (the same factorization as source_covariance)."""
    variance=np.zeros(rows.shape[0])
    for indices,root in blocks:
        part=rows[:,indices]
        factor=part*root if root.ndim==1 else part@root
        variance+=np.einsum('ij,ij->i',factor,factor)
    return variance


def _linear_responses(outputs,groups,averages,say,*,chunk_bytes=2**27):
    """Responses of every output to the cache inputs, the residual check, output
    variances and the BAIC mixture covariance.

    Mathematically identical to building every residual GVar
    output - sum_g response_g @ (g - mean g) and asking gvar for its variance
    (the earlier code, about 2 s per output for ~1e5 ancestral primaries).
    Here all outputs are handled as dense derivative rows over the input
    primaries, chunk by chunk, and variances use the exact primary-covariance
    factors of the inputs, which include every cross-correlation between groups.
    An output with support outside the inputs (the averaged t0 values: BAIC
    mixture noise) or any unusual output uses the earlier gvar route, unchanged.
    """
    from scipy import sparse
    from ._analysis_engine.strong_coupling.graph import _sparse
    from ._analysis_engine.fitting.source_covariance import source_covariance
    from ._analysis_engine.fitting.model_average import IndependentFluctuations
    inputs=tuple(v for g in groups for v in g)
    basis=IndependentFluctuations(inputs)._basis()
    lookup=_primary_lookup(basis);size=basis.size
    covered=[];designs=[];normalized=[];inverses=[];norms=[];covariances=[]
    for g in groups:
        rows=[];cols=[];data=[]
        for i,v in enumerate(g):
            ix,d=_sparse(v);rows.append(np.full(len(ix),i));cols.append(lookup[ix]);data.append(d)
        rows,cols,data=map(np.concatenate,(rows,cols,data))
        if np.any(cols<0):raise ValueError('Cache input primary missing from its own basis')
        covered.append(np.unique(cols))
        D=sparse.csr_matrix((data,(rows,cols)),shape=(len(g),size))
        norm=np.sqrt(np.asarray(D.multiply(D).sum(axis=1)).ravel());norm=np.where(norm>0,norm,1.)
        B=sparse.diags(1/norm)@D
        # Same normalized Gram pseudo-inverse as the earlier per-output code.
        inverses.append(np.linalg.pinv((B@B.T).toarray(),rcond=1e-13,hermitian=True))
        designs.append(D.tocsc());normalized.append(B.tocsc());norms.append(norm)
        covariances.append(source_covariance(g))
    covered_all=np.concatenate(covered)
    if len(np.unique(covered_all))!=len(covered_all):raise ValueError('Cache input groups overlap')
    responses=[np.empty((len(outputs),len(g))) for g in groups]
    output_variance=np.empty(len(outputs));average_set=set(averages);slow=set(averages)
    step=max(1,int(chunk_bytes//(8*max(size,1))))
    say(f'checking that the inputs represent every output ({size} input primaries)')
    for start in range(0,len(outputs),step):
        stop=min(start+step,len(outputs))
        if start//250!=stop//250 and start:say(f'{start}/{len(outputs)} outputs checked')
        rows=np.zeros((stop-start,size))
        for k,value in enumerate(outputs[start:stop]):
            ix,d=_sparse(value)
            where=np.where(ix<len(lookup),lookup[np.minimum(ix,len(lookup)-1)],-1)
            if np.any((where<0)&(d!=0)):slow.add(start+k)  # support outside the inputs
            rows[k,where[where>=0]]=d[where>=0]
        residual=rows.copy()
        for j,(B,D,inverse,norm) in enumerate(zip(normalized,designs,inverses,norms)):
            response=np.asarray(B@rows.T).T@inverse/norm
            responses[j][start:stop]=response
            residual-=np.asarray(D.T@response.T).T
        total=_factor_variances(rows,basis.blocks)
        remaining=_factor_variances(residual,basis.blocks)
        output_variance[start:stop]=total
        for k in range(stop-start):
            i=start+k
            if i in slow:continue
            if remaining[k]>2e-8*max(total[k],1e-300):
                raise ValueError('Fitted member has residual sources not represented by cache inputs')
    # Outputs outside the input span: the earlier exact gvar route, one at a time.
    centered=[np.asarray(g,dtype=object)-gv.mean(g) for g in groups];kept={}
    for i in sorted(slow):
        residual=outputs[i]
        for response,c in zip(responses,centered):residual=residual-response[i]@c
        output_variance[i]=float(gv.var(outputs[i]))
        if i in average_set:kept[i]=residual
        elif float(gv.var(residual))>2e-8*max(output_variance[i],1e-300):
            raise ValueError('Fitted member has residual sources not represented by cache inputs')
    say(f'{len(outputs)} outputs checked ({len(slow)} through gvar)')
    # Only one residual coordinate per averaged scenario, all positive modes retained.
    noise=source_covariance(tuple(kept[i] for i in averages))
    return responses,covariances,output_variance,noise


def _atomic_json(path,record):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.json')
    with os.fdopen(fd,'w') as f: json.dump(record,f,indent=2,allow_nan=False);f.write('\n')
    os.replace(tmp,path)


def load_chiral_cache(configuration, functions, directory, *, partition=None, diagnostics=None):
    """Restore an exactly matching continuum+scale together; caller must reintegrate Lambda."""
    from ._analysis_engine.chiral_scale import (ChiralScalePlan,PhysicalFlowData,FlowConvention,MassInputs)
    from ._analysis_engine.chiral_scale.api import ChiralScaleResult,FitDiagnostics
    from ._analysis_engine.chiral_scale.analysis import ChiralScaleAnalysisResult
    from ._analysis_engine.chiral_scale.averaging import ChiralScaleAverageResult,CandidateExclusion
    from ._analysis_engine.fitting.model_average import ModelWeightEvidence,InformationCriterion
    from ._analysis_engine.data.beta_archive import BetaFunctionValidation
    from .statistical_budget import _close
    key,contract=fingerprint(configuration,functions,partition)
    contract=_comparison_contract(contract)
    root=Path(directory)/key
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(status='miss',fingerprint=key,candidates=[])
    if not (root/'record.json').is_file():
        # v1 unnecessarily hashed downstream reporting and unrelated bridge
        # plots. Reuse only if EVERY remaining contract field is identical.
        root=None
        for candidate in sorted(Path(directory).glob('*/record.json')):
            previous=json.loads(candidate.read_text())
            if (previous.get('schema')!='betafn.chiral-scale-cache'
                    or previous.get('version')!=1):
                continue
            old=previous.get('contract',{})
            if previous.get('fingerprint')!=_contract_digest(old):
                raise ValueError('Chiral-scale cache contract digest mismatch')
            old=_comparison_contract(old)
            changed=_contract_changes(old,contract)
            if diagnostics is not None:
                from datetime import datetime
                try:
                    details=describe_contract_changes(old,contract) if changed else []
                except Exception as error:  # the report must never block the safety check
                    details=[f'(could not describe changes: {type(error).__name__})']
                diagnostics['candidates'].append(dict(record=str(candidate),changed_sections=changed,
                    details=details,
                    saved=datetime.fromtimestamp(candidate.stat().st_mtime).strftime('%Y-%m-%d %H:%M')))
            if not changed:
                root=candidate.parent
                break
        if root is None:return None
    record=json.loads((root/'record.json').read_text())
    if (record.get('schema')!='betafn.chiral-scale-cache' or record.get('version')!=1
            or record['fingerprint']!=_contract_digest(record['contract'])
            or _comparison_contract(record['contract'])!=contract):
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
    if diagnostics is not None:
        diagnostics.update(status='hit',record=str(root/'record.json'),
                           legacy_dependency_key=record['fingerprint']!=key)
    return result
