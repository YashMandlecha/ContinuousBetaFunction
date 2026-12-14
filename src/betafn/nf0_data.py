"""Read canonical pure-gauge histories without copying or merging snapshots."""
from pathlib import Path
import re
import pickle
import numpy as np
from . import BetaFunction
from .base.catalog import DatasetCatalog, EnsembleKey, EnsembleFile

PATTERN=re.compile(r'f0l(?P<l>\d+)t(?P<t>\d+)b(?P<b>\d+)-(?P<f>[WZ])flow\.bin$')
FLOWS={'W':'wilson','Z':'Zflow'}
PAPER_BETAS=(4.30,4.35,4.40,4.50,4.60,4.70,4.80,4.90,5.00,5.50,6.00,6.50,7.00,7.50,8.00,8.50,9.00,9.50)


def common_flow_indices(fingerprints):
    """Find unique common rows, preserving their order in every flow.

    Each fingerprint has axes (W/S/C/Q, configuration). Values may differ
    only by roundoff. Never truncate by row number or sort measurements.
    """
    flows=tuple(fingerprints)
    reference=np.asarray(fingerprints[flows[0]])
    eps=32*np.finfo(float).eps
    if all(a.shape==reference.shape and
           np.all(np.abs(a-reference)<=eps*np.maximum(1.,np.maximum(np.abs(a),np.abs(reference))))
           for a in fingerprints.values()):
        return {flow:np.arange(reference.shape[1]) for flow in flows}
    indices={flow:[] for flow in flows}
    for i,row in enumerate(reference.T):
        matches={flows[0]:i}
        for flow in flows[1:]:
            values=fingerprints[flow]
            scale=np.maximum(1.,np.maximum(np.abs(values),np.abs(row[:,None])))
            found=np.flatnonzero(np.all(np.abs(values-row[:,None])<=eps*scale,axis=0))
            if len(found)>1:raise ValueError('Ambiguous duplicate zero-flow configuration fingerprint')
            if not len(found):break
            matches[flow]=int(found[0])
        if len(matches)==len(flows):
            for flow in flows:indices[flow].append(matches[flow])
    if len(indices[flows[0]])<2:
        raise ValueError('Fewer than two confirmed common flow configurations')
    for flow in flows:
        indices[flow]=np.asarray(indices[flow],dtype=int)
        if np.any(np.diff(indices[flow])<=0):
            raise ValueError('Flow histories disagree on configuration order; refusing to reorder')
    return indices


def zero_catalog(root, flows=None):
    root=Path(root)
    if (root/'data').is_dir(): root=root/'data'
    entries=[]
    for path in sorted(root.glob('*.bin')):
        match=PATTERN.fullmatch(path.name)
        if match is None: continue # suffixed snapshots and reformat/ are excluded
        g=match.groupdict();flow=FLOWS[g['f']]
        if flows is not None and flow not in flows: continue
        if g['l']!=g['t']: raise ValueError(f'Expected L^4 geometry: {path}')
        b=int(g['b']);coupling=f'{b//100}p{b%100:02d}'
        volume=f"l{g['l']}l{g['l']}l{g['l']}t{g['t']}"
        entries.append(EnsembleFile(EnsembleKey(coupling,volume,'0p00'),flow,path))
    if not entries: raise FileNotFoundError(f'No canonical Nf=0 histories in {root}')
    return DatasetCatalog(root,tuple(entries))


def paper_selection(root, flow='wilson', include_transition=False):
    catalog=zero_catalog(root,(flow,))
    betas=tuple(sorted(PAPER_BETAS+((5.30,) if include_transition else ())))
    couplings=tuple(f'{int(round(b*100))//100}p{int(round(b*100))%100:02d}' for b in betas)
    volumes={}
    for coupling in couplings:
        b=float(coupling.replace('p','.'))
        lengths=(20,24,28,32) if b<=5 else (24,28,32,48)
        volumes[coupling]=tuple(f'l{l}l{l}l{l}t{l}' for l in lengths)
        found={e.key.volume for e in catalog if e.key.coupling==coupling}
        absent=set(volumes[coupling])-found
        if absent:raise FileNotFoundError(f'Missing {coupling}/{flow} volumes: {sorted(absent)}')
    return catalog,couplings,volumes


class ZeroBetaFunction(BetaFunction):
    """Native pipeline using canonical original Zero files, intrinsically massless."""
    def __init__(self, *args, **kwargs):
        self.zeuthen_tln_tables=kwargs.pop('zeuthen_tln_tables', {})
        self.tln_backend=kwargs.pop('tln_backend','computed')
        self.tln_cache_dir=kwargs.pop('tln_cache_dir',None)
        self.flow_alignment=kwargs.pop('flow_alignment','common')
        if self.flow_alignment not in ('common','strict'):
            raise ValueError("flow_alignment must be 'common' or 'strict'")
        self.flow_alignment_diagnostics=[]
        self._flow_alignment={}
        if kwargs.get('nf',0)!=0: raise ValueError('ZeroBetaFunction requires nf=0')
        kwargs['nf']=0
        super().__init__(*args,**kwargs)

    def delta(self,flow_times,volume,flow,observable):
        if self._process_config.correction in ('tln','tree-level-normalization') and self.tln_backend=='computed':
            if self.gauge_action!='s':raise ValueError('Nf0 computed TLN requires the Symanzik gauge action')
            from .nf0_tln import normalization
            dims=self._volume_dims(volume)
            if len(set(dims))!=1:raise ValueError('Nf0 computed TLN requires L^4 geometry')
            return normalization(flow_times,int(dims[0]),flow,observable,
                                 cache_dir=self.tln_cache_dir)-1
        if flow=='Zflow' and self._process_config.correction in ('tln','tree-level-normalization'):
            key=(flow,observable,volume)
            if key not in self.zeuthen_tln_tables:
                raise ValueError(f'Validated Zeuthen C(t,L) table required for {key}')
            table=np.loadtxt(self.zeuthen_tln_tables[key],ndmin=2)
            t=np.asarray(flow_times,float)
            if (table.shape[1]<2 or not np.isfinite(table[:,:2]).all()
                    or np.any(np.diff(table[:,0])<=0) or np.any(table[:,1]<=0)
                    or t.min()<table[0,0] or t.max()>table[-1,0]):
                raise ValueError(f'Invalid or unsupported Zeuthen normalization table: {key}')
            from scipy.interpolate import PchipInterpolator
            return PchipInterpolator(table[:,0],table[:,1],extrapolate=False)(t)-1
        return super().delta(flow_times,volume,flow,observable)

    @classmethod
    def catalog(cls,data_path,flows=None):
        return zero_catalog(data_path,flows)

    def _get(self,coupling,volume,mass,flow,path):
        if mass!='0p00':raise ValueError('Pure-gauge data have no quark mass')
        entries=[e for e in zero_catalog(path,(flow,))
                 if e.key.coupling==coupling and e.key.volume==volume]
        if len(entries)!=1:raise ValueError(f'Ambiguous or absent canonical ensemble {coupling}/{volume}/{flow}')
        # Existing local pickle archive, the same trusted format as the native loader.
        with entries[0].file_path.open('rb') as stream: raw=pickle.load(stream)
        times=np.asarray(raw['flow_times'],float)
        if times.ndim!=1 or len(times)<5 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
            raise ValueError('Invalid Zero flow-time grid')
        arrays={k:np.asarray(raw[k],float) for k in ('W','S','C','Q')}
        shape=arrays['W'].shape
        if len(shape)!=2 or shape[1]!=len(times) or shape[0]<2 or any(a.shape!=shape or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('Zero histories disagree on configuration/time axes')
        if times[0]!=0:raise ValueError('Zero histories need their t=0 fingerprint for flow alignment')
        # Separate flow files can differ by a few ulps in the zero-flow
        # clover calculation. Compare ordered values, not their byte hashes.
        fingerprint=np.stack([arrays[k][:,0] for k in ('W','S','C','Q')])
        # The supplied reformat.py maps raw S directly to Es: it is already the
        # improved Symanzik energy, not the raw rectangle column of the NF4 input.
        charges=arrays['Q'][:,-1]
        keep=(charges>=self._window.minimum_q)&(charges<=self._window.maximum_q)
        self._flow_alignment[(coupling,volume,mass,flow)]=fingerprint[:,keep]
        selected=np.flatnonzero([self._window.includes_time(t) for t in times])
        channels=[(out,src) for out,src in (('Ep','W'),('Es','S'),('Ec','C'))
                  if out[1:] in self.os]+[('Q','Q')]
        return {f'{out}_{times[i]:.10g}':arrays[src][keep,i]
                for out,src in channels for i in selected}

    def _load_ensemble_raw_data(self,ensemble,flows,hooks,path):
        raw=super()._load_ensemble_raw_data(ensemble,flows,hooks,path)
        fingerprints={flow:self._flow_alignment[(ensemble.coupling,ensemble.volume,ensemble.mass,flow)]
                      for flow in flows}
        indices=common_flow_indices(fingerprints)
        counts={flow:fingerprints[flow].shape[1] for flow in flows}
        if self.flow_alignment=='strict' and any(len(indices[flow])!=counts[flow] for flow in flows):
            raise ValueError(f'Unequal flow configuration counts/content for {ensemble}: {counts}; '
                             "select flow_alignment='common' to use confirmed matches")
        for flow in flows:
            selected=indices[flow]
            excluded=np.setdiff1d(np.arange(counts[flow]),selected)
            self.flow_alignment_diagnostics.append(dict(
                coupling=ensemble.coupling,volume=ensemble.volume,mass=ensemble.mass,
                flow=flow,available=counts[flow],retained=len(selected),excluded=len(excluded),
                excluded_indices=','.join(map(str,excluded)),
            ))
            if len(excluded):
                print(f'[flow alignment] {ensemble}, {flow}: retained {len(selected)}/{counts[flow]}; '
                      f'excluded original zero-based rows {excluded.tolist()}',flush=True)
            raw[flow]={name:np.asarray(values)[selected] for name,values in raw[flow].items()}
        # No need to retain fingerprints after this ensemble has been aligned.
        for flow in flows:
            self._flow_alignment.pop((ensemble.coupling,ensemble.volume,ensemble.mass,flow))
        return raw

    def process_data(self,*args,**kwargs):
        self._flow_alignment={}
        self.flow_alignment_diagnostics=[]
        self.mc_observables=['E'+op for op in self.os]+['Q']
        if kwargs.get('combine'):raise ValueError('Zero raw S is already Symanzik: do not combine it again')
        if kwargs.get('correction') in ('tln','tree-level-normalization'):
            dataset=args[0] if args else kwargs['data']
            flows={f for volumes in dataset.values() for masses in volumes.values() for fs in masses.values() for f in fs}
            if 'Zflow' in flows and self.tln_backend!='computed':
                missing=[('Zflow',op,volume) for volumes in dataset.values()
                         for volume,masses in volumes.items() for op in self.os
                         if any('Zflow' in fs for fs in masses.values())
                         and ('Zflow',op,volume) not in self.zeuthen_tln_tables]
                if missing:raise ValueError(f'Validated Zeuthen TLN tables missing for {sorted(set(missing))}')
        return super().process_data(*args,**kwargs)
