"""Paired configuration-block resampling for covariance-estimation uncertainty.

Same random histories feed fixed-covariance and re-estimated-covariance fits.
The resulting joint distribution, including its cross term, is retained.
"""
import hashlib
import numpy as np
import gvar as gv


def validate_resampling(options):
    if options is None:
        return None
    options = dict(options)
    if set(options) != {'replica', 'seed', 'block_length', 'mode'}:
        raise ValueError('Resampling requires replica, seed, block_length and mode')
    for key in ('replica','seed','block_length'):
        value = options[key]
        if isinstance(value,bool) or not isinstance(value,int) or value < (1 if key=='block_length' else 0):
            raise ValueError(f'Invalid resampling {key}')
    if options['mode'] not in ('fixed','reestimated'):
        raise ValueError('Resampling mode must be fixed or reestimated')
    return options


def block_indices(n, length, rng, layout=None):
    """Circular moving-block bootstrap, stratified within contiguous streams."""
    segments = []
    if layout is None:
        segments=[(0,n)]
    else:
        offset=0
        for replica in layout:
            ids=np.asarray(replica['coordinates'])
            cuts=np.r_[0,np.flatnonzero(np.diff(ids)!=replica['cadence'])+1,len(ids)]
            segments.extend((offset+int(a),offset+int(b)) for a,b in zip(cuts[:-1],cuts[1:]))
            offset+=len(ids)
        if offset!=n:
            raise ValueError('History layout and data length disagree')
    result=[]
    for left,right in segments:
        count=right-left
        if length>=count:
            raise ValueError('Block length must be shorter than every contiguous history segment')
        starts=rng.integers(count,size=int(np.ceil(count/length)))
        result.extend((left+(starts[:,None]+np.arange(length))%count).ravel()[:count])
    return np.asarray(result,int), min((b-a)/length for a,b in segments)


def paired_average(data, average, options, *, identity, layout=None, process=None):
    options=validate_resampling(options)
    keys=sorted(data)
    n=len(data[keys[0]])
    if any(len(data[k])!=n for k in keys):
        raise ValueError('Resampling requires aligned configuration vectors')
    # Mode is intentionally absent from the seed: paired fits use identical rows.
    digest=hashlib.sha256(str(identity).encode()).digest()
    entropy=[options['seed'],options['replica'],*np.frombuffer(digest,dtype='<u4').tolist()]
    rng=np.random.default_rng(np.random.SeedSequence(entropy))
    indices, effective_blocks=block_indices(n,options['block_length'],rng,layout)
    resampled={k:np.asarray(data[k])[indices] for k in keys}
    if options['mode']=='reestimated':
        result=average(resampled,process=process)
    else:
        original=average(data,process=process)
        result={k:np.mean(resampled[k])+(original[k]-gv.mean(original[k])) for k in keys}
    evidence=dict(options, minimum_resampled_blocks=float(effective_blocks),
        indices_sha256=hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest(),
        conditional_history_order=layout is None)
    return result,evidence


def paired_variance_decomposition(fixed,reestimated):
    """Exact sample identity V(reestimated)=V(fixed)+V(delta)+2Cov(fixed,delta)."""
    fixed=np.asarray(fixed,float); reestimated=np.asarray(reestimated,float)
    if fixed.shape!=reestimated.shape or fixed.ndim!=2 or len(fixed)<3:
        raise ValueError('At least three paired, vector-valued replica results are required')
    if not np.isfinite(fixed).all() or not np.isfinite(reestimated).all():
        raise ValueError('Failed replicas must be resolved explicitly')
    delta=reestimated-fixed
    a=fixed-fixed.mean(0);d=delta-delta.mean(0)
    vfixed=a.T@a/(len(a)-1);vdelta=d.T@d/(len(a)-1)
    cross=(a.T@d+d.T@a)/(len(a)-1)
    total=np.atleast_2d(np.cov(reestimated,rowvar=False,ddof=1))
    if not np.allclose(total,vfixed+vdelta+cross,rtol=1e-10,atol=1e-20):
        raise ArithmeticError('Paired covariance decomposition failed')
    return dict(total_statistical_covariance=total.tolist(),fixed_covariance_sampling=vfixed.tolist(),
        covariance_response=vdelta.tolist(),mean_covariance_cross_term=cross.tolist(),
        net_covariance_estimation_change=(total-vfixed).tolist(),replicas=len(a),
        note='Use total statistical covariance once. Cross terms can have either sign. Compare block lengths and replica precision before adoption.')
