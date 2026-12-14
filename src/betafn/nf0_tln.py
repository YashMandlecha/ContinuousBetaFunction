"""Periodic finite-lattice tree normalization for Wilson and Zeuthen flow.

Zeuthen kernel: Ramos--Sint arXiv:1508.05552, Table 2,
K_Z = diag(1-phat_mu^2/12) K_LW + gauge damping.
Normalization: Fodor et al. JHEP09(2014)018 Eq. (6.2).
Only pure-gauge SU(3), Symanzik gauge action and L^4 geometry are exposed here.
No use of Wilson normalization for a Zeuthen trajectory.
"""
from pathlib import Path
import numpy as np
from .processing.tln import _momentum_orbits,_action_kernel,_kernel,_collapse,_sum_exponentials

VERSION='nf0_periodic_Zminusph2over12_v1'


def _mode_terms(indices,extent,flow,observable):
    """Return coefficient/exponent matrices, allowing an independent expm test."""
    p=2*np.pi*np.asarray(indices)/extent
    ph=2*np.sin(p/2);ph2=ph**2;q=ph2.sum(axis=1)
    pt=np.sin(p);pt2=(pt**2).sum(axis=1);cos=np.cos(p/2)
    outer=ph[:,:,None]*ph[:,None,:]
    action=_action_kernel(-1/12,ph,ph2,q)
    propagator=np.linalg.inv(action+outer)
    if flow=='wilson':
        root=np.ones_like(ph)
        symmetric=_action_kernel(0,ph,ph2,q)+outer
    elif flow=='Zflow':
        root=np.sqrt(1-ph2/12)
        # This damping is longitudinal in the original coordinates. It makes
        # the transformed generator symmetric without changing gauge-invariant
        # heat-kernel observables. U = sqrt(D) V, U^-1 = V^T / sqrt(D).
        v=ph/root
        symmetric=root[:,:,None]*action*root[:,None,:]+v[:,:,None]*v[:,None,:]
    else:raise ValueError('Supported flows: wilson and Zflow')
    lam,vectors=np.linalg.eigh(symmetric)
    if np.any(lam<=0):raise ValueError('Nonpositive nonzero-momentum flow eigenvalue')
    u=root[:,:,None]*vectors
    invu=np.swapaxes(vectors,1,2)/root[:,None,:]
    energy=_kernel({'p':0,'s':-1/12,'c':999}[observable],ph,ph2,q,pt,pt2,cos)
    a=invu@propagator@np.swapaxes(invu,1,2)
    b=np.swapaxes(u,1,2)@energy@u
    return a*np.swapaxes(b,1,2),lam[:,:,None]+lam[:,None,:]


def normalization(times,extent,flow,observable,*,cache_dir=None):
    """Evaluate C(t,L), cached by flow/energy/geometry/version/time support."""
    times=np.asarray(times,float)
    if (times.ndim!=1 or not len(times) or not np.isfinite(times).all()
            or np.any(times<=0) or extent<4 or observable not in ('p','s','c')):
        raise ValueError('Require positive times, extent>=4 and operator p/s/c')
    # The production Zero histories use dt=.04. Evaluate the spectral sum on a
    # covering .01 grid, then interpolate; table convergence is tested separately.
    step=.01;count=int(np.ceil(times.max()/step))+1
    path=None
    if cache_dir is not None:
        directory=Path(cache_dir);directory.mkdir(parents=True,exist_ok=True)
        path=directory/f'{VERSION}_{flow}_{observable}_L{extent}_n{count}.npz'
        if path.is_file():
            with np.load(path,allow_pickle=False) as data:
                grid=data['time'];c=data['C']
            return np.interp(times,grid,c)
    print(f'[TLN] {flow}/{observable}, L={extent}: computing periodic momentum sum',flush=True)
    reps,mult=_momentum_orbits(extent,extent)
    coefficients=[];exponents=[]
    for start in range(0,len(reps),4096):
        coef,mu=_mode_terms(reps[start:start+4096],extent,flow,observable)
        coefficients.append((coef*mult[start:start+4096,None,None]).ravel())
        exponents.append(mu.ravel())
    mu,coef=_collapse(np.concatenate(exponents),np.concatenate(coefficients))
    values=_sum_exponentials(coef,mu,step,count,1).sum(axis=0)
    grid=np.arange(count)*step
    factor=64*np.pi**2*grid**2/(3*extent**4)
    c=factor*(2+values)
    if not np.isfinite(c).all() or np.any(c[1:]<=0):raise ValueError('Invalid tree normalization')
    if path is not None:
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as stream:np.savez_compressed(stream,time=grid,C=c)
        temporary.replace(path)
    return np.interp(times,grid,c)
