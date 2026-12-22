"""Bounded read-only plot workspaces for completed fits.

Preserve original covariance through primary factors, then project numeric
responses. Never create a GVar at every plotted coupling with full upstream
ancestry. Scientific evaluation, integration and source budgets are untouched.
"""
from collections import OrderedDict
import weakref

import gvar as gv
import numpy as np
from scipy import sparse

_LIMIT = 64 * 1024**2
_STATES = OrderedDict()
_ARRAYS = OrderedDict()


def clear_plot_cache():
    """Release display-only storage; never invalidate an analysis result."""
    _STATES.clear()
    _ARRAYS.clear()


def _array_key(owner, name, x, extra=()):
    a=np.ascontiguousarray(x,dtype=float)
    return (id(owner),name,tuple(extra),a.shape,a.tobytes())


def _get(owner,key):
    entry=_ARRAYS.get(key)
    if entry is not None and entry[0]() is owner:
        _ARRAYS.move_to_end(key)
        return entry[1]
    return None


def _put(owner,key,values):
    try:reference=weakref.ref(owner)
    except TypeError:return values
    arrays=tuple(np.array(value,dtype=float,copy=True) for value in values)
    for array in arrays:array.setflags(write=False)
    _ARRAYS[key]=(reference,arrays)
    _ARRAYS.move_to_end(key)
    while (sum(a.nbytes for _,entry in _ARRAYS.values() for a in entry)>_LIMIT
           or len(_ARRAYS)>512):
        _ARRAYS.popitem(last=False)
    return arrays


def joint_moments(curve,x,*,inverse_time=0.,observable=None):
    """Reuse the existing within-member/mixture marginal calculation verbatim."""
    key=_array_key(curve,'joint',x,(float(inverse_time),observable))
    cached=_get(curve,key)
    if cached is not None:return cached
    options={} if inverse_time==0 and observable is None else dict(inverse_time=inverse_time,observable=observable)
    if hasattr(curve,'moments'):
        mean,sd=curve.moments(x,**options)
    else:
        value=curve.evaluate(x,**options)
        mean,sd=gv.mean(value),gv.sdev(value)
    return _put(curve,key,(mean,sd))


class _Workspace:
    def __init__(self,functions,extra=()):
        from ._analysis_engine.fitting.source_covariance import source_factor
        original=functions.coordinates()
        values=(*original,*extra)
        self.means=np.asarray(gv.mean(values),float)
        # Factor all regions/operators together, keeping their shared sources.
        active=any(len(v.internaldata[1].indices()) for v in values)
        self.factor=(source_factor(values) if active else
                     sparse.csr_matrix((len(values),0)))
        self.size=len(values)
        self.slices={}
        start=0
        for curve in functions.curves:
            records=[]
            for member in curve.members:
                stop=start+len(member.fluctuation)
                records.append((slice(start,stop),stop))
                start=stop+1
            self.slices[id(curve)]=tuple(records)
        if start!=len(original):raise ValueError('Plot coordinate layout does not match continuum archive')

    def covariance(self,response):
        """Small-output covariance through the same original primary factor."""
        d=np.asarray(response,float);out=np.zeros((len(d),len(d)))
        width=max(1,min(2048,(8*1024**2)//max(8*len(d),8)))
        for start in range(0,self.factor.shape[1],width):
            projected=np.asarray(d@self.factor[:,start:start+width])
            out+=projected@projected.T
        return out

    @property
    def nbytes(self):
        f=self.factor
        return f.data.nbytes+f.indices.nbytes+f.indptr.nbytes

    def sd(self,response):
        """Norms of D F, retaining all factor columns and cross-correlations.

        No dense coefficient covariance, eigenmode cut, source independence
        assumption or compression of small modes is introduced. Scratch stays
        under 8 MiB per projected factor block.
        """
        d=np.asarray(response,float)
        variance=np.zeros(len(d))
        active=np.flatnonzero(np.any(d!=0.,axis=0))
        if not len(active):return variance
        # Remove only algebraically zero response columns, never small modes.
        d=d[:,active]
        factor=self.factor[active]
        width=max(1,min(2048,(8*1024**2)//max(8*len(d),8)))
        for start in range(0,factor.shape[1],width):
            projected=np.asarray(d@factor[:,start:start+width])
            variance+=np.einsum('ij,ij->i',projected,projected)
        return np.sqrt(variance)

    def linear(self,curve,x,*,remainder=False):
        a=curve._x(x)
        flat=a.ravel()
        central=[member.central(flat,remainder=remainder) for member in curve.members]
        mean=sum(member.weight*value for member,value in zip(curve.members,central))
        response=np.zeros((len(flat),self.size))
        for member,value,(coordinates,spread) in zip(curve.members,central,self.slices[id(curve)]):
            response[:,coordinates]=member.gradient(flat,remainder=remainder).T
            response[:,spread]=np.sqrt(member.weight)*(value-mean)
        # Normally these are centered; retain their actual means exactly.
        return np.asarray(mean)+response@self.means,response


def workspace(functions):
    """One primary-factor contraction per immutable live continuum archive."""
    from ._analysis_engine.lambda_parameter.beta import ContinuumBetaFunctions
    if not isinstance(functions,ContinuumBetaFunctions):return None
    key=id(functions);entry=_STATES.get(key)
    if entry is not None and entry[0]() is functions:
        _STATES.move_to_end(key)
        return entry[1]
    state=_Workspace(functions)
    def discard(reference):
        entry=_STATES.get(key)
        if entry is not None and entry[0] is reference:_STATES.pop(key,None)
    _STATES[key]=(weakref.ref(functions,discard),state)
    while sum(value.nbytes for _,value in _STATES.values())>_LIMIT or len(_STATES)>4:
        _STATES.popitem(last=False)
    return state


def _over_g4(state,curve,x):
    a=curve._x(x).ravel()
    if curve.ultraviolet:
        h,response=state.linear(curve,a,remainder=True)
        b0,b1=curve.theory[:2]
        return -b0-b1*a+a*a*h,a[:,None]**2*response
    mean,response=state.linear(curve,a)
    return mean/a**2,response/a[:,None]**2


def continuum_moments(functions,curve,x,*,state=None):
    """Mean/SD of beta/g^4, including its finite analytic UV limit."""
    key=_array_key(functions,'uv',x,(id(curve),))
    cached=_get(functions,key)
    if cached is not None:return cached
    state=workspace(functions) if state is None else state
    if state is None:
        value=curve.over_g4(x)
        return gv.mean(value),gv.sdev(value)
    mean,response=_over_g4(state,curve,x)
    return _put(functions,key,(mean.reshape(np.shape(x)),state.sd(response).reshape(np.shape(x))))


def _combined(state,beta,x):
    flat=np.asarray(x,float).ravel();lo,hi=beta.configuration.transition
    if not np.isfinite(flat).all() or np.any(flat<0) or np.any(flat>beta.domain[1]):
        raise ValueError('Plot coupling outside combined continuum support')
    mean=np.empty(len(flat));response=np.zeros((len(flat),state.size))
    for mask,curve in ((flat<=lo,beta.ultraviolet),(flat>=hi,beta.infrared)):
        if np.any(mask):
            over,d=_over_g4(state,curve,flat[mask])
            mean[mask]=over*flat[mask]**2;response[mask]=d*flat[mask,None]**2
    mask=(flat>lo)&(flat<hi)
    if np.any(mask):
        u=flat[mask];z=(u-lo)/(hi-lo);w=z*z*(3-2*z)
        weak,dw=_over_g4(state,beta.ultraviolet,u)
        strong,ds=_over_g4(state,beta.infrared,u)
        mean[mask]=((1-w)*weak+w*strong)*u*u
        response[mask]=((1-w[:,None])*dw+w[:,None]*ds)*u[:,None]**2
    if np.any(mean[flat>0]>=0):raise ValueError('Continuum beta has a nonnegative value on the plotting path')
    return mean,response


def integrand_moments(result,x,*,cumulative=True):
    """Full J and correlated trapezoid bands, using the same local GVar algebra.

    Production adaptive integration is never called or replaced here.
    """
    beta=result.beta;functions=getattr(beta,'functions',None)
    key=_array_key(functions,'integrand',x,(getattr(beta,'configuration',None),bool(cumulative)))
    cached=_get(functions,key)
    if cached is not None:return cached
    state=workspace(functions)
    if state is None:
        y=2*result.integrand(x)
        if not cumulative:return gv.mean(y),gv.sdev(y)
        cumulative=np.r_[0.,np.cumsum(np.diff(x)*(y[1:]+y[:-1])/2)]
        return gv.mean(y),gv.sdev(y),gv.mean(cumulative),gv.sdev(cumulative)
    a=np.asarray(x,float)
    if a.ndim!=1 or np.any(np.diff(a)<=0):raise ValueError('Integrand display requires an ordered one-dimensional grid')
    b,db=_combined(state,beta,a);b0,b1=beta.ultraviolet.theory[:2]
    uv=a<=beta.configuration.transition[0]
    mean=np.empty(len(a));response=np.empty_like(db)
    if np.any(uv):
        u=a[uv];h,dh=state.linear(beta.ultraviolet,u,remainder=True)
        normalized=-b0-b1*u+u*u*h
        mean[uv]=((b0-b1*u)*h+b1*b1)/(b0*b0*normalized)
        response[uv]=-dh/normalized[:,None]**2
    if np.any(~uv):
        u=a[~uv]
        mean[~uv]=1/b[~uv]+1/(b0*u*u)-b1/(b0*b0*u)
        response[~uv]=-db[~uv]/b[~uv,None]**2
    if not cumulative:return _put(functions,key,(mean,state.sd(response)))
    dx=np.diff(a)
    cumulative_mean=np.r_[0.,np.cumsum(dx*(mean[1:]+mean[:-1])/2)]
    cumulative_response=np.vstack((np.zeros((1,state.size)),
        np.cumsum(dx[:,None]*(response[1:]+response[:-1])/2,axis=0)))
    return _put(functions,key,(mean,state.sd(response),cumulative_mean,state.sd(cumulative_response)))
