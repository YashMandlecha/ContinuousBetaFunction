"""Display-only SFTX moments with the original quadrature and full covariance.

Uses Peterson's numeric-mean/response separation from GradientFlowRGToolkit
5d07b1d (MIT). The 96-node finite integral and the physical crossing response
are unchanged. Dense display grids never carry upstream GVar ancestry. No
physical fit, Lambda normalization or alpha_s is calculated in this module.
"""
import gvar as gv
import numpy as np
from dataclasses import replace
from collections import OrderedDict
import weakref

from .plot_moments import _Workspace,_over_g4

_DISPLAYS=OrderedDict()


def cached_display(result,member,points):
    key=(id(result),id(member),int(points));entry=_DISPLAYS.get(key)
    if entry is not None and entry[0]() is result and entry[1]() is member:
        _DISPLAYS.move_to_end(key)
        return dict(entry[2])
    return None


def retain_display(result,member,points,data):
    key=(id(result),id(member),int(points))
    def discard(_):_DISPLAYS.pop(key,None)
    try:owners=(weakref.ref(result,discard),weakref.ref(member,discard))
    except TypeError:return data
    arrays={}
    for name,value in data.items():
        if isinstance(value,np.ndarray):
            value=np.array(value,copy=True);value.setflags(write=False)
        arrays[name]=value
    _DISPLAYS[key]=(*owners,arrays)
    while len(_DISPLAYS)>2 or sum(v.nbytes for _,_,entry in _DISPLAYS.values()
            for v in entry.values() if isinstance(v,np.ndarray))>64*1024**2:
        _DISPLAYS.popitem(last=False)
    return dict(arrays)


class PhysicalPlotMoments:
    def __init__(self,result,member):
        cfg=result.configuration;functions=result.continuum
        self.curve=functions.curve(cfg.region,cfg.flow,cfg.observable)
        self.offset=len(functions.coordinates())
        extra=(*member.parameters,member.t0_fm2,*result.masses.values)
        self.state=_Workspace(functions,extra=extra)
        if cfg.beta_extension is not None:
            original=self.curve
            self.curve=replace(original,measured_domain=(original.measured_domain[0],float(cfg.beta_extension)))
            self.state.slices[id(self.curve)]=self.state.slices[id(original)]
        self.tchi=self.offset+len(member.parameters)
        self.masses=self.tchi+1

    def unit(self,index):
        out=np.zeros(self.state.size);out[index]=1.;return out

    def integral_response(self,couplings,reference):
        from ._analysis_engine.chiral_scale._numerics import quadrature
        nodes,weights=quadrature(96)
        values=np.atleast_1d(couplings)
        answer=np.empty((len(values),self.state.size))
        for start in range(0,len(values),32):
            u=values[start:start+32];half=(u-reference)/2
            grid=reference+half[:,None]*(nodes[None,:]+1)
            # The finite physical-scale path stays strictly inside the
            # selected domain, including its explicitly declared extension.
            flat=grid.ravel()
            if np.any(flat<self.curve.measured_domain[0]) or np.any(flat>self.curve.measured_domain[1]):
                raise ValueError('Physical display integral outside selected beta domain')
            mean,response=_over_g4(self.state,self.curve,flat)
            beta=mean*flat**2;db=response*flat[:,None]**2
            derivative=-db/beta[:,None]**2
            answer[start:start+len(u)]=np.einsum('ij,ijk->ik',half[:,None]*weights,
                derivative.reshape(len(u),len(nodes),self.state.size))
        return answer

    def physical_response(self,chi,power,log_response,anchor_response,mass_responses,anchor,reference):
        response=np.zeros((len(chi),self.state.size))
        response[:,self.offset]=log_response
        response[:,self.offset+1:self.offset+1+power.shape[1]]=power
        beta,_=_over_g4(self.state,self.curve,np.asarray(chi))
        response-=beta[:,None]*np.asarray(chi)[:,None]**2*self.integral_response(chi,reference)
        response+=anchor_response[:,None]*self.integral_response([anchor],reference)[0]
        for i,(derivative,_,_) in enumerate(mass_responses):response[:,self.masses+i]+=derivative
        return response

    def scales(self,tphys,tchi,response):
        dchi=self.unit(self.tchi)
        matrix=np.vstack((response,dchi))
        covariance=self.state.covariance(matrix)
        # These isolated GVars are only figure labels/error bars. Their full
        # joint covariance is retained; they never enter scientific results.
        factory=gv.gvar_factory()
        values=factory([tphys,tchi],covariance)
        return values[0],values[1],gv.sqrt(values[0]/values[1])
