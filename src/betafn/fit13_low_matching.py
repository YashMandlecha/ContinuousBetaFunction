"""Fit13-only zero/one-loop matching extension of the toolkit compactified model.

The compactification, evaluation, derivatives, basis priors and EB machinery are
inherited unchanged. Two/three-loop fits never instantiate this extension.
Low-loop interpolations must not be used as a cancellation-safe UV Lambda
continuation: the native Lambda stage supplies its separate matched UV branch.
"""
import numpy as np
from betafn._analysis_engine.fitting.compactified import CompactifiedPolynomialModel
from betafn._analysis_engine.core.errors import ConfigurationError


class Fit13LowMatchingModel(CompactifiedPolynomialModel):
    def __post_init__(self):
        if isinstance(self.matching_loops,bool) or not isinstance(self.matching_loops,int) or self.matching_loops not in (0,1):
            raise ConfigurationError('The Fit13-only low-matching extension accepts matching_loops=0 or 1')
        for name,minimum,maximum in (('degree',1,None),('strong_power',0,2)):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,int) or value<minimum or (maximum is not None and value>maximum):
                raise ConfigurationError(f'Invalid Fit13 {name}')
        if not isinstance(self.empirical_bayes,bool):raise ConfigurationError('empirical_bayes must be bool')
        if self.prior_basis not in ('w','taylor','hybrid','smooth'):
            raise ConfigurationError('Unknown compactified prior basis')
        if self.prior_basis=='smooth':
            self._validate_smooth()
            return
        hybrid=self.prior_basis=='hybrid'
        if isinstance(self.taylor_orders,bool) or not isinstance(self.taylor_orders,int) or (
            hybrid and not 1<=self.taylor_orders<self.parameter_count) or (not hybrid and self.taylor_orders):
            raise ConfigurationError('hybrid priors need 1 <= taylor_orders < free coefficients; other bases none')
        if self.empirical_bayes:
            if self.prior_width is None:
                object.__setattr__(self,'prior_width',1e-3 if self.prior_basis=='taylor' else .05)
            if hybrid and self.taylor_width is None:object.__setattr__(self,'taylor_width',1e-3)
        if hybrid and (self.prior_width is None)!=(self.taylor_width is None):
            raise ConfigurationError('hybrid priors declare both blocks or neither')
        names=['pole_scale','prior_decay','taylor_decay']
        names += [name for name in ('prior_width','taylor_width') if getattr(self,name) is not None]
        for name in names:
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or value<=0:
                raise ConfigurationError(f'{name} must be a positive finite number')
            object.__setattr__(self,name,float(value))

    def remainder(self,*args,**kwargs):
        raise ValueError('A zero/one-loop Fit13 interpolation needs a separate two-loop-or-higher UV completion for Lambda')

    def gradient(self,x,*,remainder=False):
        if remainder:
            raise ValueError('A zero/one-loop Fit13 interpolation needs a separate two-loop-or-higher UV completion for Lambda')
        return super().gradient(x)


def configure_low_matching(gf,options,windows):
    """Only the new 0/1 path; keep the existing 2/3 configuration untouched."""
    from betafn._analysis_engine.execution import validate_workers
    if (options.get('free_basis','power')!='power' or options.get('prior_start') is not None
            or options.get('positive_four_loop',False)):
        raise ValueError('Fit13 zero/one-loop matching supports only power coordinates, '
                         'prior_start=None, and positive_four_loop=False')
    degrees=tuple(options.get('degrees',(5,)));scales=tuple(options.get('pole_scales',(8.,)))
    if len(degrees)!=1 or len(scales)!=1:raise ValueError('Fit13 needs exactly one degree and pole scale')
    mode=options.get('prior_mode','empirical_bayes');basis=options.get('prior_basis','hybrid')
    covariance=options.get('covariance','bruno_sommer')
    if mode not in ('none','fixed','empirical_bayes'):raise ValueError('Unknown prior_mode')
    if covariance not in ('bruno_sommer','full'):raise ValueError('Unknown covariance mode')
    if mode!='none' and covariance!='bruno_sommer':raise ValueError('Gaussian priors/EB require bruno_sommer weights')
    if basis=='smooth' and mode!='fixed':raise ValueError('Smooth function priors require fixed mode')
    kwargs=dict(degree=degrees[0],pole_scale=scales[0],matching_loops=options['matching_loops'],
                strong_power=options.get('strong_power',1),prior_basis=basis,empirical_bayes=mode=='empirical_bayes',
                free_basis=options.get('free_basis','power'),prior_start=options.get('prior_start'),
                positive_four_loop=options.get('positive_four_loop',False),
                empirical_bayes_decay=options.get('empirical_bayes_decay',True))
    if basis=='smooth':
        count=options.get('taylor_orders',1)
        kwargs.update(smooth_scale=options.get('smooth_scale',.1),smooth_range=options.get('smooth_range',(.1,100.)),
            smooth_ridge=options.get('smooth_ridge',1.),taylor_orders=count,
            taylor_width=options.get('taylor_width',.001) if count else None)
    else:
        kwargs.update(prior_width=None if mode=='none' else options.get('prior_width',.05),
            prior_decay=options.get('prior_decay',1.),taylor_orders=options.get('taylor_orders',1) if basis=='hybrid' else 0,
            taylor_width=options.get('taylor_width',.001) if basis=='hybrid' and mode!='none' else None,
            taylor_decay=options.get('taylor_decay',.5))
    model=Fit13LowMatchingModel(**kwargs)
    validate_workers(options.get('workers',1))
    spacing=options.get('time_spacing',.1)
    if isinstance(spacing,bool) or not np.isfinite(spacing) or spacing<=0:raise ValueError('Positive time_spacing required')
    times=set()
    for lo,hi in windows:
        if not np.isfinite((lo,hi)).all() or not 0<lo<hi:raise ValueError('Invalid Fit13 flow-time window')
        times.update(np.round(np.arange(lo,hi+1e-9,spacing),10));times.add(float(hi))
    if not times:raise ValueError('At least one flow-time window is required')
    fit=gf.InterpolationFitOptions(coupling_errors=options.get('coupling_errors',True))
    return model,fit,tuple(sorted(times))
