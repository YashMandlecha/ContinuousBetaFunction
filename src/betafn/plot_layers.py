"""Numeric artists already drawn by source figures, for composition only.

No fits, GVars, uncertainties or model evaluations enter a replay. This module
is separate from presentation_plots so reloading its style does not erase data.
"""
from collections import OrderedDict
import weakref

import numpy as np

_SAVED=OrderedDict()
_LIMIT=64*1024**2


def _copy(value):
    if isinstance(value,np.ndarray):
        if value.dtype.kind=='O':raise TypeError('Plot layers must contain numeric arrays, not GVars')
        copied=value.copy();copied.setflags(write=False);return copied
    if isinstance(value,(list,tuple)):return tuple(_copy(v) for v in value)
    if isinstance(value,dict):return {k:_copy(v) for k,v in value.items()}
    if value is None or isinstance(value,(str,bool,int,float,np.number)):return value
    raise TypeError(f'Unsupported nonnumeric plot-layer value: {type(value).__name__}')


def _bytes(value):
    if isinstance(value,np.ndarray):return value.nbytes
    if isinstance(value,(list,tuple)):return sum(_bytes(v) for v in value)
    if isinstance(value,dict):return sum(_bytes(v) for v in value.values())
    return 64


class Recorder:
    def __init__(self,axes):
        self.axes=axes
        self.layers=[]

    def __getattr__(self,name):return getattr(self.axes,name)

    def _draw(self,name,*args,**kwargs):
        self.layers.append((name,_copy(args),_copy(kwargs)))
        return getattr(self.axes,name)(*args,**kwargs)

    def plot(self,*args,**kwargs):return self._draw('plot',*args,**kwargs)
    def fill_between(self,*args,**kwargs):return self._draw('fill_between',*args,**kwargs)
    def errorbar(self,*args,**kwargs):return self._draw('errorbar',*args,**kwargs)
    def axvline(self,*args,**kwargs):return self._draw('axvline',*args,**kwargs)


def remember(owner,kind,context,layers):
    """Own arrays weakly by the immutable fit; never retain its live ancestry."""
    try:reference=weakref.ref(owner)
    except TypeError:return  # lightweight non-weakref test doubles are not production archives
    key=(id(owner),kind,tuple(context))
    _SAVED[key]=(reference,tuple(layers))
    _SAVED.move_to_end(key)
    while sum(_bytes(v[1]) for v in _SAVED.values())>_LIMIT or len(_SAVED)>32:
        _SAVED.popitem(last=False)


def require(owner,kind,context):
    key=(id(owner),kind,tuple(context));saved=_SAVED.get(key)
    if saved is None or saved[0]() is not owner:
        cell='7' if kind=='interpolation_ratio' else '9A'
        raise RuntimeError(f'Presentation 9B only combines existing plot data. Run presentation cell {cell} '
                           'for this fit and selection first; no curves will be evaluated here.')
    _SAVED.move_to_end(key)
    return saved[1]


def replay(axes,layers):
    for name,args,kwargs in layers:getattr(axes,name)(*args,**kwargs)
