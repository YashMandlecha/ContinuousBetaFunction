"""Massive-energy quadratures and safe author-table input.

Sources: Harlander--Mason arXiv:2512.19613; Artz et al. 1905.00882v2.
The massive-energy table is the ancillary DataFile.py by Robert V. Harlander
and Robert H. Mason, arXiv:2512.19613v1. See harlander_mason/NOTICE.txt.
Only numeric literals are read.
"""
from pathlib import Path
from functools import lru_cache
import ast, hashlib
import numpy as np
from scipy import special, interpolate
from .flow_constants import B0, LQ

HARLANDER_MASON_SHA256 = 'edcddcd22c8c5550a8e825822a8319ad713a13ed2542035b4407de4047e771f1'
HARLANDER_MASON_SOURCE = 'Robert V. Harlander and Robert H. Mason, arXiv:2512.19613v1, ancillary DataFile.py'

@lru_cache(None)
def mass_quadrature(order=96):
    x, wx = np.polynomial.legendre.leggauss(order)
    x, wx = (x+1)/2, wx/2
    y, wy = special.roots_laguerre(order)
    return x, wx, y, wy


def omega_fast(z, order=96):
    x, wx, y, wy = mass_quadrature(order)
    xx = x*(1-x)
    return float(-6 * np.sum((wy*y)[:, None] * (wx*xx)[None, :]
                            * np.log1p(2*z/(y[:, None]*xx[None, :]))))

def mass_shape_derivative(z):
    x,wx,y,wy=mass_quadrature(96);xx=x*(1-x)
    return float(-12*np.sum((wy*y)[:,None]*(wx*xx)[None,:]/(y[:,None]*xx[None,:]+2*z)))


class Coefficients:
    def __init__(self,path):
        self.path=Path(path)
        if not self.path.exists():raise FileNotFoundError('Author ancillary DataFile.py is required for massive NNLO')
        # Read numeric array literals only, never execute a downloaded module.
        # Appendix A describes e...RSOS, but the official ancillary uses e...OS
        # for energy (which has no ringed fermion field). Accept either complete
        # naming convention, explicitly record it, and never execute the file.
        energy=('e100','e101','e110','e111','e200','e201','e202',
                'e210','e211','e212','e220','e221','e222','e100p')
        wanted={'m2tE'}|{k+s for k in energy for s in ('OS','RSOS')};raw={}
        contents = self.path.read_bytes()
        for node in ast.parse(contents).body:
            if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):continue
            name=node.targets[0].id
            if name not in wanted:continue
            value=node.value
            if isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute) and value.func.attr=='array' and len(value.args)==1:
                value=value.args[0]
            raw[name]=np.asarray(ast.literal_eval(value),float)
        suffixes=[s for s in ('OS','RSOS') if all(k+s in raw for k in ('e100','e200','e201'))]
        if len(suffixes)!=1 or 'm2tE' not in raw:raise ValueError('Missing or ambiguous named energy arrays')
        self.source_suffix=suffixes[0];self.original_arrays=raw
        arrays={'m2tE':raw['m2tE'],**{k+'RSOS':raw[k+self.source_suffix] for k in ('e100','e200','e201')}}
        grid=arrays['m2tE']
        if grid.ndim!=1 or len(grid)!=200 or np.any(grid<=0) or np.any(np.diff(grid)<=0):raise ValueError('Unexpected ancillary energy grid')
        for name,x in arrays.items():
            if x.shape!=grid.shape or not np.isfinite(x).all():raise ValueError('Invalid coefficient array '+name)
        self.grid=grid;self.arrays=arrays
        self.interpolants={name:interpolate.PchipInterpolator(np.log(grid),x,extrapolate=False) for name,x in arrays.items() if name!='m2tE'}
        self.sha256=hashlib.sha256(contents).hexdigest()
        # e100 contains one massive flavor and no additional light flavors.
        # Compare to an independent exact NLO integral, not table self-consistency.
        b01=11-2/3;k11=8*(.045741114*3+.001888798*.5)
        expected=np.array([4*np.pi*k11-b01*LQ-(2/3)*omega_fast(z) for z in grid])
        self.nlo_max_difference=float(max(abs(expected-arrays['e100RSOS'])))
        if self.nlo_max_difference>3e-3:raise ValueError('Ancillary NLO normalization disagrees with independent formula')

    def e20(self,z):
        if not self.grid[0]<=z<=self.grid[-1]:raise ValueError('Charm m²t outside ancillary coefficient support')
        return float(self.interpolants['e200RSOS'](np.log(z))+3*self.interpolants['e201RSOS'](np.log(z))
                     +9*(-20/81+2*np.pi**2/27))
