"""Finite-order SFTX running, massive energy shapes and GF/MSbar anchor.

SU(3), nf=4. a=alpha_s/(4*pi); mu=xi/sqrt(8t). Sources:
Artz et al., arXiv:1905.00882v2 Eqs. (74)-(75) (massless energy);
Harlander--Mason, arXiv:2512.19613 and ancillary DataFile.py (one-heavy
energy at NNLO); Chetyrkin et al., hep-ph/0004189 Eqs. (7)-(8) (mass RG).
The one-loop pole-to-MSbar mass conversion is expanded at fixed order.
Light flavours are NLO; mixed heavy/light NNLO mass terms are not included.
These primitives preserve the order of the original finite-anchor analysis;
they are distinct from the five-loop high-energy MSbar evolution.
"""
from functools import lru_cache
import numpy as np
from scipy import integrate
from scipy.interpolate import CubicSpline
from .flow_constants import HBARC_GEV_FM, B0, B1, B2, G0, G1, C10, C20
from .flow_energy import omega_fast, mass_shape_derivative

class SmoothShape:
    def __init__(self, refinement=1):
        z=np.geomspace(1e-10,1e4,4096*refinement+1)
        self.logomega=CubicSpline(np.log(z),np.log([-omega_fast(v) for v in z]),extrapolate=False)
        self.logderivative=CubicSpline(np.log(z),np.log([-mass_shape_derivative(v) for v in z]),extrapolate=False)
    def __call__(self,z):
        result=-np.exp(self.logomega(np.log(z)))
        if not np.isfinite(result).all():raise ValueError('mass shape outside interpolation support')
        return result
    def derivative(self,z):
        result=-np.exp(self.logderivative(np.log(z)))
        if not np.isfinite(result).all():raise ValueError('mass derivative outside interpolation support')
        return result

class SmoothRunning:
    def __init__(self,refinement=1,order=2):
        self.amin=1e-5;self.amax=1/(4*np.pi)
        def rhs(x,y):
            a=np.exp(x);poly=B0+B1*a+(B2*a*a if order==2 else 0)
            return [-1/(a*poly),(G0+(G1*a if order==2 else 0))/poly]
        x0=np.log(.02);grid=np.linspace(np.log(self.amin),np.log(self.amax),6000*refinement+1)
        values=np.zeros((2,len(grid)))
        for end,ix in [(grid[0],grid<=x0),(grid[-1],grid>x0)]:
            sol=integrate.solve_ivp(rhs,(x0,end),[0.,0.],method='DOP853',rtol=3e-13,atol=2e-14,
                                    max_step=.03/refinement,dense_output=True)
            if not sol.success:raise ValueError('finite RG primitive integration failed')
            values[:,ix]=sol.sol(grid[ix])
        self.R=CubicSpline(grid,values[0],extrapolate=False)
        self.H=CubicSpline(grid,values[1],extrapolate=False)
        self.inverse=CubicSpline(values[0,::-1],grid[::-1],extrapolate=False)
        self.cap=float(self.R(np.log(self.amax)))
    def coupling(self,value):
        result=np.exp(self.inverse(value))
        if not np.isfinite(result).all():raise ValueError('running leaves declared alpha<=1 interval')
        return result


@lru_cache(None)
def smooth_running(refinement=1, order=2):
    return SmoothRunning(refinement, order)


@lru_cache(None)
def smooth_shape(refinement=1):
    return SmoothShape(refinement)


def finite_anchor(anchor, xi, order, maximum_a):
    """Perturbatively connected GF u -> MSbar a at a finite reference."""
    L=np.euler_gamma+np.log(xi*xi/4)
    e1=C10+B0*L
    e2=C20+(B1+2*B0*C10)*L+B0*B0*L*L
    roots=np.roots([e2 if order==2 else 0,e1,1.,-anchor/(16*np.pi**2)])
    positive=[r.real for r in roots if abs(r.imag)<1e-12 and 0<r.real<maximum_a
              and 1+2*e1*r.real+(3*e2*r.real*r.real if order==2 else 0)>0]
    if not positive:raise ValueError('no perturbatively connected finite matching root')
    return L,e1,e2,min(positive)


def massive_energy_correction(a, a3, times, *, mc, ratio, light_over_strange,
                              xi, order, rg, shape, table, logarithm):
    """Massive-minus-massless GF coupling, with matched running quark masses."""
    massratio=np.exp(rg.H(np.log(a))-rg.H(np.log(a3)))
    charm=mc*massratio
    masses=np.array([charm,charm/ratio,charm/ratio*light_over_strange,charm/ratio*light_over_strange])
    z=times[None,:]*(masses/HBARC_GEV_FM)**2
    d1=-(2/3)*shape(z)
    nlo=16*np.pi**2*a*a*d1.sum(axis=0)
    if order==2:
        dm=16/3+4*np.log(xi**2/(8*z[0]))
        conversion=2*dm*z[0]*(-2/3)*shape.derivative(z[0])
        d2=table.e20_vector(z[0])-C20+conversion+2*B0*d1[0]*logarithm
        nnlo=16*np.pi**2*a**3*d2
    else:nnlo=np.zeros(len(times))
    return dict(delta=nlo+nnlo,alpha=4*np.pi*a,alpha3=float(4*np.pi*a3),mc=charm,
                z_charm=z[0],mass_nlo=nlo,mass_nnlo=nnlo)
