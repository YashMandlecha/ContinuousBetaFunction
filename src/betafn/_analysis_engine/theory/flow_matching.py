"""Finite-order SFTX running, massive energy shapes and GF/MSbar anchor.

SU(3), nf=4. a=alpha_s/(4*pi); mu=xi/sqrt(8t). Sources:
Artz et al., arXiv:1905.00882v2 Eqs. (74)-(75) (massless energy);
Harlander--Mason, arXiv:2512.19613 and ancillary DataFile.py (single massive
flavour energy at NNLO, nl=3); Chetyrkin et al., hep-ph/0004189 Eqs. (7)-(8)
(mass RG). The one-loop pole-to-MSbar mass conversion is expanded at fixed order.
NNLO (since 19 Dec 2026): D2 for c, s, u, d and the mixed pair terms D11 of the
strategy note (Bazavov, Mandlecha, Peterson, Eqs. 6 and 8).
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


def massive_polarization(rho):
    """Delta Pi(y,z) = 4 int_0^1 dx x(1-x) ln(1 + rho/(x(1-x))), rho = 2z/y.

    Massive minus massless one-loop quark vacuum polarization (strategy note,
    Eq. 8), with y = 2tk^2 and z = t m^2, in the normalization where the NLO
    coefficient is D1(z) = int_0^inf dy y e^{-y} Delta Pi (equal to
    -(2/3)*omega(z) used below). Closed form written without cancellations for
    small rho; for rho >= 1e3 the convergent series in x(1-x)/rho is used.
    """
    rho=np.asarray(rho,float)
    if np.any(~np.isfinite(rho)) or np.any(rho<=0):raise ValueError('polarization needs positive finite m^2/k^2')
    result=np.empty(rho.shape)
    large=rho>=1e3
    r=rho[~large];v=np.sqrt(1+4*r)
    result[~large]=4*(r/6*np.log(r)*(2*v-4/(v+1))+2*r/3+(1-2*r)*v/3*np.log1p(2*r/(v+1)))
    r=rho[large]
    # int x(1-x) ln(x(1-x)) = -5/18; int x^(n+1)(1-x)^(n+1) = B(n+2,n+2).
    result[large]=4*(np.log(r)/6+5/18+1/(30*r)-1/(280*r*r)+1/(1890*r**3))
    return result


# Trapezoid nodes in s=ln y for int_0^inf dy y e^{-y} f(y): the integrand
# e^{2s-e^s} f is analytic in s and decays super-exponentially at both ends,
# so the rule converges exponentially (checked against adaptive quadrature).
# Analytic strip ~pi/2 wide: error ~exp(-pi^2/h) < 1e-30 for h=1/8; the
# neglected tails are below e^-52 of the integrand scale.
_POLARIZATION_STEP=.125
_POLARIZATION_LOGY=np.arange(-26.,4.2+1e-12,_POLARIZATION_STEP)
_POLARIZATION_Y=np.exp(_POLARIZATION_LOGY)
_POLARIZATION_WEIGHT=_POLARIZATION_STEP*np.exp(2*_POLARIZATION_LOGY-_POLARIZATION_Y)


def mixed_mass_sum(z):
    """Sum over flavour pairs q<r of D11(z_q,z_r) = 2 int dy y e^{-y} dPi_q dPi_r.

    z has shape (flavours, times). At O(alpha^3) two different quark loops can
    only enter E(t) as a chain of two polarization insertions in the single
    gluon propagator, so with every single-flavour NNLO coefficient computed
    with the other flavours massless (Harlander--Mason nl=3), these cross terms
    complete the massive NNLO coefficient. Scheme conversions start one order
    higher for them.
    """
    z=np.asarray(z,float)
    pol=massive_polarization(2*z[...,None]/_POLARIZATION_Y)
    total=pol.sum(axis=0)
    return (total*total-(pol*pol).sum(axis=0))@_POLARIZATION_WEIGHT


def massive_energy_correction(a, a3, times, *, mc, ratio, light_over_strange,
                              xi, order, rg, shape, table, logarithm):
    """Massive-minus-massless GF coupling, with matched running quark masses.

    NLO: sum of D1 over c, s, u, d. NNLO (order=2): D2 for every flavour
    (charm and strange from the Harlander--Mason table, u and d from its matched
    small-mass continuation) plus the mixed pair terms D11 (mixed_mass_sum).
    """
    massratio=np.exp(rg.H(np.log(a))-rg.H(np.log(a3)))
    charm=mc*massratio
    masses=np.array([charm,charm/ratio,charm/ratio*light_over_strange,charm/ratio*light_over_strange])
    z=times[None,:]*(masses/HBARC_GEV_FM)**2
    d1=-(2/3)*shape(z)
    nlo=16*np.pi**2*a*a*d1.sum(axis=0)
    if order==2:
        # One-loop pole -> MSbar(mu) conversion of each quark mass, then the
        # alpha(mu_HM) -> alpha(mu) conversion of the NLO term (both per flavour).
        dm=16/3+4*np.log(xi**2/(8*z))
        conversion=2*dm*z*(-2/3)*shape.derivative(z)
        d2=table.e20_extended(z)-C20+conversion+2*B0*d1*logarithm
        mixed=mixed_mass_sum(z)
        charm_nnlo=16*np.pi**2*a**3*d2[0]
        light_nnlo=16*np.pi**2*a**3*d2[1:].sum(axis=0)
        mixed_nnlo=16*np.pi**2*a**3*mixed
        nnlo=charm_nnlo+light_nnlo+mixed_nnlo
    else:
        charm_nnlo=light_nnlo=mixed_nnlo=nnlo=np.zeros(len(times))
    return dict(delta=nlo+nnlo,alpha=4*np.pi*a,alpha3=float(4*np.pi*a3),mc=charm,
                z_charm=z[0],mass_nlo=nlo,mass_nnlo=nnlo,mass_nnlo_charm=charm_nnlo,
                mass_nnlo_light=light_nnlo,mass_nnlo_mixed=mixed_nnlo)
