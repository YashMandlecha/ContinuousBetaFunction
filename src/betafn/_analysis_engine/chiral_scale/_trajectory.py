"""Finite-domain, data-anchored Nf=4 running and SFTX mass corrections.

Sources. Finite integral of the measured beta function, I(u) = ∫ dv/β(v), and its use to place
t0: docs/chiral-scale.md. Nf = 4 MS-bar running and mass anomalous dimension: RunDec,
Chetyrkin, Kühn and Steinhauser, Comput. Phys. Commun. 133 (2000) 43,
arXiv:hep-ph/0004189, Eqs. 7–8, through theory/flow_constants.py. SFTX massive energy
corrections: Harlander and Mason, arXiv:2512.19613, JHEP 05 (2026) 245,
https://doi.org/10.1007/JHEP05(2026)245, Eqs. 30, 42–47, through theory/flow_matching.py.
"""
import numpy as np
from scipy import integrate
from scipy.interpolate import CubicSpline
from ._constants import TREF, U0, LIGHT_OVER_STRANGE, MC, RATIO
from ..theory.flow_constants import HBARC_GEV_FM
from ..theory.flow_matching import (SmoothShape, SmoothRunning, smooth_shape,
    smooth_running, finite_anchor, massive_energy_correction)
from ..theory.flow_operators import MATCHED_FAMILIES, invariant_coefficients



class Trajectory:
    """Internal finite integral and massive identity coefficient.

    Every integral and the perturbative anchor use one supplied beta curve.
    No ultraviolet scale parameter or threshold matching is constructed.
    """

    def __init__(self, beta, table, xi=2., anchor=4., refinement=1, order=2,
                 mc=MC, ratio=RATIO):
        self.curve=beta.mean;self.domain=beta.domain;self.anchor=anchor;self.xi=xi
        self.table=table;self.shape=smooth_shape(refinement);self.order=order
        self.mc=mc;self.ratio=ratio
        if order not in (1,2):raise ValueError('supported massive orders are NLO=1 and one-heavy NNLO=2')
        if order==2 and table is None:raise ValueError('one-heavy NNLO requires an explicit coefficient table')
        if not self.domain[0]<=anchor<=self.domain[1]:raise ValueError('matching anchor outside beta domain')
        grid=np.linspace(*self.domain,6000*refinement+1)
        if np.any(self.curve(grid)>=0):raise ValueError('nonnegative beta on the integration path')
        vals=np.zeros(len(grid))
        for end,ix in [(self.domain[0],grid<=U0),(self.domain[1],grid>U0)]:
            sol=integrate.solve_ivp(lambda u,y:1/float(self.curve(u)),(U0,end),[0.],method='DOP853',
                rtol=3e-13,atol=2e-14,max_step=.03/refinement,dense_output=True)
            if not sol.success:raise ValueError('massless integral failed')
            vals[ix]=sol.sol(grid[ix])[0]
        self.I=CubicSpline(grid,vals,extrapolate=False)
        self.invI=CubicSpline(vals[::-1],grid[::-1],extrapolate=False)
        self.Istar=float(self.I(anchor))
        self.rg=smooth_running(refinement,order)
        self.L,self.e1,self.e2,self.astar=finite_anchor(anchor,xi,order,self.rg.amax)
        self.Rstar=float(self.rg.R(np.log(self.astar)))

    def bounds(self,times):
        lower=max(np.log(max(times))+float(self.I(self.domain[1])),
                  np.log(max(times))+self.rg.cap-self.Rstar+self.Istar)
        upper=min(np.log(.2),np.log(min(times))+float(self.I(self.domain[0])))
        if lower+2e-5>=upper:raise ValueError('no supported t0 search interval')
        return lower+1e-5,upper

    def mass(self,logt0,times,istar=None,mc=None,ratio=None,kind='full'):
        if kind!='full':raise ValueError('mass correction requires the full mass shape')
        mc=self.mc if mc is None else mc;ratio=self.ratio if ratio is None else ratio
        times=np.asarray(times)
        istar=self.Istar if istar is None else istar
        common=self.Rstar+logt0-istar
        a=self.rg.coupling(common-np.log(times))
        a3=float(self.rg.coupling(common+np.log(72/(self.xi*HBARC_GEV_FM)**2)))
        return massive_energy_correction(a,a3,times,mc=mc,ratio=ratio,
            light_over_strange=LIGHT_OVER_STRANGE,xi=self.xi,order=self.order,
            rg=self.rg,shape=self.shape,table=self.table,logarithm=self.L)

    def parts(self,logt0,times,family='D4D6',wilson=0,**kw):
        chi=self.invI(logt0-np.log(times))
        if not np.isfinite(chi).all():raise ValueError('massless path leaves the declared domain')
        m=self.mass(logt0,times,**kw);x=np.asarray(times)/TREF
        if family in MATCHED_FAMILIES:
            gluon,quark=invariant_coefficients(m['alpha']/np.pi,self.L,wilson)
            cols=[x*x*gluon,x*x*quark]
            if family in ('D4mixD6','D4mixD6D8'):cols.append(x**3)
            if family=='D4mixD6D8':cols.append(x**4)
            return chi,m,np.column_stack(cols)
        cols=[x*x]
        if family in ('D4D6','D4D6D8','D4logD6'):cols.append(x**3)
        if family=='D4D6D8':cols.append(x**4)
        if family=='D4logD6':cols.append(x*x*m['alpha']/np.pi)
        X=np.column_stack(cols)
        if wilson:
            X[:,0]*=invariant_coefficients(m['alpha']/np.pi,self.L,wilson)[0]
        return chi,m,X
