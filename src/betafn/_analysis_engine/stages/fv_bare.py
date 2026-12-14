"""Experimental direct bare-coupling model for the leading FV amplitude.

The mean remains u_bL = g_b + s_b (Lref/L)^4. s_b is a proper Gaussian
regression in the known ratio g0²/g0ref² = beta_ref/beta; no uncertain
intercept is used as an abscissa. This is a proposed statistical model,
not a derived higher-order finite-volume calculation. Source normalization,
Bartlett long-run covariance and ordered chiral/volume targets are unchanged.

Gaussian coefficient integration is evaluated through augmented QR. Evidence
is the normalized likelihood of slope contrasts after eliminating the common
flat intercept coordinates. It is conditional on the supplied covariance;
evidences across correlated flow times MUST NOT be multiplied. Cross-time
output covariance uses one declared coefficient-prior realization shared over
time, and the full propagated data covariance: this is a modular smoother,
NOT the joint posterior conditioned on every time simultaneously.

Sources: production volume definition in stages/iv.py; Gaussian convolution
identity under the stated proper prior; covariance/quality conventions in
fitting/covariance.py (Bruno--Sommer, arXiv:2209.14188). QR and the direct
bare-coupling basis, prior scales and modular time convention are toolkit
prototype choices. No Bayesian covariance-estimation correction is claimed.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_triangular
from ..core.errors import ConfigurationError


@dataclass(frozen=True)
class BareCouplingSlope:
    """Proper Gaussian leading FV slope model; opt-in via IV.slope_model.

    The prior is defined in coupling units at Lref=32, tau=4 and beta_ref=10.
    Its width is fixed external configuration, never estimated from this data.
    The (tau/4)^2 envelope reflects the declared leading t²/L⁴ organization;
    it is a prior convention, not an exact FV amplitude prediction.
    """
    degree: int = 2
    coefficient_width: float = 0.1
    reference_bare: float = 10.
    reference_length: float = 32.
    reference_time: float = 4.
    minimum_couplings: int = 3
    decay: float = 1.

    def __post_init__(self):
        if isinstance(self.degree, bool) or not isinstance(self.degree, int) or not 0 <= self.degree <= 8:
            raise ConfigurationError('bare-coupling degree must be an integer from 0 to 8')
        if isinstance(self.minimum_couplings, bool) or not isinstance(self.minimum_couplings,int) or self.minimum_couplings < 2:
            raise ConfigurationError('minimum_couplings must be at least two')
        for name in ('coefficient_width','reference_bare','reference_length','reference_time','decay'):
            if not np.isfinite(getattr(self,name)) or getattr(self,name) <= 0:
                raise ConfigurationError(f'{name} must be finite and positive')

    @property
    def trend_powers(self):
        return tuple(range(2, self.degree+3))

    def design(self, bare):
        bare=np.asarray(bare,float)
        if bare.ndim != 1 or not np.all(np.isfinite(bare)) or np.any(bare <= 0):
            raise ConfigurationError('bare coupling labels must be positive and finite')
        q=self.reference_bare/bare
        # Known-coordinate polynomial; no automatic transfer of compactification.
        return q[:,None]**2*np.polynomial.legendre.legvander(q-1.,self.degree)

    def widths(self, time):
        if not np.isfinite(time) or time <= 0: raise ConfigurationError('flow time must be positive')
        return self.coefficient_width*(time/self.reference_time)**2*self.decay**np.arange(self.degree+1)

    def report(self):
        return (f'direct bare-coupling FV slope: degree {self.degree}, Gaussian coefficient width '
                f'{self.coefficient_width:g}, decay {self.decay:g}; q=beta_ref/beta, beta_ref={self.reference_bare:g}; '
                f'Lref={self.reference_length:g}, tau_ref={self.reference_time:g}; '
                'conditional slope-contrast evidence; modular across flow time (not full joint Bayesian evidence)')


@dataclass(frozen=True)
class GaussianSlopePosterior:
    mean: np.ndarray
    covariance: np.ndarray
    response: np.ndarray
    prior_loading: np.ndarray
    log_evidence: float
    coefficient_mean: np.ndarray
    coefficient_covariance: np.ndarray
    chi2: float
    expected_chi2: float
    q_value: float
    loo_z: np.ndarray
    effective_parameters: float


def gaussian_slope_posterior(y, variance, design, widths):
    """Analytic Gaussian regression on independent ensemble slope contrasts.

    For independent ensembles, each own (intercept,slope) GLS estimate is a
    sufficient statistic for a flat intercept. This fits the slope likelihood
    only; unpooled within-volume residual information is retained separately.
    Stable augmented QR avoids subtraction of nearly equal covariances.
    """
    from scipy.stats import chi2 as chi2_distribution
    y=np.asarray(y,float);v=np.asarray(variance,float);X=np.asarray(design,float);w=np.asarray(widths,float)
    if y.ndim!=1 or v.shape!=y.shape or X.ndim!=2 or X.shape[0]!=len(y) or w.shape!=(X.shape[1],):
        raise ConfigurationError('inconsistent Gaussian slope regression shapes')
    if not all(np.all(np.isfinite(a)) for a in (y,v,X,w)) or np.any(v<=0) or np.any(w<=0):
        raise ConfigurationError('Gaussian slope inputs must be finite with positive variances and widths')
    n,k=X.shape;sd=np.sqrt(v);Z=X*w;A=Z/sd[:,None]
    Q,R=np.linalg.qr(np.r_[A,np.eye(k)],mode='reduced')
    B=solve_triangular(R,Q[:n].T,lower=False)
    a=B@(y/sd);U=solve_triangular(R,np.eye(k),lower=False)
    coefficient_mean=w*a;coefficient_covariance=w[:,None]*(U@U.T)*w[None,:]
    response=(Z@B)/sd[None,:]
    # Posterior covariance = propagated data term + prior-source term exactly.
    prior_loading=Z@U@U.T
    covariance=(Z@U)@(Z@U).T
    residual=(y-Z@a)/sd
    H=A@B
    E=float(n-2*np.trace(H)+np.sum(H*H))
    statistic=float(residual@residual)
    spectrum=np.linalg.eigvalsh((np.eye(n)-H)@(np.eye(n)-H).T)
    # Deterministic moment-matched tail, explicitly approximate for a smoother.
    # Exact spectral Monte Carlo calibration is available to the study driver.
    variance_loss=float(2*np.sum(spectrum**2));dof=2*E*E/variance_loss if variance_loss>0 else 0.
    q=float(chi2_distribution.sf(statistic*dof/E,dof)) if E>0 and dof>0 else float('nan')
    # Evidence via determinant lemma, positive quadratic (no cancelling yTy).
    quad=float(residual@residual+a@a)
    logdet=float(np.log(v).sum()+2*np.log(np.abs(np.diag(R))).sum())
    logz=-.5*(n*np.log(2*np.pi)+logdet+quad)
    q=float(chi2_distribution.sf(quad,n))  # exact prior-predictive tail for this Gaussian model
    # Exact Gaussian leave-one-out predictive residual from marginal precision.
    # I-H is well-conditioned as a covariance precision after noise scaling;
    # evaluate its diagonal from posterior terms, not an empirical covariance inverse.
    precision_diag=(1-np.sum((A@U)**2,axis=1))/v
    loo=(residual/sd)/np.sqrt(np.maximum(precision_diag,np.finfo(float).tiny))
    return GaussianSlopePosterior(Z@a,covariance,response,prior_loading,logz,
                                  coefficient_mean,coefficient_covariance,statistic,E,q,loo,float(np.trace(H)))


def direct_points(y,C,u,bare,configuration,time):
    from .fv_pooling import _gls,_PooledPoints
    own=[_gls(a,b,c) for a,b,c in zip(y,C,u)]
    shat=np.array([x[0][1] for x in own]);v=np.array([x[1][1,1] for x in own])
    X=configuration.design(bare)
    post=gaussian_slope_posterior(shat,v,X,configuration.widths(time))
    offsets=np.cumsum([0,*map(len,y)]);n=len(y);N=offsets[-1]
    G=np.zeros((n,N));S=np.zeros((n,N))
    for j,f in enumerate(own): G[j,offsets[j]:offsets[j+1]]=f[2][0];S[j,offsets[j]:offsets[j+1]]=f[2][1]
    loading=np.array([x[1][0,1]/x[1][1,1] for x in own])
    intercept=G+loading[:,None]*((post.response-np.eye(n))@S)
    slope=post.response@S
    # Same coefficient coordinates across time: never rotate a separately
    # factored posterior at each time (that changes cross-time covariance).
    R=post.prior_loading
    within=sum(x[3] for x in own)
    return _PooledPoints(intercept,slope,R,loading,0.,float(within+post.chi2)),post
