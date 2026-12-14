"""Reference-scale ratios from a continuous, correlated beta curve.

w0: Borsanyi et al., DOI 10.1007/JHEP09(2012)010, Sec. 2.
For u=128*pi²*t²<E>/(3*(Nc²-1)) and beta=-t du/dt,
-beta(u_w)=u0 and log(w0/sqrt(t0))=-1/2 integral(u0,u_w) du/beta.
The moving endpoint uses the implicit-root delta method, retaining its
covariance with the whole integral. No Lambda normalization is calculated.
"""
from __future__ import annotations
from dataclasses import dataclass,field
from typing import Protocol
import warnings
import gvar as gv
import numpy as np
from scipy.optimize import brentq
from .scales import ScaleExtractionError


class ContinuumScaleCurve(Protocol):
    @property
    def domain(self) -> tuple[float,float]: ...
    @property
    def pole_free_domain(self) -> tuple[float,float] | None: ...
    def evaluate(self,coupling: float | np.ndarray,*,extrapolate: bool = False) -> np.ndarray: ...


@dataclass(frozen=True)
class ContinuumReferenceScales:
    threshold: float = .3
    extrapolate: bool = False
    coupling_range: tuple[float,float] | None = None
    margin_sigma: float = 3.
    tolerance: float = 1e-8
    verbosity: int = 0
    production: bool | str = False
    _production_origin: str | None = None

    def __post_init__(self) -> None:
        from .production import validate_production_selector
        validate_production_selector(self.production)
        if (not np.isfinite(self.threshold) or self.threshold<=0
                or not isinstance(self.extrapolate,bool)
                or not np.isfinite(self.margin_sigma) or self.margin_sigma<=0
                or not np.isfinite(self.tolerance) or not 0<self.tolerance<.01
                or type(self.verbosity) is not int or self.verbosity not in (0,1,2)):
            raise ScaleExtractionError('invalid continuum reference-scale configuration')
        if self.coupling_range is not None:
            interval=tuple(float(v) for v in self.coupling_range)
            if len(interval)!=2 or not np.isfinite(interval).all() or not 0<interval[0]<interval[1]:
                raise ScaleExtractionError('coupling_range requires two ordered positive finite bounds')
            object.__setattr__(self,'coupling_range',interval)

    def report(self) -> str:
        return '\n'.join(('Continuum reference-scale configuration',
            f'energy-density threshold={self.threshold:g}; extrapolate={self.extrapolate}',
            f'search interval={self.coupling_range or "declared curve domain"}; '
            f'upper margin target={self.margin_sigma:g} propagated SD',
            f'gvar integration tolerance={self.tolerance:g}; verbosity={self.verbosity}',
            'beta=-t du/dt; -beta(g²(w0²))=g²(t0); output w0/sqrt(t0).',
            'Definition: https://doi.org/10.1007/JHEP09(2012)010, Sec. 2.'))

    def run(self,curve: ContinuumScaleCurve,*,nc: int = 3) -> ContinuumReferenceScaleResult:
        if self.production:
            raise ScaleExtractionError('resolve production scale extraction through RunningCoupling')
        if type(nc) is not int or nc<2:
            raise ScaleExtractionError('Nc must be an integer >= 2')
        reference=128*np.pi**2*self.threshold/(3*(nc*nc-1))
        support=curve.pole_free_domain if self.extrapolate else curve.domain
        if support is None:
            raise ScaleExtractionError('continuation needs a recorded pole-free domain')
        lower,upper=self.coupling_range or (max(curve.domain[0],np.finfo(float).eps),support[1])
        if lower<support[0] or upper>support[1] or not lower<reference<upper:
            raise ScaleExtractionError('search interval must contain the t0 coupling and lie in the declared domain')
        if self.verbosity:
            print(f'[Continuum scales] searching [{lower:g}, {upper:g}]; '
                  f'extrapolation={self.extrapolate}; beta=-t du/dt',flush=True)
        def beta(u: float | np.ndarray) -> np.ndarray:
            return np.asarray(curve.evaluate(u,extrapolate=self.extrapolate))
        def residual(u: float) -> float:
            return float(gv.mean(beta(u)))+reference
        grid=np.linspace(lower,upper,257)
        values=np.asarray(gv.mean(beta(grid)),dtype=float)+reference
        changes=np.flatnonzero((values[:-1]>0)&(values[1:]<=0))
        if len(changes)!=1 or np.any((values[:-1]<0)&(values[1:]>0)):
            raise ScaleExtractionError('need one unambiguous downward beta crossing in the search interval')
        i=int(changes[0]);root=float(brentq(residual,grid[i],grid[i+1],xtol=self.tolerance))
        step=min(np.cbrt(np.finfo(float).eps)*max(1.,root),(root-lower)/3,(upper-root)/3)
        if step<=0:
            raise ScaleExtractionError('scale crossing lies on the search boundary')
        slope=(residual(root+step)-residual(root-step))/(2*step)
        if not np.isfinite(slope) or slope>=0:
            raise ScaleExtractionError('scale crossing must have finite negative beta slope')
        at_root=beta(root).item()
        crossing=root-(at_root-gv.mean(at_root))/slope
        path=np.linspace(min(root,reference),max(root,reference),129)
        if np.any(np.asarray(gv.mean(beta(path)))>=0):
            raise ScaleExtractionError('beta changes sign on the reference-scale integration path')
        def error(delta: object,value: object,change: object) -> float:
            return max(abs(float(gv.mean(delta))),float(gv.sdev(delta)))/max(
                1.,abs(float(gv.mean(value))),float(gv.sdev(value)),
                abs(float(gv.mean(change))),float(gv.sdev(change)))
        integral=gv.ode.Integrator(deriv=lambda u,_y:-.5/beta(u).item(),tol=self.tolerance,
                                  maxstep=10000,delta=error)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            try:
                logratio=integral(0.,interval=(reference,root))
            except (Warning,RuntimeError,OverflowError,FloatingPointError):
                raise ScaleExtractionError('reference-scale integral did not converge') from None
        # Leibniz endpoint term. The root and integrand share their GVar ancestors.
        logratio=logratio-.5/float(gv.mean(at_root))*(crossing-root)
        ratio=gv.exp(logratio)
        if not np.isfinite(float(gv.mean(ratio))) or not np.isfinite(float(gv.sdev(ratio))):
            raise ScaleExtractionError('non-finite reference-scale estimate')
        sd=float(gv.sdev(crossing))
        margin=(upper-root)/sd if sd>0 else float('inf')
        result=ContinuumReferenceScaleResult(self,curve,reference,crossing,ratio,float(slope),
                                            (lower,upper),float(margin))
        if self.verbosity:
            print(f'[Continuum scales] w0/sqrt(t0)={ratio}; g²(w0²)={crossing}; '
                  f'upper room={margin:.3g} propagated SD',flush=True)
        return result


@dataclass(frozen=True)
class ContinuumReferenceScaleResult:
    configuration: ContinuumReferenceScales
    source: ContinuumScaleCurve = field(repr=False,compare=False)
    t0_coupling: float
    w0_coupling: gv.GVar
    w0_over_sqrt_t0: gv.GVar
    crossing_slope: float
    search_interval: tuple[float,float]
    upper_margin_sd: float

    @property
    def has_requested_margin(self) -> bool:
        return self.upper_margin_sd>=self.configuration.margin_sigma

    def report(self) -> str:
        return '\n'.join(('Continuum reference-scale ratio',
            f'convention: beta=-t du/dt; energy-density threshold={self.configuration.threshold:g}',
            f'g²(t0)={self.t0_coupling:.9g}; g²(w0²)={self.w0_coupling}',
            f'w0/sqrt(t0)={self.w0_over_sqrt_t0}',
            f'measured support={self.source.domain}; search={self.search_interval}; '
            f'pole-free domain={self.source.pole_free_domain}',
            f'upper margin={self.upper_margin_sd:.4g} propagated SD; '
            f'requested {self.configuration.margin_sigma:g}; sufficient={self.has_requested_margin}',
            'Implicit-root and moving-endpoint propagation retain source covariance.',
            'Conditional local uncertainty; pole freedom alone does not validate a distant extrapolation.',
            'w0 definition: https://doi.org/10.1007/JHEP09(2012)010, Sec. 2.',
            'Pole-free construction: https://doi.org/10.1137/24M1632139, Sec. 3.'))
