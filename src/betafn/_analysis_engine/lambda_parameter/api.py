"""Configuration-driven, blinded Lambda integration with regional covariance.

Hasenfratz et al., DOI 10.1103/PhysRevD.108.014502, Eq. (2), divided by two
in logarithmic form for Lambda/mu rather than Lambda^2/mu^2. beta=-t du/dt.
The beta curve itself supplies the UV continuation; no effective-four-loop fit.
Integration uses gvar.ode.Integrator (adaptive Runge--Kutta) with shared GVars.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, TYPE_CHECKING
import json
import math
import warnings
import gvar as gv
import numpy as np
from ..fitting.source_covariance import source_covariance
from .beta import BetaCombination, CombinedBeta, ContinuumBetaFunctions, LambdaError
from .blinding import BlindedValue, PersistentBlind
from .schemes import LambdaMatching, LambdaScheme
if TYPE_CHECKING:
    from ..stages.continuum_scales import ContinuumReferenceScaleResult
    from .reference import W0LambdaResult


@dataclass(frozen=True)
class IntegrationRegion:
    name: str
    upper: float

    def __post_init__(self) -> None:
        if not isinstance(self.name,str) or not self.name.strip() or not np.isfinite(self.upper) or self.upper<=0:
            raise LambdaError('integration regions need a name and positive finite upper coupling')


@dataclass(frozen=True)
class RegionalContribution:
    name: str
    lower: float
    upper: float
    integral: Any
    running_ratio: Any | None


@dataclass(frozen=True)
class LambdaParameter:
    blind: PersistentBlind = field(repr=False,compare=False)
    beta: BetaCombination = field(default_factory=BetaCombination)
    regions: tuple[IntegrationRegion,...] = ()
    reference_coupling: float | None = None
    energy_density_target: float = .3
    tolerance: float = 1e-8
    maximum_steps: int = 10000
    verbosity: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.blind,PersistentBlind) or not isinstance(self.beta,BetaCombination):
            raise LambdaError('Lambda calculation requires an explicit persistent blind and beta combination')
        if (not np.isfinite(self.tolerance) or not 0<self.tolerance<.01
                or not np.isfinite(self.energy_density_target) or self.energy_density_target<=0
                or type(self.maximum_steps) is not int or self.maximum_steps<1
                or type(self.verbosity) is not int or self.verbosity not in (0,1,2)):
            raise LambdaError('invalid integration accuracy, step limit, reference definition or verbosity')
        if self.reference_coupling is not None and (not np.isfinite(self.reference_coupling) or self.reference_coupling<=0):
            raise LambdaError('reference coupling must be finite and positive')
        object.__setattr__(self,'regions',tuple(self.regions))
        if any(not isinstance(region,IntegrationRegion) for region in self.regions):
            raise LambdaError('regions must contain IntegrationRegion values')
        if len({region.name for region in self.regions})!=len(self.regions):
            raise LambdaError('region names must be distinct')

    def report(self) -> str:
        return '\n'.join(('Lambda-parameter configuration',
            f'Persistent blind ID={self.blind.identity}; protected quantity=sqrt(8t0)*Lambda_X',
            f'beta regions={self.beta}; integration regions={self.regions or "automatic three-region partition"}',
            f'gvar integration tolerance={self.tolerance:g}; max steps={self.maximum_steps}',
            'Universal one- and two-loop coefficients are exact in the ultraviolet input.',
            'Same-flavor GF/MSbar conversion preserves the same blind. No threshold matching.'))

    def run(self,functions: ContinuumBetaFunctions) -> LambdaResult:
        if not isinstance(functions,ContinuumBetaFunctions):
            raise LambdaError('pass correlated continuum functions or load their safe archive first')
        combined=self.beta.bind(functions)
        reference=(128*np.pi**2*self.energy_density_target/(3*(functions.nc**2-1))
                   if self.reference_coupling is None else self.reference_coupling)
        if reference>combined.domain[1]:
            raise LambdaError('reference coupling exceeds the measured full-range continuum domain')
        regions=self.regions
        if not regions:
            first=combined.ultraviolet.measured_domain[0]
            if not first<reference:
                raise LambdaError('reference must exceed measured UV boundary, or supply explicit regions')
            regions=(IntegrationRegion('PT extension',first),
                     IntegrationRegion('Intermediate',(first+reference)/2),
                     IntegrationRegion('Strong',reference))
        boundaries=(0.,*(r.upper for r in regions))
        if any(b<=a for a,b in zip(boundaries,boundaries[1:])) or not np.isclose(boundaries[-1],reference,rtol=2e-14,atol=0):
            raise LambdaError('regions must partition [0, reference coupling] in increasing order')
        if self.verbosity:
            print(f'[Lambda] {len(regions)} regions; transition={self.beta.transition}; blind ID={self.blind.identity}',flush=True)
        # Includes all joins/endpoints and logarithmically spaced UV points.
        probe=np.unique(np.r_[np.linspace(0,reference,129),np.geomspace(1e-8,min(1.,reference),33),
                              [u for u in self.beta.transition if u<reference]])
        combined.integrand(probe)
        contributions: list[RegionalContribution]=[]
        b0,b1=combined.ultraviolet.theory[:2]
        def prefactor(u: float) -> float:
            return -1/(2*b0*u)-b1/(2*b0*b0)*math.log(b0*u)
        steps=0
        for i,region in enumerate(regions):
            lower,upper=boundaries[i],boundaries[i+1]
            cuts=sorted({lower,upper,*[u for u in self.beta.transition if lower<u<upper]})
            integral: Any=0.
            for lo,hi in zip(cuts,cuts[1:]):
                integrator=gv.ode.Integrator(deriv=lambda u,_y:combined.integrand(u).item(),
                    tol=self.tolerance,maxstep=self.maximum_steps,delta=_integration_error)
                with warnings.catch_warnings():
                    warnings.simplefilter('error')
                    try:
                        integral=integral+integrator(0.,interval=(lo,hi))
                    except (RuntimeError,Warning,OverflowError,FloatingPointError):
                        raise LambdaError('gvar integral failed in a declared region; no normalization released') from None
                steps+=integrator.ngood+integrator.nbad
            # Running ratios are unblinded dimensionless scale ratios. The UV
            # normalization is not emitted as a factor whose product could
            # accidentally display the protected final normalization.
            ratio=None if lower==0 else gv.exp(prefactor(upper)-prefactor(lower)-integral)
            contributions.append(RegionalContribution(region.name,lower,upper,integral,ratio))
            if self.verbosity:
                print(f'[Lambda] {i+1}/{len(regions)} regions: {region.name} [{lower:.6g}, {upper:.6g}] complete',flush=True)
        logarithm=prefactor(reference)-sum(c.integral for c in contributions)
        protected=self.blind._apply_log(logarithm,scheme=LambdaScheme.GradientFlow.value)
        covariance=source_covariance(tuple(c.integral for c in contributions))
        covariance.setflags(write=False)
        result=LambdaResult(self,functions,combined,float(reference),tuple(contributions),protected,covariance,steps)
        if self.verbosity:
            print('[Lambda] complete; final GF/MSbar normalizations remain blinded',flush=True)
        return result


def _integration_error(error: Any, value: Any, change: Any) -> float:
    """Control the mean AND covariance response, including zero-mean integrals."""
    numerator=max(abs(float(gv.mean(error))),float(gv.sdev(error)))
    denominator=max(1.,abs(float(gv.mean(value))),float(gv.sdev(value)),
                    abs(float(gv.mean(change))),float(gv.sdev(change)))
    return numerator/denominator


@dataclass(frozen=True,repr=False)
class LambdaResult:
    configuration: LambdaParameter = field(repr=False)
    functions: ContinuumBetaFunctions = field(repr=False)
    beta: CombinedBeta = field(repr=False)
    reference_coupling: float
    regions: tuple[RegionalContribution,...]
    gradient_flow: BlindedValue
    regional_covariance: np.ndarray = field(repr=False,compare=False)
    integration_steps: int

    def __repr__(self) -> str:
        return f'LambdaResult(sqrt(8t0)*Lambda_GF={self.gradient_flow!r}, regions={len(self.regions)})'

    def value(self,scheme: LambdaScheme = LambdaScheme.GradientFlow) -> BlindedValue:
        scheme=LambdaScheme(scheme)
        factor=LambdaMatching(self.functions.nf,self.functions.nc).factor(LambdaScheme.GradientFlow,scheme)
        return self.gradient_flow.converted(factor,scheme.value)

    @cached_property
    def _gf_marginal(self):
        """Exact existing blinded-value variance through primary factors, once.

        This changes report/export cost only. Scientific GVars, regional
        covariance and integration are untouched; no independence assumption
        or reconstruction from marginal regional errors is used.
        """
        value=self.gradient_flow.value
        covariance=source_covariance((value,))
        return float(gv.mean(value)),float(np.sqrt(covariance[0,0]))

    def marginal_stats(self,scheme: LambdaScheme = LambdaScheme.GradientFlow):
        """Mean/SD for display; same fixed scheme factor and existing blind."""
        factor=LambdaMatching(self.functions.nf,self.functions.nc).factor(LambdaScheme.GradientFlow,LambdaScheme(scheme))
        mean,sd=self._gf_marginal
        return mean*factor,sd*factor

    def at_w0(self,scales: ContinuumReferenceScaleResult) -> W0LambdaResult:
        """Reuse this blind and the common beta ancestry at the derived w0 scale."""
        from .reference import W0LambdaResult
        return W0LambdaResult(self,scales)

    @property
    def fractional_error(self) -> float:
        """Relative uncertainty is invariant under the persistent blind."""
        return float(np.sqrt(np.sum(self.regional_covariance)))

    @property
    def variance_allocations(self) -> tuple[float,...]:
        """Cov(I_i,sum_j I_j); sums to total log variance, may be negative."""
        return tuple(float(v) for v in np.sum(self.regional_covariance,axis=1))

    def integrand(self,coupling: float | np.ndarray) -> np.ndarray:
        return self.beta.integrand(coupling)

    def report(self) -> str:
        lines=['Lambda parameter (BLINDED normalization)',
            f'Nf={self.functions.nf}, Nc={self.functions.nc}; beta=-t du/dt; mu=1/sqrt(8t)',
            f'reference g²={self.reference_coupling:.12g}; transition={self.configuration.beta.transition}',
            f'blind ID={self.gradient_flow.blind_id}; same persistent factor in both schemes',
            f'BLINDED sqrt(8t0)*Lambda_GF = {gv.gvar_factory()(*self.marginal_stats())}',
            f'BLINDED sqrt(8t0)*Lambda_MSbar = {gv.gvar_factory()(*self.marginal_stats(LambdaScheme.MSbar))}',
            f'relative propagated uncertainty = {100*self.fractional_error:.3g}%',
            # Regional integral VALUES and running ratios are never shown: their sum
            # plus the known prefactor is the unblinded normalization (AGENTS.md,
            # "Blinding integrity"). Uncertainties and shares are blind-invariant.
            'Region | u interval | marginal SD(log factor) | covariance allocation',
        ]
        total=float(np.sum(self.regional_covariance))
        for i,region in enumerate(self.regions):
            allocation=100*self.variance_allocations[i]/total if total>0 else 0.
            lines.append(f'{region.name} | [{region.lower:.6g}, {region.upper:.6g}] | '
                f'{np.sqrt(self.regional_covariance[i,i]):.5g} | {allocation:.3g}%')
        lines.extend(('Allocations include cross-region covariance and sum to 100%; they need not be positive.',
            'Uncertainty is conditional on the supplied continuum model mixture; no new fit or covariance regularization.',
            f'gvar adaptive integration: {self.integration_steps} steps, requested tolerance={self.configuration.tolerance:g}.',
            *[note for curve in self.functions.curves for note in curve.provenance],
            'Lambda definition: https://doi.org/10.1103/PhysRevD.108.014502, Eq. (2).',
            'Same-flavor matching: https://doi.org/10.1007/JHEP08(2010)071, Eqs. (2.32)-(2.35).',
            'Integration: https://gvar.readthedocs.io/en/latest/gvar_other.html#module-gvar.ode',
            'Mixture covariance: https://doi.org/10.1103/PhysRevD.109.014510, Eq. (7).'))
        return '\n'.join(lines)

    def save(self,path: str | Path) -> None:
        """Human-readable safe report: blinded final values, regional uncertainties/covariance.

        Neither the blinding seed/factor, an unblinded total/log-total, nor any
        regional integral value (whose sum reconstructs the unblinded total) is
        serialized. The beta-function input is saved separately with its own
        complete shared-region covariance.
        """
        values={scheme.value:dict(zip(('mean','sd'),self.marginal_stats(scheme))) for scheme in LambdaScheme}
        record=dict(schema='betafn._analysis_engine.blinded-lambda',version=1,blinded=True,
            normalization='sqrt(8t0)',scale_convention='mu=1/sqrt(8t); Lambda/mu(t0)=sqrt(8t0)*Lambda',
            blind_id=self.gradient_flow.blind_id,nf=self.functions.nf,nc=self.functions.nc,
            reference_coupling=self.reference_coupling,transition=self.configuration.beta.transition,
            values=values,fractional_error=self.fractional_error,
            regions=[dict(name=r.name,lower=r.lower,upper=r.upper,integral_sd=float(np.sqrt(self.regional_covariance[i,i])))
                     for i,r in enumerate(self.regions)],
            regional_covariance=self.regional_covariance.tolist(),report=self.report())
        destination=Path(path)
        if destination.suffix!='.json':raise LambdaError('blinded result export must end in .json')
        destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        temporary.replace(destination)
