"""Compact correlated continuum curves and explicit overlapping-region joins.

The representation is the same local model mixture as JointAveragedCurve:
weighted source response plus independent correction/spread coordinates. Keeping
only continuum coordinates makes repeated gvar integrals cheap without losing
ancestry or cross-region covariance. No fits, covariance cuts or new priors.
Mixture covariance: Neil/Sitison DOI 10.1103/PhysRevD.109.014510, Eq. (7);
ancestry convention: docs/adr/0001-model-average-dependencies.md.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from math import comb
from pathlib import Path
from typing import Any
import json
import gvar as gv
import numpy as np
from scipy import linalg
from betafn._analysis_engine.data.beta_archive import BetaFunctionValidation, _encode_model, _decode_model
from ..core.artifact_metadata import load_npz, save_npz
from ..fitting.interpolation_models import (
    BoundInterpolationModel, AdditivePerturbativeModel, MultiplicativePerturbativeModel, RationalModel,
)
from ..fitting.gaussian_process import GaussianProcessRemainder
from ..fitting.compactified import CompactifiedPolynomialModel
from ..fitting.source_covariance import source_covariance
from ..stages.joint_average import JointAverageResult
from ..theory import PerturbativeBetaFunction


_ARCHIVE_KIND = 'betafn._analysis_engine.continuum-functions'


class LambdaError(ValueError):
    """Invalid continuum input, ultraviolet limit or integration."""


def _matching(bound: BoundInterpolationModel) -> int:
    model = bound.model
    if isinstance(model, (AdditivePerturbativeModel, MultiplicativePerturbativeModel)):
        return model.loops
    if isinstance(model, RationalModel) and model.weak_power == 2:
        return model.matching_loops
    if isinstance(model, GaussianProcessRemainder):
        return 3      # beta_3 F_p(z) + O(u^5) for every realization
    if isinstance(model, CompactifiedPolynomialModel):
        return model.matching_loops
    return 0


@dataclass(frozen=True)
class _Member:
    bound: BoundInterpolationModel
    parameters: tuple[float, ...]
    weight: float
    fluctuation: tuple[gv.GVar, ...] = field(repr=False)
    spread: gv.GVar = field(repr=False)
    denominator: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        count=self.bound.parameter_count
        if (len(self.parameters)!=count or len(self.fluctuation)!=count
                or not np.isfinite(self.parameters).all()
                or not np.isfinite(gv.mean(self.fluctuation)).all()
                or not np.isfinite(gv.sdev(self.fluctuation)).all()
                or not np.isfinite(float(gv.mean(self.spread)))
                or not np.isfinite(float(gv.sdev(self.spread)))):
            raise LambdaError('invalid continuum prediction coordinates')
        if isinstance(self.bound.model,RationalModel) and (
                len(self.denominator)!=self.bound.model.denominator_degree+1
                or not np.isfinite(self.denominator).all() or min(self.denominator)<=0):
            raise LambdaError('rational prediction coordinates need a positive Bernstein denominator')

    def _weak_coefficients(self) -> np.ndarray:
        model, scale = self.bound.model, self.bound.scale
        if not isinstance(model, (AdditivePerturbativeModel, MultiplicativePerturbativeModel)):
            raise LambdaError('polynomial weak coefficients require an additive/multiplicative model')
        pt = -np.asarray(self.bound.theory[:model.loops])
        if isinstance(model, AdditivePerturbativeModel):
            answer = np.pad(pt, (0, model.terms))
            for i, parameter in enumerate(self.parameters, 1):
                power = model.loops - 1 + i
                answer[power] += parameter / scale**(power + 2)
            return answer
        factor = np.zeros(model.loops + model.terms)
        factor[0] = 1.
        for i, parameter in enumerate(self.parameters, 1):
            power = model.loops - 1 + i
            factor[power] = parameter / scale**power
        return np.convolve(pt, factor)

    def central(self, x: np.ndarray, *, remainder: bool = False) -> np.ndarray:
        if not remainder:
            return np.asarray(self.bound.evaluate(x, np.asarray(self.parameters)), dtype=float)
        if _matching(self.bound) < 2:
            raise LambdaError('the UV subtraction requires exact one- AND two-loop coefficients')
        if isinstance(self.bound.model, (GaussianProcessRemainder, CompactifiedPolynomialModel)):
            return np.asarray(self.bound.model.remainder(x, self.bound.theory, np.asarray(self.parameters)), dtype=float)
        if not isinstance(self.bound.model, RationalModel):
            return np.polynomial.polynomial.polyval(x, self._weak_coefficients()[2:])
        p = np.asarray(self.bound.numerator_coefficients(np.asarray(self.parameters)), dtype=float)
        q = np.asarray(self.bound.denominator_coefficients(np.asarray(self.parameters)), dtype=float)
        scale = self.bound.scale
        p = p / scale**(np.arange(len(p)) + 2)
        q = q / scale**np.arange(len(q))
        b0, b1 = self.bound.theory[:2]
        numerator = np.polynomial.polynomial.polyadd(p, np.convolve((b0, b1), q))
        # Exactly fixed coefficients cancel algebraically; do not divide a
        # floating-point cancellation residue by x^2 near zero.
        model = self.bound.model
        free = model.numerator_degree + 1 - model.matching_loops
        bernstein = np.r_[1., np.exp(self.parameters[free:])]
        z = x / scale
        denominator = sum(c*comb(model.denominator_degree,j)*z**j*(1-z)**(model.denominator_degree-j)
                          for j,c in enumerate(bernstein))
        return np.polynomial.polynomial.polyval(x, numerator[2:]) / denominator

    def gradient(self, x: np.ndarray, *, remainder: bool = False) -> np.ndarray:
        model, scale = self.bound.model, self.bound.scale
        if isinstance(model, (GaussianProcessRemainder, CompactifiedPolynomialModel)):
            return model.gradient(x, remainder=remainder)
        if isinstance(model, RationalModel):
            if not self.denominator:
                raise LambdaError('rational prediction coordinates are missing')
            z = x / scale
            degree = model.denominator_degree
            q = sum(c*comb(degree,j)*z**j*(1-z)**(degree-j) for j,c in enumerate(self.denominator))
            powers = range(model.matching_loops, model.numerator_degree + degree + 1)
            if remainder:
                if _matching(self.bound) < 2:
                    raise LambdaError('rational UV continuation requires two fixed loops')
                return np.array([x**(j-2)/scale**(j+2)/q**2 for j in powers])
            return np.array([z**(model.weak_power+j)/q**2 for j in powers])
        if isinstance(model, AdditivePerturbativeModel):
            powers = range(model.loops, model.loops + model.terms)
            return np.array([x**(j-2)/scale**(j+2) if remainder else (x/scale)**(j+2) for j in powers])
        if isinstance(model, MultiplicativePerturbativeModel):
            pt = np.polynomial.polynomial.polyval(x, -np.asarray(self.bound.theory[:model.loops]))
            powers = range(model.loops, model.loops + model.terms)
            return np.array([pt*x**(j-2)/scale**j if remainder else pt*x*x*(x/scale)**j for j in powers])
        if remainder:
            raise LambdaError('this model has no declared ultraviolet continuation')
        local = gv.gvar_factory()(self.parameters, np.ones(len(self.parameters)))
        return np.asarray(gv.deriv(self.bound.evaluate(x, local), local)).T


@dataclass(frozen=True)
class ContinuumBeta:
    key: tuple[str, str, str]
    measured_domain: tuple[float, float]
    members: tuple[_Member, ...] = field(repr=False)
    ultraviolet: bool = False
    provenance: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (len(self.key) != 3 or not all(isinstance(s,str) and s for s in self.key)
                or len(self.measured_domain) != 2 or not np.isfinite(self.measured_domain).all()
                or not 0 < self.measured_domain[0] < self.measured_domain[1] or not self.members):
            raise LambdaError('invalid continuum curve identity or measured domain')
        if any(not np.isfinite(m.weight) or m.weight <= 0 for m in self.members) or not np.isclose(sum(m.weight for m in self.members),1.,rtol=1e-12):
            raise LambdaError('continuum mixture weights must be positive and normalized')
        if self.ultraviolet and any(_matching(m.bound) < 2 for m in self.members):
            raise LambdaError('UV input must fix both universal coefficients exactly')
        if any(m.bound.theory != self.members[0].bound.theory for m in self.members):
            raise LambdaError('members have incompatible perturbative coefficients')

    @property
    def domain(self) -> tuple[float, float]:
        return (0. if self.ultraviolet else self.measured_domain[0], self.measured_domain[1])

    @property
    def theory(self) -> tuple[float, float, float]:
        return self.members[0].bound.theory

    @property
    def pole_free_domain(self) -> tuple[float, float] | None:
        domains = tuple(m.bound.pole_free_domain for m in self.members)
        return None if any(d is None for d in domains) else (0., min(d[1] for d in domains))

    def _x(self, coupling: float | np.ndarray, *, extrapolate: bool = False) -> np.ndarray:
        x = np.asarray(coupling, dtype=float)
        if not isinstance(extrapolate, bool) or (extrapolate and self.pole_free_domain is None):
            raise LambdaError('explicit continuation requires rational members with a common pole-free domain')
        domain = self.pole_free_domain if extrapolate else self.domain
        if not np.isfinite(x).all() or np.any(x < domain[0]) or np.any(x > domain[1]):
            raise LambdaError('coupling outside declared continuum/UV domain')
        return x

    def _combine(self, x: np.ndarray, *, remainder: bool = False) -> np.ndarray:
        shape = x.shape
        x = x.ravel()
        central = [member.central(x, remainder=remainder) for member in self.members]
        mean = sum(m.weight*c for m,c in zip(self.members, central))
        value = np.asarray(mean, dtype=object)
        for member, center in zip(self.members, central):
            value = value + np.asarray(member.fluctuation) @ member.gradient(x, remainder=remainder)
            value = value + np.sqrt(member.weight)*(center-mean)*member.spread
        return np.asarray(value).reshape(shape)

    def uv_remainder(self, coupling: float | np.ndarray) -> np.ndarray:
        """H(u) in beta/u²=-b0-b1*u+u²*H(u), evaluated without cancellation."""
        if not self.ultraviolet:
            raise LambdaError('this curve has no authorized ultraviolet continuation')
        return self._combine(self._x(coupling), remainder=True)

    def over_g4(self, coupling: float | np.ndarray) -> np.ndarray:
        x = self._x(coupling)
        if self.ultraviolet:
            b0,b1 = self.theory[:2]
            return np.asarray(-b0-b1*x+x*x*self.uv_remainder(x))
        return self._combine(x)/(x*x)

    def evaluate(self, coupling: float | np.ndarray, *, extrapolate: bool = False) -> np.ndarray:
        x = self._x(coupling, extrapolate=extrapolate)
        if self.ultraviolet:
            b0,b1 = self.theory[:2]
            return np.asarray((-b0-b1*x+x*x*self._combine(x,remainder=True))*x*x)
        return self._combine(x)


@dataclass(frozen=True)
class ContinuumBetaFunctions:
    nf: int
    nc: int
    curves: tuple[ContinuumBeta, ...]
    validation: BetaFunctionValidation = field(default_factory=BetaFunctionValidation)
    provenance: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        theory = PerturbativeBetaFunction(self.nf, self.nc)
        if not self.curves or len({c.key for c in self.curves}) != len(self.curves):
            raise LambdaError('continuum curves require distinct keys')
        if any(not np.allclose(c.theory, theory.coefficients, rtol=1e-12,atol=0) for c in self.curves):
            raise LambdaError('continuum curve and declared theory differ')

    def curve(self, region: str, flow: str = 'wilson', observable: str = 'common') -> ContinuumBeta:
        for curve in self.curves:
            if curve.key == (region, flow, observable):
                return curve
        raise LambdaError('requested continuum region/flow/operator is absent')

    @classmethod
    def from_joint(cls, result: JointAverageResult, *, uv_region: str | tuple[str, ...],
                   minimum_uv_loops: int = 2) -> ContinuumBetaFunctions:
        """Retain live ancestry; UV eligibility is theoretical, never Q-based.

        All other regions retain their existing members and weights. Within a
        UV region, condition weights on members imposing at least the requested
        universal orders; record the original retained mass and member count.
        Several UV regions (e.g. nested coupling cuts) share one archive and
        therefore one source ancestry.
        """
        if not isinstance(result, JointAverageResult) or minimum_uv_loops not in (2,3):
            raise LambdaError('compact input requires a joint average and two or three fixed UV loops')
        result = result.with_prediction_range(result.configuration.prediction_range)
        uv_regions = (uv_region,) if isinstance(uv_region, str) else tuple(uv_region)
        if not uv_regions or not all(isinstance(r, str) for r in uv_regions):
            raise LambdaError('uv_region must be a region name or a tuple of names')
        curves: list[ContinuumBeta] = []
        for original in result.curves:
            uv = original.region in uv_regions
            chosen = [(m,w) for m,w in zip(original.members,original.weights)
                      if not uv or _matching(m.bound.continuum) >= minimum_uv_loops]
            if not chosen:
                raise LambdaError('no UV-eligible member fixes the requested perturbative coefficients')
            mass = sum(w for _,w in chosen)
            selected = replace(original, members=tuple(m for m,_ in chosen),
                               weights=tuple(w/mass for _,w in chosen)) if uv else original
            noise, spread = selected._parameter_noise()
            members: list[_Member] = []
            start = 0
            for i,(member,weight) in enumerate(zip(selected.members,selected.weights)):
                k = member.bound.continuum.parameter_count
                source = tuple(gv.gvar_function(member.sources,0.,row) for row in member.prediction_response[:k])
                fluctuation = tuple(weight*value + np.sqrt(weight)*extra
                                    for value,extra in zip(source,noise[start:start+k]))
                denominator = (() if member._prediction_coordinates is None
                               else member._prediction_coordinates.denominator)
                members.append(_Member(member.bound.continuum,
                    tuple(float(v) for v in member.evidence.means[:k]), weight,
                    fluctuation, spread[i], denominator))
                start += member.bound.parameter_count
            note = (f'UV requirement: >= {minimum_uv_loops} fixed loops; retained {len(chosen)}/{len(original.members)} '
                    f'members; original weight mass={mass:.12g}' if uv else 'Original full-region model mixture retained')
            compact = ContinuumBeta((original.region,original.flow,original.observable),selected.domain,
                                    tuple(members),uv,(note, *((selected.range_evidence.report(),) if selected.range_evidence is not None else ())))
            grid = np.linspace(*selected.domain,7)
            actual,expected = compact.evaluate(grid),selected.evaluate(grid)
            np.testing.assert_allclose(gv.mean(actual),gv.mean(expected),rtol=2e-10,atol=1e-12)
            np.testing.assert_allclose(gv.evalcov(actual),gv.evalcov(expected),rtol=2e-6,atol=1e-12)
            curves.append(compact)
        if not set(uv_regions) <= {c.key[0] for c in curves if c.ultraviolet}:
            raise LambdaError('requested UV region was not found')
        return cls(result.theory.nf,result.theory.nc,tuple(curves),
                   provenance=('Joint model-average continuum; original shared-source covariance retained.',))

    def coordinates(self) -> tuple[gv.GVar, ...]:
        """Every fluctuation and spread coordinate, in archive order."""
        return tuple(value for curve in self.curves for member in curve.members
                     for value in (*member.fluctuation, member.spread))

    def save(self, path: str | Path) -> None:
        """Safe exact-function archive; all regions share one coefficient covariance."""
        from dataclasses import asdict
        values = self.coordinates()
        curves: list[dict[str,Any]] = []
        start = 0
        for curve in self.curves:
            records: list[dict[str,Any]] = []
            for member in curve.members:
                records.append(dict(bound=_encode_model(member.bound),parameters=member.parameters,
                    weight=member.weight,denominator=member.denominator,start=start,count=len(member.fluctuation)))
                start += len(member.fluctuation)+1
            curves.append(dict(key=curve.key,measured_domain=curve.measured_domain,
                ultraviolet=curve.ultraviolet,provenance=curve.provenance,members=records))
        metadata = dict(schema=_ARCHIVE_KIND,version=1,nf=self.nf,nc=self.nc,
            convention='beta(u)=-t du/dt; mu=1/sqrt(8t)',curves=curves,
            validation=asdict(self.validation),provenance=self.provenance)
        destination=Path(path)
        if destination.suffix != '.npz':
            raise LambdaError('continuum function archive must end in .npz')
        save_npz(destination, _ARCHIVE_KIND, compressed=True,
                 metadata=np.asarray(json.dumps(metadata, allow_nan=False)),
                 mean=np.asarray(gv.mean(values)), covariance=source_covariance(values))

    @classmethod
    def load(cls,path: str | Path) -> ContinuumBetaFunctions:
        with load_npz(path, _ARCHIVE_KIND, allow_pickle=False) as archive:
            if set(archive.files) != {'metadata','mean','covariance'}:
                raise LambdaError('invalid continuum function archive')
            meta=json.loads(str(archive['metadata']))
            mean,covariance=archive['mean'],archive['covariance']
        if meta.get('schema')!=_ARCHIVE_KIND or meta.get('version')!=1:
            raise LambdaError('expected a continuum FUNCTIONS archive, not unconnected knot or component files')
        if meta.get('convention')!='beta(u)=-t du/dt; mu=1/sqrt(8t)':
            raise LambdaError('unsupported beta convention')
        if (mean.ndim!=1 or not len(mean) or covariance.shape!=(len(mean),len(mean))
                or not np.isfinite(mean).all() or not np.isfinite(covariance).all()):
            raise LambdaError('invalid continuum coefficient covariance')
        scales=np.sqrt(np.maximum(np.diag(covariance),0.))
        if np.any(np.diag(covariance)<0):
            raise LambdaError('negative continuum variance')
        normalizer=np.where(scales>0,scales,1.)
        correlation=covariance/normalizer[:,None]/normalizer[None,:]
        tolerance=128*len(mean)*np.finfo(float).eps*max(1.,float(linalg.norm(correlation,np.inf)))
        if not np.allclose(correlation,correlation.T,rtol=0,atol=tolerance):
            raise LambdaError('asymmetric continuum covariance')
        eigen,vectors=linalg.eigh((correlation+correlation.T)/2)
        if eigen[0]<-tolerance:
            raise LambdaError('continuum covariance is not positive semidefinite')
        factory=gv.gvar_factory()
        values=mean+(normalizer[:,None]*vectors*np.sqrt(np.maximum(eigen,0))[None,:])@factory(np.zeros(len(mean)),np.ones(len(mean)))
        curves: list[ContinuumBeta]=[]
        stop=0
        for item in meta['curves']:
            members: list[_Member]=[]
            for record in item['members']:
                start,count=record['start'],record['count']
                bound=_decode_model(record['bound'])
                if start!=stop or count!=bound.parameter_count or len(record['parameters'])!=count or start+count>=len(values):
                    raise LambdaError('inconsistent continuum coefficient offsets')
                stop=start+count+1
                members.append(_Member(bound,tuple(record['parameters']),record['weight'],
                    tuple(values[start:start+count]),values[start+count],tuple(record['denominator'])))
            curves.append(ContinuumBeta(tuple(item['key']),tuple(item['measured_domain']),tuple(members),
                                        item['ultraviolet'],tuple(item['provenance'])))
        if stop!=len(values):
            raise LambdaError('unassigned continuum coefficient entries')
        return cls(meta['nf'],meta['nc'],tuple(curves),BetaFunctionValidation(**meta['validation']),tuple(meta['provenance']))


@dataclass(frozen=True)
class BetaCombination:
    ultraviolet_region: str = 'weak'
    infrared_region: str = 'all'
    transition: tuple[float,float] = (4.,6.)
    flow: str = 'wilson'
    observable: str = 'common'
    minimum_uv_loops: int = 2

    def bind(self, functions: ContinuumBetaFunctions) -> CombinedBeta:
        weak=functions.curve(self.ultraviolet_region,self.flow,self.observable)
        strong=functions.curve(self.infrared_region,self.flow,self.observable)
        lo,hi=self.transition
        if (not np.isfinite(self.transition).all() or not lo<hi or not weak.ultraviolet
                or self.minimum_uv_loops not in (2,3)
                or any(_matching(m.bound)<self.minimum_uv_loops for m in weak.members)
                or lo<max(weak.measured_domain[0],strong.measured_domain[0])
                or hi>min(weak.measured_domain[1],strong.measured_domain[1])):
            raise LambdaError('transition must lie inside both measured domains with the declared UV constraints')
        return CombinedBeta(functions,self,weak,strong)


@dataclass(frozen=True)
class CombinedBeta:
    functions: ContinuumBetaFunctions = field(repr=False)
    configuration: BetaCombination
    ultraviolet: ContinuumBeta = field(repr=False)
    infrared: ContinuumBeta = field(repr=False)

    @property
    def domain(self) -> tuple[float,float]:
        return 0.,self.infrared.domain[1]

    def evaluate(self,coupling: float | np.ndarray) -> np.ndarray:
        x=np.asarray(coupling,dtype=float)
        if not np.isfinite(x).all() or np.any(x<0) or np.any(x>self.domain[1]):
            raise LambdaError('coupling outside the combined continuum domain')
        output=np.empty(x.size,dtype=object)
        flat=x.ravel();lo,hi=self.configuration.transition
        weak,strong,mixed=flat<=lo,flat>=hi,(flat>lo)&(flat<hi)
        if np.any(weak):output[weak]=self.ultraviolet.evaluate(flat[weak])
        if np.any(strong):output[strong]=self.infrared.evaluate(flat[strong])
        if np.any(mixed):
            z=(flat[mixed]-lo)/(hi-lo); weight=z*z*(3-2*z)
            output[mixed]=(1-weight)*self.ultraviolet.evaluate(flat[mixed])+weight*self.infrared.evaluate(flat[mixed])
        return output.reshape(x.shape)

    def integrand(self,coupling: float | np.ndarray) -> np.ndarray:
        """I=1/(2 beta)+1/(2 b0 u²)-b1/(2 b0² u), with its exact finite UV limit."""
        x=np.asarray(coupling,dtype=float)
        # Validate the complete path including the central beta sign. The zero
        # at the UV endpoint is expected; no positive finite-u beta is clipped.
        beta=self.evaluate(x)
        if np.any(np.asarray(gv.mean(beta))[x>0]>=0):
            raise LambdaError('beta has a zero or sign change on the integration path')
        b0,b1=self.ultraviolet.theory[:2]
        if b0<=0:raise LambdaError('Lambda requires asymptotic freedom')
        flat=x.ravel(); output=np.empty(x.size,dtype=object)
        uv=flat<=self.configuration.transition[0]
        if np.any(uv):
            h=self.ultraviolet.uv_remainder(flat[uv])
            normalized=-b0-b1*flat[uv]+flat[uv]**2*h
            output[uv]=((b0-b1*flat[uv])*h+b1*b1)/(2*b0*b0*normalized)
        if np.any(~uv):
            u=flat[~uv];b=beta.ravel()[~uv]
            output[~uv]=1/(2*b)+1/(2*b0*u*u)-b1/(2*b0*b0*u)
        return output.reshape(x.shape)
