"""Continuum fits at fixed renormalized coupling, with explicit weight policies."""
from __future__ import annotations

from pathlib import Path
from betafn._analysis_engine.data.checkpoints import checkpointed
from dataclasses import dataclass, field
from collections.abc import Sequence, Iterator
from typing import Protocol
import gvar as gv
import numpy as np
from scipy import linalg
from ..execution import ordered_map, validate_workers
from ..execution.progress import Progress, validate_verbosity
from ..fitting.polynomial import PolynomialModel, FitError
from ..fitting.source_covariance import SourceCovarianceEvaluator
from ..fitting.covariance import (CovariancePolicy, FullCovariance, ShiftedErrors, WeightEvidence,
                                 FitQuality, weight_covariance, quality, validate_policy, whitening)
from .chiral import Bounds, _bounds
from .interpolation import InterpolationResult


class ContinuumError(ValueError):
    """The selected input cannot support the requested continuum analysis."""


@dataclass(frozen=True)
class ContinuumExtrapolation:
    model: PolynomialModel = field(default_factory=PolynomialModel)
    covariance: CovariancePolicy = field(default_factory=FullCovariance)
    couplings: tuple[float, ...] | None = None
    regions: tuple[str, ...] | None = None
    times: Bounds | None = None
    flow_times: tuple[float, ...] | None = None
    flows: tuple[str, ...] | None = None
    observables: tuple[str, ...] | None = None
    workers: int = 1
    verbosity: int = 0
    maximum_covariance_points: int = 1024
    time_support: str = "common"

    checkpoint_path: str | Path | None = None
    load_checkpoint: bool = False
    save_checkpoint: bool = False
    production: bool | str = False
    _production_origin: str | None = None

    def __post_init__(self) -> None:
        from .production import validate_production_selector
        validate_production_selector(self.production)
        validate_selection(self)
        if self.time_support not in ('common','available'):
            raise ValueError('time_support must be common or available')
        validate_policy(self.covariance)
        if not isinstance(self.model, PolynomialModel):
            raise ValueError('continuum model must be PolynomialModel in a²/t')
        if self.couplings is not None:
            object.__setattr__(self,'couplings',tuple(self.couplings))
            if not self.couplings or min(self.couplings)<=0 or not np.all(np.isfinite(self.couplings)) or np.any(np.diff(self.couplings)<=0):
                raise ValueError('couplings must be finite, positive, and strictly increasing')

    @checkpointed("continuum")
    def run(self, source: InterpolationResult) -> ContinuumResult:
        if not isinstance(source, InterpolationResult):
            raise ContinuumError('continuum extrapolation requires an InterpolationResult')
        return _run(source,self)

    def report(self) -> str:
        return '\n'.join(('Continuum extrapolation configuration',
            f'fixed renormalized g²; polynomial powers {self.model.powers} in a²/t; covariance={self.covariance}',
            f'regions={self.regions or "all"}; times={self.times or "all"}; explicit times={self.flow_times or "all"}; workers={self.workers}',
            f'Time support={self.time_support}; available uses every supported time at each coupling, common uses the full fixed set.',
            'Original GVar covariance retained; weight hyperparameters held fixed; no chi² error rescaling.',
            'ShiftedErrors reports the coherent shift separately; it is not a covariance or guaranteed upper bound.',
            'Fit Q is conditional on estimated covariance; non-GLS Q uses the Gaussian tangent null.',
            'Procedure and shifted prescription: https://doi.org/10.1103/PhysRevD.108.014502, Sec. III E',
            'Parameter covariance and general-weight Q: https://doi.org/10.1016/j.cpc.2022.108643, Appendix A (A.2)-(A.3), Eqs. (2.13), (2.18).',
            'Author implementation cross-check: https://github.com/mbruno46/chiexp/tree/e8cc7a89144fbbb411ecb5991516c266041065ae (Python and MATLAB).'))


class StageSelection(Protocol):
    workers: int
    verbosity: int
    regions: Sequence[object] | None
    times: Bounds | None
    flow_times: tuple[float,...] | None
    flows: tuple[str,...] | None
    observables: tuple[str,...] | None
    maximum_covariance_points: int


def validate_selection(config: StageSelection) -> None:
    validate_workers(config.workers)
    validate_verbosity(config.verbosity)
    _bounds(config.times,'times')
    for name in ('regions','times','flow_times','flows','observables'):
        value = getattr(config,name)
        if value is not None:
            if isinstance(value,(str,bytes)) or not len(value):
                raise ValueError(f'{name} requires a nonempty sequence')
            object.__setattr__(config,name,tuple(value))
    if config.flow_times is not None and (not np.all(np.isfinite(config.flow_times)) or min(config.flow_times)<=0 or len(set(config.flow_times))!=len(config.flow_times)):
        raise ValueError('flow_times must be distinct positive finite times')
    limit = config.maximum_covariance_points
    if isinstance(limit,bool) or not isinstance(limit,int) or limit<3:
        raise ValueError('maximum_covariance_points must be an integer >=3')


def select_times(available: Sequence[float], config: StageSelection) -> tuple[float, ...]:
    low,high = _bounds(config.times,'times')
    times = tuple(t for t in sorted(available) if low<=t<=high)
    if config.flow_times is not None:
        requested = tuple(t for t in config.flow_times if low<=t<=high)
        missing = set(requested)-set(times)
        if missing:
            raise ContinuumError(f'explicit flow times unavailable: {sorted(missing)}')
        times = tuple(t for t in times if t in requested)
    if not times:
        raise ContinuumError('no selected flow times')
    if not np.all(np.isfinite(times)) or min(times)<=0:
        raise ContinuumError('continuum flow times must be finite and strictly positive')
    return times


@dataclass(frozen=True)
class ContinuumExclusion:
    region: str
    flow: str
    observable: str
    coupling: float | None
    reason: str


@dataclass(frozen=True)
class ContinuumPoint:
    coupling: float
    flow_times: tuple[float, ...]
    values: tuple[gv.GVar, ...]
    model: PolynomialModel
    coefficients: tuple[gv.GVar, ...]
    quality: FitQuality
    weights: WeightEvidence
    shifted_coefficients: tuple[float, ...] | None = None

    @property
    def beta(self) -> gv.GVar:
        return self.coefficients[0]

    @property
    def shifted_error(self) -> float | None:
        return abs(self.shifted_coefficients[0]) if self.shifted_coefficients is not None else None

    def evaluate(self, inverse_time: float | np.ndarray) -> np.ndarray:
        x = np.asarray(inverse_time,dtype=float)
        if not np.all(np.isfinite(x)) or np.any(x<0):
            raise ContinuumError('inverse_time must be finite and non-negative')
        return sum(c*x**power for c,power in zip(self.coefficients,self.model.powers))


@dataclass(frozen=True)
class ContinuumChannel:
    region: str
    flow: str
    observable: str
    domain: tuple[float,float]
    points: tuple[ContinuumPoint, ...]


@dataclass(frozen=True)
class ContinuumResult:
    configuration: ContinuumExtrapolation
    source: InterpolationResult
    channels: tuple[ContinuumChannel, ...]
    exclusions: tuple[ContinuumExclusion, ...]

    def report(self) -> str:
        lines = [self.configuration.report().replace('configuration','completed result',1)]
        for channel in self.channels:
            points = channel.points
            lines.append(f'{channel.region}/{channel.flow}/{channel.observable}: {len(points)} fixed-g² fits; support envelope={channel.domain}; '
                         f'Q<0.05: {sum(p.quality.q_value<.05 for p in points)}/{len(points)}; '
                         f'max weight correlation condition={max(p.quality.covariance_condition for p in points):.3g}')
            lines.append(f'  first target time set={points[0].flow_times}; weights={points[0].weights}; Q method={points[0].quality.q_method}')
            for point in points:
                q = point.quality
                lines.append(f'  g²={point.coupling:g}: chi²={q.statistic:.6g}, nominal dof={q.residual_dof}, '
                             f'chi²/dof={q.statistic/q.residual_dof:.6g}; expected chi²={q.expected_statistic:.6g}, '
                             f'chi²/expected chi²={q.normalized_statistic:.6g}; Q={q.q_description}')
            upstream = self.source.region(channel.region).channel(channel.flow,channel.observable)
            fits = [member for t in points[0].flow_times
                    for member in getattr(upstream.at(t),'members',(upstream.at(t),))]
            lines.append(f'  upstream interpolation: {sum(f.q_value is not None and f.q_value<.05 for f in fits)}/{len(fits)} member fits with Q<0.05; '
                         'a good continuum Q does not validate those interpolation models')

        lines.extend(f'excluded {e.region}/{e.flow}/{e.observable}, g²={e.coupling}: {e.reason}' for e in self.exclusions)
        lines.append('Errors are conditional statistical errors; interpolation/window/artifact-model adequacy must be checked separately.')
        return '\n'.join(lines)


@dataclass(frozen=True)
class _LinearProblem:
    powers: tuple[int,...]
    times: tuple[float,...]
    means: np.ndarray
    covariance: np.ndarray
    policy: CovariancePolicy


@dataclass(frozen=True)
class _LinearSolution:
    gain: np.ndarray
    quality: FitQuality
    evidence: WeightEvidence
    shift: np.ndarray | None


def _solve(problem: _LinearProblem) -> _LinearSolution | str:
    try:
        if len(problem.times)<=len(problem.powers):
            raise FitError('positive residual dof requires more flow times than polynomial coefficients')
        x = 1/np.asarray(problem.times)
        scale = max(x)
        design = (x[:,None]/scale)**np.asarray(problem.powers)
        weight,evidence = weight_covariance(problem.covariance,np.log(problem.times)[:,None],problem.policy)
        transform,condition = whitening(weight)
        jacobian = transform@design
        gain,_,rank,_ = linalg.lstsq(jacobian,transform)
        if rank != len(problem.powers):
            raise FitError('rank-deficient continuum design')
        residual = transform@(design@gain@problem.means-problem.means)
        evidence_q = quality(residual,jacobian,transform,problem.covariance,problem.policy,condition)
        gain = gain / scale**np.asarray(problem.powers)[:,None]
        shift = gain@np.sqrt(np.diag(problem.covariance)) if isinstance(problem.policy,ShiftedErrors) else None
        return _LinearSolution(gain,evidence_q,evidence,shift)
    except (ValueError,linalg.LinAlgError,FloatingPointError) as error:
        return str(error)


def _run(source: InterpolationResult, config: ContinuumExtrapolation) -> ContinuumResult:
    progress = Progress(config.verbosity,'Continuum')
    names = {r.selection.name for r in source.regions}
    if config.regions is not None and set(config.regions)-names:
        raise ContinuumError('requested region is absent from interpolation result')
    channels: list[ContinuumChannel] = []
    exclusions: list[ContinuumExclusion] = []
    for region in source.regions:
        name = region.selection.name
        if config.regions is not None and name not in config.regions:
            continue
        for channel in region.channels:
            if config.flows is not None and channel.flow not in config.flows or config.observables is not None and channel.observable not in config.observables:
                continue
            try:
                times = select_times(channel.flow_times,config)
                if len(times)>config.maximum_covariance_points:
                    raise ContinuumError('covariance point limit exceeded; select explicit flow_times or raise the declared limit')
                if config.time_support == 'common':
                    domain = channel.common_domain(times)
                else:
                    domains = [channel.at(t).domain for t in times]
                    domain = min(d[0] for d in domains),max(d[1] for d in domains)
            except ValueError as error:
                exclusions.append(ContinuumExclusion(name,channel.flow,channel.observable,None,str(error))); continue
            couplings = config.couplings or tuple(np.linspace(*domain,51))
            targets = tuple(x for x in couplings if domain[0]<=x<=domain[1])
            exclusions.extend(ContinuumExclusion(name,channel.flow,channel.observable,x,'outside selected interpolation support')
                              for x in couplings if x not in targets)
            progress.message(f'{name}/{channel.flow}/{channel.observable}: {len(times)} times, {len(targets)} targets; {config.covariance}')
            curves = tuple(channel.at(t) for t in times)
            # One point at a time: no all-target dense covariance or serialized GVars.
            pending: list[tuple[tuple[gv.GVar,...],tuple[float,...]]] = []
            covariance_evaluator = SourceCovarianceEvaluator()
            def problems() -> Iterator[_LinearProblem]:
                # Bound temporary prediction graphs while sharing each member's
                # parameter assembly over a small vector of target couplings.
                for start in range(0,len(targets),8):
                    coordinates = np.asarray(targets[start:start+8])
                    predictions = []
                    for curve in curves:
                        mask = (coordinates>=curve.domain[0]) & (coordinates<=curve.domain[1])
                        values = np.atleast_1d(curve.evaluate(coordinates[mask])) if np.any(mask) else ()
                        predictions.append(dict(zip(np.flatnonzero(mask),values)))
                    for j in range(len(coordinates)):
                        selected = tuple((t,p[j]) for t,p in zip(times,predictions) if j in p)
                        selected_times = tuple(t for t,_ in selected)
                        values = tuple(v for _,v in selected)
                        pending.append((values,selected_times))
                        yield _LinearProblem(config.model.powers,selected_times,np.asarray(gv.mean(values)),covariance_evaluator(values) if values else np.empty((0,0)),config.covariance)
            points: list[ContinuumPoint] = []
            target_progress = Progress(config.verbosity,'Continuum targets',len(targets))
            for i,solution in enumerate(ordered_map(_solve,problems(),workers=config.workers,on_wait=target_progress.waiting)):
                values,selected_times = pending[i]
                if isinstance(solution,str):
                    exclusions.append(ContinuumExclusion(name,channel.flow,channel.observable,targets[i],solution))
                else:
                    coefficients = tuple(solution.gain@np.asarray(values,dtype=object))
                    points.append(ContinuumPoint(targets[i],selected_times,values,config.model,coefficients,solution.quality,
                                                 solution.evidence,tuple(solution.shift) if solution.shift is not None else None))
                target_progress.advance(rejected=isinstance(solution,str),
                    flagged=not isinstance(solution,str) and solution.quality.q_value<.05,
                    detail=f'g²={targets[i]:g}: '+(solution if isinstance(solution,str) else f'Q={solution.quality.q_value:.4g}'))
            if points:
                channels.append(ContinuumChannel(name,channel.flow,channel.observable,domain,tuple(points)))
    if not channels:
        raise ContinuumError('no continuum curves: '+'; '.join(e.reason for e in exclusions))
    progress.message(f'complete: {len(channels)} channels, {len(exclusions)} exclusions')
    return ContinuumResult(config,source,tuple(channels),tuple(exclusions))
