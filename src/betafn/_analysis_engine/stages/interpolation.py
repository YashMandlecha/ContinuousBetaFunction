"""Intermediate beta interpolation at fixed flow time, with named bare-coupling regions."""
from __future__ import annotations

from pathlib import Path
from betafn._analysis_engine.data.checkpoints import checkpointed

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import TypeAlias

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from ..execution import ordered_map, validate_workers
from ..execution.progress import Progress, validate_verbosity
from ..fitting.polynomial import FitError, PolynomialModel
from ..fitting.interpolation_models import (InterpolationModel, BoundInterpolationModel,
    AdditivePerturbativeModel, MultiplicativePerturbativeModel, RationalModel, ConstantOffsetModel,
    interpolation_scale)
from ..fitting.interpolation_fit import (InterpolationFit, InterpolationFitOptions, NumericFitProblem,
    NumericFitSolution, solve_interpolation, assemble_fit)
from ..fitting.model_average import (ModelAverage, InformationCriterion, ModelWeightEvidence,
    PredictiveSamples, AveragedInterpolationFit, IndependentFluctuations, information_score, model_weights)
from ..theory import PerturbativeBetaFunction
from ..fitting.cutoff_compactified import OneLoopArtifact
from .chiral import Bounds, _bounds
from .iv import InfiniteVolumeResult, InfiniteVolumeChannel, InfiniteVolumeKey

Model: TypeAlias = InterpolationModel | ModelAverage
Curve: TypeAlias = InterpolationFit | AveragedInterpolationFit


class InterpolationError(ValueError):
    def __init__(self, message: str, exclusions: tuple[InterpolationExclusion, ...] = ()) -> None:
        super().__init__(message)
        self.exclusions = exclusions


def _validate_model(model: Model) -> None:
    from ..fitting.gaussian_process import GaussianProcessRemainder
    from ..fitting.compactified import CompactifiedPolynomialModel
    from ..fitting.anchored import AnchoredPolynomialModel
    from ..fitting.one_sided import OneSidedModel
    if not isinstance(model,(PolynomialModel,AdditivePerturbativeModel,MultiplicativePerturbativeModel,RationalModel,
                             ConstantOffsetModel,ModelAverage,GaussianProcessRemainder,CompactifiedPolynomialModel,
                             AnchoredPolynomialModel,OneSidedModel)):
        raise ConfigurationError("unsupported interpolation model")


@dataclass(frozen=True)
class InterpolationRegion:
    name: str
    bare_couplings: Bounds | None = None
    model: Model | None = None
    exclude_couplings: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name,str) or not self.name.strip():
            raise ConfigurationError("region names must be nonempty strings")
        _bounds(self.bare_couplings,'bare_couplings')
        if self.bare_couplings is not None:
            object.__setattr__(self,'bare_couplings',tuple(self.bare_couplings))
        object.__setattr__(self,'exclude_couplings',tuple(self.exclude_couplings))
        if not np.all(np.isfinite(self.exclude_couplings)):
            raise ConfigurationError("excluded bare couplings must be finite")
        if self.model is not None:
            _validate_model(self.model)

    def includes(self, bare: Decimal) -> bool:
        low,high = _bounds(self.bare_couplings,'bare_couplings')
        return Decimal(str(low)) <= bare <= Decimal(str(high)) and bare not in {Decimal(str(x)) for x in self.exclude_couplings}


@dataclass(frozen=True)
class InterpolationKey:
    region: str
    flow: str
    observable: str
    flow_time: float


@dataclass(frozen=True)
class IntermediateInterpolation:
    model: Model = field(default_factory=lambda: PolynomialModel(1,3))
    regions: tuple[InterpolationRegion, ...] = field(default_factory=lambda: (InterpolationRegion('all'),))
    times: Bounds | None = None
    flow_times: tuple[float, ...] | None = None
    flows: tuple[str, ...] | None = None
    observables: tuple[str, ...] | None = None
    fit: InterpolationFitOptions = field(default_factory=InterpolationFitOptions)
    predictive_samples: Mapping[InterpolationKey, PredictiveSamples] = field(default_factory=dict)
    workers: int = 1
    quality_threshold: float = .05
    verbosity: int = 0

    checkpoint_path: str | Path | None = None
    load_checkpoint: bool = False
    save_checkpoint: bool = False
    production: bool | str = False
    _production_origin: str | None = None
    one_loop: OneLoopArtifact | None = None

    def __post_init__(self) -> None:
        from .production import validate_production_selector
        validate_production_selector(self.production)
        _validate_model(self.model)
        validate_workers(self.workers)
        validate_verbosity(self.verbosity)
        _bounds(self.times,'times')
        object.__setattr__(self,'regions',tuple(self.regions))
        if not self.regions or any(not isinstance(region,InterpolationRegion) for region in self.regions):
            raise ConfigurationError("regions must contain InterpolationRegion values")
        if len({r.name for r in self.regions}) != len(self.regions):
            raise ConfigurationError("region names must be unique; bounds may overlap")
        for name in ('times','flow_times','flows','observables'):
            value = getattr(self,name)
            if value is not None:
                if isinstance(value,(str,bytes)):
                    raise ConfigurationError(f"{name} requires a sequence")
                object.__setattr__(self,name,tuple(value))
        if self.flow_times is not None and (not self.flow_times or not np.all(np.isfinite(self.flow_times)) or len(set(self.flow_times))!=len(self.flow_times)):
            raise ConfigurationError("flow_times must contain distinct finite measured times")
        if not isinstance(self.fit,InterpolationFitOptions):
            raise ConfigurationError("fit must be InterpolationFitOptions")
        if any(not isinstance(key,InterpolationKey) or not isinstance(value,PredictiveSamples) for key,value in self.predictive_samples.items()):
            raise ConfigurationError("predictive_samples maps InterpolationKey to PredictiveSamples")
        object.__setattr__(self,'predictive_samples',MappingProxyType(dict(self.predictive_samples)))
        if not np.isfinite(self.quality_threshold) or not 0 < self.quality_threshold < 1:
            raise ConfigurationError("quality_threshold must be between zero and one")
        if self.one_loop is not None:
            from ..fitting.compactified import CompactifiedPolynomialModel
            if not isinstance(self.one_loop,OneLoopArtifact):
                raise ConfigurationError('one_loop must be a OneLoopArtifact')
            specs=(self.model,*(r.model for r in self.regions if r.model is not None))
            models=tuple(m for s in specs for m in (s.models if isinstance(s,ModelAverage) else (s,)))
            if any(not isinstance(m,CompactifiedPolynomialModel) for m in models):
                raise ConfigurationError('sequential one-loop subtraction requires compactified models')

    @checkpointed("interpolation")
    def run(self, source: InfiniteVolumeResult, *, theory: PerturbativeBetaFunction) -> InterpolationResult:
        theory.require_gradient_flow()
        if not isinstance(source,InfiniteVolumeResult):
            raise InterpolationError("intermediate interpolation requires an InfiniteVolumeResult")
        if self.one_loop is not None:
            if theory.nc!=3:
                raise InterpolationError('the one-loop artifact is available for SU(3) only')
            processing=getattr(getattr(source,'source',None),'source',None)
            ensembles=getattr(processing,'ensembles',())
            corrections=[c.correction for e in ensembles for c in e.channels
                         if (self.flows is None or c.flow in self.flows)
                         and (self.observables is None or c.observable in self.observables)]
            try:
                self.one_loop.check_setup(theory.nf,corrections)
            except ValueError as error:
                raise InterpolationError(str(error)) from error
        return _interpolate(source,self,theory)

    def report(self) -> str:
        lines = ['Intermediate interpolation configuration (not a completed-run report)',
                 'fixed: flow time, flow action, energy operator; x=g²; y=beta_GF',
                 f'coupling errors: {self.fit.coupling_errors}; covariance of the fixed-time data retained, including within-point x-beta covariance',
                 f'flow-time window: {self.times or "all"}; explicit times: {self.flow_times or "all"}; workers: {self.workers}',
                 f'verbosity: {self.verbosity}; fits require positive residual dof = points - model parameters',
                 'limit order: processing -> chiral -> infinite volume -> interpolation; continuum not yet taken',
                 'model-average errors: full mixture covariance, original gvar dependencies retained; weights held fixed',
                 'validity: measured coupling domain only; no extrapolation']
        for region in self.regions:
            lines.append(f'{region.name}: bare couplings {region.bare_couplings or "all"}; excluded {region.exclude_couplings}; model={region.model or self.model}')
        specs = tuple(region.model or self.model for region in self.regions)
        models = tuple(member for spec in specs for member in (spec.models if isinstance(spec,ModelAverage) else (spec,)))
        has_offset = any(isinstance(model,ConstantOffsetModel) for model in models)
        models = tuple(model.model if isinstance(model,ConstantOffsetModel) else model for model in models)
        lines.append('Fixed-flow-time interpolation procedure: https://doi.org/10.1103/PhysRevD.108.014502, Sec. III D')
        if any(isinstance(model,RationalModel) and model.denominator_basis == "power" for model in models):
            lines.append('Paper power ratio: free polynomial numerator/denominator, no coefficient priors; four deterministic starts; reject final poles on [0, scale].')
        if any(isinstance(model,RationalModel) and model.denominator_basis == 'positive-bernstein' for model in models):
            lines.append('Rational GF family: generalizes Hasenfratz et al., Eq. (7) of the same paper')
            lines.append('Pole-free denominator principle: Chok and Vasil, https://doi.org/10.1137/24M1632139; '
                         'arXiv:2310.12053v2, Sec. 3, Eqs. (27)-(31), (41)')
            lines.append('Pole guarantee: positive Bernstein coefficients imply Q >= min(b) > 0 on [0, scale], '
                         'covering the fit domain; RationalModel.pole_free_domain can require a larger interval; '
                         'no guarantee outside this interval')
            lines.append('Toolkit choices: b0=1, bj=exp(theta_j), log bounds (-30,30), padded interval, '
                         'exact perturbative matching and optional signed asymptote; not the Chok–Vasil optimizer')
        if any(isinstance(model,(AdditivePerturbativeModel,MultiplicativePerturbativeModel)) for model in models):
            lines.append('Additive/multiplicative models: 2p1p1hisqrhmcingrid.pdf, slide 3 (user-supplied; no DOI)')
        if has_offset:
            lines.append('ConstantOffsetModel: beta(x)=base(x)+offset; one additional free coefficient per flow time, '
                         'included in parameter counts, dof and model-average penalties')
            lines.append('Finite-spacing diagnostic: base perturbative coefficients stay fixed, but beta(0)=0 '
                         'and the full model\'s weak-coupling leading power are not enforced')
            lines.append('Offset source: additive cutoff term in 2p1p1hisqrhmcingrid.pdf, slide 4 (user-supplied; no DOI); '
                         'independent per-time fitting is a toolkit diagnostic choice')
            lines.append('No continuum constraint on offsets: a shared offset(t)=sum_j d_j*(a²/t)**j with j>=1 '
                         'vanishes in the continuum; use JointInterpolationContinuum with CutoffPolynomial for that constraint')
        if any(not isinstance(model,PolynomialModel) for model in models):
            lines.append('GF perturbative coefficients: https://doi.org/10.1007/JHEP06(2019)121, Eq. (90), arXiv:1905.00882v2')
        if any(getattr(model,'prior_width',None) is not None or getattr(model,'prior_basis',None)=='smooth' for model in models):
            lines.extend(('Fixed Gaussian priors are included in the objective; Q uses the Gaussian-prior marginal tangent null.',
                'Parameter errors include data response plus prior Bayes-risk covariance; prior pseudo-observations are independent across fixed-time fits.',
                'Regularized sequential model averaging is unsupported; use individually named prior/scale variations.'))
        if any(isinstance(spec,ModelAverage) for spec in specs):
            lines.append('Mixture covariance: Curtis_Peterson_Thesis_Appendix_D.pdf, Eqs. (D.34)-(D.35)')
            lines.append('BAIC/BPIC/PPIC weights: https://doi.org/10.1103/PhysRevD.109.014510, Eqs. (65), (75), (83), (89)')
        if self.one_loop is not None:
            lines.extend((f'Known one-loop artifact subtracted before fitting: {self.one_loop}',
                'Fitted values are beta - Delta(t) u²(1-w)^q, not the raw finite-spacing beta.',
                'Subtraction uses the measured uncertain coupling and preserves its covariance.',
                'The residual is extrapolated to the continuum; the known term vanishes there.',
                'Same compactified envelope convention as CutoffCompactified.one_loop.'))
        return '\n'.join(lines)


@dataclass(frozen=True)
class InterpolationExclusion:
    region: str
    flow: str
    observable: str
    flow_time: float | None
    model_index: int | None
    reason: str


@dataclass(frozen=True)
class InterpolationAtTime:
    flow_time: float
    curve: Curve


@dataclass(frozen=True)
class InterpolationChannel:
    flow: str
    observable: str
    sources: tuple[InfiniteVolumeKey, ...]
    fits: tuple[InterpolationAtTime, ...]

    @property
    def flow_times(self) -> tuple[float, ...]:
        return tuple(item.flow_time for item in self.fits)

    def at(self, time: float) -> Curve:
        for item in self.fits:
            if item.flow_time == time:
                return item.curve
        raise InterpolationError(f"no supported interpolation at flow time {time}")

    def common_domain(self, times: Sequence[float] | None = None) -> tuple[float, float]:
        curves = tuple(self.at(time) for time in (self.flow_times if times is None else times))
        if not curves:
            raise InterpolationError("common domain requires at least one fitted time")
        low,high = max(c.domain[0] for c in curves),min(c.domain[1] for c in curves)
        if low >= high:
            raise InterpolationError("selected flow times have no common renormalized-coupling domain")
        return low,high


@dataclass(frozen=True)
class InterpolatedRegion:
    selection: InterpolationRegion
    channels: tuple[InterpolationChannel, ...]

    def channel(self, flow: str, observable: str) -> InterpolationChannel:
        for channel in self.channels:
            if (channel.flow,channel.observable)==(flow,observable):
                return channel
        raise InterpolationError(f"no interpolation for {self.selection.name}/{flow}/{observable}")


@dataclass(frozen=True)
class InterpolationResult:
    configuration: IntermediateInterpolation
    source: InfiniteVolumeResult
    theory: PerturbativeBetaFunction
    regions: tuple[InterpolatedRegion, ...]
    exclusions: tuple[InterpolationExclusion, ...]

    def region(self, name: str) -> InterpolatedRegion:
        for region in self.regions:
            if region.selection.name == name:
                return region
        raise InterpolationError(f"no completed interpolation region {name!r}")

    def evaluate(self, key: InterpolationKey, x: float | Sequence[float]) -> gv.GVar | np.ndarray:
        return self.region(key.region).channel(key.flow,key.observable).at(key.flow_time).evaluate(x)

    def report(self) -> str:
        lines = [self.configuration.report().replace('configuration (not a completed-run report)','completed result')]
        for region in self.regions:
            for channel in region.channels:
                models = [fit for item in channel.fits for fit in (item.curve.members if isinstance(item.curve,AveragedInterpolationFit) else (item.curve,))]
                assessed = [fit for fit in models if fit.q_value is not None]
                flagged = sum(fit.q_value < self.configuration.quality_threshold for fit in assessed)
                lines.append(f'{region.selection.name}/{channel.flow}/{channel.observable}: {len(channel.sources)} bare couplings; '
                             f'{len(channel.fits)} times; {flagged}/{len(assessed)} member fits with Q < {self.configuration.quality_threshold:g}')
                lines.append(f'  worst covariance / design condition: {max(fit.covariance_condition for fit in models):.3g} / '
                             f'{max(fit.design_condition for fit in models):.3g}; parameter errors: local Gaussian linearization')
                try:
                    lines.append(f'  common g² domain: {channel.common_domain()}')
                except InterpolationError as error:
                    lines.append(f'  {error}')
                counts: dict[str,int] = defaultdict(int)
                weights: dict[int,list[float]] = defaultdict(list)
                for item in channel.fits:
                    if isinstance(item.curve,AveragedInterpolationFit):
                        for evidence in item.curve.weight_evidence:
                            counts[f'{evidence.criterion.value}: {evidence.detail}'] += 1
                        for index,weight in zip(item.curve.member_indices,item.curve.weights):
                            weights[index].append(weight)
                if weights:
                    averages = [item.curve for item in channel.fits if isinstance(item.curve,AveragedInterpolationFit)]
                    effective = [1./sum(w*w for w in curve.weights) for curve in averages]
                    complexity = [sum(w*fit.bound.parameter_count for w,fit in zip(curve.weights,curve.members)) for curve in averages]
                    largest = [sum(w for w,fit in zip(curve.weights,curve.members)
                                   if fit.bound.parameter_count == max(f.bound.parameter_count for f in curve.members)) for curve in averages]
                    lines.append(f'  BMA effective model count: {min(effective):.3g}–{max(effective):.3g}; '
                                 f'weighted physical parameter count: {min(complexity):.3g}–{max(complexity):.3g}; '
                                 f'weight on largest retained models: {min(largest):.3g}–{max(largest):.3g}')
                    lines.append('  Positive residual dof does not establish predictive reliability; inspect held-out bare couplings and model-grid sensitivity. '
                                 'Latent x contributes equally to data and parameter counts, so does not increase residual dof.')
                    lines.append('  model-weight ranges over successful times: '+', '.join(
                        f'{index}: {min(values):.3g}–{max(values):.3g}' for index,values in sorted(weights.items())))
                lines.extend(f'  {description} ({count} member scores)' for description,count in counts.items())
        grouped: dict[tuple[str,str,str,int | None,str],int] = defaultdict(int)
        for item in self.exclusions:
            grouped[(item.region,item.flow,item.observable,item.model_index,item.reason)] += 1
        if grouped:
            lines.append('Excluded targets / models (details in result.exclusions):')
            lines.extend(f'  {region}/{flow}/{observable}, model {index}: {reason} ({count})' for (region,flow,observable,index,reason),count in grouped.items())
        return '\n'.join(lines)


@dataclass(frozen=True)
class _Task:
    problem: NumericFitProblem
    criterion: InformationCriterion
    samples: PredictiveSamples | None


def _solve(task: _Task) -> tuple[NumericFitSolution, ModelWeightEvidence] | str:
    solution = solve_interpolation(task.problem)
    if isinstance(solution,str):
        return solution
    if solution.prior_factor is not None:
        return solution,ModelWeightEvidence(InformationCriterion.Equal,0.,'single fit; no flat-prior GLS information score applied')
    try:
        return solution,information_score(task.problem,solution,task.criterion,task.samples)
    except (FitError,ValueError,np.linalg.LinAlgError) as error:
        return str(error)


def _interpolate(source: InfiniteVolumeResult, config: IntermediateInterpolation, theory: PerturbativeBetaFunction) -> InterpolationResult:
    progress = Progress(config.verbosity, "Interpolation")
    progress.message(f"preparing {len(config.regions)} region(s); times {config.times or 'all'}; "
                     f"explicit times {config.flow_times or 'all'}; coupling errors={config.fit.coupling_errors}; "
                     f"workers={config.workers}")
    tasks: list[_Task] = []
    task_labels: list[str] = []
    originals: list[tuple[tuple[gv.GVar,...],tuple[gv.GVar,...]]] = []
    pending: dict[tuple[str,str,str],list[tuple[float,Model,tuple[int,...]]]] = defaultdict(list)
    sources: dict[tuple[str,str,str],tuple[InfiniteVolumeKey,...]] = {}
    exclusions: list[InterpolationExclusion] = []
    low,high = _bounds(config.times,'times')
    for region in config.regions:
        groups: dict[tuple[str,str],list[tuple[InfiniteVolumeKey,InfiniteVolumeChannel]]] = defaultdict(list)
        for trajectory in source.trajectories:
            if not region.includes(trajectory.key.identity[0]):
                continue
            for channel in trajectory.channels:
                if config.flows is not None and channel.flow not in config.flows:
                    continue
                if config.observables is not None and channel.observable not in config.observables:
                    continue
                groups[(channel.flow,channel.observable)].append((trajectory.key,channel))
        if not groups:
            exclusions.append(InterpolationExclusion(region.name,'','',None,None,'no selected bare couplings/channels'))
        for (flow,observable),inputs in sorted(groups.items()):
            group_key = region.name,flow,observable
            sources[group_key] = tuple(key for key,_ in inputs)
            grids = [set(channel.beta_flow_times) for _,channel in inputs]
            common = set.intersection(*grids)
            candidates = set.union(*grids) if config.flow_times is None else set(config.flow_times)
            maps = [(dict(zip(channel.flow_times,channel.coupling)),dict(zip(channel.beta_flow_times,channel.beta))) for _,channel in inputs]
            spec = region.model or config.model
            models = spec.models if isinstance(spec,ModelAverage) else (spec,)
            if isinstance(spec,ModelAverage) and any(getattr(m,'prior_width',None) is not None for m in models):
                raise ConfigurationError('regularized sequential model averaging requires a prior-aware score; run named individual variations')
            criterion = spec.criterion if isinstance(spec,ModelAverage) else InformationCriterion.BAIC
            selected_times = sum(low <= time <= high and time in common for time in candidates)
            counts = sorted({model.parameter_count for model in models})
            progress.message(f"{'/'.join(group_key)}: {len(inputs)} bare couplings, {selected_times} common times, "
                             f"{len(models)} candidate model(s); model parameter counts={counts}; "
                             f"residual dof={[len(inputs)-count for count in counts]}")
            for time in sorted(candidates):
                if not low <= time <= high:
                    continue
                if time not in common:
                    exclusions.append(InterpolationExclusion(*group_key,time,None,'flow time absent at a selected bare coupling; input set remains fixed'))
                    continue
                x = tuple(grid[0][time] for grid in maps)
                y = tuple(grid[1][time] for grid in maps)
                means_x = np.asarray(gv.mean(x))
                if not np.all(np.isfinite(means_x)) or min(means_x)<=0:
                    exclusions.append(InterpolationExclusion(*group_key,time,None,'renormalized couplings must be positive and finite'))
                    continue
                original = (*x,*y) if config.fit.coupling_errors else y
                mean,covariance = np.asarray(gv.mean(original)),np.asarray(gv.evalcov(original))
                indices: list[int] = []
                for model_index, model in enumerate(models):
                    indices.append(len(tasks))
                    fitted_y=y
                    if config.one_loop is not None:
                        delta=float(config.one_loop.delta(1./time,1.,observable))
                        fitted_y=tuple(v-delta*u*u*(1-u/(u+model.pole_scale))**model.envelope
                                       for u,v in zip(x,y))
                        original=(*x,*fitted_y) if config.fit.coupling_errors else fitted_y
                        mean,covariance=np.asarray(gv.mean(original)),np.asarray(gv.evalcov(original))
                    scale = interpolation_scale(model, x)
                    problem = NumericFitProblem(BoundInterpolationModel(model,theory.coefficients,scale),means_x,mean,covariance,config.fit)
                    tasks.append(_Task(problem,criterion,config.predictive_samples.get(InterpolationKey(*group_key,time))))
                    task_labels.append(f"{'/'.join(group_key)} t/a²={time:g}, model {model_index}")
                    originals.append((x,fitted_y))
                pending[group_key].append((time,spec,tuple(indices)))
            if not pending[group_key]:
                exclusions.append(InterpolationExclusion(*group_key,None,None,'no usable flow times in the requested selection'))
    fits: list[InterpolationFit | str] = []
    evidence: list[ModelWeightEvidence | None] = []
    fit_progress = Progress(config.verbosity, "Interpolation", len(tasks))
    for index,outcome in enumerate(ordered_map(_solve,tasks,workers=config.workers,batch_size=4,
                                             on_wait=fit_progress.waiting if config.verbosity else None)):
        if isinstance(outcome,str):
            fits.append(outcome); evidence.append(None)
            fit_progress.advance(rejected=True, detail=f"{task_labels[index]}: {outcome}")
        else:
            solution,score = outcome
            fits.append(assemble_fit(tasks[index].problem,solution,*originals[index])); evidence.append(score)
            fit_progress.advance(flagged=solution.q_value is not None and solution.q_value < config.quality_threshold,
                                 detail=f"{task_labels[index]}: Q={solution.q_value}")
    completed: dict[str,list[InterpolationChannel]] = defaultdict(list)
    for group_key,targets in pending.items():
        if not targets:
            continue
        # Share lazy model-noise identities across time. Never eagerly clone
        # every member's entire upstream graph once per candidate model.
        accepted = [(time,spec,[(j,index) for j,index in enumerate(indices) if isinstance(fits[index],InterpolationFit)])
                    for time,spec,indices in targets]
        for time,spec,indices in targets:
            for j,index in enumerate(indices):
                if isinstance(fits[index],str):
                    exclusions.append(InterpolationExclusion(*group_key,time,j,fits[index]))
        composite = targets[0][1] if isinstance(targets[0][1],ModelAverage) else None
        sizes = [len(selected) for _,_,selected in accepted]
        total_models = len(composite.models) if composite is not None else 1
        progress.message(f"{'/'.join(group_key)}: retained {min(sizes)}–{max(sizes)}/{total_models} "
                         f"models per time over {len(targets)} times")
        fluctuations: IndependentFluctuations | None = None
        if composite is not None:
            # One input vector per accepted time spans all member sensitivities.
            inputs = tuple(value for _, _, selected in accepted if selected
                           for vector in originals[selected[0][1]] for value in vector)
            fluctuations = IndependentFluctuations(inputs)
            progress.message(f"{'/'.join(group_key)}: assembling model averages; "
                             "shared covariance retained, additional noise allocated only on evaluation")
        output: list[InterpolationAtTime] = []
        for time,spec,selected in accepted:
            if not selected:
                continue
            if isinstance(spec,ModelAverage):
                member_indices,indices = zip(*selected)
                scores = tuple(evidence[index] for index in indices)
                priors = tuple((spec.prior_weights or (1.,)*len(spec.models))[j] for j in member_indices)
                assert fluctuations is not None
                curve = AveragedInterpolationFit(tuple(fits[index] for index in indices),model_weights(scores,priors),scores,
                                                tuple(member_indices),fluctuations)
            else:
                curve = fits[selected[0][1]]
            output.append(InterpolationAtTime(time,curve))
        if output:
            completed[group_key[0]].append(InterpolationChannel(group_key[1],group_key[2],sources[group_key],tuple(output)))
    if not completed:
        reason = '; '.join(sorted({item.reason for item in exclusions}))
        progress.message(f"failed: no curves; {len(exclusions)} exclusions")
        raise InterpolationError(f'no interpolation curves could be produced: {reason or "empty time selection"}',tuple(exclusions))
    progress.message(f"complete: {len(completed)} region(s), "
                     f"{sum(len(channel.fits) for channels in completed.values() for channel in channels)} curves; "
                     f"{len(exclusions)} exclusions (see report)")
    return InterpolationResult(config,source,theory,tuple(InterpolatedRegion(region,tuple(completed[region.name]))
                               for region in config.regions if region.name in completed),tuple(exclusions))
