"""Direct joint interpolation/continuum stage, parallel numeric worker boundary."""
from __future__ import annotations

from pathlib import Path
from betafn._analysis_engine.data.checkpoints import checkpointed
from collections import defaultdict
from dataclasses import dataclass, field, replace
from decimal import Decimal
import gvar as gv
import numpy as np
from ..execution import ordered_map
from ..execution.progress import Progress
from ..fitting.covariance import CovariancePolicy, FullCovariance, UncorrelatedFit, validate_policy
from ..fitting.interpolation_fit import InterpolationFitOptions
from ..fitting.interpolation_models import interpolation_scale
from ..fitting.joint import JointModel, BoundJointModel, JointProblem, JointSolution, solve_joint
from ..fitting.joint_average import JointModelAverage, FlowTimeMeasure
from ..fitting.source_covariance import source_covariance
from ..theory import PerturbativeBetaFunction
from .chiral import Bounds, _bounds
from .joint_range import JointRange, JointRangeEvidence
from .continuum import ContinuumError, ContinuumExclusion, validate_selection, select_times
from .interpolation import InterpolationRegion
from .iv import InfiniteVolumeResult, InfiniteVolumeChannel

JointMetadata = tuple[tuple[str,str,str],tuple[float,...],tuple[float,...],tuple[float,...],
                      tuple[gv.GVar,...],tuple[gv.GVar,...],tuple[float,float]]


def _prediction_domain(domain: tuple[float, float], bounds: Bounds | None) -> tuple[float, float]:
    lower, upper = _bounds(bounds, 'prediction_range')
    if lower < 0 and np.isfinite(lower):
        raise ContinuumError('prediction_range must use nonnegative couplings')
    selected = max(domain[0], lower), min(domain[1], upper)
    if selected[0] >= selected[1]:
        raise ContinuumError('prediction_range must have a nonempty interval within fitted support')
    return selected


@dataclass(frozen=True)
class JointRegion:
    name: str
    bare_couplings: Bounds | None = None
    exclude_couplings: tuple[float,...] = ()
    model: JointModel | JointModelAverage | None = None

    def __post_init__(self) -> None:
        selection = InterpolationRegion(self.name,self.bare_couplings,exclude_couplings=self.exclude_couplings)
        object.__setattr__(self,'bare_couplings',selection.bare_couplings)
        object.__setattr__(self,'exclude_couplings',selection.exclude_couplings)
        if self.model is not None and not isinstance(self.model,(JointModel,JointModelAverage)):
            raise ValueError('joint region model must be JointModel or JointModelAverage')

    def includes(self, bare: Decimal) -> bool:
        return InterpolationRegion(self.name,self.bare_couplings,exclude_couplings=self.exclude_couplings).includes(bare)


@dataclass(frozen=True)
class DegreeSelection:
    """Choose an anchored-polynomial degree by the declared fit-quality rule."""

    degrees: tuple[int, ...]
    preference: tuple[int, ...]
    minimum_q: float

    def __post_init__(self) -> None:
        degrees, preference = tuple(self.degrees), tuple(self.preference)
        if (not degrees or any(type(degree) is not int or degree < 0 for degree in degrees)
                or any(type(degree) is not int for degree in preference)
                or len(set(degrees)) != len(degrees)
                or len(preference) != len(degrees) or set(preference) != set(degrees)):
            raise ValueError('degree selection needs distinct nonnegative degrees and a preference ordering')
        if not np.isfinite(self.minimum_q) or not 0 < self.minimum_q < 1:
            raise ValueError('degree selection minimum_q must be between zero and one')
        object.__setattr__(self, 'degrees', degrees)
        object.__setattr__(self, 'preference', preference)


@dataclass(frozen=True)
class JointInterpolationContinuum:
    model: JointModel | JointModelAverage = field(default_factory=JointModel)
    regions: tuple[JointRegion,...] = field(default_factory=lambda:(JointRegion('all'),))
    covariance: CovariancePolicy = field(default_factory=FullCovariance)
    times: Bounds | None = None
    flow_times: tuple[float,...] | None = None
    flows: tuple[str,...] | None = None
    observables: tuple[str,...] | None = None
    fit: InterpolationFitOptions = field(default_factory=InterpolationFitOptions)
    workers: int = 1
    verbosity: int = 0
    maximum_covariance_points: int = 1024
    common_continuum: bool = False
    time_measure: FlowTimeMeasure | None = None
    prediction_range: Bounds | None = None
    range_selection: JointRange | None = JointRange()
    degree_selection: DegreeSelection | None = None
    #: Observable whose infinite-volume coupling, at the same bare coupling, flow and flow time, is the abscissa of
    #: the fitted beta functions; None uses each channel's own coupling. With a running-mass channel ('dirac') and a
    #: coupling at the same heat-trace scale ('staticmu') this fits gamma_m as a function of that coupling.
    abscissa: str | None = None
    #: True fits every bare coupling at the selected times all of them cover. False lets each bare coupling enter
    #: with every selected time it covers, for channels whose flow-time coverage depends on the bare coupling (the
    #: running mass at the heat-trace scale reaches only small t at strong coupling). Toolkit choice.
    common_times: bool = True

    checkpoint_path: str | Path | None = None
    load_checkpoint: bool = False
    save_checkpoint: bool = False
    production: bool | str = False
    _production_origin: str | None = None

    def __post_init__(self) -> None:
        from .production import validate_production_selector
        validate_production_selector(self.production)
        validate_selection(self)
        _prediction_domain((0., np.inf), self.prediction_range)
        if self.prediction_range is not None:
            object.__setattr__(self, 'prediction_range', tuple(self.prediction_range))
        if self.range_selection is not None and not isinstance(self.range_selection,JointRange):
            raise ValueError("range_selection must be JointRange or None")
        if self.degree_selection is not None:
            from ..fitting.anchored import AnchoredPolynomialModel
            if (not isinstance(self.degree_selection, DegreeSelection)
                    or not isinstance(self.model, JointModel)
                    or not isinstance(self.model.continuum, AnchoredPolynomialModel)
                    or len(self.regions) != 1 or self.regions[0].model is not None
                    or self.common_continuum):
                raise ValueError('degree selection requires one region and one anchored-polynomial model')
        validate_policy(self.covariance)
        if self.abscissa is not None:
            if not isinstance(self.abscissa, str) or not self.abscissa:
                raise ValueError('abscissa must name an observable')
            if not self.observables or self.abscissa in self.observables:
                raise ValueError('an abscissa needs explicit observables for the fitted beta functions, without it')
            if self.common_continuum or self.range_selection is not None or self.degree_selection is not None:
                raise ValueError('an abscissa is supported without common_continuum, range_selection and degree_selection')
        if not isinstance(self.common_times, bool):
            raise ValueError('common_times must be boolean')
        if not self.common_times and (self.time_measure is not None or self.range_selection is not None):
            raise ValueError('common_times=False is supported without time_measure and range_selection')
        if not isinstance(self.common_continuum, bool):
            raise ValueError('common_continuum must be bool')
        if not isinstance(self.model,(JointModel,JointModelAverage)) or not isinstance(self.fit,InterpolationFitOptions):
            raise ValueError('joint configuration needs JointModel/JointModelAverage and InterpolationFitOptions')
        if self.time_measure is not None and not isinstance(self.time_measure,FlowTimeMeasure):
            raise ValueError('time_measure must be a FlowTimeMeasure')
        if not self.regions or any(not isinstance(r,JointRegion) for r in self.regions) or len({r.name for r in self.regions})!=len(self.regions):
            raise ValueError('joint regions require unique names; ranges may overlap')

    @checkpointed("joint")
    def run(self, source: InfiniteVolumeResult, *, theory: PerturbativeBetaFunction) -> JointResult:
        theory.require_gradient_flow()
        if not isinstance(source,InfiniteVolumeResult):
            raise ContinuumError('joint analysis requires the infinite-volume result')
        if self.degree_selection is not None:
            return _select_degree(source, self, theory)
        if isinstance(self.model,JointModelAverage) or any(isinstance(r.model,JointModelAverage) for r in self.regions):
            from .joint_average import run_joint_average
            return run_joint_average(source,self,theory)
        return _run(source,self,theory)

    def _anchored(self) -> tuple:
        """Anchored continuum families of this configuration (theories without perturbative matching)."""
        from ..fitting.anchored import AnchoredPolynomialModel
        models = (self.model, *(region.model for region in self.regions if region.model is not None))
        return tuple(m.continuum for m in models if isinstance(m, JointModel) and isinstance(m.continuum, AnchoredPolynomialModel))

    def report(self) -> str:
        anchored = self._anchored()
        return '\n'.join(('Joint interpolation/continuum configuration',
            (f'model={self.model}; covariance={self.covariance}' if self.degree_selection is None else
             f'model template={self.model}; degree scan={self.degree_selection}; covariance={self.covariance}'),
            f'common continuum across selected energy operators={self.common_continuum}; operator-specific cutoff coefficients',
            f'flow-time measure={self.time_measure or "saved points (discrete sum)"}',
            f'prediction range={self.prediction_range or "automatic"}; output cut only, all selected data still fitted',
            f'automatic coupling-range selection={self.range_selection}',
            f'times={self.times or "all"}; explicit times={self.flow_times or "all"}; '
            f'{"times common to all bare couplings" if self.common_times else "each bare coupling at the selected times it covers"}; '
            f'coupling errors={self.fit.coupling_errors}; workers={self.workers}',
            ('Input: infinite-volume g² and beta; full original cross-time and x-beta covariance propagated.'
             if self.abscissa is None else
             f'Input: infinite-volume beta of {self.observables} against the infinite-volume coupling of {self.abscissa!r} '
             'at the same bare coupling, flow and flow time; full original covariance propagated.'),
            'Covariance evaluated through original primary uncertainty factors to avoid derivative cancellation; no positive modes discarded.',
            ('TRF; Bruno-Sommer Gauss-Newton parameter response (leading order in the errors).'
             if isinstance(self.covariance, UncorrelatedFit) else 'TRF; residual-Hessian local response.'),
            'No statistical SVD cut or chi² error rescaling.',
            ('Continuum PT matching is exact; each cutoff term vanishes as a²/t -> 0.' if not anchored else
             'No perturbative matching: the continuum is anchored on exact end-point knowledge ('
             + '; '.join(model.describe() for model in anchored) + '); each cutoff term vanishes as a²/t -> 0.'),
            'RBF extension uses separate x/beta weight blocks on (log(t/a²),g²); original cross-covariance retained in errors/Q.',
            'ShiftedErrors joint extension shifts all observed x and beta coherently; not a published joint prescription.',
            'Kernel parameters and estimated covariance held fixed; Q is a Gaussian tangent approximation.',
            'Domain is the full measured g² envelope of the joint inputs, across selected times and operators; no truncation to slice intersections.',
            'Cutoff motivation: https://doi.org/10.1007/JHEP09(2014)018; polynomial/rational artifact ansatz is a toolkit choice.',
            'Rational cutoff positivity: https://doi.org/10.1137/24M1632139; positive Bernstein denominator, constant numerator allowed, no asymptotic matching imposed on cutoff coefficients.',
            'Parameter covariance and general-weight Q: https://doi.org/10.1016/j.cpc.2022.108643, Appendix A (A.2)-(A.3), Eqs. (2.13), (2.18).',
            'Author implementation cross-check: https://github.com/mbruno46/chiexp/tree/e8cc7a89144fbbb411ecb5991516c266041065ae (Python and MATLAB).',
            'Flow-beta convention and sequential reference: https://doi.org/10.1103/PhysRevD.108.014502',
            ('GF perturbative coefficients: https://doi.org/10.1007/JHEP06(2019)121, Eq. (90)' if not anchored else
             'Anchored continuum family: fitting/anchored.py; end-point data from the theory reference (theory/).'),
            *self._four_loop_note()))

    def _four_loop_note(self) -> tuple[str, ...]:
        models = (self.model, *(region.model for region in self.regions if region.model is not None))
        members = [member for m in models for member in getattr(m, 'models', (m,))]
        if not any(getattr(getattr(m, 'continuum', None), 'matching_loops', 0) == 4 for m in members):
            return ()
        from ..theory.four_loop_gf import SOURCE
        return (f'Four-loop GF coefficient b3^GF matched exactly (preliminary; sampling error only): {SOURCE}.',)


@dataclass(frozen=True)
class JointCurve:
    region: str
    flow: str
    observable: str
    bare_couplings: tuple[float,...]
    flow_times: tuple[float,...]
    point_times: tuple[float,...]
    coordinates: tuple[gv.GVar,...]
    values: tuple[gv.GVar,...]
    bound: BoundJointModel
    domain: tuple[float,float]
    parameters: tuple[gv.GVar,...]
    evidence: JointSolution
    point_observables: tuple[str, ...] = ()
    range_evidence: JointRangeEvidence | None = None

    @property
    def observables(self) -> tuple[str, ...]:
        return self.bound.observables or (self.observable,)

    @property
    def pole_free_domain(self) -> tuple[float, float] | None:
        return self.bound.continuum.pole_free_domain

    def _coordinates(self, coupling: float | np.ndarray, inverse_time: float,
                     extrapolate: bool) -> np.ndarray:
        if not isinstance(extrapolate, bool):
            raise ContinuumError('extrapolate must be bool')
        if extrapolate and (self.pole_free_domain is None or inverse_time != 0):
            raise ContinuumError('explicit continuation requires a rational continuum and inverse_time=0')
        domain = self.pole_free_domain if extrapolate else self.domain
        x = np.asarray(coupling,dtype=float)
        if not np.all(np.isfinite(x)) or np.any(x<domain[0]) or np.any(x>domain[1]):
            raise ContinuumError('joint prediction outside its declared coupling domain')
        return x

    def evaluate(self, coupling: float | np.ndarray, *, inverse_time: float = 0.,
                 observable: str | None = None, extrapolate: bool = False) -> np.ndarray:
        x = self._coordinates(coupling,inverse_time,extrapolate)
        if not np.isfinite(inverse_time) or inverse_time<0 or inverse_time>1/min(self.flow_times):
            raise ContinuumError('inverse_time must lie between zero and the largest fitted inverse time')
        return self.bound.evaluate(x,np.asarray(inverse_time),np.asarray(self.parameters,dtype=object), observable)

    def shifted_error(self, coupling: float | np.ndarray, *, inverse_time: float = 0.,
                      observable: str | None = None, extrapolate: bool = False) -> np.ndarray | None:
        shift = self.evidence.shifted_parameters
        if shift is None:
            return None
        # Exact difference of predictions from the two refits, including for
        # nonlinear/rational continuum families; no Gaussian reconstruction.
        x = self._coordinates(coupling,inverse_time,extrapolate)
        if not np.isfinite(inverse_time) or not 0<=inverse_time<=1/min(self.flow_times):
            raise ContinuumError('inverse_time lies outside the continuum extrapolation domain')
        plus,minus = (self.bound.evaluate(x,np.asarray(inverse_time),p,observable) for p in shift)
        return np.abs(plus-minus)/2



@dataclass(frozen=True)
class JointResult:
    configuration: JointInterpolationContinuum
    source: InfiniteVolumeResult
    theory: PerturbativeBetaFunction
    curves: tuple[JointCurve,...]
    exclusions: tuple[ContinuumExclusion,...]
    degree_evidence: DegreeSelectionEvidence | None = None

    def report(self) -> str:
        lines = [self.configuration.report().replace('configuration','completed result',1)]
        if self.degree_evidence is not None:
            lines.append(f'degree selection: {self.degree_evidence.selected_degree}')
            for candidate in self.degree_evidence.candidates:
                quality = 'Q unavailable' if candidate.q_value is None else f'Q={candidate.q_value:g}'
                lines.append(f'  degree {candidate.degree}: ' +
                             (quality if candidate.error is None else candidate.error))
        for curve in self.curves:
            if curve.range_evidence is not None:
                lines.append(curve.range_evidence.report())
            q = curve.evidence.quality
            lines.extend((f'{curve.region}/{curve.flow}/{curve.observable}: bare couplings={curve.bare_couplings}; times={curve.flow_times}',
                f'  chi²={q.statistic:.6g}, nominal dof={q.residual_dof}, chi²/dof={q.statistic/q.residual_dof:.6g}; expected chi²={q.expected_statistic:.6g}, chi²/expected chi²={q.normalized_statistic:.6g}; Q={q.q_description}',
                f'  Q method={q.q_method}; weight correlation/design condition={q.covariance_condition:.3g}/{q.design_condition:.3g}',
                f'  null spectrum numerical bound={q.null_roundoff_tolerance:.3g}, minimum eigenvalue={q.null_min_eigenvalue:.3g}; {q.null_roundoff_modes} unresolved/null modes (not a statistical SVD cut)',
                f'  model={curve.bound.model}; operators={curve.observables}; physical parameters={curve.bound.parameter_count}; domain={curve.domain}; weights={curve.evidence.weights}; evaluations={curve.evidence.evaluations}; scaled score={curve.evidence.optimality:.3g}',
                f'  parameter response={curve.evidence.response_method}'))
        lines.extend(f'excluded {e.region}/{e.flow}/{e.observable}: {e.reason}' for e in self.exclusions)
        return '\n'.join(lines)


@dataclass(frozen=True)
class DegreeCandidate:
    degree: int
    curves: tuple[JointCurve, ...]
    exclusions: tuple[ContinuumExclusion, ...]
    q_value: float | None
    error: str | None = None


@dataclass(frozen=True)
class DegreeSelectionEvidence:
    selected_degree: int
    candidates: tuple[DegreeCandidate, ...]


def _select_degree(source, configuration, theory):
    """Reproduce the degree scan, retaining every candidate and its failures."""
    selection = configuration.degree_selection
    candidates = []
    results = {}
    for degree in selection.degrees:
        model = replace(configuration.model,
                        continuum=replace(configuration.model.continuum, degree=degree))
        candidate_config = replace(configuration, model=model, degree_selection=None,
                                   checkpoint_path=None, load_checkpoint=False, save_checkpoint=False)
        try:
            result = _run(source, candidate_config, theory)
            if len(result.curves) != 1:
                raise ContinuumError('degree selection requires exactly one fitted curve')
            q = result.curves[0].evidence.quality.q_value
            q = None if q is None else float(q)
            candidates.append(DegreeCandidate(degree, result.curves, result.exclusions, q))
            results[degree] = result
        except Exception as error:
            candidates.append(DegreeCandidate(degree, (), (), None,
                                              f'{type(error).__name__}: {error}'))
    if not results:
        raise ContinuumError('every degree-selection fit failed: ' +
                             '; '.join(f'{item.degree}: {item.error}' for item in candidates))
    by_degree = {candidate.degree: candidate for candidate in candidates}
    selected = next((degree for degree in selection.preference
                     if degree in results and by_degree[degree].q_value is not None
                     and by_degree[degree].q_value > selection.minimum_q), max(results))
    return replace(results[selected], configuration=configuration,
                   degree_evidence=DegreeSelectionEvidence(selected, tuple(candidates)))


def _check_one_loop(source: InfiniteVolumeResult, config: JointInterpolationContinuum,
                    theory: PerturbativeBetaFunction) -> None:
    """Reject an exact one-loop-artifact cutoff on a theory or data it does not describe (invariants 11, 20).

    Raised, not recorded as an exclusion: it is a configuration error, not a property of one fit group."""
    from ..fitting.cutoff_compactified import CutoffCompactified
    models = [config.model, *(r.model for r in config.regions if r.model is not None)]
    artifacts = [m.artifacts for m in models if isinstance(m, JointModel)]
    artifacts += [m.artifacts for a in models if isinstance(a, JointModelAverage) for m in a.models]
    one_loop = {a.one_loop for a in artifacts if isinstance(a, CutoffCompactified) and a.one_loop is not None}
    if not one_loop:
        return
    if not config.common_continuum:
        raise ContinuumError('the exact one-loop artifact is operator specific: fit with common_continuum=True')
    processing = getattr(getattr(source, 'source', None), 'source', None)
    ensembles = getattr(processing, 'ensembles', None)
    if ensembles is None:
        raise ContinuumError('the exact one-loop artifact needs the processing record of the fitted data')
    corrections = [c.correction for e in ensembles for c in e.channels
                   if (config.flows is None or c.flow in config.flows)
                   and (config.observables is None or c.observable in config.observables)]
    try:
        for artifact in sorted(one_loop, key=repr):
            artifact.check_setup(theory.nf, corrections)
    except ValueError as error:
        raise ContinuumError(str(error)) from error


def _prepare(source: InfiniteVolumeResult, config: JointInterpolationContinuum, theory: PerturbativeBetaFunction
             ) -> tuple[list[JointProblem], list[JointMetadata], list[ContinuumExclusion]]:
    groups: dict[tuple[str,str,str],list[tuple[float,InfiniteVolumeChannel]]] = defaultdict(list)
    for region in config.regions:
        for trajectory in source.trajectories:
            bare = trajectory.key.identity[0]
            if not region.includes(bare):
                continue
            for c in trajectory.channels:
                if (config.flows is None or c.flow in config.flows) and (config.observables is None or c.observable in config.observables):
                    groups[(region.name,c.flow,'common' if config.common_continuum else c.observable)].append((float(bare),c))
    abscissae: dict[tuple[float,str],InfiniteVolumeChannel] = {}
    if config.abscissa is not None:
        for trajectory in source.trajectories:
            for c in trajectory.channels:
                if c.observable == config.abscissa:
                    abscissae[float(trajectory.key.identity[0]),c.flow] = c
    _check_one_loop(source, config, theory)
    tasks: list[JointProblem] = []
    metadata: list[JointMetadata] = []
    exclusions: list[ContinuumExclusion] = []
    progress = Progress(config.verbosity,'Joint continuum')
    for key,inputs in sorted(groups.items()):
        inputs.sort(key=lambda pair:(pair[0], pair[1].observable))
        try:
            operators = tuple(sorted({c.observable for _,c in inputs})) if config.common_continuum else ()
            if config.common_continuum and not getattr(source, 'combined', ()):
                # Combined datasets (combine_infinite_volume) have their own bare couplings each.
                sets = [{c.observable for b,c in inputs if b == bare} for bare in {b for b,_ in inputs}]
                if any(s != set(operators) for s in sets):
                    raise ContinuumError('common continuum requires the same selected operators at every bare coupling')
            if config.abscissa is not None:
                missing = sorted(b for b,c in inputs if (b,c.flow) not in abscissae)
                if missing:
                    raise ContinuumError(f'abscissa {config.abscissa!r} missing at bare couplings {missing}')
                xs = [abscissae[b,c.flow] for b,c in inputs]
            else:
                xs = [c for _,c in inputs]
            covered = [set(c.beta_flow_times)&set(a.flow_times) for (_,c),a in zip(inputs,xs)]
            times = select_times(set.intersection(*covered) if config.common_times else set.union(*covered),config)
            pairs = [(t,i) for t in times for i in range(len(inputs)) if t in covered[i]]
            n = len(pairs)
            if n*(2 if config.fit.coupling_errors else 1)>config.maximum_covariance_points:
                raise ContinuumError('joint covariance point limit exceeded; choose explicit flow_times or raise maximum_covariance_points')
            maps = [(dict(zip(a.flow_times,a.coupling)),dict(zip(c.beta_flow_times,c.beta))) for (_,c),a in zip(inputs,xs)]
            x = tuple(maps[i][0][t] for t,i in pairs)
            y = tuple(maps[i][1][t] for t,i in pairs)
            point_times = tuple(t for t,_ in pairs)
            point_observables = tuple(inputs[i][1].observable for _,i in pairs)
            # The joint surface is fitted to all these coordinates at once.
            # Its coupling support is the full envelope of fitted inputs;
            # separate time/operator slices need not cover identical ranges.
            domain = float(np.min(gv.mean(x))), float(np.max(gv.mean(x)))
            if domain[0]>=domain[1] or domain[0]<=0:
                raise ContinuumError('positive couplings and a nonempty fitted coupling range required')
            selection = next(r for r in config.regions if r.name==key[0])
            model = selection.model or config.model
            scale = interpolation_scale(model.continuum, x)
            values = (*x,*y) if config.fit.coupling_errors else y
            bound = BoundJointModel(model,theory.coefficients,float(scale),operators)
            quadrature = None
            if config.time_measure is not None:
                quadrature = np.repeat(config.time_measure.weights(np.asarray(times)),len(inputs))/max(1,len(operators))
            tasks.append(JointProblem(bound,np.asarray(gv.mean(x)),
                         np.asarray(point_times),np.asarray(gv.mean(values)),source_covariance(values),
                         config.fit,config.covariance,point_observables if operators else None,quadrature))
            bares = tuple(sorted({inputs[i][0] for _,i in pairs}))
            metadata.append((key,bares,times,point_times,x,y,domain))
            progress.message(f'{"/".join(key)}: {len(set(b for b,_ in inputs))} bare couplings, {len(times)} times; '
                             f'operators={operators or (key[2],)}; {n-bound.parameter_count} residual dof; '
                             f'pole-free domain={bound.continuum.pole_free_domain}')
        except ValueError as error:
            exclusions.append(ContinuumExclusion(*key,None,str(error)))
    return tasks,metadata,exclusions


def _run(source: InfiniteVolumeResult, config: JointInterpolationContinuum, theory: PerturbativeBetaFunction) -> JointResult:
    tasks,metadata,exclusions = _prepare(source,config,theory)
    progress = Progress(config.verbosity,'Joint continuum')
    curves: list[JointCurve] = []
    for task,meta,solution in zip(tasks,metadata,ordered_map(solve_joint,tasks,workers=config.workers,on_wait=progress.waiting)):
        key,bares,times,point_times,x,y,domain = meta
        if isinstance(solution,str):
            exclusions.append(ContinuumExclusion(*key,None,solution)); progress.message(f'{"/".join(key)} rejected: {solution}')
            continue
        # NumPy pickling does not retain a read-only flag: freeze again in the
        # parent before exposing numerical evidence as a scientific snapshot.
        solution = replace(solution)
        values = (*x,*y) if config.fit.coupling_errors else y
        parameters = tuple(gv.gvar_function(values,float(m),row) for m,row in zip(solution.means,solution.response))
        domain = _prediction_domain(domain, config.prediction_range)
        curve=JointCurve(*key,bares,times,point_times,x,y,task.bound,domain,parameters,solution,
                         task.observables or ())
        if config.range_selection is not None:
            evidence=config.range_selection.run(curve,source,config)
            curve=replace(curve,domain=_prediction_domain(evidence.selected,config.prediction_range),range_evidence=evidence)
        curves.append(curve)
        progress.message(f'{"/".join(key)} complete: Q={solution.quality.q_value:.4g}; {solution.evaluations} evaluations')
    if not curves:
        raise ContinuumError('no joint fits: '+'; '.join(e.reason for e in exclusions))
    return JointResult(config,source,theory,tuple(curves),tuple(exclusions))
