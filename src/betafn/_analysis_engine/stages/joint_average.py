"""Streaming joint model/window averages with original-source dependencies."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import gvar as gv
import numpy as np
from scipy.special import logsumexp
from scipy import linalg

from ..execution import ordered_map
from ..execution.progress import Progress
from ..fitting.covariance import UncorrelatedFit, FitQuality, WeightEvidence
from ..fitting.joint import BoundJointModel, JointProblem, solve_joint
from ..fitting.joint_average import (JointModelAverage, JointWeighting, JointWeightEvidence,
                                   joint_information_score, gaussian_mixture_interval)
from ..fitting.source_covariance import source_covariance
from ..fitting.prediction_coordinates import RationalPredictionCoordinates
from ..fitting.interpolation_models import interpolation_scale
from ..theory import PerturbativeBetaFunction
from .continuum import ContinuumError, ContinuumExclusion
from .iv import InfiniteVolumeResult
from .chiral import Bounds
from .joint_range import JointRange, JointRangeEvidence
from .joint import JointInterpolationContinuum, JointResult, _prepare, _check_one_loop


@dataclass(frozen=True)
class _StoredResponse:
    value: np.ndarray | Path

    def read(self) -> np.ndarray:
        # Open a mapping only while evaluating this member. Keeping one open
        # mapping per fit exhausts file descriptors in very large scans.
        return np.load(self.value,mmap_mode='r',allow_pickle=False) if isinstance(self.value,Path) else self.value


class _ResponseStore:
    """Keep at most 64 MiB of numeric responses in RAM, then use read-only maps.

    This bounds retained fit-response storage; source covariance and worker
    scratch are separately bounded by maximum_covariance_points/workers.
    Files belong to the returned result and disappear when it is released.
    """
    def __init__(self) -> None:
        self._directory: TemporaryDirectory[str] = TemporaryDirectory(prefix='gfrg-joint-')
        self._resident: int = 0
        self._count: int = 0
        self._source_covariances: dict[tuple[int, ...], tuple[tuple[gv.GVar, ...], np.ndarray]] = {}

    def source_covariance(self, sources: tuple[gv.GVar, ...]) -> np.ndarray:
        """Covariance of one curve's input sources, evaluated once per result.

        Evaluating it walks the full upstream ancestry (seconds and hundreds of
        MB per call); region curves and their UV-selected copies share the same
        sources. Keyed by object identity, which the stored sources keep alive.
        """
        key = tuple(id(v) for v in sources)
        cached = self._source_covariances.get(key)
        if cached is None:
            covariance = source_covariance(sources)
            covariance.setflags(write=False)
            cached = self._source_covariances[key] = (sources, covariance)
        return cached[1]

    def retain(self, array: np.ndarray) -> _StoredResponse:
        if self._resident + array.nbytes <= 64 * 1024**2:
            self._resident += array.nbytes
            result = np.array(array, copy=True)
            result.setflags(write=False)
            return _StoredResponse(result)
        path = Path(self._directory.name) / f'{self._count}.npy'
        self._count += 1
        np.save(path, array, allow_pickle=False)
        return _StoredResponse(path)


@dataclass(frozen=True)
class JointMemberEvidence:
    """Small retained evidence; neither covariance matrices nor latent arrays."""
    means: np.ndarray
    quality: FitQuality
    weights: WeightEvidence
    evaluations: int
    optimality: float
    response_method: str
    hyperparameters: tuple[tuple[str, float], ...] = ()
    parameter_trace: tuple[tuple[float, ...], ...] = ()
    positive: object | None = field(default=None,repr=False,compare=False)
    residual_diagnostics: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        means = np.array(self.means,copy=True)
        means.setflags(write=False)
        object.__setattr__(self,'means',means)


@dataclass(frozen=True)
class JointAverageMember:
    model_index: int
    window_index: int
    window: tuple[float, float]
    bound: BoundJointModel
    domain: tuple[float, float]
    sources: tuple[gv.GVar, ...]
    evidence: JointMemberEvidence
    _response: _StoredResponse = field(repr=False,compare=False)
    _parameter_covariance: _StoredResponse = field(repr=False,compare=False)
    weight_evidence: JointWeightEvidence
    prior: float
    _prediction_coordinates: RationalPredictionCoordinates | None = field(default=None,repr=False,compare=False)
    _prediction_response: _StoredResponse | None = field(default=None,repr=False,compare=False)
    _prediction_covariance: _StoredResponse | None = field(default=None,repr=False,compare=False)
    _prior_covariance: _StoredResponse | None = field(default=None,repr=False,compare=False)

    def __post_init__(self) -> None:
        if self._prior_covariance is not None and self._prediction_coordinates is not None:
            raise ContinuumError('Gaussian-prior shrinkage covariance is defined in fit coordinates only')

    @property
    def prior_covariance(self) -> np.ndarray | None:
        """Data-independent Bayes-risk covariance of a Gaussian-prior fit; None for flat priors."""
        return None if self._prior_covariance is None else self._prior_covariance.read()

    @property
    def parameters(self) -> tuple[gv.GVar, ...]:
        return tuple(gv.gvar_function(self.sources, float(mean), row)
                     for mean, row in zip(self.evidence.means, self.response))

    @property
    def response(self) -> np.ndarray:
        return self._response.read()

    @property
    def parameter_covariance(self) -> np.ndarray:
        return self._parameter_covariance.read()

    @property
    def prediction_response(self) -> np.ndarray:
        return self.response if self._prediction_response is None else self._prediction_response.read()

    @property
    def prediction_covariance(self) -> np.ndarray:
        """Within-member covariance: sampling response plus any Gaussian-prior shrinkage."""
        base = self.parameter_covariance if self._prediction_covariance is None else self._prediction_covariance.read()
        return base if self._prior_covariance is None else base + self.prior_covariance

    def linearized_prediction(self, x: np.ndarray, inverse_time: float,
                              observable: str | None) -> tuple[np.ndarray, np.ndarray]:
        if self._prediction_coordinates is None:
            local = gv.gvar_factory()(self.evidence.means,np.ones(self.bound.parameter_count))
            value = self.bound.evaluate(np.asarray(x).ravel(),np.asarray(inverse_time),local,observable)
            return np.asarray(gv.mean(value)),np.asarray(gv.deriv(value,local))
        mean = self.bound.evaluate(np.asarray(x).ravel(),np.asarray(inverse_time),self.evidence.means,observable)
        derivative = self._prediction_coordinates.gradient(self.bound,x,inverse_time,observable)
        return np.asarray(mean),derivative

    def prediction(self, x: np.ndarray, inverse_time: float, observable: str | None,
                   *, display: bool = False) -> np.ndarray:
        if self._prediction_coordinates is not None:
            mean, derivative = self.linearized_prediction(x,inverse_time,observable)
            if display:
                error = gv.gvar_factory()(np.zeros(self.bound.parameter_count),self.prediction_covariance)
                return np.asarray(mean+derivative@error).reshape(np.shape(x))
            gain = derivative@self.prediction_response
            return np.asarray([gv.gvar_function(self.sources,float(m),row) for m,row in zip(mean,gain)]).reshape(np.shape(x))
        parameters = (gv.gvar_factory()(self.evidence.means, self.prediction_covariance) if display
                      else np.asarray(self.parameters, dtype=object))
        return self.bound.evaluate(x, np.asarray(inverse_time), parameters, observable)


@dataclass(frozen=True)
class JointAveragedCurve:
    region: str
    flow: str
    observable: str
    bare_couplings: tuple[float, ...]
    observables: tuple[str, ...]
    members: tuple[JointAverageMember, ...]
    weights: tuple[float, ...]
    _sources: tuple[gv.GVar, ...] = field(repr=False, compare=False)
    _storage: _ResponseStore = field(repr=False, compare=False)
    _mixture_cache: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list,init=False,repr=False,compare=False)

    prediction_range: tuple[float | None, float | None] | None = None
    range_evidence: JointRangeEvidence | None = None
    range_policy: JointRange | None = None

    @property
    def domain(self) -> tuple[float, float]:
        from .joint import _prediction_domain
        envelope = min(m.domain[0] for m in self.members), max(m.domain[1] for m in self.members)
        return _prediction_domain(self.range_evidence.selected if self.range_evidence is not None else envelope, self.prediction_range)

    @property
    def pole_free_domain(self) -> tuple[float, float] | None:
        domains = tuple(m.bound.continuum.pole_free_domain for m in self.members)
        return None if any(d is None for d in domains) else (0., min(d[1] for d in domains))

    def _coordinates(self, coupling: float | np.ndarray, inverse_time: float,
                     extrapolate: bool = False) -> np.ndarray:
        x = np.asarray(coupling, dtype=float)
        if not isinstance(extrapolate, bool):
            raise ContinuumError('extrapolate must be bool')
        if extrapolate and (self.pole_free_domain is None or inverse_time != 0):
            raise ContinuumError('explicit continuation requires a rational continuum and inverse_time=0')
        domain = self.pole_free_domain if extrapolate else self.domain
        if not np.all(np.isfinite(x)) or np.any(x < domain[0]) or np.any(x > domain[1]):
            raise ContinuumError('joint average prediction outside its declared coupling domain')
        if not np.isfinite(inverse_time) or inverse_time < 0:
            raise ContinuumError('inverse time must be finite and nonnegative')
        if inverse_time and any(not m.window[0] <= 1/inverse_time <= m.window[1] for m in self.members):
            raise ContinuumError('finite-spacing average requires time inside every member window')
        return x

    def moments(self, coupling: float | np.ndarray, *, inverse_time: float = 0.,
                observable: str | None = None, extrapolate: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Fast marginal mean/sdev for presentation; never allocates model worlds."""
        x = self._coordinates(coupling, inverse_time, extrapolate)
        mean = np.zeros_like(x)
        variance = np.zeros_like(x)
        # Weighted online moments avoid subtracting two large second moments.
        mass = 0.
        for member, weight in zip(self.members, self.weights):
            if not weight:
                continue
            value = member.prediction(x, inverse_time, observable, display=True)
            m, s = np.asarray(gv.mean(value)), np.asarray(gv.sdev(value))
            delta = m - mean
            total = mass + weight
            variance += weight*s*s + mass*weight/total*delta*delta
            mean += weight/total*delta
            mass = total
        return mean, np.sqrt(variance)

    def evaluate(self, coupling: float | np.ndarray, *, inverse_time: float = 0.,
                 observable: str | None = None, extrapolate: bool = False) -> np.ndarray:
        """Full mixture covariance and weighted covariance with every ancestor.

        Independent model-world noise supplies the difference between mixture
        variance and weighted-estimator variance. Weights are held fixed here;
        repeated full refits assess their sampling variability separately.
        """
        x = self._coordinates(coupling, inverse_time, extrapolate)
        positions = {id(v):i for i,v in enumerate(self._sources)}
        count = sum(m.bound.parameter_count for m in self.members)
        gain = np.zeros((x.size,len(self._sources)))
        noise_gain = np.zeros((x.size,count))
        spread_gain = np.zeros((x.size,len(self.members)))
        mean = np.zeros(x.size)
        start = 0
        for i,(member,weight) in enumerate(zip(self.members,self.weights)):
            k = member.bound.parameter_count
            prediction,derivative = member.linearized_prediction(x,inverse_time,observable)
            mean += weight*prediction
            indices = np.array([positions[id(v)] for v in member.sources])
            # Repeated references (e.g. identical duplicate operators) add.
            np.add.at(gain,(np.arange(x.size)[:,None],indices[None,:]),weight*(derivative@member.prediction_response))
            noise_gain[:,start:start+k] = np.sqrt(weight)*derivative
            spread_gain[:,i] = np.sqrt(weight)*prediction
            start += k
        spread_gain -= mean[:,None]*np.sqrt(self.weights)[None,:]
        estimator = np.array([gv.gvar_function(self._sources,float(m),row) for m,row in zip(mean,gain)])
        # A single flat-prior member has no correction; a Gaussian-prior member
        # carries its shrinkage covariance even when it is the only member.
        if sum(w>0 for w in self.weights)>1 or any(m.prior_covariance is not None for m in self.members):
            noise,spread = self._parameter_noise()
            estimator = estimator+noise_gain@noise+spread_gain@spread
        return estimator.reshape(x.shape)

    def interval(self, coupling: float | np.ndarray, *, probability: float = .68,
                 inverse_time: float = 0., observable: str | None = None,
                 extrapolate: bool = False) -> tuple[np.ndarray,np.ndarray]:
        """Marginal equal-tailed interval; retains the local Gaussian member approximation."""
        x = self._coordinates(coupling,inverse_time,extrapolate)
        values = [m.prediction(x,inverse_time,observable,display=True) for m in self.members]
        return gaussian_mixture_interval(np.array([gv.mean(v) for v in values]),
            np.array([gv.sdev(v) for v in values]),np.array(self.weights),probability)

    def _parameter_noise(self) -> tuple[np.ndarray,np.ndarray]:
        """Compact coefficient-space correction, shared by all evaluations.

        For stacked local prediction coordinates with covariance C_ij, independent
        coefficient noises have D_ij = delta_ij C_ii - sqrt(w_i*w_j) C_ij.
        D is PSD by weighted Cauchy--Schwarz. Applying sqrt(w_i)*J_i gives
        sum(w_i C_prediction_i) - C_weighted_estimator. This is algebraically
        the ADR-0001 model-world construction without a world per source/model.
        """
        if self._mixture_cache:
            return self._mixture_cache[0]
        sizes = [m.bound.parameter_count for m in self.members]
        count = sum(sizes)
        positions = {id(v):i for i,v in enumerate(self._sources)}
        response = np.zeros((count,len(self._sources)))
        correction = np.zeros((count,count),order='F')
        start = 0
        for member,weight,k in zip(self.members,self.weights,sizes):
            indices = np.array([positions[id(v)] for v in member.sources])
            block = response[start:start+k]
            np.add.at(block,(np.arange(k)[:,None],indices[None,:]),np.sqrt(weight)*member.prediction_response)
            correction[start:start+k,start:start+k] = member.prediction_covariance
            start += k
        if len(self.members) == 1:
            # The sampling-mixture correction is identically zero. Subtracting
            # two large copies can invent covariance in flat-cutoff directions
            # where the low-rank coefficient-prior term is exactly zero.
            prior = self.members[0].prior_covariance
            correction[:] = 0. if prior is None else prior
        else:
            correction -= response@self._storage.source_covariance(self._sources)@response.T
        del response
        # Avoid multiple full coefficient-covariance temporaries. The matrix
        # products are symmetric up to roundoff; LAPACK reads one triangle.
        variances = np.diag(correction)
        tolerance = 128*count*np.finfo(float).eps*max(float(np.max(abs(variances))),1e-300)
        if np.min(variances)<-tolerance:
            raise ContinuumError('indefinite mixture correction covariance')
        scales = np.sqrt(np.maximum(variances,0.))
        zero = scales==0
        if np.any(zero):
            if np.max(abs(correction[zero]))>tolerance:
                raise ContinuumError('zero-variance mixture mode has nonzero covariance')
            correction[zero,:] = 0.; correction[:,zero] = 0.
        normalizer = np.where(zero,1.,scales)
        correction /= normalizer[:,None]
        correction /= normalizer[None,:]
        bound = 128*count*np.finfo(float).eps*max(1.,float(linalg.norm(correction,np.inf)))
        eigen,vectors = linalg.eigh(correction,overwrite_a=True)
        del correction
        if eigen[0]<-bound:
            raise ContinuumError('mixture correction is not positive semidefinite beyond numerical roundoff')
        # Retain EVERY positive mode; only bounded negative roundoff is zeroed.
        # A diagonal primary-noise store plus this factor avoids constructing
        # another dense global GVar covariance block for all member coefficients.
        vectors *= np.sqrt(np.maximum(eigen,0.))[None,:]
        vectors *= scales[:,None]
        factory = gv.gvar_factory(self._sources[0].cov)
        independent = factory(np.zeros(count),np.ones(count))
        noise = np.array([gv.gvar_function(independent,0.,row) for row in vectors])
        spread = factory(np.zeros(len(self.members)),np.ones(len(self.members)))
        self._mixture_cache.append((noise,spread))
        return noise,spread


@dataclass(frozen=True)
class JointAverageResult(JointResult):
    curves: tuple[JointAveragedCurve, ...]

    def with_prediction_range(self, bounds: Bounds | None = None) -> JointAverageResult:
        """Refresh full fitted support and optionally trim output, without refitting.

        Useful for notebook results created before the full-envelope policy.
        Coordinates, fitted coefficients, weights and source covariance stay live.
        """
        from .joint import _prediction_domain
        configuration = replace(self.configuration, prediction_range=bounds)
        curves = []
        for curve in self.curves:
            channels = [channel for trajectory in self.source.trajectories
                        if float(trajectory.key.identity[0]) in curve.bare_couplings
                        for channel in trajectory.channels
                        if channel.flow == curve.flow and channel.observable in curve.observables]
            available = set.intersection(*(set(c.flow_times) & set(c.beta_flow_times) for c in channels))
            members = []
            for member in curve.members:
                explicit = (None if configuration.flow_times is None else
                            tuple(t for t in configuration.flow_times if member.window[0] <= t <= member.window[1]))
                selection = replace(configuration, times=member.window, flow_times=explicit)
                from .continuum import select_times
                times = set(select_times(available, selection))
                x = [float(gv.mean(g)) for c in channels for t,g in zip(c.flow_times,c.coupling) if t in times]
                members.append(replace(member, domain=(min(x),max(x))))
            refreshed = replace(curve, members=tuple(members), prediction_range=bounds)
            policy=configuration.range_selection
            if policy is None:
                refreshed=replace(refreshed,range_evidence=None,range_policy=None)
            elif refreshed.range_evidence is None or refreshed.range_policy != policy:
                evidence=policy.run(refreshed,self.source,configuration)
                refreshed=replace(refreshed,range_evidence=evidence,range_policy=policy)
            _prediction_domain(refreshed.domain, bounds)
            pole_domain = refreshed.pole_free_domain
            if pole_domain is not None and refreshed.domain[1] > pole_domain[1]:
                raise ContinuumError('rational pole-free intervals must cover the full joint coupling range')
            curves.append(refreshed)
        return replace(self, configuration=configuration, curves=tuple(curves))

    def report(self) -> str:
        lines = ['Joint interpolation/continuum model average',
            'Continuous-time quadrature; default measure is uniform dt divided by the common outer interval length.',
            'Common-operator losses are averaged across operators; full cross-operator/time/source covariance retained.',
            'CorrelatedRisk: loss + fitted optimism + excluded-interval optimism; tangent/Gauss-Newton approximation.',
            'Weights are information-criterion approximations, not exact Bayesian evidence or PPIC.',
            'No chi-square rescaling, covariance shrinkage, or statistical eigenmode cut.',
            'All windows predict a common outer interval; excluded portions use saturated nuisance predictions.',
            'Mixture includes within-model covariance and model/window spread, with original ancestor correlations.',
            'Weights/covariance held fixed for GVar propagation; full-refit coverage requires a separate test.',
            'There is no single fitted chi-square or Q for a mixture; member diagnostics follow.',
            'TIC/BTIC and subset framework: https://doi.org/10.1103/PhysRevD.109.014510 (Eqs. 29–34, Sec. V).',
            'General-weight errors/Q: https://doi.org/10.1016/j.cpc.2022.108643.',
            'Pole-free rational cutoff option: https://doi.org/10.1137/24M1632139; cutoff coefficients are modeled without continuum asymptotic constraints.',
            'Normalized continuous-time risk accounts for unequal sampling density; the saturated-window extension accounts for data outside each fit window.']
        lines.append(f'Coupling-range policy={self.configuration.range_selection}; '
                     f'additional prediction cut={self.configuration.prediction_range}')
        for curve in self.curves:
            if curve.range_evidence is not None:
                lines.append(curve.range_evidence.report())
            selection = next(r for r in self.configuration.regions if r.name==curve.region)
            composite = selection.model or self.configuration.model
            lines.append(f'  weighting={composite.weighting.value}; measure={composite.measure}; '
                         f'model priors={composite.model_priors}; window priors={composite.window_priors}')
            lines.append(f'{curve.region}/{curve.flow}/{curve.observable}: domain={curve.domain}; '
                         f'pole-free domain={curve.pole_free_domain}; '
                         f'{len(curve.members)} successful members; effective members={1/sum(w*w for w in curve.weights):.3g}')
            lines.append(f'  unresolved candidate prior mass={max(0.,1-sum(m.prior for m in curve.members)):.6g}; '
                         'weights condition on successful members; numerical failures are not scientific model rejection')
            windows = sorted({m.window for m in curve.members})
            lines.append('  window weights: '+', '.join(f'{window}={sum(w for m,w in zip(curve.members,curve.weights) if m.window==window):.5g}' for window in windows))
            for member, weight in zip(curve.members, curve.weights):
                q, e = member.evidence.quality, member.weight_evidence
                lines.append(f'  model={member.model_index}, window={member.window}: weight={weight:.6g}, '
                    f'prior={member.prior:.6g}, scale={member.bound.scale:.6g}, '
                    f'score={e.score:.6g}, loss={q.statistic:.6g}, E[loss]={q.expected_statistic:.6g}, '
                    f'loss/E[loss]={q.normalized_statistic:.6g}, Q={q.q_description}; '
                    f'optimism fitted/excluded={e.fitted_optimism:.6g}/{e.excluded_optimism:.6g}; '
                    f'model={member.bound.model}')
        lines.extend(f'excluded {e.region}/{e.flow}/{e.observable}: {e.reason}' for e in self.exclusions)
        return '\n'.join(lines)



def _solve_member(shared: tuple, bound) -> JointSolution | str:
    """One model-average member, in a worker: shared = (solver, window template problem)."""
    solve, template = shared
    return solve(replace(template, bound=bound))

def run_joint_average(source: InfiniteVolumeResult, config: JointInterpolationContinuum,
                      theory: PerturbativeBetaFunction) -> JointAverageResult:
    theory.require_gradient_flow()
    if not isinstance(config.covariance, UncorrelatedFit):
        raise ContinuumError('joint continuous-time model averages currently require UncorrelatedFit; '
                             'full source covariance still supplies errors, scores, and Q')
    _check_one_loop(source, config, theory)  # every member, not only the window template's
    progress = Progress(config.verbosity, 'Joint model average')
    curves: list[JointAveragedCurve] = []
    exclusions: list[ContinuumExclusion] = []
    storage = _ResponseStore()
    for region in config.regions:
        average = region.model or config.model
        if not isinstance(average, JointModelAverage):
            raise ContinuumError('all selected regions must specify a JointModelAverage')
        members: dict[tuple[str, str, str], list[JointAverageMember]] = {}
        descriptions: dict[tuple[str, str, str], tuple[tuple[float, ...], tuple[str, ...]]] = {}
        for wi, window in enumerate(average.windows):
            if config.times is not None and ((config.times[0] is not None and window[0] < config.times[0]) or
                                            (config.times[1] is not None and window[1] > config.times[1])):
                raise ContinuumError('model-average window outside configuration times')
            explicit = None if config.flow_times is None else tuple(t for t in config.flow_times if window[0] <= t <= window[1])
            member_config = replace(config, model=average.models[0], regions=(replace(region, model=None),),
                                    times=window, flow_times=explicit, time_measure=average.measure, verbosity=0)
            tasks, metadata, rejected = _prepare(source, member_config, theory)
            exclusions.extend(rejected)
            for template, meta in zip(tasks, metadata):
                key, bares, times, point_times, x, y, domain = meta
                if not np.allclose((times[0], times[-1]), window, rtol=0., atol=1e-10):
                    raise ContinuumError('each window endpoint must be present on the selected flow-time grid')
                descriptions[key] = (bares, template.bound.observables or (key[2],))
                sources = (*x, *y) if config.fit.coupling_errors else y
                reference_trace = float(len(bares)*(2 if config.fit.coupling_errors else 1))
                retained_trace = float(np.sum(template.quadrature_weights)*(2 if config.fit.coupling_errors else 1))
                progress.message(f'{"/".join(key)} {window}: {len(times)} times, {len(average.models)} models, '
                                 f'{config.workers} worker(s); retained measure={retained_trace/reference_trace:.3g}')
                member_progress = Progress(config.verbosity,'Joint model average',len(average.models))
                bounds = tuple(replace(template.bound, model=model,
                               scale=interpolation_scale(model.continuum, x)) for model in average.models)

                # Members of one window share the template (and its covariance array): it goes to each
                # worker once, at start, and members are dispatched one at a time, so uneven fit times
                # balance across workers. solve_joint is looked up here, so a substituted solver
                # (e.g. a fit cache) is what the workers run.
                for mi, solved in enumerate(ordered_map(_solve_member, bounds, workers=config.workers,
                                                        shared=(solve_joint, template), on_wait=member_progress.waiting)):
                    if isinstance(solved, str):
                        exclusions.append(ContinuumExclusion(*key,None,f'window={window}, model={mi}: {solved}'))
                        member_progress.advance(rejected=True,detail=f'model={mi}: {solved}')
                        continue
                    evidence = joint_information_score(solved.quality, retained_trace, reference_trace)
                    cp = solved.response @ template.covariance @ solved.response.T
                    cp = (cp + cp.T)/2
                    cp.setflags(write=False)
                    solution = JointMemberEvidence(solved.means,solved.quality,solved.weights,
                        solved.evaluations,solved.optimality,solved.response_method,solved.hyperparameters,
                        parameter_trace=solved.parameter_trace,positive=solved.positive,
                        residual_diagnostics=solved.residual_diagnostics)
                    member_bound = bounds[mi]
                    coordinates = RationalPredictionCoordinates.from_fit(member_bound,solved.means)
                    prediction_response = prediction_covariance = None
                    if coordinates is not None:
                        transformed = coordinates.response(solved.response)
                        pc = transformed@template.covariance@transformed.T
                        prediction_response = storage.retain(transformed)
                        prediction_covariance = storage.retain((pc+pc.T)/2)
                    prior_covariance = None
                    if solved.prior_covariance is not None:
                        prior_covariance = storage.retain((solved.prior_covariance+solved.prior_covariance.T)/2)
                    member = JointAverageMember(mi,wi,window,member_bound,
                        domain,sources,solution,storage.retain(solved.response),storage.retain(cp),evidence,
                        average.model_priors[mi]*average.window_priors[wi],coordinates,
                        prediction_response,prediction_covariance,prior_covariance)
                    members.setdefault(key,[]).append(member)
                    member_progress.advance(flagged=solved.quality.q_value<.05,
                        detail=f'model={mi}, score={evidence.score:.4g}, Q={solved.quality.q_value:.4g}')
        for key, values in sorted(members.items()):
            if {m.window_index for m in values} != set(range(len(average.windows))):
                raise ContinuumError(f'{key}: at least one entire requested window failed; refusing silent window removal')
            logs = np.array([np.log(m.prior) - (.5*m.weight_evidence.score
                            if average.weighting is JointWeighting.CorrelatedRisk else 0.) for m in values])
            weights = tuple(float(w) for w in np.exp(logs-logsumexp(logs)))
            # Deduplicate references, not values: equal-valued independent inputs
            # must remain separate statistical sources.
            sources = tuple({id(v): v for m in values for v in m.sources}.values())
            bares, operators = descriptions[key]
            curve = JointAveragedCurve(*key,bares,operators,tuple(values),weights,
                                       sources,storage, prediction_range=config.prediction_range)
            if curve.domain[0] >= curve.domain[1]:
                raise ContinuumError('joint average has an empty fitted coupling range')
            curves.append(curve)
    if not curves:
        raise ContinuumError('no joint model averages: '+'; '.join(e.reason for e in exclusions))
    return JointAverageResult(config,source,theory,tuple(curves),tuple(exclusions)).with_prediction_range(config.prediction_range)
