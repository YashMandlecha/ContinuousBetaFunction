"""Correlated scaling-window selection, retaining the complete candidate record.

Physics checks: Hasenfratz, Peterson, van Sickle & Witzel,
https://doi.org/10.1103/PhysRevD.108.014502, Secs. III E,G.
Fit response/quality: Bruno & Sommer, https://doi.org/10.1016/j.cpc.2022.108643.
Selection variability: Cawley & Talbot, JMLR 11 (2010) 2079--2107,
https://www.jmlr.org/papers/v11/cawley10a.html .

The practical budgets, neighborhood graph and conditional Gaussian refits below
are toolkit policies, NOT a published optimizer or a confidence-level theorem.
They never remove volumes, replace covariance, or force zero cutoff effects.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
from collections.abc import Iterator, Sequence
import gvar as gv
import numpy as np

from ..execution import ordered_map
from ..execution.progress import Progress
from ..fitting.joint import CutoffPolynomial, JointModel, JointProblem, solve_joint
from ..fitting.source_covariance import source_covariance
from ..fitting.joint_average import FlowTimeMeasure
from ..fitting.covariance import UncorrelatedFit
from ..theory import PerturbativeBetaFunction
from .joint import JointInterpolationContinuum, JointCurve, JointMetadata, _prepare
from .iv import InfiniteVolumeResult
from .continuum import ContinuumError

Window = tuple[float, float]
CurveKey = tuple[Window, int, str, str, str]
VolumeKey = tuple[Window, str, str]
_REFERENCES = (
    'Window physics: Hasenfratz, Peterson, van Sickle, Witzel; https://doi.org/10.1103/PhysRevD.108.014502, Secs. III E,G.',
    'Correlated errors and general-weight Q: Bruno, Sommer; https://doi.org/10.1016/j.cpc.2022.108643.',
    'Selection bias: Cawley, Talbot; https://www.jmlr.org/papers/v11/cawley10a.html (2010).',
)


@dataclass(frozen=True)
class StabilityBudget:
    """Allowed beta shift: statistical*reference_sigma + relative*|beta_ref| + absolute.

    The reference scale is fixed across candidate windows. It is not each
    candidate's own error, so a noisy candidate cannot enlarge its tolerance.
    Defaults are exploratory error-budget choices, not calibrated coverage.
    """
    statistical: float = 1.
    relative: float = 0.
    absolute: float = 0.

    def __post_init__(self) -> None:
        values = (self.statistical, self.relative, self.absolute)
        if not np.all(np.isfinite(values)) or min(values) < 0 or max(values) == 0:
            raise ValueError('a stability budget needs finite nonnegative terms, at least one positive')

    def limits(self, error: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
        return self.statistical*error+self.relative*magnitude+self.absolute


@dataclass(frozen=True)
class WindowCriteria:
    operator: StabilityBudget = field(default_factory=StabilityBudget)
    order: StabilityBudget = field(default_factory=StabilityBudget)
    window: StabilityBudget = field(default_factory=StabilityBudget)
    uncertainty_guard: float = 1.
    minimum_fit_q: float = .01
    minimum_volume_q: float | None = .01
    maximum_error_ratio: float = 2.
    minimum_leverage_fraction: float = .25
    minimum_neighborhood: int = 2

    def __post_init__(self) -> None:
        if not all(isinstance(v, StabilityBudget) for v in (self.operator, self.order, self.window)):
            raise ValueError('operator/order/window tolerances must be StabilityBudget objects')
        if not np.isfinite(self.uncertainty_guard) or self.uncertainty_guard < 0:
            raise ValueError('uncertainty_guard must be finite and nonnegative')
        if self.minimum_fit_q is None:
            raise ValueError('minimum_fit_q must lie in [0,1)')
        for q in (self.minimum_fit_q, self.minimum_volume_q):
            if q is not None and (not np.isfinite(q) or not 0 <= q < 1):
                raise ValueError('Q floors must lie in [0,1); volume floor may be None for diagnostics only')
        if not np.isfinite(self.maximum_error_ratio) or self.maximum_error_ratio < 1:
            raise ValueError('maximum_error_ratio must be finite and >=1')
        if not np.isfinite(self.minimum_leverage_fraction) or not 0 < self.minimum_leverage_fraction <= 1:
            raise ValueError('minimum_leverage_fraction must lie in (0,1]')
        if isinstance(self.minimum_neighborhood, bool) or not isinstance(self.minimum_neighborhood, int) or self.minimum_neighborhood < 2:
            raise ValueError('minimum_neighborhood must be an integer >=2')


@dataclass(frozen=True)
class WindowResampling:
    """Full nonlinear input-Gaussian refits, conditional on upstream covariance/FV checks."""
    replicates: int = 0
    seed: int = 20261023

    def __post_init__(self) -> None:
        if isinstance(self.replicates, bool) or not isinstance(self.replicates, int) or self.replicates < 0:
            raise ValueError('replicates must be a nonnegative integer')
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')


@dataclass(frozen=True)
class ScalingWindowScan:
    windows: tuple[Window, ...] = ()
    couplings: tuple[float, ...] = ()
    fit: JointInterpolationContinuum = field(default_factory=lambda: JointInterpolationContinuum(
        model=JointModel(artifacts=CutoffPolynomial((0, 1, 2), (1,))), covariance=UncorrelatedFit()))
    criteria: WindowCriteria = field(default_factory=WindowCriteria)
    resampling: WindowResampling = field(default_factory=WindowResampling)
    reference_window: Window | None = None
    maximum_prepared_bytes: int = 512*1024**2
    production: bool | str = False
    _production_origin: str | None = None

    def __post_init__(self) -> None:
        from .production import validate_production_selector
        validate_production_selector(self.production)
        if self.production:
            return
        windows = tuple(sorted(tuple(float(t) for t in w) for w in self.windows))
        if len(windows) < 2 or len(set(windows)) != len(windows) or any(len(w) != 2 or not np.all(np.isfinite(w)) or not 0 < w[0] < w[1] for w in windows):
            raise ValueError('windows must be at least two distinct finite positive intervals')
        x = tuple(self.couplings)
        if not x or not np.all(np.isfinite(x)) or min(x) <= 0 or tuple(sorted(set(x))) != x:
            raise ValueError('couplings must be distinct increasing positive targets shared by every window')
        if not isinstance(self.fit, JointInterpolationContinuum) or self.fit.common_continuum:
            raise ValueError('fit must specify separate-operator JointInterpolationContinuum fits')
        models = (self.fit.model, *(r.model for r in self.fit.regions if r.model is not None))
        if any(not isinstance(m, JointModel) or m.artifacts.time_powers != (1,) for m in models):
            raise ValueError('scan requires single JointModels with linear time_powers=(1,); quadratic probes are generated automatically')
        if self.fit.times is not None:
            raise ValueError('use scan.windows instead of fit.times; fit.flow_times may select measured times')
        if not isinstance(self.criteria, WindowCriteria) or not isinstance(self.resampling, WindowResampling):
            raise ValueError('invalid criteria or resampling configuration')
        reference = tuple(self.reference_window) if self.reference_window is not None else max(windows, key=lambda w: (1/w[0]-1/w[1], w[1]-w[0]))
        if reference not in windows:
            raise ValueError('reference_window must be a candidate')
        if isinstance(self.maximum_prepared_bytes, bool) or not isinstance(self.maximum_prepared_bytes, int) or self.maximum_prepared_bytes < 1:
            raise ValueError('maximum_prepared_bytes must be a positive integer')
        object.__setattr__(self, 'windows', windows)
        object.__setattr__(self, 'couplings', x)
        object.__setattr__(self, 'reference_window', reference)

    def run(self, source: InfiniteVolumeResult, *, theory: PerturbativeBetaFunction) -> ScalingWindowResult:
        if self.production:
            from .production import resolve_from_source
            return resolve_from_source(self, source).run(source, theory=theory)
        theory.require_gradient_flow()
        return _run(source, self, theory)

    def report(self) -> str:
        return '\n'.join(('Scaling-window scan configuration',
            f'windows={self.windows}; common g² targets={self.couplings}; reference={self.reference_window}',
            f'criteria={self.criteria}; resampling={self.resampling}',
            f'fit={self.fit}; prepared numeric memory limit={self.maximum_prepared_bytes} bytes',
            'Practical budgets and selection graph are explicit toolkit policies, not confidence guarantees.', *_REFERENCES))


@dataclass(frozen=True)
class WindowContrast:
    kind: str
    operators: tuple[str, ...]
    other_window: Window | None
    differences: tuple[gv.GVar, ...]
    errors: tuple[float, ...]
    limits: tuple[float, ...]
    ratios: tuple[float, ...]
    window: Window | None = None

    @property
    def passed(self) -> bool:
        return max(self.ratios, default=0.) <= 1.


@dataclass(frozen=True)
class VolumeWindowEvidence:
    minimum_q: float | None
    unassessed_fits: int
    # (bare, operator, time, largest L, g²∞-g²L, beta∞-betaL)
    largest_volume: tuple[tuple[float, str, float, int, gv.GVar, gv.GVar], ...] = ()
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class WindowEvidence:
    window: Window
    primary: tuple[JointCurve, ...]
    quadratic: tuple[JointCurve, ...]
    contrasts: tuple[WindowContrast, ...]
    volume: VolumeWindowEvidence
    error_ratio: float
    leverage_fraction: float
    reasons: tuple[str, ...]

    @property
    def eligible(self) -> bool:
        return not self.reasons


@dataclass(frozen=True)
class WindowSelection:
    region: str
    flow: str
    reference_window: Window
    reference_errors: tuple[float, ...]
    reference_magnitudes: tuple[float, ...]
    candidates: tuple[WindowEvidence, ...]
    window_comparisons: tuple[WindowContrast, ...]
    neighborhoods: tuple[tuple[Window, ...], ...]
    recommended_window: Window | None
    reasons: tuple[str, ...] = ()

    @property
    def selected_windows(self) -> tuple[Window, ...]:
        return tuple(sorted({w for group in self.neighborhoods for w in group}))


@dataclass(frozen=True)
class SelectionFrequency:
    region: str
    flow: str
    selected_counts: tuple[tuple[Window, int], ...]
    no_selection: int
    numerical_failures: int


@dataclass(frozen=True)
class ScalingWindowResult:
    configuration: ScalingWindowScan
    source: InfiniteVolumeResult
    theory: PerturbativeBetaFunction
    selections: tuple[WindowSelection, ...]
    exclusions: tuple[str, ...]
    resampling: tuple[SelectionFrequency, ...] = ()

    def selection(self, region: str, flow: str) -> WindowSelection:
        for selection in self.selections:
            if (selection.region, selection.flow) == (region, flow):
                return selection
        raise KeyError(f'no scaling-window evidence for {region}/{flow}')

    def report(self) -> str:
        c = self.configuration
        lines = [c.report().replace('configuration', 'completed result', 1),
            'Each difference uses shared source covariance. Gate: |mean difference| + guard*paired sigma <= budget.',
            'Fixed reference scales are the maximum primary sigma and |beta| across operators at each target.',
            'Connected eligible neighbors must also pass every within-neighborhood pair comparison; isolated winners are not selected.',
            'One supported neighborhood: recommend its widest inverse-time span. Multiple neighborhoods: no unique recommendation.',
            'All original volumes retained. Largest-volume differences are diagnostics, not extrapolation-bias estimates or zero-difference gates.',
            'Selection is provisional on the declared models, targets, budgets and upstream applicability; returned curve errors are conditional.',
            'Pointwise Q floors are declared diagnostics, not a multiple-testing-corrected global decision.']
        for s in self.selections:
            lines.append(f'{s.region}/{s.flow}: neighborhoods={s.neighborhoods}; recommended={s.recommended_window}; {"; ".join(s.reasons)}')
            for e in s.candidates:
                ratios = {kind: float(max((max(d.ratios) for d in e.contrasts if d.kind == kind), default=0.)) for kind in ('operator', 'order')}
                lines.append(f'  {e.window}: {"eligible" if e.eligible else "unsupported"}; ratios={ratios}; '
                    f'error/reference={e.error_ratio:.4g}; leverage/reference={e.leverage_fraction:.4g}; '
                    f'volume min Q={e.volume.minimum_q}; reasons={e.reasons}')
                for curve in (*e.primary, *e.quadratic):
                    q = curve.evidence.quality
                    lines.append(f'    {curve.observable}, cutoff order {max(curve.bound.model.artifacts.time_powers)}: '
                        f'chi²={q.statistic:.6g}; nominal dof={q.residual_dof}; E[chi²]={q.expected_statistic:.6g}; '
                        f'chi²/E[chi²]={q.normalized_statistic:.6g}; Q={q.q_description}')
                if e.volume.largest_volume:
                    for index, label in ((4, 'g²'), (5, 'beta')):
                        row = max(e.volume.largest_volume, key=lambda r: abs(gv.mean(r[index])))
                        error = np.sqrt(source_covariance((row[index],))[0, 0])
                        lines.append(f'    largest absolute {label}∞−{label}L: {gv.mean(row[index]):.6g} ± {error:.4g}; '
                                     f'bare={row[0]}, operator={row[1]}, time={row[2]}, L={row[3]} (same bare coupling/time)')
                lines.extend(f'    volume diagnostic unavailable: {failure}' for failure in e.volume.failures)
            for a, b in combinations(c.windows, 2):
                if _adjacent(a, b, c.windows):
                    comparisons = [d for d in s.window_comparisons if d.window == a and d.other_window == b]
                    ratio = max((max(d.ratios) for d in comparisons), default=float('inf'))
                    lines.append(f'  neighbor {a} / {b}: largest shift/budget={ratio:.4g}')
        if c.resampling.replicates:
            lines.append('Full nonlinear Gaussian input refits with re-selection; same draw shared across windows/operators/overlapping regions. '
                         'Upstream covariance, volume diagnostics, target domain and interpolation scale held fixed; '
                         'NOT a history bootstrap, coverage calibration, or additional independent data. Frequencies are diagnostics, not model weights.')
            for r in self.resampling:
                lines.append(f'  {r.region}/{r.flow}: {r.selected_counts}; no-selection={r.no_selection}/{c.resampling.replicates}; '
                             f'numerical-failure draws={r.numerical_failures}/{c.resampling.replicates}')
        else:
            lines.append('Selection resampling not requested; selection variability has not been assessed.')
        lines.extend(f'excluded: {e}' for e in self.exclusions)
        return '\n'.join(lines)


@dataclass(frozen=True)
class _Task:
    window: Window
    order: int
    problem: JointProblem
    meta: JointMetadata


def _compile(source: InfiniteVolumeResult, c: ScalingWindowScan, theory: PerturbativeBetaFunction) -> tuple[list[_Task], list[str]]:
    tasks: list[_Task] = []
    exclusions: list[str] = []
    memory = 0
    outer = (min(w[0] for w in c.windows), max(w[1] for w in c.windows))
    for w in c.windows:
        fit = replace(c.fit, times=w, verbosity=0, time_measure=c.fit.time_measure or FlowTimeMeasure(outer))
        problems, metadata, errors = _prepare(source, fit, theory)
        exclusions.extend(f'{w}: {e}' for e in errors)
        for p, meta in zip(problems, metadata):
            if not meta[6][0] <= min(c.couplings) <= max(c.couplings) <= meta[6][1]:
                exclusions.append(f'{w}/{meta[0]}: common targets outside measured domain {meta[6]}')
                continue
            memory += p.covariance.nbytes
            if memory > c.maximum_prepared_bytes:
                raise ContinuumError('window preparation exceeds maximum_prepared_bytes; reduce the window/time grid or explicitly raise the limit')
            for order in (1, 2):
                model = replace(p.bound.model, artifacts=replace(p.bound.model.artifacts, time_powers=tuple(range(1, order+1))))
                tasks.append(_Task(w, order, replace(p, bound=replace(p.bound, model=model)), meta))
    return tasks, exclusions


def _curves(tasks: Sequence[_Task], c: ScalingWindowScan, noise: dict[int, float] | None = None) -> tuple[dict[CurveKey, JointCurve], list[str]]:
    pending: list[tuple[_Task, tuple[gv.GVar, ...]]] = []
    def problems() -> Iterator[JointProblem]:
        for task in tasks:
            values = (*task.meta[4], *task.meta[5]) if c.fit.fit.coupling_errors else task.meta[5]
            delta = np.zeros(len(values)) if noise is None else np.array([noise[id(v)] for v in values])
            shifted = tuple(v+float(d) for v, d in zip(values, delta)) if noise is not None else tuple(values)
            pending.append((task, shifted))
            yield replace(task.problem, means=task.problem.means+delta,
                          x=task.problem.x+(delta[:len(task.problem.x)] if c.fit.fit.coupling_errors else 0.))
    progress = Progress(c.fit.verbosity if noise is None else 0, 'Scaling windows', len(tasks))
    curves: dict[CurveKey, JointCurve] = {}
    errors: list[str] = []
    for i, solution in enumerate(ordered_map(solve_joint, problems(), workers=c.fit.workers, on_wait=progress.waiting)):
        task, values = pending[i]
        key, bares, times, ptimes, x, y, domain = task.meta
        if isinstance(solution, str):
            errors.append(f'{task.window}/{task.order}/{key}: {solution}')
        else:
            # Process transport does not preserve NumPy read-only flags.
            solution = replace(solution)
            par = tuple(gv.gvar_function(values, float(m), row) for m, row in zip(solution.means, solution.response))
            n = len(x)
            coords = values[:n] if c.fit.fit.coupling_errors else x
            betas = values[n:] if c.fit.fit.coupling_errors else values
            curves[task.window, task.order, *key] = JointCurve(*key, bares, times, ptimes, coords, betas,
                task.problem.bound, domain, par, solution, task.problem.observables or ())
        progress.advance(rejected=isinstance(solution, str),
                         flagged=not isinstance(solution, str) and solution.quality.q_value < c.criteria.minimum_fit_q,
                         detail=f'{task.window}/{key}/cutoff order {task.order}')
    return curves, errors


def _contrast(kind: str, ops: tuple[str, ...], other: Window | None, a: np.ndarray, b: np.ndarray,
              budget: np.ndarray, guard: float) -> WindowContrast:
    values = tuple(a-b)
    errors = np.sqrt(np.maximum(0., np.diag(source_covariance(values))))
    amount = abs(np.asarray(gv.mean(values)))+guard*errors
    ratios = np.divide(amount, budget, out=np.where(amount == 0., 0., np.inf), where=budget > 0)
    return WindowContrast(kind, ops, other, values, tuple(errors), tuple(budget), tuple(ratios))


def _adjacent(a: Window, b: Window, windows: tuple[Window, ...]) -> bool:
    for fixed, changing in ((0, 1), (1, 0)):
        if a[fixed] == b[fixed] and a[changing] != b[changing]:
            low, high = sorted((a[changing], b[changing]))
            return not any(w[fixed] == a[fixed] and low < w[changing] < high for w in windows)
    return False


def _components(eligible: set[Window], edges: set[frozenset[Window]]) -> tuple[tuple[Window, ...], ...]:
    groups = []
    remaining = set(eligible)
    while remaining:
        stack = [min(remaining)]
        found: set[Window] = set()
        while stack:
            w = stack.pop()
            if w in found:
                continue
            found.add(w)
            stack.extend(v for v in remaining-found if frozenset((w, v)) in edges)
        remaining -= found
        groups.append(tuple(sorted(found)))
    return tuple(groups)


def _assess(c: ScalingWindowScan, tasks: Sequence[_Task], curves: dict[CurveKey, JointCurve],
            volumes: dict[VolumeKey, VolumeWindowEvidence]) -> tuple[WindowSelection, ...]:
    selections: list[WindowSelection] = []
    groups = sorted({task.meta[0][:2] for task in tasks})
    x = np.array(c.couplings)
    for region, flow in groups:
        ops = tuple(sorted(c.fit.observables or {t.meta[0][2] for t in tasks if t.meta[0][:2] == (region, flow)}))
        ref = c.reference_window
        assert ref is not None
        reference = [curves.get((ref, 1, region, flow, op)) for op in ops]
        if len(ops) < 2 or any(r is None for r in reference):
            reason = ('reference fit unavailable or fewer than two operators',)
            evidence = tuple(WindowEvidence(w,
                tuple(curves[w,1,region,flow,op] for op in ops if (w,1,region,flow,op) in curves),
                tuple(curves[w,2,region,flow,op] for op in ops if (w,2,region,flow,op) in curves), (),
                volumes.get((w,region,flow),VolumeWindowEvidence(None,0)), float('inf'), 0., reason)
                for w in c.windows)
            selections.append(WindowSelection(region, flow, ref, (), (), evidence, (), (), None, reason))
            continue
        predictions = {key: curve.evaluate(x) for key, curve in curves.items() if key[2:4] == (region, flow)}
        refvalues = [predictions[ref, 1, region, flow, op] for op in ops]
        referrors = np.max([np.sqrt(np.diag(source_covariance(v))) for v in refvalues], axis=0)
        refmeans = np.max(abs(np.array([gv.mean(v) for v in refvalues])), axis=0)
        limits = {name: getattr(c.criteria, name).limits(referrors, refmeans) for name in ('operator', 'order', 'window')}
        candidates = []
        for w in c.windows:
            primary = tuple(curves[w, 1, region, flow, op] for op in ops if (w, 1, region, flow, op) in curves)
            quadratic = tuple(curves[w, 2, region, flow, op] for op in ops if (w, 2, region, flow, op) in curves)
            reasons: list[str] = []
            contrasts: list[WindowContrast] = []
            error_ratio = float('inf')
            volume = volumes.get((w, region, flow), VolumeWindowEvidence(None, 0, failures=('window inputs unavailable',)))
            if len(primary) != len(ops) or len(quadratic) != len(ops):
                reasons.append('incomplete primary or quadratic fits')
            else:
                if len({v.bare_couplings for v in (*primary, *quadratic, *reference)}) != 1:
                    reasons.append('bare-coupling sets differ across operators or reference window')
                if len({v.flow_times for v in (*primary, *quadratic)}) != 1:
                    reasons.append('measured-time sets differ across operators')
                for a, b in combinations(ops, 2):
                    contrasts.append(_contrast('operator', (a, b), None, predictions[w, 1, region, flow, a],
                        predictions[w, 1, region, flow, b], limits['operator'], c.criteria.uncertainty_guard))
                for op in ops:
                    contrasts.append(_contrast('order', (op,), None, predictions[w, 2, region, flow, op],
                        predictions[w, 1, region, flow, op], limits['order'], c.criteria.uncertainty_guard))
                if any(not d.passed for d in contrasts if d.kind == 'operator'):
                    reasons.append('operator difference exceeds budget')
                if any(not d.passed for d in contrasts if d.kind == 'order'):
                    reasons.append('linear/quadratic difference exceeds budget')
                if min(v.evidence.quality.q_value for v in (*primary, *quadratic)) < c.criteria.minimum_fit_q:
                    reasons.append('fit Q below floor')
                sigma = np.max([np.sqrt(np.diag(source_covariance(predictions[w, 1, region, flow, op]))) for op in ops], axis=0)
                error_ratio = float(np.max(np.divide(sigma, referrors, out=np.full_like(sigma, np.inf), where=referrors > 0)))
                if error_ratio > c.criteria.maximum_error_ratio:
                    reasons.append('continuum uncertainty exceeds precision budget')
            reference_span = min(1/v.flow_times[0]-1/v.flow_times[-1] for v in reference)
            leverage = min((1/v.flow_times[0]-1/v.flow_times[-1] for v in primary), default=0.)/reference_span
            if leverage < c.criteria.minimum_leverage_fraction:
                reasons.append('insufficient inverse-time leverage')
            if c.criteria.minimum_volume_q is not None:
                if volume.minimum_q is None or volume.unassessed_fits or volume.failures:
                    reasons.append('volume fit quality unavailable')
                elif volume.minimum_q < c.criteria.minimum_volume_q:
                    reasons.append('volume fit Q below floor')
            candidates.append(WindowEvidence(w, primary, quadratic, tuple(contrasts), volume, error_ratio, leverage, tuple(reasons)))
        comparisons: list[WindowContrast] = []
        pair_pass: dict[frozenset[Window], bool] = {}
        for a, b in combinations(c.windows, 2):
            if all((w, 1, region, flow, op) in predictions for w in (a, b) for op in ops):
                pairs = [_contrast('window', (op,), b, predictions[a, 1, region, flow, op], predictions[b, 1, region, flow, op],
                          limits['window'], c.criteria.uncertainty_guard) for op in ops]
                # Store the first endpoint explicitly with each comparison below.
                comparisons.extend(replace(p, window=a) for p in pairs)
                pair_pass[frozenset((a, b))] = all(p.passed for p in pairs)
        eligible = {r.window for r in candidates if r.eligible}
        edges = {pair for pair, passed in pair_pass.items() if passed and _adjacent(*sorted(pair), c.windows)}
        supported = tuple(group for group in _components(eligible, edges)
            if len(group) >= c.criteria.minimum_neighborhood and all(pair_pass.get(frozenset(pair), False) for pair in combinations(group, 2)))
        spans = {e.window: e.leverage_fraction for e in candidates}
        recommendation = max(supported[0], key=lambda w: (spans[w], w[1]-w[0])) if len(supported) == 1 else None
        reason = () if recommendation is not None else (('no supported stable neighborhood',) if not supported else ('multiple neighborhoods; no unique recommendation',))
        selections.append(WindowSelection(region, flow, ref, tuple(referrors), tuple(refmeans), tuple(candidates),
                                          tuple(comparisons), supported, recommendation, reason))
    return tuple(selections)


def _volume_evidence(source: InfiniteVolumeResult, c: ScalingWindowScan, tasks: Sequence[_Task]) -> dict[VolumeKey, VolumeWindowEvidence]:
    from ._window_volume import volume_evidence
    return volume_evidence(source, c, tasks)


def _run(source: InfiniteVolumeResult, c: ScalingWindowScan, theory: PerturbativeBetaFunction) -> ScalingWindowResult:
    if not isinstance(source, InfiniteVolumeResult):
        raise ContinuumError('scaling-window scan requires an infinite-volume result')
    progress = Progress(c.fit.verbosity, 'Scaling windows')
    progress.message(f'preparing {len(c.windows)} windows; linear/quadratic probes; workers={c.fit.workers}')
    tasks, exclusions = _compile(source, c, theory)
    if not tasks:
        raise ContinuumError('no prepared window fits: '+'; '.join(exclusions))
    volumes = _volume_evidence(source, c, tasks)
    curves, failures = _curves(tasks, c)
    selections = _assess(c, tasks, curves, volumes)
    result = ScalingWindowResult(c, source, theory, selections, tuple((*exclusions, *failures)))
    if c.resampling.replicates:
        from ._window_resampling import resample
        result = replace(result, resampling=resample(c, tasks, volumes, selections))
    progress.message(f'complete; {sum(bool(s.neighborhoods) for s in selections)}/{len(selections)} channels have supported neighborhoods')
    return result
