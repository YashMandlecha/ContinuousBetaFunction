"""Project the alpha_s error for more Monte Carlo statistics or new bare couplings.

Monte Carlo scaling. Each ensemble's long-run covariance is measured with its
autocorrelation: Var = 2 tau_int sigma^2 / N. Adding configurations at fixed
tau_int and sigma^2 multiplies that ensemble's whole covariance by
N_now/N_new, so the projection needs no separate estimate of tau_int, and
autocorrelated ensembles are automatically more expensive per unit of
variance reduction. Ensembles are independent primary blocks, and the
joint-fit input covariance splits exactly into per-ensemble pieces
J_e C_e J_e^T through the fixed upstream (chiral, infinite-volume)
Jacobians. With finite-volume pooling, its exact ensemble lineage is used;
the pooling-prior covariance stays separate and does not scale with N. The
upstream pooling response and hyperparameters are held fixed, as are the
chiral and volume responses. New-coupling donor scenarios do not re-pool.

Two methods.
* ``fixed``: keep the joint-fit responses. Each ensemble's alpha_s
  allocation scales as N_now/N_new; priors and spread are unchanged. This is
  closed form, and it is what the Neyman allocation optimizes.
* ``resolved``: refit every joint-average member with the projected
  covariance. The fit weights, the data response and the fixed-prior Bayes
  risk all respond; the Bayes risk shrinks wherever the data start
  constraining a prior-dominated direction, which ``fixed`` cannot capture.

A new bare coupling is synthesized at the joint-fit input level from two
bracketing measured bare couplings with the same ensemble layout. g^2(t) is
interpolated in 1/g^2, linearly in the bare coupling; beta is the current
model-average prediction there. The covariance is the convex interpolation
of the donors' relative per-ensemble covariances, which keeps it positive
semidefinite, rescaled by N_donor/N_new and by a declared autocorrelation
factor.

Both methods hold the model weights, the between-model spread, the
non-continuum sources (t0 data, its candidate mixture, quark masses and
external inputs) and the declared systematic envelopes fixed, and propagate
to first order at the current point. Only blinded standard deviations, ratios
and shares are reported.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal

import gvar as gv
import numpy as np

from ..execution import ordered_map
from ..fitting.joint import solve_joint
from ..lambda_parameter import ContinuumBetaFunctions, LambdaResult
from ..setup import EnsembleKey
from ..stages.tree_level import LatticeGeometry
from ..theory.msbar import StrongCouplingError
from .analysis import StrongCouplingAnalysisResult
from .graph import (AlphaErrorGraph, _archive_basis, _archive_covariances, _ensemble_pieces, _joint_layout, _pooling,
                    _Linear, _processing, _region_key, _scatter, _sparse)

_EXACT = 1e-8


def _decimal(value: float | str | Decimal) -> Decimal:
    return Decimal(str(value).replace('p', '.')).normalize()


@dataclass(frozen=True)
class Statistics:
    """Total configurations planned for existing ensembles.

    ``volume`` is the spatial extent L of a cubic geometry or a full geometry
    label; ``mass`` selects one bare quark mass (None means every mass).
    """
    bare_coupling: float | str
    volume: int | str
    configurations: int
    mass: float | str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.configurations, bool) or not isinstance(self.configurations, int) or self.configurations < 2:
            raise StrongCouplingError('planned configurations must be an integer of at least two')

    def matches(self, key: EnsembleKey) -> bool:
        bare, volume, mass = key.identity
        if bare.normalize() != _decimal(self.bare_coupling):
            return False
        if isinstance(self.volume, str):
            if volume != self.volume:
                return False
        elif LatticeGeometry.parse(volume).extents[0] != self.volume:
            return False
        return self.mass is None or mass.normalize() == _decimal(self.mass)


@dataclass(frozen=True)
class NewBareCoupling:
    """A bare coupling not yet simulated, with planned configurations per ensemble.

    ``configurations`` maps each ensemble of the donors' layout, written
    (L, am) or L for massless ensembles, to its planned count. The two donors
    bracket the new coupling and are chosen automatically unless given.
    ``autocorrelation_factor`` multiplies the donors' interpolated tau_int.
    ``thermalization`` configurations count toward cost but not statistics.
    """
    bare_coupling: float
    configurations: Mapping[int | tuple[int, float], int]
    donors: tuple[float, float] | None = None
    autocorrelation_factor: float = 1.
    thermalization: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, 'configurations', tuple(sorted(
            ((v, 0.) if isinstance(v, int) else (int(v[0]), float(v[1])), int(n))
            for v, n in dict(self.configurations).items())))
        if not self.configurations or any(n < 2 for _, n in self.configurations):
            raise StrongCouplingError('a new bare coupling needs at least two configurations per ensemble')
        if not np.isfinite(self.autocorrelation_factor) or self.autocorrelation_factor <= 0:
            raise StrongCouplingError('autocorrelation_factor must be positive')
        if self.thermalization < 0:
            raise StrongCouplingError('thermalization must be non-negative')


@dataclass(frozen=True)
class ProjectionScenario:
    name: str
    statistics: tuple[Statistics, ...] = ()
    new_couplings: tuple[NewBareCoupling, ...] = ()
    scale_all: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'statistics', tuple(self.statistics))
        object.__setattr__(self, 'new_couplings', tuple(self.new_couplings))
        if self.scale_all is not None and (not np.isfinite(self.scale_all) or self.scale_all <= 0):
            raise StrongCouplingError('scale_all must be a positive factor on every ensemble')

    @classmethod
    def uniform(cls, factor: float) -> ProjectionScenario:
        """Every existing ensemble gets ``factor`` times its configurations."""
        return cls(f'x{factor:g} statistics everywhere', scale_all=float(factor))


@dataclass(frozen=True)
class ProjectedError:
    """Blinded projected alpha_s variance and its decomposition (no values)."""
    scenario: ProjectionScenario
    method: str
    current_variance: float
    variance: float
    components: tuple[tuple[str, float], ...]
    regions: tuple[tuple[str, float, float], ...]
    ensembles: tuple[tuple[str, int, int, float, float], ...]
    cost: float

    @property
    def ratio(self) -> float:
        """Projected / current working standard deviation."""
        return float(np.sqrt(self.variance/self.current_variance))

    def report(self, *, rows: int = 12) -> str:
        lines = [f'Projection "{self.scenario.name}" ({self.method}); BLINDED, ratios and shares only',
                 f'SD ratio projected/current = {self.ratio:.4f}; added cost = {self.cost:.4g} (site-configurations)',
                 *((f'SD ratio projected/resampled baseline at current statistics = {self.baseline_ratio:.4f} '
                    f'(baseline/current = {np.sqrt(self.baseline_variance/self.current_variance):.4f})',)
                   if self.method == 'resampled' else ()),
                 'Upstream chiral/volume responses and pooling hyperparameters are held fixed.',
                 'component | share of current variance -> share of current variance after']
        current = dict(self._current)
        for name, value in self.components:
            lines.append(f'  {name} | {current.get(name, 0.)/self.current_variance:7.2%} -> '
                         f'{value/self.current_variance:7.2%}')
        if self.closure is not None:
            lines.append(f'closure over {self.closure[0]} draws: alpha_s scatter / projected data SD = '
                         f'{self.closure[1]:.3f} (expect 1 +- {1/np.sqrt(2*(self.closure[0]-1)):.2f})')
        lines.append('Lambda region | allocation share now -> after')
        for name, now, after in self.regions:
            lines.append(f'  {name} | {now/self.current_variance:7.2%} -> {after/self.current_variance:7.2%}')
        lines.append('largest ensemble allocations: ensemble | N now -> N | share now -> after')
        for name, n0, n, now, after in sorted(self.ensembles, key=lambda r: -r[4])[:rows]:
            lines.append(f'  {name} | {n0} -> {n} | {now/self.current_variance:6.2%} -> {after/self.current_variance:6.2%}')
        return '\n'.join(lines)

    _current: tuple[tuple[str, float], ...] = field(default=(), repr=False, compare=False)
    # resampled only: (draws, scatter of alpha_s over draws / projected data SD)
    closure: tuple[int, float] | None = None
    # Current-statistics variance by the same method and draws; equals the
    # current variance except for ``resampled``.
    baseline_variance: float | None = None

    @property
    def baseline_ratio(self) -> float:
        """Projected / baseline SD: the effect of the scenario alone."""
        return float(np.sqrt(self.variance/(self.baseline_variance or self.current_variance)))


@dataclass(frozen=True)
class _Window:
    template: object
    rows: np.ndarray            # global source index of every problem row
    x_count: int
    reference_trace: float      # joint_information_score normalization


@dataclass(frozen=True)
class StatisticalProjection:
    """Projection basis built once from the LIVE joint fit and downstream results."""
    layout: tuple
    windows: Mapping[tuple, _Window] = field(repr=False)
    member_windows: tuple = field(repr=False)
    responses: tuple = field(repr=False)
    pieces: tuple = field(repr=False)
    identities: tuple = field(repr=False)
    configurations: tuple[int, ...]
    catalog: Mapping[int, tuple] = field(repr=False)
    means: np.ndarray = field(repr=False)
    gradients: Mapping[str, np.ndarray] = field(repr=False)
    region_names: tuple[str, ...]
    spreads: tuple[float, ...] = field(repr=False)
    priors: tuple = field(repr=False)
    fixed_variance: float
    systematic_variance: float
    current_variance: float
    archive_size: int
    workers: int = 1
    # Per compact member: alpha_s(member alone) - alpha_s(average), and its weighting rule.
    offsets: tuple[float, ...] = field(default=(), repr=False)
    weightings: tuple = field(default=(), repr=False)
    # Infinite-volume g^2 means by (bare coupling, flow time, observable): new-coupling donors.
    couplings: Mapping[tuple, float] = field(default_factory=dict, repr=False)
    pooling_pieces: tuple = field(default=(), repr=False, compare=False)
    _baselines: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def build(cls, joint, functions: ContinuumBetaFunctions, alpha: StrongCouplingAnalysisResult,
              normalization: LambdaResult, scale, *, workers: int = 1) -> StatisticalProjection:
        """``functions`` must be the LIVE compact functions built from ``joint``.

        ``alpha``, ``normalization`` and ``scale`` may come from the reloaded
        archive, as in the notebook; the archive coordinates are matched by
        value and covariance.
        """
        live = functions.coordinates()
        archive = normalization.functions.coordinates()
        if (len(live) != len(archive)
                or not np.allclose(gv.mean(live), gv.mean(archive), rtol=1e-10, atol=1e-14)):
            raise StrongCouplingError('alpha_s was not computed from these continuum functions')
        # alpha_s and each Lambda region as linear functionals of the archive coordinates.
        budget = alpha.budget.to_record()
        inputs = alpha.prediction.inputs
        jacobian = np.asarray(budget['jacobian'], float)
        value = alpha.alpha_s_mz.value
        functionals = {'alpha': value - gv.mean(value)}
        scale_lambda = jacobian[0]*float(gv.mean(inputs.normalization.value))
        for region in normalization.regions:
            functionals[_region_key(region.name)] = -scale_lambda*(region.integral - gv.mean(region.integral))
        linear = _Linear(functionals, archive)
        z_positions = linear.positions(np.concatenate([_sparse(v)[0] for v in archive]))
        basis = _archive_basis(archive, linear, z_positions)
        gradients = {name: basis @ linear.rows[name][z_positions] for name in functionals}
        continuum_variance = float(gradients['alpha'] @ gv.evalcov(archive) @ gradients['alpha'])
        input_variance = float(gv.var(value))
        systematic = float(budget['working_combined_sd'])**2 - input_variance
        projection = cls.from_functionals(joint, functions, gradients,
                                          fixed_variance=input_variance - continuum_variance,
                                          systematic_variance=systematic, workers=workers)
        current = projection._archive(projection.responses, projection.pieces, projection.priors)
        reconstructed = float(gradients['alpha'] @ current.sum(0) @ gradients['alpha'])
        if abs(reconstructed - continuum_variance) > _EXACT*input_variance:
            raise StrongCouplingError('per-ensemble pieces do not reproduce the continuum alpha_s variance')
        return projection

    @classmethod
    def from_functionals(cls, joint, functions: ContinuumBetaFunctions, gradients: Mapping[str, np.ndarray], *,
                         fixed_variance: float = 0., systematic_variance: float = 0.,
                         workers: int = 1) -> StatisticalProjection:
        """Basis for any linear functional of the archive coordinates.

        ``gradients['alpha']`` is the projected quantity; other entries are
        reported as allocations (e.g. Lambda regions). ``functions`` must be
        the LIVE compact functions built from ``joint``.
        """
        from ..stages.joint import _prepare
        from ..stages.joint_average import JointAverageResult
        if not isinstance(joint, JointAverageResult) or not isinstance(functions, ContinuumBetaFunctions):
            raise StrongCouplingError('projection needs the live JointAverageResult and its compact functions')
        live = functions.coordinates()
        gradients = {k: np.asarray(v, float) for k, v in gradients.items()}
        if 'alpha' not in gradients or any(v.shape != (len(live),) for v in gradients.values()):
            raise StrongCouplingError("gradients need 'alpha' and one entry per archive coordinate")
        layout = _joint_layout(joint, functions)
        positions: dict[int, int] = {}
        sources: list[gv.GVar] = []
        for *_, original in layout:
            for v in original.sources:
                if id(v) not in positions:
                    positions[id(v)] = len(sources); sources.append(v)
        identities, pieces = _ensemble_pieces(_processing(joint), sources, _pooling(joint))
        pooling_pieces = tuple(p for g, p in zip(identities, pieces) if g.kind != 'ensemble')
        pieces = [p for g, p in zip(identities, pieces) if g.kind == 'ensemble']
        identities = [g for g in identities if g.kind == 'ensemble']
        processing = _processing(joint)
        counts = {f'ensemble/{e.key.coupling}/{e.key.volume}/{e.key.mass}':
                  e.channels[0].statistics.configuration_count for e in processing.ensembles}
        catalog = _catalog(joint.source, positions)

        # One prepared problem per (window, curve key); members refit against it.
        config, windows, member_windows = joint.configuration, {}, []
        for region in config.regions:
            average = region.model or config.model
            for wi, window in enumerate(average.windows):
                explicit = None if config.flow_times is None else tuple(
                    t for t in config.flow_times if window[0] <= t <= window[1])
                member_config = replace(config, model=average.models[0], regions=(replace(region, model=None),),
                                        times=window, flow_times=explicit, time_measure=average.measure,
                                        verbosity=0)
                tasks, metadata, _ = _prepare(joint.source, member_config, joint.theory)
                for template, meta in zip(tasks, metadata):
                    key, x, y = meta[0], meta[4], meta[5]
                    values = (*x, *y) if config.fit.coupling_errors else y
                    rows = np.array([positions[id(v)] for v in values])
                    latent = 2 if config.fit.coupling_errors else 1
                    windows[key, wi] = _Window(template, rows, len(x) if config.fit.coupling_errors else 0,
                                               float(len(meta[1])*latent))
        for c, _, _, _, original in layout:
            curve = joint.curves[[(j.region, j.flow, j.observable) for j in joint.curves].index(functions.curves[c].key)]
            window = windows[(curve.region, curve.flow, curve.observable), original.window_index]
            if any(sources[r] is not v for r, v in zip(window.rows, original.sources)):
                raise StrongCouplingError('prepared joint problem does not match the fitted member sources')
            member_windows.append((curve.region, curve.flow, curve.observable, original.window_index))
        responses = tuple(_scatter(original.prediction_response[:k], original.sources, positions, len(sources))
                          for _, _, k, _, original in layout)
        priors = tuple(None if original.prior_covariance is None else original.prior_covariance[:k, :k]
                       for _, _, k, _, original in layout)
        spreads = tuple(float(gv.var(live[offset+k])) for _, offset, k, _, _ in layout)

        # The archive's spread term is sqrt(w_i) (c_i - c_mean) s_i with unit s_i, so its
        # alpha_s gradient is sqrt(w_i) (A_i - A_mean); the weighted offsets must cancel.
        offsets = tuple(float(gradients['alpha'][o+k])/np.sqrt(w) for _, o, k, w, _ in layout)
        for c in {entry[0] for entry in layout}:
            members = [i for i, entry in enumerate(layout) if entry[0] == c]
            weighted = sum(layout[i][3]*offsets[i] for i in members)
            size = np.sqrt(sum(layout[i][3]*offsets[i]**2 for i in members))
            if abs(weighted) > 1e-6*max(size, 1e-300):
                raise StrongCouplingError('archive spread coordinates do not encode member offsets')
        regions = {r.name: (r.model or config.model) for r in config.regions}
        weightings = tuple(regions[mw[0]].weighting for mw in member_windows)
        current = _archive_covariances(layout, responses, [*pieces, *pooling_pieces], priors, spreads, len(live))
        continuum_variance = float(gradients['alpha'] @ current.sum(0) @ gradients['alpha'])
        return cls(tuple(layout), windows, tuple(member_windows), responses, tuple(pieces),
                   tuple(identities), tuple(counts[g.key] for g in identities), catalog,
                   np.asarray(gv.mean(sources), float), gradients,
                   tuple(k for k in gradients if k != 'alpha'), spreads, priors,
                   float(fixed_variance), float(systematic_variance),
                   continuum_variance + float(fixed_variance) + float(systematic_variance),
                   len(live), workers, offsets, weightings,
                   {(t.key.identity[0].normalize(), float(time), c.observable): float(gv.mean(g))
                    for t in joint.source.trajectories for c in t.channels
                    for time, g in zip(c.flow_times, c.coupling)}, pooling_pieces=pooling_pieces)

    # ------------------------------------------------------------------
    def _archive(self, responses, pieces, priors, layout=None, spreads=None) -> np.ndarray:
        return _archive_covariances(self.layout if layout is None else layout, responses, [*pieces, *self.pooling_pieces], priors,
                                    self.spreads if spreads is None else spreads, self.archive_size)

    def _allocations(self, covariances: np.ndarray, name: str = 'alpha') -> np.ndarray:
        d, a = self.gradients[name], self.gradients['alpha']
        return np.einsum('i,gij,j->g', d, covariances, a)

    def _factors(self, scenario: ProjectionScenario) -> tuple[np.ndarray, np.ndarray]:
        """Planned configurations and covariance factors N_now/N_new per ensemble."""
        planned = np.array(self.configurations)
        if scenario.scale_all is not None:
            planned = np.maximum(2, np.round(planned*scenario.scale_all)).astype(int)
        for item in scenario.statistics:
            hits = [i for i, g in enumerate(self.identities) if item.matches(_key(g))]
            if not hits:
                raise StrongCouplingError(f'no ensemble matches {item}')
            planned[hits] = item.configurations
        return planned, np.array(self.configurations)/planned

    def project(self, scenario: ProjectionScenario, *, method: str = 'resolved',
                cost: Callable[[EnsembleKey], float] | None = None, draws: int = 16,
                seed: int = 0) -> ProjectedError:
        """Project one scenario.

        ``resampled`` also redraws the central values: pseudo-data are the
        current model-average fit plus the projected Monte Carlo noise. Every
        member is refit per draw, so the model weights and the between-model
        spread respond to the data along with the responses and Bayes risk.
        Variances are averaged over ``draws`` (seeded, so deterministic).
        """
        if method not in ('fixed', 'resolved', 'resampled'):
            raise StrongCouplingError("method must be 'fixed', 'resolved' or 'resampled'")
        if scenario.new_couplings and method == 'fixed':
            raise StrongCouplingError('a new bare coupling changes the fit design; use the resolved method')
        price = cost or _sites
        planned, factors = self._factors(scenario)
        current = self._archive(self.responses, self.pieces, self.priors)
        pieces = [(rows, f*block) for (rows, block), f in zip(self.pieces, factors)]
        labels = [g.key for g in self.identities]
        added = float(sum(price(_key(g))*(n - n0) for g, n, n0 in zip(self.identities, planned, self.configurations)))
        if method == 'fixed':
            covariances = current.copy()
            covariances[:len(pieces)] *= factors[:, None, None]
            responses = self.responses
        else:
            new_pieces, new_labels, synthetic, cost_new = self._synthesize(scenario.new_couplings, price)
            added += cost_new
            labels = labels + new_labels
        closure = None
        if method == 'resolved':
            responses, priors, _ = self._refit(pieces + new_pieces, synthetic)
            covariances = self._archive(responses, [(r, b) for r, b in pieces + new_pieces], priors)
        if method == 'resampled':
            variance, closure = self._resample(pieces + new_pieces, synthetic, draws, seed)
        else:
            variance = self._allocations(covariances)
        now = self._allocations(current)
        count = len(self.pieces)
        ensembles = tuple((g.key, n0, int(n), float(a0), float(a)) for g, n0, n, a0, a in
                          zip(self.identities, self.configurations, planned, now[:count], variance[:count]))
        pooled_count = len(self.pooling_pieces)
        new_end = len(variance) - 2 - pooled_count
        new_total = float(np.sum(variance[count:new_end]))
        pool_total = float(np.sum(variance[new_end:-2]))
        pool_now = float(np.sum(now[count:-2]))
        components = (('existing ensembles', float(np.sum(variance[:count]))),
                      ('new bare couplings', new_total),
                      ('finite-volume pooling prior (fixed)', pool_total),
                      ('continuum fixed priors (Bayes risk)', float(variance[-2])),
                      ('continuum between-model spread', float(variance[-1])),
                      ('t0 data, mixture and external inputs (fixed)', self.fixed_variance),
                      ('declared systematic envelopes (fixed)', self.systematic_variance))
        reference = (('existing ensembles', float(np.sum(now[:count]))),
                     ('finite-volume pooling prior (fixed)', pool_now),
                     ('continuum fixed priors (Bayes risk)', float(now[-2])),
                     ('continuum between-model spread', float(now[-1])),
                     ('t0 data, mixture and external inputs (fixed)', self.fixed_variance),
                     ('declared systematic envelopes (fixed)', self.systematic_variance))
        regions = tuple((name, float(self._allocations(current, name).sum()),
                         float('nan') if method == 'resampled' else float(self._allocations(covariances, name).sum()))
                        for name in self.region_names)
        total = float(sum(v for _, v in components))
        baseline = self._baseline(draws, seed) if method == 'resampled' else self.current_variance
        return ProjectedError(scenario, method, self.current_variance, total, components, regions,
                              ensembles, added, reference, closure, baseline)

    # ------------------------------------------------------------------
    def _truth(self, synthetic) -> np.ndarray:
        """Pseudo-data centre: measured couplings, model-average beta (with artifacts)."""
        truth = np.r_[self.means, synthetic['means']] if synthetic is not None else self.means.copy()
        by_curve: dict[tuple, list] = defaultdict(list)
        for entry, mw in zip(self.layout, self.member_windows):
            by_curve[mw[:3]].append(entry)
        done = np.zeros(len(self.means), bool)
        for key, members in by_curve.items():
            rows = np.unique(np.concatenate([w.rows for (k, _), w in self.windows.items() if k == key]))
            rows = np.array([r for r in rows if self.catalog[r][0] == 'y' and not done[r]], dtype=np.intp)
            if not len(rows):
                continue
            info = [self.catalog[r] for r in rows]
            x = np.array([self.couplings[b, t, o] for _, b, t, o in info])
            inverse = 1/np.array([t for _, _, t, _ in info])
            observables = np.array([o for *_, o in info])
            total = sum(w for _, _, _, w, _ in members)
            truth[rows] = sum(w*np.asarray(original.bound.evaluate(
                x, inverse, original.evidence.means, observables if original.bound.observables else None), float)
                for _, _, _, w, original in members)/total
            done[rows] = True
        return truth

    def _resample(self, pieces, synthetic, draws: int, seed: int):
        if isinstance(draws, bool) or not isinstance(draws, int) or draws < 2:
            raise StrongCouplingError('resampling needs at least two draws')
        truth = self._truth(synthetic)
        roots = self._roots(pieces)
        rng = np.random.default_rng(seed)
        d = self.gradients['alpha']
        offsets = [(c, o, k) for c, o, k, _, _ in self.layout]
        curves = sorted({c for c, *_ in offsets})
        statistical, spreads, shifts, data = [], [], [], []
        for _ in range(draws):
            pseudo = truth.copy()
            for rows, root in roots:
                pseudo[rows] += root @ rng.standard_normal(root.shape[1])
            responses, priors, solutions = self._refit(pieces, synthetic, pseudo)
            weights = self._weights(solutions, synthetic)
            layout = [(c, o, k, w, original) for (c, o, k, _, original), w in zip(self.layout, weights)]
            covariances = self._archive(responses, pieces, priors, layout, [0.]*len(layout))
            statistical.append(self._allocations(covariances))
            # Member alpha_s offsets: Delta_i now, moved linearly by the refit coefficients.
            spread, shift = 0., 0.
            for c in curves:
                members = [i for i, (cc, *_) in enumerate(offsets) if cc == c]
                a = np.array([self.offsets[i] + d[o:o+k] @ (solutions[i][0].means[:k] - self.layout[i][4].evidence.means[:k])
                              for i, (_, o, k) in ((i, offsets[i]) for i in members)])
                w = weights[members]
                mean = float(w @ a)
                spread += float(w @ (a - mean)**2)
                shift += mean - float(np.array([self.layout[i][3] for i in members]) @ np.array([self.offsets[i] for i in members]))
            spreads.append(spread)
            shifts.append(shift)
            # Variance of the weighted estimator itself (not the ADR 0001 mixture
            # variance sum_i w_i P_i, which also carries within-member terms).
            gain = sum(w_i*(d[o:o+k] @ r) for (_, o, k), r, w_i in zip(offsets, responses, weights))
            data.append(float(sum(gain[rows] @ block @ gain[rows] for rows, block in pieces)))
        variance = np.mean(statistical, axis=0)
        variance[-1] = float(np.mean(spreads))
        closure = (draws, float(np.std(shifts, ddof=1)/np.sqrt(np.mean(data))))
        return variance, closure

    def _weights(self, solutions, synthetic) -> np.ndarray:
        """Model weights of refit members, by the production rule, normalized per curve."""
        from ..stages.joint_average import joint_information_score, JointWeighting
        logs = []
        for (c, o, k, w, original), (solved, problem) in zip(self.layout, solutions):
            window = self.windows[self.member_windows[len(logs)][:3], self.member_windows[len(logs)][3]]
            latent = 2 if window.x_count else 1
            # One unit of flow-time measure per bare coupling, new ones included.
            reference = window.reference_trace + latent*(synthetic['count'] if synthetic else 0)
            retained = (reference if problem.quadrature_weights is None
                        else float(np.sum(problem.quadrature_weights)*latent))
            score = joint_information_score(solved.quality, retained, reference).score
            logs.append(np.log(original.prior) - (.5*score if self.weightings[len(logs)]
                                                   is JointWeighting.CorrelatedRisk else 0.))
        logs = np.array(logs)
        weights = np.zeros(len(logs))
        for c in sorted({entry[0] for entry in self.layout}):
            members = np.array([i for i, entry in enumerate(self.layout) if entry[0] == c])
            weights[members] = np.exp(logs[members] - np.max(logs[members]))
            weights[members] /= weights[members].sum()
        return weights

    def _roots(self, pieces) -> list[tuple[np.ndarray, np.ndarray]]:
        """Square roots of the per-ensemble covariance pieces, for drawing noise."""
        roots = []
        for rows, block in pieces:
            eigen, vectors = np.linalg.eigh((block + block.T)/2)
            keep = eigen > 1e-14*max(float(eigen[-1]), 1e-300)
            roots.append((rows, vectors[:, keep]*np.sqrt(eigen[keep])))
        return roots

    def _baseline(self, draws: int, seed: int) -> float:
        """Resampled total at current statistics, same draws (common random numbers)."""
        key = (draws, seed)
        if key not in self._baselines:
            variance, _ = self._resample(list(self.pieces), None, draws, seed)
            self._baselines[key] = float(np.sum(variance)) + self.fixed_variance + self.systematic_variance
        return self._baselines[key]

    def _refit(self, pieces, synthetic, pseudo: np.ndarray | None = None):
        """Refit every compact member: (full responses, priors, solutions).

        ``pseudo`` replaces the central values of every joint input (and of
        the latent couplings' starting points) by one resampled data set.
        """
        size = len(self.means) + (0 if synthetic is None else len(synthetic['means']))
        problems = {}
        for (key, wi), window in self.windows.items():
            problem, rows = self._problem(window, pieces, synthetic, size)
            if pseudo is not None:
                n = len(problem.x)
                problem = replace(problem, means=pseudo[rows],
                                  x=pseudo[rows[:n]] if window.x_count else problem.x)
            problems[key, wi] = problem, rows
        tasks = [replace(problems[mw[:3], mw[3]][0], bound=original.bound)
                 for (_, _, _, _, original), mw in zip(self.layout, self.member_windows)]
        responses, priors, solutions = [], [], []
        for (_, _, k, _, original), mw, solved in zip(self.layout, self.member_windows,
                                                     ordered_map(solve_joint, tasks, workers=self.workers)):
            if isinstance(solved, str):
                raise StrongCouplingError(f'projected refit failed: {solved}')
            response = solved.response
            if original._prediction_coordinates is not None:
                response = original._prediction_coordinates.response(response)
            rows = problems[mw[:3], mw[3]][1]
            full = np.zeros((k, size))
            np.add.at(full, (slice(None), rows), response[:k])
            responses.append(full)
            priors.append(None if solved.prior_covariance is None else solved.prior_covariance[:k, :k])
            solutions.append((solved, problems[mw[:3], mw[3]][0]))
        return responses, priors, solutions

    def _problem(self, window: _Window, pieces, synthetic, size: int):
        template, rows = window.template, window.rows
        n = len(template.x)
        if synthetic is not None:
            added = synthetic['window'][id(window)]
            xs, ys = added['x'], added['y']
            if window.x_count:
                rows = np.r_[rows[:n], xs, rows[n:], ys]
            else:
                rows = np.r_[rows, ys]
        local = -np.ones(size, dtype=np.intp)
        local[rows] = np.arange(len(rows))
        covariance = np.zeros((len(rows), len(rows)))
        for piece_rows, block in [*pieces, *self.pooling_pieces]:
            where = local[piece_rows]
            keep = where >= 0
            if np.any(keep):
                covariance[np.ix_(where[keep], where[keep])] += block[np.ix_(keep, keep)]
        if synthetic is None:
            return replace(template, covariance=covariance), rows
        means = np.r_[self.means, synthetic['means']]
        problem = replace(
            template, covariance=covariance, means=means[rows],
            x=np.r_[template.x, synthetic['means'][added['x'] - len(self.means)]] if window.x_count
              else np.r_[template.x, added['x_means']],
            times=np.r_[template.times, added['times']],
            observables=None if template.observables is None else tuple(template.observables) + tuple(added['observables']),
            quadrature_weights=None if template.quadrature_weights is None
              else np.r_[template.quadrature_weights, added['weights']])
        return problem, rows

    def _synthesize(self, couplings: Sequence[NewBareCoupling], price):
        if not couplings:
            return [], [], None, 0.
        bares = sorted({key[1] for key in self.catalog.values()})
        new_means: list[float] = []
        index: dict[tuple, int] = {}
        pieces, labels, cost = [], [], 0.
        base = len(self.means)
        catalog_by_key = defaultdict(dict)
        for position, (kind, bare, time, observable) in self.catalog.items():
            catalog_by_key[bare][kind, time, observable] = position
        members = [(w, original) for (_, _, _, w, original) in self.layout]
        x_new: dict[Decimal, dict] = {}
        for spec in couplings:
            b = _decimal(spec.bare_coupling)
            if b in bares:
                raise StrongCouplingError(f'bare coupling {b} is already measured; use Statistics for it')
            donors = tuple(_decimal(d) for d in spec.donors) if spec.donors else (
                max((x for x in bares if x < b), default=None), min((x for x in bares if x > b), default=None))
            if None in donors or not all(d in bares for d in donors) or not donors[0] < b < donors[1]:
                raise StrongCouplingError(f'{b}: two measured donor bare couplings must bracket it')
            lam = float((b - donors[0])/(donors[1] - donors[0]))
            weights = (1. - lam, lam)
            rows0, rows1 = catalog_by_key[donors[0]], catalog_by_key[donors[1]]
            if set(rows0) != set(rows1):
                raise StrongCouplingError(f'{b}: donors {donors} do not share flow times and operators')
            layout = {}
            for d in donors:
                layout[d] = {(LatticeGeometry.parse(g.attribute('volume')).extents[0],
                              float(_decimal(g.attribute('mass')))): (i, g)
                             for i, g in enumerate(self.identities) if _decimal(g.attribute('bare coupling')) == d}
            if set(layout[donors[0]]) != set(layout[donors[1]]):
                raise StrongCouplingError(f'{b}: donors {donors} have different ensemble layouts; pass donors=')
            planned = dict(spec.configurations)
            if set(planned) != set(layout[donors[0]]):
                raise StrongCouplingError(f'{b}: plan configurations for exactly the donor ensembles '
                                          f'{sorted(layout[donors[0]])}')
            # Means: 1/g^2 linear in the bare coupling; beta from the current model average.
            keys = sorted(rows0)
            # Couplings come from the infinite-volume trajectories, whether or not
            # the fit treats them as measured coordinates (coupling_errors).
            g2 = {}
            for _, time, observable in {k for k in keys if k[0] == 'y'}:
                u = sum(w/self.couplings[d, time, observable] for w, d in zip(weights, donors))
                g2[time, observable] = 1./u
            for kind, time, observable in keys:
                if kind == 'x':
                    index[b, kind, time, observable] = base + len(new_means)
                    new_means.append(g2[time, observable])
            x_new[b] = g2
            for kind, time, observable in keys:
                if kind == 'y':
                    x = g2[time, observable]
                    y = sum(w*float(original.bound.evaluate(np.array([x]), np.array([1/time]),
                                                            original.evidence.means,
                                                            None if not original.bound.observables else
                                                            np.array([observable]))[0])
                            for w, original in members)/sum(w for w, _ in members)
                    index[b, kind, time, observable] = base + len(new_means)
                    new_means.append(y)
            for ensemble_key, n_new in sorted(planned.items()):
                block = None
                rows_new = np.array([index[b, *k] for k in keys])
                for w, donor, catalog in zip(weights, donors, (rows0, rows1)):
                    i, group = layout[donor][ensemble_key]
                    piece_rows, piece = self.pieces[i]
                    global_rows = np.array([catalog[k] for k in keys])
                    local = {r: j for j, r in enumerate(piece_rows)}
                    take = np.array([local.get(r, -1) for r in global_rows])
                    full = np.zeros((len(keys), len(keys)))
                    present = take >= 0
                    full[np.ix_(present, present)] = piece[np.ix_(take[present], take[present])]
                    relative = full/np.outer(self.means[global_rows], self.means[global_rows])
                    contribution = w*relative*self.configurations[i]
                    block = contribution if block is None else block + contribution
                mean_new = np.array([new_means[r - base] for r in rows_new])
                block = block*np.outer(mean_new, mean_new)*spec.autocorrelation_factor/n_new
                pieces.append((rows_new, block))
                L, mass = ensemble_key
                volume = f'l{L}l{L}l{L}t{2*L}'
                labels.append(f'new/{b}/{volume}/{mass:g}')
                cost += price(EnsembleKey(str(b), volume, str(mass)))*(n_new + spec.thermalization)
        synthetic = {'means': np.array(new_means), 'window': {}, 'count': len(couplings)}
        for (key, wi), window in self.windows.items():
            template = window.template
            times = sorted(set(template.times))
            observables = sorted(set(template.observables)) if template.observables is not None else [key[2]]
            add = {'x': [], 'y': [], 'times': [], 'observables': [], 'weights': [], 'x_means': []}
            for spec in couplings:
                b = _decimal(spec.bare_coupling)
                for time in times:
                    for observable in observables:
                        if window.x_count:
                            add['x'].append(index[b, 'x', time, observable])
                        add['y'].append(index[b, 'y', time, observable])
                        add['times'].append(time)
                        add['observables'].append(observable)
                        add['x_means'].append(x_new[b][time, observable])
                        if template.quadrature_weights is not None:
                            match = np.flatnonzero((template.times == time) & (
                                np.asarray(template.observables) == observable if template.observables is not None
                                else True))
                            add['weights'].append(float(template.quadrature_weights[match[0]]))
            synthetic['window'][id(window)] = {k: np.asarray(v, dtype=np.intp if k in ('x', 'y') else None)
                                               for k, v in add.items()}
        return pieces, labels, synthetic, cost

    # ------------------------------------------------------------------
    def allocate(self, budget: float, *, cost: Callable[[EnsembleKey], float] | None = None,
                 name: str | None = None) -> ProjectionScenario:
        """Neyman allocation of ``budget`` added cost over existing ensembles (fixed method).

        Minimizes sum_e v_e N0_e / N_e at sum_e c_e (N_e - N0_e) = budget with
        N_e >= N0_e: N_e = max(N0_e, sqrt(v_e N0_e / (lambda c_e))). v_e N0_e
        is the measured per-configuration variance, so autocorrelation enters.
        """
        price = cost or _sites
        current = self._archive(self.responses, self.pieces, self.priors)
        v = np.maximum(self._allocations(current)[:len(self.pieces)], 0.)
        n0 = np.array(self.configurations, float)
        c = np.array([price(_key(g)) for g in self.identities])

        def planned(lam: float) -> np.ndarray:
            return np.maximum(n0, np.sqrt(v*n0/(lam*c)))

        def spent(lam: float) -> float:
            return float(c @ (planned(lam) - n0))
        lo, hi = 1e-300, 1.
        while spent(hi) > budget:
            hi *= 1e3
        while spent(lo) < budget and lo < hi:
            lo = max(lo*1e3, 1e-300) if spent(lo*1e3) < budget else lo
            if spent(lo*1e3) >= budget:
                break
        lo_log, hi_log = np.log(lo), np.log(hi)
        for _ in range(200):
            mid = (lo_log + hi_log)/2
            if spent(np.exp(mid)) > budget:
                lo_log = mid
            else:
                hi_log = mid
        n = np.round(planned(np.exp(hi_log))).astype(int)
        items = tuple(Statistics(_key(g).coupling, _key(g).volume, int(k), _key(g).mass)
                      for g, k, k0 in zip(self.identities, n, self.configurations) if k > k0)
        return ProjectionScenario(name or f'Neyman allocation of {budget:.4g}', items)

    def budget_for(self, ratio: float, *, cost: Callable[[EnsembleKey], float] | None = None,
                   method: str = 'fixed') -> tuple[float, ProjectedError]:
        """Smallest Neyman budget reaching an SD ratio (fixed), then the projection by ``method``."""
        floor = self.project(ProjectionScenario.uniform(1e6), method='fixed').ratio
        if ratio <= floor:
            raise StrongCouplingError(f'SD ratio {ratio:g} is below the fixed-design floor {floor:.4g} '
                                      '(priors, spread and fixed inputs); more statistics alone cannot reach it')
        lo, hi = 0., 1.
        while self.project(self.allocate(hi, cost=cost), method='fixed').ratio > ratio:
            lo, hi = hi, hi*4
        for _ in range(60):
            mid = (lo + hi)/2
            if self.project(self.allocate(mid, cost=cost), method='fixed').ratio > ratio:
                lo = mid
            else:
                hi = mid
        return hi, self.project(self.allocate(hi, cost=cost), method=method, cost=cost)


def _sites(key: EnsembleKey) -> float:
    """Default cost per configuration: lattice sites (relative units)."""
    return float(np.prod(LatticeGeometry.parse(key.volume).extents))


def _key(group) -> EnsembleKey:
    return EnsembleKey(group.attribute('bare coupling'), group.attribute('volume'), group.attribute('mass'))


def _catalog(source, positions: Mapping[int, int]) -> dict[int, tuple]:
    """Global joint-input index -> (x|y, bare coupling, flow time, observable)."""
    catalog = {}
    for trajectory in source.trajectories:
        bare = trajectory.key.identity[0].normalize()
        for channel in trajectory.channels:
            for time, value in zip(channel.flow_times, channel.coupling):
                if id(value) in positions:
                    catalog[positions[id(value)]] = ('x', bare, float(time), channel.observable)
            for time, value in zip(channel.beta_flow_times, channel.beta):
                if id(value) in positions:
                    catalog[positions[id(value)]] = ('y', bare, float(time), channel.observable)
    if len(catalog) != len(positions):
        raise StrongCouplingError('joint inputs are not all infinite-volume couplings and beta values')
    return catalog
