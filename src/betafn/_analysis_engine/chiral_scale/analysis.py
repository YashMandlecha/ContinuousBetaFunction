"""Physical-input adapter and configuration-driven chiral scale determination.

Finite matching and common-likelihood BAIC use the implementations and
authorities in api.py and averaging.py (Neil--Sitison,
DOI 10.1103/PhysRevD.109.014510). Renormalization-scale scenarios retain the
same declared likelihood metric; they are separate systematic scenarios,
not additional members or independent measurements of the central average.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import json

import gvar as gv
import numpy as np

from ..execution import validate_workers
from ..execution.progress import Progress, validate_verbosity
from ..lambda_parameter import ContinuumBetaFunctions
from .api import (ChiralScaleError, EnergyCoefficients, FlowConvention,
                  MassInputs, MasslessBeta, PhysicalFlowData)
from .averaging import ChiralScaleAverageResult, ChiralScaleModelAverage, run_pooled


@dataclass(frozen=True)
class PhysicalFlowProjection:
    """A measured joint projection, loaded in the continuum's GVar source space."""

    archive: str | Path
    metadata: str | Path
    convention: FlowConvention = field(default_factory=FlowConvention)

    def load(self, beta: MasslessBeta) -> PhysicalFlowData:
        return PhysicalFlowData.from_projection(
            self.archive, self.metadata, factory=beta.gvar_factory(),
            convention=self.convention,
        )


@dataclass(frozen=True)
class ChiralScaleAnalysis:
    """Fit a physical chiral scale and its declared scale-variation scenarios.

    The finite regional curve and independently measured physical inputs are
    joined once. Callers pass the same ContinuumBetaFunctions to Lambda; the
    result retains that identity as well as its full live source ancestry.
    """

    data: PhysicalFlowProjection
    model: ChiralScaleModelAverage
    coefficients: EnergyCoefficients | None = None
    # None (default): the model's declared metric (ChiralScaleModelAverage.weighting_metric),
    # built on every run: the physical-only weight if declared, else the pilot of the continuum
    # passed to run().
    # An explicit matrix is for tests and declared re-analyses only; a matrix saved from an
    # earlier continuum is stale and mis-scores candidates (2026-10-28 study).
    weighting_covariance: tuple[tuple[float, ...], ...] | None = field(default=None, repr=False)
    scale_variations: tuple[float, ...] = ()
    region: str = 'all'
    flow: str = 'wilson'
    observable: str = 'common'
    verbosity: int = 0
    workers: int = 1
    # Declared upper coupling for the beta path beyond the measured domain; None keeps
    # the measured domain (MasslessBeta.from_continuum).
    beta_extension: float | None = None
    # Weight-sensitivity scan: the central scale refit with each of these shrinkage values in
    # place of the declared physical_weight_shrinkage. Reported beside the result, never
    # entered into the average or the error budget
    # (docs/research/chiral-t0-bruno-sommer-tests-2026-10-29.md).
    shrinkage_sensitivity: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        validate_verbosity(self.verbosity)
        validate_workers(self.workers)
        if not isinstance(self.data, PhysicalFlowProjection) or not isinstance(self.model, ChiralScaleModelAverage):
            raise ChiralScaleError('pass a physical projection and a chiral-scale model average')
        variations = tuple(float(x) for x in self.scale_variations)
        if (not np.isfinite(variations).all() or any(x <= 0 for x in variations)
                or len(set(variations)) != len(variations)
                or self.model.reference_plan.xi in variations):
            raise ChiralScaleError('scale variations must be distinct positive scales different from the central scale')
        object.__setattr__(self, 'scale_variations', variations)
        if self.weighting_covariance is not None:
            c = np.asarray(self.weighting_covariance, dtype=float)
            if c.ndim != 2 or c.shape[0] != c.shape[1] or not np.isfinite(c).all():
                raise ChiralScaleError('weighting covariance must be a finite square matrix')
            object.__setattr__(self, 'weighting_covariance', tuple(tuple(float(x) for x in row) for row in c))
        if self.shrinkage_sensitivity:
            if self.model.physical_weight_shrinkage is None or self.weighting_covariance is not None:
                raise ChiralScaleError('a shrinkage sensitivity needs a declared physical-only weight')
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in self.shrinkage_sensitivity):
                raise ChiralScaleError('shrinkage sensitivities must be numbers')
            values = tuple(float(x) for x in self.shrinkage_sensitivity)
            if (not all(0 <= x <= 1 for x in values) or len(set(values)) != len(values)
                    or self.model.physical_weight_shrinkage in values):
                raise ChiralScaleError('shrinkage sensitivities must be distinct values in [0, 1] other than the declared one')
            object.__setattr__(self, 'shrinkage_sensitivity', values)

    def run(self, continuum: ContinuumBetaFunctions) -> ChiralScaleAnalysisResult:
        if not isinstance(continuum, ContinuumBetaFunctions):
            raise ChiralScaleError('pass live continuum functions or load their joint archive once')
        beta = MasslessBeta.from_continuum(continuum, region=self.region, flow=self.flow,
                                         observable=self.observable, extension=self.beta_extension)
        data = self.data.load(beta)
        masses = MassInputs.reference(beta.gvar_factory())
        progress = Progress(self.verbosity, 'Chiral scale')
        # One common metric for the central scale and every scenario, built here, never
        # frozen: the model's declared physical-only weight, or else the reference pilot
        # from THIS continuum (ChiralScaleModelAverage.weighting_metric).
        metric = (self.weighting_covariance if self.weighting_covariance is not None else
                  self.model.weighting_metric(data, beta, masses=masses, coefficients=self.coefficients))

        def fit(model: ChiralScaleModelAverage) -> ChiralScaleAverageResult:
            progress.message(f'xi={model.reference_plan.xi:g}; {len(model.plans)} candidates')
            result = model.run(data, beta, masses=masses, coefficients=self.coefficients,
                               weighting_covariance=metric, verbosity=self.verbosity,
                               workers=self.workers)
            return result if self.weighting_covariance is not None else replace(result, weighting=self.model.weighting)

        varied_models = [(xi, replace(self.model, plans=tuple(replace(p, xi=xi) for p in self.model.plans),
                                      reference_plan=replace(self.model.reference_plan, xi=xi)))
                         for xi in self.scale_variations]
        shrunk_models = [(lam, replace(self.model, physical_weight_shrinkage=lam))
                         for lam in self.shrinkage_sensitivity]
        variations: list[tuple[float, ChiralScaleAverageResult]] = []
        shrinkages: list[tuple[float, ChiralScaleAverageResult]] = []
        if self.workers > 1 and (varied_models or shrunk_models):
            # Scheduling only: every scenario's candidates share one process pool
            # (averaging.run_pooled); each candidate and average is computed as below.
            count = len(self.model.plans)
            jobs = ([(self.model, metric, f'xi={self.model.reference_plan.xi:g}; {count} candidates')]
                    + [(m, metric, f'xi={xi:g}; {count} candidates') for xi, m in varied_models]
                    + [(m, None, f'weight sensitivity lambda={lam:g}; {count} candidates')
                       for lam, m in shrunk_models])
            pooled = run_pooled(jobs, data, beta, masses, self.coefficients,
                                workers=self.workers, verbosity=self.verbosity)
            relabel = ((lambda r: r) if self.weighting_covariance is not None
                       else (lambda r: replace(r, weighting=self.model.weighting)))
            central = relabel(pooled[0])
            variations = [(xi, relabel(r)) for (xi, _), r in zip(varied_models, pooled[1:1+len(varied_models)])]
            shrinkages = [(lam, r) for (lam, _), r in zip(shrunk_models, pooled[1+len(varied_models):])]
        else:
            central = fit(self.model)
            for xi, varied in varied_models:
                variations.append((xi, fit(varied)))
            for lam, shrunk in shrunk_models:
                progress.message(f'weight sensitivity lambda={lam:g}; {len(self.model.plans)} candidates')
                shrinkages.append((lam, shrunk.run(
                    data, beta, masses=masses, coefficients=self.coefficients,
                    verbosity=self.verbosity, workers=self.workers)))
        return ChiralScaleAnalysisResult(self, continuum, central, tuple(variations), data, masses,
                                         tuple(shrinkages))


@dataclass(frozen=True)
class ScaleVariationGroup:
    """Central-scale shifts of t0 for candidates sharing one plan attribute.

    Shifts are relative mean differences t0(xi)/t0(central)-1 of the same
    candidate (plan matched with xi replaced). `weighted_shifts` uses the
    central weights renormalized inside the group; `largest_shifts` is the
    largest |shift| of any group member. Diagnostic only: it does not enter
    the error budget, which uses the averaged scenarios.
    """
    attribute: str
    value: object
    candidates: int
    central_weight: float
    weighted_shifts: tuple[tuple[float, float], ...]
    largest_shifts: tuple[tuple[float, float], ...]


@dataclass(frozen=True, repr=False)
class ChiralScaleAnalysisResult:
    configuration: ChiralScaleAnalysis
    continuum: ContinuumBetaFunctions = field(repr=False, compare=False)
    central: ChiralScaleAverageResult
    scale_variations: tuple[tuple[float, ChiralScaleAverageResult], ...]
    # The live joint inputs, so downstream budgets can name their sources.
    physical: PhysicalFlowData | None = field(default=None, repr=False, compare=False)
    masses: MassInputs | None = field(default=None, repr=False, compare=False)
    # Central-scale averages under the other declared shrinkage values; sensitivity only.
    shrinkage_scenarios: tuple[tuple[float, ChiralScaleAverageResult], ...] = ()

    @property
    def t0_fm2(self) -> object:
        return self.central.t0_fm2

    @property
    def smearing_radius_fm(self) -> object:
        return self.central.smearing_radius_fm

    def scale_variation_groups(self, attribute: str = 'low_fm2', *,
                               minimum_residual_dof: int = 0) -> tuple[ScaleVariationGroup, ...]:
        """Per-candidate SFTX shifts grouped by a ChiralScalePlan attribute.

        minimum_residual_dof drops central candidates below that residual dof
        before grouping, i.e. the groups a stricter declared adequacy rule would
        give. Prior weights are uniform within a group, so renormalizing the
        remaining central weights reproduces that rule's weights exactly.
        """
        if not self.scale_variations:
            raise ChiralScaleError('no scale scenarios were run')
        central = self.central
        if not hasattr(central.members[0].plan, attribute):
            raise ChiralScaleError(f'ChiralScalePlan has no attribute {attribute!r}')
        if isinstance(minimum_residual_dof, bool) or not isinstance(minimum_residual_dof, int) or minimum_residual_dof < 0:
            raise ChiralScaleError('minimum_residual_dof must be a non-negative integer')
        xi0 = central.members[0].plan.xi
        varied = [(xi, {replace(m.plan, xi=xi0): float(gv.mean(m.t0_fm2)) for m in r.members})
                  for xi, r in self.scale_variations]
        groups: dict[object, list[tuple[float, dict[float, float]]]] = {}
        for m, w in zip(central.members, central.weights):
            if minimum_residual_dof and m.diagnostics.residual_dof < minimum_residual_dof:
                continue
            t0 = float(gv.mean(m.t0_fm2))
            shifts = {xi: table[m.plan]/t0-1 for xi, table in varied if m.plan in table}
            groups.setdefault(getattr(m.plan, attribute), []).append((float(w), shifts))
        out = []
        for value, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
            total = sum(w for w, _ in rows)
            weighted, largest = [], []
            for xi, _ in varied:
                have = [(w, s[xi]) for w, s in rows if xi in s]
                if not have:
                    continue
                norm = sum(w for w, _ in have)
                weighted.append((xi, sum(w*d for w, d in have)/norm if norm > 0 else float(np.mean([d for _, d in have]))))
                largest.append((xi, max((d for _, d in have), key=abs)))
            out.append(ScaleVariationGroup(attribute, value, len(rows), total, tuple(weighted), tuple(largest)))
        return tuple(out)

    def report(self) -> str:
        report = self.central.report()
        if self.scale_variations:
            report += '\nSFTX scale scenarios: ' + ', '.join(f'xi={xi:g}' for xi, _ in self.scale_variations)
            for g in self.scale_variation_groups():
                report += (f'\n  {g.attribute}={g.value}: {g.candidates} candidates, central weight {g.central_weight:.3f}; '
                           'weighted t0 shift ' + ', '.join(f'xi={xi:g}: {d:+.4f}' for xi, d in g.weighted_shifts)
                           + '; largest ' + ', '.join(f'xi={xi:g}: {d:+.4f}' for xi, d in g.largest_shifts))
        if self.shrinkage_scenarios:
            t0 = float(gv.mean(self.central.t0_fm2)); sd = float(gv.sdev(self.central.t0_fm2))
            report += ('\nWeight sensitivity (central scale; not in the average or the error budget): '
                       + '; '.join(f'lambda={lam:g}: t0 = {r.t0_fm2}, shift {(float(gv.mean(r.t0_fm2))-t0)/sd:+.2f} SD'
                                   for lam, r in self.shrinkage_scenarios))
        return report

    def __repr__(self) -> str:
        return self.report()

    def save(self, path: str | Path) -> None:
        """Save evidence; use live results downstream to retain ancestry."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(schema='betafn._analysis_engine.chiral-scale-analysis', version=1,
                      central=self.central.to_record(),
                      scale_variations=[dict(xi=xi, result=result.to_record())
                                        for xi, result in self.scale_variations],
                      shrinkage_sensitivity=[dict(shrinkage=lam, result=result.to_record())
                                             for lam, result in self.shrinkage_scenarios],
                      continuum_provenance=list(self.continuum.provenance))
        path.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
