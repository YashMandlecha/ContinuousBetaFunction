"""Covariance-aware error budgets for a blinded alpha_s prediction.

Input-level terms always include cross-covariances. Optional source covariance
components must reconstruct the FULL input covariance, so upstream statistics,
model spreads and calibration errors cannot silently be counted twice.

Sources. Input-level budget terms are Cov(d_i, d_alpha) of the linear propagation; they sum to
the variance because covariance is bilinear (a toolkit construction, no external source).
Declared systematic envelopes are added in quadrature, a toolkit policy (docs/strong-coupling.md).
"""
from dataclasses import dataclass, replace
import json
import numpy as np
import gvar as gv
from .api import BlindedValue, SmearingRadius, _covariance, _save
from ..theory.msbar import StrongCouplingError


@dataclass(frozen=True)
class InputCovarianceComponent:
    name: str
    category: str
    covariance: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        c = np.asarray(self.covariance, float)
        if (not self.name or self.category not in ('statistical', 'model', 'external', 'other')
                or c.shape != (5, 5) or not np.isfinite(c).all()):
            raise StrongCouplingError('a source budget needs a name, category and finite 5x5 input covariance')
        scale = np.sqrt(np.maximum(np.diag(c), 0)); scale = np.where(scale>0, scale, 1.)
        normalized = c/scale[:, None]/scale[None, :]
        if (np.any(np.diag(c)<0) or not np.allclose(normalized, normalized.T, atol=1e-10, rtol=0)
                or np.linalg.eigvalsh((normalized+normalized.T)/2)[0]<-1e-9):
            raise StrongCouplingError('a source covariance component must be positive semidefinite')
        object.__setattr__(self, 'covariance', tuple(tuple(float(x) for x in row) for row in c))


@dataclass(frozen=True)
class SystematicEstimate:
    """A separately declared absolute alpha_s error estimate (not a posterior)."""
    name: str
    magnitude: float
    provenance: str

    def __post_init__(self):
        if not self.name or not self.provenance or not np.isfinite(self.magnitude) or self.magnitude<0:
            raise StrongCouplingError('systematic estimates require a name, finite nonnegative magnitude and provenance')


@dataclass(frozen=True)
class StrongCouplingErrorBudget:
    _record_json: str

    def to_record(self):return json.loads(self._record_json)

    def save(self, path):_save(path, self.to_record())

    def report(self):
        r = self.to_record()
        lines = [f'BLINDED alpha_s(MZ) error budget; blind ID={r["blind_id"]}',
                 f'Mean={r["mean"]:.8f}; propagated input SD={r["input_sd"]:.6g}',
                 'Input contribution | signed variance | percent of input variance']
        for row in r['input_terms']:
            lines.append(f'{row["name"]} | {row["variance"]:.6g} | {row["percent"]:.3f}%')
        if r['source_terms']:
            lines.append('Upstream source | category | SD in alpha_s | percent of input variance')
            for row in r['source_terms']:
                lines.append(f'{row["name"]} | {row["category"]} | {row["sd"]:.6g} | {row["percent"]:.3f}%')
            for name, sd in r['category_sd'].items():lines.append(f'{name} SD={sd:.6g}')
        if r['systematic_estimates']:
            for row in r['systematic_estimates']:
                lines.append(f'{row["name"]}: absolute estimate={row["magnitude"]:.6g}')
            lines.append(f'Working combined SD (input variance + declared estimates in quadrature)={r["working_combined_sd"]:.6g}')
        diagnostics = r.get('perturbative_diagnostics') or {}
        if 'one_step_order_shifts' in diagnostics:
            lines.append('Order lowered in one step at a time (signed shifts in blinded alpha_s):')
            lines.extend(f'  {step}: {shift:+.6g}' for step, shift in diagnostics['one_step_order_shifts'].items())
        if 'implicit_lambda_conversion_shift' in diagnostics:
            lines.append(f'Implicit Lambda conversion cross-check: {diagnostics["implicit_lambda_conversion_shift"]:+.6g}')
        elif 'implicit_lambda_conversion_unavailable' in diagnostics:
            lines.append(f'Implicit Lambda conversion cross-check unavailable: {diagnostics["implicit_lambda_conversion_unavailable"]}')
        if 'running_roundtrip_difference' in diagnostics:
            lines.append(f'Five-flavor running round-trip difference at bottom threshold: {diagnostics["running_roundtrip_difference"]:+.3g}')
        lines.extend(('Input cross-terms may be negative; the signed variance terms sum to the propagated variance.',
                      'Source rows partition that same variance and are not added to the input rows.'))
        return '\n'.join(lines)


def error_budget(result, *, components=(), additional_systematics=(), perturbative_checks=True):
    """Budget the default conventional-MZ coupling route, preserving covariance.

    Unit-variance independent GVars serve only as differentiation seeds. No
    uncertain physical input is replaced in the result. Components are
    optional 5x5 covariance partitions in StrongCouplingInputs.input_names
    order. Without them the budget never guesses a statistics/model split.
    """
    inputs = result.inputs
    factory = gv.gvar_factory()
    seeds = factory(np.asarray(gv.mean(inputs.values)), np.ones(5))
    seeded = replace(inputs,
        normalization=BlindedValue(seeds[0], 'MSbar', inputs.normalization.blind_id,
                                   inputs.normalization.normalization),
        radius=SmearingRadius(seeds[1], inputs.radius.definition), bottom_mass_gev=seeds[2],
        z_mass_gev=seeds[3], z_width_gev=seeds[4])
    answer = result.configuration.run(seeded).alpha_s_mz.value
    jacobian = np.array([answer.deriv(x) for x in seeds])
    covariance = _covariance(inputs.values)
    variance = float(jacobian@covariance@jacobian)
    propagated = float(_covariance([result.alpha_s_mz.value])[0, 0])
    if not np.isclose(variance, propagated, rtol=2e-6, atol=1e-20):
        raise StrongCouplingError('error-budget derivatives do not reconstruct propagated uncertainty')
    percent = lambda v: 100*v/variance if variance else 0.
    terms = []
    for i, name in enumerate(inputs.input_names):
        v = jacobian[i]**2*covariance[i, i]
        terms.append(dict(name=name, variance=float(v), percent=percent(v)))
    for i in range(5):
        for j in range(i):
            v = 2*jacobian[i]*jacobian[j]*covariance[i, j]
            if abs(v)>1e-12*max(variance, 1e-30):
                terms.append(dict(name=f'covariance: {inputs.input_names[j]} / {inputs.input_names[i]}',
                                  variance=float(v), percent=percent(v)))
    source_terms = []; categories = {}
    components = tuple(components)
    if components:
        if any(not isinstance(c, InputCovarianceComponent) for c in components) or len({c.name for c in components})!=len(components):
            raise StrongCouplingError('source components must have distinct names')
        summed = sum(np.asarray(c.covariance) for c in components)
        normalization = np.sqrt(np.maximum(np.diag(covariance), 0)); normalization = np.where(normalization>0, normalization, 1.)
        if np.max(np.abs((summed-covariance)/normalization[:, None]/normalization[None, :]))>2e-6:
            raise StrongCouplingError('source components must reconstruct the complete joint input covariance')
        for component in components:
            v = float(jacobian@np.asarray(component.covariance)@jacobian)
            if v < -1e-12*max(variance, 1e-30):
                raise StrongCouplingError('negative source variance')
            v = max(v, 0.)
            source_terms.append(dict(name=component.name, category=component.category,
                                     variance=v, sd=float(np.sqrt(v)), percent=percent(v)))
            categories[component.category] = categories.get(component.category, 0.)+v
    estimates = tuple(additional_systematics)
    if any(not isinstance(s, SystematicEstimate) for s in estimates) or len({s.name for s in estimates})!=len(estimates):
        raise StrongCouplingError('systematic estimates need distinct declared names')
    diagnostics = None
    if perturbative_checks:
        if any(s.name == 'running and bottom matching' for s in estimates):
            raise StrongCouplingError('running/matching estimate is already supplied; disable automatic perturbative checks')
        diagnostics = result.configuration.sensitivities(inputs)
        envelope = max(abs(diagnostics['route_difference_mean']),
                       *(abs(s['shift']) for s in diagnostics['scenarios']))
        estimates += (SystematicEstimate('running and bottom matching', envelope,
            'Maximum of matching-scale factors 0.5/1/2, one lower order, and direct-Lambda route shift; counted once.'),)
    record = dict(schema='betafn._analysis_engine.blinded-alpha-error-budget', version=1, blinded=True,
        blind_id=inputs.normalization.blind_id, mean=float(gv.mean(result.alpha_s_mz.value)),
        input_sd=float(np.sqrt(variance)), input_variance=variance, jacobian=jacobian.tolist(),
        input_names=list(inputs.input_names), input_terms=terms, source_terms=source_terms,
        category_sd={k:float(np.sqrt(v)) for k, v in sorted(categories.items())},
        systematic_estimates=[dict(name=s.name, magnitude=s.magnitude, provenance=s.provenance) for s in estimates],
        working_combined_sd=float(np.sqrt(variance+sum(s.magnitude**2 for s in estimates))),
        perturbative_diagnostics=diagnostics,
        policy='Local joint propagation. Source components partition input variance. Additional systematic envelopes are explicit working estimates, not independent posterior samples.')
    return StrongCouplingErrorBudget(json.dumps(record, sort_keys=True, allow_nan=False))
