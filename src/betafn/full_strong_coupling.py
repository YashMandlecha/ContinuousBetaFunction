"""Toolkit live-input and error-budget semantics with RunDec evolution.

This stage accepts only the toolkit's live Lambda and all-four-massless chiral
scale results.  It deliberately cannot turn the physical-mass proxy into a
chiral result.

Blinding.  With ``alpha_blinding=None`` (legacy) alpha_s inherits the Lambda
blind through nonlinear running of the blinded Lambda.  With
``alpha_blinding=(lambda_identity, alpha_identity)`` the alpha_s chain is
evaluated inside protected callbacks on the TRUE Lambda and every alpha_s
output receives one secret additive offset (see betafn.blinding).  Lambda
outputs (lambda4/lambda5) always stay in the Lambda-blinded chain.
"""
import math
from dataclasses import asdict, dataclass, replace, field
from copy import deepcopy
from functools import cached_property
from time import perf_counter
import numpy as np
import gvar as gv

from betafn._analysis_engine.strong_coupling import (
    BlindedPrediction, StrongCouplingAnalysis, StrongCouplingCalculation,
    StrongCouplingResult, StrongCouplingInputs, SmearingRadius, SystematicEstimate,
)
from betafn._analysis_engine.strong_coupling.analysis import StrongCouplingAnalysisResult
from betafn._analysis_engine.theory.msbar import StrongCouplingError

_NAMES = (
    'lambda4_gev', 'lambda5_coupling_gev', 'lambda5_direct_gev',
    'alpha4_at_threshold', 'alpha5_at_threshold', 'alpha_s_mz',
    'alpha_s_mz_direct', 'alpha_s_complex_pole',
    'alpha_s_complex_pole_direct',
)


class _ReusableStrongCouplingInputs(StrongCouplingInputs):
    """Cache the five-input snapshot while retaining the ORIGINAL live GVars.

    dataclasses.replace constructs a new object (and an empty cache), so a
    changed scale, external input or derivative seed cannot inherit this record.
    Return copies to prevent a caller from modifying the cached covariance.
    """
    @cached_property
    def _input_record(self):
        return super().to_record()

    def to_record(self):
        return deepcopy(self._input_record)


@dataclass(frozen=True, repr=False)
class RunDecStrongCouplingResult(StrongCouplingResult):
    """Retain toolkit's result/budget API; label the numerical backend truthfully."""
    propagation_jacobian: tuple = field(default=(), repr=False)

    @cached_property
    def _prediction_record(self):
        import rundec
        # Factor the ORIGINAL primary ancestry once, rather than replacing it
        # with J C J.T where strong cancellations can lose small variances.
        record = super().to_record()
        record['backend'] = dict(rundec=getattr(rundec, '__version__', 'installed'),
                                 gvar=gv.__version__, numpy=np.__version__)
        record['lambda_route'] = ('RunDec DecLambdaUp finite-order direct route; '
                                  'coupling route uses the selected Lambda conversion, DecAsUpSI, AlphasExact')
        record['lambda_conversion'] = dict(method=self.configuration.lambda_conversion,
            reference_gev=self.configuration.lambda_reference_gev,
            canonical_backend='Subtracted MSbar beta integral, scipy quad/brentq; RunDec for evolution/decoupling',
            asymptotic_backend='RunDec AlphasLam inverse-log expansion')
        record.update(_alpha_blinding_record(self.configuration))
        return record

    def to_record(self):
        return deepcopy(self._prediction_record)

    def error_budget(self, *, components=(), additional_systematics=(), perturbative_checks=True):
        if not self.propagation_jacobian:
            return super().error_budget(components=components,
                additional_systematics=additional_systematics, perturbative_checks=perturbative_checks)
        # The budget algebra needs only the audited 5x5 joint covariance, not
        # repeated traversal of every original measurement. This diagnostic
        # copy is local; self.inputs and all published predictions keep their
        # complete live ancestry and Lambda--radius cross-correlation.
        from ._analysis_engine.lambda_parameter import BlindedValue
        from ._analysis_engine.strong_coupling.budget import error_budget
        record = self.inputs.to_record()
        C = np.asarray(record['covariance'])
        values = gv.gvar_factory()(record['mean'], (C+C.T)/2)
        inputs = replace(self.inputs,
            normalization=BlindedValue(values[0], 'MSbar', self.inputs.normalization.blind_id,
                                      self.inputs.normalization.normalization),
            radius=SmearingRadius(values[1], self.inputs.radius.definition),
            bottom_mass_gev=values[2], z_mass_gev=values[3], z_width_gev=values[4])
        centers = np.asarray(gv.mean([p.value for p in self.predictions]))
        shifted = centers + np.asarray(self.propagation_jacobian) @ (values-record['mean'])
        predictions = tuple(replace(p, value=v) for p,v in zip(self.predictions, shifted))
        diagnostic = StrongCouplingResult(self.configuration, inputs, predictions)
        if perturbative_checks and any(s.name=='QCD conversion, running and matching' for s in additional_systematics):
            raise StrongCouplingError('QCD perturbative estimate already supplied; disable the automatic estimate')
        budget = error_budget(diagnostic, components=components,
            additional_systematics=additional_systematics, perturbative_checks=perturbative_checks)
        index = next(i for i,p in enumerate(self.predictions) if p.observable == 'alpha_s_mz')
        original_variance = self._prediction_record['covariance'][index][index]
        if not np.isclose(budget.to_record()['input_variance'], original_variance,
                          rtol=2e-6, atol=1e-20):
            raise StrongCouplingError('error-budget derivatives do not reconstruct propagated uncertainty')
        if perturbative_checks:
            import json
            from ._analysis_engine.strong_coupling.budget import StrongCouplingErrorBudget
            record=budget.to_record()
            for estimate in record['systematic_estimates']:
                if estimate['name']=='running and bottom matching':
                    estimate['name']='QCD conversion, running and matching'
                    estimate['provenance']=('One maximum envelope of the declared overall-order, independent '
                        'threshold-scale, applicable conversion-scale, selected representation and direct-route variations. '
                        'Stagewise shifts are diagnostics, not independent extra errors.')
            record['perturbative_diagnostics']['envelope_components']={
                **{s['name']:abs(s['shift']) for s in record['perturbative_diagnostics']['scenarios']},
                'direct_route':abs(record['perturbative_diagnostics']['route_difference_mean'])}
            budget=StrongCouplingErrorBudget(json.dumps(record,allow_nan=False))
        if self.configuration.alpha_blinding is not None:
            import json
            from ._analysis_engine.strong_coupling.budget import StrongCouplingErrorBudget
            record=budget.to_record();record.update(_alpha_blinding_record(self.configuration))
            budget=StrongCouplingErrorBudget(json.dumps(record,allow_nan=False))
        return budget


def _alpha_blinding_record(configuration):
    pair = getattr(configuration, 'alpha_blinding', None)
    if pair is None:
        return dict(alpha_blinding='inherited from the Lambda blind through nonlinear running (legacy)')
    return dict(alpha_blind_id=pair[1], alpha_blinding=dict(
        lambda_blind_id=pair[0], alpha_blind_id=pair[1],
        convention=('alpha_s evaluated from the TRUE Lambda inside protected callbacks, then shifted by one '
                    'secret additive offset. Absolute uncertainties and covariances are physical; '
                    'Lambda-type outputs keep the shared Lambda blind.')))


@dataclass(frozen=True)
class RunDecStrongCouplingCalculation(StrongCouplingCalculation):
    """Five-loop running/four-loop matching by default, with toolkit budgets."""
    lambda_conversion: str = 'canonical'
    lambda_reference_gev: float | None = None
    include_lambda_representation: bool = True
    # PUBLIC identities only: (shared Lambda blind ID, separate alpha_s blind ID).
    alpha_blinding: tuple | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.alpha_blinding is not None:
            pair = tuple(self.alpha_blinding)
            if len(pair) != 2 or not all(isinstance(x, str) and x for x in pair):
                raise ValueError('alpha_blinding must be (lambda_blind_identity, alpha_blind_identity)')
            object.__setattr__(self, 'alpha_blinding', pair)
        if self.lambda_conversion not in ('canonical','asymptotic'):
            raise ValueError('lambda_conversion must be canonical or asymptotic')
        if self.lambda_reference_gev is not None and (
                not np.isfinite(self.lambda_reference_gev) or self.lambda_reference_gev<=0):
            raise ValueError('lambda_reference_gev must be positive and finite or None')
        if not isinstance(self.include_lambda_representation,bool):
            raise ValueError('include_lambda_representation must be boolean')

    def alpha_from_lambda(self, lam, mu, nf, *, loops=None):
        """Same canonical Lambda invariant as the lattice integral, or legacy expansion.

        The exact integral solves the DECLARED truncated beta function, not an
        all-order theory. This uses scipy quadrature/root finding; RunDec still
        supplies all coupling evolution and flavor matching. Compare RunDec 3,
        arXiv:1703.03751 Sec. 3.1.3, on separating conversion and threshold scales.
        """
        order=self.loops if loops is None else loops
        if self.lambda_conversion=='canonical':
            from ._analysis_engine.theory.msbar import MSbarRunning
            return float(MSbarRunning(nf,order,rtol=self.rtol).alpha_from_lambda(lam,mu))
        import rundec
        return rundec.CRunDec().AlphasLam(float(lam),float(mu),int(nf),int(order))

    def lambda_from_alpha(self, alpha, mu, nf):
        if self.lambda_conversion=='canonical':
            from ._analysis_engine.theory.msbar import MSbarRunning
            return float(MSbarRunning(nf,self.loops,rtol=self.rtol).lambda_from_alpha(alpha,mu))
        import rundec
        lam=rundec.CRunDec().LamImpl(float(alpha),float(mu),int(nf),self.loops)
        if not np.isfinite(lam) or lam<=0:
            raise StrongCouplingError('RunDec asymptotic Lambda inverse failed closure')
        # LamImpl supplies a local physical bracket, but its native stopping
        # precision is insufficient for derivatives of the inverse. Refine it
        # without changing the declared AlphasLam function or relaxing checks.
        from scipy.optimize import brentq
        return brentq(lambda value:self.alpha_from_lambda(value,mu,nf)-alpha,
                      .8*lam,1.2*lam,xtol=1e-14,rtol=1e-14)

    def reference_scale(self, mb):
        return float(mb) if self.lambda_reference_gev is None else self.lambda_reference_gev

    # ----- protected alpha_s blinding helpers ---------------------------------
    def _blinds(self):
        from .blinding import registered_blind
        lam, alpha = (registered_blind(identity) for identity in self.alpha_blinding)
        return lam, alpha

    def _physical(self, computation):
        """computation(inverse_lambda_factor, alpha_offset) -> ALPHA-BLINDED output.

        Runs inside the two protected callbacks; the callback must add the
        offset to every alpha value and must return no unblinded quantity.
        """
        lam_blind, alpha_blind = self._blinds()
        value, identity = lam_blind._evaluate_at_blinded_scale(
            lambda shift: alpha_blind._evaluate_blinded(
                lambda offset: computation(math.exp(shift / 2.0), offset)))
        if identity != self.alpha_blinding[0]:
            raise ValueError('Lambda blind identity changed during the alpha_s evaluation')
        return value

    def _evolve_alpha(self, alpha, origin, target, nf, loops=None):
        """RunDec evolution of a REPORTED alpha value (alpha-blinded if enabled)."""
        import rundec
        order = self.loops if loops is None else loops
        if origin == target:
            return float(alpha)
        if self.alpha_blinding is None:
            return rundec.CRunDec().AlphasExact(float(alpha), float(origin), float(target), int(nf), int(order))
        return self._physical(lambda _, offset: rundec.CRunDec().AlphasExact(
            float(alpha) - offset, float(origin), float(target), int(nf), int(order)) + offset)

    def _reported_alpha_from_lambda(self, lam, mu, nf, *, loops=None):
        """alpha from a LAMBDA-BLINDED Lambda, returned in the alpha_s reporting convention."""
        if self.alpha_blinding is None:
            return self.alpha_from_lambda(lam, mu, nf, loops=loops)
        return self._physical(lambda inverse, offset:
                              self.alpha_from_lambda(lam * inverse, mu, nf, loops=loops) + offset)

    def _evaluate_numeric(self, values):
        """Central numeric chain; lambda entries Lambda-blinded, alpha entries reported.

        Also used for diagnostic shifts.  With alpha_blinding the alpha entries
        (indices 3..8) come from the physical chain plus the alpha offset.
        """
        result = self._evaluate_chain(values)
        if self.alpha_blinding is None:
            return result
        alphas = self._physical(lambda inverse, offset: self._evaluate_chain(
            (float(values[0]) * inverse, *map(float, values[1:])))[3:] + offset)
        result[3:] = alphas
        return result

    def _evaluate_chain(self, values):
        import rundec
        norm, radius, mb, mz, width = map(float, values)
        lam4 = .1973269804 * norm / radius  # hbar*c [GeV fm]
        mu = self.bottom_scale_ratio * mb
        if min(mu, mz) / lam4 <= 1.5:
            raise ValueError('RunDec input outside the perturbative domain')
        rd = rundec.CRunDec()
        reference=self.reference_scale(mb)
        a4 = self.alpha_from_lambda(lam4,reference,4)
        if reference!=mu:
            a4=rd.AlphasExact(a4,reference,mu,4,self.loops)
        a5 = rd.DecAsUpSI(a4, mb, mu, 4, self.loops)
        lam5_direct = rd.DecLambdaUp(lam4, mb, 4, self.loops)
        # The inverse uses the SAME Lambda definition as the conversion.
        lam5_coupling = self.lambda_from_alpha(a5,mu,5)
        pole = mz / np.sqrt(1 + (width / mz)**2)
        values_out = np.array((
            lam4, lam5_coupling, lam5_direct, a4, a5,
            rd.AlphasExact(a5, mu, mz, 5, self.loops),
            self.alpha_from_lambda(lam5_direct,mz,5),
            rd.AlphasExact(a5, mu, pole, 5, self.loops),
            self.alpha_from_lambda(lam5_direct,pole,5),
        ), dtype=float)
        if not np.isfinite(values_out).all() or np.any(values_out <= 0) or not 0 < a4 < .8:
            raise ValueError('RunDec returned an invalid coupling or Lambda')
        return values_out

    def run(self, inputs):
        import rundec
        from betafn._analysis_engine.strong_coupling import StrongCouplingInputs

        if not isinstance(inputs, StrongCouplingInputs):
            raise TypeError('Use live, jointly correlated StrongCouplingInputs')
        if self.alpha_blinding is not None and inputs.normalization.blind_id != self.alpha_blinding[0]:
            raise ValueError('Inputs carry a different Lambda blind than the alpha_s blinding plan')
        raw = np.asarray(inputs.values, dtype=object)
        means = np.asarray(gv.mean(raw), dtype=float)
        if means.shape != (5,) or not np.isfinite(means).all() or np.any(means <= 0):
            raise ValueError('Invalid blinded normalization, radius, mb, MZ or width')

        evaluate = self._evaluate_numeric
        center = evaluate(means)
        jacobian = np.empty((len(_NAMES), 5))
        for axis in range(5):
            step = 1e-3 * means[axis]

            def derivative(h):
                delta = np.zeros(5)
                delta[axis] = h
                return (-evaluate(means + 2*delta) + 8*evaluate(means + delta)
                        - 8*evaluate(means - delta) + evaluate(means - 2*delta)) / (12*h)

            coarse, fine = derivative(step), derivative(step/2)
            if not np.allclose(coarse, fine, rtol=3e-4, atol=1e-9):
                raise RuntimeError(f'RunDec derivative unstable for input {axis}')
            jacobian[:, axis] = fine
        propagated = center + jacobian @ (raw - means)
        alpha_id = None if self.alpha_blinding is None else self.alpha_blinding[1]
        predictions = tuple(BlindedPrediction(value, name,
            'GeV' if name.startswith('lambda') else '',
            inputs.normalization.blind_id if name.startswith('lambda') or alpha_id is None else alpha_id)
            for name, value in zip(_NAMES, propagated))
        return RunDecStrongCouplingResult(self, inputs, predictions,
            tuple(tuple(float(x) for x in row) for row in jacobian))

    def sensitivities(self, inputs):
        """Separate the order sensitivity of each stage on the same blinded inputs."""
        import rundec
        from betafn._analysis_engine.theory.msbar import MSbarRunning, StrongCouplingError

        means=np.asarray(gv.mean(inputs.values),float)
        baseline=self._evaluate_numeric(means)
        scenarios=[]
        varied_plans=[(f'bottom_scale_{r:g}',replace(self,bottom_scale_ratio=r))
                      for r in (.5,1.,2.) if r!=self.bottom_scale_ratio]
        if self.loops>1: varied_plans.append((f'loops_{self.loops-1}',replace(self,loops=self.loops-1)))
        for name,plan in varied_plans:
            value=plan._evaluate_numeric(means)[5]
            scenarios.append(dict(name=name,alpha_s_mz_mean=float(value),
                                  shift=float(value-baseline[5]),plan=asdict(plan)))
        record=dict(blinded=True,blind_id=inputs.normalization.blind_id,
                    route_difference_mean=float(baseline[6]-baseline[5]),scenarios=scenarios)
        norm, radius, mb, mz, _ = map(float, gv.mean(inputs.values))
        lam4_reported = .1973269804 * norm / radius
        mu = self.bottom_scale_ratio * mb
        rd = rundec.CRunDec()
        order = self.loops
        reference=self.reference_scale(mb)

        def stage_differences(lam4):
            """Only DIFFERENCES leave this function (blind-invariant at first order)."""
            def endpoint(conversion_order, four_running_order, matching_order, running_order):
                alpha4=self.alpha_from_lambda(lam4,reference,4,loops=conversion_order)
                if reference!=mu:
                    alpha4=rd.AlphasExact(alpha4,reference,mu,4,four_running_order)
                alpha5 = rd.DecAsUpSI(alpha4, mb, mu, 4, matching_order)
                return rd.AlphasExact(alpha5, mu, mz, 5, running_order)
            central = endpoint(order,order,order,order)
            out = {}
            if order > 1:
                lower = order - 1
                out['one_step_order_shifts'] = {
                    'four-flavor Lambda conversion': endpoint(lower,order,order,order)-central,
                    'four-flavor running': endpoint(order,lower,order,order)-central,
                    'bottom matching': endpoint(order,order,lower,order)-central,
                    'five-flavor running': endpoint(order,order,order,lower)-central,
                }
            a4=self.alpha_from_lambda(lam4,reference,4)
            if reference!=mu:a4=rd.AlphasExact(a4,reference,mu,4,order)
            alpha5 = rd.DecAsUpSI(a4, mb, mu, 4, order)
            out['running_roundtrip_difference'] = rd.AlphasExact(central, mz, mu, 5, order)-alpha5
            return out

        if self.alpha_blinding is None:
            stages = stage_differences(lam4_reported)
        else:
            stages = self._physical(lambda inverse, _: stage_differences(lam4_reported*inverse))
        record.update(stages)
        central = float(baseline[5])
        conversion_checks=[]
        for ratio in (.5,2.):
            varied=replace(self,lambda_reference_gev=ratio*reference)
            value=float(varied._evaluate_numeric(means)[5])
            scenario=dict(name=f'lambda_conversion_scale_{ratio:g}',shift=value-central,
                          reference_gev=ratio*reference,plan=asdict(varied))
            conversion_checks.append(scenario)
            if self.lambda_conversion=='asymptotic':
                record['scenarios'].append(dict(scenario,alpha_s_mz_mean=value))
        if self.lambda_conversion=='canonical' and max(abs(s['shift']) for s in conversion_checks)>max(100*self.rtol,1e-8):
            raise StrongCouplingError('Canonical Lambda conversion and RunDec RG evolution failed reference-scale closure')
        alternative=replace(self,lambda_conversion='asymptotic' if self.lambda_conversion=='canonical' else 'canonical')
        representation_shift=float(alternative._evaluate_numeric(means)[5])-central
        record['lambda_representation_check']=dict(selected=self.lambda_conversion,
            alternative=alternative.lambda_conversion,
            endpoint_shift=representation_shift,included_in_envelope=self.include_lambda_representation,
            policy='Higher-order prescription comparison; retained conservatively in the ONE envelope when enabled, never added independently.')
        if self.include_lambda_representation:
            record['scenarios'].append(dict(name='lambda_representation',shift=representation_shift,
                alpha_s_mz_mean=central+representation_shift,plan=asdict(alternative)))
        record['conversion_reference_gev']=reference
        record['conversion_scale_checks']=conversion_checks
        record['conversion_method']=self.lambda_conversion
        record['policy']='One envelope of declared perturbative scenarios; isolated stage shifts are diagnostics, not independent errors.'
        if self.alpha_blinding is not None:
            record['alpha_blinding']=dict(lambda_blind_id=self.alpha_blinding[0],
                alpha_blind_id=self.alpha_blinding[1],
                convention='alpha_s from the true Lambda plus one secret additive offset; shifts are physical')
        return record


def run_full_strong_coupling(normalization, scale, *, loops=5,
                             bottom_scale_ratio=1., bottom_mass_gev=None,
                             z_mass_gev=91.1876, z_width_gev=2.4952,
                             components=(), additional_systematics=(),
                             continuum_partition=None, physical_sources=None,
                             perturbative_uncertainty=True, verbosity=1,
                             lambda_conversion='canonical', lambda_reference_gev=None,
                             include_lambda_representation=True, alpha_blind=None):
    """Run the toolkit's covariance/budget orchestration with RunDec numerics.

    ``alpha_blind``: an opened AdditiveAlphaBlind (betafn.blinding
    .open_shared_alpha_blind).  When given, alpha_s receives its own additive
    blind and is computed from the true Lambda in a protected route; the
    shared Lambda blind of ``normalization`` must also be open in this process.

    Source components are optional, but if supplied they must partition the
    complete 5x5 joint input covariance.  No statistics/model split is guessed.
    """
    started = perf_counter()
    timings = {}
    physical_partition = None
    if normalization.functions is not scale.continuum:
        raise ValueError('Lambda and chiral scale must use the SAME live continuum object')
    # Preflight enforces the exact t0 reference and normalization convention.
    inputs = _ReusableStrongCouplingInputs.from_results(
        normalization, scale.central, bottom_mass_gev=bottom_mass_gev,
        z_mass_gev=z_mass_gev, z_width_gev=z_width_gev,
        provenance=('Same live continuum for Lambda and chiral t0; original GVar ancestry retained.',),
    )
    if continuum_partition is not None:
        if components:
            raise ValueError('Use automatic audited source components OR explicit components, not both')
        from .statistical_budget import joint_input_source_components
        if verbosity:
            print('[alpha_s] Checking and contracting the complete source covariance', flush=True)
        source_started = perf_counter()
        components, physical_partition = joint_input_source_components(
            normalization, scale, continuum_partition, inputs,
            physical_sources=physical_sources)
        timings['source_accounting_seconds'] = perf_counter()-source_started
        if verbosity:
            print(f'[alpha_s] Source covariance complete ({timings["source_accounting_seconds"]:.2f} s)', flush=True)
    alpha_blinding = None
    if alpha_blind is not None:
        from .blinding import registered_blind
        lambda_id = normalization.value('MSbar').blind_id
        registered_blind(lambda_id)  # fails closed unless the shared Lambda blind is open
        if registered_blind(alpha_blind.identity) is not alpha_blind:
            raise ValueError('Open the alpha_s blind with open_shared_alpha_blind')
        alpha_blinding = (lambda_id, alpha_blind.identity)
    calculation = RunDecStrongCouplingCalculation(
        loops=loops, bottom_scale_ratio=bottom_scale_ratio,
        lambda_conversion=lambda_conversion,lambda_reference_gev=lambda_reference_gev,
        include_lambda_representation=include_lambda_representation,
        alpha_blinding=alpha_blinding)
    configuration = StrongCouplingAnalysis(calculation,
        perturbative_uncertainty=perturbative_uncertainty, verbosity=verbosity)
    running_started = perf_counter()
    prediction = calculation.run(inputs)
    central = float(gv.mean(prediction.alpha_s_mz.value))
    shifts = []
    for xi, varied in scale.scale_variations:
        changed = replace(inputs, radius=SmearingRadius(
            float(gv.mean(varied.smearing_radius_fm)), inputs.radius.definition))
        shifts.append((xi, float(gv.mean(calculation.run(changed).alpha_s_mz.value)) - central))
    estimates = tuple(additional_systematics)
    if shifts:
        estimates += (SystematicEstimate('SFTX scale variation',
            max(abs(shift) for _, shift in shifts),
            'Maximum central RunDec alpha_s shift at declared SFTX scales; counted once.'),)
    timings['running_and_scale_scenarios_seconds'] = perf_counter()-running_started
    budget_started = perf_counter()
    budget = prediction.error_budget(
        components=tuple(components), additional_systematics=estimates,
        perturbative_checks=perturbative_uncertainty)
    timings['budget_and_perturbative_checks_seconds'] = perf_counter()-budget_started
    if components:
        import json
        from ._analysis_engine.strong_coupling.budget import StrongCouplingErrorBudget
        record=budget.to_record()
        record['source_covariances']=[dict(name=c.name,category=c.category,covariance=c.covariance)
                                      for c in components]
        if continuum_partition is not None:
            record['statistical_partition']='Complete conditional mixture covariance; physical calibration external; fixed weights'
            limitations = list(physical_partition.limitations)
            if any(dict(g.attributes).get('history status','not-assessed')!='verified-layout-and-declared-cut'
                   for g in continuum_partition.groups if g.kind=='ensemble'):
                limitations.append('Some massless histories lack audited configuration identity/cut evidence.')
            if any(dict(g.attributes).get('autocorrelation status','not-assessed')!='bandwidth-stable'
                   for g in continuum_partition.groups if g.kind=='ensemble'):
                limitations.append('Some massless ensemble autocorrelation/bandwidth diagnostics remain unresolved or not assessed.')
            record['source_partition_limitations']=limitations
            record['physical_input_limitations']=list(physical_partition.limitations)
        record['execution_timings_seconds'] = dict(timings, total_seconds=perf_counter()-started)
        budget=StrongCouplingErrorBudget(json.dumps(record,allow_nan=False))
    return StrongCouplingAnalysisResult(configuration, prediction, budget, tuple(shifts))


def require_current_strong_result(result, normalization, scale, *, loops=None,
                                 bottom_scale_ratio=None,lambda_conversion=None,
                                 lambda_reference_gev=...,include_lambda_representation=None,
                                 alpha_blind=...):
    """Reject stale downstream displays using sparse live-source identities.

    No fit, integration, primary covariance factorization or running is repeated.
    Comparing means alone would miss a changed source correlation or uncertainty.
    """
    from ._analysis_engine.strong_coupling.graph import _sparse
    if normalization.functions is not scale.continuum:
        raise ValueError('The current Lambda and scale no longer share one continuum')
    inputs=result.prediction.inputs
    if inputs.normalization.blind_id != normalization.value('MSbar').blind_id:
        raise ValueError('The final alpha result uses an earlier blind; rerun the final RunDec cell')
    for label, old, current in (
            ('Lambda',inputs.normalization.value,normalization.value('MSbar').value),
            ('physical scale',inputs.radius.fm,scale.smearing_radius_fm)):
        if isinstance(old,gv.GVar) and isinstance(current,gv.GVar) and old.cov is not current.cov:
            raise ValueError(f'Stale {label} source space; rerun the final RunDec cell')
        _,a=_sparse(old);_,b=_sparse(current);_,delta=_sparse(old-current)
        threshold=1e-12*max(np.max(np.abs(a),initial=0.),np.max(np.abs(b),initial=0.),1e-300)
        if (not np.isclose(gv.mean(old),gv.mean(current),rtol=1e-12,atol=1e-14)
                or np.max(np.abs(delta),initial=0.)>threshold):
            raise ValueError(f'Stale {label} response; rerun the final RunDec cell')
    calculation=result.prediction.configuration
    # Autoreload can give an old instance new CLASS defaults without rerunning
    # its calculation. Require controls recorded by the new constructor so an
    # old asymptotic result cannot silently acquire a canonical label.
    required={'lambda_conversion','lambda_reference_gev','include_lambda_representation'}
    if not required.issubset(vars(calculation)):
        raise ValueError('Stale running implementation; rerun the final RunDec cell')
    if ((loops is not None and calculation.loops != loops)
            or (bottom_scale_ratio is not None and calculation.bottom_scale_ratio != bottom_scale_ratio)
            or (lambda_conversion is not None and calculation.lambda_conversion!=lambda_conversion)
            or (include_lambda_representation is not None and calculation.include_lambda_representation!=include_lambda_representation)
            or (lambda_reference_gev is not Ellipsis and calculation.lambda_reference_gev!=lambda_reference_gev)):
        raise ValueError('Running/matching settings changed; rerun the final RunDec cell')
    if alpha_blind is not Ellipsis:
        expected = None if alpha_blind is None else alpha_blind.identity
        current = None if getattr(calculation, 'alpha_blinding', None) is None else calculation.alpha_blinding[1]
        if expected != current:
            raise ValueError('alpha_s blinding changed; rerun the final RunDec cell')
