"""Toolkit live-input and error-budget semantics with RunDec evolution.

This stage accepts only the toolkit's live Lambda and all-four-massless chiral
scale results.  It deliberately cannot turn the physical-mass proxy into a
chiral result.  The blind is inherited from Lambda and never applied to alpha.
"""
from dataclasses import dataclass, replace
import numpy as np
import gvar as gv

from betafn._analysis_engine.strong_coupling import (
    BlindedPrediction, StrongCouplingAnalysis, StrongCouplingCalculation,
    StrongCouplingResult, SmearingRadius, SystematicEstimate,
)
from betafn._analysis_engine.strong_coupling.analysis import StrongCouplingAnalysisResult

_NAMES = (
    'lambda4_gev', 'lambda5_coupling_gev', 'lambda5_direct_gev',
    'alpha4_at_threshold', 'alpha5_at_threshold', 'alpha_s_mz',
    'alpha_s_mz_direct', 'alpha_s_complex_pole',
    'alpha_s_complex_pole_direct',
)


class RunDecStrongCouplingResult(StrongCouplingResult):
    """Retain toolkit's result/budget API; label the numerical backend truthfully."""

    def to_record(self):
        import rundec
        record = super().to_record()
        record['backend'] = dict(rundec=getattr(rundec, '__version__', 'installed'),
                                 gvar=gv.__version__, numpy=np.__version__)
        record['lambda_route'] = ('RunDec DecLambdaUp finite-order direct route; '
                                  'coupling route uses AlphasLam, DecAsUpSI, AlphasExact')
        return record


@dataclass(frozen=True)
class RunDecStrongCouplingCalculation(StrongCouplingCalculation):
    """Five-loop running/four-loop matching by default, with toolkit budgets."""

    def run(self, inputs):
        import rundec
        from betafn._analysis_engine.strong_coupling import StrongCouplingInputs

        if not isinstance(inputs, StrongCouplingInputs):
            raise TypeError('Use live, jointly correlated StrongCouplingInputs')
        raw = np.asarray(inputs.values, dtype=object)
        means = np.asarray(gv.mean(raw), dtype=float)
        if means.shape != (5,) or not np.isfinite(means).all() or np.any(means <= 0):
            raise ValueError('Invalid blinded normalization, radius, mb, MZ or width')

        def evaluate(values):
            norm, radius, mb, mz, width = map(float, values)
            lam4 = .1973269804 * norm / radius  # hbar*c [GeV fm]
            mu = self.bottom_scale_ratio * mb
            if min(mu, mz) / lam4 <= 1.5:
                raise ValueError('RunDec input outside the perturbative domain')
            rd = rundec.CRunDec()
            a4 = rd.AlphasLam(lam4, mu, 4, self.loops)
            a5 = rd.DecAsUpSI(a4, mb, mu, 4, self.loops)
            lam5_direct = rd.DecLambdaUp(lam4, mb, 4, self.loops)
            # The coupling-route Lambda5 is used only as a crosscheck.  It is
            # obtained by numerically inverting AlphasLam at the same order.
            from scipy.optimize import brentq
            lam5_coupling = brentq(
                lambda value: rd.AlphasLam(value, mu, 5, self.loops) - a5,
                max(1e-8, lam4 * .01), min(mu / 1.51, max(lam4 * 20, lam5_direct * 5)),
                xtol=1e-13, rtol=1e-12)
            pole = mz / np.sqrt(1 + (width / mz)**2)
            values_out = np.array((
                lam4, lam5_coupling, lam5_direct, a4, a5,
                rd.AlphasExact(a5, mu, mz, 5, self.loops),
                rd.AlphasLam(lam5_direct, mz, 5, self.loops),
                rd.AlphasExact(a5, mu, pole, 5, self.loops),
                rd.AlphasLam(lam5_direct, pole, 5, self.loops),
            ), dtype=float)
            if not np.isfinite(values_out).all() or np.any(values_out <= 0) or not 0 < a4 < .8:
                raise ValueError('RunDec returned an invalid coupling or Lambda')
            return values_out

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
        predictions = tuple(BlindedPrediction(value, name,
            'GeV' if name.startswith('lambda') else '', inputs.normalization.blind_id)
            for name, value in zip(_NAMES, propagated))
        return RunDecStrongCouplingResult(self, inputs, predictions)

    def sensitivities(self, inputs):
        """Separate the order sensitivity of each stage on the same blinded inputs."""
        import rundec
        from betafn._analysis_engine.theory.msbar import MSbarRunning, StrongCouplingError

        record = super().sensitivities(inputs)
        norm, radius, mb, mz, _ = map(float, gv.mean(inputs.values))
        lam4 = .1973269804 * norm / radius
        mu = self.bottom_scale_ratio * mb
        rd = rundec.CRunDec()
        order = self.loops
        a4 = rd.AlphasLam(lam4, mu, 4, order)

        def endpoint(alpha4, matching_order, running_order):
            alpha5 = rd.DecAsUpSI(alpha4, mb, mu, 4, matching_order)
            return rd.AlphasExact(alpha5, mu, mz, 5, running_order)

        central = endpoint(a4, order, order)
        if order > 1:
            lower = order - 1
            record['one_step_order_shifts'] = {
                'four-flavor Lambda conversion': endpoint(rd.AlphasLam(lam4, mu, 4, lower), order, order)-central,
                'bottom matching': endpoint(a4, lower, order)-central,
                'five-flavor running': endpoint(a4, order, lower)-central,
            }
        try:
            implicit = MSbarRunning(4, order, rtol=self.rtol).alpha_from_lambda(lam4, mu)
        except StrongCouplingError as error:
            record['implicit_lambda_conversion_unavailable'] = str(error)
        else:
            record['implicit_lambda_conversion_shift'] = endpoint(float(implicit), order, order)-central
        alpha5 = rd.DecAsUpSI(a4, mb, mu, 4, order)
        record['running_roundtrip_difference'] = rd.AlphasExact(central, mz, mu, 5, order)-alpha5
        return record


def run_full_strong_coupling(normalization, scale, *, loops=5,
                             bottom_scale_ratio=1., bottom_mass_gev=None,
                             z_mass_gev=91.1876, z_width_gev=2.4952,
                             components=(), additional_systematics=(),
                             continuum_partition=None, physical_sources=None,
                             perturbative_uncertainty=True, verbosity=1):
    """Run the toolkit's covariance/budget orchestration with RunDec numerics.

    Source components are optional, but if supplied they must partition the
    complete 5x5 joint input covariance.  No statistics/model split is guessed.
    """
    from betafn._analysis_engine.strong_coupling import StrongCouplingInputs
    if normalization.functions is not scale.continuum:
        raise ValueError('Lambda and chiral scale must use the SAME live continuum object')
    # Preflight enforces the exact t0 reference and normalization convention.
    inputs = StrongCouplingInputs.from_results(
        normalization, scale.central, bottom_mass_gev=bottom_mass_gev,
        z_mass_gev=z_mass_gev, z_width_gev=z_width_gev,
        provenance=('Same live continuum for Lambda and chiral t0; original GVar ancestry retained.',),
    )
    if continuum_partition is not None:
        if components:
            raise ValueError('Use automatic audited source components OR explicit components, not both')
        from .statistical_budget import joint_input_source_components
        components, _ = joint_input_source_components(
            normalization, scale, continuum_partition, inputs,
            physical_sources=physical_sources)
    calculation = RunDecStrongCouplingCalculation(
        loops=loops, bottom_scale_ratio=bottom_scale_ratio)
    configuration = StrongCouplingAnalysis(calculation,
        perturbative_uncertainty=perturbative_uncertainty, verbosity=verbosity)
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
    budget = prediction.error_budget(
        components=tuple(components), additional_systematics=estimates,
        perturbative_checks=perturbative_uncertainty)
    if components:
        import json
        from ._analysis_engine.strong_coupling.budget import StrongCouplingErrorBudget
        record=budget.to_record()
        record['source_covariances']=[dict(name=c.name,category=c.category,covariance=c.covariance)
                                      for c in components]
        if continuum_partition is not None:
            record['statistical_partition']='Complete conditional mixture covariance; physical calibration external; fixed weights'
        budget=StrongCouplingErrorBudget(json.dumps(record,allow_nan=False))
    return StrongCouplingAnalysisResult(configuration, prediction, budget, tuple(shifts))
