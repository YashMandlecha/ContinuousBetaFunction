"""Compose live scale and blinded Lambda results, including declared errors.

Running and bottom matching use the authorities in theory/msbar.py. A scale
envelope is the largest central shift among predeclared SFTX scales, counted
once. It is a working systematic estimate, not an extra posterior sample.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import json

import gvar as gv

from ..chiral_scale import ChiralScaleAnalysisResult
from ..execution.progress import Progress, validate_verbosity
from ..lambda_parameter import LambdaResult
from .api import (BlindedPrediction, SmearingRadius, StrongCouplingCalculation,
                  StrongCouplingError, StrongCouplingInputs, StrongCouplingResult)
from .budget import InputCovarianceComponent, StrongCouplingErrorBudget, SystematicEstimate


@dataclass(frozen=True)
class StrongCouplingAnalysis:
    """Calculate blinded alpha_s from upstream results without marginal reloads."""

    running: StrongCouplingCalculation = field(default_factory=StrongCouplingCalculation)
    perturbative_uncertainty: bool = True
    verbosity: int = 0

    def __post_init__(self) -> None:
        validate_verbosity(self.verbosity)
        if not isinstance(self.running, StrongCouplingCalculation):
            raise StrongCouplingError('pass a StrongCouplingCalculation for running and matching')

    def run(
        self, normalization: LambdaResult, scale: ChiralScaleAnalysisResult, *,
        components: tuple[InputCovarianceComponent, ...] = (),
        additional_systematics: tuple[SystematicEstimate, ...] = (),
    ) -> StrongCouplingAnalysisResult:
        if not isinstance(normalization, LambdaResult) or not isinstance(scale, ChiralScaleAnalysisResult):
            raise StrongCouplingError('pass live Lambda and chiral-scale analysis results')
        if normalization.functions is not scale.continuum:
            raise StrongCouplingError(
                'scale and Lambda must descend from the same continuum object; '
                'load or construct the joint continuum once and pass it to both stages')
        progress = Progress(self.verbosity, 'Alpha_s')
        progress.message('propagating the joint scale/Lambda covariance')
        inputs = StrongCouplingInputs.from_results(
            normalization, scale.central,
            provenance=(*scale.continuum.provenance,
                        'Scale and Lambda use one live regional continuum; shared covariance retained.'),
        )
        prediction = self.running.run(inputs)
        center = float(gv.mean(prediction.alpha_s_mz.value))
        shifts: list[tuple[float, float]] = []
        for xi, varied in scale.scale_variations:
            # Separate theory scenarios contribute only their central shift.
            # Their statistical errors are already represented by the central run.
            changed = replace(inputs, radius=SmearingRadius(
                float(gv.mean(varied.smearing_radius_fm)), varied.smearing_radius_definition))
            shift = float(gv.mean(self.running.run(changed).alpha_s_mz.value)) - center
            shifts.append((xi, shift))
        estimates = tuple(additional_systematics)
        if shifts:
            estimates += (SystematicEstimate(
                'SFTX scale variation', max(abs(shift) for _, shift in shifts),
                'Maximum central alpha_s shift at predeclared SFTX scales; '
                'same candidate registry and fixed likelihood metric; counted once.'),)
        progress.message('assembling propagated errors and declared systematic estimates')
        budget = prediction.error_budget(components=components, additional_systematics=estimates,
                                         perturbative_checks=self.perturbative_uncertainty)
        return StrongCouplingAnalysisResult(self, prediction, budget, tuple(shifts))


@dataclass(frozen=True, repr=False)
class StrongCouplingAnalysisResult:
    configuration: StrongCouplingAnalysis
    prediction: StrongCouplingResult
    budget: StrongCouplingErrorBudget
    scale_shifts: tuple[tuple[float, float], ...]

    @property
    def alpha_s_mz(self) -> BlindedPrediction:
        """Live prediction with input covariance; systematic estimates are in budget."""
        return self.prediction.alpha_s_mz

    def report(self) -> str:
        r = self.budget.to_record()
        # Format the working total as a number, without pretending an envelope
        # is an ancestor-preserving Gaussian result for subsequent propagation.
        estimate = gv.gvar(r['mean'], r['working_combined_sd'])
        lines = [f'BLINDED alpha_MSbar^(5)(MZ) = {estimate}',
                 f'Propagated input SD: {r["input_sd"]:.6g}']
        lines.extend(f'{s["name"]}: {s["magnitude"]:.6g}' for s in r['systematic_estimates'])
        lines.append('Quoted SD combines propagated inputs and declared systematic estimates in quadrature.')
        return '\n'.join(lines)

    def __repr__(self) -> str:
        return self.report()

    def save(self, directory: str | Path) -> None:
        """Save blinded predictions, the joint input covariance, and error budget."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.prediction.inputs.save(directory / 'joint-inputs-blinded.json')
        self.prediction.save(directory / 'alpha-s-blinded.json')
        self.budget.save(directory / 'error-budget-blinded.json')
        (directory / 'scale-shifts-blinded.json').write_text(json.dumps(
            dict(blinded=True, blind_id=self.prediction.inputs.normalization.blind_id,
                 shifts=[dict(xi=xi, alpha_s_shift=shift) for xi, shift in self.scale_shifts]),
            indent=2, allow_nan=False) + '\n')
