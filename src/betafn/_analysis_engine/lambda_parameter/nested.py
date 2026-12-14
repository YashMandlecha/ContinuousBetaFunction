"""Nested-fit Lambda shifts for the weak-coupling scaling test (FLAG Sec. 9.2.1).

Each reduced fit drops the weakest bare couplings and uses the same declared
priors. Within one process the reference and reduced Lambdas share the
infinite-volume source GVars, so their ratio (blind-invariant) carries the
exact linearized data correlation. The prior (Bayes-risk) and between-model
coordinates are independent GVars per curve; for nested fits with common
priors they are strongly correlated in truth, so the total ratio error is a
conservative bound. The data-propagated error is the sampling variance of the
shift at fixed priors and is the significance denominator.

Sources. FLAG Review 2024, arXiv:2411.04268, Sec. 9.2.1 (scaling test for Λ). Data-propagated
shift error: partial standard deviation over the shared sources (Lepage's gvar,
https://github.com/gplepage/gvar).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import gvar as gv
import numpy as np

from .api import LambdaResult
from .beta import LambdaError


@dataclass(frozen=True)
class NestedLambdaShift:
    region: str
    alpha_eff: float
    # Lambda_reduced/Lambda_reference; the multiplicative blind cancels.
    ratio: gv.GVar
    data_sd: float
    reference_relative_sd: float

    @property
    def significance(self) -> float:
        """(ratio-1)/data-propagated sd: shift relative to its sampling noise at fixed priors."""
        return (float(gv.mean(self.ratio))-1)/self.data_sd if self.data_sd > 0 else float('inf')

    @property
    def conservative_significance(self) -> float:
        """(ratio-1)/total sd, treating both fits' prior/model coordinates as independent."""
        return (float(gv.mean(self.ratio))-1)/float(gv.sdev(self.ratio))

    @property
    def shift_in_reference_sigma(self) -> float:
        return (float(gv.mean(self.ratio))-1)/self.reference_relative_sd


@dataclass(frozen=True)
class ScalingTestResult:
    reference_region: str
    reference_alpha_eff: float
    shifts: tuple[NestedLambdaShift, ...]

    def report(self) -> str:
        lines = ['Weak-coupling scaling test: nested fits, Lambda ratios (blind-invariant)',
                 f'reference {self.reference_region}: alpha_eff={self.reference_alpha_eff:.4f}',
                 'significance = (ratio-1)/data sd (shared sources, fixed priors); conservative uses the '
                 'total sd with independent prior/model coordinates.']
        for s in self.shifts:
            growth = (s.alpha_eff/self.reference_alpha_eff)**2
            lines.append(f'  {s.region}: alpha_eff={s.alpha_eff:.4f} (alpha^2 x{growth:.2f}); ratio={s.ratio}; '
                         f'data sd={s.data_sd:.4g}; significance={s.significance:+.2f}; '
                         f'conservative={s.conservative_significance:+.2f}; '
                         f'shift/sigma_ref={s.shift_in_reference_sigma:+.2f}')
        return '\n'.join(lines)


def _alpha_eff(result: LambdaResult) -> float:
    """Smallest measured coupling of the UV curve, g^2_min/(4 pi)."""
    return float(result.beta.ultraviolet.measured_domain[0])/(4*np.pi)


def scaling_test(reference: LambdaResult, reduced: Mapping[str, LambdaResult],
                 sources: Iterable[gv.GVar]) -> ScalingTestResult:
    """Compare nested-fit Lambdas against a reference from the SAME continuum archive.

    ``sources`` are the shared infinite-volume GVars (e.g. every member's
    ``sources`` in the JointAverageResult). Keys of ``reduced`` name each
    reduced fit (normally its UV region).
    """
    sources = tuple({id(v): v for v in sources}.values())
    if not sources:
        raise LambdaError('pass the shared source GVars of the joint fit')
    ref = reference.gradient_flow
    shifts = []
    for region, result in reduced.items():
        if result.functions is not reference.functions:
            raise LambdaError('nested Lambdas must come from one live continuum archive')
        value = result.gradient_flow
        if (value.blind_id, value.scheme, value.normalization) != (ref.blind_id, ref.scheme, ref.normalization):
            raise LambdaError('nested Lambdas must share blind, scheme and normalization')
        ratio = value.value/ref.value
        shifts.append(NestedLambdaShift(region, _alpha_eff(result), ratio,
                                        float(ratio.partialsdev(*sources)),
                                        float(gv.sdev(ref.value)/abs(gv.mean(ref.value)))))
    return ScalingTestResult(reference.beta.ultraviolet.key[0], _alpha_eff(reference), tuple(shifts))
