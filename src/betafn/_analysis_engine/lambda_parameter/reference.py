"""Blinded w0 Lambda predictions with explicit reference normalization.

At t=w0², mu=1/(sqrt(8)*w0). Thus Lambda/mu=sqrt(8)*w0*Lambda.
The conventional w0*Lambda is smaller by sqrt(8). The scale ratio and the
original Lambda integral must share the SAME continuum uncertainty sources.
No unblinded Lambda normalization or blinding factor is constructed here.
"""
from __future__ import annotations
from dataclasses import dataclass,field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING
import json
import math
import gvar as gv
import numpy as np
from ..stages.continuum_scales import ContinuumReferenceScaleResult
from ..fitting.source_covariance import source_covariance
from .beta import LambdaError
from .blinding import BlindedValue
from .schemes import LambdaScheme
if TYPE_CHECKING:
    from .api import LambdaResult


class W0Normalization(str,Enum):
    SmearingRadius = 'sqrt(8)*w0'
    W0 = 'w0'


@dataclass(frozen=True,repr=False)
class W0LambdaResult:
    reference: LambdaResult = field(repr=False)
    scales: ContinuumReferenceScaleResult

    def __post_init__(self) -> None:
        if (not isinstance(self.scales,ContinuumReferenceScaleResult)
                or self.scales.source is not self.reference.beta.infrared):
            raise LambdaError('w0 and Lambda must use the SAME full-region curve object and its GVar ancestry')
        if not np.isclose(self.scales.t0_coupling,self.reference.reference_coupling,rtol=1e-13,atol=0):
            raise LambdaError('w0 ratio and Lambda use different t0 reference definitions')
        # The ratio integrates the IR curve between t0 and w0. That segment
        # must lie beyond the weak/full blend used by the base Lambda input.
        lower=min(self.scales.t0_coupling,float(gv.mean(self.scales.w0_coupling)))
        if lower<self.reference.configuration.beta.transition[1]:
            raise LambdaError('w0-to-t0 running must lie wholly in the full-region part of the Lambda combination')

    def value(self,scheme: LambdaScheme = LambdaScheme.GradientFlow,*,
              normalization: W0Normalization = W0Normalization.SmearingRadius) -> BlindedValue:
        normalization=W0Normalization(normalization)
        original=self.reference.value(scheme)
        factor=self.scales.w0_over_sqrt_t0
        if normalization is W0Normalization.W0:factor=factor/math.sqrt(8.)
        return BlindedValue(original.value*factor,original.scheme,original.blind_id,normalization.value)

    @property
    def fractional_error(self) -> float:
        value=self.value().value
        return float(gv.sdev(value)/abs(gv.mean(value)))

    def __repr__(self) -> str:
        return f'W0LambdaResult({self.value()!r})'

    def report(self,*,normalization: W0Normalization = W0Normalization.SmearingRadius) -> str:
        normalization=W0Normalization(normalization)
        lines=['Lambda at w0 (BLINDED normalizations)',
            'At t=w0²: mu=1/(sqrt(8)*w0), so Lambda/mu=sqrt(8)*w0*Lambda.',
            'w0*Lambda and sqrt(8)*w0*Lambda are distinct, explicitly labeled quantities.',
            f'blind ID={self.reference.gradient_flow.blind_id}; same factor as the t0 result in all schemes',
            f'g²(w0²)={self.scales.w0_coupling}; w0/sqrt(t0)={self.scales.w0_over_sqrt_t0}']
        for scheme in LambdaScheme:
            lines.append(f'BLINDED {normalization.value}*Lambda_{scheme.value} = '
                         f'{self.value(scheme,normalization=normalization).value}')
        lines.extend((f'relative propagated uncertainty = {100*self.fractional_error:.4g}%',
            'The w0 crossing, running ratio and Lambda integral retain their shared covariance.',
            f'pole-free domain={self.scales.source.pole_free_domain}; '
            f'upper room={self.scales.upper_margin_sd:.4g} propagated SD',
            'Definition: https://doi.org/10.1007/JHEP09(2012)010, Sec. 2.',
            'Lambda convention: https://doi.org/10.1103/PhysRevD.108.014502, Eq. (2).',
            'Same-flavor matching: https://doi.org/10.1007/JHEP08(2010)071.',
            'Uncertainty remains conditional on the supplied rational continuation.'))
        return '\n'.join(lines)

    def save(self,path: str | Path,*,normalization: W0Normalization = W0Normalization.SmearingRadius) -> None:
        """Export only blinded Lambda values, with normalization labels and covariance."""
        normalization=W0Normalization(normalization)
        labels=['g2_at_w0_squared','w0_over_sqrt_t0']
        values=[self.scales.w0_coupling,self.scales.w0_over_sqrt_t0]
        predictions=[]
        for scheme in LambdaScheme:
            value=self.value(scheme,normalization=normalization)
            labels.append(f'BLINDED {normalization.value}*Lambda_{scheme.value}')
            values.append(value.value)
            predictions.append(dict(normalization=normalization.value,scheme=scheme.value,
                blinded=True,mean=float(gv.mean(value.value)),sd=float(gv.sdev(value.value))))
        record=dict(schema='betafn._analysis_engine.blinded-w0-lambda',version=1,
            blind_id=self.reference.gradient_flow.blind_id,
            scale_convention='t=w0²; mu=1/(sqrt(8)*w0); Lambda/mu=sqrt(8)*w0*Lambda',
            normalization=normalization.value,predictions=predictions,
            joint_labels=labels,joint_mean=np.asarray(gv.mean(values)).tolist(),
            joint_covariance=source_covariance(values).tolist(),report=self.report(normalization=normalization))
        destination=Path(path)
        if destination.suffix!='.json':raise LambdaError('blinded w0 export must end in .json')
        destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        temporary.replace(destination)
