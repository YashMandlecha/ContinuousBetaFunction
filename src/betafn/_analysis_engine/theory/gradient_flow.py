"""Exact same-flavor Lambda conversion from the one-loop coupling matching.

Luscher, JHEP 08 (2010) 071, DOI 10.1007/JHEP08(2010)071,
Eqs. (2.32)-(2.35): u_GF=u_MS+c1*u_MS^2+..., mu=1/sqrt(8t).
Thus Lambda_MS/Lambda_GF=exp[-c1/(2*b0)] for beta=-t du/dt.
Massless fundamental fermions, infinite volume, SU(Nc); no threshold matching.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math
import numpy as np
from .perturbative import PerturbativeBetaFunction


class LambdaScheme(str, Enum):
    GradientFlow = 'GF'
    MSbar = 'MSbar'


@dataclass(frozen=True)
class LambdaMatching:
    nf: int
    nc: int = 3

    def __post_init__(self) -> None:
        if PerturbativeBetaFunction(self.nf, self.nc).coefficients[0] <= 0:
            raise ValueError('Lambda normalization requires an asymptotically free theory')

    @property
    def coupling_coefficient(self) -> float:
        return float((self.nc * (11*np.euler_gamma/3 + 52/9 - 3*np.log(3))
                      - self.nf * (2*np.euler_gamma/3 + 4/9 - 4*np.log(2)/3)) / (16*np.pi**2))

    @property
    def msbar_over_gf(self) -> float:
        b0 = PerturbativeBetaFunction(self.nf, self.nc).coefficients[0]
        return math.exp(-self.coupling_coefficient/(2*b0))

    def factor(self, source: LambdaScheme, target: LambdaScheme) -> float:
        source, target = LambdaScheme(source), LambdaScheme(target)
        return 1. if source == target else (self.msbar_over_gf if target is LambdaScheme.MSbar
                                           else 1/self.msbar_over_gf)
