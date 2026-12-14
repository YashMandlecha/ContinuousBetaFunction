"""Pole-free rational coefficients of powers of a²/t in a joint fit.

Positive Bernstein denominator coefficients guarantee positivity on the fitted
scaled-coupling interval [0,1]. See Chok and Vasil, SIAM J. Sci. Comput. 47 (2025),
DOI 10.1137/24M1632139, arXiv:2310.12053, Eq. (52), for the basis conversion
and positive-denominator rational approximations. Applying this representation
to cutoff coefficients is a toolkit ansatz, not a perturbative prediction.
No continuum weak- or strong-coupling constraint is imposed on these terms.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import comb
import gvar as gv
import numpy as np


@dataclass(frozen=True)
class CutoffRational:
    """Sum (reference_time/t)^j P_j(z)/Q_j(z), z=g²/scale.

    Each positive time power and each observable has independent numerator and
    denominator coefficients. Numerators include an unconstrained constant.
    Q_j has Bernstein coefficients (1, exp(b_1), ..., exp(b_D)). This removes
    the normalization degeneracy and guarantees no poles for 0 <= z <= 1.
    """
    numerator_degree: int = 2
    denominator_degree: int = 1
    time_powers: tuple[int, ...] = (1,)
    reference_time: float = 4.

    def __post_init__(self) -> None:
        for name, minimum in (('numerator_degree', 0), ('denominator_degree', 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        powers = tuple(self.time_powers)
        if (not powers or any(isinstance(j, bool) or not isinstance(j, int) or j < 1 for j in powers)
                or tuple(sorted(set(powers))) != powers):
            raise ValueError('time_powers must be increasing distinct positive integers')
        if not np.isfinite(self.reference_time) or self.reference_time <= 0:
            raise ValueError('reference_time must be positive and finite')
        object.__setattr__(self, 'time_powers', powers)

    @property
    def block_size(self) -> int:
        return self.numerator_degree + 1 + self.denominator_degree

    @property
    def parameter_count(self) -> int:
        return self.block_size * len(self.time_powers)

    @property
    def linear_indices(self) -> tuple[int, ...]:
        return tuple(block*self.block_size+i for block in range(len(self.time_powers))
                     for i in range(self.numerator_degree+1))

    @property
    def bounded_indices(self) -> tuple[int, ...]:
        return tuple(block*self.block_size+i for block in range(len(self.time_powers))
                     for i in range(self.numerator_degree+1, self.block_size))

    def evaluate(self, z: np.ndarray, scaled_inverse_time: np.ndarray,
                 parameters: np.ndarray) -> np.ndarray:
        if len(parameters) != self.parameter_count:
            raise ValueError('rational cutoff parameter count mismatch')
        if np.any(np.asarray(gv.mean(z)) < 0) or np.any(np.asarray(gv.mean(z)) > 1):
            raise ValueError('rational cutoff prediction outside pole-free interval 0 <= g² <= scale')
        result = np.zeros(np.broadcast_shapes(np.shape(z), np.shape(scaled_inverse_time)))
        for block, power in enumerate(self.time_powers):
            p = parameters[block*self.block_size:(block+1)*self.block_size]
            numerator = sum(c*z**i for i, c in enumerate(p[:self.numerator_degree+1]))
            b = [1., *[gv.exp(c) for c in p[self.numerator_degree+1:]]]
            denominator = sum(c*comb(self.denominator_degree, i)*z**i*(1-z)**(self.denominator_degree-i)
                              for i, c in enumerate(b))
            result = result + scaled_inverse_time**power*numerator/denominator
        return np.asarray(result)

    def gradient(self, z: np.ndarray, scaled_inverse_time: np.ndarray,
                 parameters: np.ndarray) -> np.ndarray:
        local = gv.gvar_factory()(parameters, np.ones(len(parameters)))
        values = self.evaluate(z, scaled_inverse_time, local)
        return np.asarray(gv.deriv(values.ravel(), local), dtype=float)
