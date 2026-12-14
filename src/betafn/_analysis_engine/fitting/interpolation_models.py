"""Interpolation families in x=g², including exact perturbative matching.

Additive/multiplicative families: user-supplied 2p1p1hisqrhmcingrid.pdf,
slide 3; source digest recorded in docs/intermediate-interpolation.md.
Constant-offset diagnostic: the additive cutoff term discussed on slide 4,
fitted independently at each time here, without a continuum-limit constraint.
Rational GF family: Hasenfratz, Peterson, van Sickle, and Witzel,
https://doi.org/10.1103/PhysRevD.108.014502, Eq. (7).
Positive Bernstein denominators: Chok and Vasil,
https://doi.org/10.1137/24M1632139; arXiv:2310.12053v2, Sec. 3,
Eqs. (27)-(31), (41), and (52). We use that positivity principle, not
their optimization algorithm. b0=1, exponential coordinates, exact matching,
signed asymptotes, and the padded certification interval are toolkit choices.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import comb
from typing import TypeAlias

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from .polynomial import PolynomialModel
from .gaussian_process import GaussianProcessRemainder
from .compactified import CompactifiedPolynomialModel
from .anchored import AnchoredPolynomialModel
from .one_sided import OneSidedModel


def _integer(value: int, name: str, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigurationError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class AdditivePerturbativeModel:
    """β_l(x) + x**(l+1) sum(c_i*x**i, i=1..terms); slide 3."""
    loops: int = 3
    terms: int = 2

    def __post_init__(self) -> None:
        _integer(self.loops, "loops", 1)
        if self.loops > 3:
            raise ConfigurationError("loops must be 1, 2, or 3")
        _integer(self.terms, "terms", 1)

    @property
    def parameter_count(self) -> int:
        return self.terms


@dataclass(frozen=True)
class MultiplicativePerturbativeModel:
    """β_l(x) [1 + x**(l-1) sum(c_i*x**i, i=1..terms)]; slide 3."""
    loops: int = 3
    terms: int = 2

    def __post_init__(self) -> None:
        AdditivePerturbativeModel(self.loops, self.terms)

    @property
    def parameter_count(self) -> int:
        return self.terms


@dataclass(frozen=True)
class RationalModel:
    """x**weak_power P_N(x)/Q_D(x), D=weak_power+N-strong_power.

    Powers refer to x=g²: (2,1) means g⁴ at weak and g² at strong coupling.
    Positive Bernstein coefficients ensure Q>0 on the recorded pole domain.
    denominator_basis="power" instead fits the original free polynomial ratio
    of Hasenfratz et al. Eq. (7), with final pole rejection and no priors.
    This is a fitted rational function, not a Padé approximant.
    See the module references for the GF family and the positivity principle.
    """
    numerator_degree: int = 2
    weak_power: int = 2
    strong_power: int = 1
    matching_loops: int = 0
    strong_sign: int | None = None
    pole_free_domain: tuple[float, float] | None = None
    denominator_basis: str = "positive-bernstein"

    def __post_init__(self) -> None:
        if self.denominator_basis not in ("positive-bernstein", "power"):
            raise ConfigurationError("denominator_basis must be positive-bernstein or power")
        if self.denominator_basis == "power" and (self.matching_loops or self.strong_sign is not None):
            raise ConfigurationError("paper power ratio supports free coefficients without PT or sign constraints")
        if self.pole_free_domain is not None:
            interval = tuple(self.pole_free_domain)
            if (len(interval) != 2 or not np.isfinite(interval).all()
                    or interval[0] != 0 or interval[1] <= 0):
                raise ConfigurationError('pole_free_domain must be (0, positive finite upper coupling)')
            object.__setattr__(self, 'pole_free_domain', (0., float(interval[1])))
        _integer(self.numerator_degree, "numerator_degree")
        _integer(self.weak_power, "weak_power")
        if isinstance(self.strong_power, bool) or not isinstance(self.strong_power, int):
            raise ConfigurationError("strong_power must be an integer")
        _integer(self.matching_loops, "matching_loops")
        if self.matching_loops > 3:
            raise ConfigurationError("matching_loops must be 0, 1, 2, or 3")
        if self.denominator_degree < 0:
            raise ConfigurationError("weak_power + numerator_degree must be >= strong_power")
        if self.matching_loops and (self.weak_power != 2 or self.numerator_degree < self.matching_loops-1):
            raise ConfigurationError("PT matching requires weak_power=2 and numerator_degree >= matching_loops-1")
        if self.strong_sign is not None:
            if isinstance(self.strong_sign, bool) or self.strong_sign not in (-1, 1):
                raise ConfigurationError("strong_sign must be -1, +1, or None")
            if self.numerator_degree < self.matching_loops:
                raise ConfigurationError("strong_sign requires a free highest numerator coefficient")

    @property
    def denominator_degree(self) -> int:
        return self.weak_power + self.numerator_degree - self.strong_power

    @property
    def parameter_count(self) -> int:
        """Free model parameters, excluding any latent coupling coordinates."""
        return self.numerator_degree + 1 - self.matching_loops + self.denominator_degree


OffsetBaseModel: TypeAlias = AdditivePerturbativeModel | MultiplicativePerturbativeModel | RationalModel


@dataclass(frozen=True)
class ConstantOffsetModel:
    """Finite-spacing diagnostic f(x) + offset, with one additional free parameter.

    Matching constraints apply to f's coefficients, not to the leading behavior
    of the complete curve: its value at x=0 can be nonzero. A joint continuum fit
    would need to force the offset to vanish as a²/t -> 0; this stage does not.
    PolynomialModel already has an intercept and cannot receive another one.
    """

    model: OffsetBaseModel

    def __post_init__(self) -> None:
        if not isinstance(self.model, (AdditivePerturbativeModel, MultiplicativePerturbativeModel, RationalModel)):
            raise ConfigurationError("ConstantOffsetModel requires a perturbative or rational base model; "
                                     "polynomials already have an intercept and nested offsets are redundant")
        if isinstance(self.model, RationalModel) and self.model.weak_power == 0 and self.model.strong_power >= 0:
            raise ConfigurationError("this rational model already contains a free constant direction; "
                                     "an additional offset would be redundant")

    @property
    def parameter_count(self) -> int:
        return self.model.parameter_count + 1


InterpolationModel: TypeAlias = (PolynomialModel | OffsetBaseModel | ConstantOffsetModel | GaussianProcessRemainder
                                 | CompactifiedPolynomialModel | AnchoredPolynomialModel | OneSidedModel)


def interpolation_scale(model: InterpolationModel, coordinates: tuple[gv.GVar, ...]) -> float:
    """Choose the Bernstein interval independently of measured support.

    Chok--Vasil, DOI 10.1137/24M1632139: positivity holds on the interval
    where the Bernstein basis is nonnegative. The explicit interval is an
    admissible-family constraint, not additional data or extrapolation validity.
    """
    base = model.model if isinstance(model, ConstantOffsetModel) else model
    largest = float(np.max(gv.mean(coordinates)))
    if isinstance(base, RationalModel) and base.pole_free_domain is not None:
        upper = base.pole_free_domain[1]
        if upper <= largest:
            raise ConfigurationError('pole_free_domain must contain all measured couplings with room above them')
        return upper
    return largest + max(1., .25*largest, 8*float(np.max(gv.sdev(coordinates))))


@dataclass(frozen=True)
class BoundInterpolationModel:
    """Internal numerical model. Parameters use scaled coordinates z=x/scale."""
    model: InterpolationModel
    theory: tuple[float, float, float]
    scale: float

    def __post_init__(self) -> None:
        base = self.model.model if isinstance(self.model, ConstantOffsetModel) else self.model
        if (isinstance(base, RationalModel) and base.pole_free_domain is not None
                and self.scale != base.pole_free_domain[1]):
            raise ConfigurationError('bound rational scale must match its explicit pole_free_domain')

    @property
    def pole_free_domain(self) -> tuple[float, float] | None:
        return (0., self.scale) if isinstance(self.base.model, RationalModel) else None

    @property
    def base(self) -> BoundInterpolationModel:
        """The component without an optional outer constant."""
        return replace(self, model=self.model.model) if isinstance(self.model, ConstantOffsetModel) else self

    @property
    def parameter_count(self) -> int:
        return self.model.parameter_count

    @property
    def linear(self) -> bool:
        if isinstance(self.base.model, CompactifiedPolynomialModel) and self.base.model.theory_adapted:
            return self.base.model.linear
        return not isinstance(self.base.model, (RationalModel, OneSidedModel))

    @property
    def parameter_names(self) -> tuple[str, ...]:
        model = self.model
        if isinstance(model, ConstantOffsetModel):
            return (*self.base.parameter_names, "offset")
        if isinstance(model, PolynomialModel):
            return tuple(f"c{power}" for power in model.powers)
        if isinstance(model, RationalModel):
            return (tuple("log_strong_amplitude" if model.strong_sign is not None and j == model.numerator_degree
                          else f"p{j}" for j in range(model.matching_loops, model.numerator_degree+1))
                    + tuple(f"q{j}" if model.denominator_basis == "power" else f"log_b{j}" for j in range(1, model.denominator_degree+1)))
        if isinstance(model, GaussianProcessRemainder):
            return tuple(f"mode{j}" for j in range(model.parameter_count))
        if isinstance(model, CompactifiedPolynomialModel):
            if model.theory_adapted:
                return model.parameter_names
            return tuple(f"b{k}" for k in range(model.matching_loops, model.degree+1))
        if isinstance(model, AnchoredPolynomialModel):
            return tuple(f"c{k}" for k in range(model.degree+1))
        if isinstance(model, OneSidedModel):
            return model.parameter_names
        return tuple(f"c{j}" for j in range(1, model.terms+1))

    def denominator_coefficients(self, parameters: np.ndarray) -> tuple[object, ...]:
        """Bernstein-to-power conversion: Chok–Vasil arXiv v2, Eq. (52)."""
        model = self.model
        if isinstance(model, ConstantOffsetModel):
            return self.base.denominator_coefficients(parameters[:-1])
        if not isinstance(model, RationalModel):
            return (1.,)
        degree = model.denominator_degree
        free = model.numerator_degree+1-model.matching_loops
        if model.denominator_basis == "power":
            return (1., *parameters[free:])
        bernstein = (1., *(gv.exp(value) for value in parameters[free:]))
        return tuple(comb(degree,k)*sum((-1)**(k-j)*comb(k,j)*bernstein[j] for j in range(k+1))
                     for k in range(degree+1))

    def numerator_coefficients(self, parameters: np.ndarray) -> tuple[object, ...]:
        model = self.model
        if isinstance(model, ConstantOffsetModel):
            return self.base.numerator_coefficients(parameters[:-1])
        if not isinstance(model, RationalModel):
            raise TypeError("numerator coefficients require a RationalModel")
        denominator = self.denominator_coefficients(parameters)
        fixed = tuple(sum(-self.theory[j]*self.scale**(j+2)*denominator[k-j]
                          for j in range(k+1) if k-j < len(denominator))
                      for k in range(model.matching_loops))
        free = tuple(parameters[:model.numerator_degree+1-model.matching_loops])
        if model.strong_sign is not None:
            free = (*free[:-1], model.strong_sign*gv.exp(free[-1])*denominator[-1])
        return (*fixed, *free)

    def evaluate(self, x: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        z = np.asarray(x)/self.scale
        model = self.model
        if isinstance(model, ConstantOffsetModel):
            return self.base.evaluate(x, parameters[:-1]) + parameters[-1]
        if isinstance(model, (GaussianProcessRemainder, CompactifiedPolynomialModel, AnchoredPolynomialModel,
                              OneSidedModel)):
            # The compactification scale is the model's own; self.scale is unused.
            return model.evaluate(np.asarray(x), self.theory, parameters)
        if isinstance(model, PolynomialModel):
            return sum(coefficient*z**power for power, coefficient in zip(model.powers,parameters))
        if isinstance(model, RationalModel):
            degree = model.denominator_degree
            free = model.numerator_degree+1-model.matching_loops
            if model.denominator_basis == "power":
                numerator = sum(v*z**j for j,v in enumerate(self.numerator_coefficients(parameters)))
                denominator = sum(v*z**j for j,v in enumerate(self.denominator_coefficients(parameters)))
                return z**model.weak_power*numerator/denominator
            b = (1., *(gv.exp(value) for value in parameters[free:]))
            # For 0 <= z <= 1 the Bernstein basis is nonnegative and sums
            # to one, so Q >= min(b) > 0 throughout the entire interval.
            # Evaluate in this basis to avoid cancellation in power form.
            denominator = sum(value*comb(degree,j)*z**j*(1-z)**(degree-j) for j,value in enumerate(b))
            numerator = sum(value*z**j for j,value in enumerate(self.numerator_coefficients(parameters)))
            return z**model.weak_power*numerator/denominator
        perturbative = sum(-self.theory[j]*np.asarray(x)**(j+2) for j in range(model.loops))
        if isinstance(model, AdditivePerturbativeModel):
            return perturbative + sum(value*z**(model.loops+1+i) for i,value in enumerate(parameters,1))
        return perturbative*(1+sum(value*z**(model.loops-1+i) for i,value in enumerate(parameters,1)))

    def initial(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        parameters = np.zeros(self.parameter_count)
        model = self.model
        if isinstance(model, GaussianProcessRemainder):
            return parameters      # the prior mean; the penalized solve is linear
        if isinstance(model, CompactifiedPolynomialModel) and model.theory_adapted:
            return model.initial(x, y, self.theory)
        if isinstance(model, OneSidedModel):
            return model.initial(x, y, self.theory)
        if isinstance(model, ConstantOffsetModel):
            if not self.linear:
                parameters[:-1] = self.base.initial(x, y)
                parameters[-1] = np.mean(y - self.base.evaluate(x, parameters[:-1]))
                return parameters
            # Both the base coefficients and the outer constant are linear.
            baseline = np.asarray(self.evaluate(x, parameters), dtype=float)
            design = np.column_stack([
                np.asarray(self.evaluate(x, direction), dtype=float) - baseline
                for direction in np.eye(self.parameter_count)
            ])
            return np.linalg.lstsq(design, y - baseline, rcond=None)[0]
        if isinstance(model, RationalModel) and model.denominator_basis == "power":
            # A pole-free (1+0.2*z)^D start avoids the spurious pole/zero
            # pairs often introduced by cross-multiplied ratio regression.
            # This is an initialization choice, not a coefficient prior.
            free = model.numerator_degree+1
            parameters[free:] = [comb(model.denominator_degree,j)*.2**j for j in range(1,model.denominator_degree+1)]
            baseline = np.asarray(self.evaluate(x,parameters),dtype=float)
            design = np.column_stack([np.asarray(self.evaluate(x,parameters+np.eye(self.parameter_count)[i]),dtype=float)-baseline for i in range(free)])
            parameters[:free] = np.linalg.lstsq(design,y-baseline,rcond=None)[0]
            return parameters
        if isinstance(model, RationalModel) and model.strong_sign is not None:
            unconstrained = replace(self, model=replace(model, strong_sign=None))
            parameters = unconstrained.initial(x, y)
            free = model.numerator_degree+1-model.matching_loops
            leading_denominator = self.denominator_coefficients(parameters)[-1]
            amplitude = model.strong_sign*parameters[free-1]/leading_denominator
            if amplitude <= 0:
                amplitude = float(np.median(np.abs(y)/(x/self.scale)**model.strong_power))
            parameters[free-1] = np.log(np.clip(amplitude, 1e-8, 1e8))
            # With denominator and asymptotic amplitude fixed, all remaining
            # numerator coefficients are still a linear least-squares problem.
            parameters[:free-1] = 0.
            if free > 1:
                baseline = np.asarray(self.evaluate(x, parameters), dtype=float)
                design = np.column_stack([
                    np.asarray(self.evaluate(x, parameters+np.eye(self.parameter_count)[i]), dtype=float)-baseline
                    for i in range(free-1)
                ])
                parameters[:free-1] = np.linalg.lstsq(design, y-baseline, rcond=None)[0]
            return parameters
        free = self.parameter_count
        if isinstance(model, RationalModel):
            free = model.numerator_degree+1-model.matching_loops
            # Nonconstant, positive denominator with all degrees present.
            parameters[free:] = np.array([.2*j for j in range(1,model.denominator_degree+1)])
        baseline = np.asarray(self.evaluate(x,parameters),dtype=float)
        if free:
            design = np.column_stack([np.asarray(self.evaluate(x, parameters+np.eye(self.parameter_count)[i]),dtype=float)-baseline
                                      for i in range(free)])
            parameters[:free] = np.linalg.lstsq(design,y-baseline,rcond=None)[0]
        return parameters
