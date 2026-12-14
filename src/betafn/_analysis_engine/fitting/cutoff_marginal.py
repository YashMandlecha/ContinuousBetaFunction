"""Cutoff model for a trajectory that leaves a fixed point with a marginal operator.

Next to a Kosterlitz-Thouless point the approach to the continuum at fixed renormalized coupling is
not a power of a^2/t. With x = g^2, X = 2 (1 - x*/x) (X = 2 - pi/x for x* = pi/2) and l = (1/2) ln(t/a^2),
the leading-order flow dX/dl = X^2 + c (Kosterlitz, J. Phys. C 7 (1974) 1046) has the solution
X = sqrt(c) tan(sqrt(c) (l - l0)); a trajectory that starts at X0 < 0 at the lattice scale and has
crossed X = 0 obeys, for small c,

    pi / sqrt(c) = l + 1/X + kappa,        kappa = 1/|X0| (not universal),

so the invariant c of the trajectory, which labels the distance from criticality, is a function of
the renormalized coupling and of ln t. Since beta = -(x^2 / 2 pi)(X^2 + c) at this order, the
continuum curve is -(x^2 / 2 pi) X^2 and the cutoff term is

    -(x^2 / 2 pi) pi^2 / (D + kappa)^2 = -(pi x^2 / 2) [D^-2 - 2 kappa D^-3 + 3 kappa^2 D^-4 - ...],
    D = l + 1/X.

Beyond leading order in X the term is multiplied by a shape function S(X) = 1 + O(X) (in the
canonical variables of Pelissetto and Vicari, Phys. Rev. E 87 (2013) 032105, the invariant enters as
Q (1 + v f(v^2))). The model here is linear in its parameters:

    delta beta = sum c_ij (x/scale)^i (reference_time a^2/t)^j
               + x^2 exp(-shape_decay X^2) sum_{a, b} m_ab X^a D^-b,

a in ``shape_powers``, b in ``log_powers`` (b >= 2). The coefficient m of (a, b) = (0, 2) is -pi/2
at leading order; it is fitted, and its value is a check. Every term vanishes as t -> infinity, the
logarithmic ones slowly. The Gaussian factor is a model choice: far from the fixed point the
trajectories of different c have merged into the massive one and the logarithmic terms must die
away, but how fast is not known analytically; without the factor (shape_decay = 0) the slowly
varying D^-b terms are nearly degenerate with the continuum curve at large coupling and distort it.
Vary ``shape_decay`` as part of the model spread. The expansion needs X > 0: points at or below the fixed-point coupling
have not crossed X = 0 and are rejected. The derivation of the (x, ln t) form from the Kosterlitz
solution is this module's; tests/test_anchored.py checks it against the exact solution.
"""
from __future__ import annotations

from dataclasses import dataclass

import gvar as gv
import numpy as np

from .polynomial import FitError


@dataclass(frozen=True)
class CutoffMarginal:
    """Polynomial cutoff terms in a^2/t plus logarithmic terms of a marginal operator (module docstring)."""

    fixed_point: float
    coupling_powers: tuple[int, ...] = (0, 1, 2)
    time_powers: tuple[int, ...] = (1,)
    shape_powers: tuple[int, ...] = (0, 1, 2)
    log_powers: tuple[int, ...] = (2, 3)
    reference_time: float = 16.0
    shape_decay: float = 4.0
    # Interface of the other cutoff models; neither option exists here.
    prior_widths: None = None
    anomalous_dimension: float = 0.0

    def __post_init__(self) -> None:
        if not (np.isfinite(self.fixed_point) and self.fixed_point > 0):
            raise ValueError("fixed_point must be a positive coupling")
        for name, minimum, empty in (("coupling_powers", 0, True), ("time_powers", 1, True), ("shape_powers", 0, False), ("log_powers", 2, False)):
            values = tuple(getattr(self, name))
            if (not values and not empty) or any(isinstance(v, bool) or not isinstance(v, int) or v < minimum for v in values) \
                    or tuple(sorted(set(values))) != values:
                raise ValueError(f"{name} must be increasing distinct integers >= {minimum}")
            object.__setattr__(self, name, values)
        if bool(self.coupling_powers) != bool(self.time_powers):
            raise ValueError("give both coupling_powers and time_powers, or neither")
        if self.prior_widths is not None or self.anomalous_dimension:
            raise ValueError("CutoffMarginal has no priors and no anomalous dimension")
        if not np.isfinite(self.reference_time) or self.reference_time <= 0:
            raise ValueError("reference_time must be positive and finite")
        if not np.isfinite(self.shape_decay) or self.shape_decay < 0:
            raise ValueError("shape_decay must be non-negative")

    @property
    def powers(self) -> tuple[tuple[int, int], ...]:
        return tuple((i, j) for j in self.time_powers for i in self.coupling_powers)

    @property
    def marginal_powers(self) -> tuple[tuple[int, int], ...]:
        return tuple((a, b) for b in self.log_powers for a in self.shape_powers)

    @property
    def parameter_count(self) -> int:
        return len(self.powers) + len(self.marginal_powers)

    @property
    def prior_count(self) -> int:
        return 0

    @property
    def linear_indices(self) -> tuple[int, ...]:
        return tuple(range(self.parameter_count))

    @property
    def bounded_indices(self) -> tuple[int, ...]:
        return ()

    def log_factor(self, coupling, inverse_time, b0: float):
        return 1.0

    def marginal_variables(self, x, scaled_inverse_time):
        """X = 2 (1 - x*/x) and D = (1/2) ln(t/a^2) + 1/X at the points."""
        if np.min(gv.mean(x)) <= self.fixed_point:
            raise FitError("the marginal-operator cutoff model needs couplings above the fixed point "
                           f"{self.fixed_point:.6g}: select bare couplings and flow times whose trajectories have crossed it")
        s = np.asarray(scaled_inverse_time, dtype=float)
        if np.any(s <= 0):
            raise FitError("the marginal-operator cutoff model is defined at finite flow time only")
        variable = 2.0 * (1.0 - self.fixed_point / x)
        return variable, 0.5 * np.log(self.reference_time / s) + 1.0 / variable

    def evaluate(self, x, scaled_inverse_time, parameters, scale: float):
        """x is the coupling itself (not scaled); scale is the bound model's coupling scale."""
        value = 0.0
        z = x / scale
        split = len(self.powers)
        for coefficient, (i, j) in zip(parameters[:split], self.powers):
            value = value + coefficient * z ** i * scaled_inverse_time ** j
        variable, logarithm = self.marginal_variables(x, scaled_inverse_time)
        envelope = x * x * np.exp(-self.shape_decay * variable * variable) if self.shape_decay else x * x
        for coefficient, (a, b) in zip(parameters[split:], self.marginal_powers):
            value = value + coefficient * envelope * variable ** a / logarithm ** b
        return np.asarray(value)

    def describe(self) -> str:
        return (f"polynomial powers {self.powers} in (g^2, a^2/t) and marginal-operator terms "
                f"x^2 exp(-{self.shape_decay:g} X^2) X^a D^-b for (a, b) in {self.marginal_powers}, "
                f"X = 2 (1 - {self.fixed_point:.6g}/x), D = (1/2) ln(t/a^2) + 1/X")


__all__ = ["CutoffMarginal"]
