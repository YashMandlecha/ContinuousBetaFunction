"""Exact continuum flow of the two-dimensional Ising spin field, in both phases.

The spin two-point function of the Ising model in the scaling limit is known in closed form (Wu,
McCoy, Tracy and Barouch, Phys. Rev. B 13 (1976) 316; McCoy, Tracy and Wu, J. Math. Phys. 18 (1977)
1058). With theta = r / (2 xi), xi = 1/m the correlation length of the disordered phase, and
eta = exp(-psi) their Painleve function of the third kind,

    psi'' + psi'/theta = 2 sinh(2 psi),          psi -> (2/pi) K0(2 theta)  at large theta,
    G_disordered(r) = sinh(psi/2) E(theta),      G_ordered(r) = cosh(psi/2) E(theta),
    E(theta) = exp int_theta^inf s [sinh^2 psi - psi'^2 / 4] ds,

normalised so that G_ordered -> 1 (the squared magnetisation) and G_disordered -> K0(m r) / pi at
large r. Both behave as C r^(-1/4) at short distance with the same C = 2^(-1/6) e^(1/4) A^(-3)
(lengths in units of xi; A is Glaisher's constant; Tracy, Commun. Math. Phys. 142 (1991) 297); the
solution computed here reproduces that constant, which checks the transcription of the formulas.

The linear-flow coupling (``theory/systems.py``) is one transform of G,

    A(t) = int d^2r G(r) exp(-r^2 / 8t) / (8 pi t),      g^2 = -4 pi dlnA/dlnt = -2 pi <r G'(r)> / <G>,

the averages taken with weight r^2 exp(-r^2 / 8t) dln r. So g^2 as a function of t m^2, and with it
beta(g^2) = -t dg^2/dt, follows with no fit: from the fixed point pi/2 (eta = 1/4) to 4 pi in the
disordered phase and from pi/2 to 0 in the ordered phase. This is the continuum beta function of
any lattice model in the Ising class for its spin field, in particular of the O(1) loop model on the
honeycomb lattice (``loop_model.LoopModelFlow.ordered_above_critical``).

Numbers (converged to the digits given; tests/test_theory_systems.py): the minimum of beta in the
disordered phase is -1.698851 at g^2 = 8.2072, the maximum in the ordered phase 0.2020603 at
g^2 = 0.64824. Near the fixed point beta / (g^2 - pi/2) tends to -y_T/2 = -1/2 only logarithmically
(it is -0.43 at a distance 0.02 and -0.40 at 0.5): the thermal perturbation of the Ising point is
resonant, and the short-distance expansion of G has a term r ln r. A polynomial with the slope -1/2
imposed at the zero therefore does not describe this curve close to the zero.

The transform to the flow coupling and the numerics are this module's; the two-point function is
quoted from the papers above.
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.special import k0, k1

PHASES = ("disordered", "ordered")
FIXED_POINT = math.pi / 2.0
GLAISHER = 1.2824271291006226
#: C in G -> C (r/xi)^(-1/4) at short distance, both phases.
SHORT_DISTANCE_AMPLITUDE = 2.0 ** (-1.0 / 6.0) * math.exp(0.25) / GLAISHER ** 3

_THETA_MAX, _THETA_MIN = 9.0, 1e-13
_LOG_TIME = (math.log(1e-16), math.log(1e4))          # range of ln(t m^2) of the table
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


@lru_cache(maxsize=1)
def _solution():
    """psi, theta psi' and ln E on a dense solution in ln theta, integrated inward from the asymptotic form."""
    def rhs(x, y):
        theta = math.exp(x)
        psi, chi, _ = y
        return [chi, 2.0 * theta * theta * math.sinh(2.0 * psi), 0.25 * chi * chi - theta * theta * math.sinh(psi) ** 2]

    start = [2.0 / math.pi * k0(2.0 * _THETA_MAX), -_THETA_MAX * 4.0 / math.pi * k1(2.0 * _THETA_MAX), 0.0]
    result = solve_ivp(rhs, (math.log(_THETA_MAX), math.log(_THETA_MIN)), start, method="DOP853", rtol=1e-13, atol=1e-22, dense_output=True)
    if not result.success:
        raise RuntimeError(f"Painleve III integration failed: {result.message}")
    return result.sol


def two_point(r, phase: str = "disordered"):
    """(G, dlnG/dlnr) at distance r in units of the disordered-phase correlation length."""
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}")
    r = np.asarray(r, dtype=float)
    if np.any(r <= 0):
        raise ValueError("distances must be positive")
    theta = np.atleast_1d(r / 2.0)
    value, slope = np.empty_like(theta), np.empty_like(theta)
    inner, far, near = (theta >= _THETA_MIN) & (theta <= _THETA_MAX), theta > _THETA_MAX, theta < _THETA_MIN
    if np.any(inner):
        psi, chi, envelope = _solution()(np.log(theta[inner]))
        slope_envelope = 0.25 * chi * chi - theta[inner] ** 2 * np.sinh(psi) ** 2
        if phase == "disordered":
            value[inner], slope[inner] = np.sinh(psi / 2) * np.exp(envelope), 0.5 * chi / np.tanh(psi / 2) + slope_envelope
        else:
            value[inner], slope[inner] = np.cosh(psi / 2) * np.exp(envelope), 0.5 * chi * np.tanh(psi / 2) + slope_envelope
    if np.any(far):                                    # one-particle pole; corrections below 1e-15 here
        if phase == "disordered":
            argument = 2.0 * theta[far]
            pole = k0(argument)
            with np.errstate(invalid="ignore", divide="ignore"):
                value[far], slope[far] = pole / math.pi, np.where(pole > 0, -argument * k1(argument) / np.where(pole > 0, pole, 1.0), -argument)
        else:
            value[far], slope[far] = 1.0, 0.0
    if np.any(near):                                   # the critical power law
        value[near], slope[near] = SHORT_DISTANCE_AMPLITUDE * (2.0 * theta[near]) ** -0.25, -0.25
    return (value.reshape(r.shape), slope.reshape(r.shape)) if r.ndim else (float(value[0]), float(slope[0]))


@lru_cache(maxsize=2)
def _table(phase: str):
    """Splines of g^2 against ln(t m^2) and of beta against g^2."""
    log_r = np.concatenate([np.linspace(math.log(2 * _THETA_MIN), math.log(2 * _THETA_MAX), 24001),
                            np.linspace(math.log(2 * _THETA_MAX), math.log(12.0 * math.sqrt(8.0 * math.exp(_LOG_TIME[1]))), 9001)[1:]])
    value, slope = two_point(np.exp(log_r), phase)
    log_time = np.linspace(*_LOG_TIME, 1601)
    coupling = np.empty_like(log_time)
    r2 = np.exp(2.0 * log_r)
    for begin in range(0, len(log_time), 100):         # in blocks, to bound the memory
        time = np.exp(log_time[begin:begin + 100])[:, None]
        weight = r2[None, :] / time * np.exp(-r2[None, :] / (8.0 * time))
        coupling[begin:begin + 100] = (-2.0 * math.pi * _trapezoid(weight * (value * slope)[None, :], log_r, axis=1)
                                       / _trapezoid(weight * value[None, :], log_r, axis=1))
    of_time = CubicSpline(log_time, coupling)
    beta = -of_time(log_time, 1)
    order = np.argsort(coupling)
    if np.any(np.diff(coupling[order]) <= 0):
        raise RuntimeError("the tabulated coupling is not monotonic in the flow time")
    return of_time, CubicSpline(coupling[order], beta[order]), (float(coupling[order][0]), float(coupling[order][-1]))


def _check(phase: str) -> None:
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}")


def coupling(time, phase: str = "disordered"):
    """g^2 at flow time t in units of 1/m^2 (m the inverse correlation length of the disordered phase)."""
    _check(phase)
    log_time = np.log(np.asarray(time, dtype=float))
    if np.any((log_time < _LOG_TIME[0]) | (log_time > _LOG_TIME[1])):
        raise ValueError(f"t m^2 must lie between {math.exp(_LOG_TIME[0]):.0e} and {math.exp(_LOG_TIME[1]):.0e}")
    return _table(phase)[0](log_time)


def beta(time, phase: str = "disordered"):
    """beta = -t dg^2/dt at flow time t in units of 1/m^2."""
    _check(phase)
    log_time = np.log(np.asarray(time, dtype=float))
    if np.any((log_time < _LOG_TIME[0]) | (log_time > _LOG_TIME[1])):
        raise ValueError(f"t m^2 must lie between {math.exp(_LOG_TIME[0]):.0e} and {math.exp(_LOG_TIME[1]):.0e}")
    return -_table(phase)[0](log_time, 1)


def coupling_range(phase: str = "disordered") -> tuple[float, float]:
    """Couplings covered by the table: from within 1e-6 of pi/2 to within 1e-3 of the other end."""
    _check(phase)
    return _table(phase)[2]


def beta_of_coupling(g2, phase: str = "disordered"):
    """beta(g^2). Outside ``coupling_range`` (within 1e-6 of pi/2, 1e-3 of 4 pi, 1e-5 of 0) a straight line
    from the last tabulated point to the end point: the leading behaviour -(4 pi - g^2), g^2 at the two far
    ends, and the local slope next to pi/2.
    """
    _check(phase)
    values = np.asarray(g2, dtype=float)
    _, of_coupling, (low, high) = _table(phase)
    end = 4.0 * math.pi if phase == "disordered" else 0.0
    if np.any((values < min(FIXED_POINT, end)) | (values > max(FIXED_POINT, end))):
        raise ValueError(f"the {phase} phase covers couplings between pi/2 and {end:.6g}")
    inside = np.clip(values, low, high)
    out = of_coupling(inside)
    near_edge = low if phase == "disordered" else high          # tabulated end next to the fixed point
    far_edge = high if phase == "disordered" else low
    toward_fixed = values < low if phase == "disordered" else values > high
    toward_end = values > high if phase == "disordered" else values < low
    out = np.where(toward_fixed, of_coupling(near_edge) * (values - FIXED_POINT) / (near_edge - FIXED_POINT), out)
    out = np.where(toward_end, of_coupling(far_edge) * (values - end) / (far_edge - end), out)
    return out if values.ndim else float(out)


@lru_cache(maxsize=2)
def extremum(phase: str = "disordered") -> tuple[float, float]:
    """(g^2, beta) at the extremum of beta: the minimum (disordered) or the maximum (ordered)."""
    _check(phase)
    of_time = _table(phase)[0]
    grid = np.linspace(*_LOG_TIME, 4001)
    k = int(np.argmax(np.abs(of_time(grid, 1))))
    result = minimize_scalar(lambda x: -abs(float(of_time(x, 1))), bounds=(grid[k - 1], grid[k + 1]), method="bounded", options={"xatol": 1e-13})
    return float(of_time(result.x)), float(-of_time(result.x, 1))


__all__ = ["FIXED_POINT", "PHASES", "SHORT_DISTANCE_AMPLITUDE", "beta", "beta_of_coupling", "coupling", "coupling_range", "extremum", "two_point"]
