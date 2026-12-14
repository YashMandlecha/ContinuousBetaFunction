"""Map between the flow coupling of a height model and the flow coupling of the XY spin field.

Near the Kosterlitz-Thouless point and the line of fixed points that ends there, both linear-flow
couplings read one function, the running stiffness K(l) of the vortex gas (Kosterlitz, J. Phys. C 7
(1974) 1046; Jose, Kadanoff, Kirkpatrick and Nelson, Phys. Rev. B 16 (1977) 1217), at an effective
scale set by the flow time:

    1 / g^2_spin(t) = K(l_s),    l_s = (1/2) ln 8t + (1/2) psi(7/8) + C_SPIN,
    g^2_height(t)   = K(l_h),    l_h = (1/2) ln 2t + (1/2) gamma_E  + C_HEIGHT,

with C_SPIN = ln 4 (the pair weight of the spin two-point function) and C_HEIGHT = 1 + ln 2 - gamma_E
(the pair weight 4 (1 - J0(z)) / z^2 of the height propagator). Hence

    g^2_spin(t) = 1 / g^2_height(TIME_RATIO t),   TIME_RATIO = 16 exp(gamma_E + psi(7/8) - 2) = 1.72597,
    beta_spin   = -beta_height / (g^2_height)^2   at the corresponding flow times,

beta = -t dg^2/dt in both couplings. In the plane (g^2, beta) the time ratio drops out: a height
point (g^2_h, beta_h) is the spin point (1 / g^2_h, -beta_h / g^2_h^2). With x = 2 - pi g^2_h, which
equals 2 - pi / g^2_spin under the map, the universal critical flow 2 pi beta_h = x^2 - x^3/2 is
carried exactly into the same form for the spin coupling.

Accuracy. Exact on the line of fixed points (scaling limit). Near it the map is correct through
order x^2 in the coupling, and beta is correct up to a relative error of order x^2: the two couplings
share the two universal terms of the critical flow and differ in the next coefficient, which is not
universal and is not fixed by this derivation (``relative_error`` returns x^2 as the scale of it).
It degrades where the vortex gas is dense, i.e. down the massive side. It relates the scaling parts
of the two couplings; cutoff effects of either lattice observable are not mapped.

The pair weights, the two constants and the time ratio are this module's derivation (written out in
xy/notes/height_map/map.pdf of the XY project; constants identified numerically to eight digits).
Measured check, XY model and its exact dual at T = 0.8929: g^2_spin(t) g^2_height(TIME_RATIO t) =
1.012, 1.006, 1.004, 1.002 at t/a^2 = 16, 64, 256, 1024.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import digamma

EULER_GAMMA = float(np.euler_gamma)
#: psi(7/8), the digamma function at 1 - eta/2 with eta = 1/4.
DIGAMMA_SEVEN_EIGHTHS = float(digamma(7.0 / 8.0))
C_SPIN = math.log(4.0)
C_HEIGHT = 1.0 + math.log(2.0) - EULER_GAMMA
#: l_s - l_h at equal flow time.
SCALE_SHIFT = math.log(2.0) + 0.5 * DIGAMMA_SEVEN_EIGHTHS - 0.5 * EULER_GAMMA + C_SPIN - C_HEIGHT
#: lambda in g^2_spin(t) = 1 / g^2_height(lambda t).
TIME_RATIO = math.exp(2.0 * SCALE_SHIFT)


def spin_coupling(height_coupling):
    """g^2 of the spin field from g^2_h of the height field (arrays and gvars pass through)."""
    return 1.0 / height_coupling


def spin_beta(height_coupling, height_beta):
    """beta = -t dg^2/dt of the spin coupling from (g^2_h, beta_h)."""
    return -height_beta / (height_coupling * height_coupling)


def spin_time(height_time):
    """Flow time at which the spin coupling takes the converted value: t_h / TIME_RATIO."""
    return np.asarray(height_time, dtype=float) / TIME_RATIO


def to_spin(height_coupling, height_beta, height_time=None):
    """(g^2, beta) of the spin coupling, with the corresponding flow time when height_time is given."""
    converted = (spin_coupling(height_coupling), spin_beta(height_coupling, height_beta))
    return converted if height_time is None else converted + (spin_time(height_time),)


def height_coupling(spin_coupling_value):
    """Inverse of ``spin_coupling``."""
    return 1.0 / spin_coupling_value


def height_beta(spin_coupling_value, spin_beta_value):
    """Inverse of ``spin_beta``."""
    return -spin_beta_value / (spin_coupling_value * spin_coupling_value)


def relative_error(height_coupling_value):
    """x^2 with x = 2 - pi g^2_h: the size of the relative error of the converted beta, up to a factor of order one."""
    x = 2.0 - math.pi * np.asarray(height_coupling_value, dtype=float)
    return x * x


__all__ = ["C_HEIGHT", "C_SPIN", "SCALE_SHIFT", "TIME_RATIO", "height_beta", "height_coupling", "relative_error",
           "spin_beta", "spin_coupling", "spin_time", "to_spin"]
