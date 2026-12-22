"""Four-loop gradient-flow beta coefficient b3^GF for massless SU(3).

Source: research note "Four-loop matching for the gradient-flow coupling"
(17 Dec 2026), Part B, table "What the interval covers" (24 independent
randomizations; the reported mean uses Part B only). Same conventions as
Artz et al., arXiv:1905.00882v2 and ``perturbative.PerturbativeBetaFunction``:

    a = g²/(16 pi²),  d a_GF/d ln q² = -sum_j b_j^GF a_GF^(j+2),  q = 1/sqrt(8t),

so ``coefficients[3] = b3^GF/(16 pi²)**4`` multiplies -(g²)^5 in d g²/d ln mu².
b3^GF is invariant under a constant shift of L = ln(2 mu² t) + gamma_E.

The quoted errors are the randomized-integration (sampling) standard errors
only. The note states that the calculation has not been independently
reproduced and that theory/implementation errors are not included.
"""
from __future__ import annotations

import numpy as np
from scipy.special import zeta

SOURCE = ('Four-loop matching for the gradient-flow coupling, research note 17 Dec 2026, '
          'Part B (24 randomizations); Part A Eq. on p. A9 as cross-check')

# nf: (mean, sampling standard error), Part B.
PART_B = {0: (215_382., 293.0), 2: (188_918., 250.5), 3: (177_526., 231.7),
          4: (167_122., 214.2), 5: (157_532., 197.8), 6: (148_586., 182.2)}


def part_a_polynomial(nf: float) -> float:
    """Earlier high-statistics evaluation (Part A, p. A9), kept for cross-checks only."""
    n = float(nf)
    return (215316.65 - 14635.04*n + 766.521*n**2 - 31.26410*n**3
            + 64/81*(float(zeta(3)) - 1)*n**4)


def available(nf, nc=3) -> bool:
    if isinstance(nf, bool) or isinstance(nc, bool):
        return False
    try:
        n, c = float(nf), float(nc)
    except (TypeError, ValueError):
        return False
    return c == 3 and n.is_integer() and int(n) in PART_B


def b3_gf(nf: int, nc: int = 3) -> tuple[float, float]:
    """(b3^GF, sampling SE) in the a = g²/(16 pi²) normalization."""
    if not available(nf, nc):
        raise ValueError(f'four-loop GF coefficient is tabulated for SU(3) with nf in {sorted(PART_B)}')
    return PART_B[int(nf)]


def coefficient(nf: int, nc: int = 3) -> float:
    """b3^GF/(16 pi²)^4: the u=g² coefficient of -(g²)^5 in beta_GF."""
    return b3_gf(nf, nc)[0]/(16*np.pi**2)**4
