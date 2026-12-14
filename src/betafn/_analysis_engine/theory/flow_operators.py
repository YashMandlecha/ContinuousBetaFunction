"""Dimension-four action-density matching in an invariant operator basis.

Harlander--Lange--Neumann, arXiv:2007.01057v2, Eqs. (2.10), (3.1),
(3.15), (A.3), (A.5), (C.5a,b). These are leading small-flow-time
coefficients, not coefficients with exact finite charm-mass dependence.

Write a=alpha_s/pi, beta=d log(a)/d log(mu^2), gamma=d log(m)/d log(mu^2).
After subtracting the perturbative vacuum in one common prescription,
Q=O2 and G=-(beta*O1+2*gamma*O2)/b0 are invariant. The first row of the
matching matrix gives a*(zeta11*O1+zeta12*O2)=Wg*G+Wq*Q. Both shapes
are needed: zeta12 by itself is not a coefficient of an invariant amplitude.
Identity terms, including m^4, already belong to the full perturbative mass
correction and must not be added again as independently known contributions.
"""
import numpy as np
from scipy.special import spence, zeta

from .flow_constants import B0, B1, B2, G0, G1

MATCHED_FAMILIES = ('D4mix', 'D4mixD6', 'D4mixD6D8')
SOURCE = 'arXiv:2007.01057v2 Eqs. 2.10, 3.15, A.3, A.5, C.5a,b'


def matching_polynomials(log_mu_t):
    """Return zeta11=1+p1*a+p2*a^2 and zeta12=q1*a+q2*a^2.

    SU(3), Nf=4; log_mu_t = log(2*exp(gamma_E)*mu^2*t).
    scipy.spence(1-x) is Li2(x), rather than spence(x).
    """
    L = np.asarray(log_mu_t, dtype=float)
    if not np.isfinite(L).all():
        raise ValueError('operator matching logarithm must be finite')
    ca, cf, trnf = 3., 4/3, 2.
    p1 = 7*ca/8
    p2 = (ca**2*(227/180-87*np.log(2)/80+27*np.log(3)/40+3*L/32)
          + ca*trnf*(-1/18+L/8)+cf*trnf*(3/16+L/4))
    q1 = cf*(-5/4-3*L/2)
    q2 = (cf**2*(-17/32-3*L/8)
          + ca*cf*(-431/60+zeta(2)/2-4273*np.log(2)/120
                   +2139*np.log(3)/80+spence(.75)/8-367*L/48-11*L**2/8)
          + cf*trnf*(15/8+zeta(2)/2+5*L/3+L**2/2))
    return p1, p2, q1, q2


def invariant_coefficients(alpha_over_pi, log_mu_t, order=2):
    """Consistently expanded invariant gluon/quark Wilson shapes.

    order is the loop order of zeta11/zeta12 (1 or 2). Wg is retained
    through a**order, Wq through a**(order+1). The latter requires the
    known mass anomalous dimension through that same power. Overall
    constants are absorbed into the two fitted condensate differences.
    """
    if order not in (1, 2):
        raise ValueError('mixed dimension-four matching order must be 1 or 2')
    a = np.asarray(alpha_over_pi, dtype=float)
    if not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError('operator matching coupling must be finite and nonnegative')
    p1, p2, q1, q2 = matching_polynomials(log_mu_t)
    b0, b1, b2 = B0/4, B1/16, B2/64
    g0, g1 = G0/4, G1/16
    ca, cf, trnf = 3., 4/3, 2.
    g2 = (129*cf**3/2-129*cf**2*ca/4+11413*cf*ca**2/108
          +cf**2*trnf*(-46+48*zeta(3))
          +cf*ca*trnf*(-556/27-48*zeta(3))-140*cf*trnf**2/27)/64
    w1 = p1-b1/b0
    w2 = p2-p1*b1/b0+(b1/b0)**2-b2/b0
    gluon = 1+w1*a
    quark = -2*g0*a/b0 + (q1-2*(g1+g0*w1)/b0)*a**2
    if order == 2:
        gluon = gluon+w2*a**2
        quark = quark+(q2-2*(g2+g1*w1+g0*w2)/b0)*a**3
    return gluon, quark
