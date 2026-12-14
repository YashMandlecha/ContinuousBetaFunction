"""SU(3), nf=4 perturbative constants for finite-flow matching.

For a=alpha_s/(4*pi): da/dlog(mu^2)=-a^2*(B0+B1*a+B2*a^2),
dlog(m)/dlog(mu^2)=-a*(G0+G1*a). Beta: Larin--Vermaseren,
hep-ph/9302208 Eq. (9). Mass: Chetyrkin et al., hep-ph/0004189,
Eqs. (7)-(8). Flow energy: Luscher, arXiv:1006.4518 Eqs. (2.32)-(2.35)
and Artz et al., arXiv:1905.00882v2 Eqs. (74)-(75).
The published rounded flow-energy coefficients are retained unchanged.
"""
import numpy as np
from scipy.special import zeta
from .perturbative import PerturbativeBetaFunction, PerturbativeScheme

HBARC_GEV_FM = .1973269804
# One beta-coefficient owner; explicitly MSbar, never GF at three loops.
_beta=PerturbativeBetaFunction(4,scheme=PerturbativeScheme.MSbar)
B0,B1,B2=(c*(16*np.pi**2)**(i+1) for i,c in enumerate(_beta.coefficients[:3]))
G0 = 4.
G1 = 202/3-20*4/9
LQ = np.euler_gamma-np.log(4.)
K1 = 8*(.045741114*3+.001888798*.5*4)
C10 = 4*np.pi*K1-B0*LQ
C20 = (27.9786*9-31.5652*6+(-43/3+16*zeta(3))*8/3+(-80/81+8*np.pi**2/27)*4)
