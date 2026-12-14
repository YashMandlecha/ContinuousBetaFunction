"""MSbar running and bottom matching; no analysis inputs or blind access.

Beta coefficients, mass evolution and coupling decoupling: qcdevol 4.1.
Direct Lambda relation: RunDec hep-ph/0004189 Eq. (35), extended through
1/log^3 by CRunDec 3.1 DecLambdaUp (Herren--Steinhauser, arXiv:1703.03751).
That formula is adapted under the MIT notice in CRUNDEC_LICENSE.txt.
Here beta(alpha) = d alpha / d log(mu^2); alpha is NOT alpha/pi.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import gvar as gv
import numpy as np
import qcdevol as qcd
from scipy.integrate import quad
from scipy.optimize import brentq
from .perturbative import PerturbativeBetaFunction, PerturbativeScheme


class MSbarError(ValueError):
    """Invalid theory, inputs, perturbative branch or numerical solution."""


StrongCouplingError = MSbarError


def positive(value, name):
    if (np.shape(value) != () or not np.isfinite(float(gv.mean(value)))
            or not np.isfinite(float(gv.sdev(value))) or float(gv.mean(value)) <= 0):
        raise StrongCouplingError(f'{name} must be a positive finite scalar')


@dataclass(frozen=True)
class MSbarRunning:
    """Pure SU(3) QCD at a declared loop order, preserving live GVars.

    The canonical Lambda convention uses log(b0*alpha) in its UV
    subtraction. max_alpha is an explicit perturbative-domain guard,
    not a statement that every allowed coupling is accurately perturbative.
    """
    nf: int
    loops: int = 5
    max_alpha: float = .8
    rtol: float = 1e-10

    def __post_init__(self):
        if type(self.nf) is not int or self.nf not in range(0, 7):
            raise StrongCouplingError('running requires an integer nf from 0 to 6')
        if type(self.loops) is not int or self.loops not in range(1, 6):
            raise StrongCouplingError('running supports one through five loops')
        if not np.isfinite(self.max_alpha) or not 0 < self.max_alpha <= 1:
            raise StrongCouplingError('max_alpha must lie in (0,1]')
        if not np.isfinite(self.rtol) or not 1e-13 <= self.rtol <= 1e-7:
            raise StrongCouplingError('rtol must lie between 1e-13 and 1e-7')

    @property
    def coefficients(self):
        return PerturbativeBetaFunction(self.nf,scheme=PerturbativeScheme.MSbar).alpha_coefficients[:self.loops]

    def _positive_beta(self, alpha):
        return alpha**2 * np.polynomial.polynomial.polyval(alpha, self.coefficients)

    def _check_alpha(self, alpha):
        positive(alpha, 'alpha_s')
        if float(gv.mean(alpha)) > self.max_alpha:
            raise StrongCouplingError('alpha_s exceeds the declared perturbative domain')

    def _log_ratio_mean(self, alpha):
        b = (*self.coefficients, *(0. for _ in range(5-self.loops)))
        b0, b1 = b[:2]
        def integrand(x):
            h = b[2] + x*(b[3] + x*b[4])
            p = b0 + b1*x + x*x*h
            return ((b0-b1*x)*h-b1*b1)/(2*b0*b0*p)
        integral, error = quad(integrand, 0., alpha, epsabs=self.rtol, epsrel=self.rtol)
        if error > 10*self.rtol*max(1., abs(integral)):
            raise StrongCouplingError('Lambda integral did not meet its tolerance')
        return 1/(2*b0*alpha) + b1/(2*b0*b0)*math.log(b0*alpha) + integral

    def log_mu_over_lambda(self, alpha):
        """Canonical subtracted beta integral and its exact local derivative."""
        self._check_alpha(alpha)
        a = float(gv.mean(alpha))
        return self._log_ratio_mean(a) - (alpha-a)/(2*self._positive_beta(a))

    def alpha_from_lambda(self, lambda_gev, mu_gev):
        positive(lambda_gev, 'Lambda [GeV]'); positive(mu_gev, 'mu [GeV]')
        ratio = gv.log(mu_gev/lambda_gev)
        target = float(gv.mean(ratio))
        if target <= self._log_ratio_mean(self.max_alpha):
            raise StrongCouplingError('Lambda/mu requires a coupling outside the perturbative domain')
        a = brentq(lambda x: self._log_ratio_mean(x)-target,
                   1e-9, self.max_alpha, xtol=1e-14, rtol=1e-14)
        # Implicit differentiation retains the input GVar ancestry exactly.
        return a - 2*self._positive_beta(a)*(ratio-target)

    def lambda_from_alpha(self, alpha, mu_gev):
        positive(mu_gev, 'mu [GeV]')
        return mu_gev*gv.exp(-self.log_mu_over_lambda(alpha))

    def _evolution(self, alpha, mu):
        self._check_alpha(alpha); positive(mu, 'mu [GeV]')
        return qcd.Alpha_s(alpha, mu, self.nf, beta_msb=self.coefficients,
                           maxalpha=self.max_alpha, order=60, rtol=self.rtol)

    def evolve(self, alpha, mu_from_gev, mu_to_gev):
        """Independent differential-equation evolution using Lepage's library."""
        positive(mu_to_gev, 'target mu [GeV]')
        # Check the endpoint before calling an ODE which could cross its pole.
        endpoint = self.alpha_from_lambda(self.lambda_from_alpha(alpha, mu_from_gev), mu_to_gev)
        answer = self._evolution(alpha, mu_from_gev).exact(mu_to_gev)
        self._check_alpha(answer)
        if abs(float(gv.mean(answer-endpoint))) > 30*self.rtol:
            raise StrongCouplingError('running ODE and Lambda integral disagree')
        return answer


def match_bottom_coupling(alpha4, mb_mb_gev, *, loops=5, scale_ratio=1., rtol=1e-10):
    """Invert alpha4 = alpha5*zeta_g^2 at mu = scale_ratio*m_b(m_b).

    N-loop running uses (N-1)-loop matching. At varied matching scales the
    five-flavour MSbar mass is RUN to mu before evaluating zeta_g^2.
    The uncertainty of the implicit solution includes that mass running.
    """
    running = MSbarRunning(5, loops, rtol=rtol)
    running._check_alpha(alpha4); positive(mb_mb_gev, 'm_b(m_b) [GeV]')
    if not np.isfinite(scale_ratio) or not .5 <= scale_ratio <= 2:
        raise StrongCouplingError('bottom matching scale ratio must lie in [0.5,2]')

    def residual(a5, a4, mb):
        mu = scale_ratio*mb
        if scale_ratio == 1 or loops == 1:
            mass = mb
        else:
            evolution = running._evolution(a5, mu)
            # For upward running mb -> mu, the mass uses the same nf=5 alpha.
            mass = qcd.M_msb(mb, mb, evolution,
                            gamma_msb=qcd.GAMMA_MSB(5)[:loops], order=60, rtol=rtol)(mu)
        zeta = qcd.ZETA2_G_MSB(5, mass, mu)[:loops-1]
        return a5*(1 + sum(z*a5**(i+1) for i, z in enumerate(zeta))) - a4

    a4, mb = float(gv.mean(alpha4)), float(gv.mean(mb_mb_gev))
    # The weak-coupling root is bracketed locally: do not probe large-coupling
    # branches which could make the intermediate mass evolution singular.
    lo, hi = .75*a4, min(1.25*a4, running.max_alpha)
    f = lambda a: float(residual(a, a4, mb))
    try:
        a = brentq(f, lo, hi, xtol=1e-14, rtol=1e-14)
    except ValueError as error:
        raise StrongCouplingError('no perturbative bottom matching root in the local bracket') from error
    h = a*1e-4
    derivative = (f(a-2*h)-8*f(a-h)+8*f(a+h)-f(a+2*h))/(12*h)
    if not np.isfinite(derivative) or derivative <= 0:
        raise StrongCouplingError('bottom matching root has an invalid derivative')
    shift = residual(a, alpha4, mb_mb_gev)
    return a - (shift-float(gv.mean(shift)))/derivative


def match_bottom_lambda(lambda4_gev, mb_mb_gev, *, loops=5):
    """Direct asymptotic Lambda4 -> Lambda5 relation at m_b(m_b).

    RunDec Eq. (35), five-loop extension from CRunDec 3.1 DecLambdaUp.
    Terms have powers L, log L, 1/L, 1/L^2, 1/L^3, with
    L=log((m_b(m_b)/Lambda4)^2). This route is distinct from coupling
    matching plus exact integration of the truncated beta function.
    """
    MSbarRunning(4, loops)
    positive(lambda4_gev, 'Lambda4 [GeV]'); positive(mb_mb_gev, 'm_b(m_b) [GeV]')
    if float(gv.mean(lambda4_gev)) >= float(gv.mean(mb_mb_gev)):
        raise StrongCouplingError('direct Lambda matching requires Lambda4 < m_b')
    # RunDec uses alpha/pi; normalize its beta coefficients explicitly.
    powers = np.pi**np.arange(1, 6)
    high, low = (np.asarray(MSbarRunning(nf).coefficients)*powers for nf in (5,4))
    b, p = high/high[0], low/low[0]
    # At mu=m_b, the coefficient of alpha vanishes. Convert alpha powers
    # to the alpha/pi convention of the analytic Lambda relation.
    c2, c3, c4 = qcd.ZETA2_G_MSB(5, 1., 1.)[1:]*np.pi**np.arange(2, 5)
    L = 2*gv.log(mb_mb_gev/lambda4_gev); l = gv.log(L)
    terms = [L*(high[0]-low[0]),
             (b[1]-p[1])*l-b[1]*math.log(high[0]/low[0]),
             (-c2+p[2]-b[2]-p[1]**2+b[1]**2+l*p[1]*(b[1]-p[1]))/(low[0]*L),
             (-c3+(p[3]-b[3])/2+b[1]*(b[2]-p[2]+c2)-b[1]**3/2
              -p[1]*(b[1]**2-b[2]+p[2]-c2)*l
              -b[1]*p[1]**2*(l*l/2-l-1)+p[1]**3*(l*l-1)/2)/(low[0]*L)**2,
             (-c4+(p[4]-b[4])/3-p[1]*p[3]/6+b[1]*(2*b[3]/3-p[3]/2+c3)
              -c2*c2+(b[2]-p[2])*(b[2]/3-2*p[2]/3+c2)
              -b[1]**2*(b[2]-p[2]+c2)+b[1]**4/3
              +p[1]*l*(b[1]**3-2*b[1]*(b[2]-p[2]+c2)+b[3]-p[3]+2*c3)
              +p[1]**2*(b[1]**2-b[2]+p[2]-c2)*(l*l-l-1)
              +p[1]**3*b[1]*(l**3/3-3*l*l/2-l+.5)
              -p[1]**4*(l**3/3-l*l/2-l-1/6))/(low[0]*L)**3]
    return lambda4_gev*gv.exp(sum(terms[:loops])/(2*high[0]))
