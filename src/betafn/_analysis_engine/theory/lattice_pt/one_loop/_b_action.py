# Ported verbatim (imports adapted, modules merged) from agent B's lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/
#   nested_action_heat.py (sha256 80cb7d20a2bd529c), action_outer_control.py (3bdb527b645af24d),
#   action_residual_profile_heat.py (fc39eef0a63e4272), flow_soft_profile_reference.transforms (737fc85e0f222afd),
#   load_action_handoff.NormalizedActionFlow (8166238da581a594), 2026-10-31.
# Action-cubic inner sources: agent A (lattice_pt/archive/research_2026-10-29/A-gauge-nspt/exact/cubic_action_run.py); outer assembly:
# action_outer_closure.py there. Derivations: B's DETERMINISTIC_FLOW_ASSEMBLY.md and the module docstrings below.
"""Action-cubic flow component (raw minus m16 U4 coarea counter) with exact compact coarea addback and the exact
compact external-pole control, derived by agent B, 2026-10-31.

E(t) = sum_outer w_p int_q (raw - counter) exp(-t nu) [geometric moment bank] + exact CompactRate addback of the
coarea counter; the controlled form subtracts H_res(t) exp(-t u)/(u J_h) at every IR outer node and adds the exact
compact radial integral of phi(u) = (1 - u^4)^16 (coefficient one: only the external pole is controlled).
No t interpolation and no query-time momentum integration."""
from functools import lru_cache
from math import comb
import mpmath as mp
import numpy as np
from ._b_geometric_heat import GeometricHeat
from ._b_compact_rate import CompactRate
LD = np.longdouble


def _H(n, z):
    return mp.gammainc(n + 1, 0, z)/z**(n + 1)


def _transforms_J(z, m=16):
    cs = [(-1)**j*comb(m, j) for j in range(m + 1)]
    return [mp.fsum(c*_H(4*j + k, z) for j, c in enumerate(cs)) for k in range(3)]


class NestedActionCubic:
    def __init__(self, bank, U=4., degree=16):
        self.measure = GeometricHeat(bank['segments']); self.reference = []
        with mp.workdps(70):
            l = mp.log(mp.mpf(4)/3); pi = mp.pi; c0 = -27*l/(256*pi**4)
            c2 = ((13 - 54*l)/(4096*pi**4), 3*(1 + 12*l)/(4096*pi**4), 7*(7 - 36*l)/(12288*pi**4))
            for c in c2:
                self.reference.append((CompactRate(mp.nstr(c0, 65), 1, U, degree),
                                       CompactRate(mp.nstr(c + degree*c0/mp.mpf(U), 65), 2, U, degree)))

    @lru_cache(maxsize=1024)
    def scaled_energy(self, t):
        body = np.asarray(self.measure.scaled_energy(t))
        return body + np.array([sum(np.asarray(f.scaled_energy(t)) for f in pair) for pair in self.reference]).T


class ActionResidualProfile:
    """H_res(t) = int_BZ [A_lat(q) - A_coarea(q)] exp(-2t phat_q^2): UV lattice bank, negative coarea UV and full IR."""
    def __init__(self, latticeUV, coareaUV, ir):
        self.bank = GeometricHeat(latticeUV['bank']['segments'])
        with mp.workdps(75):
            self.points = tuple((mp.mpf(r['rate']), tuple(sign*mp.mpf(a) for a in r['mass']))
                                for data, sign in ((ir, 1), (coareaUV, -1)) for r in data['points'])

    @lru_cache(maxsize=1024)
    def evaluate(self, t):
        if not np.isfinite(t) or t <= 0: raise ValueError('Require finite positive t')
        with mp.workdps(75):
            tt = mp.mpf(float(t)); out = [[mp.mpf(0) for _ in range(3)] for _ in range(2)]
            for a, vectors in self.bank.rows:
                tc = tt*3*a/2; z = tt*a/2; heat = mp.exp(-tc)
                for i, coeff in enumerate(vectors):
                    value = coeff[-1]; prime = mp.mpf(0)
                    for c in reversed(coeff[:-1]): prime = prime*z + value; value = value*z + c
                    out[0][i] += heat*value; out[1][i] += heat*(tc*value - z*prime)
            for rate, mass in self.points:
                z = tt*rate; heat = mp.exp(-z)
                for i, m in enumerate(mass): out[0][i] += m*heat; out[1][i] += m*z*heat
            smallest = mp.mpf(str(np.finfo(LD).smallest_subnormal))
            return np.array([[LD(0) if abs(v) < smallest/2 else LD(mp.nstr(v, 70)) for v in row] for row in out])


class CompactOuterPoleCorrection:
    def __init__(self, points):
        with mp.workdps(70):
            self.points = tuple((mp.mpf(str(p['u'])), mp.mpf(p['mass'])) for p in points)
        if any(not (0 < u <= 1) or not mp.isfinite(w) for u, w in self.points):
            raise ValueError('Invalid complete IR pole rule')

    @lru_cache(maxsize=1024)
    def scaled_energy(self, t):
        if not np.isfinite(t) or t <= 0: raise ValueError('Require finite positive t')
        with mp.workdps(70):
            tt = mp.mpf(float(t)); J = _transforms_J(tt, 16)
            value = [tt*tt*J[0]/(16*mp.pi**2), tt**3*J[1]/(16*mp.pi**2)]
            for u, mass in self.points:
                z = tt*u; heat = tt*tt*mass/u*mp.exp(-z)
                value[0] -= heat; value[1] -= z*heat
            return np.array([LD(mp.nstr(v, 65)) for v in value])


class ActionSoftControlledFlow(NestedActionCubic):
    def __init__(self, bank, residual_profile, counter_points, U=4., degree=16):
        super().__init__(bank, U, degree)
        self.profile = residual_profile; self.correction = CompactOuterPoleCorrection(counter_points)

    @lru_cache(maxsize=1024)
    def scaled_energy(self, t):
        body = super().scaled_energy(t); K, BK = self.correction.scaled_energy(t); H, BH = self.profile.evaluate(t)
        return body + np.array((K*H, BK*H + K*BH))


def action_component(package, controlled=True):
    """Raw (t^2 E, t^2 [-t E']) evaluator [2, 3 ops] of a 'B-action-handoff-measures/1' package."""
    if package['schema'] != 'B-action-handoff-measures/1' or not package['all_positive_outer_nodes_retained']:
        raise ValueError('Require a complete action handoff package')
    if not controlled: return NestedActionCubic(package['action_bank'], **package['action_counter'])
    d = package['soft_counter']
    if d['external_pole_coefficient'] != 1: raise ValueError('This control acts only on the external pole')
    p = d['profile']
    return ActionSoftControlledFlow(package['action_bank'], ActionResidualProfile(p['latticeUV'], p['coareaUV'], p['IR']),
                                    d['counter_points'], **package['action_counter'])
