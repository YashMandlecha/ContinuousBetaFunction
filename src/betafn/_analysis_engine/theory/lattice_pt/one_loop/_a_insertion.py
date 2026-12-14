# Ported from agent A's lattice_pt/archive/research_2026-10-29/A-gauge-nspt/exact/{allt_radial,assemble_A_allt4,
# a_insertion_all_t}.py, 2026-10-30. Method and validation: that directory, ALL_T_INSERTION.md.
"""All-t gauge self-energy insertion E1_A(t) (agent A).

E1_A(t) = int_0^Uw wt(u) [C(u) + Q(u)] e^{-2tu} u du/(16 pi^2) + sum_L c_L (1 - wt) W_L, u = phat^2:
  wt = (1 - (u/Uw)^j)^m; C = (1 - u/UC)^MC sum_k u^k (a_k ln u + b_k), transformed exactly through
  G(s, e; t, U) = int_0^U u^s ln^e(u) e^{-2tu} du = U^(s+1) [ln^e-part of] 1F1(s+1; s+2; -2tU)/(s+1)
  (DLMF 13.4.1 Euler integral; the ln u part is its s-derivative); Q = cubic pieces in u (the first piece extended to
  u = 0), each integrated exactly against wt(u) u e^{-2tu} (product integration, Filon-type: L. N. G. Filon,
  Proc. R. Soc. Edinburgh 49 (1930) 38, doi:10.1017/S0370164600026262); the finite-L part is a geometric heat bank.
-t d/dt is exact (s -> s + 1, factor 2t)."""
from functools import lru_cache
from math import comb
import mpmath as mp
import numpy as np
from ._b_geometric_heat import GeometricHeat, OPS


@lru_cache(maxsize=None)
def G(s, e, t, U, dps=50):
    """int_0^U u^s ln^e(u) exp(-2 t u) du for e in {0, 1}, s > -1."""
    with mp.workdps(dps):
        U = mp.mpf(U); z = 2*mp.mpf(t)*U
        base = lambda ss: mp.hyp1f1(ss + 1, ss + 2, -z)/(ss + 1)
        if e == 0:
            return U**(s + 1)*base(mp.mpf(s))
        return U**(s + 1)*(mp.log(U)*base(mp.mpf(s)) + mp.diff(base, mp.mpf(s)))


def _G2(s, e, t, a, b):
    return G(s, e, t, b) - (G(s, e, t, a) if a > 0 else 0)


def _wt(Uw, j, m):
    return {j*i: comb(m, i)*(-1)**i/Uw**(j*i) for i in range(m + 1)}


class Insertion:
    """E1 from an agent-A all-t package: compact counterterm + IV radial remainder + finite-L heat bank.

    The IV radial remainder is either 'remainder' (cubic pieces, product integration; gauge insertion, schema
    A-insertion-all-t/2) or 'point_masses' (u_i, m_i) with m_i = quadrature weight x wt(u_i) Q(u_i) u_i/(16 pi^2)
    (Gauss-Legendre in v, u = (1 - v)^4; per-flavour HISQ insertion, schema A-fermion-all-t/1)."""

    def __init__(self, package):
        self.heat = GeometricHeat(package['finite_segments'])
        self.cc = {o: {tuple(map(int, k.split(','))): float(v) for k, v in package['counterterm'][o].items()} for o in OPS}
        self.rem = ({o: (np.asarray(package['remainder'][o]['x'], float), np.asarray(package['remainder'][o]['c'], float))
                     for o in OPS} if 'remainder' in package else None)
        self.masses = ({o: np.asarray(package['point_masses'][o], float) for o in OPS} if 'point_masses' in package else None)
        self.Uw, self.j, self.m = package['partition']
        self.UC, self.MC = package['counterterm_cutoff']

    def _counterterm(self, cc, t):
        w = _wt(self.Uw, self.j, self.m); T = mp.mpf(0); B = mp.mpf(0)
        with mp.workdps(50):
            for (k, e), c in cc.items():
                if c == 0:
                    continue
                for l in range(self.MC + 1):
                    cl = comb(self.MC, l)*(-1/mp.mpf(self.UC))**l
                    for pw, ci in w.items():
                        f = mp.mpf(c)*cl*ci; s = k + l + pw + 1
                        T += f*G(s, e, float(t), self.Uw); B += f*2*mp.mpf(t)*G(s + 1, e, float(t), self.Uw)
        return T, B

    def _remainder(self, x, C, t):
        w = _wt(self.Uw, self.j, self.m); T = mp.mpf(0); B = mp.mpf(0)
        with mp.workdps(50):
            for i in range(len(x) - 1):
                a, b = float(x[i]), float(x[i + 1]); lo = 0. if i == 0 else a
                d = {}
                for q in range(4):
                    for r in range(q + 1):
                        d[r] = d.get(r, 0) + C[3 - q, i]*comb(q, r)*(-a)**(q - r)
                for r, dr in d.items():
                    for pw, ci in w.items():
                        f = mp.mpf(dr)*ci; s = r + pw + 1
                        T += f*_G2(s, 0, float(t), lo, b); B += f*2*mp.mpf(t)*_G2(s + 1, 0, float(t), lo, b)
        return T, B

    @lru_cache(maxsize=4096)
    def scaled_energy(self, t):
        """Rows [t^2 E1_A, t^2 (-t E1_A')], columns p, c, s (run_pg normalization)."""
        F, BF = self.heat.scaled_energy(float(t)); n = 16*mp.pi**2; out = ([], [])
        for i, o in enumerate(OPS):
            T1, B1 = self._counterterm(self.cc[o], t)
            T2, B2 = self._remainder(*self.rem[o], t) if self.rem is not None else (0, 0)
            e = np.longdouble(F[i]) + np.longdouble(mp.nstr(t*t*(T1 + T2)/n, 30))
            b = np.longdouble(BF[i]) + np.longdouble(mp.nstr(t*t*(B1 + B2)/n, 30))
            if self.masses is not None:                          # point masses already include u/(16 pi^2)
                u, m = self.masses[o][:, 0], self.masses[o][:, 1]
                heat = np.exp(-2*t*u)
                e += np.longdouble(t*t*np.sum(m*heat)); b += np.longdouble(t*t*np.sum(m*2*t*u*heat))
            out[0].append(e); out[1].append(b)
        return np.array(out, dtype=np.longdouble)
