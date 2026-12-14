"""One-loop lattice artifact of the gradient-flow coupling at g^2 = 0, evaluated using analytic transforms of spectral moment estimates.

Definitions (lattice_pt/archive/research_2026-10-29). At fixed t/a^2 the GF coupling g^2 = g0^2 (1 + X1 g0^2 + ...), with
X1 = E1/E0 the ratio of the one-loop to the tree-level coefficient of <E> and X1 = X1_gauge + nf X1_f (X1_f per flavour;
one unrooted HISQ field is nf = 4; for other nf the per-flavour piece is scaled, i.e. rooting is assumed). Then

    beta/g^4 |_{g^2 -> 0} = -b0(nf) + Delta(t/a^2),    Delta = -t dX1/dt + b0(nf),    b0 = (11 - 2 nf/3)/(16 pi^2),

so Delta -> 0 in the continuum (t/a^2 -> infinity).

Representation (toolkit choice; derivation by agents A and B with Curtis Peterson). Every
piece of E0 and E1 is a Laplace transform t^n int_0^Lam R(nu) exp(-t nu) dnu of a t-independent signed measure R (all
flow-time dependence enters through heat factors). With y = 2 nu/Lam - 1 and z = t Lam/2, the Jacobi-Anger expansion
(DLMF 10.35.2: exp(z cos theta) = I_0(z) + 2 sum_k I_k(z) cos(k theta), with cos theta = -y) gives the exact series

    int R(nu) exp(-t nu) dnu = sum_k (2 - delta_k0) (-1)^k e^{-z} I_k(z) mu_k,   mu_k = int R(nu) T_k(y) dnu,

so each piece is a finite table of t-independent constants (Chebyshev moments) times Bessel functions; d/dt is exact
via I_k' = (I_{k-1} + I_{k+1})/2. Truncation after K moments is bounded by |R|_TV sum_{k>K} 2 e^{-z} I_k(z).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from functools import lru_cache
import mpmath as mp


def _bessel_tail(z,n):
    return 2*mp.exp(n*n/(mp.sqrt(z*z+n*n)+z)-n*mp.asinh(n/z))

def _scaled_bessel_sequence(z,K,digits=65,max_start=20000):
    """MP P0..PK and start-error metadata. Fallback is direct Bessel evaluation."""
    z=mp.mpf(z)
    if z<0 or not mp.isfinite(z):raise ValueError('Finite z>=0 required')
    extra=max(0,int(mp.log10(z))-20) if z else 0
    with mp.workdps(digits+extra):
        if not z:
            return tuple(mp.mpf(int(k==0)) for k in range(K+1)),dict(method='exact zero',start=0,error_bound='0')
        estimate=mp.sqrt(2*z*(digits+10)*mp.log(10))
        if estimate>max_start or K+2>max_start:
            factor=mp.exp(-z)
            result=tuple(factor*mp.besseli(k,z) for k in range(K+1))
            return result,dict(method='direct high-precision Bessel fallback',start=None,error_bound=None)
        M=max(K+2,int(mp.ceil(estimate)))
        target=mp.power(10,-(digits-15))
        while True:
            tail=_bessel_tail(z,M)
            if tail<target/(10*(M+2)):break
            M+=1
            if M>max_start:raise ArithmeticError('Miller start budget exhausted')
        vals=[mp.mpf(0)]*(M+1)
        vals[M-1]=mp.mpf(1)
        for k in range(M-1,0,-1):
            vals[k-1]=vals[k+1]+2*k/z*vals[k]
        norm=vals[0]+2*mp.fsum(vals[1:M])
        result=tuple(vals[k]/norm for k in range(K+1))
        bound=(M+mp.mpf('1.5'))*tail/(1-(M+1)*tail)
        return result,dict(method='bounded Miller backward recurrence',start=M,
                           error_bound=mp.nstr(bound,30),precision_digits=digits+extra)

@lru_cache(maxsize=2048)
def _coefficient_table(t: float, support: float, capacity: int):
    """Stable coefficient tables, using bounded Miller backward recurrence.

    DLMF10.29.1,3.6(iii); B's explicit start bound and independent validation
    are in lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/.
    Exact-argument caching is not interpolation. A larger bounded cache avoids
    recomputing tables when tree and numerator moment counts differ.
    """
    with mp.workdps(65):
        z = mp.mpf(t)*mp.mpf(support)/2
        values, _ = _scaled_bessel_sequence(z, capacity)
        a, da = [], []
        for k in range(capacity):
            sign = (1 if k == 0 else 2)*(-1)**k
            a.append(np.longdouble(mp.nstr(sign*values[k], 55)))
            derivative = sign*((values[abs(k-1)] + values[k+1])/2 - values[k])
            da.append(np.longdouble(mp.nstr(derivative, 55)))
    a, da = np.asarray(a), np.asarray(da)
    a.flags.writeable = False
    da.flags.writeable = False
    return a, da


class OneLoopArtifactError(ValueError):
    pass


@dataclass(frozen=True)
class LaplaceMoments:
    """t^power * int_0^support R(nu) exp(-t nu) dnu from Chebyshev moments of R."""
    moments: tuple[float, ...]
    support: float
    power: int = 0
    moment_error: tuple[float, ...] | None = None    # declared per-moment numerical uncertainty (not an SD)

    def __post_init__(self) -> None:
        moments = tuple(float(m) for m in self.moments)
        if len(moments) < 2 or not np.all(np.isfinite(moments)):
            raise OneLoopArtifactError('need at least two finite moments')
        if not (np.isfinite(self.support) and self.support > 0):
            raise OneLoopArtifactError('support must be positive and finite')
        if int(self.power) != self.power or self.power < 0:
            raise OneLoopArtifactError('power must be a non-negative integer')
        object.__setattr__(self, 'moments', moments)
        if self.moment_error is not None:
            err = tuple(float(e) for e in self.moment_error)
            if len(err) != len(moments) or not np.all(np.isfinite(err)) or min(err) < 0:
                raise OneLoopArtifactError('moment_error needs one finite non-negative value per moment')
            object.__setattr__(self, 'moment_error', err)

    def _series(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        if np.any(~np.isfinite(t)) or np.any(t < 0):
            raise OneLoopArtifactError('flow times must be finite and non-negative')
        count = len(self.moments)
        capacity = 128*((count + 127)//128)
        tables = [_coefficient_table(float(tt), float(self.support), capacity) for tt in t]
        return (t.astype(np.longdouble),
                np.stack([a[:count] for a, _ in tables]),
                np.stack([da[:count] for _, da in tables]))

    def value(self, t) -> np.ndarray:
        t, a, _ = self._series(t)
        return np.asarray(t**self.power*(a @ np.asarray(self.moments)), dtype=float)

    def derivative(self, t) -> np.ndarray:
        t, a, da = self._series(t)
        mu = np.asarray(self.moments)
        base, dbase = a @ mu, (da @ mu)*self.support/2
        result = dbase if self.power == 0 else self.power*t**(self.power - 1)*base + t**self.power*dbase
        return np.asarray(result, dtype=float)

    def truncation_bound(self, t, total_variation: float) -> np.ndarray:
        """Rigorous |exact - series| <= total_variation * t^power * P(|S| > K), S ~ Skellam(z/2, z/2).

        sum_{k>K} 2 e^{-z} I_k(z) = P(|S| > K) because e^{-z} I_k(z) is the Skellam(z/2, z/2) probability mass
        (generating function DLMF 10.35.1 at t -> e^s); the Chernoff bound at the optimal sinh s = n/z gives
        P(|S| >= n) <= 2 exp[n^2/(sqrt(z^2 + n^2) + z) - n asinh(n/z)], n = K + 1 (closed form, no truncated sum).
        Derivation by agent B (lattice_pt/archive/research_2026-10-29/B-fermion-lpt/all_t/exact_moments.py)."""
        t = np.atleast_1d(np.asarray(t, float))
        n = len(self.moments)
        z = t*self.support/2
        with np.errstate(divide='ignore', invalid='ignore'):
            expo = n*n/(np.sqrt(z*z + n*n) + z) - n*np.arcsinh(n/np.where(z > 0, z, 1.))
        tail = np.where(z > 0, np.minimum(1., 2*np.exp(expo)), 0.)
        return total_variation*tail*t**self.power

    def moment_uncertainty(self, t) -> np.ndarray:
        """sum_k |a_k(t)| * moment_error_k (linear, conservative); NaN (unknown, never zero) if no errors were declared."""
        if self.moment_error is None:
            return np.full(np.size(t), np.nan)
        t, a, _ = self._series(t)
        return np.asarray(t**self.power*(np.abs(a) @ np.asarray(self.moment_error)), dtype=float)


def _pieces(entries) -> tuple[LaplaceMoments, ...]:
    return tuple(LaplaceMoments(tuple(e['moments']), float(e['support']), int(e.get('power', 0)),
                                tuple(e['moment_error']) if e.get('moment_error') is not None else None) for e in entries)


@dataclass(frozen=True)
class LatticeOneLoopArtifact:
    """Delta(t/a^2) and X1(t/a^2) for one lattice discretization, per energy-density operator.

    ``tree``: operator -> LaplaceMoments of E0; ``gauge``/``fermion``: operator -> pieces of E1 (fermion per flavour),
    all in one common normalization (E0 and E1 per g0^2)."""
    tree: dict
    gauge: dict
    fermion: dict
    discretization: str = ''
    source: str = ''
    ready: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def operators(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.tree) & set(self.gauge) & set(self.fermion)))

    @staticmethod
    def b0(nf: float) -> float:
        return (11 - 2*nf/3)/(16*np.pi**2)

    def _check(self, op: str) -> None:
        if op not in self.operators:
            raise OneLoopArtifactError(f'no complete one-loop data for operator {op!r} (have {self.operators})')

    def x1(self, t, op: str, nf: float) -> tuple[np.ndarray, np.ndarray]:
        """(X1, -t dX1/dt) from stored moment estimates; integration and truncation errors remain."""
        self._check(op)
        num = tuple(self.gauge[op]) + tuple(self.fermion[op])
        weights = (1.,)*len(self.gauge[op]) + (float(nf),)*len(self.fermion[op])
        t = np.atleast_1d(np.asarray(t, float))
        N = sum(w*p.value(t) for w, p in zip(weights, num)); dN = sum(w*p.derivative(t) for w, p in zip(weights, num))
        D, dD = self.tree[op].value(t), self.tree[op].derivative(t)
        X = N/D
        return X, -t*(dN/D - X*dD/D)

    def delta(self, t, op: str, nf: float) -> np.ndarray:
        """Delta(t/a^2) = beta/g^4|_{g^2=0} + b0(nf)."""
        return self.x1(t, op, nf)[1] + self.b0(nf)

    @classmethod
    def from_json(cls, path) -> 'LatticeOneLoopArtifact':
        data = json.loads(Path(path).read_text())
        for key in ('tree', 'gauge', 'fermion'):
            if key not in data:
                raise OneLoopArtifactError(f'missing {key!r} section')
        return cls({op: _pieces([e])[0] for op, e in data['tree'].items()},
                   {op: _pieces(v) for op, v in data['gauge'].items()},
                   {op: _pieces(v) for op, v in data['fermion'].items()},
                   data.get('discretization', ''), data.get('source', ''), bool(data.get('ready', False)),
                   tuple(data.get('notes', ())))
