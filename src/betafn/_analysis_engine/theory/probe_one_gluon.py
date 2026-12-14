"""One-gluon (order g0^2) lattice coefficient of the static probe heat traces, infinite volume.

The static probes of coupling_schemes measure heat traces A(tau) = (1/(N V)) Tr exp(2 tau P[U]) on unflowed links:
the scalar P = covariant one-link Laplacian on thin links, and the staggered P = D^2 with QEX's massless stagD on
nHYP-smeared links. With A^0 the free value (infinite_free_moments),

    ln(A/A^0)(tau) = g0^2 a(tau) + O(g0^4),

and a(tau) is the analogue of the tree-level normalization of t^2 E: the first order at which the gauge field enters.
It determines the lattice coefficients of the two couplings at that order,

    Dirac:   gamma_psi = (1/2) g0^2 tau a'(tau) + O(g0^4)        (continuum: tau a' -> 3 C_F/(4 pi^2) = 2 gamma_0),
    scalar:  D^0 - D   = -2 g0^2 tau^2 a''(tau) + O(g0^4)        (continuum: tau^2 a'' -> -3 C_F/(8 pi^2)),

and tree_level_factor returns their ratios to the continuum coefficients, c(tau) -> 1 as tau -> infinity.

Derivation (Feynman gauge, <A^a_mu A^b_nu>(k) = delta^ab delta_mu,nu / khat^2, khat = 2 sin(k/2); link-midpoint
momenta; U = exp(i g0 A)): second-order Duhamel expansion of Tr exp(T P), T = 2 tau, gives a tadpole
T Tr(<P_2> e^{T P_0}) and an exchange (T^2/2) int_0^1 ds Tr(P_1 e^{s T P_0} P_1 e^{(1-s) T P_0}).
  scalar   vertex  P_1: p -> p + k,  -2 g0 sin(p_mu + k_mu/2) A_mu(k);   <P_2> = -g0^2 C_F Z_0 sum_mu cos p_mu
  staggered D^2 = sum_mu D_mu^2 + sum_{mu<nu} {D_mu, D_nu}:
    two-link  P_1: p -> p + k,  -g0 cos(k_mu/2) sin(2 p_mu + k_mu) B_mu(k);
              <P_2> = -g0^2 C_F sum_mu cos(2 p_mu) int_k cos^2(k_mu/2) G_mu,mu(k)
    sigma.F   P_1: p -> p + k + pi_munu,  g0 F_munu(k) cos(p_mu + k_mu/2) cos(p_nu + k_nu/2),
              F_munu = khat_mu B_nu - khat_nu B_mu, pi_munu the momentum of eta_mu eta_nu (the free eigenvalue
              sum_mu sin^2 p_mu is invariant under it; its tadpole vanishes)
  B = H(k) A is the nHYP-smeared field to linear order (QEX hypsmear: alpha1 innermost; the projection does not act
  at linear order, and the second-order smeared field has no colour-singlet expectation), G = H H^T / khat^2.
The p-integrals are products of one-dimensional Bessel-function integrals (z = c T R, R^2 = 1 - 4 s (1-s) sin^2,
c = 2 scalar, 1/2 staggered). 1/khat^2 = int_0^inf d alpha exp(-alpha khat^2) makes the k-integral a sum over the
monomials of the numerator (a polynomial in khat_0..khat_3) of products of one-dimensional integrals, done by Fourier
series against exp(-2 alpha) I_m(2 alpha). Tadpole and exchange share the alpha integrand, whose k -> 0 parts cancel
(gauge invariance). Derivatives in tau are carried exactly (forward-mode jets); nothing is fitted or tabulated.

Quadrature: u = ln alpha in [-14, 17] step 0.35 (trapezoid, analytic integrand; the part below alpha = e^-14 as an end
weight), s by tanh-sinh on s <= 1/2 (symmetric integrand; step 0.05, |t| <= 3.2: the s-integrand has endpoint
layers of width ~1/T, and step 0.1 fails above tau ~ 15), 256 Fourier points for tau <= 30, 512 for tau <= 60, 2048
beyond. Against a refined quadrature (u in [-20, 18] step 0.2, s step 0.025 on |t| <= 4, 2048 points) c(tau) changes
by at most 4e-7 absolute on 0.05 <= tau <= 100 (tests/test_probe_one_gluon.py holds the tolerance 1e-6). Checks:
the finite-lattice momentum sums converge to it as L^-4; small tau, staggered: a/tau^2 -> 6 (1 - P_smeared)/g0^2
(the sigma.F term, 1 - P the one-gluon plaquette of the smeared links); large tau: c -> 1.
"""
from __future__ import annotations

from functools import lru_cache
from math import factorial

import numpy as np
from scipy.special import ive

from ..core.errors import ConfigurationError

QEX_NHYP = (0.4, 0.5, 0.5)          # (alpha1, alpha2, alpha3), alpha1 the innermost level (QEX hypsmear)


# ---------------------------------------------------------------- numerator polynomials in khat_0 .. khat_3
def _padd(*polys):
    out: dict = {}
    for poly in polys:
        for e, c in poly.items():
            out[e] = out.get(e, 0.0) + c
    return {e: c for e, c in out.items() if c != 0.0}


def _pmul(p, q):
    out: dict = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            e = tuple(a + b for a, b in zip(e1, e2))
            out[e] = out.get(e, 0.0) + c1 * c2
    return {e: c for e, c in out.items() if c != 0.0}


def _pscale(p, a):
    return {e: c * a for e, c in p.items()}


_ONE = {(0, 0, 0, 0): 1.0}


def _var(r):
    e = [0, 0, 0, 0]
    e[r] = 1
    return {tuple(e): 1.0}


def smeared_field_polynomials(smearing=QEX_NHYP):
    """H[mu][l] (B_mu = sum_l H[mu][l] A_l) as polynomials in khat; smearing None: thin links."""
    def vec(m):
        return [_ONE if l == m else {} for l in range(4)]

    def vadd(*vs):
        return [_padd(*[v[l] for v in vs]) for l in range(4)]

    def vmul(v, p):
        return [_pmul(x, p) for x in v]

    if smearing is None:
        return [vec(m) for m in range(4)]
    a1, a2, a3 = smearing
    k = [_var(r) for r in range(4)]
    k2 = [_pmul(x, x) for x in k]

    def staple(side, middle, n, m):
        # up + down staple in direction n of the direction-m link: (2 - khat_n^2) middle + khat_m khat_n side
        return vadd(vmul(middle, _padd({(0, 0, 0, 0): 2.0}, _pscale(k2[n], -1.0))), vmul(side, _pmul(k[m], k[n])))

    level1 = {(m, b): vadd(vmul(vec(m), {(0, 0, 0, 0): 1 - a1}), [_pscale(x, a1 / 2) for x in staple(vec(b), vec(m), b, m)])
              for m in range(4) for b in range(4) if b != m}
    level2 = {}
    for m in range(4):
        for n in range(4):
            if n == m:
                continue
            v = vmul(vec(m), {(0, 0, 0, 0): 1 - a2})
            for a in range(4):
                if a not in (m, n):
                    c = 6 - m - n - a
                    v = vadd(v, [_pscale(x, a2 / 4) for x in staple(level1[a, c], level1[m, c], a, m)])
            level2[m, n] = v
    rows = []
    for m in range(4):
        v = vmul(vec(m), {(0, 0, 0, 0): 1 - a3})
        for n in range(4):
            if n != m:
                v = vadd(v, [_pscale(x, a3 / 6) for x in staple(level2[n, m], level2[m, n], n, m)])
        rows.append(v)
    return rows


@lru_cache(maxsize=8)
def _staggered_terms(smearing):
    """Representative terms (isotropy) with multiplicities: (kind, multiplicity, per-direction types, exponents,
    coefficients)."""
    H = smeared_field_polynomials(smearing)
    k = [_var(r) for r in range(4)]
    G2 = [[_padd(*[_pmul(H[m][l], H[n][l]) for l in range(4)]) for n in range(4)] for m in range(4)]
    F01 = _padd(*[_pmul(x, x) for x in (_padd(_pmul(k[0], H[1][l]), _pscale(_pmul(k[1], H[0][l]), -1.0))
                                         for l in range(4))])

    def arrays(poly):
        return (np.array(list(poly.keys()), dtype=int).reshape(-1, 4), np.array(list(poly.values()), dtype=float))
    terms = [("tadpole", 4, ("Ec2", "E", "E", "E"), *arrays(G2[0][0])),
             ("exchange", 4, ("SS2", "P", "P", "P"), *arrays(G2[0][0])),
             ("exchange", 12, ("S1", "S1", "P", "P"), *arrays(G2[0][1])),
             ("exchange", 6, ("C", "C", "P", "P"), *arrays(F01))]
    return tuple(t for t in terms if len(t[4]))


# ---------------------------------------------------------------- jets (value, d/dT, d^2/dT^2)
class _Jet:
    __slots__ = ("v", "d1", "d2")

    def __init__(self, v, d1, d2):
        self.v, self.d1, self.d2 = v, d1, d2

    @staticmethod
    def constant(v):
        return _Jet(v, np.zeros_like(v), np.zeros_like(v))

    def __add__(self, o):
        return _Jet(self.v + o.v, self.d1 + o.d1, self.d2 + o.d2)

    def __mul__(self, o):
        if not isinstance(o, _Jet):
            return _Jet(self.v * o, self.d1 * o, self.d2 * o)
        return _Jet(self.v * o.v, self.d1 * o.v + self.v * o.d1, self.d2 * o.v + 2 * self.d1 * o.d1 + self.v * o.d2)

    def map(self, f):
        return _Jet(f(self.v), f(self.d1), f(self.d2))


def _log_itilde(m, z):
    """ln[I_m(z) / z^m], z >= 0 (series below 0.5)."""
    out = np.empty_like(z)
    small = z < 0.5
    zs = z[small]
    out[small] = np.log(sum((zs * zs / 4) ** j / (2 ** m * factorial(j) * factorial(m + j)) for j in range(14)))
    zl = z[~small]
    out[~small] = np.log(ive(m, zl)) + zl - m * np.log(zl)
    return out


def _bessel_jets(T, c, R2):
    """X_m = [I_m(z)/z^m] / I_0(c T), z = c T R, m = 0, 1, 2, as jets in T. With Y_m = Itilde_m(z)/I_0(cT) and
    r1 = I_1(cT)/I_0(cT): X_m' = c^2 R^2 T Y_{m+1} - c r1 Y_m,
    X_m'' = c^2 R^2 Y_{m+1} + c^4 R^4 T^2 Y_{m+2} - 2 c^3 r1 R^2 T Y_{m+1} + c^2 (2 r1^2 - 1 + r1/(cT)) Y_m."""
    x = c * T
    log_i0 = np.log(ive(0, x)) + x
    r1 = ive(1, x) / ive(0, x)
    z = x * np.sqrt(R2)
    Y = [np.exp(_log_itilde(m, z) - log_i0) for m in range(5)]
    q = 2 * r1 * r1 - 1 + r1 / x
    return [_Jet(Y[m], c * c * R2 * T * Y[m + 1] - c * r1 * Y[m],
                 c * c * R2 * Y[m + 1] + c ** 4 * R2 * R2 * T * T * Y[m + 2] - 2 * c ** 3 * r1 * R2 * T * Y[m + 1]
                 + c * c * q * Y[m]) for m in range(3)]


def _r1_jet(T, c):
    x = c * T
    r = ive(1, x) / ive(0, x)
    rx = 1 - r / x - r * r
    rxx = -rx / x + r / (x * x) - 2 * r * rx
    return _Jet(r, c * rx, c * c * rxx)


def _type_jets(T, s, k, staggered):
    """Per-direction p-integrals over the free one (shapes broadcast: T (n,1,1), s (1,ns,1), k (1,1,N))."""
    w = 2 * s - 1
    shape = np.broadcast_shapes(T.shape, s.shape, k.shape)
    one = np.ones(shape)
    Tj = _Jet(T * one, one, 0 * one)
    if staggered:
        R2 = (1 - 4 * s * (1 - s) * np.sin(k) ** 2) * one
        X0, X1, X2 = _bessel_jets(T, 0.5, R2)
        half = Tj * 0.5
        I1 = half * X1
        I2 = half * half * X2
        sk, ck = np.sin(k), np.cos(k)
        return {"P": X0,
                "C": (X0 + I1 * ck) * 0.5,
                "S1": I1 * (np.cos(k / 2) * (-w * sk)),
                "SS2": (X0 + I2 * (-(ck * ck - w * w * sk * sk))) * (0.5 * np.cos(k / 2) ** 2)}
    R2 = (1 - 4 * s * (1 - s) * np.sin(k / 2) ** 2) * one
    X0, _, X2 = _bessel_jets(T, 2.0, R2)
    two = Tj * 2.0
    I2 = two * two * X2
    return {"P": X0, "SS": (X0 + I2 * (-(np.cos(k / 2) ** 2 - w * w * np.sin(k / 2) ** 2))) * 0.5}


class _Quadrature:
    """alpha: trapezoid in u = ln alpha on [u0, u1]; the integrand is smooth at alpha = 0, so int_0^{alpha_0} is
    alpha_0 F(alpha_0) + O(alpha_0^2), added as an end weight. s: tanh-sinh nodes on s <= 1/2 with doubled weights
    (the s-integrand is symmetric under s -> 1 - s: every type function depends on s(1-s) and (2s-1)^2, except S1,
    odd in 2s-1, which enters squared)."""

    def __init__(self, fourier_points=512, u=(-14.0, 17.0), u_step=0.35, s_step=0.05, s_range=3.2):
        self.alpha = np.exp(np.arange(u[0], u[1] + u_step / 2, u_step))
        self.alpha_weights = u_step * self.alpha
        self.alpha_weights[0] = (0.5 * u_step + 1.0) * self.alpha[0]
        t = np.arange(-s_range, s_step / 4, s_step)               # t <= 0, s <= 1/2
        sh = (np.pi / 2) * np.sinh(t)
        self.s = 0.5 * (1 + np.tanh(sh))
        self.s_weights = 2 * s_step * (np.pi / 4) * np.cosh(t) / np.cosh(sh) ** 2
        self.s_weights[-1] /= 2                                     # the node s = 1/2 counted once
        self.N = fourier_points
        self.k = 2 * np.pi * np.arange(fourier_points) / fourier_points - np.pi
        m = np.abs(np.fft.fftfreq(fourier_points, 1 / fourier_points)).astype(int)
        self.kernel_t = ive(m[:, None], 2 * self.alpha[None, :])          # (m, alpha)

    def J(self, values):
        """(1/2 pi) int dk exp(-alpha khat^2) values(k) for every alpha (values sampled on self.k, last axis)."""
        coefficients = np.fft.fft(np.fft.ifftshift(values, axes=-1), axis=-1) / self.N
        return (coefficients @ self.kernel_t).real


@lru_cache(maxsize=4)
def _quadrature(points):
    return _Quadrature(fourier_points=points)


def _fourier_points(tau_max):
    return 256 if tau_max <= 30.0 else 512 if tau_max <= 60.0 else 2048


def _contract(J, types, exponents, coefficients):
    product = None
    for r in range(4):
        g = J[types[r]].map(lambda a, idx=exponents[:, r]: a[..., idx, :])
        product = g if product is None else product * g
    return product.map(lambda a: np.einsum("...ma,m->...a", a, coefficients))


def _staggered_chunk(T, smearing, q):
    terms = _staggered_terms(smearing)
    kh = 2 * np.sin(q.k / 2)
    nmax = max(int(t[3].max()) for t in terms)
    powers = kh[None, :] ** np.arange(nmax + 1)[:, None]                        # (n, N)
    tadpole_J = {"E": _Jet.constant(q.J(powers)), "Ec2": _Jet.constant(q.J(powers * np.cos(q.k / 2) ** 2))}
    Tc = T[:, None, None]
    one = np.ones((len(T), len(q.alpha)))
    Tj = _Jet(T[:, None] * one, one, 0 * one)
    r1 = _r1_jet(T[:, None], 0.5)
    total = _Jet(0 * one, 0 * one, 0 * one)
    for kind, mult, types, e, c in terms:
        if kind == "tadpole":
            value = _contract(tadpole_J, types, e, c).map(lambda a: a[None, :] * np.ones_like(one))
            total = total + Tj * r1 * value * (-float(mult))
    g = _type_jets(Tc, q.s[None, :, None], q.k[None, None, :], True)           # (n, ns, N)
    J = {t: v.map(lambda a: q.J(a[:, :, None, :] * powers[None, None])) for t, v in g.items()}   # (n, ns, nP, alpha)
    exchange = _Jet(0 * one, 0 * one, 0 * one)
    for kind, mult, types, e, c in terms:
        if kind == "exchange":
            part = _contract(J, types, e, c)                                     # (n, ns, alpha)
            exchange = exchange + part.map(lambda a: np.einsum("nsa,s->na", a, q.s_weights)) * float(mult)
    total = total + Tj * Tj * 0.5 * exchange
    return total.map(lambda a: a @ q.alpha_weights)


def _scalar_chunk(T, q):
    one = np.ones((len(T), len(q.alpha)))
    E = q.J(np.ones((1, q.N)))[0]
    Tj = _Jet(T[:, None] * one, one, 0 * one)
    total = Tj * _r1_jet(T[:, None], 2.0) * _Jet.constant(E[None, :] ** 4 * one) * (-4.0)
    g = _type_jets(T[:, None, None], q.s[None, :, None], q.k[None, None, :], False)
    P = g["P"].map(q.J)
    S = g["SS"].map(q.J)
    exchange = (P * P * P * S).map(lambda a: np.einsum("nsa,s->na", a, q.s_weights)) * 4.0
    total = total + Tj * Tj * 2.0 * exchange
    return total.map(lambda a: a @ q.alpha_weights)


def probe_one_gluon(flow_times, probe: str, *, smearing=QEX_NHYP, nc: int = 2, chunk: int = 4):
    """(a, da/dtau, d^2a/dtau^2) of ln(A/A^0) = g0^2 a(tau) + O(g0^4), infinite volume, at the probe times.

    probe: 'scalar' (one-link Laplacian, thin links) or 'staggered' (stagD^2; smearing: nHYP (alpha1, alpha2, alpha3)
    in QEX order, or None for thin links). C_F = (nc^2 - 1)/(2 nc) multiplies the result.
    """
    times = np.asarray(flow_times, dtype=float)
    if times.ndim != 1 or not np.all(np.isfinite(times)) or np.any(times <= 0.0):
        raise ConfigurationError("probe times must be finite and positive")
    if probe not in ("scalar", "staggered"):
        raise ConfigurationError("probe must be 'scalar' or 'staggered'")
    smearing = None if smearing is None else tuple(float(a) for a in smearing)
    casimir = (nc * nc - 1.0) / (2.0 * nc)
    out = np.empty((3, len(times)))
    for start in range(0, len(times), chunk):
        tau = times[start:start + chunk]
        q = _quadrature(_fourier_points(tau.max()))
        T = 2.0 * tau
        jet = _scalar_chunk(T, q) if probe == "scalar" else _staggered_chunk(T, smearing, q)
        out[0, start:start + chunk] = casimir * jet.v
        out[1, start:start + chunk] = casimir * 2.0 * jet.d1          # d/dtau = 2 d/dT
        out[2, start:start + chunk] = casimir * 4.0 * jet.d2
    return out[0], out[1], out[2]


def tree_level_factor(flow_times, probe: str, *, smearing=QEX_NHYP) -> np.ndarray:
    """c(tau): the lattice O(g0^2) coefficient over the continuum one, -> 1 as tau -> infinity.

    staggered: tau a'(tau) / (3 C_F/(4 pi^2)) (the factor multiplying gamma_psi = gamma_0 g^2 at this order);
    scalar: tau^2 a''(tau) / (-3 C_F/(8 pi^2)) (the factor multiplying g_D^2 = g^2 at this order). Independent of N.
    """
    times = np.asarray(flow_times, dtype=float)
    a, da, dda = probe_one_gluon(times, probe, smearing=smearing, nc=2)
    cf = 0.75
    if probe == "staggered":
        return times * da / (3.0 * cf / (4.0 * np.pi ** 2))
    return times ** 2 * dda / (-3.0 * cf / (8.0 * np.pi ** 2))
