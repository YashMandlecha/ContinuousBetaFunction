"""Coupled trajectory joint fit: the coupling, its beta function and gamma_m share one continuum coupling u.

Coupling-artifact form of docs/research/coupling-artifacts-in-joint-fits-2026-12-05, Eqs. (1)-(2). For bare coupling b
the continuum coupling u_b(t) follows the continuum flow, -t du/dt = beta(u), from one fitted value u_b(t_ref). With
s = a^2/t (t in lattice units) and z = u/scale:

    g^2(b, t)   = u + sum_j s^j H_j(u)
    beta(b, t)  = beta(u) + sum_j s^j [ j H_j(u) + beta(u) H_j'(u) ]      (= -t dg^2/dt along the trajectory)
    gamma(b, t) = gamma(u) + sum_j s^j [ j K_j(u) + beta(u) K_j'(u) ]     (gamma = -t dh/dt, h = h(u) + sum_j s^j K_j)

Continuum beta (b0, b1 of the theory exact in both families):
    additive: beta = -b0 u^2 [1 + (b1/b0) u + sum_{i>=0} c_i z^(i+2)]
    sill:     beta = -b0 u^2 exp(q(u)) [1 - a z + b z^2],   q = (b1/b0 + a/scale) u + sum_{k>=3} q_k z^k
              (no z^2 term in q: it would enter beta only through b + q_2 at that order, a flat-prior degeneracy).
              Zeros only where 1 - a z + b z^2 = 0. Discriminant a^2 - 4b > 0: two real zeros (above the sill;
              smaller z1 = 2/(a + sqrt(a^2 - 4b)), second 1/(b z1), at infinity for b = 0, negative for b < 0);
              = 0: a double zero at z = 2/a (at the sill); < 0: none (below the sill). Regular when the second zero
              leaves the data range (b -> 0). Option `sill` fixes the side: "free" (a, b), "above" (a, e;
              b = a^2/4 - e), "at" (a; b = a^2/4), "below" (a, e; b = a^2/4 + e), with e >= 0 a bounded parameter,
              so a side pushed to its edge sits at e = 0 (the sill) instead of losing a direction.
Continuum gamma_m (above the one-loop gamma_m, gamma0 = 6 C_F/(16 pi^2)):
    gamma = gamma0 u [1 + z exp(r(u))],   r = sum_{k>=0} r_k z^k
Cutoffs: H_j = u z^(p-1) sum_k h_jk z^k,  K_j = gamma0 u z^(p-1) sum_k k_jk z^k, leading power u^p (cutoff_power p,
default 2: the one-gluon improved coupling and the one-gluon subtracted gamma_m have no O(g^2) cutoff effects).

Priors: zero-mean Gaussians on c or a, r, h, k with one width per block, chosen by empirical Bayes from the moment
equations of fitting/empirical_bayes.general_scores (the data covariance enters only linearly). u_b and the sill
parameters are flat. Fit: diagonal weights, Bruno-Sommer quality with the prior block (covariance.smoother_quality). Errors: linear
response of the parameters to the data (original covariance, gvar ancestry kept) and to the prior pseudo-observations.
Tests: tests/test_trajectory_joint.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import gvar as gv
import numpy as np
from scipy import linalg, optimize

from ..core.errors import ConfigurationError
from .covariance import smoother_quality
from .empirical_bayes import Linearization, general_scores

G2, BETA, GAMMA = 0, 1, 2
FAMILIES = ("sill", "additive")
SILL = {"free": 2, "above": 2, "at": 1, "below": 2}          # flat sill parameters per side


def _exp(x):
    return gv.exp(x) if isinstance(x, gv.GVar) or (isinstance(x, np.ndarray) and x.dtype == object) else np.exp(x)


@dataclass(frozen=True)
class CoupledModel:
    """Truncation of the coupled ansatz (module docstring)."""

    theory: tuple[float, float]                 # (b0, b1): -beta = b0 u^2 + b1 u^3 + ...
    gamma0: float = 6 * 0.75 / (16 * np.pi ** 2)
    family: str = "sill"
    sill: str = "free"
    beta_terms: int = 2
    cutoff_orders: tuple[int, ...] = (1,)
    cutoff_terms: int = 3
    gamma_terms: int = 2
    gamma_cutoff_terms: int = 2
    cutoff_power: int = 2                       # H_j, K_j start at u^p
    scale: float = 15.0
    t_ref: float = 5.0

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ConfigurationError(f"family must be one of {FAMILIES}")
        if self.sill not in SILL:
            raise ConfigurationError(f"sill must be one of {tuple(SILL)}")
        if self.cutoff_power < 1:
            raise ConfigurationError("cutoff_power must be >= 1")
        if not self.cutoff_orders or any(j < 1 for j in self.cutoff_orders):
            raise ConfigurationError("cutoff orders are powers j >= 1 of a^2/t")
        for name in ("beta_terms", "cutoff_terms", "gamma_terms", "gamma_cutoff_terms"):
            if getattr(self, name) < 0:
                raise ConfigurationError(f"{name} must be >= 0")

    # ---- continuum functions; work on floats, arrays and gvars --------------------------------------------------
    def beta(self, u, flat, coeff):
        b0, b1 = self.theory
        z = u / self.scale
        if self.family == "additive":
            series = sum(c * z ** (i + 2) for i, c in enumerate(coeff))
            return -b0 * u ** 2 * (1 + (b1 / b0) * u + series)
        a, b = self.sill_shape(flat)
        q = (b1 / b0 + a / self.scale) * u + sum(c * z ** (k + 3) for k, c in enumerate(coeff))
        return -b0 * u ** 2 * _exp(q) * (1 - a * z + b * z ** 2)

    def sill_shape(self, flat):
        """(a, b) of the sill quadratic 1 - a z + b z^2 from the flat sill parameters."""
        a = flat[0]
        if self.sill == "free":
            return a, flat[1]
        if self.sill == "at":
            return a, a * a / 4
        return a, a * a / 4 + (-flat[1] if self.sill == "above" else flat[1])

    def sill_start(self):
        """Zeros at u = 15 and 25 (free, above); a double zero at 18 (at); just below the sill at 18 (below), so
        strong-coupling trajectories start slowed by the near-zero instead of running away."""
        a, b = self.scale * (1 / 15 + 1 / 25), self.scale ** 2 / (15 * 25)
        return {"free": (a, b), "above": (a, a * a / 4 - b), "at": (2 * self.scale / 18,),
                "below": (2 * self.scale / 18, 0.01)}[self.sill]

    def gamma(self, u, coeff):
        z = u / self.scale
        r = sum(c * z ** k for k, c in enumerate(coeff))
        return self.gamma0 * u * (1 + z * _exp(r))

    def _poly(self, u, coeff, unit):
        """unit * u * z^(p-1) * sum_k c_k z^k (leading power u^p) and its derivative in u."""
        z, p = u / self.scale, self.cutoff_power
        value = unit * u * z ** (p - 1) * sum(c * z ** k for k, c in enumerate(coeff))
        slope = unit * sum(c * (k + p) * z ** (k + p - 1) for k, c in enumerate(coeff))
        return value, slope


@dataclass
class Layout:
    """Parameter vector: [u_ref per trajectory | family flat | beta prior | H_j prior | gamma prior | K_j prior]."""

    trajectories: int
    model: CoupledModel
    with_gamma: bool
    blocks: dict = field(default_factory=dict)

    def __post_init__(self):
        m = self.model
        start = self.trajectories
        self.flat_family = list(range(start, start + (SILL[m.sill] if m.family == "sill" else 0)))
        start += len(self.flat_family)
        self.blocks = {}

        def add(name, count):
            nonlocal start
            if count:
                self.blocks[name] = list(range(start, start + count))
                start += count

        add("beta", m.beta_terms)
        for j in m.cutoff_orders:
            add(f"H{j}", m.cutoff_terms)
        if self.with_gamma:
            add("gamma", m.gamma_terms)
            for j in m.cutoff_orders:
                add(f"K{j}", m.gamma_cutoff_terms)
        self.size = start
        self.prior = [i for b in self.blocks.values() for i in b]
        self.flat = list(range(self.trajectories)) + self.flat_family

    def split(self, theta):
        get = lambda name: [theta[i] for i in self.blocks.get(name, [])]  # noqa: E731
        m = self.model
        return dict(u_ref=theta[:self.trajectories], flat=[theta[i] for i in self.flat_family], beta=get("beta"),
                    H={j: get(f"H{j}") for j in m.cutoff_orders}, gamma=get("gamma"),
                    K={j: get(f"K{j}") for j in m.cutoff_orders})


@dataclass(frozen=True)
class CoupledData:
    """One row per measurement: trajectory index, flow time t/a^2, kind (G2, BETA, GAMMA), value (GVar)."""

    labels: tuple[str, ...]
    index: np.ndarray
    t: np.ndarray
    kind: np.ndarray
    values: np.ndarray

    @property
    def with_gamma(self) -> bool:
        return bool(np.any(self.kind == GAMMA))


def flow(model: CoupledModel, flat, coeff, u_ref, times, substeps: int = 4):
    """u_b(t) at every time of `times` (sorted, containing t_ref) for every trajectory: RK4 in ln t of
    du/dln t = -beta(u), from u_ref at t_ref, forward and backward. Returns an array (trajectories, times)."""
    times = np.asarray(times, float)
    i0 = int(np.flatnonzero(np.isclose(times, model.t_ref))[0])
    u = np.empty((len(u_ref), len(times)))
    u[:, i0] = u_ref
    rhs = lambda v: -model.beta(v, flat, coeff)  # noqa: E731
    for direction in (1, -1):
        v = np.array(u_ref, float)
        indices = range(i0 + 1, len(times)) if direction > 0 else range(i0 - 1, -1, -1)
        last = np.log(times[i0])
        for i in indices:
            h = (np.log(times[i]) - last) / substeps
            for _ in range(substeps):
                k1 = rhs(v); k2 = rhs(v + h * k1 / 2); k3 = rhs(v + h * k2 / 2); k4 = rhs(v + h * k3)
                v = v + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            u[:, i] = v
            last = np.log(times[i])
    return u


class CoupledFit:
    """Builds and solves the coupled trajectory fit for one CoupledModel and one CoupledData."""

    def __init__(self, model: CoupledModel, data: CoupledData):
        self.model, self.data = model, data
        self.layout = Layout(len(data.labels), model, data.with_gamma)
        self.times = np.unique(np.r_[data.t, model.t_ref])
        self.position = np.searchsorted(self.times, data.t)
        self.means = np.asarray(gv.mean(data.values), float)
        self.covariance = gv.evalcov(data.values)
        self.errors = np.sqrt(np.diag(self.covariance))

    def predict(self, theta):
        m, d = self.model, self.data
        p = self.layout.split(theta)
        u_all = flow(m, p["flat"], p["beta"], np.asarray(p["u_ref"], float), self.times)
        u = u_all[d.index, self.position]
        s = 1.0 / d.t
        beta = m.beta(u, p["flat"], p["beta"])
        out = np.empty(len(u))
        g2 = u.copy(); b = beta.copy()
        for j in m.cutoff_orders:
            value, slope = m._poly(u, p["H"][j], 1.0)
            g2 += s ** j * value
            b += s ** j * (j * value + beta * slope)
        out[d.kind == G2] = g2[d.kind == G2]
        out[d.kind == BETA] = b[d.kind == BETA]
        if d.with_gamma:
            gam = m.gamma(u, p["gamma"])
            for j in m.cutoff_orders:
                value, slope = m._poly(u, p["K"][j], m.gamma0)
                gam = gam + s ** j * (j * value + beta * slope)
            out[d.kind == GAMMA] = gam[d.kind == GAMMA]
        return out

    def residuals(self, theta, widths):
        with np.errstate(all="ignore"):
            f = self.predict(theta)
        data = (f - self.means) / self.errors
        data = np.where(np.isfinite(data), data, 1e6)
        prior = np.array([theta[i] / widths[i] for i in self.layout.prior])
        return np.r_[data, prior]

    def jacobian(self, theta, step=1e-6):
        """Whitened d(prediction)/d(theta).

        Cutoff (H, K) and gamma coefficients do not move u: their columns are exact closed forms. The u_ref columns
        are block diagonal (each moves one trajectory): one simultaneous central difference gives all of them.
        Only the sill and continuum-beta columns, which change the flow itself, use one central difference each.
        """
        m, d, layout = self.model, self.data, self.layout
        J = np.zeros((len(self.means), len(theta)))
        nb = layout.trajectories
        h = step * np.maximum(1.0, np.abs(theta[:nb]))
        up, down = theta.copy(), theta.copy()
        up[:nb] += h; down[:nb] -= h
        J[np.arange(len(d.index)), d.index] = (self.predict(up) - self.predict(down)) / (2 * h[d.index])
        for i in layout.flat_family + layout.blocks.get("beta", []):
            hi = step * max(1.0, abs(theta[i]))
            up, down = theta.copy(), theta.copy()
            up[i] += hi; down[i] -= hi
            J[:, i] = (self.predict(up) - self.predict(down)) / (2 * hi)
        p = layout.split(theta)
        u_all = flow(m, p["flat"], p["beta"], np.asarray(p["u_ref"], float), self.times)
        u = u_all[d.index, self.position]
        z, s = u / m.scale, 1.0 / d.t
        beta = m.beta(u, p["flat"], p["beta"])
        g2_rows, beta_rows, gamma_rows = d.kind == G2, d.kind == BETA, d.kind == GAMMA
        pc = m.cutoff_power
        for j in m.cutoff_orders:
            for k, i in enumerate(layout.blocks.get(f"H{j}", [])):
                J[g2_rows, i] = (s ** j * u * z ** (k + pc - 1))[g2_rows]
                J[beta_rows, i] = (s ** j * (j * u * z ** (k + pc - 1) + beta * (k + pc) * z ** (k + pc - 1)))[beta_rows]
            for k, i in enumerate(layout.blocks.get(f"K{j}", [])):
                J[gamma_rows, i] = (m.gamma0 * s ** j * (j * u * z ** (k + pc - 1)
                                                         + beta * (k + pc) * z ** (k + pc - 1)))[gamma_rows]
        if d.with_gamma and layout.blocks.get("gamma"):
            r = sum(c * z ** k for k, c in enumerate(p["gamma"]))
            for k, i in enumerate(layout.blocks["gamma"]):
                J[gamma_rows, i] = (m.gamma0 * u * z * np.exp(r) * z ** k)[gamma_rows]
        return J / self.errors[:, None]

    def residual_jacobian(self, theta, widths):
        with np.errstate(all="ignore"):
            J = np.nan_to_num(self.jacobian(theta), nan=0.0, posinf=0.0, neginf=0.0)
        prior = np.zeros((len(self.layout.prior), len(theta)))
        prior[np.arange(len(self.layout.prior)), self.layout.prior] = 1.0 / widths[self.layout.prior]
        return np.vstack((J, prior))

    def initial(self):
        d, m = self.data, self.model
        theta = np.zeros(self.layout.size)
        for b in range(len(d.labels)):
            rows = (d.index == b) & (d.kind == G2)
            k = int(np.argmin(abs(d.t[rows] - m.t_ref)))
            theta[b] = self.means[rows][k]
        if m.family == "sill":
            theta[self.layout.flat_family] = m.sill_start()
        return theta

    def solve(self, widths, theta=None):
        theta = self.initial() if theta is None else theta
        lower = np.full(len(theta), -np.inf); lower[:self.layout.trajectories] = 1e-6
        if self.model.family == "sill" and self.model.sill in ("above", "below"):
            lower[self.layout.flat_family[1]] = 0.0
        result = optimize.least_squares(self.residuals, theta, jac=self.residual_jacobian, args=(widths,),
                                        method="trf", x_scale="jac", bounds=(lower, np.inf), max_nfev=400,
                                        xtol=1e-10, ftol=1e-12, gtol=1e-10)
        return result.x

    def widths(self, hyper):
        w = np.ones(self.layout.size)
        for name, idx in self.layout.blocks.items():
            w[idx] = hyper[name]
        return w

    def linearization(self, theta):
        J = self.jacobian(theta)
        F, G = J[:, self.layout.prior], J[:, self.layout.flat]
        r = (self.means - self.predict(theta)) / self.errors + F @ theta[self.layout.prior]
        return Linearization(F, G, r, self.covariance / np.outer(self.errors, self.errors))

    def scores(self, theta, hyper):
        """Normalized moment-equation score of every width block at a fit (zero at the empirical-Bayes root)."""
        names = list(self.layout.blocks)
        scales = np.concatenate([np.full(len(self.layout.blocks[n]), hyper[n]) for n in names])
        derivatives = tuple(np.array([1.0 if i in self.layout.blocks[n] else 0.0 for i in self.layout.prior])
                            for n in names)
        values, sdevs = general_scores(self.linearization(theta), scales, derivatives)
        return dict(zip(names, values / sdevs))

    def empirical_bayes(self, theta, hyper, iterations=60, tolerance=1e-6, damp_after=3, fixed=()):
        """Alternate fit and moment equations for one width per block until the log widths settle.

        From round `damp_after` on, the log widths move half way to the new root (fixed points unchanged); this
        breaks the cycles a weakly identified direction (the sill family's second zero) can cause.
        Returns (theta, hyper, settled); `settled` is False when the widths still move by more than `tolerance`
        (in log) after `iterations` rounds."""
        names = [n for n in self.layout.blocks if n not in fixed]
        settled = not names
        for round_ in range(iterations):
            theta = self.solve(self.widths(hyper), theta)
            state = self.linearization(theta)
            blocks = list(self.layout.blocks)
            derivatives = tuple(np.array([1.0 if i in self.layout.blocks[n] else 0.0 for i in self.layout.prior])
                                for n in blocks)
            free = [blocks.index(n) for n in names]

            def score(log_w):
                trial = dict(hyper, **dict(zip(names, np.exp(log_w))))
                scales = np.concatenate([np.full(len(self.layout.blocks[n]), trial[n]) for n in self.layout.blocks])
                values, sdevs = general_scores(state, scales, derivatives)
                return (values / sdevs)[free]

            start = np.log([hyper[n] for n in names])
            new = optimize.least_squares(score, start, bounds=(np.log(1e-6), np.log(1e3))).x
            change = np.max(np.abs(new - start)) if len(new) else 0.0
            if round_ >= damp_after:
                new = start + 0.5 * (new - start)
            hyper = dict(hyper, **dict(zip(names, np.exp(new))))
            if change < tolerance:
                settled = True
                break
        theta = self.solve(self.widths(hyper), theta)
        return theta, hyper, settled

    def solve_block(self, theta, hyper, name, xtol=1e-4, bound=(1e-6, 1e3)):
        """Root of one block's normalized score S(log w), the other widths settled at every trial width.

        Used when the alternation does not settle: a weakly identified block (shallow S) can make the alternating map
        expanding although S has one clean root. Brackets by factors of 3 from the current width, then Brent.
        Returns (theta, hyper, settled); a root at a bound counts as settled (boundary solution)."""
        state = {"theta": theta, "hyper": dict(hyper), "ok": True}
        theta0, hyper0 = theta.copy(), dict(hyper)

        def composite(log_w):
            # Same warm start at every trial width: S(log w) is then a function, as Brent needs.
            trial = dict(hyper0, **{name: float(np.exp(log_w))})
            th, h, ok = self.empirical_bayes(theta0, trial, fixed=(name,))
            state.update(theta=th, hyper=h, ok=ok)
            return self.scores(th, h)[name]

        lo_bound, hi_bound = np.log(bound)
        a = np.log(hyper[name]); fa = composite(a)
        direction = 1.0 if fa > 0 else -1.0
        b, fb = a, fa
        while np.sign(fb) == np.sign(fa):
            a, fa = b, fb
            b = float(np.clip(b + direction * np.log(3.0), lo_bound, hi_bound))
            fb = composite(b)
            if b in (lo_bound, hi_bound) and np.sign(fb) == np.sign(fa):
                return state["theta"], state["hyper"], state["ok"]
        root = optimize.brentq(composite, min(a, b), max(a, b), xtol=xtol)
        composite(root)
        return state["theta"], state["hyper"], state["ok"]

    def result(self, theta, hyper, settled=True):
        widths = self.widths(hyper)
        J = self.jacobian(theta)
        n, k = J.shape
        prior = self.layout.prior
        R = np.zeros((len(prior), k))
        R[np.arange(len(prior)), prior] = 1.0 / widths[prior]
        augmented = np.vstack((J, R))
        q, _ = linalg.qr(augmented, mode="economic")
        q_data, q_prior = q[:n], q[n:]
        residual = (self.means - self.predict(theta)) / self.errors
        covariance = self.covariance / np.outer(self.errors, self.errors)
        statistic = float(residual @ residual)
        quality = smoother_quality(statistic, None, q_data @ q_prior.T, covariance, n - (k - len(prior)),
                                   smoother_factors=(q_data, q_data.T))
        # Linear response of the parameters to the data and to the prior pseudo-observations.
        A = augmented.T @ augmented
        data_response = linalg.solve(A, J.T / self.errors, assume_a="pos")
        prior_response = linalg.solve(A, R.T, assume_a="pos")
        # Prior pseudo-observations as new independent gvars in the data's covariance context (restored data may
        # live in a context other than the default one).
        gv.switch_gvar(cov=self.data.values[0].cov)
        try:
            noise = gv.gvar(np.zeros(len(prior)), np.ones(len(prior)))
        finally:
            gv.restore_gvar()
        parameters = theta + data_response @ (self.data.values - self.means) + prior_response @ noise
        return CoupledResult(self, theta, parameters, hyper, quality, settled)


@dataclass
class CoupledResult:
    fit: CoupledFit
    theta: np.ndarray
    parameters: np.ndarray
    hyper: dict
    quality: object
    settled: bool = True                        # empirical-Bayes widths converged

    @property
    def model(self):
        return self.fit.model

    @property
    def split(self):
        return self.fit.layout.split(self.parameters)

    def beta(self, u):
        p = self.split
        return self.model.beta(u, p["flat"], p["beta"])

    def gamma(self, u):
        return self.model.gamma(u, self.split["gamma"])

    def sill(self):
        """Sill quadratic (a, b), its discriminant a^2 - 4b, and the zeros in u: (first, second) with the second
        None when b = 0 exactly and negative when b < 0; zeros None below the sill or without a positive zero."""
        if self.model.family != "sill":
            return None
        a, b = self.model.sill_shape(self.split["flat"])
        scale = self.model.scale
        edge = self.model.sill in ("above", "below") and abs(gv.mean(self.split["flat"][1])) <= 1e-10
        if self.model.sill == "at" or edge:            # a side pushed onto the sill: a double zero
            return dict(a=a, b=b, discriminant=0 * a, zeros=(2 * scale / a, 2 * scale / a), edge=edge)
        disc = a * a - 4 * b
        if gv.mean(disc) < 0:
            return dict(a=a, b=b, discriminant=disc, zeros=None)
        root = a + gv.sqrt(disc)
        if gv.mean(root) <= 0:
            return dict(a=a, b=b, discriminant=disc, zeros=None)
        first = 2 * scale / root
        second = scale * root / (2 * b) if gv.mean(b) != 0 else None
        return dict(a=a, b=b, discriminant=disc, zeros=(first, second))

    def zero(self, low=1.0, high=40.0):
        """Infrared zero of beta: the sill root, or the first sign change of the central curve (one Newton step)."""
        if self.model.family == "sill":
            s = self.sill()
            return None if s["zeros"] is None else s["zeros"][0]
        grid = np.linspace(low, high, 4001)
        mean = np.asarray(gv.mean(self.beta(grid)), float)
        crossing = np.flatnonzero((mean[:-1] < 0) & (mean[1:] >= 0))
        if not len(crossing):
            return None
        x0 = optimize.brentq(lambda x: gv.mean(self.beta(x)), grid[crossing[0]], grid[crossing[0] + 1])
        h = 1e-5
        slope = (gv.mean(self.beta(x0 + h)) - gv.mean(self.beta(x0 - h))) / (2 * h)
        return x0 - self.beta(x0) / slope

    def slope(self, u):
        h = 1e-5
        return (self.beta(u + h) - self.beta(u - h)) / (2 * h)

    def at(self, function, point):
        """function(point) to first order in the error of point, correlations kept."""
        x0, h = float(gv.mean(point)), 1e-5
        derivative = (gv.mean(function(x0 + h)) - gv.mean(function(x0 - h))) / (2 * h)
        return function(x0) + derivative * (point - x0)


def fit(model: CoupledModel, data: CoupledData, *, empirical_bayes: bool = True, widths: dict | None = None,
        theta: np.ndarray | None = None) -> CoupledResult:
    solver = CoupledFit(model, data)
    hyper = {name: 1.0 for name in solver.layout.blocks} if widths is None else dict(widths)
    theta = solver.solve(solver.widths(hyper), theta)
    settled = True
    if empirical_bayes and solver.layout.blocks:
        theta, hyper, settled = solver.empirical_bayes(theta, hyper)
        if not settled:
            scores = solver.scores(theta, hyper)
            worst = max(scores, key=lambda n: abs(scores[n]))
            theta, hyper, settled = solver.solve_block(theta, hyper, worst)
    return solver.result(theta, hyper, settled)


__all__ = ["CoupledModel", "CoupledData", "CoupledFit", "CoupledResult", "fit", "flow", "G2", "BETA", "GAMMA"]
