"""Cutoff coefficients in the continuum's compactified coupling w = u/(u+c), u = g².

Two declared levels (toolkit ansatz, chosen 2026-10-28 instead of a polynomial in g²,
whose high powers grow without bound at strong coupling and stiffen the weak-coupling
shape; docs/research/cutoff-powers-and-quadratic-feasibility-2026-10-27.md):

``level='beta'``      delta beta = sum_j s^j (u/c)^2 (1-w)^q E_j(w)
``level='coupling'``  g²_lat = g² + s H(g²),  H(u) = (u/c)^2 (1-w)^q E(w), and to O(a²)
                      delta beta(u) = s [H + beta H' - beta' H]

with s = reference_time * a²/t, q = 2 - strong_power and E a polynomial of the declared
degree. Both vanish like u^2 = g^4 at the ultraviolet fixed point (tree-level normalized
couplings) and grow like u^strong_power at strong coupling, the same envelope as the
compactified continuum (fitting/compactified.py).

The coupling level is the exact first-order consequence of a cutoff in the coupling at
fixed t, with beta_GF = -t dg²/dt (AGENTS.md invariant 1): -t d/dt [g² + s H] =
beta + s (H + H' beta), then re-expressed at fixed g²_lat. Any delta beta can be written
this way for some H, so it restricts nothing by itself; it is a different smoothness
assumption (a simple H instead of a simple delta beta), and it ties the strong-coupling
shape of the artifact to the fitted continuum beta. Derivation: toolkit, not published.
Only a²/t (time power 1) is supported at the coupling level.

``curvature`` (beta level, time power 1 only) adds the (a²/t)² term as curvature in s that
inherits the g² shape of the linear term instead of a second free polynomial in w:

``'proportional'``  delta beta = s (u/c)^2 (1-w)^q E(w) [1 + rho(w) s]
``'pade'``          delta beta = s (u/c)^2 (1-w)^q E(w) / [1 - rho(w) s]

with rho a polynomial of ``curvature_degree`` (0: one scalar, the a⁴/a² ratio at
t = reference_time a²; higher degrees let the data determine corrections to the inherited
shape). The rho coefficients follow the E coefficients in the parameter vector and in
``prior_widths``. A free second polynomial in w (time_powers=(1, 2)) is nearly degenerate
with the linear block over a short window in s and inflates it; see
docs/research/quadratic-curvature-models-2026-10-28.md.

``anomalous_dimension`` (beta level only) multiplies every term by [gbar²(1/a)]^Gamma, as
CutoffPolynomial does (Husung, Marquard, Sommer, arXiv:1912.08498; staggered Nf=4 powers in
arXiv:2501.17036, minimum about -0.3). Kept as a declared cross-check, not as averaged members:
the data do not constrain Gamma (docs/research/compactified-cutoff-and-t0-robustness-2026-10-28.md).

``one_loop`` (beta level, time power 1) imposes the one-loop lattice artifact
exactly as the g^4 term of the cutoff:

    delta beta = u^2 (1-w)^q Delta_op(t/a^2; Nf)  +  s (u/c)^2 (1-w)^q w E'(w) [curvature factor]

At g^2 -> 0, beta/g^4 = -b0 + Delta (betafn._analysis_engine.theory.lattice_pt,
docs/research/lattice-pt-one-loop-2026-11-01.md), with Delta the full function of t/a^2 (all powers of a^2/t
and its logarithms), so the g^4 end carries no free parameter and no error (user decision 2026-10-30:
"impose Delta exactly, like b0, no error"; construction chosen 2026-11-01). There is no g^2 term: with the
tree-level normalization the O(g0^2) coefficient of g^2 is exactly 1 and g0 is fixed along the flow. The free
polynomial loses its constant term (degree d keeps w^1..w^d, one parameter fewer), so the free terms start at
g^6; the curvature multiplies only the free part. The Delta term is continued away from g^2 = 0 with the
member's own envelope (1-w)^q (toolkit choice, 2026-11-01). Delta's computed uncertainty (acceptance envelope
<= 9.83e-7 at Nf = 4) is not propagated, by that decision. With ``anomalous_dimension`` the factor
[gbar^2(1/a)]^Gamma multiplies only the free part: the O(g^4) logarithms of a^2/t are already in Delta, and the
free part keeps vanishing faster than g^4 for Gamma > -1 (toolkit choice, 2026-11-01; Husung, Marquard, Sommer,
arXiv:1912.08498, for the factor).

``spacing`` (beta level, time power 1, no ``curvature``) compactifies the a^2/t direction like the continuum's g^2
(proposal of 2026-11-01, docs/research/model_c_exact_one_loop/model_c_form.pdf):

    free part = (u/c)^2 (1-w)^q E-shape * x (1-z)^m sum_{k<=K} z^k E_k(w),   x = a^2/t,  z = x/(x+x0)

with x0 = ``spacing.scale`` (declared, averaged like c; not fitted), m = ``spacing.power`` and K = ``spacing.degree``.
It is linear in a^2/t as a^2/t -> 0 at fixed g^2 (up to the anomalous-dimension factor, which multiplies it),
bounded and pole-free for all a^2/t >= 0, and linear in its parameters. It is written in x = a^2/t directly, so it
does not depend on ``reference_time``. Each E_k is a polynomial of ``degree`` in w (without its constant term under
``one_loop``); the E_k blocks follow each other in the parameter vector, k outer.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# Discretization for which betafn._analysis_engine.theory.lattice_pt computes Delta (PDF Section 1.2 "Setup"): tree-level
# Luscher-Weisz gauge action (toolkit gauge_action 's'), Wilson flow, HISQ fermions, infinite volume, and the
# tree-level normalization of Fodor et al. (stages/tree_level/tln.py), whose infinite-volume limit Delta assumes.
ONE_LOOP_OPERATORS = ('c', 'p', 's')
ONE_LOOP_FLOW = 'wilson'
ONE_LOOP_GAUGE_ACTION = 's'
ONE_LOOP_NORMALIZATION = 'finite-lattice-tree-level-normalization'


@lru_cache(maxsize=1)
def _one_loop_delta():
    from ..theory.lattice_pt import OneLoopDelta
    return OneLoopDelta()


@dataclass(frozen=True)
class CompactifiedSpacing:
    """z = x/(x+scale), x = a^2/t; the cutoff's a^2/t dependence is x (1-z)^power sum_{k<=degree} z^k E_k(w)."""
    scale: float
    power: int = 1
    degree: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.scale, bool) or not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError('spacing scale x0 must be positive and finite')
        object.__setattr__(self, 'scale', float(self.scale))
        for name in ('power', 'degree'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'spacing {name} must be a non-negative integer')

    def factor(self, x):
        """x (1-z)^power and z, for x = a^2/t >= 0."""
        z = x/(x+self.scale)
        return x*(1-z)**self.power, z


@dataclass(frozen=True)
class OneLoopArtifact:
    """The one-loop lattice artifact Delta(t/a^2; Nf) of beta/g^4, imposed exactly (no free parameter, no error).

    ``nf`` is declared, not inferred, and must equal the fit theory's flavour number. Applies only to the
    discretization in ONE_LOOP_* above; ``check_setup`` rejects anything else (AGENTS.md invariant 11).
    """
    nf: int

    def __post_init__(self) -> None:
        if isinstance(self.nf, bool) or not isinstance(self.nf, int) or self.nf < 0:
            raise ValueError('nf must be a non-negative integer')

    def delta(self, scaled_inverse_time, reference_time: float, observable: str) -> np.ndarray:
        """Delta at s = reference_time*a^2/t; s = 0 (the continuum) gives 0 exactly."""
        if observable not in ONE_LOOP_OPERATORS:
            raise ValueError(f'no one-loop lattice artifact for operator {observable!r}')
        s = np.asarray(scaled_inverse_time, dtype=float)
        if not np.all(np.isfinite(s)) or np.any(s < 0):
            raise ValueError('a^2/t must be finite and non-negative')
        out = np.zeros(s.shape)
        finite = s > 0
        if np.any(finite):
            out[finite] = _one_loop_delta()(reference_time/s[finite], observable, self.nf)
        return out

    def check_setup(self, nf: int, corrections) -> None:
        """Reject a theory or processed data that Delta does not describe.

        ``corrections``: the CorrectionEvidence of every processed channel entering the fit."""
        if nf != self.nf:
            raise ValueError(f'one-loop artifact declared for Nf={self.nf}, fit theory has Nf={nf}')
        corrections = tuple(corrections)
        if not corrections:
            raise ValueError('the one-loop artifact needs the processing correction evidence of the fitted data')
        for evidence in corrections:
            if (evidence.method != ONE_LOOP_NORMALIZATION or evidence.flow_action != ONE_LOOP_FLOW
                    or evidence.gauge_action != ONE_LOOP_GAUGE_ACTION
                    or evidence.energy_density_operator not in ONE_LOOP_OPERATORS):
                raise ValueError('the one-loop artifact applies to tree-level-normalized (Fodor et al.) Wilson-flow '
                                 'data with the Luscher-Weisz gauge action and operators c, p, s; got '
                                 f'{evidence.method}/{evidence.flow_action}/{evidence.gauge_action}/'
                                 f'{evidence.energy_density_operator}')


@dataclass(frozen=True)
class CutoffCompactified:
    degree: int = 2
    level: str = 'beta'
    strong_power: int = 1
    time_powers: tuple[int, ...] = (1,)
    reference_time: float = 4.
    # None takes the compactification scale of the member's continuum model.
    pole_scale: float | None = None
    anomalous_dimension: float = 0.
    # Optional zero-centred Gaussian prior widths, one per coefficient (time power outer,
    # w power inner); inf leaves a coefficient flat. Same semantics as CutoffPolynomial.
    prior_widths: tuple[float, ...] | None = None
    # (a²/t)² curvature inheriting the linear term's g² shape: None, 'proportional' or 'pade'.
    curvature: str | None = None
    curvature_degree: int = 0
    # Optional lattice-perturbation-theory constraint on the cutoff term at g^2 = 0 (one-loop artifact of
    # beta/g^4 at the UV fixed point); off by default. See UltravioletConstraint.
    ultraviolet: 'UltravioletConstraint | None' = None
    # Optional exact one-loop lattice artifact as the g^4 term (module docstring); off by default.
    one_loop: OneLoopArtifact | None = None
    # Optional compactified a^2/t dependence of the free part (module docstring); off by default.
    spacing: CompactifiedSpacing | None = None
    basis: str = 'power'

    def __post_init__(self) -> None:
        if self.basis not in ('power','chebyshev'):
            raise ValueError('cutoff basis must be power or chebyshev')
        if self.basis=='chebyshev' and (self.prior_widths is not None or self.ultraviolet is not None
                or self.one_loop is not None or self.spacing is not None or self.curvature is not None):
            raise ValueError('Chebyshev cutoff coordinates currently require a flat unmodified coefficient polynomial')
        if self.spacing is not None:
            if not isinstance(self.spacing, CompactifiedSpacing):
                raise ValueError('spacing must be a CompactifiedSpacing or None')
            if self.level != 'beta' or tuple(self.time_powers) != (1,) or self.curvature or self.ultraviolet is not None:
                raise ValueError('spacing is supported at the beta level with time_powers (1,), without curvature '
                                 'or the ultraviolet prior')
        if self.one_loop is not None:
            if not isinstance(self.one_loop, OneLoopArtifact):
                raise ValueError('one_loop must be a OneLoopArtifact or None')
            if self.ultraviolet is not None:
                raise ValueError('one_loop imposes Delta exactly; do not combine it with the ultraviolet prior')
            if self.level != 'beta' or tuple(self.time_powers) not in ((1,),(1,2)):
                raise ValueError('one_loop is supported at the beta level with time_powers (1,) or (1,2)')
            if isinstance(self.degree, int) and not isinstance(self.degree, bool) and self.degree < 1:
                raise ValueError('one_loop needs degree >= 1: the free polynomial has no constant term')
        if self.ultraviolet is not None:
            if not isinstance(self.ultraviolet, UltravioletConstraint):
                raise ValueError('ultraviolet must be an UltravioletConstraint or None')
            if self.level != 'beta' or self.anomalous_dimension:
                raise ValueError('the ultraviolet constraint is supported at the beta level without anomalous_dimension')
        if self.curvature not in (None, 'proportional', 'pade'):
            raise ValueError("curvature must be None, 'proportional' or 'pade'")
        if isinstance(self.curvature_degree, bool) or not isinstance(self.curvature_degree, int) or self.curvature_degree < 0:
            raise ValueError('curvature_degree must be an integer >= 0')
        if self.curvature and (self.level != 'beta' or tuple(self.time_powers) != (1,)):
            raise ValueError('curvature is supported at the beta level with time_powers (1,) only')
        if isinstance(self.degree, bool) or not isinstance(self.degree, int) or self.degree < 0:
            raise ValueError('degree must be an integer >= 0')
        if self.level not in ('beta', 'coupling'):
            raise ValueError("level must be 'beta' or 'coupling'")
        if self.strong_power not in (0, 1, 2):
            raise ValueError('strong_power must be 0, 1 or 2')
        powers = tuple(self.time_powers)
        if (not powers or any(isinstance(j, bool) or not isinstance(j, int) or j < 1 for j in powers)
                or tuple(sorted(set(powers))) != powers):
            raise ValueError('time_powers must be increasing distinct positive integers')
        if self.level == 'coupling' and powers != (1,):
            raise ValueError('the coupling-level cutoff is first order in a²/t: time_powers must be (1,)')
        if not np.isfinite(self.reference_time) or self.reference_time <= 0:
            raise ValueError('reference_time must be positive and finite')
        if self.pole_scale is not None and not (np.isfinite(self.pole_scale) and self.pole_scale > 0):
            raise ValueError('pole_scale must be positive and finite')
        if not np.isfinite(self.anomalous_dimension) or self.anomalous_dimension <= -2:
            raise ValueError('anomalous_dimension must be finite and above -2 (cutoff terms must vanish at g^2 = 0)')
        if self.anomalous_dimension and self.level != 'beta':
            raise ValueError('anomalous_dimension is supported at the beta level only')
        object.__setattr__(self, 'time_powers', powers)
        if self.prior_widths is not None:
            widths = tuple(float(w) for w in self.prior_widths)
            if len(widths) != self.parameter_count or any(not w > 0 for w in widths):
                raise ValueError('prior_widths needs one positive width (or inf) per coefficient')
            object.__setattr__(self, 'prior_widths', widths)

    @property
    def prior_count(self) -> int:
        return 0 if self.prior_widths is None else sum(np.isfinite(w) for w in self.prior_widths)

    def __repr__(self) -> str:
        # Unchanged when Gamma = 0, so existing configurations keep their identity.
        text = (f'CutoffCompactified(degree={self.degree!r}, level={self.level!r}, strong_power={self.strong_power!r}, '
                f'time_powers={self.time_powers!r}, reference_time={self.reference_time!r}, pole_scale={self.pole_scale!r}')
        if self.anomalous_dimension:
            text += f', anomalous_dimension={self.anomalous_dimension!r}'
        if self.prior_widths is not None:
            text += f', prior_widths={self.prior_widths!r}'
        if self.curvature:
            text += f', curvature={self.curvature!r}, curvature_degree={self.curvature_degree!r}'
        if self.ultraviolet is not None:
            text += f', ultraviolet={self.ultraviolet!r}'
        if self.one_loop is not None:
            text += f', one_loop={self.one_loop!r}'
        if self.spacing is not None:
            text += f', spacing={self.spacing!r}'
        if self.basis!='power':text+=f', basis={self.basis!r}'
        return text + ')'

    @property
    def curvature_count(self) -> int:
        return self.curvature_degree+1 if self.curvature else 0

    def log_factor(self, coupling, inverse_time, b0: float):
        """[gbar^2(1/a)]^Gamma, one-loop running from 1/sqrt(8t) to 1/a; 1 when Gamma = 0."""
        if not self.anomalous_dimension:
            return 1.
        return (coupling/(1 + b0*coupling*np.log(8/inverse_time)))**self.anomalous_dimension

    @property
    def envelope(self) -> int:
        return 2-self.strong_power

    @property
    def polynomial_count(self) -> int:
        """Free E coefficients per time power: degree+1, or degree with one_loop (no constant term)."""
        return self.degree + (self.one_loop is None)

    @property
    def parameter_count(self) -> int:
        blocks = self.spacing.degree+1 if self.spacing is not None else len(self.time_powers)
        return self.polynomial_count*blocks+self.curvature_count

    def one_loop_term(self, u, scaled_inverse_time, c: float, observable: str | None):
        """u^2 (1-w)^q Delta_op(t/a^2): the exact g^4 term; 0 without one_loop."""
        if self.one_loop is None:
            return 0.
        if observable is None:
            raise ValueError('the one-loop artifact needs the fitted operator (fit with common_continuum)')
        delta = self.one_loop.delta(scaled_inverse_time, self.reference_time, observable)
        return self._one_loop_shape(u,c)*delta

    def _one_loop_shape(self,u,c: float):
        w = u/(u+c)
        return u**2*(1-w)**self.envelope

    def _polynomial(self, coefficients):
        """E coefficients in powers w^0.. (a leading zero with one_loop)."""
        return np.r_[0., coefficients] if self.one_loop is not None else coefficients

    @property
    def linear_indices(self) -> tuple[int, ...]:
        return tuple(range(self.parameter_count-self.curvature_count))

    @property
    def bounded_indices(self) -> tuple[int, ...]:
        return ()

    def _shape(self, u, c: float, coefficients):
        """(u/c)^2 (1-w)^q E(w) and its u-derivative; object (gvar) arrays pass through."""
        w = u/(u+c)
        q = self.envelope
        if self.basis=='chebyshev':
            e=np.polynomial.chebyshev.chebval(2*w-1,coefficients)
            de=2*np.polynomial.chebyshev.chebval(2*w-1,np.polynomial.chebyshev.chebder(coefficients))
        else:
            e = np.polynomial.polynomial.polyval(w, coefficients)
            de = np.polynomial.polynomial.polyval(w, [k*coefficients[k] for k in range(1, len(coefficients))] or [0.])
        dw = (1-w)**2/c
        value = (u/c)**2*(1-w)**q*e
        derivative = 2*u/c**2*(1-w)**q*e + (u/c)**2*(1-w)**q*de*dw
        if q:
            derivative = derivative - (u/c)**2*q*(1-w)**(q-1)*e*dw
        return value, derivative

    @property
    def ultraviolet_indices(self) -> tuple[int, ...]:
        """Coefficients that survive at g^2 = 0: E(0) of each time power and, with curvature, rho(0)."""
        size = self.degree+1
        indices = [b*size for b in range(len(self.time_powers))]
        if self.curvature:
            indices.append(size)
        return tuple(indices)

    def ultraviolet_limit(self, scaled_inverse_time, values, c: float):
        """delta(beta/g^4) at g^2 -> 0 with the ultraviolet coefficients set to ``values`` (others irrelevant)."""
        parameters = np.zeros(self.parameter_count)
        parameters[list(self.ultraviolet_indices)] = values
        u = 1e-9*c
        return self.evaluate(np.full(np.shape(scaled_inverse_time), u), np.asarray(scaled_inverse_time, float),
                             parameters, c)/u**2

    def ultraviolet_prior(self, observable: str | None, c: float) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
        """(block indices, R, t): R theta - t ~ N(0, 1) for the ultraviolet coefficients theta of one operator block.

        The perturbative Delta(t/a^2) of that operator is fitted with the member's own g^2 = 0 form. Errors
        ``correlated`` across flow times (default: envelopes and systematics) give the covariance d d^T of the
        response d to shifting the whole curve by its errors, plus independent shape freedom at nodes spaced
        ``node_spacing`` in ln(t/a^2) (conservative, independent of the grid density); independent errors give
        (J^T W J)^-1. Both are inflated by chi^2/dof when the member's form misses the perturbative curve."""
        from scipy.optimize import least_squares
        times, delta, error = self.ultraviolet.data(observable)
        s = self.reference_time/times
        n = len(self.ultraviolet_indices)
        if len(times) <= n:
            raise ValueError('the ultraviolet constraint needs more flow times than constrained coefficients')
        start = np.zeros(n)
        start[0] = np.mean(delta/s)*c**2
        residual = lambda theta: (self.ultraviolet_limit(s, theta, c) - delta)/error
        fit = least_squares(residual, start, method='lm', xtol=1e-14, ftol=1e-14)
        jacobian = fit.jac
        chi2 = float(np.sum(fit.fun**2))
        independent = np.linalg.inv(jacobian.T @ jacobian)
        inflation = max(1., chi2/(len(times) - n))
        if self.ultraviolet.correlated:
            shift = independent @ jacobian.T @ np.ones(len(times))      # response to Delta -> Delta + error
            # shape freedom: independent errors only at nodes spaced node_spacing in ln(t/a^2)
            nodes, last = [], -np.inf
            for i, value in enumerate(np.log(times)):
                if value - last >= self.ultraviolet.node_spacing - 1e-12:
                    nodes.append(i); last = value
            if len(nodes) <= n:
                raise ValueError('too few independent nodes in the ultraviolet constraint window for its coefficients')
            shape = np.linalg.inv(jacobian[nodes].T @ jacobian[nodes])
            covariance = np.outer(shift, shift) + shape*inflation
        else:
            covariance = independent*inflation
        root = np.linalg.inv(np.linalg.cholesky(covariance))     # R C R^T = 1
        return self.ultraviolet_indices, root, root @ fit.x

    def evaluate(self, u, scaled_inverse_time, parameters, c: float, beta=None, beta_derivative=None):
        """Free part of delta beta at u (unscaled g²) and s = reference_time*a²/t (one_loop_term excluded)."""
        size = self.polynomial_count
        if self.spacing is not None:
            envelope, z = self.spacing.factor(np.asarray(scaled_inverse_time, dtype=float)/self.reference_time)
            return envelope*sum(z**k*self._shape(u, c, self._polynomial(parameters[k*size:(k+1)*size]))[0]
                                for k in range(self.spacing.degree+1))
        if self.curvature:
            s = scaled_inverse_time
            rho = np.polynomial.polynomial.polyval(u/(u+c), parameters[size:size+self.curvature_count])
            factor = 1+rho*s if self.curvature == 'proportional' else 1/(1-rho*s)
            return s*self._shape(u, c, self._polynomial(parameters[:size]))[0]*factor
        if self.level == 'beta':
            return sum(scaled_inverse_time**j*self._shape(u, c, self._polynomial(parameters[b*size:(b+1)*size]))[0]
                       for b, j in enumerate(self.time_powers))
        if beta is None or beta_derivative is None:
            raise ValueError('the coupling-level cutoff needs the continuum beta and its derivative')
        h, dh = self._shape(u, c, parameters)
        return scaled_inverse_time*(h + beta*dh - beta_derivative*h)


@dataclass(frozen=True)
class UltravioletConstraint:
    """Lattice-perturbation-theory value of the cutoff term at the UV fixed point, per operator.

    At g^2 = 0 and finite a^2/t, beta/g^4 equals -b0 plus a one-loop lattice artifact Delta(t/a^2) (the
    continuum limit of beta/g^4 is -b0, i.e. Delta -> 0; at finite cutoff the one-loop coefficient of the lattice coupling carries a^2/t
    terms). ``values`` and ``errors`` hold Delta at ``flow_times`` (t/a^2) for each operator, as computed in
    lattice perturbation theory for the production discretization; ``source`` records where they come from.
    ``times`` optionally restricts the flow times used; ``correlated`` (default) treats the errors as coherent
    across flow times (envelopes, systematics), not as independent pseudo-data. Imposed on CutoffCompactified as Gaussian priors on
    the coefficients that survive at g^2 = 0 (E(0), and rho(0) with curvature), fitted per member with its own
    g^2 = 0 form. Off unless a CutoffCompactified is given one.
    """
    flow_times: tuple[float, ...]
    values: tuple[tuple[str, tuple[float, ...]], ...]
    errors: tuple[tuple[str, tuple[float, ...]], ...]
    times: tuple[float, float] | None = None
    source: str = ''
    correlated: bool = True
    node_spacing: float = 0.25

    def __post_init__(self) -> None:
        times = tuple(float(t) for t in self.flow_times)
        if len(times) < 2 or not all(np.isfinite(times)) or min(times) <= 0:
            raise ValueError('flow_times must be at least two positive t/a^2 values')
        object.__setattr__(self, 'flow_times', times)
        for name in ('values', 'errors'):
            table = dict(getattr(self, name)) if not isinstance(getattr(self, name), dict) else getattr(self, name)
            table = tuple(sorted((str(op), tuple(float(v) for v in vals)) for op, vals in dict(table).items()))
            if any(len(v) != len(times) or not np.all(np.isfinite(v)) for _, v in table):
                raise ValueError(f'{name} needs one finite value per flow time for every operator')
            object.__setattr__(self, name, table)
        if [op for op, _ in self.values] != [op for op, _ in self.errors]:
            raise ValueError('values and errors must cover the same operators')
        if any(e <= 0 for _, v in self.errors for e in v):
            raise ValueError('errors must be positive')
        if self.times is not None:
            low, high = map(float, self.times)
            if not low < high:
                raise ValueError('times must be an increasing pair')
            object.__setattr__(self, 'times', (low, high))

    @property
    def operators(self) -> tuple[str, ...]:
        return tuple(op for op, _ in self.values)

    def data(self, observable: str | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(t/a^2, Delta, error) for one operator within ``times``."""
        if observable is None:
            if len(self.values) != 1:
                raise ValueError('the fitted operator is unknown: give a single-operator constraint or fit with observables')
            observable = self.operators[0]
        if observable not in self.operators:
            raise ValueError(f'no ultraviolet constraint for operator {observable!r}')
        times = np.asarray(self.flow_times)
        keep = np.ones(len(times), bool) if self.times is None else (times >= self.times[0]) & (times <= self.times[1])
        return times[keep], np.asarray(dict(self.values)[observable])[keep], np.asarray(dict(self.errors)[observable])[keep]
