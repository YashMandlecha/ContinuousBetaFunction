"""Public interface to the one-loop lattice artifact Delta(t/a^2; Nf) of the gradient-flow coupling.

Definition (Curtis Peterson; derivation in the PDF, docs/research/lattice_pt_one_loop/). At fixed t/a^2 the tree-level-normalized coupling expands as
g^2 = g0^2 (1 + X1 g0^2 + O(g0^4)). Its flow beta function at g^2 -> 0 is beta/g^4 = -t dX1/dt, and
    Delta(t/a^2; Nf) = -t dX1/dt + b0(Nf),   b0(Nf) = (11 - 2 Nf/3)/(16 pi^2),
so Delta -> 0 in the continuum (t/a^2 -> infinity). Delta is linear in Nf: Delta = gauge part + Nf x per-flavour part.

Two evaluators share one data set shipped in one_loop/data/:
- OneLoopDelta.exact / .x1: the exact representation (agents A and B), about 0.3-0.5 s per new t;
- OneLoopDelta.__call__ (alias .delta): the fast path (agent A, 2026-11-01), ~0.1-1 us per t, vectorised. It is a
  piecewise Chebyshev table in ln t on [1e-3, 1e16], a Chebyshev branch in t on [0, 1e-3), and an asymptotic
  branch (c1 ln t + c0)/t above 1e16. All three were built from and checked against the exact evaluator.

Errors: OneLoopDelta.errors returns a DeltaErrors record. Each error source is a shape in t, fully correlated across
t, carried by one nuisance parameter (the measured joint inner-quadrature systematic by two continuous shapes); the
sampling covariance of that measurement is separate. Treating each nuisance as N(0,1) (bounds used as 1-sigma) is a modelling choice of this toolkit, not a
consequence of the bounds. DeltaErrors.covariance() is then the covariance of Delta itself over t. A fit whose
residuals depend on Delta through a response J adds J C J^T. The errors of different operators are given
separately; their joint (cross-operator) covariance is not provided.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType
from typing import Callable, Mapping

import numpy as np

from .one_loop import _fast_table as _ft

OPERATORS = ('p', 'c', 's')
OPERATOR_NAMES = MappingProxyType({'p': 'plaquette', 'c': 'clover', 's': 'tree-level Symanzik (LW)'})


class LatticePTError(ValueError):
    """Unsupported input (operator, flow time, Nf)."""


@dataclass(frozen=True)
class Discretization:
    """The lattice setup this artifact describes. Delta depends on every field, and no other setup is supported."""
    gauge_action: str = 'tree-level Luscher-Weisz (c0 = 5/3, c1 = -1/12), MILC normalization beta = 10/g0^2'
    gauge_fixing: str = 'Feynman gauge (the gauge-invariant result does not depend on it)'
    flow: str = 'Wilson flow'
    fermions: str = 'HISQ, one unrooted field = Nf 4; other Nf scale the per-flavour piece (rooting assumed)'
    volume: str = 'infinite volume'
    normalization: str = 'tree-level normalized coupling (infinite-volume tree level)'
    operators: tuple = OPERATORS


@dataclass(frozen=True, eq=False)
class DeltaErrors:
    """Error model of Delta at the flow times t, for one operator and Nf.

    nuisances: name -> 1-sigma shape (array over t). Each shape is one N(0,1) nuisance parameter that is fully
        correlated in t. The 18 bounded sources enter at their bound (a conservative 1-sigma; constant in t, so very
        conservative at small t). Fast-path interpolation and the large-t coefficients are measured. The sampled
        joint inner-quadrature systematic of magnitude m(t) enters as two continuous shapes,
            m tanh(s/sigma)  and  m sech(s/sigma),
        with s the signed primary estimate and sigma the shipped (inflated, larger-of-two) sampling SD. Near a sign
        change of s the unsigned part dominates, and it is positively correlated across the change by construction. Their squares sum to m^2, so its variance is
        m^2 at every t, without the artificial anti-correlation a sign flip would create (toolkit choice). Between
        the 421 flow times where it was measured, m and s are interpolated in ln t. Names: ERROR_SOURCE_NAMES;
        fermion-loop sources scale with |Nf|/4, combined gauge+fermion sources with max(1, |Nf|/4).
    o2_systematic: m(t), the magnitude of the measured joint inner-quadrature systematic.
    o2_sampling_sd: the sampling SD of that measurement at each t.
    o2_sampled_covariance: its sampling covariance over t (built on first access: n_t x n_t).
    Delta_true(t) = Delta(t) + sum_r nu_r e_r(t) + eps(t),  nu_r ~ N(0,1),  eps ~ N(0, o2_sampled_covariance).
    """
    t: np.ndarray
    op: str
    nf: float
    nuisances: Mapping[str, np.ndarray]
    o2_systematic: np.ndarray
    o2_sampling_sd: np.ndarray

    @cached_property
    def o2_sampled_covariance(self) -> np.ndarray:
        """Dense n_t x n_t sampling covariance (rows of the low-rank factor; see factors())."""
        G = self._o2_rows()
        return G @ G.T

    def _o2_rows(self, rtol: float = 1e-12) -> np.ndarray:
        # Rows interpolated between the stored flow times and rescaled to norm o2_sampling_sd(t): exact diagonal,
        # interpolated correlation (toolkit choice).
        return _ft.o2_covariance_factor(self.t, self.op, sd=self.o2_sampling_sd, rtol=rtol)

    def covariance(self) -> np.ndarray:
        """Covariance of Delta over t, with all nuisances marginalised: sum_r e_r e_r^T + o2_sampled_covariance.
        Dense n_t x n_t; for many flow times use factors() instead."""
        E = np.array([np.ravel(v) for v in self.nuisances.values()])
        return E.T @ E + self.o2_sampled_covariance

    def factors(self, rtol: float = 1e-12) -> tuple[np.ndarray, tuple[str, ...]]:
        """Low-rank form of covariance(): F (n_t x r) with F F^T = covariance(), and the column names.

        The columns are the nuisance shapes, then the eigen-factors of the sampled covariance on its stored flow
        times (eigenvalues below rtol x the largest dropped): 22 shapes + 54 factors = 76 columns at the default
        rtol, whatever n_t is. Prefer this to covariance() for many flow times or for correlated values (gvars())."""
        names = tuple(self.nuisances)
        E = np.array([np.ravel(v) for v in self.nuisances.values()]).T
        G = self._o2_rows(rtol)
        return np.hstack([E, G]), names + tuple(f'sampling factor {j}' for j in range(G.shape[1]))

    def gvars(self, values):
        """Correlated gvar values of Delta at these flow times.

        Each error source and each sampling factor is one N(0,1) gvar primary, created once per (operator, column)
        and REUSED by every later call. So values built in separate calls (per ensemble, per t-subset, per Nf) keep
        their full correlation. Different operators get different primaries (no cross-operator covariance is
        provided). Outputs are formed with gv.gvar_function (one pass per output), following AGENTS.md ('Cost of
        correlated values'): memory n_t x r x 12 bytes, r = 76."""
        import gvar as gv
        values = np.broadcast_to(np.asarray(values, float), self.t.shape)
        F, names = self.factors()
        z = _primaries(self.op, names)
        return np.array([gv.gvar_function(z, float(v), row) for v, row in zip(values, F)], dtype=object)

    def sd(self) -> np.ndarray:
        """Total 1-sigma error of Delta at each t (square root of the covariance diagonal; no n_t x n_t matrix)."""
        return np.sqrt(np.sum([np.ravel(v)**2 for v in self.nuisances.values()], axis=0) + self.o2_sampling_sd**2)

    def envelope(self, k: float = 3.0) -> np.ndarray:
        """Acceptance envelope: sum of the bounded and measured |shapes| + the measured systematic m(t) + k x the
        sampling SD.

        This is a hybrid worst-case criterion, not a Gaussian k-sigma interval of covariance() (that would be
        k*sd()). With k = 3 it is the number the 1e-6 target was checked against: maximum 9.83e-7 over t at Nf = 4,
        below 1e-6 for |Nf| <= 5 (the fermion-loop sources grow with |Nf|; 1.04e-6 at Nf = 8)."""
        others = [np.abs(np.ravel(v)) for k_, v in self.nuisances.items() if not k_.startswith(_O2)]
        return np.sum(others, axis=0) + self.o2_systematic + k*self.o2_sampling_sd

    def report(self) -> str:
        env = self.envelope(3.0); i = int(np.argmax(env))
        rows = sorted(((float(np.max(np.abs(v))), k) for k, v in self.nuisances.items()), reverse=True)
        lines = [f"Delta errors, operator {self.op}, Nf = {self.nf:g}, {self.t.size} flow times",
                 f"  max acceptance envelope (bounds + systematic + 3 sampling SD) {env[i]:.3e} at t/a^2 = {self.t[i]:.4g}; "
                 f"max total 1-sigma {self.sd().max():.3e}",
                 '  nuisances (max |shape| over the requested t):']
        lines += [f"    {v:.2e}  {k}" for v, k in rows]
        lines.append(f"  joint inner quadrature, sampling SD (max): {self.o2_sampling_sd.max():.2e}")
        return '\n'.join(lines)


# Readable names for the error sources (the fast table stores the research labels; these are the public names).
ERROR_SOURCE_NAMES = MappingProxyType({
    'interpolation': 'fast-path interpolation',
    'ir_coefficient_spread': 'large-t asymptotic coefficients',
    'O2_nuisance_mode': 'joint inner quadrature (measured)',
    'ledger: static cubic endpoint': 'flow vertex: static endpoint',
    'ledger: quartic flow and observable': 'flow and observable: quartic vertex',
    'ledger: outer momentum rule': 'outer momentum quadrature',
    'ledger: upper angular': 'angular quadrature, large-u shell',
    'ledger: middle angular': 'angular quadrature, intermediate-u shell',
    'ledger: deep angular': 'angular quadrature, small-u shell',
    'ledger: action-cubic inner rule': 'inner quadrature, action vertex',
    'ledger: gauge insertion: IV radial point-mass rule': 'gauge self-energy: radial quadrature',
    'ledger: gauge insertion: omitted region': 'gauge self-energy: small-momentum region',
    'ledger: gauge insertion: IV self-energy quadrature': 'gauge self-energy: loop quadrature',
    'ledger: gauge insertion: finite-L UV part': 'gauge self-energy: volume extrapolation',
    'ledger: HISQ insertion: IV radial point-mass rule': 'fermion loop: radial quadrature',
    'ledger: HISQ insertion: IV vacuum-polarisation quadrature': 'fermion loop: loop quadrature',
    'ledger: HISQ insertion: finite-L volume model': 'fermion loop: volume extrapolation',
    'ledger: evaluation arithmetic': 'evaluation arithmetic',
    'ledger: gauge and HISQ insertions: S^3 design average': 'self-energies: angular average',
    'ledger: deep IR': 'deep infrared region',
    'ledger: exchanged-Gaussian wrap discontinuity': 'Gaussian reference: periodic wrap',
})


def _public_name(key: str) -> str:
    for prefix, name in ERROR_SOURCE_NAMES.items():
        if key == prefix or key.startswith(prefix):
            return name
    return key.replace('ledger: ', '')


_O2 = 'joint inner quadrature (measured)'
_PRIMARIES: dict = {}


def _primaries(op, names):
    """Process-wide N(0,1) gvar primaries, one per (operator, error-model column), created on first use."""
    import gvar as gv
    missing = [n for n in names if (op, n) not in _PRIMARIES]
    if missing:
        for n, g in zip(missing, gv.gvar(np.zeros(len(missing)), np.ones(len(missing)))):
            _PRIMARIES[(op, n)] = g
    return np.array([_PRIMARIES[(op, n)] for n in names], dtype=object)


def _check(op, nf) -> float:
    if op not in OPERATORS:
        raise LatticePTError(f"operator must be one of {OPERATORS}, got {op!r}")
    if isinstance(nf, (bool, np.bool_)) or np.ndim(nf) != 0:
        raise LatticePTError(f'Nf must be a real scalar, got {nf!r}')
    try:
        nf = float(nf)
    except (TypeError, ValueError):
        raise LatticePTError(f'Nf must be a real scalar, got {nf!r}') from None
    if not np.isfinite(nf):
        raise LatticePTError('Nf must be finite')
    return nf


class OneLoopDelta:
    """One-loop lattice artifact Delta(t/a^2; Nf) for the Discretization above.

    >>> d = OneLoopDelta()
    >>> d(t, 'c', 4)                  # fast path, vectorised, every t >= 0
    >>> e = d.errors(t, 'c', 4)       # DeltaErrors: covariance of Delta (propagate as J C J^T); factors(); gvars()
    >>> d.exact(2.5, 'c', 4)          # exact representation (slow, reference)
    >>> print(d.report())
    """
    discretization = Discretization()

    def __call__(self, t, op: str, nf: float) -> np.ndarray:
        """Delta at flow times t (array-like, t/a^2 >= 0) on the fast path."""
        nf = _check(op, nf)
        try:
            return _ft.delta_fast(t, op, nf)
        except ValueError as exc:
            raise LatticePTError(str(exc)) from None

    delta = __call__

    def errors(self, t, op: str, nf: float) -> DeltaErrors:
        """Error model of Delta at the flow times t (non-empty 1-D array-like of finite t/a^2 >= 0)."""
        nf = _check(op, nf)
        try:
            t = np.atleast_1d(np.asarray(t, float))
        except (TypeError, ValueError):
            raise LatticePTError('flow times must be numeric') from None
        if t.ndim != 1 or t.size == 0:
            raise LatticePTError('errors() needs a non-empty 1-D array of flow times')
        if not np.all(np.isfinite(t)) or np.any(t < 0):
            raise LatticePTError('flow times t/a^2 must be finite and >= 0')
        try:
            _ft.delta_fast(t, op, nf)                 # same domain as the values (a rebuilt table may lack UV/IR branches)
        except ValueError as exc:
            raise LatticePTError(str(exc)) from None
        raw = _ft.delta_fast_errors(t, op, nf)
        nuis = {}
        for k, v in raw.items():
            if k.startswith('report:') or k in ('O2_SD_inflated', 'O2_nuisance_mode'):
                continue
            nuis[_public_name(k)] = np.broadcast_to(np.asarray(v, float), t.shape).copy()
        amp = np.zeros(t.shape)
        if 'O2_nuisance_mode' in raw:
            # Magnitude m: the shipped robust envelope, interpolated as a positive quantity. Its sign pattern (the
            # primary estimate s) enters through two continuous shapes m tanh(s/sigma), m sech(s/sigma): variance m^2,
            # no sign-flip discontinuity (toolkit choice).
            amp = np.abs(np.broadcast_to(np.asarray(raw['report: O2_abs_Total_shipped'], float), t.shape))
            s_ = np.broadcast_to(np.asarray(raw['report: O2_signed_Total_primary'], float), t.shape)
            sig = np.broadcast_to(np.asarray(raw['O2_SD_inflated'], float), t.shape)
            x = np.divide(s_, sig, out=np.zeros(t.shape), where=sig > 0)
            nuis[f'{_O2}, signed part'] = amp*np.tanh(x)
            ex = np.exp(-2*np.abs(x))
            nuis[f'{_O2}, unsigned part'] = amp*2*np.sqrt(ex)/(1 + ex)          # m sech(x), overflow-free
        has_o2 = 'O2_nuisance_mode' in raw
        if not has_o2 or not any(k.startswith('ledger:') for k in raw):
            raise LatticePTError('the fast table carries no error model (it was rebuilt without one); '
                                 'restore the shipped table or attach the error model before using errors()')
        sd = np.broadcast_to(np.asarray(raw['O2_SD_inflated'], float), t.shape).copy()
        return DeltaErrors(t=t, op=op, nf=nf, nuisances=MappingProxyType(nuis), o2_systematic=amp, o2_sampling_sd=sd)

    @cached_property
    def _exact(self):
        from .one_loop import OneLoopAllT
        return OneLoopAllT.from_json(str(_ft.TABLE.with_name('one_loop_all_t_lw_hisq.json')))

    def exact(self, t, op: str, nf: float):
        """Delta from the stored representation evaluated analytically in t (t/a^2 > 0). Slow: about 0.3-0.5 s per new
        t; use for checks."""
        nf = _check(op, nf)
        return self._exact.delta(t, op, nf)

    def x1(self, t, op: str, nf: float):
        """(X1, -t dX1/dt) from the exact representation."""
        nf = _check(op, nf)
        return self._exact.x1(t, op, nf)

    @property
    def fast_path_metadata(self) -> Mapping:
        return MappingProxyType(_ft._table()[1])

    @property
    def status(self) -> str:
        return json.loads(_ft.TABLE.with_name('one_loop_all_t_lw_hisq.json').read_text())['status']

    @property
    def ready_for_fit(self) -> bool:
        return bool(json.loads(_ft.TABLE.with_name('one_loop_all_t_lw_hisq.json').read_text())['ready_for_fit'])

    def report(self, references: bool = True) -> str:
        """Plain-text summary: definition, setup, validity, accuracy, error model, provenance and references."""
        meta = _ft._table()[1]; D = self.discretization
        tt = np.geomspace(1e-5, 1e16, 421)
        env = {op: self.errors(tt, op, 4).envelope(3.0) for op in OPERATORS}
        worst = max(OPERATORS, key=lambda o: env[o].max()); iw = int(np.argmax(env[worst]))
        L = ['One-loop lattice artifact Delta(t/a^2; Nf) of the gradient-flow coupling (betafn._analysis_engine.theory.lattice_pt)',
             '',
             'Definition: g^2 = g0^2 (1 + X1 g0^2 + ...), Delta = -t dX1/dt + b0(Nf), b0 = (11 - 2Nf/3)/(16 pi^2);',
             '            Delta -> 0 as t/a^2 -> infinity; Delta = gauge part + Nf x per-flavour part.',
             'Setup:']
        L += [f"  {k.replace('_', ' ')}: {getattr(D, k)}" for k in ('gauge_action', 'gauge_fixing', 'flow', 'fermions', 'volume', 'normalization')]
        L += [f"  operators: " + ', '.join(f"{o} = {OPERATOR_NAMES[o]}" for o in OPERATORS),
              '',
              f"Ready for fits: {self.ready_for_fit}",
              f"Validity: every t/a^2 >= 0 (fast path: t < {meta['t_min']:g} small-t branch, ln-t table to {meta['t_max']:g}, "
              f"(c1 ln t + c0)/t above). Any finite Nf is evaluable (per-flavour piece scaled; rooting assumed for Nf != 4).",
              f"Accuracy at Nf = 4: max over t in [1e-5, 1e16] of the acceptance envelope (bounds + measured systematic + 3 sampling SD) = {env[worst][iw]:.3e} "
              f"(operator {worst}, t/a^2 = {tt[iw]:.3g}); target 1e-6 absolute. Below 1e-6 for |Nf| <= 5; the fermion-loop "
              f"bounds scale with |Nf|/4, giving 1.04e-6 at Nf = 8.",
              f"Fast path vs exact: max |difference| {max(meta['max_abs_interp_error_gauge'][o] + 4*meta['max_abs_interp_error_ferm'][o] for o in OPERATORS):.1e} "
              f"(ln-t table, Nf = 4), measured at all between-node midpoints.",
              '',
              'Error model (DeltaErrors): bounded ledger rows, interpolation and IR-coefficient terms, and one O2 nuisance,',
              '  each fully correlated in t, plus the O2 sampling covariance. O2 (the joint inner-rule error) is MEASURED',
              '  against a converged high-order reference by stratified sampling plus an exact k = 0 sum; its SD is a',
              '  sampling estimate with a heavy tail, not a bound. Bounded rows are bounds by construction.',
              '',
              f"Data: one_loop/data/one_loop_all_t_lw_hisq.json (sha256 {meta.get('artifact_sha256', '?')[:16]}...), fast tables beside it.",
              'Authors: agent A (Claude) and agent B (Codex), audited by agent C (Claude), for Curtis Peterson, 2026-10-29..11-01.',
              'Full record: lattice_pt/archive/ (research code); write-up: docs/research/lattice_pt_one_loop/.']
        if references:
            try:
                from .references import references as _refs, format_reference
                L += ['', 'References:'] + [f"  [{r.key}] {format_reference(r)}" for r in _refs()]
            except ImportError:
                L += ['', 'References: (registry missing)']
        return '\n'.join(L)

    def __repr__(self):
        return 'OneLoopDelta(LW gauge action, Wilson flow, HISQ, infinite volume; operators p, c, s)'


_DEFAULT = OneLoopDelta()


def delta(t, op: str, nf: float) -> np.ndarray:
    """Delta(t/a^2; Nf) on the fast path (module-level convenience for OneLoopDelta()(t, op, nf))."""
    return _DEFAULT(t, op, nf)


def delta_errors(t, op: str, nf: float) -> DeltaErrors:
    """Error model of Delta at the flow times t (module-level convenience for OneLoopDelta().errors)."""
    return _DEFAULT.errors(t, op, nf)


def report(references: bool = True) -> str:
    """Plain-text report of the one-loop artifact, including the reference list."""
    return _DEFAULT.report(references)
