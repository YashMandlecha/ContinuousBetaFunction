"""Fast tabulated evaluation of Delta(t/a^2; Nf) for fit loops (agent A, 2026-11-01; toolkit choice: the exact evaluator
is too slow for fit loops, so a validated table is shipped beside it).

The exact evaluator (OneLoopAllT) is unchanged and remains the reference. This module adds a regenerable table:
piecewise Chebyshev interpolation in x = ln t on segments of width ln(10)/per_decade over [t_min, t_max], stored as local
power coefficients in s = (x - c_k)/h_k in [-1, 1] (Horner). Stored separately per operator for the gauge part A + B and the
per-flavour HISQ part F of -t dX1/dt, so
    Delta(t, Nf) = (A + B)(t) + Nf F(t) + b0(Nf),      b0(Nf) = (11 - 2 Nf/3)/(16 pi^2).
IR branch t > t_max: per part, Delta_part(t) = (c1 ln t + c0)/t with c1, c0 read off the EXACT evaluator by two-point
determinations of r(t) = t Delta_part(t) across t in [1e4, 1e8] (central: the (1e6, 1e8) pair; error: spread over all
adjacent half-decade pairs); next order O(ln^2 t / t^2). Values below the smallest normal double are flushed to exactly 0.
UV branch t in [0, t_min): each part f(t) = -t dX/dt piece vanishes at t = 0 and is analytic near t = 0 (E0(0) > 0), so f = t g(t) with g interpolated by
Chebyshev in t (not ln t) on [0, t_min] at uv_degree+1 first-kind nodes from the exact evaluator; Delta(0) = b0(Nf) exactly.
Its error is MEASURED (exact evaluator at 20 log-spaced points in [1e-6, t_min] and continuity with the ln-t table at t_min),
not a rigorous Taylor-remainder bound: an exact moment-derived series through all special-function reference terms is not
implemented. t < 0: error.
VALIDATION is part of the build: the exact evaluator at the midpoint between every pair of consecutive interpolation nodes
(and at segment edges); the measured max |interpolant - exact| is stored per operator and part and returned by
delta_fast_errors. Evaluation: vectorised searchsorted + Horner (no Python loop over t)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from betafn._analysis_engine.core.artifact_metadata import file_sha256, load_npz, save_npz

OPS = ('p', 'c', 's')
TABLE = Path(__file__).with_name('data')/'one_loop_all_t_fast_table.npz'
_TABLE_KIND = 'theory.lattice_pt.one_loop.fast_table'
_O2_COV_KIND = 'theory.lattice_pt.one_loop.o2_covariance'


def _read_table(path):
    with load_npz(path, _TABLE_KIND) as archive:
        tab = {name: archive[name] for name in archive.files}
    return tab, json.loads(str(tab['meta']))


def _check_branch_source(artifact, meta):
    expected = meta.get('artifact_sha256')
    if expected is not None and file_sha256(artifact) != expected:
        raise ValueError('the existing table belongs to a different artifact')


def b0(nf):
    return (11 - 2*np.asarray(nf, float)/3)/(16*np.pi**2)

def _cheb_s(d):
    return np.sort(np.cos(np.pi*(np.arange(d + 1) + .5)/(d + 1)))

_MODEL = None
def _init(path):
    global _MODEL
    from . import OneLoopAllT
    _MODEL = OneLoopAllT.from_json(path)

def _eval(t):
    """[gauge(3), ferm(3)] = [A+B, F] of -t dX1/dt at t (exact evaluator)."""
    P = _MODEL._pieces(float(t))[1]
    return np.r_[P[0] + P[1], P[2]]

def build_uv_branch(artifact=None, t_min=1e-3, uv_degree=8, path=TABLE, verbose=False):
    """Add/replace the UV branch on [0, t_min) in an existing table (exact evaluator at uv_degree+1 nodes + 20 validation points)."""
    tab, meta = _read_table(path)
    artifact = Path(artifact) if artifact else Path(__file__).with_name('data')/'one_loop_all_t_lw_hisq.json'
    _check_branch_source(artifact, meta)
    _init(str(artifact)); s = np.cos(np.pi*(np.arange(uv_degree + 1) + .5)/(uv_degree + 1)); tn = t_min*(s + 1)/2
    G = np.array([_eval(t)/t for t in tn])                                                  # g = f/t, [nodes, 6]
    C = np.stack([np.polynomial.chebyshev.cheb2poly(np.polynomial.chebyshev.chebfit(s, G[:, q], uv_degree)) for q in range(6)])
    tv = np.r_[np.geomspace(1e-6, t_min, 20)]; ex = np.array([_eval(t) for t in tv])
    sv = 2*tv/t_min - 1; fit = np.array([tv*np.polynomial.polynomial.polyval(sv, C[q]) for q in range(6)]).T
    err = np.abs(fit - ex).max(axis=0)
    tab['uv_coef'] = C
    cont = np.array([abs(_horner_main(np.array([t_min*(1 - 1e-12)]), q, tab, meta)[0][0] - t_min*np.polynomial.polynomial.polyval(1 - 2e-12, C[q])) for q in range(6)])
    meta.update(uv_degree=uv_degree, uv_t_min=t_min, uv_validation_points=tv.tolist(),
                uv_max_abs_error_gauge=dict(zip(OPS, err[:3].tolist())), uv_max_abs_error_ferm=dict(zip(OPS, err[3:].tolist())),
                uv_continuity_at_t_min_gauge=dict(zip(OPS, cont[:3].tolist())), uv_continuity_at_t_min_ferm=dict(zip(OPS, cont[3:].tolist())),
                uv_error_basis='MEASURED vs exact evaluator (not a rigorous Taylor-remainder bound)')
    tab['meta'] = json.dumps(meta)
    save_npz(path, _TABLE_KIND, **tab)
    _CACHE.clear()
    if verbose: print(json.dumps({k: v for k, v in meta.items() if k.startswith('uv_') and k != 'uv_validation_points'}, indent=1))
    return meta

GAUGE_INF = -11/(16*np.pi**2); FERM_INF = 1/(24*np.pi**2)     # continuum limits of A+B and F

def build_ir_branch(artifact=None, path=TABLE, verbose=False):
    """Add/replace the IR branch: c1, c0 per part from the exact evaluator on [1e4, 1e8]; validation at 1e8 and t_max."""
    tab, meta = _read_table(path)
    artifact = Path(artifact) if artifact else Path(__file__).with_name('data')/'one_loop_all_t_lw_hisq.json'
    _check_branch_source(artifact, meta)
    _init(str(artifact)); T = 10**np.arange(4, 8.001, .5); inf = np.r_[np.full(3, GAUGE_INF), np.full(3, FERM_INF)]
    R = np.array([t*(_eval(t) - inf) for t in T]); L = np.log(T)                              # r(t) per part [n_t, 6]
    c1p = (R[1:] - R[:-1])/(L[1:, None] - L[:-1, None]); c0p = R[:-1] - c1p*L[:-1, None]
    i6, i8 = int(np.argmin(abs(T - 1e6))), int(np.argmin(abs(T - 1e8)))
    c1 = (R[i8] - R[i6])/(L[i8] - L[i6]); c0 = R[i6] - c1*L[i6]
    d1 = np.max(np.abs(c1p - c1), axis=0); d0 = np.max(np.abs(c0p - c0), axis=0)
    tv = np.array([1e8, meta['t_max'], 1e16]); ex = np.array([_eval(t) - inf for t in tv]); br = (c1*np.log(tv)[:, None] + c0)/tv[:, None]
    tm = meta['t_max']; tabv = np.array([_horner_main(np.array([tm*(1 - 1e-12)]), q, tab, meta)[0][0] for q in range(6)]) - inf
    meta.update(ir_c1=c1.tolist(), ir_c0=c0.tolist(), ir_c1_spread=d1.tolist(), ir_c0_spread=d0.tolist(), ir_window=[1e4, 1e8],
                ir_validation_t=tv.tolist(), ir_validation_abs_err=np.abs(br - ex).max(axis=1).tolist(),
                ir_continuity_at_t_max=np.abs((c1*np.log(tm) + c0)/tm - tabv).tolist(), ir_next_order='O(ln^2 t / t^2)',
                ir_parts='(A+B) - (-11/(16pi^2)) and F - 1/(24pi^2), per operator p,c,s')
    tab['ir_c1'] = c1; tab['ir_c0'] = c0; tab['meta'] = json.dumps(meta)
    save_npz(path, _TABLE_KIND, **tab)
    _CACHE.clear()
    if verbose: print(json.dumps({k: v for k, v in meta.items() if k.startswith('ir_')}, indent=1))
    return meta

def build_fast_table(artifact=None, t_min=1e-3, t_max=1e16, per_decade=2, degree=12, nproc=1, out=TABLE, verbose=False):
    """Regenerate the fast table from the exact evaluator; returns the table dict (also saved to `out` unless None)."""
    artifact = Path(artifact) if artifact else Path(__file__).with_name('data')/'one_loop_all_t_lw_hisq.json'
    sha = file_sha256(artifact)
    old = old_meta = None
    if out is not None and Path(out).exists():                       # checks first: no evaluation is wasted
        old, old_meta = _read_table(out)
        if old_meta.get('artifact_sha256') != sha and ('envelopes' in old_meta or 'uv_coef' in old or 'ir_c1' in old):
            raise ValueError('the existing table belongs to a different artifact (its error model and UV/IR branches '
                             'cannot be carried over); write to a new path, then attach a matching error model')
    nseg = int(np.ceil(per_decade*np.log10(t_max/t_min) - 1e-9))
    xe = np.log(t_min) + np.arange(nseg + 1)*np.log(10)/per_decade; xe[-1] = max(xe[-1], np.log(t_max))
    c = (xe[:-1] + xe[1:])/2; h = (xe[1:] - xe[:-1])/2; s = _cheb_s(degree)
    sm = np.r_[-1., (s[:-1] + s[1:])/2, 1.]                                   # validation: between-node midpoints + edges
    tn = np.exp(c[:, None] + h[:, None]*s[None, :]); tv = np.exp(c[:, None] + h[:, None]*sm[None, :])
    allt = np.r_[tn.ravel(), tv.ravel()]
    if nproc > 1:
        from multiprocessing import get_context
        with get_context('fork').Pool(nproc, initializer=_init, initargs=(str(artifact),)) as pool: vals = np.array(pool.map(_eval, allt, chunksize=4))
    else:
        _init(str(artifact)); vals = np.array([_eval(t) for t in allt])
    vn = vals[:tn.size].reshape(nseg, degree + 1, 6); vv = vals[tn.size:].reshape(nseg, len(sm), 6)
    C = np.empty((6, nseg, degree + 1))
    for k in range(nseg):
        for q in range(6):
            C[q, k] = np.polynomial.chebyshev.cheb2poly(np.polynomial.chebyshev.chebfit(s, vn[k, :, q], degree))
    fit = np.stack([np.polynomial.polynomial.polyval(sm, C[:, k].T) for k in range(nseg)], 0)     # [nseg, q, len(sm)]
    err = np.abs(np.transpose(fit, (0, 2, 1)) - vv)                                                # [nseg, len(sm), 6]
    maxerr = err.max(axis=(0, 1)); worst = np.unravel_index(np.argmax(err.max(axis=1)), (nseg, 6))
    meta = dict(t_min=t_min, t_max=t_max, per_decade=per_decade, degree=degree, nseg=nseg, n_exact_evaluations=int(allt.size),
                artifact=str(artifact.name), artifact_sha256=sha,
                max_abs_interp_error_gauge=dict(zip(OPS, maxerr[:3].tolist())), max_abs_interp_error_ferm=dict(zip(OPS, maxerr[3:].tolist())),
                worst_segment_t=[float(np.exp(xe[worst[0]])), float(np.exp(xe[worst[0] + 1]))],
                validation='exact evaluator at all between-node midpoints and segment edges')
    # Keep the attached error model (ledger envelopes, measured joint inner-quadrature systematic) and the UV/IR
    # branches of the table being replaced: they do not depend on the interpolation nodes. Refuse to drop them
    # silently when the artifact changed (the error model belongs to a specific artifact).
    tab = dict(xe=xe, c=c, h=h, coef=C)
    if old is not None:
        # The error model belongs to the artifact, not to the table range: carry it. The UV/IR branches join the
        # table at t_min/t_max: carry them only when the range is unchanged; otherwise drop them (rebuild with
        # build_uv_branch/build_ir_branch; until then delta_fast raises outside [t_min, t_max]).
        carry = {'envelopes': True}
        if old_meta.get('uv_t_min') == t_min and old_meta.get('t_min') == t_min:
            carry.update({k: True for k in old_meta if k.startswith('uv_')}); tab['uv_coef'] = old['uv_coef']
        if old_meta.get('t_max') == t_max and 'ir_c1' in old:
            carry.update({k: True for k in old_meta if k.startswith('ir_')}); tab['ir_c1'] = old['ir_c1']; tab['ir_c0'] = old['ir_c0']
        meta.update({k: old_meta[k] for k in carry if k in old_meta})
    tab['meta'] = json.dumps(meta)
    if out is not None: save_npz(out, _TABLE_KIND, **tab)
    if verbose: print(json.dumps(meta, indent=1))
    _CACHE.clear()
    return tab

_CACHE = {}
def _table():
    if 'tab' not in _CACHE:
        _CACHE['tab'], _CACHE['meta'] = _read_table(TABLE)
    return _CACHE['tab'], _CACHE['meta']

def _horner_main(t, q, tab, meta):
    x = np.log(t)
    xe = tab['xe']; k = np.clip(np.searchsorted(xe, x, side='right') - 1, 0, len(xe) - 2)
    s = (x - tab['c'][k])/tab['h'][k]; C = tab['coef'][q][k]
    v = C[..., -1]
    for j in range(C.shape[-1] - 2, -1, -1): v = v*s + C[..., j]
    return v, t > meta['t_max']

def _horner(t, q):
    tab, meta = _table(); t = np.asarray(t, float)
    if np.any(~np.isfinite(t)) or np.any(t < 0): raise ValueError('t/a^2 must be finite and >= 0')
    uv = t < meta['t_min']
    if 'uv_coef' in tab and meta.get('uv_t_min') != meta['t_min']: raise ValueError('UV branch does not join the table at t_min; rebuild it')
    if np.any(uv) and 'uv_coef' not in tab: raise ValueError(f"t/a^2 below the fast-table range t_min={meta['t_min']} (no UV branch built)")
    with np.errstate(divide='ignore'): v, beyond = _horner_main(np.where(uv, meta['t_min'], t), q, tab, meta)
    if np.any(uv):
        Cu = tab['uv_coef'][q]; su = 2*np.where(uv, t, 0.)/meta['uv_t_min'] - 1; g = np.full(t.shape, Cu[-1])
        for j in range(len(Cu) - 2, -1, -1): g = g*su + Cu[j]
        v = np.where(uv, np.where(uv, t, 0.)*g, v)
    return v, beyond

def _ir(t, q):
    tab, _ = _table(); inf = GAUGE_INF if q < 3 else FERM_INF
    with np.errstate(divide='ignore', invalid='ignore'):
        return inf + (tab['ir_c1'][q]*np.log(t) + tab['ir_c0'][q])/t

def delta_fast(t, op, nf):
    """Delta(t/a^2; Nf) for operator op in ('p','c','s'), vectorised over t (array-like), valid for all t >= 0
    (UV branch below t_min, ln-t table up to t_max, 0 above). Raises only for t < 0 or non-finite t."""
    i = OPS.index(op); g, beyond = _horner(t, i); f, _ = _horner(t, 3 + i); tab, _ = _table(); t = np.asarray(t, float)
    if np.any(beyond):
        if 'ir_c1' not in tab: raise ValueError('t above t_max and no IR branch built')
        tt = np.where(beyond, t, 1.0); g = np.where(beyond, _ir(tt, i), g); f = np.where(beyond, _ir(tt, 3 + i), f)
        d = np.where(beyond, (tab['ir_c1'][i] + nf*tab['ir_c1'][3 + i])*np.log(tt)/tt + (tab['ir_c0'][i] + nf*tab['ir_c0'][3 + i])/tt, g + nf*f + b0(nf))
    else:
        d = g + nf*f + b0(nf)
    return np.where(np.abs(d) < np.finfo(float).tiny, 0.0, d)        # flush below the smallest normal double

def delta_fast_errors(t, op, nf):
    """Error model of Delta(t; Nf) on the fast path, dict name -> array of t's shape.
    'interpolation'          : measured max |table - exact| (UV branch below t_min, ln-t table, 0 above t_max);
    'ir_coefficient_spread'  : t > t_max only, (|dc1| ln t + |dc0|)/t from the two-point spread of the IR coefficients;
    'ledger: <row>'          : each bounded ledger row (ALL_T_LEDGER), a constant envelope = its bounded value. Nf scaling by an
                               EXPLICIT row list (ship_o2.py): '[x|nf|/4]' = pure HISQ rows bounded at Nf=4; '[x max(1,|nf|/4)]'
                               = combined gauge+HISQ rows (S^3 design, deep IR, evaluation arithmetic); untagged = gauge/flow rows;
    'O2_nuisance_mode'       : M(t) = sign(Total_primary(t)) x |Total_shipped(t)|, interpolated as a signed array (so its
                               magnitude dips near sign changes). LOW-LEVEL: the fit-ready model is OneLoopDelta.errors,
                               which rebuilds the systematic from the positive envelope and the sign separately;
    'O2_SD_inflated'         : sampling SD of the O2 estimate (diagonal of o2_covariance);
    'report: ...'            : reporting quantities only (|Total_shipped|, signed Total_primary) - NOT additional nuisances.
    HOW TO USE IN A FIT (exact prescription): Delta_true(t) = delta_fast(t) + sum_r nu_r e_r(t) + nu_O2 M(t) + eps(t), with
      - one nu_r ~ N(0,1) per 'ledger:' row, for 'interpolation' and for 'ir_coefficient_spread' (each fully correlated in t);
      - ONE nu_O2 ~ N(0,1) multiplying M(t) (its 1-sigma reaches the shipped robust |Total| envelope at every t and follows
        the sign pattern of the primary estimate);
      - eps ~ N(0, COV_O2): add o2_covariance(t, op) to the data covariance.
    Delta itself is the uncorrected production value (no correction applied; the O2 estimate enters only via M). The robustness
    enlargement (cross-check / consistency inflation) is already inside M and COV_O2."""
    tab, meta = _table(); t = np.asarray(t, float)
    main = meta['max_abs_interp_error_gauge'][op] + abs(nf)*meta['max_abs_interp_error_ferm'][op]
    uv = meta.get('uv_max_abs_error_gauge', {}).get(op, np.nan) + abs(nf)*meta.get('uv_max_abs_error_ferm', {}).get(op, np.nan)
    out = dict(interpolation=np.where(t < meta['t_min'], uv, main))
    if 'ir_c1_spread' in meta:
        i = OPS.index(op); d1 = meta['ir_c1_spread'][i] + abs(nf)*meta['ir_c1_spread'][3 + i]; d0 = meta['ir_c0_spread'][i] + abs(nf)*meta['ir_c0_spread'][3 + i]
        with np.errstate(divide='ignore', invalid='ignore'):
            ir = np.where(t > meta['t_max'], (d1*np.abs(np.log(np.maximum(t, 1.0))) + d0)/np.maximum(t, 1.0), 0.0)
        out['ir_coefficient_spread'] = ir; out['interpolation'] = np.where(t > meta['t_max'], 0.0, out['interpolation'])
    for name, (tn, vals) in meta.get('envelopes', {}).items():
        scale = abs(nf)/4 if name.endswith('[x|nf|/4]') else (max(1.0, abs(nf)/4) if name.endswith('[x max(1,|nf|/4)]') else 1.0)
        out[name] = scale*np.interp(np.log(np.maximum(t, np.asarray(tn)[0])), np.log(np.asarray(tn)), np.asarray(vals)[:, OPS.index(op)] if np.ndim(vals) == 2 else np.asarray(vals))
    return out


def attach_error_envelopes(envelopes, o2_cov=None, path=TABLE):
    """Store tabulated error envelopes in the fast table: envelopes = {name: (t_nodes, values[n_t, 3] or [n_t])}
    (e.g. 'ledger_valued_rows' constant, 'O2_SD', 'O2_estimate'); o2_cov = (t_nodes, cov[3, n_t, n_t]) saved alongside
    as one_loop_all_t_fast_o2_cov.npz. Each envelope is a nuisance fully correlated in t; O2 has its sampled covariance."""
    tab, meta = _read_table(path)
    meta['envelopes'] = {k: [np.asarray(t).tolist(), np.asarray(v).tolist()] for k, (t, v) in envelopes.items()}
    tab['meta'] = json.dumps(meta)
    save_npz(path, _TABLE_KIND, **tab)
    _CACHE.clear()
    if o2_cov is not None:
        save_npz(Path(path).with_name('one_loop_all_t_fast_o2_cov.npz'), _O2_COV_KIND,
                 t=o2_cov[0], cov=o2_cov[1], artifact_sha256=meta['artifact_sha256'])


def _o2_cov_table():
    if 'o2cov' not in _CACHE:
        with load_npz(TABLE.with_name('one_loop_all_t_fast_o2_cov.npz'), _O2_COV_KIND) as z:
            if 'artifact_sha256' not in z.files or str(z['artifact_sha256']) != _table()[1]['artifact_sha256']:
                raise ValueError('the sampled-covariance file does not belong to the installed artifact')
            _CACHE['o2cov'] = (z['t'].copy(), z['cov'].copy())
    return _CACHE['o2cov']


def _o2_interp_matrix(t, tn):
    x = np.log(np.clip(np.asarray(t, float), tn[0], tn[-1])); xn = np.log(tn)
    k = np.clip(np.searchsorted(xn, x) - 1, 0, len(xn) - 2); w = (x - xn[k])/(xn[k + 1] - xn[k])
    A = np.zeros((len(x), len(xn))); A[np.arange(len(x)), k] = 1 - w; A[np.arange(len(x)), k + 1] = w
    return A


def o2_covariance_factor(t, op, sd=None, rtol=1e-12):
    """Low-rank factor F (n_t x r) of the sampled covariance: rows interpolated linearly in ln t between the stored
    nodes (2-sparse, O(n_t r)); r = numerical rank of the stored node covariance (eigenvalues above rtol x the largest),
    independent of n_t. If sd is given, each row is rescaled to norm sd(t), so that diag(F F^T) = sd^2 exactly and
    between nodes the correlation is the interpolated one (toolkit choice)."""
    key = ('o2fac', op, rtol)
    tn, C = _o2_cov_table()
    if key not in _CACHE:
        lam, U = np.linalg.eigh(C[OPS.index(op)])
        keep = lam > rtol*lam.max()
        _CACHE[key] = U[:, keep]*np.sqrt(lam[keep])
    G = _CACHE[key]; x = np.log(np.clip(np.ravel(np.asarray(t, float)), tn[0], tn[-1])); xn = np.log(tn)
    k = np.clip(np.searchsorted(xn, x) - 1, 0, len(xn) - 2); w = ((x - xn[k])/(xn[k + 1] - xn[k]))[:, None]
    F = (1 - w)*G[k] + w*G[k + 1]
    if sd is not None:
        norm = np.linalg.norm(F, axis=1); sd = np.ravel(np.asarray(sd, float))
        F = F*np.divide(sd, norm, out=np.zeros_like(norm), where=norm > 0)[:, None]
    return F


def o2_covariance(t, op):
    """O2 sampled covariance COV(t_i, t_j) for operator op at the requested t (bilinear in ln t on the stored grid).
    The stored table is loaded once and cached (fit loops call this repeatedly)."""
    tn, C = _o2_cov_table(); C = C[OPS.index(op)]
    x = np.log(np.clip(np.asarray(t, float), tn[0], tn[-1])); xn = np.log(tn)
    k = np.clip(np.searchsorted(xn, x) - 1, 0, len(xn) - 2); w = (x - xn[k])/(xn[k + 1] - xn[k])
    A = np.zeros((len(x), len(xn))); A[np.arange(len(x)), k] = 1 - w; A[np.arange(len(x)), k + 1] = w
    return A @ C @ A.T
