"""Bare-coupling divisor with exact constant modes, from exact_constant_mode/ASSEMBLY.md."""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
import sys
from hashlib import sha256
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from zipfile import BadZipFile
import warnings

import gvar as gv
from gvar.cspline import CSpline
import numpy as np
import scipy

from ...backend.native import NativeBackend, bind
from ...core.artifact_metadata import json_sha256, load_npz, save_npz
from ...core.errors import ConfigurationError
from ..tree_level.core import LatticeGeometry, CorrectionEvidence

# Built-in stopping setting for empirical normalized coefficient indicators.
_DEFAULT_COEFFICIENT_ATOL = 5e-4
_backend = NativeBackend(directory=Path(__file__).resolve().parent, stem="_gfrg_oneloop",
                         env_prefix="GFRG_ONE_LOOP", abi=3, version_symbol="fv_native_abi",
                         devices_symbol="fv_gpu_devices", label="one-loop")


def native_library():
    return _backend.resolve()[0]


def gpu_enabled():
    return _backend.resolve()[1]


def backend_identity():
    return _backend.identity()


_lattice_workers = ContextVar("gfrg_one_loop_workers", default=1)


@contextmanager
def lattice_threads(workers):
    """Let the calculations started inside this block use this many worker threads."""
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ConfigurationError("one-loop lattice workers must be a positive integer")
    token = _lattice_workers.set(int(workers))
    try:
        yield
    finally:
        _lattice_workers.reset(token)


def _run(payload):
    """Call the Nim calculation. This is the only call into the library."""
    library = native_library()
    if not hasattr(library, "fv_one_loop_normalization"):
        raise ConfigurationError("the one-loop normalization requires its Nim library. Rebuild the toolkit.")
    run = bind(library, "fv_one_loop_normalization",
               (ct.c_char_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int64), ct.c_char_p, ct.c_int),
               ct.c_int)
    result, size, error = ct.c_void_p(), ct.c_int64(), ct.create_string_buffer(1024)
    if run(json.dumps(payload, allow_nan=False).encode(), ct.byref(result), ct.byref(size),
           error, len(error)):
        raise ConfigurationError(error.value.decode(errors="replace")
                                 or "native one-loop normalization failed")
    # The library owns the text until this thread calls it again.
    return json.loads(ct.string_at(result, size.value))


def tree_coefficients(extents, observables, times, gauge, flow):
    if len(extents) != 4 or any(not isinstance(n, Integral) or isinstance(n, bool) or
                                not 1 <= n <= np.iinfo(np.int32).max for n in extents):
        raise ConfigurationError("one-loop normalization requires four positive integer extents")
    unique = tuple(dict.fromkeys(observables))
    ages = np.asarray(times, dtype=np.float64)
    if ages.ndim != 1 or not ages.size:
        raise ConfigurationError("one-loop normalization requires positive finite flow times")
    records = _run({"tree_only": True, "extents": [int(n) for n in extents], "observables": unique,
                    "times": ages.tolist(), "gauge": float(gauge), "flow": float(flow),
                    "gpu": gpu_enabled()})
    out = np.asarray([record["tree"] for record in records])
    return out if len(unique) == len(observables) else out[[unique.index(op) for op in observables]]


@dataclass(frozen=True)
class HISQSea:
    """Standard unrooted HISQ determinant and four boundary twists in turns."""

    mass: float | str
    twists: tuple[float, float, float, float]
    multiplicity: int = 1

    def __post_init__(self):
        if self.mass != "ensemble" and (
            not isinstance(self.mass, Real) or isinstance(self.mass, bool)
            or not isfinite(self.mass) or self.mass < 0
        ):
            raise ConfigurationError('HISQ mass must be nonnegative and finite, or "ensemble"')
        if not isinstance(self.multiplicity, Integral) or isinstance(self.multiplicity, bool) or self.multiplicity < 1:
            raise ConfigurationError("HISQ determinant multiplicity must be a positive integer")
        if len(self.twists) != 4 or not all(isinstance(x, Real) and isfinite(x) for x in self.twists):
            raise ConfigurationError("HISQ twists require four finite angles in turns")
        object.__setattr__(self, "twists", tuple(float(x) - round(x) for x in self.twists))


@dataclass(frozen=True)
class OneLoopRequest:
    extents: tuple[int, int, int, int]
    gauge_c1: float
    flow_action: str
    observable: str
    flow_times: tuple[float, ...]
    sea: tuple[HISQSea, ...]
    a_mu: float
    # Ensemble bare coupling. Research integrations may supply g0 directly.
    beta: float | None = None


# Wall seconds of the most recent native calculation in this process.
stage_seconds = {}


@dataclass(frozen=True)
class ConstantModeNormalization:
    """N_L(g, t) = X_L/G with the constant modes integrated exactly, for one observable.

    research_notes/fv-one-loop-2026-11-12/exact_constant_mode (ASSEMBLY.md §2): the corrected
    coupling is t²<E>/N_L. Rows are (couplings, flow times). The loadings belong to the Sobol
    scramble replicates, shared by all observables, couplings and times of a request, and to
    the time interpolation of each observable, and to the cut comparison (N_L with the comparison
    cut minus N_L with the reference cut, one signed systematic source). The analysis uses
    ConstantModeDivisor through FiniteVolumeOneLoopNormalization.
    """

    couplings: tuple
    flow_times: tuple
    observable: str
    tree: np.ndarray
    normalization: np.ndarray
    replicates: np.ndarray
    time_interpolation: np.ndarray
    evidence: dict
    cut: np.ndarray | None = None

    def numerical_sources(self):
        """{source: loadings of shape (couplings, times)} for the nonzero sources."""
        result = {("constant mode scramble", r): row for r, row in enumerate(self.replicates)}
        result["constant mode time interpolation", self.observable] = self.time_interpolation
        if self.cut is not None:
            result["constant mode cut",] = self.cut
        return {source: loading for source, loading in result.items() if np.any(loading)}

    def with_numerical_errors(self, sources=None):
        """N_L with its correlated numerical errors as GVars, one unit GVar per source in `sources`."""
        sources = {} if sources is None else sources
        loadings = self.numerical_sources()
        variable = np.array([sources.setdefault(source, gv.gvar(0, 1)) for source in loadings], dtype=object)
        return self.normalization + np.tensordot(variable, np.stack(list(loadings.values())), axes=(0, 0))


def constant_mode_normalization(requests, couplings, *, coefficient_atol=None, points=4096, replicates=16,
                                cut=True):
    """Evaluate N_L for requests that differ only in the observable, at the couplings g (the bare
    g0 = sqrt(10/beta) for tree-level LW, or another coupling). Returns one ConstantModeNormalization
    per request, on samples shared by all of them."""
    request = requests[0]
    tolerance = _DEFAULT_COEFFICIENT_ATOL if coefficient_atol is None else coefficient_atol
    observables = tuple(r.observable for r in requests)
    records = _run({
        "profile": True, "extents": request.extents, "gauge": request.gauge_c1,
        "flow": {"wilson": 0., "symanzik": -1/12}[request.flow_action],
        "a_mu": request.a_mu, "times": request.flow_times, "observables": observables,
        "coefficient_atol": tolerance, "gpu": gpu_enabled(), "workers": _lattice_workers.get(),
        "sea": [{"mass": s.mass, "twists": s.twists, "multiplicity": int(s.multiplicity)} for s in request.sea],
        "constant_mode": {"couplings": [float(g) for g in couplings], "points": int(points),
                          "replicates": int(replicates), "cut": bool(cut)},
    })
    stage_seconds.clear()
    stage_seconds.update(records[0].get("profile", {}))
    result = []
    for observable, record in zip(observables, records, strict=True):
        part = record["constant_mode"]
        evidence = {key: value for key, value in part.items()
                    if key not in ("normalization", "replicates", "time_interpolation", "couplings", "cut")}
        result.append(ConstantModeNormalization(
            tuple(part["couplings"]), tuple(request.flow_times), observable, np.asarray(record["tree"]),
            np.asarray(part["normalization"]), np.asarray(part["replicates"]),
            np.asarray(part["time_interpolation"]), evidence, np.asarray(part["cut"])))
    return tuple(result)


@dataclass(frozen=True)
class ConstantModeOptions:
    """Settings for the exact constant-mode part of R = N_L/A0.

    points (a power of two) and replicates set the Sobol sampling; cut selects the cut of
    research_notes/fv-one-loop-2026-11-12/exact_constant_mode/CUT.md (reference cut in R, the
    comparison cut as a signed systematic loading).
    """

    points: int = 4096
    replicates: int = 16
    cut: bool = True

    def __post_init__(self):
        for name in ("points", "replicates"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ConfigurationError(f"constant-mode {name} must be a positive integer")
        if self.points & (self.points - 1) or self.replicates < 2:
            raise ConfigurationError("constant-mode sampling requires a power of two of points and two replicates")
        if not isinstance(self.cut, bool):
            raise ConfigurationError("constant-mode cut must be a boolean")


@dataclass(frozen=True)
class ConstantModeDivisor:
    """R = N_L(g0, t)/A0 of one observable at the bare coupling of one ensemble.

    research_notes/fv-one-loop-2026-11-12/exact_constant_mode/PORT_MAP.md §3: the corrected
    coupling is u/R with u = t²<E>/A0, with sensitivities 1/R for u and −u/R² for R. The loadings of
    R belong to the Sobol scramble replicates (shared by observables, times and requests drawn with
    the same seeds), the time interpolation of each observable, and the cut comparison (one signed
    systematic source shared by all requests).
    """

    flow_times: tuple
    observable: str
    beta: float
    coupling: float
    tree: np.ndarray
    ratio: np.ndarray
    loadings: tuple   # ((source, loading of R by flow time), ...)
    evidence: tuple = ()

    def numerical_sources(self):
        """{source: loading of R by flow time} for the nonzero sources."""
        return {source: np.asarray(loading, dtype=float) for source, loading in self.loadings
                if np.any(loading)}

    def with_numerical_errors(self, sources=None):
        """R with its correlated numerical errors as GVars, one unit GVar per source in `sources`."""
        sources = {} if sources is None else sources
        loadings = self.numerical_sources()
        if not loadings:
            return np.asarray(self.ratio, dtype=float)
        variable = np.array([sources.setdefault(source, gv.gvar(0, 1)) for source in loadings], dtype=object)
        return self.ratio + np.tensordot(variable, np.stack(list(loadings.values())), axes=(0, 0))

    def apply(self, u, sources=None):
        """The corrected coupling u/R, propagated linearly: 1/R for u and −u/R² for R."""
        u = np.asarray(u)
        ratio = np.asarray(self.ratio, dtype=float)
        if u.shape != ratio.shape:
            raise ConfigurationError("the constant-mode divisor requires one coupling per flow time")
        if not np.isfinite(ratio).all() or np.any(ratio <= 0):
            raise ConfigurationError("the constant-mode divisor must be finite and positive")
        mean = gv.mean(u) if u.dtype == object else u.astype(float)
        corrected = mean/ratio
        if u.dtype == object:
            corrected = corrected + (u - mean)/ratio
        varied = self.with_numerical_errors(sources)
        if varied.dtype == object:
            corrected = corrected - mean/ratio**2*(varied - ratio)
        return corrected


@dataclass(frozen=True)
class ConstantModeEvidence(CorrectionEvidence):
    """Provenance of the bare-coupling divisor carried by processed results."""

    bare_beta: float | None = None
    divisor_details: tuple = ()


def _constant_mode_rows(requests, options, coefficient_atol, stratified_cubics):
    """One native call for requests that differ only in the observable: R and its loadings."""
    request = requests[0]
    if request.flow_action != "wilson":
        raise ConfigurationError("one-loop normalization with exact constant modes requires Wilson flow")
    if request.beta is None:
        raise ConfigurationError("the constant-mode divisor requires the bare coupling beta")
    observables = tuple(r.observable for r in requests)
    records = _run({
        "profile": True, "extents": list(request.extents), "gauge": request.gauge_c1,
        "flow": 0., "a_mu": request.a_mu, "times": list(request.flow_times), "observables": observables,
        "coefficient_atol": coefficient_atol, "stratified_cubics": stratified_cubics,
        "gpu": gpu_enabled(), "workers": _lattice_workers.get(),
        "sea": [{"mass": s.mass, "twists": s.twists, "multiplicity": int(s.multiplicity)} for s in request.sea],
        "constant_mode": {"betas": [float(request.beta)], "points": int(options.points),
                          "replicates": int(options.replicates), "cut": bool(options.cut)},
    })
    stage_seconds.clear()
    stage_seconds.update(records[0].get("profile", {}))
    rows = []
    for observable, record in zip(observables, records, strict=True):
        part = record["constant_mode"]
        if not part["ordinary_included"] or not part["cut_applied"]:
            raise ConfigurationError("one-loop divisor requires ordinary diagrams and the constant-mode stability cut")
        tree = np.asarray(record["tree"], dtype=float)
        loadings = [(("constant mode scramble", r), np.asarray(row[0], dtype=float)/tree)
                    for r, row in enumerate(part["replicates"])]
        loadings.append((("constant mode time interpolation", observable),
                         np.asarray(part["time_interpolation"][0], dtype=float)/tree))
        loadings.append((("constant mode cut",), np.asarray(part["cut"][0], dtype=float)/tree))
        # Ordinary replicate rows are already in units of A0. Propagate their
        # estimator scatter through N_L/A0 while recording refinement separately.
        sampled = [np.asarray(part[key], dtype=float)
                   for key in ("ordinary_gauge_replicates", "ordinary_sea_replicates") if part[key]]
        coupling, = part["couplings"]
        g2 = coupling**2
        factor = g2/(1 + g2*(np.asarray(part["continuum"]) - part["lattice_matching"]))
        if sampled:
            ordinary = sum(sampled)
            centered = ordinary - ordinary.mean(axis=0)
            n = len(ordinary)
            stratified = bool(part["ordinary_stratum_counts"])
            loadings.extend((("ordinary scramble", stratified, i), factor*row/np.sqrt(n*(n - 1)))
                            for i, row in enumerate(centered))
        evidence = tuple((key, part[key]) for key in (
            "points", "hexagon", "inside", "unconverged", "max_flow_steps", "root_log_error",
            "root_trace_error", "cut_applied", "cut_scales", "cut_reduced", "cut_smallest", "interpolated",
            "ordinary_indicator", "ordinary_local_time_bound", "ordinary_sea_time_bound",
            "ordinary_action_square_time_bound"))
        rows.append(ConstantModeDivisor(
            tuple(request.flow_times), observable, float(request.beta), float(coupling), tree,
            np.asarray(part["normalization"][0], dtype=float)/tree, tuple(loadings), evidence))
    return tuple(rows)


@dataclass(frozen=True)
class FiniteVolumeOneLoopNormalization:
    """Periodic SU(3), a common lattice spacing and unrooted standard HISQ.

    The divisor R = N_L(g0, t)/A0 integrates the constant modes at the
    ensemble's bare coupling. coefficient_atol sets the ordinary lattice
    coefficient refinement threshold. constant_modes sets the integration
    sample count. Requests reuse cached divisor nodes and numerical sources.
    Intermediate times use a GVar cubic spline and extending the range
    evaluates only uncovered times.
    """
    # Default file-adapter convention: degenerate ensemble mass and pppa twists.
    sea: tuple[HISQSea, ...] | None = None
    rectangle_coefficient: float | None = None
    a_mu: float = 1.0
    coefficient_atol: float | None = None
    stratified_cubics: bool | None = None
    recompute: bool = False
    cache_dir: str | Path | None = None
    constant_modes: ConstantModeOptions = ConstantModeOptions()

    def __post_init__(self):
        if self.coefficient_atol is None:
            object.__setattr__(self, "coefficient_atol", _DEFAULT_COEFFICIENT_ATOL)
        if not isinstance(self.recompute, bool):
            raise ConfigurationError("recompute must be a boolean")
        if (
            isinstance(self.coefficient_atol, bool) or not isinstance(self.coefficient_atol, Real)
            or not isfinite(self.coefficient_atol) or self.coefficient_atol <= 0
        ):
            raise ConfigurationError("coefficient_atol must be finite and positive")
        if self.stratified_cubics is None:
            use_strata = bool(self.coefficient_atol <= _DEFAULT_COEFFICIENT_ATOL)
            object.__setattr__(self, "stratified_cubics", use_strata)
        elif not isinstance(self.stratified_cubics, bool):
            raise ConfigurationError("stratified_cubics must be a boolean")
        if self.sea is not None:
            sea = tuple(self.sea)
            if not all(isinstance(s, HISQSea) for s in sea):
                raise ConfigurationError("declare each sea determinant as HISQSea")
            object.__setattr__(self, "sea", sea)
        if not isinstance(self.a_mu, Real) or not isfinite(self.a_mu) or self.a_mu <= 0:
            raise ConfigurationError("the matching scale a_mu must be finite and positive")
        c1 = self.rectangle_coefficient
        if c1 is not None and (not isinstance(c1, Real) or not isfinite(c1)):
            raise ConfigurationError("the rectangle coefficient must be finite")
        if not isinstance(self.constant_modes, ConstantModeOptions):
            raise ConfigurationError("one-loop normalization requires ConstantModeOptions")
        if not self.constant_modes.cut:
            raise ConfigurationError("one-loop normalization requires the constant-mode stability cut")

    def __setstate__(self, state):
        options = state.get("constant_modes")
        if not isinstance(options, ConstantModeOptions) or not options.cut:
            raise ConfigurationError("obsolete one-loop checkpoint; reprocess with exact constant modes")
        for name, value in state.items():
            object.__setattr__(self, name, value)

    def sea_for_theory(self, nc, nf):
        sea = self.sea
        if sea is None:
            if nf is None or nf % 4:
                raise ConfigurationError("the one-loop HISQ calculation requires whole unrooted four-taste determinants")
            sea = (HISQSea("ensemble", (0, 0, 0, 0.5), nf // 4),) if nf else ()
        if nc != 3 or nf != 4 * sum(s.multiplicity for s in sea):
            raise ConfigurationError("one-loop processing requires SU(3) and nf equal to the declared HISQ taste count")
        return sea

    def gauge_coefficient(self, gauge_action):
        """Resolve the simulation action supported by the public one-loop correction."""
        c1 = self.rectangle_coefficient
        if gauge_action == "rectangle":
            if c1 is None:
                raise ConfigurationError("rectangle action requires its rectangle_coefficient")
        else:
            named = {"w": 0.0, "s": -1/12}.get(gauge_action)
            if named is None or c1 not in (None, named):
                raise ConfigurationError(
                    f"gauge action {gauge_action!r} and rectangle_coefficient={c1!r} are inconsistent; "
                    "one-loop normalization requires the tree-level Lüscher–Weisz gauge action (c1=-1/12)"
                )
            c1 = named
        if c1 != -1/12:
            raise ConfigurationError(
                "one-loop normalization requires the tree-level Lüscher–Weisz gauge action (c1=-1/12); "
                f"received {gauge_action!r} with c1={c1:g}. "
                "Other gauge actions can require the degree-twelve finite part H_(P6^2), whose available estimates have unresolved truncation error."
            )
        return c1

    def request(self, entry, observable, times, *, nc, nf, gauge_action, combine):
        c1 = self.gauge_coefficient(gauge_action)
        sea = self.sea_for_theory(nc, nf)
        if entry.flow != "wilson":
            raise ConfigurationError("one-loop normalization with exact constant modes requires Wilson flow")
        extents = LatticeGeometry.parse_four_dimensional(entry.key.volume).extents
        if min(extents) < 3:
            raise ConfigurationError("the constant-mode stability cut requires extents of at least 3")
        if sea and any(n % 2 for n in extents):
            raise ConfigurationError("standard HISQ requires even lattice extents")
        if observable not in ("p", "s", "c"):
            raise ConfigurationError(f"unsupported one-loop energy operator {observable!r}")
        for target, sources in combine:
            if target != "s" or dict(sources) != {"p": 5/3, "s": -2/3}:
                raise ConfigurationError("one-loop observable combination must represent a known energy operator")
        sea = tuple(replace(s, mass=float(entry.key.identity[2])) if s.mass == "ensemble" else s for s in sea)
        beta = float(entry.key.identity[0])
        if not isfinite(beta) or beta <= 0:
            raise ConfigurationError("the constant-mode divisor requires a finite positive beta")
        return OneLoopRequest(extents, c1, entry.flow, observable, tuple(map(float, times)), sea, self.a_mu, beta)

    def tree_and_evidence(self, request, volume):
        a0, = tree_coefficients(request.extents, (request.observable,), request.flow_times,
                                request.gauge_c1, {"wilson": 0., "symanzik": -1/12}[request.flow_action])
        return a0, self._tree_evidence(request, volume)

    @staticmethod
    def _tree_evidence(request, volume):
        return CorrectionEvidence(
            "finite-volume-one-loop-normalization",
            "Fodor et al. Eq. (6.2); exact_constant_mode/ASSEMBLY.md §2",
            volume, request.flow_action, f"rectangle c1={request.gauge_c1!r}", request.observable,
            "t/a^2", None, implementation_notes=(f"standard HISQ {request.sea!r}", f"a_mu={request.a_mu!r}"),
        )

    def normalize(self, energy, times, entry, observable, *, nc, nf, gauge_action, combine, cache):
        return self.normalize_channels(
            (energy,), times, entry, (observable,), nc=nc, nf=nf,
            gauge_action=gauge_action, combine=combine, cache=cache,
        )[0]

    def normalize_channels(self, energies, times, entry, observables, *, nc, nf, gauge_action, combine, cache):
        """Apply each divisor on the joint time grid, sharing the underlying momentum sums."""
        requests = tuple(self.request(entry, op, times, nc=nc, nf=nf, gauge_action=gauge_action,
                                      combine=combine) for op in observables)
        cache = {} if cache is None else cache
        atol, options = self.coefficient_atol, self.constant_modes
        group = tuple(dict.fromkeys(requests))
        times = np.asarray(times, dtype=float)
        if not times.size or not np.isfinite(times).all() or np.any(times <= 0):
            raise ConfigurationError("one-loop flow times must be finite and positive")
        nodes = self._divisor_nodes(group, cache)
        sources = cache.setdefault(("numerical sources",), {})
        interpolated = np.array([t not in nodes for t in times])
        knots = sorted(nodes) if interpolated.any() else times
        columns = {op: i for i, op in enumerate(group)}
        channels = []
        for r, energy in zip(requests, energies, strict=True):
            index = columns[r]
            tree, divisor, details, coupling = _read_divisor_nodes(nodes, knots, times, interpolated, index, sources)
            evidence = self._tree_evidence(r, entry.key.volume)
            evidence = ConstantModeEvidence(
                **{**vars(evidence), "numerical_tolerance": atol,
                   "implementation_notes": evidence.implementation_notes + (
                    f"divisor N_L/A0 with exact constant modes at beta={r.beta!r} (g0={coupling:.12g}), "
                    f"{options.replicates} x {options.points} Sobol points, cut={options.cut}",)},
                bare_beta=r.beta, divisor_details=details,
            )
            channels.append((energy*(times**2/tree)/divisor, evidence))
        return channels

    def _divisor_nodes(self, requests, cache):
        """Restore evaluated blocks and fill missing coverage without saving interpolated values."""
        atol, options = self.coefficient_atol, self.constant_modes
        strata = self.stratified_cubics
        metadata = request_metadata(requests, atol, strata, options)
        directory = _coverage_directory(self.cache_dir, metadata)
        key = ("constant mode nodes", directory, self.recompute)
        if key not in cache:
            nodes = {}
            if not self.recompute:
                for path in sorted(directory.glob("*.npz"), key=lambda p: (p.stat().st_mtime_ns, p.name)):
                    rows = _load_constant_modes(path, requests, metadata, any_grid=True)
                    if rows is not None:
                        nodes.update((t, (rows, i)) for i, t in enumerate(rows[0].flow_times))
            cache[key] = nodes
        nodes = cache[key]
        times = sorted(set(requests[0].flow_times))
        if nodes:
            first, last = min(nodes), max(nodes)
            times = [t for t in times if t < first or t > last]
        if times:
            block = tuple(replace(r, flow_times=tuple(times)) for r in requests)
            block_metadata = {**metadata, "flow_times": times}
            path = directory / (json_sha256(block_metadata) + ".npz")
            rows = _constant_mode_rows(block, options, atol, strata)
            _save_constant_modes(path, rows, block_metadata)
            nodes.update((t, (rows, i)) for i, t in enumerate(times))
        return nodes


def _read_divisor_nodes(nodes, knots, times, interpolated, observable, sources):
    """Read the requested values and carry shared numerical sources through a cubic spline."""
    block_values = {}
    tree = np.empty(len(knots))
    ratio = np.empty(len(knots), dtype=object)
    for i, t in enumerate(knots):
        rows, index = nodes[t]
        row = rows[observable]
        if id(row) not in block_values:
            block_values[id(row)] = (row, row.with_numerical_errors(sources))
        tree[i] = row.tree[index]
        ratio[i] = block_values[id(row)][1][index]
    ratio = np.asarray(ratio.tolist())
    if interpolated.any():
        # Preserve the evaluated values at exact knots and spline only within the range.
        tree_spline = CSpline(knots, tree)
        ratio_spline = CSpline(knots, ratio)
        indices = np.searchsorted(knots, times)
        tree = tree[indices]
        ratio = ratio[indices]
        tree[interpolated] = tree_spline(times[interpolated])
        ratio[interpolated] = ratio_spline(times[interpolated])
    mean = gv.mean(ratio)
    if not np.isfinite(mean).all() or np.any(mean <= 0) or not np.isfinite(tree).all() or np.any(tree <= 0):
        raise ConfigurationError("the constant-mode divisor and tree coefficient must be finite and positive")
    blocks = [row for row, _ in block_values.values()]
    if len(blocks) == 1 and not interpolated.any():
        details = blocks[0].evidence
    else:
        details = (("evaluated_grids", tuple((row.flow_times, row.evidence) for row in blocks)),
                   ("interpolated_flow_times", tuple(times[interpolated])))
    return tree, ratio, details, blocks[0].coupling


@lru_cache(maxsize=1)
def _implementation():
    """Invalidate saved results when the lattice kernels or their rules change."""
    stages = Path(__file__).resolve().parent.parent
    digest = sha256()
    for folder in (stages / "one_loop", stages / "tree_level", stages.parent / "backend"):
        for path in sorted(folder.rglob("*.py")):
            digest.update(str(path.relative_to(stages.parent)).encode())
            digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _scalar(value):
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported cache scalar {type(value).__name__}")


def request_metadata(requests, atol, stratified, constant_modes=ConstantModeOptions()):
    first = asdict(requests[0])
    first.pop("observable")
    if first["beta"] is None or not isfinite(first["beta"]) or first["beta"] <= 0:
        raise ConfigurationError("a divisor cache requires a finite positive bare beta")
    record = dict(schema=4, implementation_sha256=_implementation(), execution=backend_identity(),
                  numpy_version=np.__version__, scipy_version=scipy.__version__,
                  theory="periodic SU(3), standard unrooted HISQ",
                  flow_time_units="t/a^2", observables=[r.observable for r in requests],
                  coefficient_atol=atol, stratified_cubics=stratified,
                  constant_modes=asdict(constant_modes), **first)
    return json.loads(json.dumps(record, default=_scalar))


def result_path(directory, requests, atol, stratified, constant_modes=ConstantModeOptions()):
    metadata = request_metadata(requests, atol, stratified, constant_modes)
    return _coverage_directory(directory, metadata) / (json_sha256(metadata) + ".npz")


def _coverage_directory(directory, metadata):
    if directory is None:
        directory = Path(__file__).resolve().parent / ".cache"
    family = {key: value for key, value in metadata.items() if key != "flow_times"}
    return Path(directory).expanduser() / json_sha256(family)


def _save_constant_modes(path, rows, metadata):
    sources = [[list(source) for source, _ in row.loadings] for row in rows]
    arrays = {
        "tree": np.stack([row.tree for row in rows]), "ratio": np.stack([row.ratio for row in rows]),
        "loadings": np.stack([np.asarray([loading for _, loading in row.loadings]).reshape(
            len(row.loadings), len(row.flow_times)) for row in rows]),
        "coupling": np.asarray([row.coupling for row in rows]),
        "manifest": np.asarray(json.dumps([path.stem, sources, [list(row.evidence) for row in rows]],
                                          default=_scalar)),
        "request": np.asarray(json.dumps(metadata, sort_keys=True)),
    }
    try:
        save_npz(path, "one-loop-constant-mode-divisor", details={"request_id": path.stem}, **arrays)
    except OSError as exc:
        warnings.warn(f"Could not save the constant-mode divisor at {path}: {exc}", RuntimeWarning)


def _load_constant_modes(path, requests, metadata, *, any_grid=False):
    try:
        with load_npz(path, "one-loop-constant-mode-divisor", require_manifest=True) as archive:
            identity, sources, evidence = json.loads(archive["manifest"].item())
            stored = json.loads(archive["request"].item())
            if any_grid:
                times = tuple(stored["flow_times"])
                if not times or not all(isinstance(t, Real) and isfinite(t) and t > 0 for t in times):
                    raise ValueError("invalid cached flow-time grid")
                metadata = {**metadata, "flow_times": list(times)}
                requests = tuple(replace(r, flow_times=times) for r in requests)
            if identity != path.stem or json_sha256(stored) != identity or stored != metadata:
                raise ValueError("cache identity mismatch")
            tree, ratio, loadings, coupling = (np.asarray(archive[k], dtype=float)
                                               for k in ("tree", "ratio", "loadings", "coupling"))
            grid = (len(requests), len(requests[0].flow_times))
            if (tree.shape != grid or ratio.shape != grid or loadings.ndim != 3
                    or loadings.shape[::2] != grid or len(sources) != grid[0]
                    or any(len(row) != loadings.shape[1] for row in sources)
                    or coupling.shape != (grid[0],) or len(evidence) != grid[0]):
                raise ValueError("invalid constant-mode divisor grid")
            if (not all(np.isfinite(a).all() for a in (tree, ratio, loadings, coupling))
                    or np.any(tree <= 0) or np.any(ratio <= 0) or np.any(coupling <= 0)):
                raise ValueError("invalid constant-mode divisor values")
            names = [tuple(map(tuple, row)) for row in sources]
            return tuple(ConstantModeDivisor(
                tuple(r.flow_times), r.observable, float(r.beta), float(coupling[i]), tree[i], ratio[i],
                tuple(zip(names[i], loadings[i], strict=True)), tuple(tuple(item) for item in evidence[i]))
                for i, r in enumerate(requests))
    except FileNotFoundError:
        return None
    except (BadZipFile, OSError, ValueError, TypeError, IndexError, KeyError, EOFError) as exc:
        warnings.warn(f"Could not read the constant-mode divisor at {path}, recalculating: {exc}", RuntimeWarning)
        return None



# The stage folder has no package initializer. Publish its public classes
# on the namespace package, and keep the module path stored in old checkpoints.
_stage = sys.modules[__package__]
_stage.FiniteVolumeOneLoopNormalization = FiniteVolumeOneLoopNormalization
_stage.HISQSea = HISQSea
_stage.ConstantModeOptions = ConstantModeOptions
sys.modules.setdefault("betafn._analysis_engine.stages.oln", sys.modules[__name__])
