"""Adapted from GradientFlowRGToolkit commit 5d07b1d (Curtis Taylor Peterson,
MIT license in ../../LICENSE). Local adaptations are documented in
documentation/AUTOCORRELATION_REVIEW_20261216.md.

Tiered Bartlett covariance corrected for a slow autocorrelation component.

A Bartlett window of lag M cannot resolve an autocorrelation component whose time is comparable to M or to the
history, so the window's variance of the mean is low (the slow-mode tail: S. Schaefer, R. Sommer, F. Virotta,
Nucl. Phys. B845 (2011) 93, arXiv:1009.5228). The correction models the normalized autocorrelation of every history
column as

    rho(k) = (1 - f) a^k + f s^k,   a = (2 tau - 1)/(2 tau + 1),   s = (2 tau_s - 1)/(2 tau_s + 1),

with tau the column's own integrated time from the automatic window (U. Wolff, Comput. Phys. Commun. 156 (2004) 143,
hep-lat/0306017; window parameter S) and a slow component of variance share f and time tau_s in configurations.
f and tau_s are calibrated per run from that run's long histories (calibrate_slow_mode): the class-mean normalized
autocovariance of histories with at least ``minimum_length`` configurations is fitted, lag by lag, with its exact
expectation under the model (the estimator's mean-subtraction bias included). Under the model the tiered Bartlett
variance of the mean is a quadratic form in the history whose expectation is exact; its deficit d = E[estimate] /
(exact variance of the mean) divides each column's variance, i.e. factor column j by sqrt(d_j), so the covariance
C_ij becomes C_ij / sqrt(d_i d_j). Means are unchanged. Short histories, which cannot resolve tau_s at all, receive
the model's prediction for their own length; this is a model assumption, not a measurement on them.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from .bartlett import TieredBartlettLongRunCovariance
from .core import CovarianceFactorEstimate

__all__ = ["SlowModeTieredBartlett", "SlowModeCalibration", "ErrorOfErrorTable", "calibrate_slow_mode",
           "calibrate_slow_mode_from_dataset", "calibrate_error_of_error", "wolff_integrated_times"]

_ERROR_OF_ERROR_LENGTHS = (24, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 600)
_ERROR_OF_ERROR_EDGES = (0.5, 1.5, 3.0, np.inf)

_TAU_GRID = np.geomspace(0.5, 40.0, 60)


def _rho(tau: float) -> float:
    return (2.0*tau - 1.0)/(2.0*tau + 1.0) if tau > 0.5 else 0.0


def wolff_integrated_times(values: np.ndarray, window: float = 1.5) -> np.ndarray:
    """Automatic-window integrated time of every column of ``values`` (configurations, columns); floor 1/2."""
    values = np.asarray(values, float)
    n = values.shape[0]
    half = n//2
    z = values - values.mean(0)
    size = 1 << (2*n - 1).bit_length()
    spectrum = np.fft.rfft(z, size, axis=0)
    gamma = np.fft.irfft(spectrum*np.conj(spectrum), size, axis=0)[:half]/(n - np.arange(half))[:, None]
    taus = np.full(values.shape[1], 0.5)
    lags = np.arange(1, half)
    for j in range(values.shape[1]):
        if gamma[0, j] <= 0:
            continue
        tau = 0.5 + np.cumsum(gamma[1:half, j]/gamma[0, j])
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(tau > 0.5, window/np.log((2*tau + 1)/(2*tau - 1)), 1e-9)
            criterion = np.exp(-lags/scale) - scale/np.sqrt(lags*n)
        hit = np.flatnonzero(criterion < 0)
        taus[j] = tau[hit[0]] if hit.size else tau[-1]
    return np.maximum(taus, 0.5)


def _bartlett_variance_of_mean(rows: np.ndarray, lag: int) -> np.ndarray:
    """The toolkit's Bartlett variance of the mean (bartlett.py eqns 2-8) of every row."""
    n = rows.shape[-1]
    z = rows - rows.mean(-1, keepdims=True)
    k = np.arange(1, lag + 1)
    w = 1.0 - k/(lag + 1.0)
    correction = ((n - 1.0) - 2.0*np.sum(w*(n - k))/n)/n
    total = np.sum(z*z, -1)
    for kk, ww in zip(k, w):
        total = total + 2.0*ww*np.sum(z[..., kk:]*z[..., :-kk], -1)
    return total/(n*n*correction)


def _toeplitz_covariance(n: int, tau: float, share: float, slow_time: float) -> np.ndarray:
    k = np.arange(n)
    return (1.0 - share)*_rho(tau)**k + share*_rho(slow_time)**k


def _deficit(n: int, tau: float, lag: int, share: float, slow_time: float) -> float:
    gamma = _toeplitz_covariance(n, tau, share, slow_time)
    k = np.arange(n)
    exact = (gamma[0]*n + 2.0*np.sum((n - k[1:])*gamma[1:]))/n**2
    # Same quadratic-form expectation as the original Cholesky oracle, using
    # the exact centered Toeplitz sums already defined below. O(n + lag), not
    # sixty O(n**3) factorizations per history length during routine processing.
    expected = _expected_statistics(gamma, np.empty(0, dtype=int), lag)[2]
    if not np.isfinite(exact) or exact <= 0 or not np.isfinite(expected) or expected <= 0:
        raise ConfigurationError('invalid slow-mode variance expectation')
    return float(expected/exact)


@lru_cache(maxsize=256)
def _deficit_table(n: int, lag: int, share: float, slow_time: float) -> np.ndarray:
    return np.array([_deficit(n, tau, lag, share, slow_time) for tau in _TAU_GRID])


@dataclass(frozen=True)
class SlowModeTieredBartlett(TieredBartlettLongRunCovariance):
    """TieredBartlettLongRunCovariance whose variances are divided by the window's deficit under a calibrated
    fast + slow autocorrelation model (module docstring). With ``slow_share`` and ``slow_time`` left None the
    processing stage calibrates them on the run's own selected files before any estimate (calibrated_for,
    calibrate_slow_mode: autocorrelation and half-history ratio at ``calibration_times``); explicit values skip
    the calibration. ``window`` is Wolff's S for the per-column fast time.

    ``error_of_error`` (True) multiplies each column's corrected variance by F(n, tau) = E[true / estimated variance],
    measured in the same processing run on pieces of its own long histories (at least
    ``error_of_error_minimum_length`` configurations) against each full history's corrected variance
    (calibrate_error_of_error); this puts the scatter and bias of the variance estimate of short histories (the error
    on the autocorrelation) into the error the toolkit propagates. Correlations are kept (factor columns scaled)."""

    slow_share: float | None = None
    slow_time: float | None = None
    window: float = 1.5
    calibration_times: tuple[float, ...] = (4.0, 6.0, 8.0)
    error_of_error: bool = False
    error_of_error_minimum_length: int = 1000
    calibration: "SlowModeCalibration | None" = field(default=None, repr=False, compare=False)
    error_of_error_table: "ErrorOfErrorTable | None" = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if (self.slow_share is None) != (self.slow_time is None):
            raise ConfigurationError("give both slow_share and slow_time, or neither (calibrated per run)")
        if self.slow_share is not None and not (0.0 <= self.slow_share < 1.0):
            raise ConfigurationError("slow_share must lie in [0, 1)")
        if self.slow_time is not None and not self.slow_time > 0.5:
            raise ConfigurationError("slow_time must exceed 1/2")
        if not self.window > 0:
            raise ConfigurationError("window must be positive")
        object.__setattr__(self, "calibration_times", tuple(float(t) for t in self.calibration_times))
        if not self.calibration_times or not np.isfinite(self.calibration_times).all():
            raise ConfigurationError('calibration_times must be finite and nonempty')

    def calibrated_for(self, dataset, *, workers: int = 1) -> "SlowModeTieredBartlett":
        """This estimator with slow_share and slow_time calibrated on the dataset's own files (unchanged if set)."""
        need_slow = self.slow_share is None
        need_table = self.error_of_error and self.error_of_error_table is None
        if not (need_slow or need_table):
            return self
        histories = _dataset_histories(dataset, self.calibration_times, workers)
        method = self
        if need_slow:
            calibration = calibrate_slow_mode(histories, estimator=self, window=self.window)
            method = replace(method, slow_share=calibration.slow_share, slow_time=calibration.slow_time,
                             calibration=calibration)
        if need_table:
            method = replace(method, error_of_error_table=calibrate_error_of_error(
                histories, method, minimum_length=self.error_of_error_minimum_length))
        return method

    def deficits(self, values: np.ndarray) -> np.ndarray:
        """Expected-over-exact variance of the mean of every column under the model."""
        if self.slow_share is None:
            raise ConfigurationError("the slow mode is not calibrated; process through the processing stage or set "
                                     "slow_share and slow_time")
        values = np.asarray(values, float)
        if values.ndim != 2 or len(values) < 4 or not np.isfinite(values).all():
            raise ConfigurationError('slow-mode estimation needs finite (configuration, observable) histories')
        table = _deficit_table(values.shape[0], self.lag_for(values.shape[0]), float(self.slow_share), float(self.slow_time))
        taus = np.clip(wolff_integrated_times(values, self.window), _TAU_GRID[0], _TAU_GRID[-1])
        return np.interp(np.log(taus), np.log(_TAU_GRID), table)

    def variance_factors(self, values: np.ndarray) -> np.ndarray:
        """The multiplier of every column's Bartlett variance: 1/deficit, times F(n, tau) with error_of_error."""
        values = np.asarray(values, float)
        factors = 1.0/self.deficits(values)
        if self.error_of_error:
            if self.error_of_error_table is None:
                raise ConfigurationError("the error-of-error table is not calibrated; process through the processing stage")
            factors = factors*self.error_of_error_table.factors(values.shape[0], wolff_integrated_times(values, self.window))
        return factors

    def estimate_numeric(self, histories: np.ndarray) -> CovarianceFactorEstimate:
        estimate = super().estimate_numeric(histories)
        return replace(estimate, factor=np.asarray(estimate.factor)*np.sqrt(self.variance_factors(histories))[None, :])


@dataclass(frozen=True)
class SlowModeCalibration:
    """Calibrated slow share and time, with the fitted class means (observed, model, model without slow mode)."""

    slow_share: float
    slow_time: float
    history_count: int
    column_count: int
    minimum_length: int
    statistics: tuple[str, ...]
    observed: tuple[float, ...]
    standard_errors: tuple[float, ...]
    model: tuple[float, ...]
    unslowed: tuple[float, ...]
    chi2: float

    def report(self) -> str:
        rows = "; ".join(f"{name}: {o:+.4f}({e*1e4:.0f}e-4) obs, {m:+.4f} model, {u:+.4f} without slow mode"
                         for name, o, e, m, u in zip(self.statistics, self.observed, self.standard_errors, self.model,
                                                     self.unslowed))
        return (f"slow-mode calibration: share {self.slow_share:g}, time {self.slow_time:g} configurations, from "
                f"{self.history_count} histories with >= {self.minimum_length} configurations ({self.column_count} "
                f"columns); {rows}; chi2 {self.chi2:.2f} for {len(self.statistics)} statistics")


def _expected_autocovariance(gamma: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """E of the mean-subtracted autocovariance (1/(n-k)) sum_i (x_i - xbar)(x_{i+k} - xbar), Toeplitz gamma."""
    n = len(gamma)
    k = np.arange(n)
    # c_i = (1/n) sum_j gamma(|i-j|), s = (1/n) sum_i c_i
    prefix = np.concatenate(([0.0], np.cumsum(gamma)))
    c = (prefix[k + 1] + prefix[n - k] - gamma[0])/n
    s = c.mean()
    cprefix = np.concatenate(([0.0], np.cumsum(c)))
    out = np.empty(len(lags))
    for m, lag in enumerate(lags):
        count = n - lag
        out[m] = (count*gamma[lag] - cprefix[count] - (cprefix[n] - cprefix[lag]) + count*s)/count
    return out


def _expected_statistics(gamma: np.ndarray, lags: np.ndarray, bartlett_lag: int) -> tuple[np.ndarray, float, float]:
    """Expected autocovariances at 0 and ``lags``; expected squared half-mean difference; expected Bartlett variance
    of the mean (the window's quadratic form, eqns 2-8 of bartlett.py) for a Toeplitz gamma."""
    n = len(gamma)
    window = np.arange(0, bartlett_lag + 1)
    auto = _expected_autocovariance(gamma, np.unique(np.concatenate(([0], lags, window))))
    lookup = dict(zip(np.unique(np.concatenate(([0], lags, window))), auto))
    weights = 1.0 - window[1:]/(bartlett_lag + 1.0)
    correction = ((n - 1.0) - 2.0*np.sum(weights*(n - window[1:]))/n)/n
    bartlett = (n*lookup[0] + 2.0*sum(w*(n - k)*lookup[k] for w, k in zip(weights, window[1:])))/(n*n*correction)
    h = n//2
    d = np.arange(1, 2*h)
    within = h*gamma[0] + 2.0*np.sum((h - d[:h - 1])*gamma[1:h])
    across = np.sum(np.minimum(d, 2*h - d)*gamma[1:2*h])
    half = (2.0*within - 2.0*across)/h**2
    return np.array([lookup[0], *[lookup[k] for k in lags]]), half, bartlett


def _observed_statistics(column: np.ndarray, lags: np.ndarray, bartlett_lag: int) -> tuple[np.ndarray, float, float]:
    n = len(column)
    z = column - column.mean()
    auto = np.array([z[:n - lag] @ z[lag:]/(n - lag) for lag in np.concatenate(([0], lags))])
    h = n//2
    half = (column[:h].mean() - column[h:2*h].mean())**2
    window = np.arange(1, bartlett_lag + 1)
    weights = 1.0 - window/(bartlett_lag + 1.0)
    correction = ((n - 1.0) - 2.0*np.sum(weights*(n - window))/n)/n
    bartlett = (z @ z + 2.0*sum(w*(z[k:] @ z[:-k]) for w, k in zip(weights, window)))/(n*n*correction)
    return auto, half, bartlett


def calibrate_slow_mode(histories: Sequence[np.ndarray], *, estimator: TieredBartlettLongRunCovariance | None = None,
                        minimum_length: int = 300, lags: Sequence[int] = (5, 10, 20, 40), window: float = 1.5,
                        shares: Sequence[float] = tuple(np.round(np.arange(0.0, 0.3001, 0.005), 3)),
                        slow_times: Sequence[float] = (10., 15., 20., 25., 30., 40., 50., 60., 80., 100., 150., 200.)
                        ) -> SlowModeCalibration:
    """Fit (share, time) to the long histories (at least ``minimum_length`` configurations) of a run.

    Statistics, each a mean over histories of its mean over the history's columns: the normalized autocovariance at
    ``lags`` and the half-history ratio R2 = h (mean_1 - mean_2)^2 / 2 / (n v), v the estimator's variance of the
    mean (the quantity the correction acts on). Model values are expectations under the fast + slow model with each
    column's own Wolff time (ratios of expectations). The fit minimizes chi^2 with the covariance of the statistics
    estimated from their spread over histories (histories are independent). Lags below 5 are not used: there the
    single-exponential fast part does not describe the measured shape and the slow part is indistinguishable."""
    estimator = estimator or TieredBartlettLongRunCovariance(tiers=((33, 32), (256, 64)), fallback_lag=6)
    if not shares or not slow_times or any(not 0 <= f < 1 for f in shares) or any(not t > .5 for t in slow_times):
        raise ConfigurationError('declare valid nonempty slow-share and slow-time grids')
    long = [np.asarray(h, float) for h in histories if np.asarray(h).shape[0] >= minimum_length]
    if len(long) < len(lags) + 3:
        raise ConfigurationError(f"{len(long)} histories with {minimum_length} configurations cannot calibrate the slow mode")
    lags = np.asarray(lags, int)
    if not len(lags) or np.any(lags <= 0) or np.max(lags) >= minimum_length:
        raise ConfigurationError('positive calibration lags must be shorter than minimum_length')
    per_history_observed, fast_terms, slow_terms, columns = [], [], {t: [] for t in slow_times}, 0
    for values in long:
        n = values.shape[0]
        bartlett_lag = estimator.lag_for(n)
        taus = wolff_integrated_times(values, window)
        observed_rows, fast_rows = [], []
        for j in range(values.shape[1]):
            auto, half, bartlett = _observed_statistics(values[:, j], lags, bartlett_lag)
            if auto[0] <= 0:
                continue
            observed_rows.append(np.concatenate((auto[1:]/auto[0], [(n//2)*half/2.0/(n*bartlett)])))
            fast_rows.append(_expected_statistics(_toeplitz_covariance(n, taus[j], 0.0, 1.0), lags, bartlett_lag))
            columns += 1
        if not observed_rows:
            continue
        per_history_observed.append(np.mean(observed_rows, axis=0))
        fast_terms.append((n, fast_rows))
        for t in slow_times:
            slow_terms[t].append(_expected_statistics(_toeplitz_covariance(n, 1.0, 1.0, t), lags, bartlett_lag))
    observed = np.array(per_history_observed)
    if len(observed) < len(lags)+3:
        raise ConfigurationError('too few nonconstant independent histories to calibrate the slow mode')
    mean = observed.mean(0)
    covariance = np.cov(observed, rowvar=False)/len(observed)
    inverse = np.linalg.pinv(covariance)

    def model(f: float, t: float) -> np.ndarray:
        rows = []
        for (n, fast_rows), slow in zip(fast_terms, slow_terms[t]):
            values = []
            for fast in fast_rows:
                auto = (1 - f)*fast[0] + f*slow[0]
                half = (1 - f)*fast[1] + f*slow[1]
                bartlett = (1 - f)*fast[2] + f*slow[2]
                values.append(np.concatenate((auto[1:]/auto[0], [(n//2)*half/2.0/(n*bartlett)])))
            rows.append(np.mean(values, axis=0))
        return np.mean(rows, axis=0)

    best = None
    for t in slow_times:
        for f in shares:
            m = model(float(f), float(t))
            r = m - mean
            chi2 = float(r @ inverse @ r)
            if best is None or chi2 < best[0]:
                best = (chi2, float(f), float(t), m)
    chi2, share, time, fitted = best
    names = tuple(f"rho({k})" for k in lags) + ("R2",)
    return SlowModeCalibration(share, time, len(observed), columns, minimum_length, names, tuple(mean),
                               tuple(np.sqrt(np.diag(covariance))), tuple(fitted), tuple(model(0.0, slow_times[0])), chi2)


def _read_calibration_histories(args):
    from ..process import _EntryTask, _read_entry_histories
    entry, window, observables, combine, times = args
    task = _EntryTask(entry, window, observables, combine, None, None, None, None)
    selected, joint = _read_entry_histories(task)
    rows = [int(np.argmin(np.abs(selected - t))) for t in times]
    width = len(selected)
    count = len(task.history_names)
    columns = [block*width + row for block in range(count) for row in rows]
    return joint[:, columns]


def _dataset_histories(dataset, times: Sequence[float], workers: int) -> list[np.ndarray]:
    """Histories (configurations, columns) of every selected file: its observables at the flow times nearest
    ``times`` (thermalization cuts as stored in the files)."""
    from ...execution import ordered_map
    from ..process import _catalog
    entries = _catalog(dataset).entries
    combine = tuple((target, tuple(weights.items())) for target, weights in dataset.combine.items())
    tasks = [(entry, dataset.times, dataset.observables, combine, tuple(times)) for entry in entries]
    return list(ordered_map(_read_calibration_histories, iter(tasks), workers=max(1, min(workers, len(tasks)))))


def calibrate_slow_mode_from_dataset(dataset, *, times: Sequence[float], workers: int = 1, **options) -> SlowModeCalibration:
    """Calibrate from a DatasetConfiguration's own files (see _dataset_histories)."""
    return calibrate_slow_mode(_dataset_histories(dataset, times, workers), **options)


@dataclass(frozen=True)
class ErrorOfErrorTable:
    """F(m, tau bin) = mean over pieces of length m of (corrected long-history variance, scaled to m) / (corrected piece
    variance); the pieces are cut from histories with at least ``minimum_length`` configurations and binned by the
    piece's own Wolff tau (``edges``). Between lengths F is linear in ln n; below the shortest length it is constant;
    above the longest, F = 1 + (F_last - 1) m_last / n (relative variance of the estimate ~ 1/n, an assumption); F >= 1."""

    lengths: tuple[int, ...]
    edges: tuple[float, ...]
    values: tuple[tuple[float, ...], ...]
    counts: tuple[tuple[int, ...], ...]
    history_count: int
    column_count: int
    minimum_length: int

    def factors(self, n: int, taus: np.ndarray) -> np.ndarray:
        table = np.asarray(self.values, float)
        lengths = np.asarray(self.lengths, float)
        bins = np.clip(np.searchsorted(np.asarray(self.edges), np.asarray(taus, float), side="right") - 1, 0, table.shape[1] - 1)
        per_bin = np.array([1.0 + (table[-1, b] - 1.0)*lengths[-1]/n if n > lengths[-1]
                            else np.interp(np.log(n), np.log(lengths), table[:, b]) for b in range(table.shape[1])])
        return np.maximum(per_bin[bins], 1.0)

    def report(self) -> str:
        heads = ", ".join(f"[{lo:g}, {hi:g})" for lo, hi in zip(self.edges[:-1], self.edges[1:]))
        rows = "; ".join(f"n={m}: " + " ".join(f"{v:.2f}({c})" for v, c in zip(vals, cnt))
                         for m, vals, cnt in zip(self.lengths, self.values, self.counts))
        return (f"error-of-error table F = E[true/estimated variance] from {self.history_count} histories with >= "
                f"{self.minimum_length} configurations ({self.column_count} columns); tau bins {heads}; {rows}")


def calibrate_error_of_error(histories: Sequence[np.ndarray], estimator: "SlowModeTieredBartlett", *,
                             minimum_length: int = 1000, lengths: Sequence[int] = _ERROR_OF_ERROR_LENGTHS,
                             edges: Sequence[float] = _ERROR_OF_ERROR_EDGES) -> ErrorOfErrorTable:
    """Measure ErrorOfErrorTable on non-overlapping pieces of the long histories (Cowan, arXiv:1809.05778, for
    treating estimated variances as uncertain; this ratio calibration is NOT that paper's likelihood
    or a full marginalization over covariance uncertainty). Each piece's
    production Bartlett variance at its own lag, divided by the deficit at its own Wolff tau, is compared with the full
    history's production variance divided by its deficit, scaled by n/m. A bin without pieces takes the mean over
    all bins at that length."""
    long = [np.asarray(h, float) for h in histories if np.asarray(h).shape[0] >= minimum_length]
    if len(long) < 3:
        raise ConfigurationError(f"{len(long)} histories with {minimum_length} configurations cannot calibrate the error of the error")
    lengths = tuple(int(m) for m in lengths)
    if not lengths or min(lengths) < 4 or list(lengths) != sorted(set(lengths)):
        raise ConfigurationError('error-of-error lengths must increase and be at least four')
    edges = np.asarray(edges, float)
    if len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ConfigurationError('error-of-error tau-bin edges must increase')
    sums = np.zeros((len(lengths), len(edges) - 1)); counts = np.zeros_like(sums, dtype=int)
    pooled_sum = np.zeros(len(lengths)); pooled_count = np.zeros(len(lengths), dtype=int)
    share, slow_time = float(estimator.slow_share), float(estimator.slow_time)
    columns = 0
    for values in long:
        n = values.shape[0]
        reference = _bartlett_variance_of_mean(values.T, estimator.lag_for(n))/estimator.deficits(values)
        columns += values.shape[1]
        for i, m in enumerate(lengths):
            if m > n:
                continue
            table = _deficit_table(m, estimator.lag_for(m), share, slow_time)
            for k in range(n//m):
                piece = values[k*m:(k + 1)*m]
                variance = _bartlett_variance_of_mean(piece.T, estimator.lag_for(m))
                taus = wolff_integrated_times(piece, estimator.window)
                deficit = np.interp(np.log(np.clip(taus, _TAU_GRID[0], _TAU_GRID[-1])), np.log(_TAU_GRID), table)
                good = (variance > 0) & (reference > 0)
                ratio = reference[good]*n/m*deficit[good]/variance[good]
                bins = np.clip(np.searchsorted(edges, taus[good], side="right") - 1, 0, len(edges) - 2)
                np.add.at(sums[i], bins, ratio); np.add.at(counts[i], bins, 1)
                pooled_sum[i] += ratio.sum(); pooled_count[i] += ratio.size
    if np.any(pooled_count == 0):
        missing = [m for m,c in zip(lengths, pooled_count) if c == 0]
        raise ConfigurationError(f'no calibration pieces for error-of-error lengths {missing}')
    with np.errstate(invalid="ignore", divide="ignore"):
        table = np.where(counts > 0, sums/np.maximum(counts, 1), (pooled_sum/np.maximum(pooled_count, 1))[:, None])
    return ErrorOfErrorTable(tuple(int(m) for m in lengths), tuple(float(e) for e in edges),
                             tuple(tuple(float(v) for v in row) for row in table),
                             tuple(tuple(int(c) for c in row) for row in counts), len(long), columns, minimum_length)
