"""PSD Bartlett factors and optional calibrated slow-tail covariance.

Bartlett (1950), doi:10.1093/biomet/37.1-2.1; Wolff (2004),
hep-lat/0306017; Schaefer, Sommer and Virotta (2011), arXiv:1009.5228.
Slow-tail/error-of-error calibration is adapted from Curtis Taylor Peterson's
GradientFlowRGToolkit 5d07b1d, MIT license in ../_analysis_engine/LICENSE.
Its cross-ensemble transfer model is conditional, not a measured long tail on
a short history or a marginalization over covariance-estimator uncertainty.
"""
from dataclasses import asdict, dataclass, replace
import numpy as np
import gvar as gv

from .bartlett import automatic_bartlett_bandwidth, plugin_bartlett_bandwidth


def bartlett_factor(values, lag):
    """Cov(mean)=F.T@F with the exact finite-N IID-centering correction.

    The padded moving-sum identity is Bartlett/Newey--West. The finite-N
    centering correction and factor convention follow the documented Peterson
    implementation in stages/statistics/bartlett.py, Eqs. (2)--(8).
    """
    X = np.asarray(values, float)
    if X.ndim != 2 or len(X) < 4 or not np.isfinite(X).all():
        raise ValueError('Supply finite unbinned (configuration, observable) histories, N>=4')
    n = len(X)
    if isinstance(lag, bool) or int(lag) != lag or not 0 <= lag < n:
        raise ValueError('Bartlett lag must be an integer in [0,N)')
    lag = int(lag); b = lag+1
    Z = np.pad(X-X.mean(0), ((lag,lag),(0,0)))
    sums = np.vstack((np.zeros((1,X.shape[1])), np.cumsum(Z,axis=0)))
    rolling = sums[b:]-sums[:-b]
    k = np.arange(1,lag+1)
    correction = ((n-1)-2*np.sum((1-k/b)*(n-k))/n)/n
    if not np.isfinite(correction) or correction <= 0:
        raise ValueError('Invalid Bartlett centering correction')
    return rolling/np.sqrt(b*n*n*correction), float(correction)


def _engine():
    from ..toolkit_support import load_analysis_engine
    load_analysis_engine()
    from .._analysis_engine.stages.statistics import slow_mode
    return slow_mode


def history_bartlett_factor(values, lag, layout=None):
    """Shared regular/replica kernel for Bartlett and Lugsail estimates."""
    if layout is None:
        return bartlett_factor(values, lag)
    _engine()
    from .._analysis_engine.stages.statistics.replicas import Replica, ReplicaLayout, ReplicaBartlett
    replicas = ReplicaLayout(tuple(Replica(r['name'], tuple(r['coordinates']), int(r['cadence'])) for r in layout))
    if replicas.configuration_count != len(values):
        raise ValueError('History rows disagree with replica layout')
    if sum(int(r.grid[-1]) + 1 + 2 * int(lag) for r in replicas.replicas) * values.shape[1] * 8 * 3 > 256 * 1024**2:
        raise ValueError('Gap-aware Bartlett scratch exceeds 256 MiB')
    factor, inverse_correction = ReplicaBartlett(replicas, int(lag))._factor(values, int(lag))
    return factor, 1 / inverse_correction


def validate_options(options):
    options = dict(options or {})
    allowed = {'tiers','fallback_lag','relative_tolerance','slow_share','slow_time',
               'window','calibration_times','error_of_error','error_of_error_minimum_length',
               'calibration_minimum_length','history_manifest','history_policy','autocorrelation_policy',
               'covariance_uncertainty','marginal_lugsail','minimum_lag_tau_multiple',
               'full_lugsail','autocorrelation_pooling'}
    unknown = set(options)-allowed
    if unknown: raise ValueError(f'Unknown autocorrelation options: {sorted(unknown)}')
    for key in ('history_policy','autocorrelation_policy'):
        if options.get(key,'record') not in ('record','raise'):
            raise ValueError(f'{key} must be record or raise')
    if options.get('covariance_uncertainty', 'none') not in ('none', 'fixed-b'):
        raise ValueError("covariance_uncertainty must be 'none' or 'fixed-b'")
    lugsail = options.get('marginal_lugsail')
    if lugsail is not None:
        r, c = lugsail
        if not np.isfinite(r) or r <= 1 or not 0 < c < 1:
            raise ValueError('marginal_lugsail must be (r>1, 0<c<1)')
        options['marginal_lugsail'] = (float(r), float(c))
    full = options.get('full_lugsail')
    if full is not None:
        r, c = full
        if not np.isfinite(r) or r <= 1 or not 0 < c < 1:
            raise ValueError('full_lugsail must be (r>1, 0<c<1)')
        if lugsail is not None:
            raise ValueError('Choose marginal_lugsail OR full_lugsail')
        options['full_lugsail'] = (float(r), float(c))
    if options.get('autocorrelation_pooling', 'none') not in ('none', 'hierarchical'):
        raise ValueError("autocorrelation_pooling must be 'none' or 'hierarchical'")
    multiple = options.get('minimum_lag_tau_multiple')
    if multiple is not None and (not np.isfinite(multiple) or multiple <= 0):
        raise ValueError('minimum_lag_tau_multiple must be positive')
    return options


def calibrate(histories, options):
    """Calibrate ONLY on probes of the actually selected, unbinned histories.

    No synthetic slow-mode constants and no external-run calibration are used.
    Short-history error-of-error correction requires adequate long histories;
    absent calibration data raises rather than substituting a factor of one.
    """
    sm = _engine()
    options = validate_options(options)
    kwargs = {k:v for k,v in options.items() if k not in
              ('calibration_minimum_length','history_manifest','history_policy','autocorrelation_policy')}
    kwargs.setdefault('tiers',((33,32),(256,64)))
    kwargs.setdefault('fallback_lag',6)
    kwargs.setdefault('relative_tolerance',.2)
    kwargs.setdefault('calibration_times',(3.,6.))
    method = sm.SlowModeTieredBartlett(**kwargs)
    if method.slow_share is None:
        result = sm.calibrate_slow_mode(histories, estimator=method,
            minimum_length=options.get('calibration_minimum_length',300), window=method.window)
        method = replace(method, slow_share=result.slow_share,
                          slow_time=result.slow_time, calibration=result)
    if method.error_of_error:
        table = sm.calibrate_error_of_error(histories,method,
            minimum_length=method.error_of_error_minimum_length)
        method = replace(method,error_of_error_table=table)
    return method


@dataclass(frozen=True)
class FactorDiagnostics:
    n_configurations: int
    n_observables: int
    estimator: str
    bandwidth_method: str
    bandwidth: int
    bandwidth_fraction: float
    tau_int_median: float
    tau_int_max: float
    iid_centering_correction: float
    psd_adjusted: bool
    psd_relative_frobenius_change: float
    fallback_reason: str
    scan_lower_bandwidth: int
    scan_upper_bandwidth: int
    scan_lower_median_se_ratio: float
    scan_upper_median_se_ratio: float
    scan_max_abs_log_se_ratio: float | None
    variance_factor_min: float
    variance_factor_median: float
    variance_factor_max: float
    slow_share: float | None
    slow_time: float | None
    error_of_error: bool
    autocorrelation_status: str
    assumptions: str
    lag_rule_detail: str = ''
    marginal_lugsail_r: float | None = None
    marginal_lugsail_c: float | None = None
    marginal_lugsail_inner_lag: int | None = None
    marginal_variance_ratio_min: float = 1.0
    marginal_variance_ratio_median: float = 1.0
    marginal_variance_ratio_max: float = 1.0
    marginal_lugsail_floored_fraction: float = 0.0
    covariance_uncertainty: str = 'none'
    covariance_dof: float | None = None
    covariance_kappa: float = 1.0
    covariance_kappa_method: str = ''
    lugsail_mode: str = 'none'
    full_lugsail_negative_mass: float | None = None
    log_inflation_median: float = 0.0
    pooled_variance_multiplier: float = 1.0
    pooled_covariance_dof: float | None = None

    def as_dict(self): return asdict(self)


def politis_flat_top_lag(X, *, r=2.0, threshold_constant=2.0, consecutive=None, max_fraction=.25):
    """Flat-top lag rule of Politis (2003), J. Time Ser. Anal. 24, 517.

    For each channel m_hat is the smallest lag after which K consecutive sample
    autocorrelations are all below c*sqrt(log10 N / N) (c=2, K=max(5,
    sqrt(log10 N))).  The flat-top (zero-Lugsail) window with flat fraction 1/r
    must keep lags <= m_hat at full weight, so M = ceil(r (m_hat+1)) - 1 and
    its inner lag floor((M+1)/r)-1 equals m_hat.  For the joint matrix the
    largest channel m_hat is used (Politis 2011 recommends the maximum over
    components).  Returns (M, info).
    """
    X = np.asarray(X, float)
    n, p = X.shape
    Z = X - X.mean(0)
    var = np.mean(Z * Z, axis=0)
    active = var > 0
    if not active.any():
        return 1, dict(m_hat_max=0, m_hat_median=0., threshold=float('nan'), consecutive=0)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    spectrum = np.fft.rfft(Z[:, active], n=size, axis=0)
    acov = np.fft.irfft(spectrum * np.conj(spectrum), n=size, axis=0)[:n] / n
    rho = acov / acov[0]
    K = int(consecutive) if consecutive is not None else max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    threshold = threshold_constant * np.sqrt(np.log10(n) / n)
    below = np.abs(rho[1:]) < threshold            # lags 1..n-1
    window = np.ones(K)
    runs = np.apply_along_axis(lambda b: np.convolve(b.astype(float), window, 'valid'), 0, below)
    hit = runs >= K - 0.5                           # run of K starting at lag index+1
    first = np.where(hit.any(axis=0), hit.argmax(axis=0), runs.shape[0])  # m_hat per channel
    m_hat = int(first.max())
    maximum = max(1, min(n - 2, int(n * max_fraction)))
    lag = int(min(maximum, max(1, int(np.ceil(r * (m_hat + 1))) - 1)))
    return lag, dict(m_hat_max=m_hat, m_hat_median=float(np.median(first)), threshold=float(threshold),
                     consecutive=K, capped=bool(int(np.ceil(r * (m_hat + 1))) - 1 > maximum))


def _full_flat_top_factor(F, Fi, c, floor_var):
    """PSD factor of the FULL signed Lugsail matrix (F'F - c Fi'Fi)/(1-c).

    Works in correlation units on the row space of [F; Fi] (never forms a
    p x p matrix): QR of the stacked factor, eigen-decomposition of the small
    signed core, negative eigenvalues set to zero (Politis 2011 PSD
    correction).  Clipping can only ADD a PSD matrix, so no linear
    combination's variance decreases.  Diagonals are then floored at the
    Bartlett variances.  Returns (factor, info).
    """
    p = F.shape[1]
    outer = np.sum(F * F, axis=0)
    full_diag = (outer - c * np.sum(Fi * Fi, axis=0)) / (1 - c)
    active = floor_var > 0
    scale = np.sqrt(np.where(active, np.maximum(full_diag, floor_var), 1.0))
    H = np.vstack((F[:, active], Fi[:, active])) / scale[active]
    weights = np.r_[np.full(len(F), 1 / (1 - c)), np.full(len(Fi), -c / (1 - c))]
    Q, R = np.linalg.qr(H.T, mode='reduced')       # H = R^T Q^T
    core = (R * weights[None, :]) @ R.T
    eigenvalues, U = np.linalg.eigh(0.5 * (core + core.T))
    negative = eigenvalues < 0
    total = float(np.sum(np.abs(eigenvalues)))
    info = dict(negative_eigenvalue_fraction=float(np.sum(-eigenvalues[negative]) / total) if total else 0.,
                negative_modes=int(negative.sum()), retained_modes=int((~negative).sum()))
    keep = ~negative
    G = np.sqrt(eigenvalues[keep])[:, None] * (U[:, keep].T @ Q.T)   # factor in correlation units
    factor = np.zeros((G.shape[0], p))
    factor[:, active] = G * scale[active]
    repaired_var = np.sum(factor * factor, axis=0)
    lift = np.divide(floor_var, repaired_var, out=np.ones(p), where=repaired_var > 0)
    lift = np.where(active, np.maximum(1.0, lift), 1.0)
    factor *= np.sqrt(lift)[None, :]
    info['variance_ratio'] = np.divide(np.sum(factor * factor, axis=0), floor_var,
                                       out=np.ones(p), where=floor_var > 0)
    info['floored_fraction'] = float(np.mean(lift[active] > 1 + 1e-12)) if active.any() else 0.
    return factor, info


def factor_average(data, *, method=None, bandwidth=None, bandwidth_method='plugin',
                   max_fraction=.25, window_factor=5., relative_tolerance=.2, layout=None,
                   marginal_lugsail=None, covariance_uncertainty='none',
                   minimum_lag_tau_multiple=None, full_lugsail=None):
    """One joint PSD estimate; original operator/flow-time correlations retained.

    Optional, PSD-preserving robustness layers (all recorded in diagnostics):

    * ``minimum_lag_tau_multiple=m``: lag >= ceil(m * max tau_int) (Wolff
      window), still capped at ``max_fraction * N``; protects against the
      plug-in rule truncating slow modes.
    * ``marginal_lugsail=(r, c)``: Lugsail (Vats--Flegal) bias-corrected
      MARGINAL variances, never below Bartlett, with the Bartlett correlation
      matrix: Cov = D R_B D.  A full signed Lugsail matrix is usually
      indefinite on these 2204-dimensional vectors; this keeps PSD exactly.
    * ``full_lugsail=(r, c)``: bias-correct the FULL matrix (cross-time and
      cross-operator covariances too) with a controlled PSD correction in the
      factor's row space; diagonals floored at Bartlett.  Alternative to
      ``marginal_lugsail``.
    * ``bandwidth_method='politis'``: flat-top lag rule (Politis 2003) chosen
      for the Lugsail/flat-top window rather than Bartlett's plug-in lag.
    * ``covariance_uncertainty='fixed-b'``: multiply the ensemble covariance by
      kappa = E[sigma^2/s^2] from the fixed-b law of the kernel estimator
      (processing/covariance_uncertainty.py), folding the estimator's own
      sampling uncertainty into every downstream error.

    This estimator never silently falls back or repairs negative eigenvalues.
    """
    keys = sorted(data)
    if not np.isfinite(relative_tolerance) or relative_tolerance<=0:
        raise ValueError('relative_tolerance must be positive and finite')
    if not keys: return {}, None
    if len({len(data[k]) for k in keys}) != 1:
        raise ValueError('All channels must have the same aligned configuration count')
    X = np.column_stack([data[k] for k in keys]).astype(float)
    n,p = X.shape
    irregular = layout is not None and (len(layout)!=1 or
        np.any(np.diff(layout[0]['coordinates'])!=layout[0]['cadence']))
    if irregular and bandwidth is None:
        raise ValueError('Declare an explicit Bartlett lag for gaps/replicas; do not select a lag from stitched rows')
    if layout is not None and method is not None:
        if len(layout)!=1 or np.any(np.diff(layout[0]['coordinates'])!=layout[0]['cadence']):
            raise ValueError('Slow-tail correction requires one regular stream; use bartlett-factor for gaps/replicas')
    if method is not None:
        if bandwidth is not None: raise ValueError('Slow Bartlett uses its declared tiered lags; clear bartlett_bandwidth')
        lag = method.lag_for(n); rule = 'tiered'
    elif bandwidth is not None:
        lag = bandwidth; rule = 'explicit'
    elif minimum_lag_tau_multiple is not None and irregular:
        raise ValueError('minimum_lag_tau_multiple requires a regular history (tau from stitched rows is invalid)')
    elif bandwidth_method == 'plugin':
        lag,_ = plugin_bartlett_bandwidth(X,max_fraction=max_fraction); rule = 'plugin'
    elif bandwidth_method == 'self-consistent':
        lag,_ = automatic_bartlett_bandwidth(X,window_factor=window_factor,max_fraction=max_fraction)
        rule = 'self-consistent'
    elif bandwidth_method == 'politis':
        if irregular:
            raise ValueError('The Politis flat-top rule needs one regular stream')
        lugsail_spec = full_lugsail if full_lugsail is not None else marginal_lugsail
        flat_r = 2.0 if lugsail_spec is None else float(lugsail_spec[0])
        lag, politis_info = politis_flat_top_lag(X, r=flat_r, max_fraction=max_fraction)
        rule = 'politis'
    else: raise ValueError('Unknown bandwidth method')
    if marginal_lugsail is not None and full_lugsail is not None:
        raise ValueError('Choose marginal_lugsail OR full_lugsail')
    detail = ''
    if rule == 'politis':
        detail = (f"Politis flat-top: m_hat max={politis_info['m_hat_max']}, median={politis_info['m_hat_median']:g}"
                  + (' (capped at max_fraction)' if politis_info['capped'] else ''))
        if covariance_uncertainty == 'fixed-b':
            from .covariance_uncertainty import effective_dof
            spec = full_lugsail if full_lugsail is not None else marginal_lugsail
            r_c = (None, None) if spec is None else tuple(map(float, spec))
            start = lag
            while lag > 1 and effective_dof(n, lag, *r_c) < 8.0:
                lag -= 1
            if lag < start:
                detail += f'; lag {start} limited to {lag} to keep >= 8 effective covariance dof'
    if minimum_lag_tau_multiple is not None and method is None and bandwidth is None:
        sm0 = _engine()
        tau0 = sm0.wolff_integrated_times(X, 1.5)
        floor = int(np.ceil(minimum_lag_tau_multiple * float(np.max(tau0))))
        cap = max(1, min(n - 2, int(n * max_fraction)))
        if floor > lag:
            detail = f'{rule} lag {int(lag)} raised to ceil({minimum_lag_tau_multiple:g} max tau_int)={floor}'
            target = min(floor, cap)
            if floor > cap:
                detail += f', capped at {cap} (tau floor NOT met)'
            # A longer window lowers bias but raises the estimator variance. Never
            # trade the bias for an unusable covariance: keep >= 8 effective dof.
            from .covariance_uncertainty import effective_dof
            spec = full_lugsail if full_lugsail is not None else marginal_lugsail
            r_c = (None, None) if spec is None else tuple(map(float, spec))
            while target > lag and effective_dof(n, target, *r_c) < 8.0:
                target -= 1
            if target < min(floor, cap):
                detail += f'; limited to {target} to keep >= 8 effective covariance dof (tau floor NOT met)'
            lag = target
            rule = rule + '+tau-floor'
    def make_factor(selected):
        if layout is None: return bartlett_factor(X,selected)
        _engine()
        from .._analysis_engine.stages.statistics.replicas import Replica, ReplicaLayout, ReplicaBartlett
        replicas = ReplicaLayout(tuple(Replica(r['name'],tuple(r['coordinates']),int(r['cadence'])) for r in layout))
        if replicas.configuration_count != n: raise ValueError('History rows disagree with replica layout')
        if sum(int(r.grid[-1])+1+2*int(selected) for r in replicas.replicas)*p*8*3 > 256*1024**2:
            raise ValueError('Gap-aware Bartlett scratch exceeds 256 MiB; use a sparse history kernel or narrower processing support')
        # Reuse the independently tested kernel, without an unnecessary SVD
        # of every large history factor just to report its numerical rank.
        F,inverse_correction = ReplicaBartlett(replicas,int(selected))._factor(X,int(selected))
        return F,1/inverse_correction
    F,correction = make_factor(lag)
    variance_factors = np.ones(p) if method is None else method.variance_factors(X)
    if not np.isfinite(variance_factors).all() or np.any(variance_factors <= 0):
        raise ValueError('Slow-tail variance factors must be positive and finite')
    F *= np.sqrt(variance_factors)[None,:]
    base_var = np.sum(F*F, axis=0)   # selected-lag estimate before robustness layers
    lug = dict(r=None, c=None, inner=None, ratio=np.ones(p), floored=0.)
    if marginal_lugsail is not None:
        if method is not None:
            raise ValueError('marginal_lugsail and slow-bartlett tail models are alternatives; choose one')
        r_l, c_l = map(float, marginal_lugsail)
        inner = max(0, int(np.floor((int(lag) + 1) / r_l)) - 1)
        Fi, _ = make_factor(inner)
        outer_var = np.sum(F * F, axis=0)
        lug_var = (outer_var - c_l * np.sum(Fi * Fi, axis=0)) / (1 - c_l)
        ratio = np.divide(lug_var, outer_var, out=np.ones(p), where=outer_var > 0)
        floored = ~(ratio > 1.0)
        ratio = np.where(floored, 1.0, ratio)
        F *= np.sqrt(ratio)[None, :]
        active = outer_var > 0
        lug = dict(r=r_l, c=c_l, inner=inner, ratio=ratio,
                   floored=float(np.mean(floored[active])) if active.any() else 0.)
        del Fi
    full_info = None
    if full_lugsail is not None:
        if method is not None:
            raise ValueError('full_lugsail and slow-bartlett tail models are alternatives; choose one')
        r_l, c_l = map(float, full_lugsail)
        if not np.isfinite(r_l) or r_l <= 1 or not 0 < c_l < 1:
            raise ValueError('full_lugsail must be (r>1, 0<c<1)')
        inner = max(0, int(np.floor((int(lag) + 1) / r_l)) - 1)
        Fi, _ = make_factor(inner)
        F, full_info = _full_flat_top_factor(F, Fi, c_l, base_var)
        ratio = full_info.pop('variance_ratio')
        lug = dict(r=r_l, c=c_l, inner=inner, ratio=ratio, floored=full_info['floored_fraction'])
        del Fi
    # Ensemble-level variance inflation over IID (median over channels, log),
    # before the fold: the summary statistic used by cross-ensemble pooling.
    sample_var = np.var(X, axis=0, ddof=1) / n
    current_var = np.sum(F * F, axis=0)
    usable = (sample_var > 0) & (current_var > 0)
    log_inflation = float(np.median(np.log(current_var[usable] / sample_var[usable]))) if usable.any() else 0.
    if covariance_uncertainty not in ('none', 'fixed-b'):
        raise ValueError("covariance_uncertainty must be 'none' or 'fixed-b'")
    folding = None
    if covariance_uncertainty == 'fixed-b':
        if irregular:
            raise ValueError('fixed-b folding is implemented for one regular stream; supply a regular history')
        from .covariance_uncertainty import covariance_uncertainty as _fold
        folding = _fold(n, int(lag), inner_lag=lug['inner'], lugsail_c=lug['c'])
        F *= np.sqrt(folding.kappa)
    if full_info is not None:
        detail = (detail + '; ' if detail else '') + (
            f"full flat-top matrix: negative-eigenvalue mass {full_info['negative_eigenvalue_fraction']:.3g} "
            f"({full_info['negative_modes']} modes) set to zero")
    # A latent factor avoids dense eigenvalue repair even when p>N.
    latent = gv.gvar(np.zeros(len(F)), np.ones(len(F)))
    values = X.mean(0)+F.T@latent
    sm = _engine(); tau_unresolved = False
    if not irregular:
        tau = sm.wolff_integrated_times(X, 1.5 if method is None else method.window)
    else:
        taus=[];start=0
        for replica in layout:
            count=len(replica['coordinates']);sample=X[start:start+count];start+=count
            cuts=np.r_[0,np.flatnonzero(np.diff(replica['coordinates'])!=replica['cadence'])+1,count]
            for left,right in zip(cuts,cuts[1:]):
                if right-left>=4: taus.append(sm.wolff_integrated_times(sample[left:right]))
                else: tau_unresolved=True
        tau = np.max(taus,axis=0) if taus else np.full(p,.5)
        tau_unresolved |= not bool(taus)
    # Nearby-bandwidth checks use the same deterministic correction, isolating
    # lag sensitivity rather than changing the calibrated slow-mode model.
    low,high = max(0,int(lag)//2),min(n-1,max(int(lag)+1,2*int(lag)))
    var = base_var
    comparisons = []
    for other in (low,high):
        factor,_ = make_factor(other)
        comparisons.append(np.sqrt(np.divide(np.sum(factor*factor,axis=0)*variance_factors,
            var,out=np.ones(p),where=var>0)))
    valid = var>0
    ratio = np.concatenate([r[valid] for r in comparisons])
    delta = float(np.max(np.abs(np.log(ratio)),initial=0.)) if np.all(ratio>0) else float('inf')
    stable = not tau_unresolved and np.isfinite(delta) and delta <= np.log1p(relative_tolerance)
    diag = FactorDiagnostics(n,p,'slow-bartlett-factor' if method else 'bartlett-factor',rule,
        int(lag),float(lag/n),float(np.median(tau)),float(np.max(tau)),correction,
        False,0.,'',low,high,float(np.median(comparisons[0][valid])) if valid.any() else 1.,
        float(np.median(comparisons[1][valid])) if valid.any() else 1.,delta if np.isfinite(delta) else None,
        float(variance_factors.min()),float(np.median(variance_factors)),float(variance_factors.max()),
        None if method is None else method.slow_share,None if method is None else method.slow_time,
        False if method is None else method.error_of_error,
        'bandwidth-stable' if stable else 'unresolved-bandwidth',
        'Ordered stationary history required; bandwidth check is not proof of stationarity. '
        + ('Tau diagnostics use the largest contiguous-segment estimate; short segments unresolved. ' if irregular else '')
        + ('Slow-tail transfer/calibration parameters held fixed; error-of-error scaling is conditional, not full marginalization.'
           if method else 'No modeled tail beyond the selected Bartlett window.')
        + (' Marginal variances Lugsail bias-corrected (floored at Bartlett), Bartlett correlations.' if marginal_lugsail else '')
        + (' Full Lugsail (flat-top) matrix, negative eigenvalues set to zero in correlation units, diagonals floored at Bartlett.' if full_lugsail else '')
        + (' Covariance multiplied by the fixed-b posterior-mean factor kappa (estimator uncertainty folded in).' if folding else ''),
        detail, lug['r'], lug['c'], lug['inner'],
        float(np.min(lug['ratio'])), float(np.median(lug['ratio'])), float(np.max(lug['ratio'])), lug['floored'],
        covariance_uncertainty, None if folding is None else folding.satterthwaite_dof,
        1.0 if folding is None else folding.kappa, '' if folding is None else folding.kappa_method,
        'full' if full_lugsail is not None else ('marginal' if marginal_lugsail is not None else 'none'),
        None if full_info is None else full_info['negative_eigenvalue_fraction'], log_inflation)
    return dict(zip(keys,values)),diag
