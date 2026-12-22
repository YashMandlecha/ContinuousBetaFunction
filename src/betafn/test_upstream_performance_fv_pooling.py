# Adapted from Curtis Taylor Peterson, GradientFlowRGToolkit 5d07b1d; MIT, see _analysis_engine/LICENSE.
from __future__ import annotations

from dataclasses import replace

import gvar as gv
import numpy as np
import pytest

import betafn._analysis_engine as gf
from betafn._analysis_engine.stages.fv_pooling import _posterior
from betafn._analysis_engine.strong_coupling.graph import _ensemble_pieces, _pooling


@pytest.fixture(scope="module")
def source() -> gf.ProcessingResult:
    """Four bare couplings, three volumes, three masses; slopes smooth in the coupling plus noise."""
    return make_source(tuple(np.linspace(2., 10., 17)))


def make_source(times: tuple[float, ...], *, bares: tuple[int, ...] = (7, 8, 9, 10),
                cover: dict[int, tuple[float, ...]] | None = None) -> gf.ProcessingResult:
    """The synthetic processing result at the given flow times (same primaries per time: values at a shared
    flow time are identical functions of identically distributed primaries); cover gives a bare coupling
    fewer times."""
    evidence = gf.BartlettLongRunCovariance(maximum_lag=0).estimate(np.arange(40.).reshape(20, 2)).evidence
    ensembles = []
    every = times
    for bare in bares:
        times = (cover or {}).get(bare, every)
        for length in (16, 24, 32):
            volume = f"l{length}l{length}l{length}t{2*length}"
            for mass in (.001, .0025, .005):
                a, b, c = gv.gvar([0., 0., 0.], [.01, .002, .0003])
                channels = []
                for observable, offset in (("p", 0.), ("c", .1)):
                    extra = gv.gvar(0., .001)
                    g2 = 12/bare
                    values = tuple(g2 + offset + .2*t + .01*t**3 + (.3 + .02*t*t)*g2**2*(16/length)**4 + (8 + t*t)*mass
                                   + a + b*t + c*t*t + extra for t in times)
                    correction = gf.FiniteVolumeNormalization().estimate(
                        gf.CorrectionRequest(times, volume, "wilson", "s", observable)).evidence
                    beta = tuple(gv.gvar(1e9, 0.) for _ in times)
                    channels.append(gf.ProcessedChannel("wilson", observable, times, values, beta, evidence, correction))
                ensembles.append(gf.ProcessedEnsemble(gf.EnsembleKey(str(bare), volume, str(mass)), tuple(channels)))
    return gf.ProcessingResult(tuple(ensembles), ())


def run(source, pooling):
    coupling = gf.RunningCoupling(nf=4)
    coupling._processing_result = source
    coupling.extrapolate_chiral()
    return coupling.extrapolate_infinite_volume(gf.InfiniteVolumeExtrapolation(pooling=pooling))


def flat(result):
    return [v for t in result.trajectories for c in t.channels for v in (*c.coupling, *c.beta)]


def test_posterior_limits():
    rng = np.random.default_rng(1)
    g = np.linspace(1, 3, 9); v = rng.uniform(.5, 2, 9); X = np.stack([g**2, g**3], 1)
    s = X @ [1., -.2] + rng.normal(0, np.sqrt(v))
    wide = _posterior(s, v, X, 1e6, 64)  # tau effectively unbounded: no pooling
    assert np.allclose(wide.M, np.eye(9), atol=1e-6) and np.allclose(wide.R, 0, atol=1e-3)
    tight = _posterior(s, v, X, 1e-8, 64)  # tau ~ 0: projection onto the trend
    H = X @ np.linalg.solve(X.T @ (X/v[:, None]), (X/v[:, None]).T)
    assert np.allclose(tight.M, H, atol=1e-6)


def test_unpooled_reexpression_is_exact(source):
    baseline = run(source, None)
    compact = run(source, gf.FiniteVolumePooling(minimum_couplings=99))
    assert compact.pooling is not None and not compact.pooling.layouts and compact.pooling.lineage
    a, b = flat(baseline), flat(compact)
    assert np.allclose(gv.mean(a), gv.mean(b), rtol=1e-12, atol=0)
    ca, cb = gv.evalcov(a), gv.evalcov(b)
    scale = np.sqrt(np.outer(np.diag(ca), np.diag(ca)))
    assert np.max(np.abs(ca - cb)/scale) < 1e-12   # exact re-expression: round-off only


def test_pooled_values_match_numpy_route_and_partition(source):
    result = run(source, gf.FiniteVolumePooling())
    pooling = result.pooling
    assert {(l.flow, l.observable) for l in pooling.layouts} == {("wilson", "p"), ("wilson", "c")}
    assert all(len(l.couplings) == 4 and l.trend_powers == (2, 3) for l in pooling.layouts)
    layout = pooling.layouts[0]; time = layout.times[len(layout.times)//2]
    channels = [next(c for c in t.channels if (c.flow, c.observable) == (layout.flow, layout.observable))
                for t in result.trajectories]
    fits = [next(f.fit for f in c.fits if f.flow_time == time) for c in channels]
    g = np.array([gv.mean(f.coefficients[0]) for f in fits]); s = np.array([gv.mean(f.coefficients[1]) for f in fits])
    C = np.array([gv.evalcov(list(f.coefficients)) for f in fits])
    post = pooling.configuration.posterior(g, s, C[:, 1, 1])
    means, covs = post.conditioned(g, s, C)
    stage = [c.coupling[c.flow_times.index(time)] for c in channels]
    assert np.allclose(gv.mean(stage), means[:, 0], rtol=1e-12)
    assert np.allclose(gv.sdev(stage), np.sqrt(covs[:, 0, 0]), rtol=1e-8)
    assert np.all(np.sqrt(covs[:, 0, 0]) < np.array([gv.sdev(f.coefficients[0]) for f in fits]) + 1e-15)
    # The error graph's per-ensemble pieces plus the pooling prior reproduce the pooled covariance exactly.
    values = flat(result)[::7]
    identities, pieces = _ensemble_pieces(result.source.source, values, _pooling(result))
    assert any(i.key == 'infinite-volume/pooling' for i in identities)
    total = np.zeros((len(values), len(values)))
    for rows, block in pieces:
        total[np.ix_(rows, rows)] += block
    full = gv.evalcov(values)
    scale = np.sqrt(np.outer(np.diag(full), np.diag(full)))
    assert np.max(np.abs(total - full)/scale) < 1e-9


def test_configuration_validation():
    with pytest.raises(gf.ConfigurationError):
        gf.FiniteVolumePooling(trend_powers=())
    with pytest.raises(gf.ConfigurationError):
        gf.FiniteVolumePooling(minimum_couplings=2)
    with pytest.raises(gf.ConfigurationError):
        gf.InfiniteVolumeExtrapolation(pooling="yes")


def test_figures_use_the_numpy_route_and_render(source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from betafn._analysis_engine.plotting.fv_pooling import _pooled, _PoolingPlot

    result = run(source, gf.FiniteVolumePooling())
    plot = gf.FiniteVolumePoolingSlopes(source=result)
    layout = plot.layouts(result)[0]
    times = layout.channels[0].flow_times[3:5]
    pooled = _pooled(plot.configuration(result), layout, times)
    n = len(layout.bares)
    C1 = np.block([[pooled.block("g", "g", i, j) for j in range(n)] for i in range(n)])
    stage = [c.coupling[c.flow_times.index(t)] for c in layout.channels for t in times]
    assert np.allclose(gv.mean(stage), pooled.g.ravel(), rtol=1e-12)
    full = gv.evalcov(stage)
    scale = np.sqrt(np.outer(np.diag(full), np.diag(full)))
    assert np.max(np.abs(C1 - full)/scale) < 1e-9
    coupling = gf.RunningCoupling(nf=4)
    coupling._processing_result = source
    style = gf.PlotStyle(usetex=False)
    time = layout.channels[0].flow_times[8]
    for figure in (gf.FiniteVolumePoolingSlopes(source=result, time=time),
                   gf.FiniteVolumePoolingExtrapolations(source=result, time=time),
                   gf.FiniteVolumePoolingBeta(source=result, times=(4., 8.), points=5)):
        rendered = figure.render(coupling, style=style, legend=True)
        assert rendered.figures
        for item in rendered.figures.values():
            plt.close(item)


def test_pooling_the_points_equals_pooling_the_fits():
    """Same model, same abscissa: each coupling's (g, s) fit is sufficient for its volume points."""
    from betafn._analysis_engine.stages.fv_pooling import _gls, _pool_points
    rng = np.random.default_rng(3)
    n, u = 9, (np.array([48., 40., 32.])**-4)/32.**-4
    C = []
    for _ in range(n):
        a = rng.normal(size=(3, 3))*.02
        C.append(a @ a.T + np.diag(rng.uniform(.01, .03, 3)**2))
    g2 = np.linspace(2, 12, n)
    y = [g2[b] + (.05*g2[b]**2 + .002*g2[b]**3 + rng.normal(0, .05))*u + rng.multivariate_normal(np.zeros(3), C[b])
         for b in range(n)]
    config = gf.FiniteVolumePooling()
    own = [_gls(y[b], C[b], u) for b in range(n)]
    theta = np.array([t for t, _, _, _ in own]); cov = np.array([c for _, c, _, _ in own])
    X = config.design(theta[:, 0])
    scale = config.prior_scale*np.sqrt(np.median(cov[:, 1, 1]))
    points = _pool_points(y, C, [u]*n, X, scale, config.quadrature)
    fits = _posterior(theta[:, 1], cov[:, 1, 1], X, scale, config.quadrature)
    G = np.zeros((2*n, 3*n))
    for b, (_, _, Gb, _) in enumerate(own):
        G[b, 3*b:3*b + 3], G[n + b, 3*b:3*b + 3] = Gb[0], Gb[1]
    k = cov[:, 0, 1]/cov[:, 1, 1]
    assert np.allclose(points.slope_map, fits.M @ G[n:], atol=1e-10)
    assert np.allclose(points.intercept_map, G[:n] + k[:, None]*((fits.M - np.eye(n)) @ G[n:]), atol=1e-10)
    assert np.allclose(points.R, fits.R, atol=1e-9*np.max(np.abs(fits.R)))
    assert np.allclose(points.loading, k) and np.isclose(points.tau, fits.tau, rtol=1e-10)
    # chi² of all points, fully pooled = each coupling's own volume chi² + the pure-trend chi² (dof n - k)
    from scipy.stats import chi2
    trend = points.total_chi2 - sum(c for _, _, _, c in own)
    assert np.isclose(chi2.sf(trend, n - X.shape[1]), fits.q_value, rtol=1e-9)


def test_layout_records_the_point_chi2_decomposition(source):
    result = run(source, gf.FiniteVolumePooling())
    for layout in result.pooling.layouts:
        assert layout.within_dof == 1 and layout.total_dof == 3*4 - 4 - 2
        channels = [next(c for c in t.channels if (c.flow, c.observable) == (layout.flow, layout.observable))
                    for t in result.trajectories]
        for j, time in enumerate(layout.times[::5]):
            i = layout.times.index(time)
            own = [next(f.fit.chi2 for f in c.fits if f.flow_time == time) for c in channels]
            assert np.allclose(layout.within_chi2[i], own, rtol=1e-6)
            assert layout.total_chi2[i] >= sum(own) - 1e-9


def test_volume_extrapolation_figures_show_pooled_and_unpooled_fits(source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    result = run(source, gf.FiniteVolumePooling())
    coupling = gf.RunningCoupling(nf=4)
    coupling._processing_result = source
    style = gf.PlotStyle(usetex=False)
    figures = gf.InfiniteVolumeCouplingVsInverseVolume(source=result, flow_times=(5.,)).render(coupling, style=style, legend=True)
    trajectory = result.trajectories[0]
    figure = figures.figures[f"beta-{trajectory.key.coupling}-infinite-volume"]
    axis = figure.axes[0]
    pooled = [line for line in axis.lines if str(line.get_gid()).startswith("pooled-")]
    own = [line for line in axis.lines if str(line.get_gid()).startswith("fit-")]
    assert len(pooled) == len(own) == len(trajectory.channels)
    for channel in trajectory.channels:
        line = next(l for l in pooled if l.get_gid() == f"pooled-{channel.flow}-{channel.observable}-t5")
        # the pooled line's intercept is the stage's pooled value
        assert np.isclose(line.get_ydata()[0], gv.mean(channel.coupling[channel.flow_times.index(5.)]), rtol=1e-10)
    unpooled = gf.InfiniteVolumeCouplingVsInverseVolume(source=result, flow_times=(5.,), pooling="unpooled").render(
        coupling, style=style, legend=False).figures[f"beta-{trajectory.key.coupling}-infinite-volume"]
    assert not [l for l in unpooled.axes[0].lines if str(l.get_gid()).startswith("pooled-")]
    beta = gf.InfiniteVolumeBetaVsInverseVolume(source=result, flow_times=(5.,)).render(coupling, style=style, legend=True)
    axis = beta.figures[f"beta-{trajectory.key.coupling}-infinite-volume"].axes[0]
    for channel in trajectory.channels:
        line = next(l for l in axis.lines if l.get_gid() == f"pooled-{channel.flow}-{channel.observable}-t5")
        point = next(p for p in channel.derivative.points if p.flow_time == 5.)
        assert np.isclose(line.get_ydata()[0], gv.mean(point.value), rtol=1e-8)
    plt.close("all")


def test_processed_plots_show_pooled_unpooled_or_both(source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from betafn._analysis_engine.plotting._selection import _select_series
    result = run(source, gf.FiniteVolumePooling())
    assert result.configuration.display == "both"
    channel = result.trajectories[0].channels[0]
    for mode, variants in (("both", {"pooled", "unpooled"}), ("pooled", {"pooled"}), ("unpooled", {"unpooled"})):
        series = _select_series(result, gf.BetaVsCoupling(source=result, pooling=mode))
        assert {s.variant for s in series} == variants
    own = next(s for s in _select_series(result, gf.BetaVsCoupling(source=result, pooling="unpooled"))
               if (s.key, s.flow, s.observable) == (result.trajectories[0].key, channel.flow, channel.observable))
    intercepts = {item.flow_time: gv.mean(item.fit.coefficients[0]) for item in channel.fits}
    assert np.allclose(gv.mean(own.x), [intercepts[t] for t in own.times], rtol=1e-12)
    pooled = next(s for s in _select_series(result, gf.BetaVsCoupling(source=result, pooling="pooled"))
                  if (s.key, s.flow, s.observable) == (result.trajectories[0].key, channel.flow, channel.observable))
    assert np.allclose(gv.mean(pooled.y), [gv.mean(channel.beta[channel.beta_flow_times.index(t)]) for t in pooled.times])
    # the configuration's display is the default; a plot overrides it
    quiet = replace(result, configuration=replace(result.configuration, display="pooled"))
    assert {s.variant for s in _select_series(quiet, gf.BetaVsCoupling(source=quiet))} == {"pooled"}
    coupling = gf.RunningCoupling(nf=4)
    coupling._processing_result = source
    figure = gf.BetaVsCoupling(source=result).render(coupling, style=gf.PlotStyle(usetex=False), legend=True)
    assert any(str(line.get_gid()).startswith("unpooled-") for line in figure.axes[0].lines)
    with pytest.raises(gf.PlottingError):
        gf.BetaVsCoupling(pooling="sometimes")
    with pytest.raises(gf.ConfigurationError):
        gf.InfiniteVolumeExtrapolation(display="sometimes")
    plt.close("all")


def test_stage_stores_unpooled_intercepts_on_the_compact_lineage(source):
    from betafn._analysis_engine.strong_coupling.graph import _sparse
    result = run(source, gf.FiniteVolumePooling())
    for trajectory in result.trajectories:
        for channel in trajectory.channels:
            assert len(channel.unpooled_coupling) == len(channel.flow_times)
            own = [item.fit.coefficients[0] for item in channel.fits[::4]]
            stored = list(channel.unpooled_coupling[::4])
            assert np.allclose(gv.mean(stored), gv.mean(own), rtol=1e-12)
            assert np.allclose(gv.evalcov(stored), gv.evalcov(own), rtol=1e-8, atol=1e-14*np.max(gv.var(own)))
            # compact: no more primaries than the coupling's own re-expressed basis
            basis = {i for _, primaries in result.pooling.lineage for p in primaries for i in _sparse(p)[0]}
            assert set(_sparse(stored[0])[0]) <= basis
    unpooled = run(source, None)
    assert all(not c.unpooled_coupling for t in unpooled.trajectories for c in t.channels)


# --- exact, deterministic low-rank re-expression (fv_pooling._factor) ---------------------------------------------

def _scaled_error(A, B):
    """max |A - B| in units of sqrt(diag A diag A^T): relative error per covariance element."""
    d = np.sqrt(np.clip(np.diag(A), 1e-300, None))
    return float(np.max(np.abs(A - B)/np.outer(d, d)))


@pytest.mark.parametrize("rows,cols,rank", [(60, 20, 20), (20, 60, 20), (80, 40, 7), (200, 150, 150)])
@pytest.mark.parametrize("singular_c", [False, True])
def test_factor_is_exact_and_deterministic(rows, cols, rank, singular_c):
    from betafn._analysis_engine.stages.fv_pooling import _factor
    rng = np.random.default_rng(rows*1000 + cols + rank)
    J = rng.normal(size=(rows, rank)) @ rng.normal(size=(rank, cols))          # rank-deficient for rank < cols
    G = rng.normal(size=(cols, cols - 5 if singular_c else cols))
    C = G @ G.T                                                                 # singular C exercises the eigh path
    exact = J @ C @ J.T
    F = _factor(J, C)
    # Round-off budget: a few hundred eps times the condition of the scaled rows; 1e-12 is far below the 1e-7 per-row
    # standard deviation of the replaced randomized range finder and far above double-precision round-off here.
    assert _scaled_error(exact, F @ F.T) < 1e-12
    assert F.shape[1] <= min(rows, rank, C.shape[0])
    assert np.array_equal(F, _factor(J, C))                                     # deterministic: no random stream


def test_factor_rows_do_not_depend_on_other_rows():
    from betafn._analysis_engine.stages.fv_pooling import _factor
    rng = np.random.default_rng(7)
    J = rng.normal(size=(90, 30)); G = rng.normal(size=(30, 30)); C = G @ G.T
    sub = np.r_[0:40, 55:60]
    F_all, F_sub = _factor(J, C), _factor(J[sub], C)
    assert _scaled_error((F_all @ F_all.T)[np.ix_(sub, sub)], F_sub @ F_sub.T) < 1e-12


def test_pooled_values_do_not_depend_on_the_processed_flow_times():
    """Processing more flow times must not change the pooled values at the shared ones (beyond round-off).

    The finite-volume pooling and its tau posterior act per flow time, and the lineage re-expression is exact, so
    pooled g^2 at a shared time, and beta wherever its 5-point stencil lies inside both grids, must agree in mean
    and in full covariance.

    Tolerances: means 1e-10 relative and covariances 1e-9 per scaled element, against measured 1e-11 and 1.3e-10:
    double-precision round-off amplified by the per-time posterior inverses and by the derivative's 1/dt. The
    construction this replaces (square root of a cancelling difference) fails the covariance bound at 1.8e-8."""
    full = tuple(np.linspace(2., 10., 17))
    short = full[:13]                                                             # 2.0 .. 8.0
    pooling = gf.FiniteVolumePooling()
    a, b = run(make_source(full), pooling), run(make_source(short), pooling)
    def values(result, kind):
        out = {}
        for t in result.trajectories:
            for c in t.channels:
                times, vals = (c.flow_times, c.coupling) if kind == 'g2' else (c.beta_flow_times, c.beta)
                for time, v in zip(times, vals):
                    out[(str(t.key.coupling), c.observable, round(time, 9))] = v
        return out
    interior = set(round(t, 9) for t in short[2:-2])                               # 5-point stencil inside both grids
    for kind in ('g2', 'beta'):
        va, vb = values(a, kind), values(b, kind)
        keys = sorted(k for k in vb if k in va and (kind == 'g2' or k[2] in interior))
        assert len(keys) > 50
        xa, xb = [va[k] for k in keys], [vb[k] for k in keys]
        assert np.allclose(gv.mean(xa), gv.mean(xb), rtol=1e-10, atol=0)
        assert _scaled_error(gv.evalcov(xa), gv.evalcov(xb)) < 1e-9


@pytest.mark.parametrize("separation,bound", [(1e-6, 1e-8), (1e-9, 1e-5)])
def test_factor_preserves_near_cancelling_row_combinations(separation, bound):
    """The flow derivative turns pooled g^2 rows into near-cancelling differences, so the factor must keep the small
    singular directions that distinguish neighbouring rows. Rows J0 and J0 + separation*K: the covariance of the
    scaled difference must be K C K^T. Exact factorization reaches the round-off limit eps/separation (measured
    8e-10 and 7e-7); the replaced randomized range finder, whose 1e-7 tolerance may drop those directions, gives
    9e-8 and 8e-5 and fails both bounds."""
    from betafn._analysis_engine.stages.fv_pooling import _factor
    rng = np.random.default_rng(3)
    J0, K, G = rng.normal(size=(40, 30)), rng.normal(size=(40, 30)), rng.normal(size=(30, 30))
    C = G @ G.T
    F = _factor(np.r_[J0, J0 + separation*K], C)
    D = (F[40:] - F[:40])/separation
    assert _scaled_error(K @ C @ K.T, D @ D.T) < bound


def test_factor_meets_its_row_tolerance_at_low_rank():
    """The documented guarantee and the cost bound together (AGENTS.md "Cost of correlated values"): a numerically
    low-rank contribution (rank 30 plus a spectrum tail far below the tolerance) is factorized at about its rank,
    not at full numerical rank, and every row, and every listed neighbour difference, keeps its dropped standard
    deviation within tolerance x its own norm, so every covariance element is exact to tolerance^2."""
    from betafn._analysis_engine.stages.fv_pooling import _factor, _TOLERANCE
    rng = np.random.default_rng(11)
    rows, cols = 300, 200
    smooth = np.cumsum(rng.normal(size=(rows, 30)), axis=0)                    # rows vary smoothly, like flow times
    J = smooth @ rng.normal(size=(30, cols)) + 1e-9*rng.normal(size=(rows, cols))
    C = np.eye(cols)
    pairs = np.c_[np.arange(rows - 1), np.arange(1, rows)]
    F = _factor(J, C, pairs)
    assert 30 <= F.shape[1] <= 40                                               # ~ the rank, not the full 200
    assert F.flags.owndata  # Retaining F must not pin the untruncated SVD matrix.
    A = J
    for M, combo in ((A, F), (A[1:] - A[:-1], F[1:] - F[:-1])):
        exact = M @ M.T
        approx = combo @ combo.T
        assert _scaled_error(exact, approx) <= 2*_TOLERANCE**2


def test_tolerance_bounds_covariances_between_differently_truncated_row_sets():
    """Two factorizations of overlapping row sets (as with a wider flow-time window) agree on the shared rows to
    within 2 tolerance^2: each is within tolerance^2 of the exact covariance."""
    from betafn._analysis_engine.stages.fv_pooling import _factor, _TOLERANCE
    rng = np.random.default_rng(12)
    J = np.cumsum(rng.normal(size=(400, 40)), axis=0) @ rng.normal(size=(40, 120))
    C = np.diag(rng.uniform(.5, 2, 120))
    a = _factor(J, C, np.c_[np.arange(399), np.arange(1, 400)])
    b = _factor(J[:250], C, np.c_[np.arange(249), np.arange(1, 250)])
    assert _scaled_error((a @ a.T)[:250, :250], b @ b.T) <= 2*_TOLERANCE**2


def test_pooling_each_time_over_the_couplings_that_reach_it():
    """common_times=False. A time every coupling reaches is pooled exactly as with common times; a time only some
    couplings reach is pooled exactly as a layout of those couplings alone; a time reached by fewer than
    minimum_couplings couplings is omitted and recorded. With common times the partial times are omitted.

    Tolerances as in test_pooled_values_do_not_depend_on_the_processed_flow_times (round-off of the per-time
    posterior inverses and of the exact lineage re-expression)."""
    full = tuple(np.linspace(2., 10., 17))
    short = full[:13]                                                             # 2.0 .. 8.0
    partial = make_source(full, cover={10: short})
    each = run(partial, gf.FiniteVolumePooling(common_times=False))
    common = run(partial, gf.FiniteVolumePooling())
    alone = run(make_source(full, bares=(7, 8, 9)), gf.FiniteVolumePooling())

    def values(result):
        return {(str(t.key.coupling), c.observable, round(time, 9)): v
                for t in result.trajectories for c in t.channels for time, v in zip(c.flow_times, c.coupling)}

    def same(a, b, keys):
        assert len(keys) > 20
        xa, xb = [a[k] for k in keys], [b[k] for k in keys]
        assert np.allclose(gv.mean(xa), gv.mean(xb), rtol=1e-10, atol=0)
        assert _scaled_error(gv.evalcov(xa), gv.evalcov(xb)) < 1e-9

    va, vc, vs = values(each), values(common), values(alone)
    reached = {round(t, 9) for t in short}
    same(va, vc, sorted(k for k in va if k[2] in reached))
    late = sorted(k for k in va if k[2] not in reached)
    assert {k[0] for k in late} == {"7", "8", "9"} and not any(k in vc for k in late)
    same(va, vs, late)
    assert len(each.pooling.layouts) == 4 and len(common.pooling.layouts) == 2
    assert {layout.couplings for layout in each.pooling.layouts} == {("7", "8", "9", "10"), ("7", "8", "9")}

    # The flow derivative stays inside one pooled block: equal to the common-times derivative where its stencil
    # lies in 2.0 .. 8.0, and no derivative whose stencil would reach across the change of couplings at 8.0 -> 8.5.
    def betas(result):
        return {(str(t.key.coupling), c.observable, round(time, 9)): v
                for t in result.trajectories for c in t.channels for time, v in zip(c.beta_flow_times, c.beta)}
    ba, bc = betas(each), betas(common)
    same(ba, bc, sorted(k for k in bc if k[2] <= 7.0))
    for trajectory in each.trajectories:
        if str(trajectory.key.coupling) == "10":
            continue
        for channel in trajectory.channels:
            reasons = dict(channel.derivative.exclusions)
            assert {7.5, 8.0, 8.5, 9.0} <= set(reasons) and not {7.5, 8.0, 8.5, 9.0} & set(channel.beta_flow_times)
            assert reasons[8.0] == reasons[8.5] == "derivative stencil would cross a change of pooled bare couplings"

    strict = run(partial, gf.FiniteVolumePooling(common_times=False, minimum_couplings=4))
    assert len(strict.pooling.layouts) == 2
    assert all(k[2] in reached for k in values(strict))
    assert any("fewer than 4 bare couplings" in item.reason for item in strict.exclusions)
    assert all("reached by fewer than minimum_couplings=4" in reason for *_, reason in strict.pooling.unpooled)
