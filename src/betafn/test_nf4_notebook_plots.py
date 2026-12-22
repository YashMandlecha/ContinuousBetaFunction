"""Read-only plot regression checks with tiny synthetic Nf=4 stage stores."""
from types import SimpleNamespace

import gvar as gv
import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex

from betafn import BetaFunction
from betafn.fitting.containers import FitInput, FitModel, StageStore
from betafn import nf4_notebook_plots as plots


def test_references_have_correct_sign_normalization_and_preserve_limits():
    bf = BetaFunction(nf=4)
    fig, (ax, ratio_ax) = plt.subplots(1, 2)
    for a in (ax, ratio_ax):
        a.set(xlim=(0, 16), ylim=(-.08, .01))
    plots.overlay_perturbative(ax, bf.perturbative_beta_function)
    plots.overlay_perturbative(ratio_ax, bf.perturbative_beta_function, ratio=True)
    assert len(ax.lines) == 4
    for loops, line, ratio_line in zip((1, 2, 3, 4), ax.lines, ratio_ax.lines):
        x = line.get_xdata()
        pt = bf.perturbative_beta_function
        expected = -sum(b*x**(k+2)/pt.nrm**(k+1) for k, b in enumerate(pt.series(loops)))
        np.testing.assert_allclose(line.get_ydata(), expected)
        np.testing.assert_allclose(line.get_ydata()[1:]/x[1:]**2, ratio_line.get_ydata()[1:])
        assert np.isfinite(ratio_line.get_ydata()[0])
    assert ax.get_ylim() == (-.08, .01)
    plt.close(fig)


def test_decorate_is_idempotent_keeps_blinding_and_skips_a2_over_t():
    bf = BetaFunction(nf=4)
    fig, axes = plt.subplots(1, 3)
    axes[0].set(xlabel=r'$g_{\rm GF}^2$', ylabel=r'$\beta_{\rm GF}/g_{\rm GF}^4$')
    axes[1].set(xlabel=r'$a^2/t$', ylabel=r'$\beta_{\rm GF}$')
    axes[2].set_xlabel(r'$g_{\rm GF}^2$')  # A shared-ylabel panel also needs all references.
    axes[0].plot([1, 2], [-.05, -.052], color=plots.OP_COLORS['p'], label='Wilson')
    fig.text(.4, .5, 'blinded')
    fig.text(.99, .01, 'old analysis footer', ha='right')
    for _ in range(2):
        plots.decorate(fig, bf.perturbative_beta_function, details='Fit13; single fit per flow time', window=(3, 5))
    assert sum(t.get_text() == 'Preliminary' for t in fig.texts) == 1
    assert any(t.get_text() == 'blinded' for t in fig.texts)
    # 1-, 2-, 3-loop and the preliminary 4-loop GF reference (idempotent).
    assert len([l for l in axes[0].lines if l.get_gid()]) == 4
    assert not axes[1].lines
    assert len(axes[2].lines) == 4
    assert not any(t.get_text() == 'old analysis footer' for t in fig.texts)
    detail = next(t for t in axes[0].texts if t.get_gid() == 'nf4-details')
    legend_top = axes[0].get_legend().get_window_extent(
        fig.canvas.get_renderer()).transformed(axes[0].transAxes.inverted()).y1
    assert detail.get_position()[1] > legend_top
    assert detail.get_bbox_patch() is None
    plt.close(fig)


def test_beta_plot_marks_t0_only_in_legend():
    bf = BetaFunction(nf=4)
    fig, ax = plt.subplots()
    ax.plot([0., 16.], [0., -.1], label='Wilson')
    ax.set(xlabel=r'$g_{\mathrm{GF}}^2$', ylabel=r'$\beta_{\mathrm{GF}}$', xlim=(0.,16.))
    plots.decorate(fig, bf.perturbative_beta_function, details='compactified')
    lines = [line for line in ax.lines if line.get_gid() == 'nf4-t0']
    assert len(lines) == 1
    np.testing.assert_allclose(lines[0].get_xdata(), [8*np.pi**2/5]*2)
    assert r'$g_{\mathrm{GF}}^2(t_0)$' in ax.get_legend_handles_labels()[1]
    assert ax.get_xlim() == (0., 16.)
    plt.close(fig)


def test_toolkit_plot_limits_apply_to_selected_figure():
    bf = BetaFunction(nf=4)
    fig, ax = plt.subplots()
    ax.set(xlabel=r'$a^2/t$', ylabel=r'$\beta_{\mathrm{GF}}$')
    limits = {'figures': {'compactified_continuum_a2_over_t_beta':
                          {'xlim': (0., .3), 'ylim': (-.2, 0.)}}}
    plots.decorate(fig, bf.perturbative_beta_function, details='joint fit',
                   figure_name='compactified_continuum_a2_over_t_beta', limits=limits)
    assert ax.get_xlim() == (0., .3)
    assert ax.get_ylim() == (-.2, 0.)
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.set(xlabel=r'$g_{\mathrm{GF}}^2$', ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$')
    limits = {'beta_over_g4_vs_g2': {'xlim': (0., 6.), 'ylim': (-.055, -.052)},
              'figures': {'compactified_continuum_beta_over_g4': {'xlim': None, 'ylim': None}}}
    plots.decorate(fig, bf.perturbative_beta_function, details='joint fit',
                   figure_name='compactified_continuum_beta_over_g4', limits=limits)
    assert ax.get_xlim() == (0., 6.)
    assert ax.get_ylim() == (-.055, -.052)
    plt.close(fig)


def test_chiral_plot_has_two_times_four_couplings_with_volumes_overlaid(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    notebook = json.loads(Path('nf4_notebook.ipynb').read_text())
    helper = next(c for c in notebook['cells'] if c.get('id') == 'chiral-combined-operator-helper')
    couplings = ('7p00', '7p125', '7p25', '7p50')
    volumes = ('l20l20l20t40', 'l24l24l24t48', 'l32l32l32t64')
    flow = 'wilson'
    masses = np.array([.001, .0025, .005])
    records = {}
    all_fits = {}
    def evaluate(mass, params):
        return params['intercept'] + params['slope']*mass
    for coupling in couplings:
        all_fits[coupling] = {}
        for volume in volumes:
            fits = {quantity: {flow: {op: {} for op in ('p','c','s')}}
                    for quantity in ('g2','beta')}
            all_fits[coupling][volume] = fits
            for quantity in ('g2','beta'):
                for j, op in enumerate(('p','c','s')):
                    for time in ('3', '5'):
                        key = (coupling, volume, quantity, flow, op, time)
                        baseline = (5. + .1*j if quantity == 'g2' else -.1-.01*j)
                        params = {'intercept': gv.gvar(baseline,.01), 'slope': gv.gvar(.5,.03)}
                        fits[quantity][flow][op][time] = params
                        records[('inputs',key)] = FitInput(masses,
                            np.asarray([evaluate(m,params) for m in masses],object))
                        records[('fits',key)] = params
                        records[('quality',key)] = {'p-value': .5}
    bf = SimpleNamespace(ch_fits=all_fits,
        chiral=SimpleNamespace(fetch=lambda kind,key: records[(kind,key)],
                               model=SimpleNamespace(evaluate=evaluate)))
    figures = []
    monkeypatch.setattr(plt,'show',lambda: figures.append(plt.gcf()))
    context = dict(bf=bf, np=np, gv=gv, plt=plt, OP_COLORS=plots.OP_COLORS,
        OP_LABELS=plots.OP_LABELS, OBSERVABLES=('p','c','s'), FLOW=flow,
        STRONG_COUPLINGS=couplings, STRONG_VOLUMES=volumes,
        OUTPUT_ROOT=tmp_path, ANALYSIS_ID='synthetic', CHIRAL_FIT_WINDOW=(3.,5.),
        beta_value=lambda value:float(value.replace('p','.')), _nf4_prepare_figure=lambda fig,**kw: plots.decorate(
            fig, BetaFunction(nf=4).perturbative_beta_function,
            details='joint flow-time fit; time spacing=0.1', **kw))
    exec(''.join(helper['source']),context)
    context['plot_chiral_extrapolations']('g2',dict(xlim=(0.,.006),ylim=None))
    assert len(figures) == 1 and len(figures[0].axes) == 8
    line_colors = {line.get_color() for line in figures[0].axes[0].lines}
    assert set(plots.OP_COLORS.values()).issubset(line_colors)
    assert figures[0].axes[0].get_xlim() == (0.,.006)
    assert any('p-value (%)' in text.get_text() for text in figures[0].axes[0].texts)
    assert (tmp_path/'chiral_extrapolation_g2_synthetic.pdf').exists()


def interpolation_fixture():
    bf = BetaFunction(nf=4)
    bf.interpolation = StageStore('interpolation', model=FitModel(
        lambda x, p: -np.asarray(x)**2*(p['a'][0]+p['b'][0]*np.asarray(x)), None, {}))
    bf._assign_stage_aliases()
    x = gv.gvar(np.linspace(1., 17., 9), np.full(9, .01))
    for op in ('p', 'c', 's'):
        for t in np.linspace(3., 5., 15):
            params = {'a': [gv.gvar(.053+.001/t, .0002)], 'b': [gv.gvar(.001+.0001/t, .00001)]}
            y = bf.interpolation.model.evaluate(gv.mean(x), params)+gv.gvar(np.zeros(9), np.full(9, .001))
            bf.interpolation.record_fit(('wilson', op, f'{t:.10g}'), params,
                {'chi2': 2., 'dof': 7, 'p-value': .8}, FitInput(x, y), (1., 17.))
    return bf


def test_every_time_and_operator_is_plotted_without_mutating_fit_covariance(tmp_path, monkeypatch):
    bf = interpolation_fixture()
    inputs = [v for op in bf.ntrp_fits['wilson'].values() for p in op.values() for vv in p.values() for v in vv]
    means, covariance = gv.mean(inputs), gv.evalcov(inputs)
    figures = []
    monkeypatch.setattr(plt, 'show', lambda: figures.append(plt.gcf()))
    quality, coefficients, residuals = plots.single_interpolation_outputs(
        bf, tmp_path, flow='wilson', operators=('p','c','s'), windows=((3.,5.),), details='synthetic single fit')
    assert len(quality) == 45 and len(coefficients) == 90 and len(residuals) == 405
    interpolation_figures = [f for f in figures if any(isinstance(c, LineCollection) and len(c.get_segments()) == 15 for a in f.axes for c in a.collections)]
    assert len(interpolation_figures) == 2
    for fig in interpolation_figures:
        curves = [c for c in fig.axes[0].collections if isinstance(c, LineCollection) and len(c.get_segments()) == 15]
        assert {to_hex(c.get_colors()[0]) for c in curves} == set(plots.OP_COLORS.values())
        assert sum(l.get_gid() in ('nf4-pt-1','nf4-pt-2','nf4-pt-3') for l in fig.axes[0].lines) == 3
    np.testing.assert_array_equal(gv.mean(inputs), means)
    np.testing.assert_array_equal(gv.evalcov(inputs), covariance)
    assert (tmp_path/'t_3_5/single_interpolation_beta_with_data.pdf').is_file()


def continuum_fixture():
    bf = BetaFunction(nf=4)
    bf.continuum = StageStore('continuum', model=FitModel(lambda x,p:p['beta'][0]+p['slope'][0]*x, None, {}))
    bf._assign_stage_aliases()
    times = (3., 3.5, 4., 4.5, 5.)
    z = 1/np.asarray(times)
    for j, op in enumerate(('p','c','s')):
        bf.g2s.setdefault('wilson', {})[op] = [1.,5.,10.]
        bf.betas.setdefault('wilson', {})[op] = []
        bf.cnt_fits.setdefault('wilson', {})[op] = []
        bf.continuum.quality.setdefault('wilson', {})[op] = []
        for g2 in bf.g2s['wilson'][op]:
            values=gv.gvar([-.05*g2**2, .01*g2], [[.0004,.0001],[.0001,.0009]])
            params=gv.BufferDict(beta=[values[0]],slope=[values[1]])
            y=values[0]+values[1]*z+gv.gvar(np.zeros(len(z)),np.full(len(z),.001))
            bf.cnt_fits['wilson'][op].append(params)
            bf.betas['wilson'][op].append(params['beta'][0])
            bf.continuum.quality['wilson'][op].append(dict(chi2=2.,dof=3,**{'p-value':.5},
                generalized_reduced_chi2=.8,generalized_p_value=.7,generalized_expectation=2.5))
            bf.continuum.store('inputs',('wilson',op,str(g2)),FitInput(z,y,[str(t) for t in times]))
    return bf


def test_native_continuum_panels_use_stored_coordinates_and_parameter_covariance(tmp_path, monkeypatch):
    bf=continuum_fixture();panels, rows=plots.native_continuum_snapshot(bf,'wilson',('p','c','s'))
    averages={op:SimpleNamespace(prediction=np.array(bf.betas['wilson'][op],object)) for op in panels}
    grids={op:{'g2':np.asarray(bf.g2s['wilson'][op])} for op in panels}
    result=SimpleNamespace(panels=panels,quality_rows=rows,averages=averages,model_variance_by_choice=grids)
    input_cov=gv.evalcov(panels['p'].point_data[0])
    parameter_cov=gv.evalcov(panels['p'].parameters[0].buf)
    for op,panel in panels.items():
        z,data=plots._panel_points(panel,0)
        np.testing.assert_array_equal(z,1/np.array((3.,3.5,4.,4.5,5.)))
        y=plots._panel_prediction(panel,0,np.array([0.,.2]))
        np.testing.assert_allclose(gv.mean(y),-.05+gv.mean(panel.parameters[0]['slope'][0])*np.array([0.,.2]))
    monkeypatch.setattr(plt,'show',lambda:None)
    plots.continuum_outputs({((3.,5.),'correlated'):result},tmp_path,bf,details='synthetic single fit',target_g2=(1.,5.,10.))
    for stem in ('single_continuum_a2_over_t_beta','single_continuum_a2_over_t_beta_over_g4',
                 'single_continuum_bruno_sommer_quality','single_continuum_correlation_diagnostic'):
        assert (tmp_path/'t_3_5/correlated'/f'{stem}.pdf').is_file()
    np.testing.assert_array_equal(gv.evalcov(panels['p'].point_data[0]),input_cov)
    np.testing.assert_array_equal(gv.evalcov(panels['p'].parameters[0].buf),parameter_cov)


def test_joint_window_averages_plot_only_defined_slices_and_keep_mean_covariance(tmp_path):
    from dataclasses import replace
    from pathlib import Path
    from betafn.toolkit_support import load_toolkit
    from betafn.toolkit_analysis import make_joint_configuration, run_joint_analysis
    toolkit=load_toolkit(Path('/Users/yaman/Downloads/GradientFlowRGToolkit'),
        Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))
    from betafn._analysis_engine.lambda_parameter import ContinuumBetaFunctions
    bf=BetaFunction(nf=4)
    model=toolkit.CompactifiedPolynomialModel(degree=5,pole_scale=8.)
    theory=toolkit.PerturbativeBetaFunction(4).coefficients
    x=np.linspace(.9,16.5,15);beta=model.evaluate(x,theory,np.array([.04,.02,.01]))
    bf.infinite_volume.model=SimpleNamespace(evaluate=lambda _,p:p['intercept'])
    for i,(xx,yy) in enumerate(zip(x,beta)):
        coupling=f'{i+7}p00'
        bf.iv_fits[coupling]={kind:{'wilson':{'c':{}}} for kind in ('g2','beta')}
        for t in (5.,5.5,6.):
            bf.iv_fits[coupling]['g2']['wilson']['c'][str(t)]={'intercept':gv.gvar(xx,.0001)}
            bf.iv_fits[coupling]['beta']['wilson']['c'][str(t)]={'intercept':gv.gvar(yy+(.01+.02*xx/(4*np.pi))/t,.001)}
    windows=((5.,5.5),(5.5,6.))
    cfg=make_joint_configuration(toolkit,windows=windows,time_spacing=.5,prior_mode='none',
        cutoff_coupling_powers=(0,1),coupling_errors=False,operators=('c',),model_averaging=True,weighting='equal')
    result=run_joint_analysis(bf,toolkit,cfg,flow='wilson',operators=('c',),couplings=tuple(bf.iv_fits))
    before=result.curves[0].evaluate(x)
    table=plots.joint_interpolation_outputs(result,bf,tmp_path,details='synthetic joint fit',windows=windows,show=False)
    curves_only=tmp_path/'curves_only'
    plots.joint_interpolation_outputs(result,bf,curves_only,details='synthetic joint fit',
        windows=windows,plot_quality=False,show=False)
    quality_only=tmp_path/'quality_only'
    plots.joint_interpolation_outputs(result,bf,quality_only,details='synthetic joint fit',
        windows=windows,plot_curves=False,show=False)
    plots.joint_continuum_outputs(result,tmp_path,bf,details='synthetic joint fit',show=False)
    cutoff=plots.joint_cutoff_outputs(result,tmp_path,bf,details='synthetic joint fit',
        target_g2=(5.,),show=False)
    plots.compactified_cutoff_slope_outputs(result,tmp_path,bf,
        details='synthetic joint fit',show=False)
    assert (tmp_path/'compactified_cutoff_slope_vs_g2.pdf').is_file()
    one_curve=replace(result.curves[0],members=result.curves[0].members[:1],weights=(1.,))
    one_result=replace(result,curves=(one_curve,))
    single_cutoff=plots.joint_cutoff_outputs(one_result,tmp_path/'one',bf,
        details='synthetic one-member joint fit',target_g2=(5.,),show=False)
    functions=ContinuumBetaFunctions.from_joint(result,uv_region='all',minimum_uv_loops=2)
    uv_before=functions.curves[0].over_g4(np.array([0., .5, 2.]))
    plots.compactified_uv_continuation_outputs(functions,tmp_path,bf,
        details='synthetic compactified fit',show=False)
    uv_after=functions.curves[0].over_g4(np.array([0., .5, 2.]))
    np.testing.assert_array_equal(gv.mean(uv_before),gv.mean(uv_after))
    np.testing.assert_allclose(gv.evalcov(uv_before),gv.evalcov(uv_after),rtol=0,atol=0)
    after=result.curves[0].evaluate(x)
    np.testing.assert_allclose(gv.mean(after),gv.mean(before),rtol=0,atol=0)
    np.testing.assert_allclose(gv.evalcov(after),gv.evalcov(before),rtol=1e-13)
    coverage=pd.read_csv(tmp_path/'compactified_interpolation_display_coverage.csv')
    assert coverage.loc[coverage.time.eq(5.5),'display'].eq('complete model average').all()
    assert coverage.loc[~coverage.time.eq(5.5),'display'].str.startswith('individual members').all()
    assert len(table)==2
    assert not (curves_only/'compactified_joint_bruno_sommer_quality.pdf').exists()
    assert (curves_only/'t_5_5p5'/'compactified_interpolation_beta_with_data.pdf').exists()
    assert (quality_only/'compactified_joint_bruno_sommer_quality.pdf').exists()
    assert not (quality_only/'t_5_5p5'/'compactified_interpolation_beta_with_data.pdf').exists()
    assert (cutoff.selected_times >= 1).all()
    assert (single_cutoff.selected_times >= 1).all()
    assert (tmp_path/'t_5_5p5'/'compactified_continuum_a2_over_t_beta.pdf').exists()
    assert (tmp_path/'t_5p5_6'/'compactified_continuum_a2_over_t_beta_over_g4.pdf').exists()
    assert (tmp_path/'compactified_uv_continuation_beta_over_g4.pdf').exists()


def test_lambda_presentation_hook_keeps_blinded_values_and_watermark(tmp_path,monkeypatch):
    from betafn.test_lambda_analysis import fixture
    from betafn.lambda_analysis import write_hybrid_lambda_outputs
    pt,x,average=fixture()
    r=SimpleNamespace(averages={'p':average},model_variance_by_choice={'p':{'g2':x}})
    figures=[]
    def hook(fig,**kw):
        plots.decorate(fig,pt,details='Fit4; single fit',**kw)
        figures.append(fig)
    monkeypatch.setattr('betafn.blinding.load_lambda_blinding_factor',lambda:1.19)
    table,private=write_hybrid_lambda_outputs({((3.,5.),'correlated'):r},pt,tmp_path,
        ('p',),plots.OP_LABELS,plots.OP_COLORS,reference_g2=2.,integration_points=101,
        relative_tolerance=1e-3,show=False,figure_hook=hook)
    estimate=private[((3.,5.),'p')]['estimate']
    assert table.lambda_values_blinded.all()
    assert np.isclose(table.sqrt8tref_lambda_GF_central.iloc[0],1.19*gv.mean(estimate['lambda_gf_over_mu']))
    assert len(figures)==3
    assert all(any(t.get_text()=='Preliminary' for t in fig.texts) for fig in figures)
    assert any('blinded' in t.get_text().lower() for t in figures[-1].texts)
