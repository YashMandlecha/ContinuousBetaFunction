"""Checks for slide-only exports and faithful statistical annotations."""
from types import SimpleNamespace as NS
import json
import numpy as np
import gvar as gv
import pytest
import matplotlib.pyplot as plt

from betafn import presentation_plots as p
from betafn import nf4_notebook_plots as standard


def test_export_embeds_limits_blinding_and_isolated_writer(tmp_path):
    slides=p.SlidePlots(tmp_path,dpi=300,show=False,
        limits={'example':dict(xlim=(1,4),ylim=(-3,0))})
    with slides.style():
        fig,ax=plt.subplots(figsize=(4,3));ax.plot([0,5],[-1,-2])
        slides.save(fig,'example',blinded=True)
    record=json.loads((tmp_path/'example.json').read_text())
    assert record['blinded'] is True
    assert record['axes'][0]['xlim']==[1,4]
    assert record['axes'][0]['ylim']==[-3,0]
    assert (tmp_path/'example.pdf').read_bytes().startswith(b'%PDF')
    assert (tmp_path/'example.png').read_bytes().startswith(b'\x89PNG')
    assert standard._FIGURE_WRITER.get() is None
    stamps={text.get_text():text for text in fig.texts}
    assert stamps['Preliminary'].get_fontsize()==44
    assert stamps['BLINDED'].get_fontsize()==35
    assert stamps['Preliminary'].get_alpha()==.15
    assert stamps['BLINDED'].get_alpha()==.18
    with pytest.raises(RuntimeError):
        with standard.figure_writer(lambda *a,**kw:None):
            raise RuntimeError('exit')
    assert standard._FIGURE_WRITER.get() is None


class Capture(p.SlidePlots):
    def __init__(self,tmp_path):super().__init__(tmp_path,show=False);self.captured={}
    def save(self,fig,name,**kwargs):self.captured[name]=(fig,kwargs)


class PlotResult(NS):
    """Weak-referenceable stand-in for immutable production result objects."""
    pass


def test_statistics_keep_strong_masses_separate_on_shared_coupling_axis(tmp_path):
    rows=[]
    for coupling in ('7p00','7p125','7p25','7p50','8p00','20p0'):
        masses=('0p001','0p0025','0p005') if coupling.startswith('7') else ('0p00',)
        for volume in ('l24l24l24t48','l32l32l32t64'):
            for i,mass in enumerate(masses):
                rows.append(dict(coupling=coupling,volume=volume,mass=mass,
                    n_configurations=100+10*i,tau_int_max=2.,tau_int_median=1.,bandwidth=5))
    slides=Capture(tmp_path)
    p.statistics(slides,rows)
    fig,_=slides.captured['ensemble_statistics']
    counts,effective=fig.axes
    assert len(fig.axes)==2
    assert counts.get_shared_x_axes().joined(counts,effective)
    series=[line for line in counts.lines if line.get_marker() in ('o','s','^','D')]
    assert len(series)==8
    assert max(max(line.get_ydata()) for line in series)==120
    assert sum(len(line.get_ydata()) for line in series)==28
    assert all(line.get_linestyle()=='None' for line in series)
    assert [t.get_text() for t in effective.get_xticklabels()]==['7','7.125','7.25','7.5','8','20']
    np.testing.assert_allclose(effective.get_xlim(), [0., 1.])
    np.testing.assert_allclose(effective.lines[0].get_xdata(), [.4, .4])
    ticks=effective.get_xticks()
    assert np.all(ticks[:4] < .4) and np.all(ticks[4:] > .4)
    strong_x=np.concatenate([line.get_xdata() for line in series if line.get_marker() != 'D'])
    assert len(np.unique(strong_x))==12
    assert np.all((strong_x > 0) & (strong_x < .4))
    np.testing.assert_allclose(effective.collections[0].get_offsets()[:,1],25.)
    plt.close('all')


def test_sftx_pairs_actual_scenarios_and_no_average_q(tmp_path):
    def average(value):
        member=NS(plan=NS(xi=2.),diagnostics=NS(quality=.18,loss=12.,expected_loss=11.))
        return NS(t0_fm2=gv.gvar(value,.001),members=[member],weights=[1.])
    central=average(.03)
    chiral=NS(central=central,t0_fm2=central.t0_fm2,scale_variations=[(1.5,average(.031)),(3.,average(.029))])
    strong=NS(scale_shifts=[(1.5,.0002),(3.,-.0003)],budget=NS(to_record=lambda:dict(mean=.12,input_sd=.001)))
    slides=Capture(tmp_path)
    p.sftx(slides,chiral,strong)
    fig,kw=slides.captured['sftx_scale_variation']
    assert kw['blinded']
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(),[100/30,0,-100/30])
    np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(),[100*.0002/.12,0,-100*.0003/.12])
    strong.scale_shifts=[(1.,.0001)]
    with pytest.raises(ValueError,match='scenarios differ'):p.sftx(slides,chiral,strong)
    plt.close('all')


def test_chiral_scale_slide_pairs_plans_and_keeps_central_weights(tmp_path):
    from dataclasses import replace
    from pathlib import Path
    import pandas as pd
    from betafn.toolkit_support import load_qcdevol
    load_qcdevol(Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))
    from betafn._analysis_engine.chiral_scale import ChiralScaleAnalysisResult, ChiralScalePlan

    late = ChiralScalePlan(low_fm2=.012)
    early = replace(late, low_fm2=.008, cutoff='free')

    def fit(plan, mean, dof):
        return NS(plan=plan, t0_fm2=gv.gvar(mean,.001), diagnostics=NS(residual_dof=dof))

    def average(members, weights):
        return NS(members=members, weights=weights, excluded=(),
                  t0_fm2=sum(w*m.t0_fm2 for w,m in zip(weights,members)))

    central = average([fit(late,.028,6),fit(early,.029,11)],[.2,.8])
    varied = average([fit(replace(early,xi=3.),.027,11)],[1.])
    result = ChiralScaleAnalysisResult(None,None,central,((3.,varied),))
    slides = Capture(tmp_path)
    p.chiral_scale_fit_comparison(slides,result)
    fig,_ = slides.captured['chiral_scale_fit_comparison']
    top,bottom = fig.axes
    assert [tick.get_text() for tick in bottom.get_xticklabels()] == ['Fit 2','Fit 1']
    np.testing.assert_allclose([bar.get_height() for bar in bottom.patches],[.8,.2])
    np.testing.assert_allclose(top.containers[1].lines[0].get_ydata(),[.027])
    assert top.containers[1].lines[0].get_xdata()[0] < 1.
    key = pd.read_csv(tmp_path/'chiral_scale_fit_key.csv')
    assert key.loc[key.Fit==2,'Lattice cutoff'].item() == 'Cubic: all coefficients free at each time'
    plt.close(fig)


def test_chiral_scale_saved_plot_uses_recorded_errors(tmp_path):
    from dataclasses import asdict
    from pathlib import Path
    from betafn.toolkit_support import load_qcdevol
    load_qcdevol(Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))
    from betafn._analysis_engine.chiral_scale import ChiralScalePlan

    plan = ChiralScalePlan()
    value = dict(mean=[.028], sdev=[.0012])
    member = dict(plan=asdict(plan), t0_fm2=value, diagnostics=dict(residual_dof=11))
    average = dict(members=[member], weights=[1.], t0_fm2=value, excluded=[])
    path = tmp_path/'scan.json'
    path.write_text(json.dumps(dict(schema='betafn._analysis_engine.chiral-scale-analysis', version=1,
                                   central=average, scale_variations=[])))
    slides = Capture(tmp_path)
    p.chiral_scale_fit_comparison_from_record(slides, path)
    fig, _ = slides.captured['chiral_scale_fit_comparison']
    top = fig.axes[0]
    np.testing.assert_allclose(top.containers[0].lines[0].get_ydata(), [.028])
    np.testing.assert_allclose(top.containers[0].lines[2][0].get_segments()[0][:, 1], [.0268, .0292])
    plt.close(fig)


def test_quality_uses_saved_q_and_reports_zero_as_upper_limit(tmp_path):
    q=NS(normalized_statistic=2.,q_value=0.,q_mc_error=0.,q_samples=8192,q_exceedances=0)
    result=NS(curves=[NS(observable='c',members=[NS(evidence=NS(quality=q))])])
    slides=Capture(tmp_path);p.joint_quality(slides,result)
    table=__import__('pandas').read_csv(tmp_path/'joint_quality_source.csv')
    assert table.q_percent.iloc[0]==0
    assert table.q_upper_limit_percent.iloc[0]>0
    assert slides.captured['joint_fit_quality'][0].axes[0].lines[0].get_ydata()[0]==2
    plt.close('all')


def test_source_and_stage_views_retain_signed_cancellation(tmp_path):
    from betafn.analysis_error_flow import VarianceFlow
    nodes={'a':dict(label='a',column=0,category='statistical'),
        'b':dict(label='b',column=0,category='statistical'),
        'fit':dict(label='fit',column=1,category='stage'),
        'scale':dict(label='scale',column=1,category='stage'),
        'result':dict(label='result',column=2,category='result')}
    flow=VarianceFlow('Lambda','result',nodes,((('a','fit','result'),1.5),
        (('a','scale','result'),-.75),(('b','fit','result'),.25)),1.,1.,())
    slides=Capture(tmp_path);p.source_flow(slides,flow,name='budget')
    axes=slides.captured['budget'][0].axes
    np.testing.assert_allclose([bar.get_width() for bar in axes[0].patches],[75,25])
    np.testing.assert_allclose([bar.get_width() for bar in axes[1].patches],[175,-75])
    plt.close('all')


def tiny_iv():
    from betafn import BetaFunction
    bf=BetaFunction(nf=4)
    inputs={}
    bf.infinite_volume.model=NS(evaluate=lambda x,p:p[0]+p[1]*x)
    bf.infinite_volume.fetch=lambda container,keys:inputs[keys]
    for c,center in [('7p00',12.),('8p00',3.)]:
        bf.iv_fits[c]={q:{'wilson':{op:{} for op in ('p','c','s')}} for q in ('g2','beta')}
        for op in ('p','c','s'):
            for t in ('4.0','5.0'):
                for q,level in [('g2',center),('beta',-.05*center**2)]:
                    params=gv.gvar([level,100.],[.01,1.])
                    bf.iv_fits[c][q]['wilson'][op][t]=params
                    sizes = (20, 24, 32)
                    labels = [f'l{size}l{size}l{size}t{2*size}' for size in sizes]
                    x = np.array([1/(2*size**4) for size in sizes])
                    inputs[(c,q,'wilson',op,t)]=NS(x=x,y=params[0]+params[1]*x,labels=labels)
    return bf


def test_iv_ratios_and_all_selected_interpolation_times_preserve_sources(tmp_path):
    bf=tiny_iv();params=bf.iv_fits['8p00']['beta']['wilson']['c']['4.0']
    before=gv.evalcov(params).copy()
    slides=Capture(tmp_path)
    p.infinite_volume(slides,bf,flow='wilson',operators=('p','c','s'),couplings=('7p00','8p00'),time=4.)
    ratio_fig = slides.captured['infinite_volume_beta_over_g4'][0]
    assert len(ratio_fig.axes) == 2
    assert not any(ax.get_ylabel() for ax in ratio_fig.axes)
    assert [text.get_text() for text in ratio_fig.texts].count(r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$') == 1
    ratio_axis = ratio_fig.axes[1]
    np.testing.assert_allclose(ratio_axis.get_xticks(), [0., *(1/(2*size**4) for size in (32, 24, 20))])
    expected=(-.05*3**2+100*ratio_axis.lines[1].get_xdata())/(3+100*ratio_axis.lines[1].get_xdata())**2
    # Matplotlib inserts the errorbar marker before each fitted curve.
    np.testing.assert_allclose(ratio_axis.lines[1].get_ydata(),expected)
    curve=NS(observable='c',flow='wilson',domain=(1.,16.),bare_couplings=(7.,8.),
        moments=lambda x,inverse_time=0,observable=None:(-.05*np.asarray(x)**2+inverse_time,np.zeros_like(x)))
    result=NS(curves=[curve],configuration=NS(flow_times=(4.,5.)))
    p.joint_interpolation(slides,result,bf,window=(4.,5.))
    lines=slides.captured['interpolation_beta'][0].axes[0].lines
    slices=[line for line in lines if len(line.get_xdata())==100]
    assert len(slices)==2
    p.massless_data(slides,bf,flow='wilson',operators=('p','c','s'),window=(4.,5.))
    stacked = slides.captured['massless_iv_beta_and_ratio'][0]
    assert len(stacked.legends) == 1 and len(stacked.axes) == 2
    assert stacked.axes[0].get_shared_x_axes().joined(*stacked.axes)
    for ax in stacked.axes:
        marker = next(line for line in ax.lines if line.get_label() == r'$g^2(t_0)$')
        np.testing.assert_allclose(marker.get_xdata(), [p.U0, p.U0])
    p.flow_correlation(slides,bf,flow='wilson',operators=('p','c','s'),coupling='8p00',window=(4.,5.))
    np.testing.assert_array_equal(gv.evalcov(params),before)
    plt.close('all')


def test_existing_continuum_writer_exports_separately_with_pt_references(tmp_path):
    from betafn import BetaFunction
    bf=BetaFunction(nf=4)
    result=NS(curves=[NS(domain=(1.,15.),observable='c',moments=lambda x:(-.05*x*x,np.ones_like(x)*.01))],report=lambda:'stored result')
    slides=Capture(tmp_path)
    slides.existing(standard.joint_continuum_outputs,result,tmp_path,bf,bf=bf,details='stored',show=False)
    fig=slides.captured['compactified_continuum_beta'][0]
    assert sum(line.get_gid() in ('nf4-pt-1','nf4-pt-2','nf4-pt-3') for line in fig.axes[0].lines)==3
    p.continuum_beta_stack(slides,result,bf,xlim=(0,16.2),ylims=((-9.5,.5),(-.056,-.0325)))
    stacked = slides.captured['compactified_continuum_beta_and_ratio'][0]
    assert not stacked.legends and len(stacked.axes) == 2
    assert sum(ax.get_legend() is not None for ax in stacked.axes) == 1
    np.testing.assert_allclose(stacked.axes[1].lines[0].get_ydata(), -.05)
    assert stacked.axes[0].get_xlim() == stacked.axes[1].get_xlim() == (0.,16.2)
    assert standard._FIGURE_WRITER.get() is None
    plt.close('all')


def test_continuum_stack_preserves_uv_limit_bands_and_measured_split(tmp_path):
    from betafn import BetaFunction

    coefficient=gv.gvar(.0001,.00002)
    before=gv.evalcov([coefficient]).copy()
    def normalized(x):
        return -.052-.001*np.asarray(x)+coefficient*np.asarray(x)**2
    curve=NS(key=('all','wilson','p'),ultraviolet=True,
             measured_domain=(.8,16.),over_g4=normalized)
    slides=Capture(tmp_path)
    p.continuum_beta_stack(slides,NS(curves=[]),BetaFunction(nf=4),
        uv_functions=NS(curves=[curve]),xlim=(0,3),ylims=(None,(-.056,-.052)))
    fig,options=slides.captured['compactified_continuum_beta_and_ratio']
    for ax,ratio in zip(fig.axes,(False,True)):
        continued,measured=ax.lines[:2]
        assert continued.get_linestyle()=='--' and measured.get_linestyle()=='-'
        np.testing.assert_allclose(continued.get_xdata()[[0,-1]],[0,.8])
        np.testing.assert_allclose(measured.get_xdata()[[0,-1]],[.8,16.])
        x=continued.get_xdata()
        expected=normalized(x)*(1 if ratio else x*x)
        np.testing.assert_allclose(continued.get_ydata(),gv.mean(expected))
        assert np.isfinite(continued.get_ydata()).all()
        paths=ax.collections[0].get_paths()[0].vertices
        assert paths[:,1].min() < gv.mean(expected).min()
        assert r'Continuation to $g^2_{\rm GF}=0$' in ax.get_legend_handles_labels()[1]
    np.testing.assert_array_equal(gv.evalcov([coefficient]),before)
    assert 'dashed below measured support' in options['note']
    plt.close('all')


def test_cutoff_panel_uses_local_joint_iv_data_without_extrapolating(tmp_path):
    from betafn import BetaFunction

    times = (4.,5.)
    shared = gv.gvar(0.,.1)

    def channel(g, b):
        return NS(flow='wilson', observable='p', flow_times=times,
                  beta_flow_times=times, coupling=g, beta=b)

    trajectories = [NS(key=NS(identity=(bare,)), channels=[c]) for bare,c in (
        (7., channel([2.+shared,4.+shared],[-.1+2*shared,-.3])),
        (8., channel([4.+shared,6.+shared],[-.5+2*shared,-.8])),
    )]
    curve = NS(domain=(1.,7.),observable='p',flow='wilson',bare_couplings=(7.,8.),
               moments=lambda x,inverse_time,observable:(-.4,.02))
    config = NS(model=NS(windows=(times,)),flow_times=times)
    result = NS(curves=[curve],configuration=config,source=NS(trajectories=trajectories))
    bf = BetaFunction(nf=4)
    slides = Capture(tmp_path)
    coverage = slides.existing(standard.joint_cutoff_outputs,result,tmp_path,bf,bf=bf,
                               details='',target_g2=(3.,),show=False,show_data=True)
    assert coverage.data_times.tolist() == [1,1]
    for stem, scale in (('compactified_continuum_a2_over_t_beta',1.),
                        ('compactified_continuum_a2_over_t_beta_over_g4',9.)):
        axis = slides.captured[f't_4_5/{stem}'][0].axes[0]
        np.testing.assert_allclose(axis.lines[0].get_ydata(), -.4/scale)
        errbar = axis.containers[0]
        np.testing.assert_allclose(errbar.lines[0].get_xdata(), [.25])
        np.testing.assert_allclose(errbar.lines[0].get_ydata(), [-.3/scale])
        np.testing.assert_allclose(errbar.lines[2][0].get_segments()[0][:,1],
                                   np.array([-.52,-.08])/scale)
    plt.close('all')


def test_lambda_integrand_matching_guides_and_cumulative_band(tmp_path):
    from pathlib import Path
    from betafn import BetaFunction
    from betafn.toolkit_support import load_qcdevol
    load_qcdevol(Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))
    slope=gv.gvar(.001,.0001)
    value=gv.gvar(.8,.02)
    results={op:NS(reference_coupling=p.U0,integrand=lambda x:.001+slope*np.asarray(x),
                   value=lambda scheme:NS(value=value),
                   beta=NS(ultraviolet=NS(measured_domain=(cutoff,16.))))
             for op,cutoff in [('p',.783421),('c',.76124),('s',.77231)]}
    slides=Capture(tmp_path);bf=BetaFunction(nf=4)
    p.lambda_figures(slides,results,bf)
    ax=slides.captured['lambda_regular_integrand'][0].axes[0]
    assert not any('3-loop' in line.get_label() for line in ax.lines)
    np.testing.assert_allclose(ax.lines[-2].get_xdata(),[.76124,.76124])
    np.testing.assert_allclose(ax.lines[-1].get_xdata(),[p.U0,p.U0])
    assert ax.lines[-2].get_linestyle() == ':'
    assert ax.lines[-1].get_linestyle() == '--'
    assert ax.get_ylabel() == r'$J(g^2_{\mathrm{GF}})$'
    integral_ax=slides.captured['lambda_cumulative_integral'][0].axes[0]
    np.testing.assert_allclose(integral_ax.lines[-2].get_xdata(),[.76124,.76124])
    x=integral_ax.lines[0].get_xdata()
    np.testing.assert_allclose(integral_ax.lines[0].get_ydata(),.002*x+float(gv.mean(slope))*x*x,atol=1e-15)
    assert slides.captured['lambda_by_operator'][1]['blinded']
    assert len(integral_ax.collections)>0  # Propagated correlated integration band.
    plt.close('all')


def test_physical_crossing_uses_continuous_model_and_correlated_ratio(tmp_path,monkeypatch):
    from pathlib import Path
    from betafn.toolkit_support import load_qcdevol
    load_qcdevol(Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))
    from betafn._analysis_engine.chiral_scale.api import MasslessBeta
    b=gv.gvar(.1,.0005)
    beta=NS(evaluate=lambda x:-b*np.asarray(x)**2)
    monkeypatch.setattr(MasslessBeta,'from_continuum',classmethod(lambda cls,*a,**kw:beta))
    class Trajectory:
        Istar=0.;anchor=4.
        domain=(1.2, 20.)
        curve=staticmethod(lambda x:-.1*np.asarray(x)**2)
        I=staticmethod(lambda x:(1/np.asarray(x)-1/p.U0)/.1)
        invI=staticmethod(lambda value:1/(.1*np.asarray(value)+1/p.U0))
        def parts(self,logt,times,family,wilson,istar=0.,mc=1.,ratio=10.):
            if np.min(times) < .0002:
                raise ValueError('Outside the synthetic mass-correction table')
            chi=self.invI(logt-np.log(times))
            return chi,dict(delta=np.zeros_like(times)+.3+.01*(mc-1)+.02*(ratio-10)+.03*istar),np.asarray(times)[:,None]**2/.016**2
    tr=Trajectory()
    plan=NS(low_fm2=.008,high_fm2=.020,power_family='D4',wilson_order=0,
        spacings=2,xi=2.,_trajectory=lambda *args:tr)
    params=gv.gvar([np.log(.03),.2],[[.04**2,0],[0,.01**2]])
    member=NS(parameters=params,t0_fm2=gv.exp(params[0]),plan=plan)
    result=NS(configuration=NS(region='all',flow='wilson',observable='c',beta_extension=None,coefficients=None),
        continuum=object(),masses=NS(values=gv.gvar([1.,10.],[.01,.1])))
    c=p._physical_continuation(result,member)
    assert 0 < c['massless_times'][0] < .0002 <= c['times'][0] < plan.low_fm2
    assert c['times'][0] == pytest.approx(.0002, rel=1e-5)
    assert plan.low_fm2 in c['times']
    np.testing.assert_allclose(c['massless'][-1],p.U0,rtol=1e-12)
    np.testing.assert_allclose(gv.mean(c['physical']),c['continuum'](c['times']),rtol=1e-12)
    assert np.all(gv.sdev(c['physical']) > 0)
    assert np.all(gv.sdev(c['massless_prediction']) > 0)
    assert gv.cov(c['massless_prediction'][0], c['t0_chiral']) != 0
    tp=float(gv.mean(c['t0_physical']));tc=float(gv.mean(c['t0_chiral']))
    assert tp<tc
    np.testing.assert_allclose(c['continuum'](tp),[p.U0],rtol=1e-12)
    np.testing.assert_allclose(gv.mean(c['ratio']),np.sqrt(tp/tc),rtol=1e-14)
    independent=.5*float(gv.mean(c['ratio']))*np.sqrt((gv.sdev(c['t0_physical'])/tp)**2+(gv.sdev(c['t0_chiral'])/tc)**2)
    assert gv.sdev(c['ratio'])<independent
    times=np.array([.008,.012,.016,.02]);all_times=np.r_[.006,times]
    physical=np.vstack([c['continuum'](all_times)+.1,c['continuum'](all_times)+.2])
    result.physical=NS(times_fm2=all_times,couplings=gv.gvar(physical,np.full(physical.shape,.02)),spacings_fm=gv.gvar([.04,.08],[.001,.001]))
    fit=dict(times_fm2=times,prediction=np.r_[0.,0.,physical[:,1:].ravel()],
        continuum=c['continuum'](times),source_covariance=np.eye(10)*.0004,
        mass_nlo=np.full(4,.2),mass_nnlo=np.full(4,.1),power_delta_u=.2*times**2/.016**2)
    member.to_record=lambda:dict(fit=fit)
    member.diagnostics=NS(quality=.18,residual_dof=5)
    result.central=NS(weights=[1.],members=[member])
    slides=Capture(tmp_path);record=p.physical_matching(slides,result)
    assert record['ratio_definition']=='sqrt(t0_physical/t0_chiral)'
    assert 'physical_mass_residuals' in slides.captured
    assert len(slides.captured['physical_mass_matching'][0].axes)==1
    ax=slides.captured['physical_mass_matching'][0].axes[0]
    assert ax.get_ylabel()==r'$g^2(t)$'
    assert ax.get_xlim()[0] == 0
    assert any(line.get_xdata().tolist() == [0] and line.get_ydata().tolist() == [0]
               for line in ax.lines)
    threshold=next(t for t in ax.texts if t.get_text() == r'$g^2(t_0)\approx 8\pi^2/5$')
    assert threshold.xy == pytest.approx(((tp+tc)/2,p.U0))
    plt.close('all')


def test_export_displays_svg_and_keeps_details_outside_figure(tmp_path,monkeypatch):
    from IPython.display import HTML, SVG
    import IPython.display
    shown=[];monkeypatch.setattr(IPython.display,'display',shown.append)
    slides=p.SlidePlots(tmp_path,dpi=300,show=True,details='Nf=4; selection details')
    with slides.style():
        fig,ax=plt.subplots(figsize=(6,4));ax.plot([1,2],[.2,.1],label='Curve');ax.legend()
        ax.set_ylabel(r'$\alpha_s(\mu_b)$', fontsize=13)
        ax.legend(fontsize=11)
        slides.save(fig,'sharp',blinded=True)
    assert len(shown)==2 and isinstance(shown[0],SVG) and isinstance(shown[1],HTML)
    assert 'sharp.pdf' in shown[1].data and str(tmp_path.resolve()) in shown[1].data
    assert (tmp_path/'sharp.svg').is_file()
    assert not any('Nf=4' in t.get_text() for t in fig.texts)
    assert ax.get_ylabel() == r'$\alpha_s(\mu_b)$'
    assert ax.yaxis.label.get_fontsize() == pytest.approx(20)
    assert ax.get_legend().texts[0].get_fontsize() == pytest.approx(15)
    assert min(t.get_fontsize() for t in ax.get_xticklabels()) >= 16


def dense_interpolation():
    bf=tiny_iv()
    times=np.round(np.arange(4.,5.001,.05),8)
    for entry in bf.iv_fits.values():
        for quantity in ('g2','beta'):
            for op,mapping in entry[quantity]['wilson'].items():
                original=mapping['4.0']
                mapping.update({str(t):original for t in times})
    curve=NS(observable='c',flow='wilson',domain=(1.,16.),bare_couplings=(7.,8.),
             moments=lambda x,inverse_time=0,observable=None:
                 (-.05*np.asarray(x)**2+inverse_time,np.full_like(x,.02)))
    return bf,PlotResult(curves=[curve],configuration=NS(flow_times=tuple(times)))


def tiny_chiral():
    values={};quality={};bf=NS(ch_fits={})
    couplings=('7p00','7p125','7p25','7p50')
    volumes=('l20l20l20t40','l24l24l24t48','l32l32l32t64')
    for i,coupling in enumerate(couplings):
        bf.ch_fits[coupling]={}
        for j,volume in enumerate(volumes):
            bf.ch_fits[coupling][volume]={}
            for q,level in (('g2',10.+i),('beta',-4.-i)):
                mappings={}
                for op in ('p','c'):
                    mappings[op]={}
                    for t in (3.,5.):
                        key=str(t);x=np.array([.001,.0025,.005])
                        parameters=gv.gvar([level+.1*j+.15*t,25.],[.03,1.])
                        mappings[op][key]=parameters
                        index=(coupling,volume,q,'wilson',op,key)
                        values[index]=NS(x=x,y=parameters[0]+parameters[1]*x)
                        quality[index]={'p-value':.21+.02*j}
                bf.ch_fits[coupling][volume][q]={'wilson':mappings}
    bf.chiral=NS(model=NS(evaluate=lambda x,params:params[0]+params[1]*x),
                 fetch=lambda name,key:values[key] if name=='inputs' else quality[key])
    return bf,couplings,volumes


def test_chiral_shared_legend_compact_probabilities_and_larger_labels(tmp_path):
    bf,couplings,volumes=tiny_chiral();slides=Capture(tmp_path)
    p.chiral_examples(slides,bf,flow='wilson',operators=('p','c'),couplings=couplings,
                      volumes=volumes,times=(3.,5.))
    for name in ('chiral_examples_g2','chiral_examples_beta'):
        fig,_=slides.captured[name]
        assert len(fig.axes)==8 and len(fig.legends)==1
        assert len(fig.legends[0].get_texts())==4
        assert all(ax.get_legend() is None for ax in fig.axes)
        assert fig.axes[0].xaxis.label.get_fontsize()==20
        annotation=next(text for text in fig.axes[0].texts if '[' in text.get_text())
        assert annotation.get_text()=='p[21%], c[21%]' and annotation.get_fontsize()==10.5
    plt.close('all')


def test_interpolation_display_spacing_bands_and_both_point_errors(tmp_path):
    from matplotlib.collections import PolyCollection
    from matplotlib.container import ErrorbarContainer
    bf,result=dense_interpolation();slides=Capture(tmp_path)
    original=result.configuration.flow_times
    np.testing.assert_allclose(p._interpolation_times(result,(4.,5.),.2),[4,4.2,4.4,4.6,4.8,5.])
    p.joint_interpolation(slides,result,bf,window=(4.,5.))
    for ratio,name in ((False,'interpolation_beta'),(True,'interpolation_beta_over_g4')):
        ax=slides.captured[name][0].axes[0]
        slices=[line for line in ax.lines if len(line.get_xdata())==100]
        bands=[collection for collection in ax.collections if isinstance(collection,PolyCollection)]
        assert len(slices)==len(bands)==6
        grid=slices[0].get_xdata();mean,sd=result.curves[0].moments(grid,inverse_time=.25)
        factor=grid**2 if ratio else np.ones_like(grid)
        vertices=bands[0].get_paths()[0].vertices
        np.testing.assert_allclose(vertices[1:101,1],(mean-sd)/factor)
        bars=[container for container in ax.containers if isinstance(container,ErrorbarContainer)]
        assert len(bars)==6 and all(b.has_xerr and b.has_yerr for b in bars)
        gm=bf.iv_fits['7p00']['g2']['wilson']['c']['4.0'][0]
        bm=bf.iv_fits['7p00']['beta']['wilson']['c']['4.0'][0]
        value=bm/gm**2 if ratio else bm
        # First datum uses the correlated GVar ratio, not independent error terms.
        vertical=bars[0].lines[2][1].get_segments()[0][:,1]
        np.testing.assert_allclose(vertical,[gv.mean(value)-gv.sdev(value),gv.mean(value)+gv.sdev(value)])
    assert result.configuration.flow_times==original
    plt.close('all')


def test_separate_continua_and_interpolation_overlay_keep_measured_bands(tmp_path,monkeypatch):
    from matplotlib.collections import PolyCollection
    bf,result=dense_interpolation();slides=Capture(tmp_path)
    p.joint_interpolation(slides,result,bf,window=(4.,5.))
    for ratio in (False,True):p.continuum_beta(slides,result,bf,ratio=ratio)
    for name in ('compactified_continuum_beta','compactified_continuum_beta_over_g4'):
        fig,_=slides.captured[name]
        assert len(fig.axes)==1
        assert any(isinstance(c,PolyCollection) for c in fig.axes[0].collections)
    def forbidden(*args,**kwargs):raise AssertionError('Overlay must only replay existing numeric plot data')
    for name in ('_draw_joint_interpolation','_draw_continuum','joint_moments','continuum_moments','workspace'):
        monkeypatch.setattr(p,name,forbidden)
    monkeypatch.setattr(p.standard,'overlay_perturbative',forbidden)
    p.continuum_with_interpolation(slides,result,object(),window=(4.,5.))
    ax=slides.captured['compactified_continuum_with_interpolation_beta_over_g4'][0].axes[0]
    assert len([c for c in ax.collections if isinstance(c,PolyCollection)])==7
    labels=ax.get_legend_handles_labels()[1]
    assert 'Finite-time interpolation' in labels and 'Continuum limit' in labels
    source=slides.captured['interpolation_beta_over_g4'][0].axes[0]
    source_lines=[line for line in source.lines if len(line.get_xdata())==100]
    overlay_lines=[line for line in ax.lines if len(line.get_xdata())==100]
    for old,new in zip(source_lines,overlay_lines):
        np.testing.assert_array_equal(old.get_xdata(),new.get_xdata())
        np.testing.assert_array_equal(old.get_ydata(),new.get_ydata())
    plt.close('all')


def test_overlay_missing_source_data_stops_instead_of_calculating(tmp_path,monkeypatch):
    bf,result=dense_interpolation();slides=Capture(tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('Missing source layers must not trigger evaluation')
    monkeypatch.setattr(p,'_draw_joint_interpolation',forbidden)
    monkeypatch.setattr(p,'_draw_continuum',forbidden)
    with pytest.raises(RuntimeError,match='cell 7'):
        p.continuum_with_interpolation(slides,result,bf,window=(4.,5.))


def test_source_flow_separates_first_three_stages_visually(tmp_path):
    from betafn.analysis_error_flow import VarianceFlow
    nodes={'source':dict(label='source',column=0,category='statistical'),
           'result':dict(label='result',column=7,category='result')}
    nodes.update({f's{i}':dict(label=f'stage{i}',column=i+1,category='stage') for i in range(6)})
    path=('source',*(f's{i}' for i in range(6)),'result')
    flow=VarianceFlow('Lambda','result',nodes,((path,1.),),1.,1.,())
    slides=Capture(tmp_path);p.source_flow(slides,flow,name='stages')
    stage_ax=slides.captured['stages'][0].axes[1]
    np.testing.assert_allclose(stage_ax.get_yticks(),[0,1,2,3.8,4.8,5.8])
    np.testing.assert_allclose([bar.get_width() for bar in stage_ax.patches],100.)
    plt.close('all')


def test_alpha_source_flow_groups_preparation_integral_scale_and_running(tmp_path):
    from betafn.analysis_error_flow import VarianceFlow
    nodes={'source':dict(label='source',column=0,category='statistical'),
           'result':dict(label='result',column=7,category='result')}
    for key,column in (('mass',1),('volume',2),('joint',3),('lambda/intermediate',4),
                       ('physical-matching',1),('input/radius',5),('running',6)):
        nodes[key]=dict(label=key,column=column,category='stage')
    paths=((('source','mass','volume','joint','lambda/intermediate','running','result'),.7),
           (('source','physical-matching','input/radius','running','result'),.3))
    flow=VarianceFlow('alpha','result',nodes,paths,1.,1.,())
    slides=Capture(tmp_path);p.source_flow(slides,flow,name='alpha')
    ax=slides.captured['alpha'][0].axes[1]
    assert [t.get_text() for t in ax.get_yticklabels()][:3]==['Chiral limit','Infinite Volume limit','Joint interpolation +\ncontinuum']
    assert len(ax.lines)==4  # three group separators and the zero baseline
    plt.close('all')


def test_chiral_quality_uses_saved_candidate_diagnostics_without_gvar_walks(tmp_path):
    from dataclasses import replace
    from betafn._analysis_engine.chiral_scale import ChiralScalePlan
    from betafn.toolkit_chiral_bridge import write_chiral_quality_plot
    def member(plan,q):
        def forbidden():raise AssertionError('Quality plot must not traverse result GVars or rerun a fit')
        return NS(plan=plan,to_record=forbidden,diagnostics=NS(loss=12.,expected_loss=6.,
            quality=q,quality_mc_error=0. if q==0 else .01,residual_dof=5,converged=True,at_boundary=False))
    first=ChiralScalePlan();second=replace(first,low_fm2=.012)
    central=NS(members=[member(first,0.),member(second,.2)],weights=[.3,.7])
    varied=NS(members=[member(replace(second,xi=3.),.3),member(replace(first,xi=3.),.1)],weights=[.4,.6])
    result=NS(central=central,scale_variations=[(3.,varied)])
    figures=[]
    table,path=write_chiral_quality_plot(result,tmp_path,show=False,
        figure_writer=lambda fig,name:figures.append(fig))
    assert list(table.candidate)==[1,2,2,1]
    assert np.all(table.loss_over_expected==2.)
    assert table.iloc[0].q_upper95_percent>0
    assert table.iloc[0].q_percent==0
    assert not json.loads((tmp_path/'chiral_t0_fit_quality.json').read_text())['model_average_has_single_q']
    assert len(figures)==1 and len(figures[0].axes)==2
    assert any(container.has_yerr for container in figures[0].axes[1].containers)
    assert path.name=='chiral_t0_fit_quality.pdf'
    plt.close('all')


def test_scan_comparison_displays_archived_cutoff_degree(tmp_path):
    slides=Capture(tmp_path)
    p.scan_comparison(slides,[dict(operator='c',scheme='MSbar',mean=.5,sdev=.01,
                                  lower=3.,upper=5.,degree=6,cutoff_degree=2,
                                  covariance='bruno_sommer')])
    fig,_=slides.captured['lambda_systematic_stability']
    assert fig.axes[0].get_yticklabels()[0].get_text() == '[3,5], N=6, cutoff degree=2'
    plt.close(fig)
