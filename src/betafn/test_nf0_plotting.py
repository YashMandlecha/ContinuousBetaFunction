"""All-time diagnostics and view limits must not change or drop fitted data."""
from types import SimpleNamespace as NS
import numpy as np
import gvar as gv
import matplotlib.pyplot as plt
from betafn.nf0_plotting import apply_limits
from betafn.nf0_diagnostics import plot_interpolation_quality,plot_interpolation_residuals
from betafn.nf0_theory import plot_zero_interpolation_data


def test_limits_classify_ratio_and_allow_per_panel_override():
    fig,axes=plt.subplots(1,2)
    axes[0].set(xlabel=r'$g_{\mathrm{GF}}^2$',ylabel=r'$\beta_{\mathrm{GF}}$')
    axes[1].set(xlabel=r'$g^2_{GF}$',ylabel=r'$\beta_{GF}/g_{GF}^4$')
    apply_limits(fig,{'beta_over_g4_vs_g2':dict(xlim=(0,15.8),ylim=(-.095,-.03))})
    assert axes[1].get_xlim()==(0,15.8) and axes[1].get_ylim()==(-.095,-.03)
    assert axes[0].get_xlim()!=(0,15.8)
    apply_limits(fig,{'figures':{'special':dict(axes={1:dict(xlim=(1,9))})}},figure_name='special')
    assert axes[1].get_xlim()==(1,9)
    plt.close(fig)


def _example():
    times=tuple(np.r_[np.round(np.arange(3,4,.08),10),4.])
    quality=NS(statistic=30.,expected_statistic=5.,normalized_statistic=6.,
        q_value=0.,q_mc_error=0.,q_samples=32768,q_exceedances=0,
        q_description='<9.142e-05 (95% Monte Carlo upper limit)',residual_dof=400)
    member=NS(window=(3.,4.),model_index=0,evidence=NS(quality=quality),
        bound=NS(model=NS(continuum=NS(degree=5,pole_scale=8.))))
    curve=NS(flow='Zflow',observable='s',members=(member,),weights=(1.,),domain=(1.,3.),bare_couplings=(9.5,9.))
    curve.moments=lambda x,**kw:(-.07*np.asarray(x)**2,np.full_like(x,.001))
    iv={}
    for coupling,base in [('9p50',1.),('9p00',2.)]:
        g={str(t):gv.gvar(base+.01*t,.001) for t in times}
        b={str(t):gv.gvar(-.07*(base+.01*t)**2,.002) for t in times}
        iv[coupling]={'g2':{'Zflow':{'s':g}},'beta':{'Zflow':{'s':b}}}
    bf=NS(nf=0,iv_fits=iv,infinite_volume=NS(model=NS(evaluate=lambda x,p:p)),
          perturbative_beta_function=lambda x,loops:-.07*np.asarray(x)**2)
    return NS(curves=(curve,),configuration=NS(flow_times=times)),bf,times


def test_interpolation_and_residual_pages_keep_every_time(tmp_path):
    result,bf,times=_example()
    table=plot_zero_interpolation_data(result,bf,tmp_path,show=False)
    assert set(table.time)==set(times) and len(table)==2*len(times)
    assert len(list(tmp_path.glob('toolkit_interpolation_with_data*.pdf')))==3
    np.testing.assert_allclose(table.display_residual_sigma_beta,0,atol=1e-12)
    plot_interpolation_residuals(table,tmp_path,show=False)
    assert len(list(tmp_path.glob('nf0_interpolation_residual*.pdf')))==3


def test_quality_uses_general_weight_expectation_and_mc_upper_bound(tmp_path):
    result,_,_=_example()
    table=plot_interpolation_quality(result,tmp_path,show=False)
    assert table.iloc[0].loss_over_expected==6.
    assert table.iloc[0].q_is_upper_limit
    assert np.isclose(table.iloc[0].q_upper_limit_percent, .009141829911290194)
    assert (tmp_path/'nf0_interpolation_quality.pdf').exists()
