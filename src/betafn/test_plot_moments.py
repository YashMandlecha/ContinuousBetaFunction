"""Covariance-equivalence and reuse checks for display-only workspaces."""
from dataclasses import dataclass,replace
from types import SimpleNamespace as NS
import gc

import gvar as gv
import numpy as np
import pytest

from betafn import plot_moments as p


@pytest.fixture(autouse=True)
def engine():
    from betafn.toolkit_support import load_analysis_engine
    load_analysis_engine()
    p.clear_plot_cache()
    yield
    p.clear_plot_cache()


def archive(n=8,kind='additive'):
    from betafn._analysis_engine import PerturbativeBetaFunction,AdditivePerturbativeModel
    from betafn._analysis_engine.fitting.interpolation_models import BoundInterpolationModel
    from betafn._analysis_engine.lambda_parameter.beta import (
        _Member,ContinuumBeta,ContinuumBetaFunctions,BetaCombination)
    f=gv.gvar_factory()
    primary=f(np.zeros(n),np.eye(n)+.08*np.ones((n,n)))
    u=sum(primary)/n
    v=sum((-1.)**i*x for i,x in enumerate(primary))/n
    spread=f(0.,1.)
    if kind=='compactified':
        from betafn._analysis_engine.fitting.compactified import CompactifiedPolynomialModel
        model=CompactifiedPolynomialModel(degree=7,pole_scale=8.,matching_loops=3,strong_power=1)
    else:model=AdditivePerturbativeModel(2,2)
    bound=BoundInterpolationModel(model,PerturbativeBetaFunction(4).coefficients,1.)
    curves=[]
    for region,uv,scale in (('weak',True,1.),('all',False,1.1)):
        members=[]
        for i,w in enumerate((.3,.7)):
            if kind=='compactified':
                means=tuple((.35+.1*j)*(1+.05*i) for j in range(bound.parameter_count))
                fluctuations=tuple(scale*(u+(-1)**j*(j+1)*v)*10**(-4-j) for j in range(bound.parameter_count))
            else:
                means=(-1.e-5*(1+i*.2),-2.e-7*(1+i*.1))
                fluctuations=(scale*(u+v)*1.e-6,scale*(-u+2*v)*1.e-8)
            members.append(_Member(bound,means,w,fluctuations,spread))
        curves.append(ContinuumBeta((region,'wilson','c'),(.7,16.),tuple(members),uv))
    functions=ContinuumBetaFunctions(4,3,tuple(curves))
    beta=BetaCombination(ultraviolet_region='weak',infrared_region='all',observable='c',transition=(2.,4.)).bind(functions)
    return functions,beta


@pytest.mark.parametrize('kind',('additive','compactified'))
def test_beta_bands_match_original_gvars_in_uv_and_measured_region(kind):
    functions,beta=archive(kind=kind)
    original=functions.coordinates()
    covariance=gv.evalcov(original).copy()
    for curve in functions.curves:
        x=np.r_[0.,1.e-9,.01,.7,1.,3.,8.,15.8] if curve.ultraviolet else np.linspace(.7,15.8,17)
        expected=curve.over_g4(x)
        mean,sd=p.continuum_moments(functions,curve,x)
        np.testing.assert_allclose(mean,gv.mean(expected),rtol=2e-13,atol=1e-15)
        np.testing.assert_allclose(sd,gv.sdev(expected),rtol=2e-12,atol=1e-18)
    np.testing.assert_array_equal(gv.evalcov(functions.coordinates()),covariance)
    assert all(a is b for a,b in zip(original,functions.coordinates()))


@pytest.mark.parametrize('kind',('additive','compactified'))
def test_full_integrand_and_cumulative_covariance_survive_shared_regions(kind):
    functions,beta=archive(kind=kind)
    x=np.r_[0.,1.e-8,np.linspace(.05,15.8,70)]
    expected=2*beta.integrand(x)
    cumulative=np.r_[0.,np.cumsum(np.diff(x)*(expected[1:]+expected[:-1])/2)]
    mean,sd,cm,cs=p.integrand_moments(NS(beta=beta),x)
    np.testing.assert_allclose(mean,gv.mean(expected),rtol=2e-11,atol=1e-13)
    np.testing.assert_allclose(sd,gv.sdev(expected),rtol=2e-11,atol=1e-16)
    np.testing.assert_allclose(cm,gv.mean(cumulative),rtol=2e-11,atol=1e-13)
    np.testing.assert_allclose(cs,gv.sdev(cumulative),rtol=2e-11,atol=1e-16)
    # Independent-point quadrature errors would miss these correlations.
    diagonal_only=np.sqrt(np.sum((np.diff(x)/2)**2*(gv.sdev(expected[1:])**2+gv.sdev(expected[:-1])**2)))
    assert abs(cs[-1]-diagonal_only)>.1*cs[-1]


def test_integrand_only_skips_unused_cumulative_projection(monkeypatch):
    functions,beta=archive(kind='compactified')
    x=np.linspace(0,15.8,71)
    expected=2*beta.integrand(x)
    state=p.workspace(functions)
    calls=[];original=state.sd
    monkeypatch.setattr(state,'sd',lambda response:(calls.append(len(response)),original(response))[1])
    first=p.integrand_moments(NS(beta=beta),x,cumulative=False)
    second=p.integrand_moments(NS(beta=beta),x.copy(),cumulative=False)
    assert first is second and calls==[len(x)]
    np.testing.assert_allclose(first[0],gv.mean(expected),rtol=2e-11,atol=1e-13)
    np.testing.assert_allclose(first[1],gv.sdev(expected),rtol=2e-11,atol=1e-16)


def lambda_fixture():
    from betafn._analysis_engine.lambda_parameter.api import LambdaResult,RegionalContribution
    from betafn._analysis_engine.lambda_parameter.blinding import BlindedValue
    functions,beta=archive(kind='compactified')
    a,b=functions.coordinates()[:2]
    integrals=(a-b,a+2*b)
    regions=tuple(RegionalContribution(name,lo,hi,value,None)
        for name,lo,hi,value in zip(('low','high'),(0.,2.),(2.,15.8),integrals))
    # Synthetic, already protected value: never opens any production blind.
    value=gv.exp(-.3-sum(integrals))
    return LambdaResult(NS(beta=beta.configuration,tolerance=1e-8),functions,beta,15.8,
        regions,BlindedValue(value,'GF','synthetic-test'),gv.evalcov(integrals),12)


def test_lambda_display_marginals_and_export_keep_original_covariance(tmp_path,monkeypatch):
    import importlib,json
    module=importlib.import_module('betafn._analysis_engine.lambda_parameter.api')
    from betafn._analysis_engine.lambda_parameter import LambdaScheme
    result=lambda_fixture();value=result.gradient_flow.value
    original=module.source_covariance;calls=[]
    monkeypatch.setattr(module,'source_covariance',lambda values:(calls.append(len(values)),original(values))[1])
    for scheme in LambdaScheme:
        target=result.value(scheme).value
        np.testing.assert_allclose(result.marginal_stats(scheme),[gv.mean(target),gv.sdev(target)],rtol=2e-12)
    result.report();result.save(tmp_path/'result.json')
    assert calls==[1] and result.gradient_flow.value is value
    record=json.loads((tmp_path/'result.json').read_text())
    for scheme in LambdaScheme:
        np.testing.assert_allclose(list(record['values'][scheme.value].values()),result.marginal_stats(scheme))
    for row,region in zip(record['regions'],result.regions):
        assert row['integral_sd']==pytest.approx(gv.sdev(region.integral))
        assert 'integral' not in row
    assert record['blinded'] and record['blind_id']=='synthetic-test'


def test_normal_lambda_plot_reuses_numeric_bands_and_marginals(tmp_path,monkeypatch):
    from betafn.toolkit_analysis import write_toolkit_lambda_outputs
    result=lambda_fixture();x=np.linspace(0,15.8,401)
    expected=2*result.integrand(x)
    mean,sd=gv.mean(expected),gv.sdev(expected)
    captured={}
    def hook(fig,**kwargs):captured[kwargs['figure_name']]=fig
    # The normal plot must not expand a GVar for every plotted coupling again.
    monkeypatch.setattr(type(result),'integrand',lambda *a:pytest.fail('full-ancestry plotting path'))
    table=write_toolkit_lambda_outputs({'c':result},tmp_path,show=False,figure_hook=hook)
    fig=captured['compactified_lambda_regular_integrand'];ax=fig.axes[0]
    np.testing.assert_allclose(ax.lines[0].get_ydata(),mean,rtol=2e-11,atol=1e-13)
    vertices=ax.collections[0].get_paths()[0].vertices
    np.testing.assert_allclose(vertices[1:len(x)+1,1],mean-sd,rtol=2e-11,atol=1e-13)
    assert len(table)==2 and table.blinded.all()
    assert (tmp_path/'compactified_lambda_blinded.pdf').is_file()


def test_normal_lambda_plot_can_reuse_pre_reload_result(tmp_path):
    from dataclasses import fields
    from betafn.toolkit_analysis import write_toolkit_lambda_outputs
    result=lambda_fixture()
    retained=NS(**{f.name:getattr(result,f.name) for f in fields(result)})
    original=retained.gradient_flow.value
    table=write_toolkit_lambda_outputs({'c':retained},tmp_path,show=False)
    assert retained.gradient_flow.value is original
    np.testing.assert_allclose(table.iloc[0]['sdev'],gv.sdev(original),rtol=2e-12)


def test_factor_and_grid_are_reused_across_plots(monkeypatch):
    from betafn._analysis_engine.fitting import source_covariance as module
    import importlib
    module=importlib.import_module('betafn._analysis_engine.fitting.source_covariance')
    functions,beta=archive();calls=[];factor=module.source_factor
    monkeypatch.setattr(module,'source_factor',lambda values:(calls.append(len(values)),factor(values))[1])
    x=np.linspace(0,15.8,120)
    first=p.continuum_moments(functions,functions.curves[0],x)
    second=p.continuum_moments(functions,functions.curves[0],x.copy())
    assert first is second and not first[0].flags.writeable
    p.integrand_moments(NS(beta=beta),x)
    assert len(calls)==1
    p._STATES.clear()  # factor-LRU eviction must not invalidate cached numeric grids
    p.integrand_moments(NS(beta=beta),x.copy())
    assert len(calls)==1
    other=replace(functions,provenance=('different live fit',))
    p.continuum_moments(other,other.curves[0],x)
    assert len(calls)==2


def test_cross_curve_covariance_is_jointly_retained():
    functions,_=archive();state=p.workspace(functions)
    x=np.array([1.,2.,5.])
    actual=[];responses=[]
    for curve in functions.curves:
        actual.extend(curve.over_g4(x))
        _,response=p._over_g4(state,curve,x);responses.extend(response)
    projected=np.asarray(np.asarray(responses)@state.factor)
    np.testing.assert_allclose(projected@projected.T,gv.evalcov(actual),rtol=2e-12,atol=1e-18)


def test_weak_cache_releases_live_archive():
    functions,beta=archive();state=p.workspace(functions)
    assert len(p._STATES)==1
    del beta,functions
    gc.collect()
    assert not p._STATES
    assert state.factor.shape[0]>0


def test_finite_time_marginals_are_cached_without_recomputing():
    @dataclass(frozen=True)
    class Curve:
        calls:list
        def moments(self,x,*,inverse_time,observable):
            self.calls.append((inverse_time,observable))
            return np.asarray(x)*inverse_time,np.ones_like(x)*.1
    curve=Curve([]);x=np.linspace(1.,2.,10)
    a=p.joint_moments(curve,x,inverse_time=.25,observable='c')
    b=p.joint_moments(curve,x.copy(),inverse_time=.25,observable='c')
    assert a is b and len(curve.calls)==1
    p.joint_moments(curve,x,inverse_time=.2,observable='c')
    assert len(curve.calls)==2


def test_small_variance_survives_cancelling_coefficients():
    from betafn._analysis_engine import PerturbativeBetaFunction,AdditivePerturbativeModel
    from betafn._analysis_engine.fitting.interpolation_models import BoundInterpolationModel
    from betafn._analysis_engine.lambda_parameter.beta import _Member,ContinuumBeta,ContinuumBetaFunctions
    f=gv.gvar_factory();a,b=f([0.,0.],[1.,1.])
    bound=BoundInterpolationModel(AdditivePerturbativeModel(2,2),PerturbativeBetaFunction(4).coefficients,1.)
    member=_Member(bound,(-1.e-5,-2.e-7),1.,(a,-a+1.e-12*b),a*0)
    curve=ContinuumBeta(('all','wilson','c'),(.7,16.),(member,),True)
    functions=ContinuumBetaFunctions(4,3,(curve,))
    _,sd=p.continuum_moments(functions,curve,np.array([1.]))
    assert sd[0]==pytest.approx(1.e-12,rel=1e-12)
    # Forming the coefficient covariance first would erase this variance.
    dense=gv.evalcov(member.fluctuation)
    assert np.array([1.,1.])@dense@np.array([1.,1.])==0.


def test_presentation_uses_factored_path_for_uv_and_integrand(tmp_path):
    from betafn import BetaFunction,presentation_plots as plots
    from betafn.test_presentation_plots import Capture
    functions,beta=archive(kind='compactified')
    slides=Capture(tmp_path);bf=BetaFunction(nf=4)
    plots.continuum_beta(slides,NS(),bf,ratio=True,uv_functions=functions)
    assert len(p._STATES)==1
    normalization=NS(reference_coupling=15.8,beta=beta,
        integrand=beta.integrand,value=lambda scheme:NS(value=gv.gvar(.8,.01)))
    plots.lambda_figures(slides,{'c':normalization},bf)
    assert len(p._STATES)==1
    ax=slides.captured['lambda_regular_integrand'][0].axes[0]
    x=ax.lines[0].get_xdata()
    np.testing.assert_allclose(ax.lines[0].get_ydata(),gv.mean(2*beta.integrand(x)),rtol=2e-11,atol=1e-13)
    import matplotlib.pyplot as plt
    plt.close('all')
