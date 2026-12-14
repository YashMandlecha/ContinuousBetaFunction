from pathlib import Path
from types import SimpleNamespace
import numpy as np
import gvar as gv
import pytest
from betafn.toolkit_support import load_analysis_engine


@pytest.fixture(scope='module')
def engine():
    return load_analysis_engine(qcdevol_directory=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))


@pytest.mark.parametrize('mode,average',[('none',False),('fixed',False),('fixed',True)])
def test_native_partition_closes_with_original_ensembles(engine,tmp_path,mode,average):
    from betafn import BetaFunction
    from betafn.toolkit_analysis import make_joint_configuration,run_joint_analysis
    from betafn.native_error_flow import continuum_source_partition
    from betafn._analysis_engine.lambda_parameter import ContinuumBetaFunctions
    bf=BetaFunction(nf=4);bf.iv_fits={};bf.avg_data={};bf.data={}
    bf.infinite_volume.model=SimpleNamespace(evaluate=lambda _,p:p)
    model=engine.CompactifiedPolynomialModel(degree=5,pole_scale=8.)
    theory=engine.PerturbativeBetaFunction(4).coefficients
    volume='l32l32l32t64'
    for j,x in enumerate(np.linspace(1.,18.,14)):
        bare=f'{j+7}p00';g={};b={}
        for t in (3.,4.,5.):
            g[str(t)]=gv.gvar(x,.00001)
            y=model.evaluate(np.array([x]),theory,np.array([.5,.4,.3]))[0]+.01/t
            b[str(t)]=gv.gvar(y,.001)
        bf.iv_fits[bare]={'g2':{'wilson':{'c':g}},'beta':{'wilson':{'c':b}}}
        bf.avg_data[bare]={volume:{'0p001':{'wilson':{'g2_c':g,'beta_c':b}},
            # Synthetic massless rows deliberately repeat ancestry.
            '0p00':{'wilson':{'g2_c':g,'beta_c':b}}}}
        bf.data[bare]={volume:{'0p001':{}}}
    config=make_joint_configuration(engine,windows=((3,5),),time_spacing=1.,
        prior_mode=mode,operators=('c',),coupling_errors=False,cutoff_coupling_powers=(0,),
        degrees=(5,6) if average else (5,),model_averaging=average)
    result=run_joint_analysis(bf,engine,config,flow='wilson',operators=('c',),couplings=tuple(bf.iv_fits))
    functions=ContinuumBetaFunctions.from_joint(result,uv_region='all',minimum_uv_loops=2)
    partition=continuum_source_partition(result,functions,bf,tmp_path)
    partition.check(functions)
    assert len([g for g in partition.groups if g.kind=='ensemble'])==14
    assert all(g.attribute('mass')!='0p00' for g in partition.groups if g.kind=='ensemble')
    assert (tmp_path/'continuum_source_partition.npz').is_file()
    # Lambda-only source accounting needs no physical/chiral scale or alpha_s.
    from betafn._analysis_engine import lambda_parameter as lp
    from betafn.lambda_source_budget import lambda_source_breakdown
    normalization=lp.LambdaParameter(blind=lp.PersistentBlind.open_or_create(tmp_path/'synthetic.blind'),
        beta=lp.BetaCombination(ultraviolet_region='all',observable='c')).run(functions)
    breakdown=lambda_source_breakdown(normalization,partition)
    total=sum(row['relative_variance'] for row in breakdown['sources'])
    assert total==pytest.approx(normalization.fractional_error**2,rel=2e-5)
    assert sum(row['propagated_variance_share_percent'] for row in breakdown['sources'])==pytest.approx(100.)
    prior=sum(row['relative_variance'] for row in breakdown['sources'] if row['category']=='coefficient prior')
    assert prior==0 if mode=='none' else prior>0


def test_full_graph_renders_and_closes(engine,tmp_path):
    from betafn.synthetic_scale_fixture import example
    from betafn._analysis_engine import lambda_parameter as lp
    from betafn._analysis_engine.strong_coupling import StrongCouplingAnalysis
    from betafn._analysis_engine.strong_coupling.graph import ContinuumSourcePartition,SourceGroup
    from betafn._analysis_engine.fitting.source_covariance import source_covariance
    from betafn.native_error_flow import write_alpha_error_flow
    functions,configuration,_=example(tmp_path)
    scale=configuration.run(functions)
    normalization=lp.LambdaParameter(blind=lp.PersistentBlind.open_or_create(tmp_path/'synthetic.blind')).run(functions)
    alpha=StrongCouplingAnalysis(perturbative_uncertainty=False).run(normalization,scale)
    values=functions.coordinates()
    group=SourceGroup('ensemble/20p0/l32l32l32t64/0p00','synthetic ensemble','ensemble',
        (('bare coupling','20p0'),('volume','l32l32l32t64'),('mass','0p00')))
    partition=ContinuumSourcePartition((group,),np.array([source_covariance(values)]),np.asarray(gv.mean(values)))
    graph=write_alpha_error_flow(alpha,normalization,scale,partition,tmp_path,show=False,usetex=False)
    assert (tmp_path/'alpha_s_error_flow_blinded.pdf').is_file()
    assert sum(e.allocation for e in graph.children('alpha'))==pytest.approx(graph.total_variance)
    assert any(n.kind=='ensemble' for n in graph.nodes)
