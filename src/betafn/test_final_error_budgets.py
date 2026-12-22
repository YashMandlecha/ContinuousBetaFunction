import gvar as gv
import numpy as np
import pytest
from betafn.final_error_budgets import write_final_budget


def test_sampling_partition_and_assessed_envelope_close(tmp_path):
    sampling=gv.gvar(0.,.2)
    extra=gv.gvar(0.,.1)
    value=2.+sampling+extra
    table,record=write_final_budget(value,tmp_path,name='synthetic',
        statistical_sources=[sampling],systematics=[dict(name='tested variation',
            relative_sd_percent=5.,provenance='synthetic assessment')],
        unassessed=['volume sensitivity'],show=False)
    stat=table.query("category == 'statistical'").variance.sum()
    remaining=table.query("category == 'unclassified'").variance.sum()
    assert stat==pytest.approx(.04)
    assert remaining==pytest.approx(.01)
    assert record['working_combined_relative_percent']==pytest.approx(100*np.sqrt(.06)/2)
    assert record['complete_physical_systematic_budget'] is False
    assert (tmp_path/'synthetic_statistical_systematic_errors.pdf').is_file()


def test_complete_source_partition_must_close(tmp_path):
    with pytest.raises(ValueError,match='partition'):
        write_final_budget(gv.gvar(1.,.2),tmp_path,name='synthetic',
            source_terms=[dict(name='incomplete',category='statistical',variance=.01)],show=False)


def test_lambda_only_breakdown_plots_blinding_and_closure(tmp_path,monkeypatch):
    from dataclasses import replace
    from pathlib import Path
    from betafn.toolkit_support import load_analysis_engine
    load_analysis_engine(qcdevol_directory=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))
    from betafn.synthetic_scale_fixture import example
    from betafn._analysis_engine import lambda_parameter as lp
    from betafn._analysis_engine.strong_coupling.graph import ContinuumSourcePartition,SourceGroup
    from betafn._analysis_engine.fitting.source_covariance import source_covariance
    from betafn.lambda_source_budget import lambda_source_breakdown,write_lambda_source_budget
    functions,_,_=example(tmp_path)
    normalization=lp.LambdaParameter(blind=lp.PersistentBlind.open_or_create(tmp_path/'synthetic.blind')).run(functions)
    coordinates=functions.coordinates()
    covariance=source_covariance(coordinates)
    groups=(SourceGroup('ensemble/20p00/L32/m0','synthetic ensemble','ensemble',
                (('bare coupling','20p00'),('volume','l32l32l32t64'),('mass','0p00'))),
            SourceGroup('prior','synthetic prior','model-prior'),
            SourceGroup('spread','synthetic spread','model-spread'))
    partition=ContinuumSourcePartition(groups,np.array([.7*covariance,.3*covariance,0*covariance]),
                                      np.asarray(gv.mean(coordinates)))
    breakdown=lambda_source_breakdown(normalization,partition)
    assert [row['propagated_variance_share_percent'] for row in breakdown['sources']]==pytest.approx([70,30,0])
    # Blind-safe percentages must not depend on a multiplicative normalization.
    scaled=replace(normalization,gradient_flow=replace(normalization.gradient_flow,
                                                      value=1.3*normalization.gradient_flow.value))
    other=lambda_source_breakdown(scaled,partition)
    np.testing.assert_allclose(other['source_region_covariance'],breakdown['source_region_covariance'])
    assert other['propagated_relative_sd_percent']==pytest.approx(breakdown['propagated_relative_sd_percent'])
    table,record=write_lambda_source_budget(normalization,partition,tmp_path/'budget',name='lambda_test',
        scheme='GF',breakdown=breakdown,show=False,details='Compactified; synthetic; time spacing=1',
        systematics=[dict(name='mass sensitivity',relative_sd_percent=1.,provenance='synthetic check',covers='mass')])
    assert record['complete_propagated_source_budget']
    assert not record['complete_physical_systematic_budget']
    assert 'Quark-mass extrapolation form' not in record['unassessed']
    assert sum(table.working_variance_share_percent)==pytest.approx(100.)
    assert len(record['regions'])==3
    for stem in ('error_sources.csv','source_by_region.csv','regional_correlations.csv',
                 'statistical_systematic_errors.pdf','all_sources_01.png','regional_errors_and_correlations.pdf'):
        assert (tmp_path/'budget'/f'lambda_test_{stem}').is_file()
    # A stale partition is rejected, never compensated by a residual category.
    broken=replace(partition,covariances=partition.covariances*.9)
    with pytest.raises(ValueError,match='different continuum'):
        lambda_source_breakdown(normalization,broken)
    from betafn.final_error_budgets import lambda_error_budgets
    calls=[]
    def capture(*args,**kwargs):
        calls.append(kwargs)
        return None,None
    monkeypatch.setattr('betafn.lambda_source_budget.write_lambda_source_budget',capture)
    # Complete partition dispatch must not read bf or require physical data.
    outputs=lambda_error_budgets({'common':normalization},None,tmp_path,
                                 partition=partition,show=False,details='synthetic')
    assert len(outputs)==2
    assert {call['scheme'] for call in calls}=={'GF','MSbar'}
    assert calls[0]['breakdown'] is calls[1]['breakdown']


@pytest.mark.parametrize('item',[
    dict(name='guess',relative_sd_percent=-1,provenance='test'),
    dict(name='guess',relative_sd_percent=1,provenance=''),
    dict(name='guess',relative_sd_percent=1,provenance='test',covers='unknown'),
])
def test_invalid_lambda_systematics_reject(item):
    from betafn.lambda_source_budget import _systematic_rows
    with pytest.raises(ValueError):_systematic_rows([item])


def test_lambda_regional_anticorrelations_retained():
    from types import SimpleNamespace
    from betafn._analysis_engine.strong_coupling.graph import ContinuumSourcePartition,SourceGroup
    from betafn.lambda_source_budget import lambda_source_breakdown
    a,b=gv.gvar([0.,0.],[.11,.06])
    integrals=(a+b,-.8*a+.2*b,.1*a-.4*b)
    functions=SimpleNamespace(coordinates=lambda:(a,b),nf=4,nc=3)
    groups=(SourceGroup('ensemble/20','weak ensemble','ensemble',()),
            SourceGroup('ensemble/7','strong ensemble','ensemble',()))
    partition=ContinuumSourcePartition(groups,np.array([[[.11**2,0],[0,0]],[[0,0],[0,.06**2]]]),
                                      np.array([0.,0.]))
    result=SimpleNamespace(functions=functions,gradient_flow=SimpleNamespace(value=1.2*gv.exp(-sum(integrals))),
        regions=tuple(SimpleNamespace(name=str(i),lower=float(i),upper=float(i+1),integral=value)
                      for i,value in enumerate(integrals)),
        regional_covariance=gv.evalcov(integrals),reference_coupling=3.,
        configuration=SimpleNamespace(tolerance=1e-8),integration_steps=1)
    budget=lambda_source_breakdown(result,partition)
    assert budget['regional_correlation'][0][1]<0
    assert budget['propagated_relative_sd_percent']==pytest.approx(100*np.sqrt(.3**2*.11**2+.8**2*.06**2))
    assert budget['propagated_relative_sd_percent']<np.linalg.norm([row['relative_sd_percent'] for row in budget['regions']])
    assert sum(row['propagated_variance_share_percent'] for row in budget['sources'])==pytest.approx(100.)
    assert any(row['covariance_allocation_percent']<0 for row in budget['regions'])


def test_lambda_budget_with_one_loop_normalization_numerics(tmp_path):
    """One-loop normalization adds 'normalization' source groups; they must be drawn and summed."""
    from pathlib import Path
    import pandas as pd
    from betafn.toolkit_support import load_analysis_engine
    load_analysis_engine(qcdevol_directory=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol'))
    from betafn.synthetic_scale_fixture import example
    from betafn._analysis_engine import lambda_parameter as lp
    from betafn._analysis_engine.strong_coupling.graph import ContinuumSourcePartition,SourceGroup
    from betafn._analysis_engine.fitting.source_covariance import source_covariance
    from betafn.lambda_source_budget import lambda_source_breakdown,write_lambda_source_budget
    functions,_,_=example(tmp_path)
    normalization=lp.LambdaParameter(blind=lp.PersistentBlind.open_or_create(tmp_path/'synthetic.blind')).run(functions)
    coordinates=functions.coordinates()
    covariance=source_covariance(coordinates)
    groups=(SourceGroup('ensemble/20p00/L32/m0','synthetic ensemble','ensemble',
                (('bare coupling','20p00'),('volume','l32l32l32t64'),('mass','0p00'))),
            SourceGroup('prior','synthetic prior','model-prior'),
            SourceGroup('one-loop/scramble-0','one-loop divisor numerics','normalization'))
    partition=ContinuumSourcePartition(groups,np.array([.6*covariance,.3*covariance,.1*covariance]),
                                      np.asarray(gv.mean(coordinates)))
    breakdown=lambda_source_breakdown(normalization,partition)
    table,record=write_lambda_source_budget(normalization,partition,tmp_path/'budget',name='lambda_oln',
        scheme='GF',breakdown=breakdown,show=False,details='synthetic')
    assert set(table.category)=={'statistical','coefficient prior','normalization numerics'}
    categories=pd.read_csv(tmp_path/'budget'/'lambda_oln_error_categories.csv')
    assert 'normalization numerics' in set(categories.category)
    # The category table now covers every source: its variances sum to the propagated variance.
    assert ((categories.relative_sd_percent/100)**2).sum()==pytest.approx(record['propagated_relative_variance'])
    assert sum(table.working_variance_share_percent)==pytest.approx(100.)
    assert (tmp_path/'budget'/'lambda_oln_statistical_systematic_errors.pdf').is_file()
