"""Bounded final-cell checks; no production data, scan or notebook execution."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import importlib
import json
import gvar as gv
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def completed(tmp_path):
    from betafn.test_statistical_budget import fixture
    from betafn.full_strong_coupling import run_full_strong_coupling
    n,s,p,physical=fixture(tmp_path)
    r=run_full_strong_coupling(n,s,continuum_partition=p,physical_sources=physical,
                              perturbative_uncertainty=False,verbosity=0)
    return n,s,p,r


def test_final_handoff_rejects_changed_sources_and_running(completed):
    from betafn.full_strong_coupling import require_current_strong_result
    n,s,_,r=completed
    require_current_strong_result(r,n,s,loops=5,bottom_scale_ratio=1.)
    with pytest.raises(ValueError,match='Running/matching'):
        require_current_strong_result(r,n,s,loops=4)
    for options in (dict(lambda_conversion='asymptotic'), dict(lambda_reference_gev=10.),
                    dict(include_lambda_representation=False)):
        with pytest.raises(ValueError,match='Running/matching'):
            require_current_strong_result(r,n,s,**options)
    old_configuration=replace(r.prediction.configuration)
    object.__delattr__(old_configuration,'lambda_conversion')
    old=replace(r,prediction=replace(r.prediction,configuration=old_configuration))
    with pytest.raises(ValueError,match='Stale running implementation'):
        require_current_strong_result(old,n,s)
    changed=replace(s,central=replace(s.central,t0_fm2=1.01*s.t0_fm2))
    with pytest.raises(ValueError,match='physical scale'):
        require_current_strong_result(r,n,changed)
    # Identical means but a different uncertainty/source response is stale too.
    original=n.value('MSbar')
    extra=gv.gvar_factory(original.value.cov)(0.,.001)
    different=replace(original,value=original.value+extra)
    changed=SimpleNamespace(functions=s.continuum,value=lambda _:different)
    with pytest.raises(ValueError,match='Lambda response'):
        require_current_strong_result(r,changed,s)


def _cell(identifier):
    path=Path(__file__).with_name('nf4_notebook.ipynb')
    if not path.exists():pytest.skip('Private notebook is not part of the shared source distribution')
    return ''.join(next(c for c in json.loads(path.read_text())['cells'] if c.get('id')==identifier)['source'])


def test_final_summary_reuses_audited_metadata_and_cached_lambda(completed,tmp_path,monkeypatch):
    n,s,p,r=completed
    from betafn._analysis_engine.strong_coupling import InputCovarianceComponent
    from betafn.compact_source_budget import CompactSourceSpace
    budget=r.budget.to_record();parts=tuple(InputCovarianceComponent(**item) for item in budget['source_covariances'])
    def forbidden(*args,**kwargs):
        raise AssertionError('Final summary must not reread/rebuild the physical source partition')
    monkeypatch.setattr('betafn.statistical_budget.physical_projection_sources',forbidden)
    ns=dict(ANALYSIS_METHOD='compactified',RUN_ALPHA_S=True,PHYSICAL_SCALE_MODE='chiral_scale',
        _current_alpha_budget=lambda:(budget,parts),strong_result=r,toolkit_lambda={'common':n},
        continuum_sources=p,METHOD_OUTPUT_ROOT=tmp_path,gv=gv,np=np,pd=pd,display=lambda *_:None)
    exec(compile(_cell('final-statistical-results'),'final-statistical-results','exec'),ns)
    first=ns['FINAL_STATISTICAL_SUMMARY']
    assert first['physical_input_limitations']==budget['physical_input_limitations']
    assert first['source_limitations']==budget['source_partition_limitations']
    assert first['alpha5_mz']['statistical_sd']>0
    assert first['execution_timings_seconds']==budget['execution_timings_seconds']
    monkeypatch.setattr(CompactSourceSpace,'responses',forbidden)
    exec(compile(_cell('final-statistical-results'),'final-statistical-results','exec'),ns)
    assert ns['FINAL_STATISTICAL_SUMMARY']==first


def test_presentation_uses_automatic_partition_with_empty_manual_list(completed,tmp_path,monkeypatch):
    n,s,p,r=completed
    from betafn._analysis_engine.strong_coupling import InputCovarianceComponent
    from betafn import toolkit_strong_plots
    budget=r.budget.to_record();parts=tuple(InputCovarianceComponent(**item) for item in budget['source_covariances'])
    calls=[]
    monkeypatch.setattr(importlib,'reload',lambda module:module)
    monkeypatch.setattr(toolkit_strong_plots,'write_strong_intermediate_plots',lambda *a,**kw:calls.append(kw))
    slides=SimpleNamespace(root=tmp_path,style=nullcontext,save=lambda *_:None)
    ns=dict(RUN_PRESENTATION_PLOTS=True,RUN_ALPHA_S=True,PHYSICAL_SCALE_MODE='chiral_scale',
        _current_alpha_budget=lambda:(budget,parts),strong_result=r,chiral_result=s,
        STRONG_SOURCE_COMPONENTS=(),importlib=importlib,presentation_analysis=lambda _:slides)
    exec(compile(_cell('9495948c'),'presentation-cell-18','exec'),ns)
    assert len(calls)==1 and calls[0]['input_components'] is parts
    assert calls[0]['scale_result'] is s
