"""Bounded algebra/ancestry/diagnostic checks; never use production data or blinds."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import json

import gvar as gv
import numpy as np
import pytest


def test_singleton_covariance_does_not_walk_unrelated_store():
    from betafn._analysis_engine.core.uncertainty import _variances,paired_moments,standard_deviations
    f=gv.gvar_factory()
    unused=f(np.zeros(600),np.eye(600)+.1)
    selected=f([1.,2.,3.],[.1,.2,.3])
    class Store:
        calls=0
        def __len__(self):return len(selected[0].cov)
        def blockid(self,index):return selected[0].cov.blockid(index)
        def dot(self,*a):pytest.fail('Full-store covariance dot')
        def masked_dot(self,*a):pytest.fail('Quadratic masked_dot over singleton primaries')
        def expval(self,vector):
            # One stored diagonal element per used singleton primary; never the
            # unrelated 600-primary block.
            self.calls+=1
            index=np.asarray(vector.indices())
            assert len(index)==1 and index[0]>=600
            return selected[0].cov.expval(vector)
        def masked_mat(self,*a):return selected[0].cov.masked_mat(*a)
    values=[selected[0]+2*selected[1],selected[2]-selected[0]]
    store=Store();actual=_variances(store,values)
    np.testing.assert_allclose(actual,gv.sdev(values)**2,rtol=1e-14)
    assert store.calls==3
    left=np.array([selected[0]+unused[1],selected[1]],object)
    right=np.array([3*selected[0]-unused[1],selected[2]],object)
    a,b,c=paired_moments(left,right)
    for i in range(2):
        C=gv.evalcov([left[i],right[i]])
        np.testing.assert_allclose([a[i],b[i],c[i]],[C[0,0],C[1,1],C[0,1]],rtol=1e-13)
    many=[values[0]]*600
    np.testing.assert_allclose(standard_deviations([many])[0],gv.sdev(many),rtol=1e-13)


@pytest.mark.parametrize('outside',[False,True])
def test_eb_row_contraction_matches_explicit_full_matrix(outside):
    from betafn._analysis_engine.fitting.empirical_bayes import Linearization,_OneRowLinearization,_row_basis
    rng=np.random.default_rng(52);n=80
    A=rng.normal(size=(n,12));C=np.eye(n)+A@A.T
    state=Linearization(rng.normal(size=(n,4)),rng.normal(size=(n,2)),rng.normal(size=n),C)
    basis=_row_basis(state);i=19
    row=C[i]+rng.normal(size=n)*1e-4
    modified=C.copy();modified[i]=row;modified[:,i]=row
    shifted=_OneRowLinearization(state.prior,state.flat,state.residual,C,i,row,basis)
    projection=(rng.normal(size=(3,n)) if outside else rng.normal(size=(3,7))@np.vstack((basis.q.T,np.eye(n)[i])))
    np.testing.assert_allclose(shifted.covariance_contraction(projection),projection@modified@projection.T,rtol=3e-12,atol=1e-10)


def test_parameter_records_reuse_original_moments(tmp_path,monkeypatch):
    from betafn.synthetic_scale_fixture import example
    from betafn._analysis_engine.core.uncertainty import standard_deviations
    functions,cfg,_=example(tmp_path);result=cfg.run(functions)
    member=result.central.members[0]
    source=member.to_record()
    expected=gv.evalcov([member.t0_fm2,member.smearing_radius_fm])
    np.testing.assert_allclose(source['smearing_radius_fm']['covariance'][0][0],expected[1,1],rtol=2e-12)
    first=result.central.to_record()
    first['members'][0]['plan']['low_fm2']=-1
    assert result.central.to_record()['members'][0]['plan']['low_fm2']>0
    extra=gv.gvar_factory(member.t0_fm2.cov)(0.,.0001)
    altered=replace(member,t0_fm2=member.t0_fm2+extra)
    assert altered.to_record()['t0_fm2']['sdev'][0]==pytest.approx(gv.sdev(altered.t0_fm2))
    monkeypatch.setattr('betafn._analysis_engine.chiral_scale.averaging.record',lambda *_:pytest.fail('Repeated source covariance'))
    result.central.to_record();result.central.report();member.to_record();member.report()
    from betafn.toolkit_chiral_bridge import write_chiral_outputs
    write_chiral_outputs(result,tmp_path/'outputs')
    assert json.loads((tmp_path/'outputs/chiral_scale_analysis.json').read_text())['central']['members']


def test_physical_display_matches_full_gvar_continuation(tmp_path,monkeypatch):
    from betafn.synthetic_scale_fixture import example
    from betafn.presentation_plots import _physical_continuation
    functions,cfg,_=example(tmp_path);result=cfg.run(functions);member=result.central.members[0]
    reference=_physical_continuation(result,member,points=24,numeric=False)
    actual=_physical_continuation(result,member,points=24)
    assert actual['numeric_display_only']
    for key in ('times','massless_times','massless'):
        np.testing.assert_allclose(actual[key],reference[key],rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(actual['physical'],gv.mean(reference['physical']),rtol=2e-11,atol=1e-12)
    np.testing.assert_allclose(actual['physical_sd'],gv.sdev(reference['physical']),rtol=2e-8,atol=1e-12)
    np.testing.assert_allclose(actual['massless_sd'],gv.sdev(reference['massless_prediction']),rtol=2e-8,atol=1e-12)
    names=('t0_physical','t0_chiral','ratio')
    np.testing.assert_allclose(gv.mean([actual[k] for k in names]),gv.mean([reference[k] for k in names]),rtol=1e-11)
    np.testing.assert_allclose(gv.evalcov([actual[k] for k in names]),gv.evalcov([reference[k] for k in names]),rtol=2e-8,atol=1e-16)
    assert result.continuum is functions and member.t0_fm2 is result.central.members[0].t0_fm2
    from betafn.physical_plot_moments import PhysicalPlotMoments
    monkeypatch.setattr(PhysicalPlotMoments,'__init__',lambda *a:pytest.fail('Repeated display covariance contraction'))
    again=_physical_continuation(result,member,points=24)
    np.testing.assert_array_equal(again['physical_sd'],actual['physical_sd'])
    assert not again['physical'].flags.writeable


def test_recorder_reuses_exact_export_and_caches_cell_identity(tmp_path,monkeypatch):
    from betafn.run_records import RunRecorder
    import hashlib
    notebook=tmp_path/'notebook.ipynb'
    notebook.write_text(json.dumps(dict(cells=[dict(cell_type='code',id='example',source=['x=1'])])))
    recorder=RunRecorder(notebook);assert recorder.identify('x=1')=='example'
    del recorder._cell_ids  # recorder constructed before this helper upgrade
    assert recorder.identify('x=1')=='example'
    notebook.write_text('not JSON')
    assert recorder.identify('x=1')=='example'
    exported=tmp_path/'analysis.json';exported.write_text('{"synthetic":true}')
    result=NS(save=lambda *_:pytest.fail('Duplicate physical-scale serialization'))
    ns=dict(RECORD_NOTEBOOK_RUNS=True,RUN_RECORD_ROOT=tmp_path/'records',chiral_result=result,
            _chiral_exported_result=result,_chiral_exported_path=exported,
            _chiral_exported_sha256=hashlib.sha256(exported.read_bytes()).hexdigest())
    recorder.begin(ns,'toolkit-chiral-cell','done()');recorder.end(ns,'toolkit-chiral-cell','done()')
    r=json.loads((recorder.root/'run.json').read_text())
    saved=json.loads(Path(r['stages']['toolkit-chiral-cell']['path']).read_text())
    assert saved['export_reused'] and r['cells'][0]['recording_seconds']>=0
    copied=Path(saved['physical_scale']['path']);assert copied.read_bytes()==exported.read_bytes()
    exported.write_text('changed');assert copied.read_text()=='{"synthetic":true}'


def test_diagnostic_figures_are_displayed_before_later_figures_finish(tmp_path,monkeypatch):
    from betafn.toolkit_chiral_bridge import write_chiral_intermediate_plots
    from betafn import _analysis_engine as engine
    import matplotlib.pyplot as plt
    shown=[]
    monkeypatch.setattr('IPython.display.display',lambda image:shown.append(image))
    class Matching:
        def __init__(self,**kwargs):pass
        def render(self,*a,**kw):return NS(figures={'first':plt.figure()})
    class Candidates:
        def __init__(self,**kwargs):pass
        def render(self,*a,**kw):
            assert len(shown)==1
            assert (tmp_path/'chiral_physical_matching_candidate_1.png').is_file()
            return plt.figure()
    class Scenarios:
        def __init__(self,**kwargs):pass
        def render(self,*a,**kw):assert len(shown)==2;return plt.figure()
    monkeypatch.setattr(engine,'ChiralScaleMatching',Matching)
    monkeypatch.setattr(engine,'ChiralScaleCandidates',Candidates)
    monkeypatch.setattr(engine,'ChiralScaleScenarios',Scenarios)
    source=NS(central=NS(members=(object(),)),scale_variations=())
    files=write_chiral_intermediate_plots(source,tmp_path,show=True,usetex=False)
    assert len(shown)==3 and len(files)==3


def test_performance_compatibility_accepts_only_reviewed_byte_digests(monkeypatch):
    from betafn import chiral_scale_cache as cache
    path='_analysis_engine/core/uncertainty.py'
    review={path:dict(scientific_sha256='original',equivalent_sha256=['original','tested-optimization'])}
    monkeypatch.setattr(cache,'_equivalent_implementation_hashes',lambda:review)
    base=dict(schema=2,configuration={},implementation={path:'original'})
    tested=dict(base,implementation={path:'tested-optimization'})
    unknown=dict(base,implementation={path:'later-unreviewed-edit'})
    assert cache._comparison_contract(base)==cache._comparison_contract(tested)
    assert cache._comparison_contract(base)!=cache._comparison_contract(unknown)
