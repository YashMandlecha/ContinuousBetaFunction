from dataclasses import replace
from pathlib import Path
import gvar as gv
import numpy as np
import pytest


def fixture(tmp_path):
    from betafn.toolkit_support import load_analysis_engine, load_rundec
    load_analysis_engine();load_rundec('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages')
    from betafn.synthetic_scale_fixture import example
    from betafn._analysis_engine import lambda_parameter as lp
    from betafn._analysis_engine.strong_coupling.graph import ContinuumSourcePartition,SourceGroup
    from betafn._analysis_engine.fitting.source_covariance import source_covariance
    from betafn.statistical_budget import PhysicalSourceCovariance
    f,c,_=example(tmp_path)
    plan=c.model.reference_plan
    c=replace(c,verbosity=0,model=replace(c.model,plans=(plan,replace(plan,low_fm2=.010)),prior_probabilities=(1.,1.)))
    scale=c.run(f)
    coordinates=f.coordinates();C=source_covariance(coordinates)
    partition=ContinuumSourcePartition((SourceGroup('MC','Massless data','ensemble'),SourceGroup('prior','Continuum prior','model-prior')),
                                      np.array([.7*C,.3*C]),np.asarray(gv.mean(coordinates)))
    p=scale.physical;v=(*p.spacings_fm,*(x for row in p.couplings for x in row));C=source_covariance(v)
    physical=PhysicalSourceCovariance(('Physical MC','Calibration'),('statistical','external'),np.array([.8*C,.2*C]),np.asarray(gv.mean(v)))
    n=lp.LambdaParameter(blind=lp.PersistentBlind.open_or_create(tmp_path/'synthetic.blind')).run(f)
    return n,scale,partition,physical


def test_complete_statistical_mixture_and_cross_covariance(tmp_path):
    from betafn._analysis_engine.strong_coupling import StrongCouplingInputs
    from betafn.statistical_budget import joint_input_source_components,scalar_source_summary
    from betafn.full_strong_coupling import run_full_strong_coupling
    n,s,p,physical=fixture(tmp_path)
    inputs=StrongCouplingInputs.from_results(n,s.central,provenance=('synthetic',))
    parts,_=joint_input_source_components(n,s,p,inputs,physical_sources=physical)
    C=sum(np.asarray(piece.covariance) for piece in parts)
    np.testing.assert_allclose(C,__import__('betafn._analysis_engine.strong_coupling.api',fromlist=['_covariance'])._covariance(inputs.values),rtol=2e-5,atol=1e-18)
    assert parts[0].covariance[0][1] != 0  # shared Lambda-scale covariance is retained
    assert next(piece for piece in parts if piece.name=='Chiral-scale between-model spread').category=='model'
    # Mixture statistical variance is E[Var(T|model)], not Var(E[T|model]).
    from betafn._analysis_engine.strong_coupling.graph import _Linear,_sparse
    m=s.central.members
    weighted=sum(w*t.t0_fm2 for w,t in zip(s.central.weights,m))
    assert gv.var(weighted) <= s.central.within_model_sd_fm2**2*(1+1e-9)
    r=run_full_strong_coupling(n,s,continuum_partition=p,physical_sources=physical,
                              perturbative_uncertainty=False,verbosity=0)
    b=r.budget.to_record()
    stats=scalar_source_summary(r.alpha_s_mz.value,parts,b['jacobian'],label='alpha5')
    assert stats['statistical_sd']>0
    assert stats['statistical_sd']<stats['propagated_sd']
    assert sum(t['variance'] for t in stats['sources'])==pytest.approx(gv.var(r.alpha_s_mz.value))
    with pytest.raises(ValueError,match='partition'):
        joint_input_source_components(n,s,p,inputs,physical_sources=replace(physical,covariances=.9*physical.covariances))
    from betafn.final_error_budgets import alpha_error_budget
    _,record=alpha_error_budget(r,None,tmp_path/'budget',show=False)
    assert record['statistical_source_partition_complete']
    assert record['statistical_sd']==pytest.approx(stats['statistical_sd'])


def test_actual_projection_calibration_mode_is_separate(tmp_path):
    from betafn.synthetic_scale_fixture import example
    from betafn._analysis_engine.chiral_scale import MasslessBeta,PhysicalFlowProjection
    from betafn.statistical_budget import physical_projection_sources
    from types import SimpleNamespace
    from betafn.toolkit_support import load_analysis_engine
    load_analysis_engine()
    f,_,_=example(tmp_path)
    root=Path(__file__).parent/'physical_point_projection'
    data=PhysicalFlowProjection(root/'physical-channels.npz',root/'physical-channels.json')
    physical=data.load(MasslessBeta.from_continuum(f))
    scale=SimpleNamespace(physical=physical,configuration=SimpleNamespace(data=data))
    split=physical_projection_sources(scale)
    assert split.categories==('statistical','external')
    assert split.limitations and np.linalg.matrix_rank(split.covariances[1])==1
    np.testing.assert_allclose(split.covariances.sum(0),gv.evalcov((*physical.spacings_fm,*(x for r in physical.couplings for x in r))),rtol=1e-9,atol=1e-16)


def test_covariance_preserving_cache_invalidates_changed_beta(tmp_path):
    from betafn.chiral_scale_cache import save_chiral_cache,load_chiral_cache
    from betafn._analysis_engine import lambda_parameter as lp
    from betafn._analysis_engine.strong_coupling import StrongCouplingInputs
    from betafn.statistical_budget import joint_input_source_components
    n,s,p,physical=fixture(tmp_path)
    record=save_chiral_cache(s,tmp_path/'cache',partition=p)
    restored=load_chiral_cache(s.configuration,s.continuum,tmp_path/'cache',partition=p)
    assert restored is not None and restored.continuum is not s.continuum
    nn=n.configuration.run(restored.continuum)
    np.testing.assert_allclose(gv.evalcov([nn.value('MSbar').value,restored.t0_fm2]),
                               gv.evalcov([n.value('MSbar').value,s.t0_fm2]),rtol=2e-5,atol=1e-16)
    inp=StrongCouplingInputs.from_results(nn,restored.central,provenance=('cached synthetic',))
    parts,_=joint_input_source_components(nn,restored,p,inp,physical_sources=physical)
    np.testing.assert_allclose(sum(np.asarray(x.covariance) for x in parts),__import__('betafn._analysis_engine.strong_coupling.api',fromlist=['_covariance'])._covariance(inp.values),rtol=2e-5,atol=1e-18)
    f=s.continuum;curve=f.curves[0];member=curve.members[0]
    changed=replace(f,curves=(replace(curve,members=(replace(member,parameters=(member.parameters[0]*1.01,)),)),*f.curves[1:]))
    assert load_chiral_cache(s.configuration,changed,tmp_path/'cache') is None
    assert load_chiral_cache(replace(s.configuration,beta_extension=17.),f,tmp_path/'cache') is None


def test_legacy_cache_survives_reporting_changes_but_rejects_scientific_changes(tmp_path,monkeypatch):
    import json
    from betafn import chiral_scale_cache as cache
    from betafn._analysis_engine.fitting.source_covariance import source_covariance
    _,s,p,_=fixture(tmp_path)
    record_path=cache.save_chiral_cache(s,tmp_path/'cache',partition=p)
    record=json.loads(record_path.read_text())
    # Reproduce the original v1 key, including unrelated modules. Arrays and
    # the jointly stored scale/continuum responses are exactly those saved.
    record['contract']['schema']=1
    record['contract']['implementation'].update({name:'previous-reporting-code'
        for name in cache._NON_FIT_IMPLEMENTATION})
    record['contract']['implementation']['_analysis_engine/plotting/figure.py']='previous-plot'
    record['fingerprint']=cache._contract_digest(record['contract'])
    legacy=record_path.parent.with_name(record['fingerprint'])
    record_path.parent.rename(legacy)
    (legacy/'record.json').write_text(json.dumps(record))
    info={}
    loaded=cache.load_chiral_cache(s.configuration,s.continuum,tmp_path/'cache',partition=p,diagnostics=info)
    assert loaded is not None and info['status']=='hit' and info['legacy_dependency_key']
    assert info['record']==str(legacy/'record.json')
    def joint_values(result):
        return (*result.continuum.coordinates(),result.t0_fm2,*result.central.members[0].parameters)
    np.testing.assert_allclose(source_covariance(joint_values(loaded)),source_covariance(joint_values(s)),
                               rtol=2e-5,atol=1e-16)
    functions=s.continuum;curve=functions.curves[0];member=curve.members[0]
    changed=replace(functions,curves=(replace(curve,members=(replace(member,
        parameters=(member.parameters[0]*1.01,)),)),*functions.curves[1:]))
    assert cache.load_chiral_cache(s.configuration,changed,tmp_path/'cache',diagnostics=info) is None
    assert 'curves' in info['candidates'][0]['changed_sections']
    assert cache.load_chiral_cache(replace(s.configuration,beta_extension=17.),functions,
                                 tmp_path/'cache',partition=p,diagnostics=info) is None
    assert 'configuration' in info['candidates'][0]['changed_sections']
    from betafn._analysis_engine.strong_coupling.graph import ContinuumSourcePartition
    changed_partition=ContinuumSourcePartition(p.groups,np.array([.6,.4])[:,None,None]
        *p.covariances.sum(axis=0),p.mean)
    assert cache.load_chiral_cache(s.configuration,functions,tmp_path/'cache',
        partition=changed_partition,diagnostics=info) is None
    assert 'source_partition' in info['candidates'][0]['changed_sections']
    hashes=cache._implementation_hashes()
    monkeypatch.setattr(cache,'_implementation_hashes',lambda:{**hashes,'scientific-model.py':'changed'})
    assert cache.load_chiral_cache(s.configuration,functions,tmp_path/'cache',partition=p,diagnostics=info) is None
    assert 'implementation' in info['candidates'][0]['changed_sections']


def test_analytic_mixture_statistics_are_not_only_weighted_estimator(tmp_path):
    from betafn._analysis_engine.chiral_scale.averaging import _mixture
    from betafn._analysis_engine.strong_coupling import StrongCouplingInputs
    from betafn.statistical_budget import joint_input_source_components
    from betafn._analysis_engine.fitting.source_covariance import source_covariance
    n,s,p,physical=fixture(tmp_path)
    z=s.continuum.coordinates()[0];x=s.physical.spacings_fm[0]
    z=z-gv.mean(z);x=x-gv.mean(x)
    values=(.030+100*z+2*x,.032-50*z+5*x)
    weights=(.25,.75);average,within,between=_mixture(values,weights)
    members=tuple(replace(m,t0_fm2=v) for m,v in zip(s.central.members,values))
    s=replace(s,central=replace(s.central,t0_fm2=average,members=members,weights=weights,
                               within_model_sd_fm2=within,between_model_sd_fm2=between))
    inputs=StrongCouplingInputs.from_results(n,s.central,provenance=('analytic',))
    components,_=joint_input_source_components(n,s,p,inputs,physical_sources=physical)
    variance=sum(np.asarray(c.covariance)[1,1] for c in components if c.category=='statistical')
    expected=(4/float(gv.mean(s.smearing_radius_fm)))**2*(
        .7*(.25*100**2+.75*50**2)*gv.var(z)+.8*(.25*2**2+.75*5**2)*gv.var(x))
    assert variance==pytest.approx(expected,rel=2e-6)
    estimator=sum(w*v for w,v in zip(weights,values))
    assert within**2>gv.var(estimator)
    from betafn.full_strong_coupling import run_full_strong_coupling
    from betafn.analysis_error_flow import alpha_variance_flow
    result=run_full_strong_coupling(n,s,continuum_partition=p,physical_sources=physical,
                                   perturbative_uncertainty=False,verbosity=0)
    flow=alpha_variance_flow(result,n,s,p)
    allocation=flow.allocations()
    stats=sum(allocation[k] for k,node in flow.nodes.items() if node['column']==0 and node['category']=='statistical')
    assert stats*float(gv.mean(result.alpha_s_mz.value))**2==pytest.approx(result.budget.to_record()['category_sd']['statistical']**2)


def test_stale_fit_cannot_be_relabeled_by_changed_controls():
    from betafn.toolkit_support import load_analysis_engine
    from betafn.toolkit_analysis import make_joint_configuration
    from betafn.chiral_scale_cache import require_fitted_configuration
    from types import SimpleNamespace
    engine=load_analysis_engine()
    selected=make_joint_configuration(engine,windows=((3,6),),degrees=(7,),model_averaging=False)
    result=SimpleNamespace(configuration=selected)
    require_fitted_configuration(result,replace(selected,workers=2))
    changed=make_joint_configuration(engine,windows=((3,6),),degrees=(8,),model_averaging=False)
    with pytest.raises(RuntimeError,match='active controls'):
        require_fitted_configuration(result,changed)


def test_cache_mismatch_report_names_the_changed_beta_model(tmp_path):
    """A t0 checkpoint refused after a beta-fit change says what changed, in words."""
    from betafn import chiral_scale_cache as cache
    old={'curves':[{'key':['all','wilson','p'],'domain':[0.7,20.1],
                    'members':[{'bound':{'model':{'arguments':{'degree':7,'pole_scale':8.0}}}}]}],
         'mean':[1.,2.],'covariance':[[1.,0.],[0.,1.]],
         'source_partition':{'groups':[{'kind':'ensemble'}]},'configuration':{'region':'a'},
         'implementation':{'x.py':'1'}}
    new={**old,'curves':[{**old['curves'][0],'domain':[0.7,20.1008],
                          'members':[{'bound':{'model':{'arguments':{'degree':8,'pole_scale':8.0}}}}]}],
         'mean':[1.,2.,3.],'covariance':[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],
         'source_partition':{'groups':[{'kind':'ensemble'},{'kind':'normalization'}]}}
    lines=cache.describe_contract_changes(old,new)
    assert 'beta-function model (all/wilson/p): degree 7 -> 8' in lines
    assert any(l.startswith('measured coupling range') for l in lines)
    assert 'beta-function coefficients: size (2,) -> (3,)' in lines
    assert any('kinds added/removed: normalization' in l for l in lines)
    assert not any(l.startswith(('t0-fit settings','fit code')) for l in lines)
    report=cache.mismatch_report({'candidates':[
        dict(saved='2026-12-20 10:00',details=['older'],changed_sections=['curves']),
        dict(saved='2026-12-22 01:15',details=lines,changed_sections=['curves'])]})
    assert report.splitlines()[0].startswith('Newest saved t0 checkpoint (2026-12-22 01:15)')
    assert 'degree 7 -> 8' in report and '1 older checkpoint' in report
    assert cache.mismatch_report({'candidates':[]}).startswith('No saved t0 checkpoint')
