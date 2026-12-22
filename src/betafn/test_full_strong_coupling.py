"""Bounded synthetic checks of the optional final-stage connections."""
import importlib.util
from pathlib import Path
import numpy as np
import gvar as gv
import pytest
from betafn.toolkit_support import load_toolkit, load_rundec

ROOT=Path('/Users/yaman/Downloads/GradientFlowRGToolkit')
QCD=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages')

@pytest.fixture(scope='module', autouse=True)
def reference():
    load_toolkit(ROOT,QCD/'qcdevol')
    load_rundec(QCD)

def test_shared_scale_cancellation():
    from betafn._analysis_engine.strong_coupling import StrongCouplingInputs, SmearingRadius
    from betafn._analysis_engine.lambda_parameter import BlindedValue
    from betafn.full_strong_coupling import RunDecStrongCouplingCalculation
    shared=gv.gvar(1.,.02)
    inputs=StrongCouplingInputs(BlindedValue(.5*shared,'MSbar','synthetic','sqrt(8t0)'),
        SmearingRadius(.4*shared,'sqrt(8*t0)'),'sqrt(8*t0)',gv.gvar(4.195,.014),
        provenance=('Synthetic common multiplicative scale',))
    result=RunDecStrongCouplingCalculation().run(inputs)
    assert abs(result.alpha_s_mz.value.deriv(shared))<1e-9
    budget=result.error_budget().to_record()
    assert sum(t['variance'] for t in budget['input_terms'])==pytest.approx(budget['input_variance'],abs=1e-18)
    assert 'rundec' in result.to_record()['backend']


def test_threshold_display_keeps_matching_variations_at_common_scale():
    from types import SimpleNamespace
    from betafn._analysis_engine.strong_coupling import (
        StrongCouplingInputs, SmearingRadius, InputCovarianceComponent,
    )
    from betafn._analysis_engine.lambda_parameter import BlindedValue
    from betafn.full_strong_coupling import RunDecStrongCouplingCalculation
    from betafn.toolkit_strong_plots import _bottom_matching_summary

    inputs=StrongCouplingInputs(BlindedValue(gv.gvar(.8,.02),'MSbar','synthetic','sqrt(8t0)'),
        SmearingRadius(gv.gvar(.48,.003),'sqrt(8*t0)'),'sqrt(8*t0)',gv.gvar(4.195,.014),
        provenance=('Synthetic threshold-display fixture',))
    prediction=RunDecStrongCouplingCalculation().run(inputs)
    result=SimpleNamespace(prediction=prediction,
        budget=SimpleNamespace(to_record=lambda:dict(perturbative_diagnostics={'enabled':True})))
    covariance=np.asarray(inputs.to_record()['covariance'])
    components=(InputCovarianceComponent('sampling','statistical',.7*covariance),
                InputCovarianceComponent('remaining','other',.3*covariance))
    scale=SimpleNamespace(scale_variations=((1.5,SimpleNamespace(smearing_radius_fm=.49)),
                                            (3.,SimpleNamespace(smearing_radius_fm=.475))))
    rows=_bottom_matching_summary(result,scale_result=scale,input_components=components)
    for row in rows:
        assert row['mean']==pytest.approx(gv.mean(prediction.value(row['quantity']).value),rel=1e-12)
        assert row['propagated_sd']==pytest.approx(gv.sdev(prediction.value(row['quantity']).value),rel=1e-6)
        assert row['statistical_sd']**2==pytest.approx(.7*row['propagated_sd']**2)
        assert row['other_input_sd']**2==pytest.approx(.3*row['propagated_sd']**2)
        assert row['assessed_systematic']==pytest.approx(np.hypot(row['sftx_systematic'],row['perturbative_systematic']))
    assert rows[0]['perturbative_systematic']==0.
    assert max(row['perturbative_systematic'] for row in rows[3:]) < .01


def test_bundled_massive_energy_table_is_verified_and_available_to_chiral_bridge(tmp_path):
    from betafn._analysis_engine.chiral_scale.api import EnergyCoefficients
    from betafn._analysis_engine.theory.flow_energy import HARLANDER_MASON_SHA256
    from betafn.toolkit_chiral_bridge import make_chiral_analysis
    from betafn.synthetic_scale_fixture import example
    coefficients=EnergyCoefficients.bundled()
    assert coefficients.sha256==HARLANDER_MASON_SHA256
    assert any('Harlander' in item for item in coefficients.provenance)
    _,original,_=example(tmp_path)
    plan=dict(original.model.reference_plan.__dict__)
    plan['mass_order']=2
    configuration=make_chiral_analysis(projection_npz=tmp_path/'physical.npz',
        projection_json=tmp_path/'physical.json',candidate_specs=(plan,),model_priors=(1.,),
        average=False,coefficient_table=None,verbosity=0)
    assert configuration.coefficients.sha256==HARLANDER_MASON_SHA256


def test_supplied_physical_projection_loads_with_joint_covariance(tmp_path):
    import hashlib
    from betafn._analysis_engine.chiral_scale.api import MasslessBeta
    from betafn._analysis_engine.chiral_scale.analysis import PhysicalFlowProjection
    from betafn.synthetic_scale_fixture import example
    root=Path(__file__).parent/'physical_point_projection'
    expected={'physical-channels.npz':'f6f0c16613b05aeec314bba4f68d9c0edbba12872a4cd556a634c5adf2ed75f8',
              'physical-channels.json':'d99f6bb4e664f36f728d857222259533e7c1c06afd38dcdb8b29eb03199e746b'}
    for name,digest in expected.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    functions,_,_=example(tmp_path)
    beta=MasslessBeta.from_continuum(functions,flow='wilson',observable='common')
    physical=PhysicalFlowProjection(root/'physical-channels.npz',
                                    root/'physical-channels.json').load(beta)
    assert len(physical.ensembles)==4 and len(physical.times_fm2)==10
    assert physical.convention.channel=='symanzik/s/0.025'
    assert 'not measured' in physical.limitations[0]
    assert abs(gv.cov(physical.couplings[0][0],physical.couplings[0][1]))>0


def test_chiral_slide_scan_matches_reference_grid(tmp_path):
    import json
    from betafn.synthetic_scale_fixture import example
    from betafn.toolkit_chiral_bridge import make_chiral_slide_scan

    _, production, _ = example(tmp_path)
    scan = make_chiral_slide_scan(production, workers=1)
    plans = scan.model.plans
    assert len(set(plans)) == 27
    assert {(p.cutoff, p.cutoff_degree) for p in plans} == {('free', 2), ('free2log1', 3), ('free2log2', 3)}
    assert {p.power_family for p in plans} == {'D4mix', 'D4mixD6', 'D4mixD6D8'}
    assert {(p.low_fm2, p.high_fm2) for p in plans} == {(.008, .020), (.012, .020), (.016, .020)}
    assert scan.scale_variations == (1.5, 3.)
    assert all(p.xi == 2. and p.spacings == 4 for p in plans)
    np.testing.assert_allclose(scan.model.prior_probabilities, np.full(27, 1/27))
    assert len(production.model.plans) == 1 and scan.data is production.data

    projection = Path(__file__).parent/'physical_point_projection/physical-channels.json'
    times = np.asarray(json.loads(projection.read_text())['times_fm2'])
    power_columns = {'D4mix': 2, 'D4mixD6': 3, 'D4mixD6D8': 4}
    rejected = []
    for plan in plans:
        nt = np.count_nonzero((times >= plan.low_fm2) & (times <= plan.high_fm2))
        cutoff_columns = 2*nt + {'free': 0, 'free2log1': 2, 'free2log2': 3}[plan.cutoff]
        dof = plan.spacings*nt - (1 + power_columns[plan.power_family] + cutoff_columns)
        if dof < scan.model.minimum_residual_dof:
            rejected.append((plan.low_fm2, plan.cutoff, plan.power_family))
    assert len(rejected) == 5 and all(low == .016 for low, _, _ in rejected)


def test_chiral_pilot_covariance_symmetrizes_roundoff_only():
    from betafn._analysis_engine.chiral_scale.averaging import _symmetric_source_covariance
    from betafn._analysis_engine.chiral_scale.api import ChiralScaleError
    rounded=np.array([[1.,2e-15],[0.,4.]])
    result=_symmetric_source_covariance(rounded)
    np.testing.assert_array_equal(result,result.T)
    assert result[0,1]==pytest.approx(1e-15)
    with pytest.raises(ChiralScaleError,match='material asymmetry'):
        _symmetric_source_covariance(np.array([[1.,1e-4],[0.,4.]]))


def test_model_average_live_handoff_and_reuse(tmp_path):
    """Two small physical fits: preserve mixture variance and Lambda ancestry."""
    import json
    from dataclasses import replace
    from betafn.synthetic_scale_fixture import example
    from betafn.toolkit_chiral_bridge import (
        compatible_chiral_result, require_chiral_model_average, write_chiral_outputs,
    )
    from betafn.full_strong_coupling import run_full_strong_coupling
    from betafn._analysis_engine import lambda_parameter as lp

    functions, original, _ = example(tmp_path)
    plan = original.model.reference_plan
    configuration = replace(original, verbosity=0, model=replace(
        original.model, plans=(plan, replace(plan, low_fm2=.010)),
        prior_probabilities=(1., 1.)))
    scale = configuration.run(functions)
    assert require_chiral_model_average(configuration, functions, scale) is scale
    assert len(scale.central.members) == 2
    assert gv.var(scale.t0_fm2) == pytest.approx(
        scale.central.within_model_sd_fm2**2 + scale.central.between_model_sd_fm2**2)
    # Runtime scheduling differs, but no numerical inputs do: reuse the same GVars.
    assert compatible_chiral_result(replace(configuration, workers=2, verbosity=1),
                                    functions, scale) is scale
    assert compatible_chiral_result(configuration, replace(functions), scale) is None
    assert compatible_chiral_result(original, functions, scale) is None
    assert compatible_chiral_result(configuration, functions, replace(scale, physical=None)) is None
    with pytest.raises(RuntimeError, match='model average'):
        require_chiral_model_average(original, functions, scale)
    metadata = tmp_path/'physical.json'
    previous = metadata.read_bytes()
    metadata.write_bytes(previous + b'\n')
    assert compatible_chiral_result(configuration, functions, scale) is None
    metadata.write_bytes(previous)

    write_chiral_outputs(scale, tmp_path/'scale')
    saved = json.loads((tmp_path/'scale/chiral_scale_analysis.json').read_text())
    assert len(saved['central']['members']) == 2 and saved['scale_variations'] == []
    normalization = lp.LambdaParameter(blind=lp.PersistentBlind.open_or_create(
        tmp_path/'synthetic.blind')).run(functions)
    result = run_full_strong_coupling(normalization, scale,
                                    perturbative_uncertainty=False, verbosity=0)
    assert gv.mean(result.alpha_s_mz.value) > 0
    assert abs(gv.cov(result.prediction.inputs.values[0],
                      result.prediction.inputs.values[1])) > 1e-12


def test_notebook_final_scale_uses_declared_scan_grid(tmp_path):
    """Production selection reproduces the existing scan without altering beta fits."""
    import json
    from betafn.synthetic_scale_fixture import example
    from betafn.toolkit_chiral_bridge import make_chiral_analysis, make_chiral_slide_scan

    notebook = json.loads((Path(__file__).parent/'nf4_notebook.ipynb').read_text())
    controls = ''.join(next(c for c in notebook['cells']
                           if c.get('id') == 'analysis-control-panel')['source'])
    namespace = dict(Path=Path, REPO_ROOT=Path(__file__).resolve().parents[2], _RUN_OVERRIDES={})
    exec(controls, namespace)
    _, original, _ = example(tmp_path)
    # The synthetic fixture uses fewer Monte Carlo draws for its bounded Q test;
    # production and the earlier production scan retain the default 8192 draws.
    from dataclasses import replace
    original = replace(original, model=replace(original.model,
        reference_plan=replace(original.model.reference_plan, quality_trials=8192)))
    scan = make_chiral_slide_scan(original, workers=1)
    config = make_chiral_analysis(
        projection_npz=tmp_path/'physical.npz', projection_json=tmp_path/'physical.json',
        candidate_specs=namespace['CHIRAL_SCALE_MODEL_SPECS'],
        model_priors=namespace['CHIRAL_SCALE_MODEL_PRIORS'],
        reference_spec=namespace['CHIRAL_SCALE_REFERENCE_SPEC'],
        average=namespace['CHIRAL_SCALE_BMA'],
        minimum_residual_dof=namespace['CHIRAL_SCALE_MIN_RESIDUAL_DOF'], verbosity=0)
    assert config.model.plans == scan.model.plans
    assert config.model.reference_plan == scan.model.reference_plan
    assert config.model.minimum_residual_dof == 5
    np.testing.assert_allclose(config.model.prior_probabilities, scan.model.prior_probabilities)

def test_live_handoff(tmp_path):
    from betafn.toolkit_chiral_bridge import make_chiral_analysis,write_chiral_outputs
    from betafn.full_strong_coupling import run_full_strong_coupling
    from betafn._analysis_engine import lambda_parameter as lp
    from betafn.synthetic_scale_fixture import example
    functions, original, truth=example(tmp_path)
    plan=dict(original.model.reference_plan.__dict__)
    config=make_chiral_analysis(projection_npz=tmp_path/'physical.npz',
        projection_json=tmp_path/'physical.json',candidate_specs=(plan,),model_priors=(1.,),
        average=False,observable='common',verbosity=0)
    scale=config.run(functions)
    assert gv.mean(scale.t0_fm2)==pytest.approx(truth,abs=3e-8)
    assert write_chiral_outputs(scale,tmp_path/'scale')[0]['weight']==1.
    normalization=lp.LambdaParameter(blind=lp.PersistentBlind.open_or_create(tmp_path/'synthetic.blind')).run(functions)
    result=run_full_strong_coupling(normalization,scale,perturbative_uncertainty=False,
                                   bottom_mass_gev=gv.gvar(4.2,.02),verbosity=0)
    assert gv.mean(result.prediction.inputs.bottom_mass_gev)==4.2
    assert abs(gv.cov(result.prediction.inputs.values[0],result.prediction.inputs.values[1]))>1e-12
    result.save(tmp_path/'alpha')
    assert (tmp_path/'alpha/error-budget-blinded.json').is_file()
    from betafn._analysis_engine.strong_coupling import StrongCouplingAnalysis, StrongCouplingCalculation
    from betafn.toolkit_chiral_bridge import write_chiral_intermediate_plots
    from betafn.toolkit_strong_plots import write_strong_intermediate_plots
    reference_result=StrongCouplingAnalysis(
        StrongCouplingCalculation(loops=5),perturbative_uncertainty=False,
        verbosity=0).run(normalization,scale)
    assert reference_result.prediction.to_record()['backend'].get('qcdevol')
    assert gv.mean(reference_result.alpha_s_mz.value)>0
    chiral_plots=write_chiral_intermediate_plots(
        scale,tmp_path/'chiral_figures',show=False,usetex=False,matching_candidates=1)
    alpha_plots=write_strong_intermediate_plots(
        reference_result,tmp_path/'alpha_figures',show=False,running_points=4)
    rundec_plots=write_strong_intermediate_plots(
        result,tmp_path/'rundec_figures',show=False,running_points=4)
    from betafn.toolkit_strong_plots import _rundec_running_band
    prediction = result.prediction
    mu_b = prediction.inputs.bottom_mass_gev * prediction.configuration.bottom_scale_ratio
    values = _rundec_running_band(prediction.value('alpha5_at_threshold').value, mu_b,
                                  [float(gv.mean(prediction.inputs.z_mass_gev))], prediction.configuration.loops)
    np.testing.assert_allclose(gv.mean(values[0]), gv.mean(prediction.alpha_s_mz.value), atol=1e-12)
    np.testing.assert_allclose(gv.sdev(values[0]), gv.sdev(prediction.alpha_s_mz.value), rtol=1e-5)
    diagnostics = prediction.configuration.sensitivities(prediction.inputs)
    assert set(diagnostics['one_step_order_shifts']) == {
        'four-flavor Lambda conversion', 'four-flavor running', 'bottom matching', 'five-flavor running'}
    assert abs(diagnostics['running_roundtrip_difference']) < 1e-8
    assert (tmp_path/'chiral_figures/chiral_t0_candidates.pdf').is_file()
    assert (tmp_path/'alpha_figures/alpha5_running_to_mz.pdf').is_file()
    assert (tmp_path/'rundec_figures/alpha5_running_to_mz.pdf').is_file()
    assert chiral_plots and alpha_plots and rundec_plots

def test_energy_and_explicit_models():
    from betafn.provisional_scale import parse_energy_history
    from betafn.toolkit_analysis import make_joint_configuration
    import betafn._analysis_engine as gf
    raw='nx 24\nny 24\nnz 24\nnt 48\n'+'\n'.join(
        f'GFLOW: {i/10} 1 1 3 3 2 2 0' for i in range(8))
    np.testing.assert_allclose(parse_energy_history(raw,observable='s',final_pair='rectangle')[1],22/3)
    np.testing.assert_allclose(parse_energy_history(raw,observable='s',final_pair='symanzik')[1],4)
    config=make_joint_configuration(gf,windows=((5,6),),prior_mode='none',
        explicit_models=({'continuum':dict(family='compactified',degree=4,pole_scale=8.),
                         'artifacts':dict(family='polynomial',coupling_powers=(0,1),time_powers=(1,))},))
    assert config.model.models[0].continuum.degree==4
