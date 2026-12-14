"""Protocol compatibility and blind propagation using synthetic private seeds only."""
from pathlib import Path
from dataclasses import replace
import ast
import importlib.util
import sys
import numpy as np
import gvar as gv
import pytest


@pytest.fixture(scope='module',autouse=True)
def engine():
    from betafn.toolkit_support import load_analysis_engine,load_rundec
    site=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages')
    load_analysis_engine(qcdevol_directory=site/'qcdevol');load_rundec(site)


def test_missing_shared_seed_never_creates_or_falls_back(tmp_path,monkeypatch):
    from betafn import blinding
    from betafn._analysis_engine.lambda_parameter.blinding import BlindingError
    monkeypatch.delenv(blinding.SHARED_BLIND_FILE_ENV,raising=False)
    monkeypatch.setattr(blinding,'DEFAULT_SHARED_BLIND_FILE',tmp_path/'missing.blind')
    monkeypatch.setattr(blinding,'load_lambda_blinding_factor',lambda:pytest.fail('Legacy fallback'))
    with pytest.raises(BlindingError,match='pair is missing'):
        blinding.open_shared_lambda_blind()
    path=tmp_path/'missing.blind'
    with pytest.raises(BlindingError,match='pair is missing'):
        blinding.open_shared_lambda_blind(path)
    assert not list(tmp_path.iterdir())


def test_existing_reference_seed_opens_with_exact_same_public_identity(tmp_path,monkeypatch):
    from betafn.blinding import open_shared_lambda_blind,SHARED_BLIND_FILE_ENV
    from betafn._analysis_engine.lambda_parameter.blinding import BlindingError
    # Load the published protocol independently; never inspect a real seed/factor.
    source=Path(__file__).parent/'documentation/upstream_20261212/references/blinding_protocol.py'
    spec=importlib.util.spec_from_file_location('_reference_blind_protocol_test',source)
    reference=importlib.util.module_from_spec(spec);sys.modules[spec.name]=reference
    try:spec.loader.exec_module(reference)
    finally:sys.modules.pop(spec.name,None)
    path=tmp_path/'synthetic.blind'
    external=reference.PersistentBlind.open_or_create(path)
    before=(path.stat().st_mtime_ns,path.stat().st_size)
    local=open_shared_lambda_blind(path,expected_identity=external.identity)
    assert local.identity==external.identity
    assert before==(path.stat().st_mtime_ns,path.stat().st_size)
    monkeypatch.setenv(SHARED_BLIND_FILE_ENV,str(path))
    assert open_shared_lambda_blind().identity==external.identity
    with pytest.raises(BlindingError,match='differs'):
        open_shared_lambda_blind(path,expected_identity='wrong-public-identity')
    # Same code + same seed, not merely the same range. Compare the protected
    # transformation's AST without calling it outside LambdaParameter.run.
    def methods(text):
        cls=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name=='PersistentBlind')
        return {n.name:ast.dump(n,include_attributes=False) for n in cls.body
                if isinstance(n,ast.FunctionDef) and n.name in ('__log_factor','_apply_log')}
    local_source=Path(__file__).parent/'_analysis_engine/lambda_parameter/blinding.py'
    assert methods(source.read_text())==methods(local_source.read_text())


def test_shared_blind_is_inherited_by_gf_msbar_and_rundec_alpha(tmp_path,monkeypatch):
    from betafn.synthetic_scale_fixture import example
    from betafn._analysis_engine.lambda_parameter import PersistentBlind,LambdaScheme
    from betafn.blinding import open_shared_lambda_blind
    from betafn.toolkit_analysis import toolkit_lambda_results
    from betafn.full_strong_coupling import run_full_strong_coupling
    import betafn.blinding as blind_module
    source=PersistentBlind.open_or_create(tmp_path/'synthetic.blind')
    shared=open_shared_lambda_blind(tmp_path/'synthetic.blind',expected_identity=source.identity)
    monkeypatch.setattr(blind_module,'load_lambda_blinding_factor',lambda:pytest.fail('Legacy factor used'))
    functions,config,_=example(tmp_path)
    functions=replace(functions,curves=tuple(replace(c,ultraviolet=True) if c.key[0]=='all' else c for c in functions.curves))
    _,values=toolkit_lambda_results(None,functions=functions,blind=shared)
    normalization=values['common']
    assert normalization.gradient_flow.blind_id==shared.identity
    assert normalization.value(LambdaScheme.MSbar).blind_id==shared.identity
    # Reopening the same private pair preserves the blinded result exactly.
    _,again=toolkit_lambda_results(None,functions=functions,blind=open_shared_lambda_blind(tmp_path/'synthetic.blind'))
    np.testing.assert_array_equal(gv.mean(normalization.value(LambdaScheme.MSbar).value),gv.mean(again['common'].value(LambdaScheme.MSbar).value))
    scale=config.run(functions)
    alpha=run_full_strong_coupling(normalization,scale,perturbative_uncertainty=False,verbosity=0)
    assert alpha.alpha_s_mz.blind_id==shared.identity
    assert all(p.blind_id==shared.identity for p in alpha.prediction.predictions)
    assert alpha.prediction.inputs.normalization.blind_id==normalization.value(LambdaScheme.MSbar).blind_id
    difference=alpha.prediction.inputs.normalization.value-normalization.value(LambdaScheme.MSbar).value
    assert abs(gv.mean(difference))<1e-14 and gv.sdev(difference)<1e-14


def test_production_setup_is_private_idempotent_and_prepares_exact_pair(tmp_path):
    import stat,zipfile
    from betafn.blinding import initialize_shared_production_blind,open_shared_lambda_blind
    from betafn._analysis_engine.lambda_parameter.blinding import BlindingError
    folder=tmp_path/'production'
    files=initialize_shared_production_blind(folder)
    assert stat.S_IMODE(folder.stat().st_mode)==0o700
    for key in ('seed_file','identity_file','share_bundle'):
        assert stat.S_IMODE(files[key].stat().st_mode)==0o600
    before=files['seed_file'].stat().st_mtime_ns
    assert initialize_shared_production_blind(folder)==files
    assert files['seed_file'].stat().st_mtime_ns==before
    assert open_shared_lambda_blind(files['seed_file'],expected_identity=files['identity']).identity==files['identity']
    with zipfile.ZipFile(files['share_bundle']) as bundle:
        assert set(bundle.namelist())=={'lambda.blind','lambda.blind.identity','README.txt'}
        assert bundle.read('lambda.blind.identity').decode().strip()==files['identity']
        assert bundle.getinfo('lambda.blind').file_size==files['seed_file'].stat().st_size
        assert files['identity'] in bundle.read('README.txt').decode()
        assert all((entry.external_attr>>16)&0o077==0 for entry in bundle.infolist())
    # Lost production seed must not be replaced using the surviving marker.
    files['seed_file'].unlink()
    with pytest.raises(BlindingError,match='restore the existing private bundle'):
        initialize_shared_production_blind(folder)
