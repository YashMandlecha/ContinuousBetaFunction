"""Independent heat-kernel oracle and channel-reporting checks for Nf=0."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import gvar as gv
from scipy.linalg import expm
from betafn.nf0_tln import _mode_terms,normalization
from betafn.processing.tln import _action_kernel,_kernel,_compute_tln


def test_zeuthen_trace_against_nonsymmetric_exponential():
    indices=np.array([[1,2,0,3],[0,1,1,0]])
    p=2*np.pi*indices/8;ph=2*np.sin(p/2);ph2=ph**2;q=ph2.sum(axis=1)
    pt=np.sin(p);g=ph[:,:,None]*ph[:,None,:]
    action=_action_kernel(-1/12,ph,ph2,q);prop=np.linalg.inv(action+g)
    for op in ('p','s','c'):
        coef,mu=_mode_terms(indices,8,'Zflow',op)
        energy=_kernel({'p':0,'s':-1/12,'c':999}[op],ph,ph2,q,pt,(pt**2).sum(axis=1),np.cos(p/2))
        for t in (.4,2.):
            actual=np.sum(coef*np.exp(-t*mu),axis=(1,2));oracle=[]
            for i in range(len(indices)):
                h=expm(-t*((1-ph2[i]/12)[:,None]*action[i]+g[i]))
                oracle.append(np.trace(h@prop[i]@h.T@energy[i]))
            np.testing.assert_allclose(actual,oracle,rtol=2e-12,atol=1e-14)


def test_wilson_regression_and_cache(tmp_path):
    for op in ('p','s','c'):
        t,c=_compute_tln(4,4,-1/12,{'p':0,'s':-1/12,'c':999}[op],.01)
        points=np.array([.08,.24,.36])
        actual=normalization(points,4,'wilson',op,cache_dir=tmp_path)
        np.testing.assert_allclose(actual,np.interp(points,t,c),rtol=3e-12,atol=1e-14)
        np.testing.assert_array_equal(actual,normalization(points,4,'wilson',op,cache_dir=tmp_path))


def test_all_channel_lambda_labels(tmp_path):
    # The exporter requires the already-checked zero-flavor result protocol;
    # these dummy inputs test labels and no overwriting, not physical Lambda.
    from betafn.toolkit_support import load_toolkit
    root=Path('/Users/yaman/Downloads/GradientFlowRGToolkit')
    q=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol')
    load_toolkit(root,q)
    from betafn.nf0_lambda import write_zero_toolkit_outputs
    class Dummy:
        functions=SimpleNamespace(nf=0)
        gradient_flow=SimpleNamespace(blind_id='NF0-EXPLICITLY-UNBLINDED')
        reference_coupling=8*np.pi**2/5;regions=();fractional_error=.01
        def __init__(self,flow,op):self.beta=SimpleNamespace(ultraviolet=SimpleNamespace(key=('all',flow,op)))
        def value(self,scheme):return SimpleNamespace(value=gv.gvar(.6,.01))
        def integrand(self,x):return np.asarray([gv.gvar(-.1,.001) for _ in x])
    results={(flow,op):Dummy(flow,op) for flow in ('wilson','Zflow') for op in ('p','c','s')}
    table=write_zero_toolkit_outputs(results,tmp_path,show=False)
    assert len(table)==12 and len(table[['flow','operator']].drop_duplicates())==6
    assert table['label'].nunique()==6 and not table.blinded.any()
    assert (tmp_path/'nf0_lambda_unblinded.pdf').exists()


def test_zero_lambda_identity_never_reads_a_secret(monkeypatch):
    from betafn.toolkit_support import load_toolkit
    root=Path('/Users/yaman/Downloads/GradientFlowRGToolkit')
    q=Path('/Users/yaman/lq_data/raw_fpi_RWd/raw_fpi_RWd_plot_bundle_current/.venv/lib/python3.13/site-packages/qcdevol')
    load_toolkit(root,q)
    import betafn._analysis_engine.lambda_parameter as api
    from betafn._analysis_engine.lambda_parameter.blinding import PersistentBlind
    from betafn.nf0_lambda import zero_toolkit_lambda_results

    def forbidden(*args,**kwargs):raise AssertionError('Nf=0 tried to read a blinding secret')
    monkeypatch.setattr(PersistentBlind,'_read_seed',forbidden)
    curve=SimpleNamespace(key=('all','Zflow','s'),measured_domain=(1.,16.))
    functions=SimpleNamespace(nf=0,nc=3,curves=(curve,))
    monkeypatch.setattr(api.ContinuumBetaFunctions,'from_joint',staticmethod(lambda *a,**k:functions))
    logarithm=gv.gvar(-.7,.02)
    class ProbePlan:
        def __init__(self,**kwargs):self.blind=kwargs['blind']
        def run(self,source):return self.blind._apply_log(logarithm,scheme='GF')
    monkeypatch.setattr(api,'LambdaParameter',ProbePlan)
    _,outputs=zero_toolkit_lambda_results(object())
    value=outputs['s']
    assert value.blind_id=='NF0-EXPLICITLY-UNBLINDED'
    assert gv.mean(value.value)==gv.mean(gv.exp(logarithm))
    assert gv.sdev(value.value)==gv.sdev(gv.exp(logarithm))
    functions.nf=4
    import pytest
    with pytest.raises(ValueError,match=r'restricted to SU\(3\), Nf=0'):
        zero_toolkit_lambda_results(object())
