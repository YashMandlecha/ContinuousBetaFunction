"""Configuration matching is ordered, unique and limited to the Nf=0 reader."""
import pickle
from types import SimpleNamespace
import numpy as np
import pytest
from betafn.nf0_data import ZeroBetaFunction
from betafn.base.catalog import EnsembleKey


def _write(root, flow, rows):
    times=np.arange(5)*.04
    payload={k:np.repeat((rows+i)[:,None],5,axis=1)
             for i,k in enumerate(('W','S','C','Q'))}
    payload['flow_times']=times
    with (root/f'f0l20t20b430-{flow}flow.bin').open('wb') as f:
        pickle.dump(payload,f)
    return payload


def _load(bf,root,flows=('wilson','Zflow')):
    return bf._load_ensemble_raw_data(EnsembleKey('4p30','l20l20l20t20','0p00'),
        flows,SimpleNamespace(get=bf._get),root)


def test_zero_flow_alignment_allows_roundoff(tmp_path):
    _write(tmp_path,'W',np.arange(4,dtype=float)+1)
    payload=_write(tmp_path,'Z',np.arange(4,dtype=float)+1)
    payload['C'][:,0]=np.nextafter(payload['C'][:,0],np.inf)
    with (tmp_path/'f0l20t20b430-Zflow.bin').open('wb') as f:
        pickle.dump(payload,f)
    bf=ZeroBetaFunction(nf=0)
    raw=_load(bf,tmp_path)
    np.testing.assert_array_equal(raw['Zflow']['Ec_0'],payload['C'][:,0])
    assert all(row['excluded']==0 for row in bf.flow_alignment_diagnostics)


def test_common_alignment_matches_interior_rows_not_truncation(tmp_path):
    _write(tmp_path,'W',np.array([1.,2.,4.,5.]))
    _write(tmp_path,'Z',np.array([1.,2.,3.,4.,5.,6.]))
    bf=ZeroBetaFunction(nf=0)
    raw=_load(bf,tmp_path)
    for flow in raw:
        np.testing.assert_array_equal(raw[flow]['Ep_0'],[1.,2.,4.,5.])
        np.testing.assert_array_equal(raw[flow]['Ec_0.16'],[3.,4.,6.,7.])
    d=bf.flow_alignment_diagnostics[-1]
    assert (d['available'],d['retained'],d['excluded_indices'])==(6,4,'2,5')


def test_common_alignment_excludes_unmatched_from_both_flows(tmp_path):
    _write(tmp_path,'W',np.array([1.,2.,3.,4.,6.]))
    _write(tmp_path,'Z',np.array([1.,2.,4.,5.,6.]))
    raw=_load(ZeroBetaFunction(nf=0),tmp_path)
    for flow in raw:np.testing.assert_array_equal(raw[flow]['Ep_0'],[1.,2.,4.,6.])


@pytest.mark.parametrize('other,reason',[
    (np.array([2.,1.,3.,4.]),'configuration order'),
    (np.array([1.,2.,2.,4.]),'Ambiguous duplicate'),
    (np.array([8.,9.,10.]),'Fewer than two'),
])
def test_common_alignment_rejects_ambiguous_or_unordered_data(tmp_path,other,reason):
    _write(tmp_path,'W',np.arange(4,dtype=float)+1)
    _write(tmp_path,'Z',other)
    with pytest.raises(ValueError,match=reason):_load(ZeroBetaFunction(nf=0),tmp_path)


def test_strict_mode_rejects_unmatched_rows(tmp_path):
    _write(tmp_path,'W',np.arange(4,dtype=float)+1)
    _write(tmp_path,'Z',np.arange(5,dtype=float)+1)
    with pytest.raises(ValueError,match='Unequal flow configuration counts/content'):
        _load(ZeroBetaFunction(nf=0,flow_alignment='strict'),tmp_path)


def test_single_flow_keeps_every_configuration(tmp_path):
    _write(tmp_path,'W',np.array([1.,2.,4.,5.]))
    raw=_load(ZeroBetaFunction(nf=0),tmp_path,('wilson',))
    np.testing.assert_array_equal(raw['wilson']['Ep_0'],[1.,2.,4.,5.])
