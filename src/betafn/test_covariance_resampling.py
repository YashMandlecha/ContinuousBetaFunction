import json
import numpy as np
import gvar as gv
import pytest
from betafn.processing.resampling import block_indices,paired_average,paired_variance_decomposition
from betafn.run_covariance_study import collect,task_identity,validate_study


def test_segments_are_never_mixed_and_seed_is_deterministic():
    layout=[dict(coordinates=[0,1,2,3,8,9,10,11],cadence=1),
            dict(coordinates=list(range(8)),cadence=1)]
    indices,_=block_indices(16,2,np.random.default_rng(31),layout)
    assert np.all(indices[:4]<4)
    assert np.all((indices[4:8]>=4)&(indices[4:8]<8))
    assert np.all(indices[8:]>=8)
    with pytest.raises(ValueError,match='shorter'):
        block_indices(16,4,np.random.default_rng(31),layout)


def test_paired_average_keeps_same_means_and_fixed_full_covariance():
    rng=np.random.default_rng(18)
    x=rng.normal(size=(100,3));x[:,1]+=x[:,0]
    data={str(i):x[:,i] for i in range(3)}
    def average(d,process=None):
        y=np.column_stack(list(d.values()))
        z=gv.gvar(y.mean(0),np.cov(y,rowvar=False)/len(y))
        return dict(zip(d,z))
    options=dict(replica=2,seed=17,block_length=4,mode='fixed')
    a,ea=paired_average(data,average,options,identity=('7','24','m'))
    b,eb=paired_average(data,average,dict(options,mode='reestimated'),identity=('7','24','m'))
    np.testing.assert_allclose(gv.mean(list(a.values())),gv.mean(list(b.values())))
    np.testing.assert_allclose(gv.evalcov(list(a.values())),gv.evalcov(list(average(data).values())))
    assert not np.allclose(gv.evalcov(list(a.values())),gv.evalcov(list(b.values())))
    assert ea['indices_sha256']==eb['indices_sha256']


def test_variance_cross_term_can_reduce_total_and_is_not_added_twice():
    fixed=np.arange(30.).reshape(10,3)
    result=paired_variance_decomposition(fixed,fixed*.5)
    base=np.asarray(result['fixed_covariance_sampling'])
    np.testing.assert_allclose(result['total_statistical_covariance'],base*.25)
    assert np.diag(result['mean_covariance_cross_term']).max()<0
    with pytest.raises(ValueError,match='Failed replicas'):
        paired_variance_decomposition(fixed,fixed*np.nan)


def test_collection_rejects_missing_misidentified_and_unpaired_tasks(tmp_path):
    spec=dict(schema='betafn.paired-covariance-study.v1',replicas=3,block_lengths=[4],
              preparation={'covariance_estimator':'lugsail'},source_sha256='code',resampled_sources='MC')
    assert validate_study(spec)==6
    with pytest.raises(RuntimeError,match='missing'):
        collect(spec,tmp_path,'config')
    for i in range(6):
        length,b,mode=task_identity(spec,i)
        row=dict(configuration_sha256='config',source_sha256='code',task=i,block_length=length,
                 replica=b,mode=mode,quantities=['s/GF'],values=[b*(1 if mode=='fixed' else .8)],
                 blind_identity='public',history_indices={'e':str(b)},minimum_blocks=20)
        (tmp_path/f'task_{i:05d}.json').write_text(json.dumps(row))
    collect(spec,tmp_path,'config')
    path=tmp_path/'task_00001.json';row=json.loads(path.read_text());row['replica']=2;path.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='identity'):
        collect(spec,tmp_path,'config')


def test_linear_response_retains_cross_channel_covariance():
    from betafn.run_covariance_pilot import linear_response
    x=np.array([1.,2.,3.,3.,4.,5.]);c=np.eye(6)+.2
    fit,cov=linear_response(x,c,[1.,2.,3.])
    np.testing.assert_allclose(fit,[2,1,4,1])
    assert cov[0,2]>0
