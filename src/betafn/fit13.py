"""Toolkit compactified Fit13: independent fixed-time fits with original GVar ancestry.

The toolkit solver supplies Gaussian-prior/EB treatment and Bruno--Sommer
response/quality. A zero-parameter cutoff block is deliberate: there is no
identifiable cutoff decomposition in a fit at just one flow time.
"""
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
import gvar as gv
from scipy import linalg
from .fitting.containers import FitInput, FitModel, StageStore
from .toolkit_analysis import make_joint_configuration


def _bound(model, theory, scale):
    from betafn._analysis_engine.fitting.joint import BoundJointModel,JointModel,CutoffPolynomial
    class NoCutoff(CutoffPolynomial):
        @property
        def powers(self):return ()
    return BoundJointModel(JointModel(model,NoCutoff()),tuple(theory),scale)


def _solve_at_time(payload):
    """Numeric-only worker: no GVars or parent covariance worlds are pickled."""
    from betafn._analysis_engine.fitting.compactified import CompactifiedPolynomialModel
    from betafn._analysis_engine.fitting.joint import JointProblem,solve_joint
    from betafn._analysis_engine.fitting.interpolation_fit import InterpolationFitOptions
    from betafn._analysis_engine.fitting.covariance import UncorrelatedFit,FullCovariance
    if payload['model']['matching_loops'] in (0,1):
        from .fit13_low_matching import Fit13LowMatchingModel
        model=Fit13LowMatchingModel(**payload['model'])
    else:
        model=CompactifiedPolynomialModel(**payload['model'])
    problem=JointProblem(_bound(model,payload['theory'],payload['scale']),payload['x'],
        np.full(len(payload['x']),payload['time']),payload['means'],payload['covariance'],
        InterpolationFitOptions(**payload['fit_options']),
        UncorrelatedFit() if payload['covariance_mode']=='bruno_sommer' else FullCovariance())
    return solve_joint(problem)


def configuration(gf, options, windows, flows, operators):
    """One full-range Fit13 form; reuse actual toolkit validation and model construction."""
    if options.get('model_averaging',False) or options.get('explicit_models') is not None:
        raise ValueError('Fit13 currently requires one degree/pole choice, model_averaging=False and explicit_models=None')
    if options.get('common_continuum',False):
        raise ValueError('Independent Fit13 is per operator: set common_continuum=False')
    if options.get('load_checkpoint',False) or options.get('save_checkpoint',False):
        raise ValueError('Fit13 does not reuse joint-fit checkpoints; keep load_checkpoint/save_checkpoint=False')
    if options.get('matching_loops',3)==4:
        raise ValueError('Fit13 supports matching_loops 0-3; four-loop matching is implemented for the compactified joint route')
    if options.get('matching_loops',3) in (0,1):
        from .fit13_low_matching import configure_low_matching
        return configure_low_matching(gf,options,windows)
    local=dict(options)
    # These define the joint/BMA measure, not a fixed-time model. They do not
    # impose candidate/window probability constraints on independent fits.
    local.update(weighting='equal',model_priors=None,window_priors=None,time_coordinate='time',
                 checkpoint_path=None)
    # Construct once per window because the native sequential route allows
    # multiple windows while the one-member toolkit wrapper requires one.
    configurations=[make_joint_configuration(gf,windows=(window,),flow=flows[0],
                    operators=operators,**local) for window in windows]
    model=configurations[0].model.models[0].continuum
    times=tuple(sorted({t for c in configurations for t in c.flow_times}))
    return model,configurations[0].fit,times


@dataclass
class FixedTimeCurve:
    flow: str
    observable: str
    bare_couplings: tuple
    flow_times: tuple
    model: object
    theory: tuple
    fits: dict
    domain: tuple

    def evaluate(self,x,*,inverse_time,observable=None):
        t=round(1/float(inverse_time),10)
        if t not in self.fits:raise ValueError(f'Fit13 has no interpolation at t/a^2={t}')
        return self.model.evaluate(np.asarray(x),self.theory,self.fits[t])

    def moments(self,x,*,inverse_time,observable=None):
        value=self.evaluate(x,inverse_time=inverse_time,observable=observable)
        return np.asarray(gv.mean(value)),np.asarray(gv.sdev(value))


def run_interpolations(bf,gf,options,windows,*,flows,operators,couplings):
    """Fit independent (flow,operator,time) tasks; publish only a complete result."""
    model,fit_options,times=configuration(gf,options,windows,flows,operators)
    theory=tuple(gf.PerturbativeBetaFunction(nf=int(bf.nf),nc=int(bf.nc)).coefficients)
    native=tuple(b/bf.perturbative_beta_function.nrm**(i+1)
                 for i,b in enumerate(bf.perturbative_beta_function.b[:3]))
    if not np.allclose(native,theory,rtol=1e-11,atol=1e-14):raise ValueError('Fit13 GF theory mismatch')
    # Invalidate old interpolation/continuum results before a new fit attempt.
    bf.interpolation=StageStore('interpolation');bf.continuum=StageStore('continuum');bf._assign_stage_aliases()
    jobs=[];sources=[];labels=[];inputs=[]
    for flow in flows:
        for op in operators:
            for t in times:
                xs=[];ys=[]
                for coupling in couplings:
                    channels=bf.iv_fits[coupling]
                    gm={round(float(k),10):v for k,v in channels['g2'][flow][op].items()}
                    bm={round(float(k),10):v for k,v in channels['beta'][flow][op].items()}
                    key=round(t,10)
                    if key not in gm or key not in bm:raise ValueError(f'Missing measured Fit13 time: {coupling}/{flow}/{op}/{t}')
                    xs.append(bf.infinite_volume.model.evaluate(0.,gm[key]))
                    ys.append(bf.infinite_volume.model.evaluate(0.,bm[key]))
                xs,ys=np.asarray(xs,dtype=object),np.asarray(ys,dtype=object)
                x=np.asarray(gv.mean(xs));source=tuple((*xs,*ys) if fit_options.coupling_errors else ys)
                if len(source)>options.get('maximum_covariance_points',1024):raise ValueError('Fit13 source-coordinate memory guard exceeded')
                jobs.append(dict(model=asdict(model),theory=theory,scale=1.25*max(x),x=x,
                    time=t,means=np.asarray(gv.mean(source)),covariance=np.asarray(gv.evalcov(source)),
                    fit_options=asdict(fit_options),covariance_mode=options.get('covariance','bruno_sommer')))
                sources.append(source);labels.append((flow,op,round(t,10)));inputs.append(FitInput(xs,ys))
    print(f'[Fit13 interpolation] {len(jobs)} independent flow/operator/time fits; '
          f'{model.parameter_count} free coefficients each; priors={options.get("prior_mode","empirical_bayes")}',flush=True)
    workers=min(int(options.get('workers',1)),len(jobs))
    pool=None
    if workers>1:
        pool=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'))
        solutions=pool.map(_solve_at_time,jobs)
    else:solutions=map(_solve_at_time,jobs)
    records=[]
    try:
        for index,(key,source,datum,solution) in enumerate(zip(labels,sources,inputs,solutions),1):
            if isinstance(solution,str):raise RuntimeError(f'Fit13 {key}: {solution}; no complete interpolation result published')
            params=np.array([gv.gvar_function(source,float(mean),row)
                    for mean,row in zip(solution.means,solution.response)],dtype=object)
            if solution.prior_covariance is not None:
                params=params+gv.gvar(np.zeros(len(params)),solution.prior_covariance)
            q=solution.quality
            records.append(dict(key=key,parameters=params,quality=q,input=datum,
                                hyperparameters=solution.hyperparameters))
            if index==1 or index%10==0 or index==len(jobs):print(f'[Fit13 interpolation] {index}/{len(jobs)} complete',flush=True)
    finally:
        if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
    names=tuple(f'b{k}' for k in range(model.matching_loops,model.degree+1))
    def evaluate(x,p):return model.evaluate(np.asarray(x),theory,np.array([p[name][0] for name in names],dtype=object))
    store=StageStore('interpolation',model=FitModel(evaluate,None,{name:[0.] for name in names}))
    for r in records:
        q=r['quality'];quality={'chi2':q.statistic,'dof':q.residual_dof,'p-value':q.q_value,
             'expected_loss':q.expected_statistic,'loss_over_expected':q.normalized_statistic,
             'q_description':q.q_description,'quality_method':q.q_method}
        store.record_fit((r['key'][0],r['key'][1],f'{r["key"][2]:.10g}'),
            {name:[value] for name,value in zip(names,r['parameters'])},quality,r['input'],list(r['input'].bounds()))
    store.metadata.update(family='fit13',model=asdict(model),time_spacing=options['time_spacing'],independent_flow_times=True)
    bf.interpolation=store;bf._assign_stage_aliases();bf.ntrp_fcn=store.model.evaluate
    curves=[]
    for flow in flows:
        for op in operators:
            group=[r for r in records if r['key'][:2]==(flow,op)]
            curves.append(FixedTimeCurve(flow,op,tuple(float(c.replace('p','.')) for c in couplings),times,
                model,theory,{r['key'][2]:r['parameters'] for r in group},
                (min(r['input'].bounds()[0] for r in group),max(r['input'].bounds()[1] for r in group))))
    return SimpleNamespace(model=model,theory=theory,records=records,curves=tuple(curves),
                           configuration=SimpleNamespace(flow_times=times))


def fit_continuum_point(values,times,*,time_powers=(1,),mode='correlated',weighting='bruno_sommer'):
    """Exact linear response with full cross-time covariance; no new data GVars."""
    from .fitting.goodness import bruno_sommer_goodness_of_fit
    values=np.asarray(values,dtype=object);times=np.asarray(times,float)
    covariance=np.asarray(gv.evalcov(values));sigma=np.asarray(gv.sdev(values));mean=np.asarray(gv.mean(values))
    if np.any(sigma<=0):raise ValueError('Positive Fit13 continuum variances required')
    design=np.column_stack([np.ones(len(times)),*[(4/times)**p for p in time_powers]])
    if len(times)<=design.shape[1]:raise ValueError('Fit13 continuum needs more times than coefficients')
    # Both cases use diagonal working weights. The comparison removes only
    # off-diagonal covariance, matching the native diagonal diagnostic's meaning.
    if mode=='diagonal':
        active=gv.gvar(mean,sigma);used=np.diag(sigma**2)
    elif mode=='correlated':active=values;used=covariance
    else:raise ValueError('Choose correlated or diagonal')
    if weighting=='full' and mode=='correlated':
        from betafn._analysis_engine.fitting.interpolation_fit import whitening
        transform,_=whitening(covariance)
    elif weighting in ('bruno_sommer','full'):transform=np.diag(1/sigma)
    else:raise ValueError('Choose bruno_sommer or full continuum weighting')
    weighted=transform@design
    q,r=linalg.qr(weighted,mode='economic')
    if np.linalg.cond(r)>1/np.finfo(float).eps:raise ValueError('Unidentified Fit13 continuum design')
    response=linalg.solve_triangular(r,q.T)@transform
    parameters=response@active
    residual=transform@(design@gv.mean(parameters)-mean)
    quality=bruno_sommer_goodness_of_fit(residual,weighted,transform@used@transform.T,np.eye(len(times)))
    return parameters,quality


def run_continuum(interpolations,*,windows,g2_grid,flows,operators,time_powers=(1,),
                  diagonal_comparison=True,reference_g2=8*np.pi**2/5,weighting='bruno_sommer',
                  domain_policy='available_times'):
    """Fixed-g2 fits using only independently supported time interpolations.

    available_times follows the established native sequential selection rule.
    common_times requires every selected time to support each coupling.
    Neither policy evaluates an interpolation outside its measured domain.
    """
    curves={(c.flow,c.observable):c for c in interpolations.curves};results={flow:{} for flow in flows}
    powers=tuple(time_powers)
    if not powers or powers!=tuple(sorted(set(powers))) or any(p<1 or int(p)!=p for p in powers):
        raise ValueError('Positive distinct increasing continuum time powers required')
    if domain_policy not in ('available_times','common_times'):
        raise ValueError('Fit13 domain_policy must be available_times or common_times')
    minimum_times=len(powers)+2  # positive residual dof, not just an identified intercept
    modes=('correlated','diagonal') if diagonal_comparison else ('correlated',)
    for flow in flows:
        for window in windows:
            for mode in modes:
                averages={};components={};panels={};quality_rows=[];support_rows=[]
                for op in operators:
                    curve=curves[(flow,op)]
                    times=tuple(t for t in curve.flow_times if window[0]<=t<=window[1])
                    records={r['key'][2]:r for r in interpolations.records
                             if r['key'][:2]==(flow,op) and r['key'][2] in times}
                    if len(records)!=len(times) or len(times)<minimum_times:
                        raise ValueError(f'Insufficient completed Fit13 times for {flow}/{op}/{window}')
                    bounds={t:records[t]['input'].bounds() for t in times}
                    common_lo=max(lo for lo,hi in bounds.values());common_hi=min(hi for lo,hi in bounds.values())
                    requested=np.arange(g2_grid[0],g2_grid[1]+g2_grid[2]/2,g2_grid[2])
                    if g2_grid[0]<=reference_g2<=g2_grid[1]:requested=np.unique(np.r_[requested,reference_g2])
                    accepted=[];point_times=[]
                    for g2 in requested:
                        supported=tuple(t for t in times if bounds[t][0]<=g2<=bounds[t][1])
                        included=len(supported)>=minimum_times and (domain_policy=='available_times' or len(supported)==len(times))
                        support_rows.append(dict(flow=flow,operator=op,g2=g2,domain_policy=domain_policy,
                            used=bool(included),n_supported_times=len(supported),n_window_times=len(times),
                            minimum_required_times=minimum_times,flow_times=';'.join(f'{t:.10g}' for t in supported)))
                        if included:accepted.append(g2);point_times.append(supported)
                    x=np.asarray(accepted,float)
                    if len(x)<3:raise ValueError(f'No adequate supported Fit13 coupling range for {flow}/{op}/{window}')
                    print(f'[Fit13 continuum] {flow}/{op} {window} {mode}: {len(x)} couplings; '
                          f'{domain_policy}; used times {min(map(len,point_times))}–{max(map(len,point_times))}; '
                          f'all-time intersection [{common_lo:.4g}, {common_hi:.4g}]',flush=True)
                    # Predict only measured-domain points; no out-of-range values are computed and discarded.
                    data=np.full((len(times),len(x)),None,dtype=object)
                    for j,t in enumerate(times):
                        mask=np.array([t in used for used in point_times])
                        if mask.any():data[j,mask]=curve.evaluate(x[mask],inverse_time=1/t)
                    beta=[];parameters=[];qualities=[];point_data=[]
                    for i,(g2,used_times) in enumerate(zip(x,point_times)):
                        values=np.asarray([data[j,i] for j,t in enumerate(times) if t in used_times],dtype=object)
                        p,q=fit_continuum_point(values,used_times,time_powers=powers,mode=mode,weighting=weighting)
                        beta.append(p[0]);parameters.append(p);qualities.append(q);point_data.append(values)
                        quality_rows.append(dict(flow=flow,operator=op,g2=g2,loss=q.observed,
                            expected_loss=q.expectation,loss_over_expected=(q.observed/q.expectation if q.expectation>0 else np.nan),
                            q_percent=100*q.p_value,n_times=len(used_times),
                            time_min=min(used_times),time_max=max(used_times),
                            flow_times=';'.join(f'{t:.10g}' for t in used_times),domain_policy=domain_policy))
                        if (i+1)%50==0 or i+1==len(x):print(f'[Fit13 continuum] {i+1}/{len(x)}',flush=True)
                    beta=np.array(beta,dtype=object)
                    averages[op]=SimpleNamespace(prediction=beta,within_covariance=gv.evalcov(beta),
                                                 between_covariance=np.zeros((len(beta),len(beta))))
                    components[op]={'g2':x}
                    panels[op]=SimpleNamespace(g2=x,times=times,data=data,parameters=parameters,
                        point_times=tuple(point_times),point_data=tuple(point_data),
                        qualities=qualities,time_powers=powers)
                results[flow][(tuple(window),mode)]=SimpleNamespace(averages=averages,
                    model_variance_by_choice=components,panels=panels,quality_rows=quality_rows,
                    support_rows=support_rows,domain_policy=domain_policy)
    return results
