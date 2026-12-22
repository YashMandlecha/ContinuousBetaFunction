"""Explicit factorial Lambda sensitivity scans over already processed Nf=4 data.

Cases are independent analysis choices, NOT independent measurements or a BMA.
One case runs at a time; existing operator workers are retained within a case.
No raw processing, covariance estimation, physical calibration or alpha running.
"""
from copy import copy, deepcopy
from datetime import datetime, timezone
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
import gc
import json
import os
import time
import traceback

import gvar as gv
import numpy as np
import pandas as pd


PLOT_GROUPS = ('interpolation', 'quality', 'coefficients', 'coefficient_iterations',
               'continuum', 'cutoff_panels', 'cutoff_slopes', 'uv', 'lambda', 'lambda_budget')


def _tag(value):
    return f'{value:g}'.replace('.', 'p')


def build_scan_plan(*, endpoints=(2.,3.,4.,5.,6.), windows=None, minimum_width=1.,excluded_windows=(),
                    degrees=(5,6,7), cutoff_powers=((2,), (1,2)), covariance_methods=('bruno_sommer',),
                    mass_forms=('linear',), volume_forms=('linear',), uv_methods=('UV',)):
    """Explicit powers of x=g² in the a²/t artifact; constant terms are excluded."""
    if windows is None:
        nodes=tuple(map(float,endpoints))
        if not nodes or tuple(sorted(set(nodes)))!=nodes or not np.isfinite(nodes).all():
            raise ValueError('Flow-time endpoints must be finite, distinct and increasing')
        if not np.isfinite(minimum_width) or minimum_width<=0:
            raise ValueError('minimum_width must be positive')
        windows=tuple((lo,hi) for lo,hi in combinations(nodes,2) if hi-lo>=minimum_width-1e-10)
    else:
        windows=tuple(tuple(map(float,w)) for w in windows)
    if not windows or len(set(windows))!=len(windows) or any(
            len(w)!=2 or not np.isfinite(w).all() or not 0<w[0]<w[1] for w in windows):
        raise ValueError('Choose distinct positive flow-time intervals')
    excluded={tuple(map(float,w)) for w in excluded_windows}
    windows=tuple(w for w in windows if w not in excluded)
    if not windows:raise ValueError('All requested windows were explicitly excluded')
    if (not degrees or len(set(degrees))!=len(degrees) or any(
            isinstance(x,bool) or not isinstance(x,(int,np.integer)) or x<2 for x in degrees)):
        raise ValueError('Invalid degrees')
    cutoff_powers=tuple(tuple(p) for p in cutoff_powers)
    if not cutoff_powers or len(set(cutoff_powers))!=len(cutoff_powers) or any(
            powers not in ((2,), (1,2)) for powers in cutoff_powers):
        raise ValueError('Cutoff powers must be (2,) or (1,2), without a constant term')
    for name,values,allowed in (('covariance',covariance_methods,('bruno_sommer',)),
                               ('mass',mass_forms,('linear',)),('volume',volume_forms,('linear',)),
                               ('UV',uv_methods,('UV',))):
        if not values or len(set(values))!=len(values) or not set(values)<=set(allowed):
            raise ValueError(f'Unsupported/duplicated {name} scan choice; supported: {allowed}')
    rows=[]
    for window,degree,powers,covariance,mass,volume,uv in product(
            windows,degrees,cutoff_powers,covariance_methods,mass_forms,volume_forms,uv_methods):
        cutoff_tag='_'.join(map(str,powers))
        identifier=f't_{_tag(window[0])}_{_tag(window[1])}/degree_{degree}/cutoff_{cutoff_tag}/{covariance}'
        rows.append(dict(case_id=identifier,window=window,degree=int(degree),cutoff_powers_tag=cutoff_tag,
                         cutoff_coupling_powers=powers,covariance=covariance,
                         mass_form=mass,volume_form=volume,uv_method=uv))
    return rows


def case_options(base,case,*,workers=None):
    options=deepcopy(base)
    if options.get('exact_one_loop_cutoff'):
        raise ValueError('This scan varies polynomial cutoff terms; exact_one_loop_cutoff must be False')
    if options.get('explicit_models') is not None:
        raise ValueError('Set explicit_models=None: scan degrees must control the actual continuum model')
    if len(options.get('pole_scales',(8.,)))!=1:
        raise ValueError('Choose one pole scale; this scan does not average models')
    options.update(degrees=(case['degree'],),cutoff_coupling_powers=case['cutoff_coupling_powers'],
                   cutoff_time_powers=(1,),covariance=case['covariance'],model_averaging=False,
                   model_priors=None,window_priors=None,checkpoint_path=None,
                   load_checkpoint=False,save_checkpoint=False)
    if workers is not None:options['workers']=workers
    return options


def validate_scan_plan(gf,plan,base,*,flow,operators,workers=None):
    """Construct and validate EVERY requested model without executing any fit."""
    from .toolkit_analysis import make_joint_configuration
    for case in plan:
        make_joint_configuration(gf,windows=(case['window'],),flow=flow,operators=operators,
                                 **case_options(base,case,workers=workers))
    return len(plan)


def required_times(plan,spacing):
    if not np.isfinite(spacing) or spacing<=0:raise ValueError('Positive time spacing required')
    return tuple(sorted({float(t) for case in plan for t in np.r_[
        np.round(np.arange(case['window'][0],case['window'][1]+1e-9,spacing),10),case['window'][1]]}))


def _missing_iv(bf,times,flow,operators,couplings):
    missing=[]
    for bare in couplings:
        for quantity in ('g2','beta'):
            for op in operators:
                series=bf.iv_fits.get(bare,{}).get(quantity,{}).get(flow,{}).get(op,{})
                available={round(float(t),10) for t in series}
                absent=[t for t in times if round(t,10) not in available]
                if absent:missing.append((bare,quantity,op,absent[:4]))
    return missing


def prepare_scan_data(bf,plan,*,time_spacing,flow,operators,couplings,verbosity=1,iv_error_scaling='inherit'):
    """Isolate stage containers; retain the ORIGINAL GVars and raw histories.

    Extend only linear mass/volume fits when IV support is too narrow. The main
    notebook bf, its synthetic massless rows and all central fit stores survive.
    ``iv_error_scaling='inherit'`` applies the SAME IV Birge policy as the
    central bf (so scan cases and the central fit use one error treatment).
    """
    if iv_error_scaling=='inherit':
        meta=getattr(getattr(bf,'infinite_volume',None),'metadata',None) or {}
        iv_error_scaling=(meta.get('error_scaling') or {}).get('policy')
    times=required_times(plan,time_spacing)
    if not _missing_iv(bf,times,flow,operators,couplings):
        print('[systematics preparation] existing linear mass/IV support reused',flush=True)
        return bf
    if not getattr(bf,'avg_data',None):raise ValueError('Complete raw processing first')
    # Check ORIGINAL input support before doing a mass or volume fit. Synthetic
    # massless rows can have narrower support and are regenerated separately.
    for bare in couplings:
        for volume,original_masses in bf.data[bare].items():
            for mass in original_masses:
                channel=bf.avg_data[bare][volume][mass][flow]
                for quantity in ('g2','beta'):
                    for op in operators:
                        available={round(float(t),10) for t in channel[f'{quantity}_{op}']}
                        absent=[t for t in times if round(t,10) not in available]
                        if absent:
                            raise ValueError(f'Processed data lack scan times {absent[:4]} for '
                                             f'{bare}/{volume}/{mass}/{op}; expand PROCESS_WINDOW and reprocess')
    scan=copy(bf)
    scan.avg_data={bare:{volume:dict(masses) for volume,masses in volumes.items()}
                   for bare,volumes in bf.avg_data.items()}
    scan.os=list(operators)
    scan._reset_analysis_state();scan._thin=None
    lower,upper=min(times),max(times)
    print(f'[systematics preparation] linear mass and IV fits on [{lower:g},{upper:g}]; '
          'raw processing/covariance reused; central bf preserved',flush=True)
    scan.ch_xtrp(mnt=lower,mxt=upper,exclude=deepcopy(getattr(bf,'_ch_exclude',None)),v=verbosity)
    scan.iv_xtrp(mnt=lower,mxt=upper,exclude=deepcopy(getattr(bf,'_iv_exclude',None)),v=verbosity,
                 error_scaling=iv_error_scaling)
    missing=_missing_iv(scan,times,flow,operators,couplings)
    if missing:raise ValueError(f'Incomplete linear preparation for requested scan: {missing[:4]}')
    return scan


def filter_t0_support(bf,plan,*,time_spacing,flow,operators,couplings,
                      minimum_required_g2=15.9):
    """Keep a window if any measured IV coupling reaches the requested value.

    One bare coupling, operator, and sampled flow time suffice. The screen uses
    the measured central value; fit quality and fitted continuum reach are
    checked later in the analysis.
    """
    required_g2=float(minimum_required_g2)
    if not np.isfinite(required_g2) or required_g2<=0:
        raise ValueError('The required coupling must be positive and finite')
    rows=[];accepted={}
    for window in dict.fromkeys(c['window'] for c in plan):
        times=required_times([dict(window=window)],time_spacing)
        window_rows=[]
        for op in operators:
            maximum=float('-inf')
            crossing=None
            for time_value in times:
                for bare in couplings:
                    g=bf.iv_fits[bare]['g2'][flow][op]
                    key=next((k for k in g if np.isclose(float(k),time_value,rtol=0,atol=1e-9)),None)
                    if key is None:continue
                    value=bf.infinite_volume.model.evaluate(0.,g[key])
                    mean=float(gv.mean(value))
                    if not np.isfinite(mean):continue
                    maximum=max(maximum,mean)
                    if crossing is None and mean>=required_g2:
                        crossing=(time_value,bare)
            window_rows.append(dict(lower=window[0],upper=window[1],operator=op,
                required_g2=required_g2,sampled_times=len(times),
                operator_reaches_threshold=crossing is not None,
                first_reaching_time=None if crossing is None else crossing[0],
                first_reaching_bare_coupling=None if crossing is None else crossing[1],
                maximum_measured_g2=maximum))
        accepted[window]=any(row['operator_reaches_threshold'] for row in window_rows)
        for row in window_rows:
            row['accepted']=accepted[window]
            row['reason']='at least one measured coupling reaches threshold' if accepted[window] else 'no measured coupling reaches threshold'
        rows.extend(window_rows)
    return [case for case in plan if accepted[case['window']]],pd.DataFrame(rows)


def _json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,default=str)+'\n');temporary.replace(path)


def _details(case,options,*,flow,preparation_label):
    return (f'Compactified joint fit; degree {case["degree"]}; matching {options.get("matching_loops",3)}; '
            f'{options.get("prior_mode","empirical_bayes")} priors; '
            f'time spacing={options.get("time_spacing",.1):g}\n'
            f'{flow} flow; Nf=4; {preparation_label}; '
            f'$t/a^2=[{case["window"][0]:g},{case["window"][1]:g}]$; '
            f'cutoff $g^2$ powers={case["cutoff_coupling_powers"]}; $a^2/t$ power=1; '
            f'{case["covariance"]}; UV continuation; one model')


def write_case_outputs(bf,result,gf,case,options,root,*,flow,operators,reference_g2,
                       tolerance,target_g2,limits,plot_groups,details,show=False,blind=None):
    """Use the SAME plotters and Lambda definition as the central notebook."""
    from . import nf4_notebook_plots as plots
    from .compactified_diagnostics import write_parameter_diagnostics,write_parameter_convergence
    from .toolkit_analysis import toolkit_lambda_results,write_toolkit_lambda_outputs
    from .native_error_flow import continuum_source_partition
    from .final_error_budgets import lambda_error_budgets
    from ._analysis_engine.lambda_parameter import ContinuumBetaFunctions
    groups=set(plot_groups);unknown=groups-set(PLOT_GROUPS)
    if unknown:raise ValueError(f'Unknown plot groups {unknown}')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    def hook(fig,window=None,mode=None,figure_name=None):
        return plots.decorate(fig,bf.perturbative_beta_function,details=details,
                              limits=limits.get('lambda'),figure_name=figure_name)
    if 'interpolation' in groups or 'quality' in groups:
        plots.joint_interpolation_outputs(result,bf,root,details=details,windows=(case['window'],),
            limits=limits.get('interpolation'),plot_curves='interpolation' in groups,
            plot_quality='quality' in groups,show=show)
    # Coefficient and quality tables are always saved, even if figures are disabled.
    quality=write_parameter_diagnostics(result,root,show=show,figure_hook=hook)
    if 'coefficient_iterations' in groups:
        write_parameter_convergence(result,root/'parameter_convergence',show=show,figure_hook=hook)
    if 'continuum' in groups:
        plots.joint_continuum_outputs(result,root,bf,details=details,limits=limits.get('continuum'),show=show)
    if 'quality' in groups:
        plots.joint_interpolation_outputs(result,bf,root/'continuum_quality',details=details,
            windows=(case['window'],),plot_curves=False,show=show)
    if 'cutoff_panels' in groups:
        plots.joint_cutoff_outputs(result,root,bf,details=details,target_g2=target_g2,
                                  limits=limits.get('cutoff_panels'),show=show)
    if 'cutoff_slopes' in groups:
        plots.compactified_cutoff_slope_outputs(result,root,bf,details=details,
                                              limits=limits.get('cutoff_slopes'),show=show)
    functions=ContinuumBetaFunctions.from_joint(result,uv_region='all',minimum_uv_loops=2)
    functions.save(root/'continuum_functions.npz')
    if 'uv' in groups:
        plots.compactified_uv_continuation_outputs(functions,root,bf,details=details,
                                                 limits=limits.get('uv'),show=show)
    _,normalizations=toolkit_lambda_results(result,reference_g2=reference_g2,tolerance=tolerance,functions=functions,blind=blind)
    if 'lambda' in groups:
        table=write_toolkit_lambda_outputs(normalizations,root,figure_hook=hook,show=show,
                                          operator_colors=plots.OP_COLORS,operator_labels=plots.OP_LABELS)
    else:
        from ._analysis_engine.lambda_parameter import LambdaScheme
        table=pd.DataFrame([dict(operator=op,scheme=scheme.value,mean=float(gv.mean(value.value(scheme).value)),
                                sdev=float(gv.sdev(value.value(scheme).value)),blinded=True,
                                blind_id=value.gradient_flow.blind_id)
                           for op,value in normalizations.items() for scheme in LambdaScheme])
        table.to_csv(root/'compactified_lambda_blinded.csv',index=False)
    if 'lambda_budget' in groups:
        partition=continuum_source_partition(result,functions,bf,root/'error_flow')
        lambda_error_budgets(normalizations,bf,root/'lambda_error_budget',partition=partition,
                            details=details,show=show)
    table['minimum_Q_percent']=float(quality.Q_percent.min())
    table['maximum_loss_over_expected']=float(quality.loss_over_expected.max())
    return table


def run_lambda_scan(bf,gf,plan,base_options,output_root,*,flow,operators,couplings,
                    reference_g2=8*np.pi**2/5,tolerance=1e-8,target_g2=(1.,3.,6.,10.,15.),
                    limits=None,plot_groups=PLOT_GROUPS,workers=None,show=False,stop_on_error=False,
                    preparation_label='TLN; linear mass and 1/V; lugsail covariance',run_label=None,
                    t0_audit=None,selection_record=None,blind=None,birge_second_pass=False):
    """Run on explicit invocation only; write a status/manifest after every case.

    Completed cases are not silently reused across datasets. Every execution
    creates a new run directory; the central notebook objects are never replaced.
    """
    from .toolkit_analysis import make_joint_configuration,run_joint_analysis
    if not plan:raise ValueError('No eligible scan cases; inspect the measured t0 coverage audit')
    validate_scan_plan(gf,plan,base_options,flow=flow,operators=operators,workers=workers)
    missing=_missing_iv(bf,required_times(plan,base_options.get('time_spacing',.1)),flow,operators,couplings)
    if missing:raise ValueError(f'Run scan preparation first; missing IV support: {missing[:3]}')
    tag=run_label or datetime.now(timezone.utc).strftime('scan_%Y%m%dT%H%M%S_%fZ')
    if Path(tag).name!=tag or tag in ('.','..'):raise ValueError('run_label must be one directory name')
    root=Path(output_root)/tag
    root.mkdir(parents=True,exist_ok=False)
    settings=dict(plan=plan,base_options=base_options,flow=flow,operators=operators,couplings=couplings,
                  reference_g2=reference_g2,tolerance=tolerance,plot_groups=plot_groups,
                  preparation_label=preparation_label,lambda_blinded=True,
                  blind_id=None if blind is None else blind.identity,
                  selection_record=selection_record,
                  cases_parallel=1,workers_per_case=workers or base_options.get('workers',1),
                  joint_birge_second_pass=bool(birge_second_pass),
                  iv_error_scaling=((getattr(getattr(bf,'infinite_volume',None),'metadata',None) or {})
                                    .get('error_scaling') or {}).get('policy'))
    _json(root/'scan_configuration.json',settings)
    if t0_audit is not None:t0_audit.to_csv(root/'t0_support_audit.csv',index=False)
    from .systematics_preparation_plots import write_preparation_outputs
    write_preparation_outputs(bf,root/'shared_preparation',windows=tuple(dict.fromkeys(c['window'] for c in plan)),
                              flow=flow,operators=operators,details=preparation_label,show=show)
    statuses=[];rows=[];started=time.monotonic()
    for number,case in enumerate(plan,1):
        directory=root/case['case_id'];directory.mkdir(parents=True,exist_ok=False)
        options=case_options(base_options,case,workers=workers)
        details=_details(case,options,flow=flow,preparation_label=preparation_label)
        _json(directory/'case_configuration.json',dict(case=case,options=options,details=details,
             shared_preparation=os.path.relpath(root/'shared_preparation',directory),lambda_blinded=True))
        (directory/'PREPARATION_PLOTS.txt').write_text('Shared linear preparation plots: '+
            str(root/'shared_preparation'/f't_{_tag(case["window"][0])}_{_tag(case["window"][1])}')+'\n')
        print(f'[Lambda scan {number}/{len(plan)}] {case["case_id"]}: fitting',flush=True)
        status=dict(case_id=case['case_id'],status='running');case_started=time.monotonic()
        _json(directory/'STATUS.json',status)
        result=None
        try:
            configuration=make_joint_configuration(gf,windows=(case['window'],),flow=flow,
                                                   operators=operators,**options)
            result=run_joint_analysis(bf,gf,configuration,flow=flow,operators=operators,couplings=couplings,
                                      birge_second_pass=birge_second_pass)
            print(f'[Lambda scan {number}/{len(plan)}] fit complete; saving diagnostics and integrating',flush=True)
            values=write_case_outputs(bf,result,gf,case,options,directory,flow=flow,operators=operators,
                reference_g2=reference_g2,tolerance=tolerance,target_g2=target_g2,limits=limits or {},
                plot_groups=plot_groups,details=details,show=show,blind=blind)
            for row in values.to_dict('records'):
                rows.append(dict(**row,case_id=case['case_id'],lower=case['window'][0],upper=case['window'][1],
                                 degree=case['degree'],cutoff_powers_tag=case['cutoff_powers_tag'],
                                 covariance=case['covariance'],mass_form=case['mass_form'],
                                 volume_form=case['volume_form'],uv_method=case['uv_method']))
            artifacts=sorted(str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file())
            status.update(status='complete',artifacts=artifacts)
            _json(directory/'RUN_COMPLETE.json',dict(case=case,lambda_blinded=True,artifacts=artifacts))
        except Exception as error:
            status.update(status='failed',error_type=type(error).__name__,error=str(error))
            (directory/'failure.txt').write_text(traceback.format_exc())
            print(f'[Lambda scan {number}/{len(plan)}] FAILED: {type(error).__name__}: {error}',flush=True)
            if stop_on_error:raise
        finally:
            status['seconds']=time.monotonic()-case_started
            _json(directory/'STATUS.json',status);statuses.append(status)
            pd.DataFrame(rows).to_csv(root/'lambda_scan_results_blinded.csv',index=False)
            pd.DataFrame([{k:v for k,v in s.items() if k!='artifacts'} for s in statuses]).to_csv(
                root/'scan_status.csv',index=False)
            result=None;gc.collect()
        elapsed=time.monotonic()-started
        print(f'[Lambda scan] {number}/{len(plan)} attempted; '
              f'{sum(s["status"]=="complete" for s in statuses)} complete; '
              f'estimated remaining {elapsed/number*(len(plan)-number)/60:.1f} min (running average)',flush=True)
    _json(root/'SCAN_FINISHED.json',dict(planned=len(plan),complete=sum(s['status']=='complete' for s in statuses),
        failed=sum(s['status']=='failed' for s in statuses),all_cases_complete=all(s['status']=='complete' for s in statuses)))
    return SimpleNamespace(root=root,plan=plan,results=pd.DataFrame(rows),statuses=pd.DataFrame(statuses))


def compare_lambda_scan(scan,reference,*,minimum_q_percent=None,show=True):
    """One-factor shifts and the combined factorial envelope, NOT a BMA error."""
    import matplotlib.pyplot as plt
    from .nf4_notebook_plots import OP_COLORS,OP_LABELS,decorate
    from .blinding import add_blinded_watermark
    data=scan.results.copy()
    if data.empty:raise ValueError('No completed Lambda cases; inspect scan_status.csv and failure.txt')
    if 'blind_id' in data and data.blind_id.dropna().nunique()>1:
        raise ValueError('Cannot compare Lambda results with different blind identities')
    data['accepted_for_comparison']=True
    if minimum_q_percent is not None:
        if not 0<=minimum_q_percent<=100:raise ValueError('Q threshold must be in [0,100] percent')
        data['accepted_for_comparison']=data.minimum_Q_percent>=minimum_q_percent
    reference_mask=(np.isclose(data.lower,reference['window'][0]) & np.isclose(data.upper,reference['window'][1]) &
        (data.degree==reference['degree']) & (data.cutoff_powers_tag==reference['cutoff_powers_tag']) &
        (data.covariance==reference['covariance']))
    ref=data[reference_mask & data.accepted_for_comparison]
    data['reference_relative_shift_percent']=np.nan
    envelopes=[];missing_reference=[]
    for (op,scheme),group in data.groupby(['operator','scheme'],sort=False):
        chosen=ref[(ref.operator==op)&(ref.scheme==scheme)]
        if len(chosen)!=1:
            missing_reference.append(dict(operator=op,scheme=scheme))
            print(f'[Lambda comparison] {op}/{scheme}: reference missing or rejected; no shifts assigned',flush=True)
            continue
        center=float(chosen['mean'].iloc[0]);r=chosen.iloc[0]
        data.loc[group.index,'reference_relative_shift_percent']=100*(group['mean']/center-1)
        valid=group[group.accepted_for_comparison]
        for axis in ('window','degree','cutoff_powers_tag','covariance','combined'):
            mask=np.ones(len(valid),bool)
            if axis!='combined':
                if axis!='window':mask &= np.isclose(valid.lower,r.lower)&np.isclose(valid.upper,r.upper)
                for key in ('degree','cutoff_powers_tag','covariance'):
                    if key!=axis:mask &= valid[key]==r[key]
            tested=valid.loc[mask]
            varied=(len(set(zip(tested.lower,tested.upper))) if axis=='window' else
                    tested[axis].nunique() if axis!='combined' else len(tested))
            envelopes.append(dict(operator=op,scheme=scheme,choice=axis,number_of_cases=len(tested),
                varied=bool(varied>1),maximum_absolute_shift_percent=(
                    float(np.max(np.abs(100*(tested['mean']/center-1)))) if len(tested) else np.nan),
                policy='Maximum absolute central-value shift; sensitivity envelope, not a posterior SD'))
    data.to_csv(scan.root/'lambda_scan_comparison_blinded.csv',index=False)
    table=pd.DataFrame(envelopes);table.to_csv(scan.root/'lambda_scan_sensitivity_envelopes.csv',index=False)
    _json(scan.root/'comparison_policy.json',dict(reference=reference,minimum_Q_percent=minimum_q_percent,
        missing_reference=missing_reference,
        all_cases_complete=all(s=='complete' for s in scan.statuses.status),
        fixed_not_assessed=['linear mass form','linear volume form','UV continuation',
                           *(['Bruno-Sommer covariance'] if data.covariance.nunique()==1 else [])],
        policy='No BMA, no independent-data interpretation, no automatic quadrature sum across scan axes. '
               'Failures and missing reference cases remain explicit. Central and scan errors are correlated.'))
    assessment=assess_lambda_scan_uncertainty(data, ref, scan.statuses, scan.root,
                                               minimum_q_percent=minimum_q_percent, show=show)
    for scheme,part in data.groupby('scheme'):
        degrees=sorted(part.degree.unique());cuts=sorted(part.cutoff_powers_tag.unique())
        fig,axes=plt.subplots(len(cuts),len(degrees),figsize=(6*len(degrees),4.8*len(cuts)),
                              squeeze=False,sharey=True)
        windows=sorted(set(zip(part.lower,part.upper)))
        for row,cut in enumerate(cuts):
            for col,degree in enumerate(degrees):
                ax=axes[row,col]
                for op,r in ref[ref.scheme==scheme].groupby('operator'):
                    ax.axhline(float(r['mean'].iloc[0]),color=OP_COLORS.get(op,'0.3'),ls='--',lw=.8,alpha=.6)
                for (op,covariance),operator in part[(part.degree==degree)&(part.cutoff_powers_tag==cut)].groupby(['operator','covariance']):
                    x=np.array([windows.index((r.lower,r.upper)) for r in operator.itertuples()])
                    covariances=sorted(part.covariance.unique())
                    x=x+(covariances.index(covariance)-.5*(len(covariances)-1))*.12
                    accepted=operator.accepted_for_comparison.to_numpy()
                    for take,marker,alpha in ((accepted,'o',1.),(~accepted,'x',.35)):
                        if np.any(take):
                            ax.errorbar(x[take],operator['mean'].to_numpy()[take],
                                yerr=operator.sdev.to_numpy()[take],fmt=marker,alpha=alpha,
                                color=OP_COLORS.get(op,'0.3'),label=(OP_LABELS.get(op,op)+
                                (f' / {covariance}' if len(covariances)>1 else '')) if marker=='o' else None)
                ax.set_xticks(range(len(windows)),[f'[{lo:g},{hi:g}]' for lo,hi in windows],rotation=45,fontsize=9)
                ax.set(xlabel=r'$t/a^2$ window',ylabel=r'$\sqrt{8t_0}\Lambda$ (blinded)')
                ax.text(.03,.97,f'degree {degree}; cutoff powers {cut}',transform=ax.transAxes,va='top',fontsize=10)
        axes[-1,-1].legend(frameon=False,fontsize=10)
        fig.tight_layout()
        decorate(fig,None,details=f'Lambda systematic comparison; {scheme}; compactified joint fits; '
                 f'{len(scan.plan)} requested cases; original shared ensembles; '+
                 'linear mass and volume; UV continuation; dashed reference; correlated data across choices')
        add_blinded_watermark(fig)
        for ext in ('pdf','png'):fig.savefig(scan.root/f'lambda_systematics_comparison_{scheme}.{ext}',bbox_inches='tight',dpi=180)
        if show:plt.show()
        plt.close(fig)
    return data,table


def assess_lambda_scan_uncertainty(data, reference_rows, statuses, output_root, *,
                                   minimum_q_percent=None, show=True):
    """Assign the full accepted factorial envelope as one declared scan uncertainty.

    This envelope is a sensitivity convention, not a posterior standard deviation.
    It covers only the scanned axes and remains conditional on case acceptance.
    """
    import matplotlib.pyplot as plt
    from .nf4_notebook_plots import OP_COLORS, OP_LABELS
    from .blinding import add_blinded_watermark
    root=Path(output_root)
    complete=bool(len(statuses) and (statuses.status=='complete').all())
    rows=[]
    for (op,scheme), group in data.groupby(['operator','scheme'],sort=False):
        ref=reference_rows[(reference_rows.operator==op)&(reference_rows.scheme==scheme)]
        if len(ref)!=1:
            continue
        chosen=ref.iloc[0]
        accepted=group[group.accepted_for_comparison]
        if len(accepted)<2:
            continue
        central=float(chosen['mean']); statistical=float(chosen.sdev)
        systematic=float(np.max(np.abs(accepted['mean'].to_numpy(dtype=float)-central)))
        combined=float(np.hypot(statistical,systematic))
        rows.append(dict(operator=op,scheme=scheme,reference_mean_blinded=central,
            statistical_sdev_blinded=statistical,assessed_scan_systematic_blinded=systematic,
            combined_blinded=combined,statistical_percent=100*statistical/abs(central),
            scan_systematic_percent=100*systematic/abs(central),
            combined_percent=100*combined/abs(central),
            accepted_cases=len(accepted),requested_cases=len(group),all_cases_complete=complete,
            assessment_scope='Accepted scan axes only; fixed mass/volume/UV and covariance choices unassessed'))
    table=pd.DataFrame(rows,columns=('operator','scheme','reference_mean_blinded',
        'statistical_sdev_blinded','assessed_scan_systematic_blinded','combined_blinded',
        'statistical_percent','scan_systematic_percent','combined_percent',
        'accepted_cases','requested_cases','all_cases_complete','assessment_scope'))
    table.to_csv(root/'lambda_scan_assessed_uncertainty_blinded.csv',index=False)
    _json(root/'lambda_scan_uncertainty_policy.json',dict(
        systematic='Maximum absolute central-value shift from the predeclared reference among accepted cases',
        statistical='Propagated reference-fit Lambda standard deviation',
        combined='sqrt(statistical**2 + assessed_scan_systematic**2), a declared reporting convention',
        minimum_q_percent=minimum_q_percent,all_cases_complete=complete,
        limitations='Cases use the same data and are correlated. The envelope is not a probability-based one-sigma error. '
                    'Unscanned mass/volume forms, UV continuation, and covariance estimation remain unassessed.'))
    if table.empty:
        return table
    for scheme, part in table.groupby('scheme',sort=False):
        fig,ax=plt.subplots(figsize=(9,max(4,1.2*len(part)+2)))
        for index,row in enumerate(part.itertuples()):
            color=OP_COLORS.get(row.operator,'0.3')
            ax.errorbar(row.reference_mean_blinded,index-.18,xerr=row.statistical_sdev_blinded,
                        fmt='o',color='0.45',capsize=3,elinewidth=1.5,
                        label='Propagated statistical' if index==0 else None)
            ax.errorbar(row.reference_mean_blinded,index,xerr=row.assessed_scan_systematic_blinded,
                        fmt='s',color=color,capsize=3,elinewidth=2,
                        label='Assessed scan systematic' if index==0 else None)
            ax.errorbar(row.reference_mean_blinded,index+.18,xerr=row.combined_blinded,
                        fmt='D',color='black',capsize=4,elinewidth=2,
                        label='Quadrature combined' if index==0 else None)
            ax.text(row.reference_mean_blinded+row.combined_blinded,index+.29,
                    f'stat {row.statistical_percent:.2f}%  scan {row.scan_systematic_percent:.2f}%  '
                    f'combined {row.combined_percent:.2f}%',fontsize=9,va='bottom')
        ax.set_yticks(range(len(part)),[OP_LABELS.get(op,op) for op in part.operator])
        ax.set_xlabel(r'$\sqrt{8t_0}\Lambda$ (blinded)')
        ax.set_title(f'{scheme}: reference statistical and assessed scan uncertainty')
        ax.legend(frameon=False,fontsize=9,loc='best')
        fig.text(.04,.02,'Scan systematic = largest accepted shift. Fixed choices unassessed.'+
                 ('' if complete else ' SCAN INCOMPLETE.'),fontsize=9)
        ax.margins(x=.25);fig.subplots_adjust(bottom=.2,left=.16,right=.8)
        add_blinded_watermark(fig)
        for ext in ('pdf','png'):
            fig.savefig(root/f'lambda_scan_statistical_systematic_combined_{scheme}.{ext}',
                        bbox_inches='tight',dpi=180)
        if show:plt.show()
        plt.close(fig)
    return table
