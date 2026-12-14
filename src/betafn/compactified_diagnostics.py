"""Coefficient and prior-coordinate diagnostics of completed joint fits."""
from pathlib import Path
from dataclasses import replace
import numpy as np
import gvar as gv
import pandas as pd


def member_diagnostics(member, observable=None):
    bound=member.bound
    parameters=np.asarray(gv.gvar_factory()(member.evidence.means,
                            member.prediction_covariance),object)
    model=bound.model.continuum
    hyper=dict(member.evidence.hyperparameters)
    # EB widths are fitted; reconstruct the actual fitted prior coordinates.
    if hyper:
        updates={k:v for k,v in hyper.items() if hasattr(model,k)}
        if updates:
            model=replace(model,**updates)
            bound=replace(bound,model=replace(bound.model,continuum=model))
        if 'cutoff_width' in hyper:
            artifacts=bound.model.artifacts
            artifacts=replace(artifacts,prior_widths=(hyper['cutoff_width'],)*artifacts.parameter_count)
            bound=replace(bound,model=replace(bound.model,artifacts=artifacts))
    k=bound.continuum.parameter_count
    names=[f'q_{i}' for i in range(model.matching_loops,model.degree+1)]
    operators=bound.observables or (observable or getattr(member,'observable','operator'),)
    artifacts=bound.model.artifacts
    for op in operators:
        powers=getattr(artifacts,'powers',None)
        names.extend([f'd_{op}_{i}_{j}' for i,j in powers] if powers is not None
                     else [f'e_{op}_{i}' for i in range(artifacts.parameter_count)])
    if len(names)!=len(parameters):
        raise ValueError('Coefficient labels do not match joint parameter vector')
    root,target=bound.gaussian_prior
    prior_coordinates=(root@parameters[:root.shape[1]]-target) if len(target) else np.array([],object)
    penalty=float(np.sum(np.asarray(gv.mean(prior_coordinates),float)**2))
    return parameters,names,prior_coordinates,penalty


def fitted_prior_marginals(member):
    """Proper marginal priors only; unpenalized directions have no finite band."""
    bound=member.bound
    model=bound.model.continuum
    updates={k:v for k,v in member.evidence.hyperparameters if hasattr(model,k)}
    if updates:
        bound=replace(bound,model=replace(bound.model,continuum=replace(model,**updates)))
    hyper=dict(member.evidence.hyperparameters)
    if 'cutoff_width' in hyper:
        artifacts=bound.model.artifacts
        bound=replace(bound,model=replace(bound.model,artifacts=replace(
            artifacts,prior_widths=(hyper['cutoff_width'],)*artifacts.parameter_count)))
    root,target=bound.gaussian_prior
    k=bound.parameter_count
    mean=np.full(k,np.nan);sd=np.full(k,np.nan)
    if not len(target):return mean,sd
    matrix=np.zeros((len(target),k));matrix[:,:root.shape[1]]=root
    u,s,vt=np.linalg.svd(matrix,full_matrices=True)
    rank=int(np.sum(s>max(matrix.shape)*np.finfo(float).eps*s[0]))
    basis=vt[:rank].T
    center=basis@((u[:,:rank].T@target)/s[:rank])
    variance=np.sum((basis/s[:rank])**2,axis=1)
    # A raw coefficient with any unconstrained null component has an improper
    # marginal, even if the Moore-Penrose diagonal happens to be finite.
    proper=np.sum(vt[rank:]**2,axis=0)<1e-12
    mean[proper]=center[proper];sd[proper]=np.sqrt(variance[proper])
    return mean,sd


def write_parameter_convergence(result,output_root,*,show=True,figure_hook=None):
    """One figure per fitted coefficient, against accepted optimizer iteration."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from IPython.display import display
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    rows=[];missing=[]
    for curve in result.curves:
        for index,member in enumerate(getattr(curve,'members',(curve,))):
            values,names,_,_=member_diagnostics(member,curve.observable)
            trace=np.asarray(getattr(member.evidence,'parameter_trace',()),float)
            if not trace.size:
                missing.append(f'{curve.observable}/model{index}')
                continue
            if trace.ndim!=2 or trace.shape[1]!=len(names):
                raise ValueError('Stored coefficient trace has the wrong shape')
            means,sds=fitted_prior_marginals(member)
            for j,name in enumerate(names):
                fig,ax=plt.subplots(figsize=(8,4.8))
                iterations=np.arange(len(trace))
                if np.isfinite(sds[j]):
                    ax.axhspan(means[j]-sds[j],means[j]+sds[j],color='0.8',
                               alpha=.65,label='Prior mean +/- 1 SD')
                ax.plot(iterations,trace[:,j],'o-',color='#003366',ms=4,label=name)
                final=float(gv.mean(values[j]));error=float(gv.sdev(values[j]))
                ax.errorbar([iterations[-1]],[final],yerr=[error],fmt='s',color='#b22222',
                            capsize=3,label=f'Final: {values[j]}')
                ax.set(xlabel='Accepted optimizer iteration (0 = initialization)',ylabel=name)
                if len(trace)==1:
                    ax.set_xlim(-.5,.5);ax.set_xticks([0])
                else:
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.legend(frameon=False,fontsize=10);fig.tight_layout()
                tag=f'{curve.observable}_model{index}_{name}'
                if figure_hook is not None:figure_hook(fig,figure_name=f'compactified_convergence_{tag}')
                for ext in ('pdf','png'):
                    fig.savefig(root/f'compactified_convergence_{tag}.{ext}',bbox_inches='tight')
                if show:display(fig)
                plt.close(fig)
                rows.extend(dict(operator=curve.observable,model=index,parameter=name,
                    iteration=int(i),value=float(v),prior_mean=means[j],prior_sd=sds[j])
                    for i,v in enumerate(trace[:,j]))
    if missing:
        raise RuntimeError('These saved fits predate iteration recording; rerun only model fitting '
                           'and downstream diagnostic cells: '+', '.join(missing))
    table=pd.DataFrame(rows)
    table.to_csv(root/'compactified_parameter_iterations.csv',index=False)
    return table


def write_parameter_diagnostics(result,output_root,*,show=True,figure_hook=None):
    """Two combined figures: continuum and cutoff coefficients, with row priors.

    Every band uses that coefficient's actual marginal prior in raw units.
    Band colors distinguish parameters; marker colors identify energy operators.
    Flat directions have no finite band. Fits and uncertainties are only read.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Patch
    from matplotlib.lines import Line2D
    from IPython.display import display
    from .joint_fit_reporting import joint_quality_row
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    rows=[];quality=[];groups={'continuum':[],'cutoff':[]}
    op_colors={'p':'#d62728','c':'#228b22','s':'#003366','common':'#555555'}
    op_labels={'p':'Wilson','c':'Clover','s':'Symanzik','common':'Common'}
    def parameter_label(name):
        head,*indices=name.split('_')
        return '$'+head+'_{'+','.join(indices)+'}$' if indices else '$'+head+'$'
    for curve in result.curves:
        for index,member in enumerate(getattr(curve,'members',(curve,))):
            values,names,coordinates,penalty=member_diagnostics(member,curve.observable)
            means,sds=fitted_prior_marginals(member)
            q=joint_quality_row(member,observable=curve.observable,result=result,curve=curve)
            q.update(operator=curve.observable,model=index,evaluations=member.evidence.evaluations,
                prior_mode=('empirical_bayes' if member.evidence.hyperparameters else
                            'fixed' if len(coordinates) else 'none'))
            quality.append(q)
            for j,(name,value) in enumerate(zip(names,values)):
                record=dict(operator=curve.observable,model=index,parameter=name,
                    mean=float(gv.mean(value)),sdev=float(gv.sdev(value)),
                    prior_mean=means[j],prior_sd=sds[j],fixed=False)
                rows.append(record)
                group='continuum' if j<member.bound.continuum.parameter_count else 'cutoff'
                # Cutoff names also carry their operator; use its marker color.
                operator=name.split('_')[1] if name.startswith('d_') else curve.observable
                base='_'.join((name.split('_')[0],*name.split('_')[2:])) if name.startswith('d_') else name
                groups[group].append((record,operator,base,str(value)))
            fixed=member.bound.model.continuum.fixed_coefficients(member.bound.theory)
            rows.extend(dict(operator=curve.observable,model=index,parameter=f'q_{i}',
                mean=float(v),sdev=0.,fixed=True) for i,v in enumerate(fixed))
    for group,records in groups.items():
        fig,ax=plt.subplots(figsize=(13,max(5,.53*len(records)+3.8)))
        bases=list(dict.fromkeys(base for _,_,base,_ in records))
        band_colors={base:plt.get_cmap('tab10')(i%10) for i,base in enumerate(bases)}
        prior_bases=[];operators=[];labels=[]
        for y,(row,operator,base,value) in enumerate(records):
            if np.isfinite(row['prior_sd']):
                ax.add_patch(Rectangle((row['prior_mean']-row['prior_sd'],y-.34),
                    2*row['prior_sd'],.68,facecolor=band_colors[base],alpha=.20,edgecolor='none'))
                ax.vlines(row['prior_mean'],y-.32,y+.32,color=band_colors[base],alpha=.55,lw=1)
                prior_text=f"prior {row['prior_mean']:.5g} +/- {row['prior_sd']:.3g}"
                if base not in prior_bases:prior_bases.append(base)
            else:prior_text='no coefficient prior'
            ax.errorbar(row['mean'],y,xerr=row['sdev'],fmt='o',capsize=4,
                color=op_colors.get(operator,'0.3'),zorder=3)
            if operator not in operators:operators.append(operator)
            labels.append(f"{op_labels.get(operator,operator)} / model {row['model']}: "
                          f"{parameter_label(row['parameter'])} = {value}   ({prior_text})")
        ax.set_yticks(range(len(records)),labels,fontsize=9)
        ax.set_xlabel('Fitted coefficient (raw units)')
        # Reserve space below the rows for the legend and analysis watermark.
        ax.set_ylim(len(records)+4,-.75)
        ax.grid(axis='x',alpha=.15)
        handles=[Line2D([],[],marker='o',ls='none',color=op_colors.get(op,'0.3'),
            label=op_labels.get(op,op)) for op in operators]
        handles.extend(Patch(facecolor=band_colors[base],alpha=.20,
            label=f'{parameter_label(base)} prior +/- 1 SD') for base in prior_bases)
        if handles:ax.legend(handles=handles,frameon=False,fontsize=9,ncol=3,loc='lower right')
        if not records:ax.text(.5,.5,'No fitted coefficients in this group',transform=ax.transAxes,ha='center')
        fig.tight_layout()
        stem=f'compactified_{group}_parameters_with_priors'
        if figure_hook is not None:figure_hook(fig,figure_name=stem)
        for ext in ('pdf','png'):fig.savefig(root/f'{stem}.{ext}',bbox_inches='tight')
        if show:display(fig)
        plt.close(fig)
    pd.DataFrame(rows).to_csv(root/'compactified_coefficients.csv',index=False)
    table=pd.DataFrame(quality);table.to_csv(root/'compactified_joint_quality_details.csv',index=False)
    (root/'compactified_coefficients.txt').write_text(pd.DataFrame(rows).to_string(index=False)+'\n')
    return table


def write_empirical_bayes_audit(result, output_root):
    """Audit actual fitted prior coordinates; never force coefficients into priors.

    Gaussian widths are not bounds. Near-bound hyperparameters and prior-limited
    directions are diagnostics, not automatic scientific model rejection.
    """
    from ._analysis_engine.fitting.empirical_bayes import _bounds
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    pulls=[];coefficients=[];hypers=[];summaries=[]
    for curve in result.curves:
        for index,member in enumerate(getattr(curve,'members',(curve,))):
            values,names,coordinates,penalty=member_diagnostics(member,curve.observable)
            means,sds=fitted_prior_marginals(member)
            h=dict(member.evidence.hyperparameters)
            model=member.bound.model.continuum
            names_h=model.hyperparameter_names if h else ()
            if 'cutoff_width' in h:names_h=(*names_h,'cutoff_width')
            for j,z in enumerate(coordinates):
                pulls.append(dict(operator=curve.observable,model=index,coordinate=j,
                    normalized_prior_pull=float(gv.mean(z)),posterior_sd_in_prior_units=float(gv.sdev(z)),
                    prior_definition='R*theta-target; standard normal prior',
                    interpretation='Gaussian prior is not a hard interval'))
            for name in names_h:
                if name not in h:continue
                lower,upper=_bounds(name);value=h[name]
                distance=min(abs(np.log(value/lower)),abs(np.log(value/upper)))
                unused=(name=='taylor_decay' and model.taylor_orders==1)
                hypers.append(dict(operator=curve.observable,model=index,hyperparameter=name,value=value,
                    lower=lower,upper=upper,active_bound=bool(h.get(name+'_at_bound',False)),
                    near_bound=distance<1e-3,structurally_unused=unused,
                    normalized_moment_score=h.get('normalized_score_'+name,np.nan),
                    optimizer_success=h.get('hyperparameter_optimizer_success',np.nan),
                    optimizer_optimality=h.get('hyperparameter_optimizer_optimality',np.nan),
                    outer_iterations=h.get('hyperparameter_outer_iterations',np.nan),
                    adaptation_response_propagated=h.get('hyperparameter_response_propagated',np.nan)))
            for j,(name,value) in enumerate(zip(names,values)):
                coefficients.append(dict(operator=curve.observable,model=index,parameter=name,
                    posterior_mean=float(gv.mean(value)),posterior_sd=float(gv.sdev(value)),
                    marginal_prior_mean=means[j],marginal_prior_sd=sds[j],
                    posterior_to_prior_sd=(float(gv.sdev(value))/sds[j] if np.isfinite(sds[j]) else np.nan),
                    interpretation='Proper marginal prior' if np.isfinite(sds[j]) else 'No proper marginal prior (flat direction)'))
            q=member.evidence.quality
            summaries.append(dict(operator=curve.observable,model=index,prior_penalty=penalty,
                normalized_prior_coordinates=len(coordinates),
                maximum_absolute_prior_pull=max((abs(float(gv.mean(z))) for z in coordinates),default=np.nan),
                gaussian_prior_count=member.bound.gaussian_prior_count,
                cutoff_priors=('empirical_bayes' if 'cutoff_width' in h else
                               'declared' if getattr(member.bound.model.artifacts,'prior_widths',None) else 'flat'),
                Q_percent=100*q.q_value,Q_description=q.q_method,
                note='Q is conditional on selected EB hyperparameters; inner coefficient traces are not EB outer iterations'))
    outputs={'prior_coordinates':pd.DataFrame(pulls),'coefficient_priors':pd.DataFrame(coefficients),
             'hyperparameters':pd.DataFrame(hypers),
             'summary':pd.DataFrame(summaries)}
    for name,frame in outputs.items():frame.to_csv(root/f'compactified_eb_{name}.csv',index=False)
    return outputs
