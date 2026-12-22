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


def _fitted_bound(member):
    """The member's bound with any empirical-Bayes widths put back in."""
    bound=member.bound
    model=bound.model.continuum
    hyper=dict(member.evidence.hyperparameters)
    updates={k:v for k,v in hyper.items() if hasattr(model,k)}
    if updates:
        model=replace(model,**updates)
        bound=replace(bound,model=replace(bound.model,continuum=model))
    if 'cutoff_width' in hyper:
        artifacts=bound.model.artifacts
        bound=replace(bound,model=replace(bound.model,artifacts=replace(
            artifacts,prior_widths=(hyper['cutoff_width'],)*artifacts.parameter_count)))
    return bound


def prior_coordinate_labels(model, count, *, usetex=True):
    """Names of the prior coordinates z_j: Taylor orders as 'n-loop', w-coefficients as w^k."""
    basis=getattr(model,'prior_basis',None)
    if basis not in ('w','taylor','hybrid'):
        return [f'z{j}' for j in range(count)]
    begin=model.matching_loops if model.prior_start is None else model.prior_start
    continuum=model.prior_parameter_count if model.prior_width is not None else 0
    taylor=model.taylor_orders if basis=='hybrid' else (continuum if basis=='taylor' else 0)
    labels=[f'{begin+1+j}-loop' for j in range(min(taylor,continuum))]
    labels+=[(rf'$w^{{{begin+j}}}$' if usetex else f'w^{begin+j}') for j in range(taylor,continuum)]
    labels+=[f'cutoff {j}' for j in range(count-len(labels))]
    return labels[:count]


def prior_coordinate_table(result):
    """Posterior of every Gaussian-prior coordinate in prior units, z = R theta - t.

    Before the data z ~ N(0,1) componentwise (the prior is diagonal in these
    coordinates, unlike in the raw coefficients). The posterior mean and SD
    use the member's full within-member covariance (sampling response plus
    prior shrinkage), so the SD is <1 by the information the data add. With
    empirical Bayes the widths sigma_j are the fitted ones.
    four_loop_theory_z: the computed b3^GF (theory/four_loop_gf.py) in the
    same units, when the first coordinate is the free four-loop Taylor
    coefficient (three matched loops).
    """
    rows=[]
    for curve in result.curves:
        members=getattr(curve,'members',(curve,))
        weights=getattr(curve,'weights',(1.,)*len(members))
        for index,(member,weight) in enumerate(zip(members,weights)):
            bound=_fitted_bound(member)
            model=bound.model.continuum
            if getattr(model,'prior_basis',None)=='smooth':
                continue
            root,target=bound.gaussian_prior
            if not len(target):
                continue
            k=root.shape[1]
            mean=np.asarray(member.evidence.means[:k],float)
            covariance=np.asarray(member.prediction_covariance,float)[:k,:k]
            z=root@mean-target
            sd=np.sqrt(np.maximum(np.diag(root@covariance@root.T),0.))
            labels=prior_coordinate_labels(model,len(z))
            plain=prior_coordinate_labels(model,len(z),usetex=False)
            theory_z=np.nan
            begin=model.matching_loops if model.prior_start is None else model.prior_start
            if (model.matching_loops==3 and begin==3 and model.prior_basis in ('taylor','hybrid')
                    and model.prior_width is not None):
                # bound.theory is the plain three-coefficient tuple; the nf lives on result.theory.
                four=getattr(getattr(result,'theory',None),'four_loop_coefficient',None)
                if four is not None:
                    theory_z=four/float(model.prior_scales()[0])
            window=getattr(member,'window',None)
            for j in range(len(z)):
                rows.append(dict(operator=curve.observable,member=index,window=window,weight=float(weight),
                    matching_loops=model.matching_loops,coordinate=plain[j],label=labels[j],
                    prior_sd=float(model.prior_scales()[j]) if j<len(model.prior_scales()) else np.nan,
                    posterior_mean_over_prior_sd=float(z[j]),posterior_sd_over_prior_sd=float(sd[j]),
                    four_loop_theory_z=theory_z if j==0 else np.nan,
                    empirical_bayes=bool(member.evidence.hyperparameters)))
    return pd.DataFrame(rows)


def write_prior_coordinate_figure(result,output_root,*,show=True,figure_hook=None,stem='compactified_prior_vs_fit'):
    """Fitted coefficients against their priors, in the coordinates the prior is defined in.

    One panel per operator (or common continuum): z_j/sigma_j^prior with the
    prior's +-1 band, one marker per member (window, weight). Raw-unit
    coefficient bands are misleading: the prior acts on Taylor and w
    coordinates with very different scales and, for Taylor rows, on linear
    combinations of raw coefficients. With three matched loops the computed
    four-loop GF coefficient is overlaid on the '4-loop' column; with four
    matched loops that coefficient is fixed and the first column is 5-loop.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    table=prior_coordinate_table(result)
    table.to_csv(root/f'{stem}.csv',index=False)
    figures={}
    if table.empty:
        return table,figures
    operators=list(dict.fromkeys(table['operator']))
    op_labels={'p':'Wilson','c':'Clover','s':'Symanzik','common':'Common'}
    fig,axes=plt.subplots(len(operators),1,figsize=(11,3.6*len(operators)+.6),squeeze=False,
                          layout='constrained')
    for ax,operator in zip(axes[:,0],operators):
        part=table[table['operator']==operator]
        members=list(dict.fromkeys(part['member']))
        labels=list(dict.fromkeys(part['label']))
        positions={label:i for i,label in enumerate(labels)}
        ax.axhspan(-1,1,color='0.88',zorder=0)
        ax.axhline(0,color='0.45',lw=.9,zorder=1)
        width=.5
        handles=[Patch(color='0.88',label=r'prior, $\pm1\sigma$')]
        for m,member in enumerate(members):
            rows=part[part['member']==member]
            offset=(m-(len(members)-1)/2)*width/max(len(members),1)
            x=np.array([positions[l] for l in rows['label']])+offset
            color=f'C{m%10}'
            ax.errorbar(x,rows['posterior_mean_over_prior_sd'],rows['posterior_sd_over_prior_sd'],
                        fmt='o',color=color,capsize=3,markersize=5,zorder=3)
            window=rows['window'].iloc[0]
            text=(f'window {window[0]:g}-{window[1]:g}' if window is not None else f'member {member}')
            handles.append(Line2D([],[],marker='o',color=color,ls='none',
                                  label=f"{text} (weight {rows['weight'].iloc[0]:.2f})"))
            theory=rows['four_loop_theory_z'].iloc[0]
            if np.isfinite(theory):
                ax.plot([positions[rows['label'].iloc[0]]+offset],[theory],marker='*',color='k',
                        markersize=11,ls='none',zorder=4)
        if np.isfinite(part['four_loop_theory_z']).any():
            handles.append(Line2D([],[],marker='*',color='k',ls='none',markersize=11,
                                  label=r'computed $b_3^{\rm GF}$ (prelim.)'))
        if (part['matching_loops']==4).any():
            ax.text(.01,.96,r'4-loop $b_3^{\rm GF}$ fixed (matched, prelim.)',transform=ax.transAxes,
                    va='top',fontsize=10,color='0.3')
        ax.set_xticks(range(len(labels)),labels,fontsize=12)
        ax.set_ylabel(r'$z_j/\sigma_j^{\rm prior}$',fontsize=14)
        span=max(1.6,float(np.nanmax(np.abs(np.r_[part['posterior_mean_over_prior_sd']
                 +np.sign(part['posterior_mean_over_prior_sd'])*part['posterior_sd_over_prior_sd'],
                 part['four_loop_theory_z'].dropna()])))*1.1)
        ax.set_ylim(-span,span)
        ax.set_xlim(-.6,len(labels)-.4)
        eb=' (empirical-Bayes widths)' if part['empirical_bayes'].any() else ''
        ax.set_title(f'{op_labels.get(operator,operator)}: posterior in prior units{eb}',fontsize=11,loc='left')
        ax.legend(handles=handles,frameon=False,fontsize=9,ncol=min(4,len(handles)),loc='lower right')
    if figure_hook is not None:figure_hook(fig,figure_name=stem)
    for ext in ('pdf','png'):fig.savefig(root/f'{stem}.{ext}',bbox_inches='tight')
    if show:
        from IPython.display import display
        display(fig)
    plt.close(fig)
    figures[stem]=fig
    return table,figures


def flow_energy_bound_check(functions, *, points=61, asymptotic_coupling=1e6):
    """Exact bound beta(u)/u >= -2 on every continuum beta curve.

    u = g_GF^2 is proportional to t^2 <E(t)>, and E decreases monotonically
    along the gradient flow (dE/dt = -2 int (D_mu G_mu nu)^2 <= 0), so
    beta(u)/u = -d ln u / d ln t >= -2 at every coupling. The strategy note's
    strong-coupling condition s >= -2 for beta ~ s u is the u -> infinity
    limit of this. This is a post-fit check, not a constraint in the fit.

    On the measured domain the ratio is evaluated with the full fitted
    covariance (exact primary-factor route). The asymptotic slope beta(U)/U
    at U = asymptotic_coupling is the weight-averaged member CENTRAL value
    (an extrapolation, so no uncertainty is attached).
    """
    from betafn._analysis_engine.fitting.source_covariance import source_covariance
    rows=[]
    for curve in functions.curves:
        low,high=curve.measured_domain
        grid=np.linspace(low,high,int(points))
        values=np.asarray(curve.evaluate(grid),object)/grid
        means=np.asarray(gv.mean(values),float)
        sdevs=np.sqrt(np.maximum(np.diag(source_covariance(tuple(values))),0.))
        margin=(means+2)/np.where(sdevs>0,sdevs,np.inf)
        worst=int(np.argmin(margin))
        weights=np.asarray([m.weight for m in curve.members],float)
        U=np.array([float(asymptotic_coupling)])
        slope=float(sum(w*float(m.central(U)[0])/U[0] for w,m in zip(weights,curve.members))/weights.sum())
        region,flow,observable=curve.key
        rows.append(dict(region=region,flow=flow,observable=observable,
            u_min=float(low),u_max=float(high),
            minimum_ratio=float(means.min()),coupling_at_minimum=float(grid[int(np.argmin(means))]),
            ratio_at_tightest=float(means[worst]),sdev_at_tightest=float(sdevs[worst]),
            coupling_at_tightest=float(grid[worst]),sigma_above_bound=float(margin[worst]),
            asymptotic_slope_central=slope,
            measured_domain_ok=bool(np.all(margin>-2.)),asymptote_ok=bool(slope>=-2.)))
    return pd.DataFrame(rows)
