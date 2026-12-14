"""Read-only Nf=0 diagnostics from completed fits; no fits or Q refits are run."""
from pathlib import Path
import numpy as np
from .nf0_plotting import apply_limits
from .nf0_channels import label


def plot_interpolation_quality(result, output_root, *, figure_limits=None, show=True):
    """Plot every member's stored Bruno--Sommer quality, including MC limits.

    The toolkit fits interpolation and cutoff terms jointly. These are joint
    member diagnostics, not independent per-time chi-square probabilities.
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    rows=[]
    for curve in result.curves:
        members=getattr(curve,'members',(curve,))
        weights=getattr(curve,'weights',(1.,))
        for member,weight in zip(members,weights):
            q=member.evidence.quality
            samples=getattr(q,'q_samples',0)
            upper=bool(samples and getattr(q,'q_exceedances',None)==0)
            continuum=member.bound.model.continuum
            rows.append(dict(flow=curve.flow,operator=curve.observable,
                channel=label(curve.flow,curve.observable),
                model_index=getattr(member,'model_index',0),
                window_min=member.window[0] if hasattr(member,'window') else min(curve.flow_times),
                window_max=member.window[1] if hasattr(member,'window') else max(curve.flow_times),
                degree=getattr(continuum,'degree',np.nan),
                pole_scale=getattr(continuum,'pole_scale',np.nan),weight=weight,
                loss=q.statistic,expected_loss=q.expected_statistic,
                loss_over_expected=q.normalized_statistic,
                q_percent=100*q.q_value,q_mc_error_percent=100*q.q_mc_error,
                q_is_upper_limit=upper,q_upper_limit_percent=(
                    -100*np.expm1(np.log(.05)/samples) if upper else np.nan),
                q_description=q.q_description,nominal_residual_dof=q.residual_dof))
    table=pd.DataFrame(rows)
    if table.empty:raise ValueError('No completed member quality records to plot')
    table.to_csv(root/'nf0_interpolation_quality.csv',index=False)
    # Paginate, rather than discard members when more model choices are added.
    for page,start in enumerate(range(0,len(table),12),1):
        data=table.iloc[start:start+12];x=np.arange(len(data))
        fig,axes=plt.subplots(1,2,figsize=(max(11,.95*len(data)),6.5))
        colors=[{'p':'tab:blue','c':'tab:orange','s':'tab:green'}.get(op,'tab:purple') for op in data.operator]
        axes[0].bar(x,data.loss_over_expected,color=colors,alpha=.8)
        axes[0].axhline(1,color='0.4',ls='--',lw=1)
        axes[0].set_ylabel('Loss / expected loss (Bruno–Sommer)')
        for i,row in enumerate(data.itertuples()):
            value=row.q_upper_limit_percent if row.q_is_upper_limit else row.q_percent
            if row.q_is_upper_limit:
                axes[1].errorbar(i,value,yerr=.35*value,uplims=True,fmt='v',color=colors[i],capsize=3)
            else:
                axes[1].errorbar(i,value,yerr=row.q_mc_error_percent,fmt='o',color=colors[i],capsize=3)
        axes[1].axhline(5,color='0.4',ls='--',lw=1)
        axes[1].set_yscale('log');axes[1].set_ylabel('Q (%) — downward arrows are 95% MC upper limits')
        labels=[f'{r.channel}\nN={r.degree:g}, [{r.window_min:g}, {r.window_max:g}], model {r.model_index}'
                for r in data.itertuples()]
        for ax in axes:
            ax.set_xticks(x,labels,rotation=30,ha='right',fontsize=8);ax.grid(axis='y',alpha=.2)
        fig.suptitle('Joint interpolation/continuum goodness of fit')
        fig.text(.5,.01,'Conditional on the fitted model, covariance and selected prior hyperparameters.',ha='center',fontsize=9)
        stem='nf0_interpolation_quality'+(f'_page_{page:02d}' if len(table)>12 else '')
        fig.tight_layout(rect=(0,.04,1,.95));apply_limits(fig,figure_limits,figure_name=stem)
        for ext in ('pdf','png'):fig.savefig(root/f'{stem}.{ext}',bbox_inches='tight',dpi=160)
        if show:plt.show()
        plt.close(fig)
    return table


def plot_interpolation_residuals(table, output_root, *, figure_limits=None, show=True, slices_per_figure=5,
                                 caption='Display residual at observed mean coupling; correlated g² errors are accounted for in joint Q.'):
    """Display residual/data sigma at observed mean g2; not independent fit pulls.

    Coupling uncertainty and fitted-data correlations enter the stored joint Q;
    they are deliberately not replaced by a made-up residual denominator here.
    """
    import matplotlib.pyplot as plt
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    for (flow,op),data in table.groupby(['flow','operator'],sort=False):
        times=sorted(data.time.unique())
        for page,start in enumerate(range(0,len(times),slices_per_figure),1):
            fig,ax=plt.subplots(figsize=(9,6))
            for t in times[start:start+slices_per_figure]:
                values=data[data.time==t].sort_values('g2_mean')
                ax.plot(values.g2_mean,values.display_residual_sigma_beta,'o-',ms=4,lw=1,label=rf'$t/a^2={t:g}$')
            ax.axhline(0,color='black',lw=1)
            ax.set(xlabel=r'$g_{\mathrm{GF}}^2$',ylabel=r'Residual $(\mathrm{fit}-\mathrm{data})/\sigma_{\beta}$')
            ax.set_title(label(flow,op));ax.legend(frameon=False,ncol=2,fontsize=10)
            fig.text(.5,.01,caption,ha='center',fontsize=8)
            stem=f'nf0_interpolation_residual_{flow}_{op}_page_{page:02d}'
            fig.tight_layout(rect=(0,.035,1,1));apply_limits(fig,figure_limits,figure_name=stem)
            for ext in ('pdf','png'):fig.savefig(root/f'{stem}.{ext}',bbox_inches='tight',dpi=160)
            if show:plt.show()
            plt.close(fig)
