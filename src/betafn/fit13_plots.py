"""Notebook figures and tables for independent compactified Fit13 analysis."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import gvar as gv
from .nf0_channels import label
from .nf0_plotting import apply_limits


def interpolation_outputs(result,bf,root,*,limits=None,slices_per_figure=5):
    import matplotlib.pyplot as plt
    from .nf0_theory import plot_zero_interpolation_data
    from .nf0_diagnostics import plot_interpolation_residuals
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    quality=[];coefficients=[]
    fixed=result.model.fixed_coefficients(result.theory)
    for r in result.records:
        flow,op,t=r['key'];q=r['quality']
        upper=bool(q.q_samples and q.q_exceedances==0)
        quality.append(dict(flow=flow,operator=op,time=t,loss=q.statistic,
            nominal_dof=q.residual_dof,expected_loss=q.expected_statistic,
            loss_over_expected=q.normalized_statistic,q_percent=100*q.q_value,
            q_upper_limit_percent=-100*np.expm1(np.log(.05)/q.q_samples) if upper else np.nan,
            q_description=q.q_description,design_condition=q.design_condition,
            hyperparameters=json.dumps(dict(r['hyperparameters']))))
        for k,value in enumerate((*fixed,*r['parameters'])):
            coefficients.append(dict(flow=flow,operator=op,time=t,coefficient=f'b{k}',
                mean=float(gv.mean(value)),sdev=float(gv.sdev(value)),fixed=k<result.model.matching_loops))
    table=pd.DataFrame(quality);table.to_csv(root/'fit13_interpolation_quality.csv',index=False)
    coeff=pd.DataFrame(coefficients);coeff.to_csv(root/'fit13_interpolation_coefficients.csv',index=False)
    (root/'fit13_interpolation_coefficients.txt').write_text(coeff.to_string(index=False)+'\n')
    (root/'fit13_interpolation_quality.txt').write_text(table.to_string(index=False)+'\n')
    for (flow,op),data in table.groupby(['flow','operator'],sort=False):
        fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        axes[0].plot(data.time,data.loss_over_expected,'o-');axes[0].axhline(1,color='gray',ls='--')
        axes[0].set_ylabel('Loss / expected loss (Bruno–Sommer)')
        for r in data.itertuples():
            if np.isfinite(r.q_upper_limit_percent):
                axes[1].errorbar(r.time,r.q_upper_limit_percent,yerr=.3*r.q_upper_limit_percent,uplims=True,fmt='v',color='tab:blue')
            else:axes[1].plot(r.time,r.q_percent,'o',color='tab:blue')
        axes[1].axhline(5,color='gray',ls='--');axes[1].set_ylabel('Q (%) — arrows: 95% MC upper limits')
        if (data.q_percent<=0).any() or data.q_percent.max()/max(data.q_percent.min(),1e-6)>100:axes[1].set_yscale('log')
        for ax in axes:ax.set_xlabel(r'$t/a^2$')
        fig.suptitle(f'Fit13: independent-time interpolation — {label(flow,op)}');fig.tight_layout()
        stem=f'fit13_interpolation_quality_{flow}_{op}'
        apply_limits(fig,limits,figure_name=stem)
        for ext in ('pdf','png'):fig.savefig(root/f'{stem}.{ext}',bbox_inches='tight',dpi=160)
        plt.show();plt.close(fig)
    display=plot_zero_interpolation_data(result,bf,root,max_slices=None,
        slices_per_figure=slices_per_figure,figure_limits=limits,show=True,
        output_prefix='fit13_interpolation_with_data',caption='Fit13: independent flow-time fits')
    plot_interpolation_residuals(display,root,figure_limits=limits,show=True,slices_per_figure=slices_per_figure,
        caption='Fit13 residual at observed mean coupling; coupling errors enter each independent fit and its Q.')
    return table,coeff,display


def continuum_outputs(results,root,pt,*,limits=None,target_g2=(1.5,3.,5.,8.,12.,15.8)):
    import matplotlib.pyplot as plt
    from .nf0_theory import overlay_zero_pt
    root=Path(root)
    for flow,flow_results in results.items():
        for (window,mode),result in flow_results.items():
            directory=root/flow/f't_{window[0]:g}_{window[1]:g}'.replace('.','p')/mode
            directory.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(result.quality_rows).to_csv(directory/'fit13_continuum_quality.csv',index=False)
            if hasattr(result,'support_rows'):
                pd.DataFrame(result.support_rows).to_csv(directory/'fit13_continuum_support.csv',index=False)
            for ratio in (False,True):
                fig,ax=plt.subplots(figsize=(9,6))
                xmax=0
                for op,average in result.averages.items():
                    x=result.model_variance_by_choice[op]['g2'];y=average.prediction/x**2 if ratio else average.prediction
                    color={'p':'tab:blue','c':'tab:orange','s':'tab:green'}[op]
                    ax.plot(x,gv.mean(y),label=label(flow,op),color=color)
                    ax.fill_between(x,gv.mean(y)-gv.sdev(y),gv.mean(y)+gv.sdev(y),color=color,alpha=.15)
                    xmax=max(xmax,max(x))
                overlay_zero_pt(ax,pt,divide_by_g4=ratio,xmax=xmax)
                ax.set(xlabel=r'$g_{\mathrm{GF}}^2$',ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
                ax.legend(frameon=False);fig.tight_layout()
                stem='fit13_continuum_beta_over_g4' if ratio else 'fit13_continuum_beta'
                apply_limits(fig,limits,figure_name=stem)
                for ext in ('pdf','png'):fig.savefig(directory/f'{stem}.{ext}',bbox_inches='tight',dpi=160)
                plt.show();plt.close(fig)
                # Fixed-coupling continuum panels: every included time is solid.
                common=set.intersection(*[set(np.round(panel.g2,9)) for panel in result.panels.values()])
                targets=sorted({min(common,key=lambda x:abs(x-target)) for target in target_g2
                                if common and min(common)<=target<=max(common)})
                ncols=3;nrows=max(1,int(np.ceil(len(targets)/ncols)))
                fig,axes=plt.subplots(nrows,ncols,figsize=(15,4*nrows),squeeze=False)
                for ax,target in zip(axes.ravel(),targets):
                    shown=[];counts=[]
                    for op,panel in result.panels.items():
                        i=int(np.argmin(abs(panel.g2-target)));g2=panel.g2[i]
                        if not np.isclose(g2,target,atol=1e-8,rtol=0):raise ValueError('Continuum panel coupling mismatch')
                        selected_times=panel.point_times[i] if hasattr(panel,'point_times') else panel.times
                        z=1/np.asarray(selected_times);grid=np.linspace(0,max(z)*1.04,160)
                        p=panel.parameters[i];prediction=p[0]+sum(p[j+1]*(4*grid)**power for j,power in enumerate(panel.time_powers))
                        data=panel.point_data[i] if hasattr(panel,'point_data') else panel.data[:,i]
                        divisor=g2*g2 if ratio else 1.
                        color={'p':'tab:blue','c':'tab:orange','s':'tab:green'}[op]
                        ax.errorbar(z,gv.mean(data)/divisor,yerr=gv.sdev(data)/divisor,fmt='o',color=color,ms=3,label=label(flow,op))
                        ax.plot(grid,gv.mean(prediction)/divisor,color=color)
                        ax.fill_between(grid,(gv.mean(prediction)-gv.sdev(prediction))/divisor,
                            (gv.mean(prediction)+gv.sdev(prediction))/divisor,color=color,alpha=.12)
                        shown.append(g2)
                        counts.append(len(selected_times))
                    if shown:
                        count=str(counts[0]) if len(set(counts))==1 else f'{min(counts)}–{max(counts)}'
                        ax.set_title(rf'$g^2\simeq{shown[0]:.3g}$; '+f'{count} times')
                    ax.set(xlabel=r'$a^2/t$',ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
                for ax in axes.ravel()[len(targets):]:fig.delaxes(ax)
                if targets:axes.ravel()[0].legend(frameon=False,fontsize=8)
                fig.suptitle(f'Fit13 {flow}: {window}, {mode}');fig.tight_layout(rect=(0,0,1,.96))
                stem='fit13_continuum_a2_over_t_beta_over_g4' if ratio else 'fit13_continuum_a2_over_t_beta'
                apply_limits(fig,limits,figure_name=stem)
                for ext in ('pdf','png'):fig.savefig(directory/f'{stem}.{ext}',bbox_inches='tight',dpi=160)
                plt.show();plt.close(fig)
            rows=pd.DataFrame(result.quality_rows)
            fig,axes=plt.subplots(1,2,figsize=(12,4.5))
            for op,data in rows.groupby('operator',sort=False):
                axes[0].plot(data.g2,data.loss_over_expected,label=label(flow,op))
                axes[1].plot(data.g2,data.q_percent,label=label(flow,op))
            axes[0].axhline(1,color='gray',ls='--');axes[0].set_ylabel('Loss / expected loss')
            axes[1].axhline(5,color='gray',ls='--');axes[1].set_ylabel('Q (%)')
            for ax in axes:ax.set_xlabel(r'$g_{\mathrm{GF}}^2$');ax.legend(frameon=False,fontsize=8)
            fig.tight_layout()
            for ext in ('pdf','png'):fig.savefig(directory/f'fit13_continuum_quality.{ext}',bbox_inches='tight',dpi=160)
            plt.show();plt.close(fig)
