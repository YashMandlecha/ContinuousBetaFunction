"""Explicit Nf=0 GF benchmarks and plot overlays; no changes to fit choices."""
from pathlib import Path
import numpy as np
import gvar as gv


def zero_coefficients():
    """beta(x)=-x^2*(B0+B1*x+B2_GF*x^2), x=g_GF^2.

    SU(3) pure gauge; Artz et al., arXiv:1905.00882v2, Eq. (90).
    e20 retains the published rounded number, with no invented nuisance prior.
    """
    scale=16*np.pi**2
    e10=3*(52/9+22*np.log(2)/3-3*np.log(3))
    e20=27.9786*9
    b2_gf=2857/2-e10*102+(e20-e10**2)*11
    return np.array([11/scale,102/scale**2,b2_gf/scale**3])


def validate_zero_theory(beta_function, toolkit=None):
    if (beta_function.nf,beta_function.nc)!=(0,3):
        raise ValueError('Zero-flavor benchmarks require SU(3), Nf=0')
    pt=beta_function.perturbative_beta_function
    expected=zero_coefficients()
    actual=np.array([pt.b[k]/pt.nrm**(k+1) for k in range(3)])
    if not np.allclose(actual,expected,rtol=1e-11,atol=1e-14):
        raise ValueError('Native Nf=0 GF beta coefficients or normalization disagree')
    # Lambda matching at mu=1/sqrt(8t), not the three-loop MSbar beta coefficient.
    c1=3*(11*np.euler_gamma/3+52/9-3*np.log(3))/(16*np.pi**2)
    conversion=np.exp(-c1/(2*expected[0]))
    if not np.isclose(pt.lambda_msbar_over_lambda_gf,conversion,rtol=1e-12):
        raise ValueError('Incorrect Nf=0 GF-to-MSbar Lambda convention')
    if toolkit is not None:
        reference=np.asarray(toolkit.PerturbativeBetaFunction(nf=0,nc=3).coefficients)
        if not np.allclose(reference,expected,rtol=1e-11,atol=1e-14):
            raise ValueError('Toolkit and native zero-flavor GF coefficients disagree')
    grid=np.array([1e-4,.1,1.,2.])
    for loops in (1,2,3):
        analytic=-sum(expected[k]*grid**(k+2) for k in range(loops))
        if not np.allclose(pt(grid,loops=loops),analytic,rtol=1e-12,atol=1e-16):
            raise ValueError(f'{loops}-loop curve uses inconsistent powers of g^2')
    return expected,conversion


def overlay_zero_pt(ax,pt,*,divide_by_g4=False,xmax=4.):
    limits=ax.get_ylim()
    x=np.linspace(1e-5,xmax,800)
    for loops,style in ((1,':'),(2,'--'),(3,'-.')):
        y=pt(x,loops=loops)
        if divide_by_g4:y=y/x**2
        ax.plot(x,y,color='0.35',ls=style,lw=1.5,label=f'{loops}-loop GF, Nf=0')
    ax.set_ylim(limits) # Benchmarks do not expand the lattice plot's vertical range.


def plot_zero_joint_continuum(result,output_root,pt,*,show=True,figure_limits=None):
    import matplotlib.pyplot as plt
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    from .nf0_channels import label
    for ratio in (False,True):
        fig,ax=plt.subplots(figsize=(9,6));xmax=0.
        for curve in result.curves:
            x=np.linspace(*curve.domain,400)
            if hasattr(curve,'moments'):mean,sd=curve.moments(x)
            else:
                y=curve.evaluate(x);mean,sd=gv.mean(y),gv.sdev(y)
            if ratio:mean,sd=mean/x**2,sd/x**2
            color={'p':'tab:blue','c':'tab:orange','s':'tab:green','common':'tab:purple'}[curve.observable]
            ax.plot(x,mean,label=label(curve.flow,curve.observable),color=color,
                    ls='-' if curve.flow=='Zflow' else '--')
            ax.fill_between(x,mean-sd,mean+sd,alpha=.12,color=color)
            xmax=max(xmax,float(x[-1]))
        overlay_zero_pt(ax,pt,divide_by_g4=ratio,xmax=xmax)
        ax.set_xlabel(r'$g_{\mathrm{GF}}^2$')
        ax.set_ylabel(r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
        ax.legend(fontsize=10,frameon=False,ncol=2);fig.tight_layout()
        name='toolkit_continuum_beta_over_g4' if ratio else 'toolkit_continuum_beta'
        from .nf0_plotting import apply_limits
        apply_limits(fig,figure_limits,figure_name=name)
        for ext in ('pdf','png'):fig.savefig(root/f'{name}.{ext}',bbox_inches='tight')
        if show:plt.show()
        plt.close(fig)
    (root/'toolkit_joint_report.txt').write_text(result.report()+'\n')


def plot_zero_interpolation_data(result,bf,output_root,*,max_slices=None,slices_per_figure=5,
                                 show=True,figure_limits=None,output_prefix='toolkit_interpolation_with_data_nf0',
                                 caption='joint-fit finite-time slices'):
    """Finite-time slices of the fitted JOINT surface, with original IV data.

    Includes cutoff terms by evaluating at inverse_time=1/t. Uses the toolkit's
    fast marginal moments for presentation, without allocating full new model
    covariance worlds or rerunning any fit. Data ratios use the original gvars.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    if bf.nf!=0 or (max_slices is not None and max_slices<1) or slices_per_figure<1:
        raise ValueError('Require Nf=0 and positive display counts (max_slices=None displays all times)')
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    rows=[]
    for curve in result.curves:
        operators=curve.observables if curve.observable=='common' else (curve.observable,)
        if hasattr(curve,'members'):
            low=max(m.window[0] for m in curve.members)
            high=min(m.window[1] for m in curve.members)
        else:low,high=min(curve.flow_times),max(curve.flow_times)
        times=sorted(t for t in result.configuration.flow_times if low<=t<=high)
        if not times:
            raise ValueError('Selected model windows have no common measured time; '
                             'display members separately rather than silently dropping their plots.')
        if max_slices is not None:
            indices=np.unique(np.rint(np.linspace(0,len(times)-1,min(max_slices,len(times)))).astype(int))
            times=[times[i] for i in indices]
            print(f'Explicit display selection: {len(times)} times for {curve.flow}/{curve.observable}.')
        for operator in operators:
            for page,start in enumerate(range(0,len(times),slices_per_figure),1):
                fig,axes=plt.subplots(1,2,figsize=(14,5.5))
                for index,t in enumerate(times[start:start+slices_per_figure]):
                    xs,ys,couplings=[],[],[]
                    for coupling in sorted(bf.iv_fits,key=lambda c:float(c.replace('p','.'))):
                        if float(coupling.replace('p','.')) not in curve.bare_couplings:continue
                        g=bf.iv_fits[coupling]['g2'][curve.flow][operator]
                        b=bf.iv_fits[coupling]['beta'][curve.flow][operator]
                        gt={round(float(k),10):v for k,v in g.items()}
                        bt={round(float(k),10):v for k,v in b.items()}
                        key=round(float(t),10)
                        if key not in gt or key not in bt:raise ValueError('Displayed time missing from IV data')
                        xs.append(bf.infinite_volume.model.evaluate(0.,gt[key]))
                        ys.append(bf.infinite_volume.model.evaluate(0.,bt[key]))
                        couplings.append(coupling)
                    xs,ys=np.asarray(xs,dtype=object),np.asarray(ys,dtype=object)
                    if len(xs)<2:raise ValueError('Need at least two IV data points for an interpolation display')
                    lo=max(float(min(gv.mean(xs))),curve.domain[0])
                    hi=min(float(max(gv.mean(xs))),curve.domain[1])
                    grid=np.linspace(lo,hi,160)
                    if hasattr(curve,'moments'):
                        mean,sd=curve.moments(grid,inverse_time=1/float(t),observable=operator)
                        fitted,_=curve.moments(np.asarray(gv.mean(xs)),inverse_time=1/float(t),observable=operator)
                    else:
                        values=curve.evaluate(grid,inverse_time=1/float(t),observable=operator)
                        mean,sd=gv.mean(values),gv.sdev(values)
                        fitted=gv.mean(curve.evaluate(np.asarray(gv.mean(xs)),inverse_time=1/float(t),observable=operator))
                    color=plt.get_cmap('tab10')(index%10)
                    for ax,ratio in zip(axes,(False,True)):
                        data=ys/xs**2 if ratio else ys
                        denom=grid**2 if ratio else np.ones_like(grid)
                        ax.errorbar(gv.mean(xs),gv.mean(data),xerr=gv.sdev(xs),yerr=gv.sdev(data),
                            fmt='o',ms=3.8,capsize=2,color=color,alpha=.8)
                        ax.plot(grid,mean/denom,color=color,lw=1.6,label=rf'$t/a^2={t:g}$')
                        ax.fill_between(grid,(mean-sd)/denom,(mean+sd)/denom,color=color,alpha=.13)
                    for coupling,x,y,fit_mean in zip(couplings,xs,ys,fitted):
                        ratio=y/x**2
                        rows.append(dict(flow=curve.flow,operator=operator,time=float(t),bare_coupling=coupling,
                            g2_mean=float(gv.mean(x)),g2_sdev=float(gv.sdev(x)),
                            beta_mean=float(gv.mean(y)),beta_sdev=float(gv.sdev(y)),
                            beta_fit_mean=float(fit_mean),
                            display_residual_sigma_beta=(float((fit_mean-gv.mean(y))/gv.sdev(y))
                                                         if gv.sdev(y)>0 else np.nan),
                            ratio_mean=float(gv.mean(ratio)),ratio_sdev=float(gv.sdev(ratio))))
                for ax,ratio in zip(axes,(False,True)):
                    overlay_zero_pt(ax,bf.perturbative_beta_function,divide_by_g4=ratio,xmax=curve.domain[1])
                    ax.set_xlabel(r'$g_{\mathrm{GF}}^2$')
                    ax.set_ylabel(r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
                    ax.legend(fontsize=9,frameon=False,ncol=2)
                fig.text(.99,.01,f'Nf=0; {curve.flow}/{operator}; {caption}',ha='right',fontsize=10)
                fig.tight_layout(rect=(0,.035,1,1))
                stem=f'{output_prefix}_{curve.flow}_{operator}'
                if len(times)>slices_per_figure:stem+=f'_page_{page:02d}'
                from .nf0_plotting import apply_limits
                apply_limits(fig,figure_limits,figure_name=stem)
                for ext in ('pdf','png'):fig.savefig(root/f'{stem}.{ext}',bbox_inches='tight',dpi=200)
                if show:plt.show()
                plt.close(fig)
    table=pd.DataFrame(rows)
    if not table.empty:table.to_csv(root/'toolkit_interpolation_display_data_nf0.csv',index=False)
    return table
