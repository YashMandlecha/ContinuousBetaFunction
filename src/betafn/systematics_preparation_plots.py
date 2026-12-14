"""Shared linear preparation figures for Lambda scans; no fits are performed."""
from pathlib import Path
import math
import json
import gvar as gv
import numpy as np


def write_preparation_outputs(bf,root,*,windows,flow,operators,details,show=False):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .nf4_notebook_plots import OP_COLORS,OP_LABELS,decorate
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    couplings=tuple(sorted(bf.iv_fits,key=lambda b:float(b.replace('p','.')),reverse=True))
    chiral=tuple(b for b in couplings if any(
        q for volumes in bf.ch_fits.get(b,{}).values() for q in volumes.get('g2',{}).get(flow,{}).values()))
    operator_handles=[Line2D([],[],color=OP_COLORS[op],label=OP_LABELS[op]) for op in operators]
    def save(fig,directory,stem,window):
        directory.mkdir(parents=True,exist_ok=True)
        fig.tight_layout()
        decorate(fig,bf.perturbative_beta_function,details='Linear mass and infinite-volume preparation; '+details,
                 window=window)
        for ext in ('pdf','png'):fig.savefig(directory/f'{stem}.{ext}',bbox_inches='tight',dpi=180)
        if show:plt.show()
        plt.close(fig)
    def key_at(series,time):
        return next((key for key in series if np.isclose(float(key),time,rtol=0,atol=1e-9)),None)
    for window in windows:
        directory=root/f't_{window[0]:g}_{window[1]:g}'.replace('.','p')
        # The same eight-panel endpoint layout as the main notebook when all
        # four chiral couplings are present; volume distinguishes marker/style.
        for quantity in ('g2','beta'):
            if not chiral:continue
            fig,axes=plt.subplots(2,len(chiral),figsize=(5*len(chiral),8),squeeze=False)
            for row,time in enumerate(window):
                for col,bare in enumerate(chiral):
                    ax=axes[row,col];qtext=[]
                    volumes=bf.ch_fits[bare]
                    for vindex,volume in enumerate(volumes):
                        length=volume.split('l')[1]
                        for op in operators:
                            fits=volumes[volume][quantity][flow][op]
                            key=key_at(fits,time)
                            if key is None:continue
                            grid,value,data=bf.chiral_curve(bare,volume,flow,op,key,x=quantity,points=80)
                            grid=np.linspace(0.,max(data.x)*1.05,80)
                            value=np.asarray([bf.chiral.model.evaluate(x,fits[key]) for x in grid],object)
                            color=OP_COLORS[op]
                            ax.errorbar(data.x,gv.mean(data.y),yerr=gv.sdev(data.y),
                                fmt=('o','^','s','D')[vindex%4],color=color,ms=3,capsize=2)
                            ax.plot(grid,gv.mean(value),color=color,ls=('-','--',':','-.')[vindex%4])
                            ax.fill_between(grid,gv.mean(value)-gv.sdev(value),gv.mean(value)+gv.sdev(value),
                                            color=color,alpha=.10)
                            q=bf.ch_qof[bare][volume][quantity][flow][op][key]['p-value']
                            pct=r'\%' if plt.rcParams['text.usetex'] else '%'
                            qtext.append(f'{OP_LABELS[op]}, L/a={length}: {100*q:.1f}{pct}')
                    ax.set(xlabel=r'$am_f$',ylabel=r'$g^2_{\rm GF}$' if quantity=='g2' else r'$\beta_{\rm GF}$')
                    ax.text(.03,.98,rf'$\beta_b={bare.replace("p",".")}$; $t/a^2={time:g}$'+'\n'+'\n'.join(qtext),
                            transform=ax.transAxes,va='top',fontsize=7)
            axes[-1,-1].legend(handles=operator_handles,frameon=False,fontsize=9)
            save(fig,directory,f'chiral_{quantity}_endpoints',window)
        # Infinite-volume panels: all included volumes, model and p-values.
        for time in window:
            for quantity in ('g2','beta','beta_over_g4'):
                columns=min(5,len(couplings));nrows=math.ceil(len(couplings)/columns)
                fig,axes=plt.subplots(nrows,columns,figsize=(4.5*columns,3.8*nrows),squeeze=False)
                for ax,bare in zip(axes.ravel(),couplings):
                    for op in operators:
                        which='beta' if quantity=='beta_over_g4' else quantity
                        series=bf.iv_fits[bare][which][flow][op];key=key_at(series,time)
                        if key is None:continue
                        grid,value,data=bf.infinite_volume_curve(bare,flow,op,key,x=which,points=80)
                        grid=np.linspace(0,max(data.x)*1.03,80)
                        params=series[key]
                        curve=np.asarray([bf.infinite_volume.model.evaluate(x,params) for x in grid],object)
                        values=np.asarray(data.y,object)
                        if quantity=='beta_over_g4':
                            _,_,gdata=bf.infinite_volume_curve(bare,flow,op,key,x='g2')
                            if data.labels!=gdata.labels:raise ValueError('Ratio IV volumes differ')
                            gp=bf.iv_fits[bare]['g2'][flow][op][key]
                            curve=curve/np.asarray([bf.infinite_volume.model.evaluate(x,gp) for x in grid],object)**2
                            values=values/np.asarray(gdata.y,object)**2
                        color=OP_COLORS[op]
                        ax.errorbar(data.x,gv.mean(values),yerr=gv.sdev(values),fmt='o',ms=3,color=color)
                        ax.plot(grid,gv.mean(curve),color=color,label=OP_LABELS[op])
                        ax.fill_between(grid,gv.mean(curve)-gv.sdev(curve),gv.mean(curve)+gv.sdev(curve),color=color,alpha=.12)
                    ax.set_xlabel(r'$1/V$')
                    ax.set_ylabel({'g2':r'$g^2_{\rm GF}$','beta':r'$\beta_{\rm GF}$',
                                   'beta_over_g4':r'$\beta_{\rm GF}/g^4_{\rm GF}$'}[quantity])
                    ax.text(.03,.97,rf'$\beta_b={bare.replace("p",".")}$; $t/a^2={time:g}$',
                            transform=ax.transAxes,va='top',fontsize=10)
                for ax in axes.ravel()[len(couplings):]:ax.set_visible(False)
                axes.ravel()[len(couplings)-1].legend(frameon=False,fontsize=9)
                save(fig,directory,f'infinite_volume_{quantity}_t_{time:g}'.replace('.','p'),window)
        for ratio in (False,True):
            fig,ax=plt.subplots(figsize=(10,7))
            for op in operators:
                first=True
                for bare in couplings:
                    g=bf.iv_fits[bare]['g2'][flow][op];b=bf.iv_fits[bare]['beta'][flow][op]
                    keys=sorted((k for k in g if window[0]<=float(k)<=window[1] and k in b),key=float)
                    x=np.asarray([bf.infinite_volume.model.evaluate(0,g[k]) for k in keys],object)
                    y=np.asarray([bf.infinite_volume.model.evaluate(0,b[k]) for k in keys],object)
                    if ratio:y=y/x**2
                    ax.errorbar(gv.mean(x),gv.mean(y),xerr=gv.sdev(x),yerr=gv.sdev(y),fmt='o',ms=2,
                                alpha=.5,color=OP_COLORS[op],label=OP_LABELS[op] if first else None)
                    first=False
            ax.set(xlabel=r'$g^2_{\rm GF}$',ylabel=r'$\beta_{\rm GF}/g^4_{\rm GF}$' if ratio else r'$\beta_{\rm GF}$')
            ax.legend(frameon=False)
            save(fig,directory,'massless_infinite_volume_beta_over_g4_vs_g2' if ratio else
                 'massless_infinite_volume_beta_vs_g2',window)
    (root/'SHARED_PREPARATION.json').write_text(json.dumps(dict(windows=windows,
        mass_form='linear',volume_form='linear in 1/V',central_analysis_unchanged=True,
        policy='These figures are shared by all degree/cutoff cases for the same window; no raw reprocessing.'),indent=2)+'\n')
