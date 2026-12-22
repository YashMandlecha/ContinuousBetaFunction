"""Slide figures from completed NF4 results; no processing or fitting is run.

Every figure is independent of the original notebook figure. Exported values
use the existing blinded Lambda/alpha objects; no blind secret is read here.
"""
from contextlib import contextmanager
from html import escape
from io import StringIO
from pathlib import Path
import json
import textwrap

import gvar as gv
from .numeric_uncertainty import marginal_sd
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from . import nf4_notebook_plots as standard
from .plot_moments import joint_moments, continuum_moments, integrand_moments, workspace
from . import plot_layers

COLORS = standard.OP_COLORS
LABELS = standard.OP_LABELS
U0 = 8*np.pi**2/5
SLIDE_LABEL_SCALE = 1.12


def times_fonts():
    """Use real Times text with STIX math and embedded TrueType PDF fonts."""
    for family in ('Times New Roman', 'Times'):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError('Install Times New Roman or Times before making the presentation figures.')
    mpl.rcParams.update({'font.family': 'serif', 'font.serif': [family],
        'text.usetex': False, 'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'axes.unicode_minus': True})
    return family


class SlidePlots:
    def __init__(self, root, *, dpi=600, show=True, details='', limits=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dpi, self.show, self.details = int(dpi), show, details
        self.limits = limits or {}
        if not 300 <= self.dpi <= 1200:
            raise ValueError('Use 300–1200 dpi; PDF exports always retain vector curves/text.')

    @contextmanager
    def style(self):
        with mpl.rc_context():
            times_fonts()
            mpl.rcParams.update({'font.size': 16, 'axes.labelsize': 20,
                'xtick.labelsize': 16, 'ytick.labelsize': 16,
                'legend.fontsize': 15, 'lines.linewidth': 2.4,
                'figure.dpi': 180, 'svg.fonttype': 'path'})
            yield

    def save(self, fig, name, *, blinded=False, note='', window=None, mode=None, default_grid=True):
        """Export one new figure and record its provenance and editable limits."""
        for ax in fig.axes:
            if not ax.get_visible() or not ax.axison:
                continue
            for spine in ax.spines.values():
                spine.set_color('#262626')
                spine.set_linewidth(1.1)
            if default_grid:
                ax.grid(False, which='both')
                if not ax.images and ax.get_label() != '<colorbar>':
                    horizontal_bars = any(isinstance(c, BarContainer) and c.orientation == 'horizontal'
                                          for c in ax.containers)
                    ax.set_axisbelow(True)
                    ax.grid(True, axis='x' if horizontal_bars else 'both', which='major',
                            color='#6c7782', alpha=.22, linewidth=.65, linestyle='-')
            for label in (ax.xaxis.label, ax.yaxis.label):
                label.set_text(label.get_text().replace('Blinded ', '').replace('blinded ', ''))
        settings = self.limits.get(name, {})
        for i, ax in enumerate(fig.axes):
            bounds = dict(settings)
            bounds.update(settings.get('axes', {}).get(i, {}))
            for key in ('xlim', 'ylim'):
                if bounds.get(key) is not None:
                    getattr(ax, 'set_'+key)(bounds[key])
        plot_axes = [ax for ax in fig.axes if ax.get_visible() and ax.axison
                     and ax.get_label() != '<colorbar>']
        dense = len(plot_axes) >= 4
        label_min, tick_min, legend_min = (18, 14, 13) if dense else (20, 16, 15)

        def size(text, minimum):
            text.set_fontsize(max(minimum, text.get_fontsize() * SLIDE_LABEL_SCALE))

        for legend in fig.findobj(Legend):
            for text in (*legend.get_texts(), legend.get_title()):
                size(text, legend_min)
        for ax in fig.axes:
            if ax.get_visible() and ax.axison:
                for axis in (ax.xaxis, ax.yaxis):
                    size(axis.label, label_min)
                    for text in (axis.get_offset_text(), *axis.get_ticklabels(which='both')):
                        size(text, tick_min)
                if ax.title.get_text():
                    size(ax.title, label_min - 2)
        shared_labels = {fig.get_supxlabel(), fig.get_supylabel()} - {''}
        for text in fig.texts:
            if text.get_text() in shared_labels:
                size(text, 20)
        caption = self.details
        if window is not None:
            caption += rf'; $t/a^2\in[{window[0]:g},{window[1]:g}]$'
        if mode:
            caption += '; '+str(mode)
        if note:
            caption += '; '+note
        caption = caption.strip('; ')
        print(f'{name}: {caption}', flush=True)
        if fig.get_layout_engine() is None:
            fig.tight_layout(pad=1.3)
        fig.text(.5, .52, 'Preliminary', rotation=25, ha='center', va='center',
                 fontsize=44, color='.45', alpha=.15)
        if blinded:
            fig.text(.5, .40, 'BLINDED', rotation=25, ha='center', va='center',
                     fontsize=35, color='.45', alpha=.18)
        target = self.root/name
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(target)+'.pdf', bbox_inches='tight')
        fig.savefig(str(target)+'.png', bbox_inches='tight', dpi=self.dpi)
        svg = StringIO()
        fig.savefig(svg, format='svg', bbox_inches='tight', dpi=300)
        Path(str(target)+'.svg').write_text(svg.getvalue())
        metadata = dict(name=name, png_dpi=self.dpi, vector_pdf=True, blinded=blinded,
            details=caption, axes=[dict(xlim=list(a.get_xlim()), ylim=list(a.get_ylim())) for a in fig.axes])
        Path(str(target)+'.json').write_text(json.dumps(metadata, indent=2)+'\n')
        if self.show:
            from IPython.display import HTML, SVG, display
            # The inline display is vector, independently of the notebook's
            # low-resolution default figure formatter. Disk PNGs remain 600 dpi.
            display(SVG(data=svg.getvalue()))
            files = ', '.join(f'<code>{escape(target.name)}.{ext}</code>' for ext in ('pdf', 'png', 'svg'))
            display(HTML(f'<small>Saved {files} in <code>{escape(str(target.parent.resolve()))}</code></small>'))
        plt.close(fig)
        return target

    def existing(self, function, *args, bf, **kwargs):
        """Reuse established read-only plotting with presentation-only export settings."""
        def writer(fig, stem, window=None, mode=None):
            for ax in fig.axes:
                if 'g' in standard._plain(ax.get_xlabel()) and '2' in standard._plain(ax.get_xlabel()) and 'beta' in standard._plain(ax.get_ylabel()):
                    standard.overlay_perturbative(ax, bf.perturbative_beta_function,
                        ratio='/' in standard._plain(ax.get_ylabel()))
                    if '/' not in standard._plain(ax.get_ylabel()):
                        ax.axvline(U0, color='black', ls='--', lw=1.2, label=r'$g^2(t_0)$')
                    ax.legend(frameon=False, fontsize=12, ncol=2)
            name = (f't_{window[0]:g}_{window[1]:g}/'.replace('.', 'p') + stem
                    if window is not None else stem)
            return self.save(fig, name, window=window, mode=mode)
        with self.style(), standard.figure_writer(writer):
            return function(*args, **kwargs)


def pipeline(slides):
    with slides.style():
        fig, ax = plt.subplots(figsize=(12.5, 5.8)); ax.axis('off')
        boxes = [(.20,.78,'Massless four-flavor ensembles\nProcessing → mass and volume limits'),
                 (.20,.49,'Continuum running\nDimensionless Lambda'),
                 (.78,.78,'Physical-mass 2+1+1 ensembles\nCalibrated flow measurements'),
                 (.78,.49,'Finite-mass / short-flow-time matching\nPhysical reference radius'),
                 (.49,.15,'Shared covariance → dimensionful Lambda\nBottom matching → five-flavor coupling at the Z mass')]
        for x,y,label in boxes:
            ax.text(x,y,label,transform=ax.transAxes,ha='center',va='center',fontsize=16,
                bbox=dict(boxstyle='round,pad=.7',fc='#f1f4f7',ec='#003366'))
        for start,end in [((.2,.69),(.2,.59)),((.78,.69),(.78,.59)),((.2,.39),(.42,.25)),((.78,.39),(.56,.25))]:
            ax.annotate('',xy=end,xytext=start,xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=2,color='#003366'))
        slides.save(fig,'analysis_pipeline',note='Analysis stages; shared Lambda–scale covariance retained')


def _statistics_frame(rows):
    data = pd.DataFrame(rows).copy()
    if data.empty:
        return data
    data['beta_b'] = data.coupling.str.replace('p','.',regex=False).astype(float)
    data['L'] = data.volume.str.extract(r'l(\d+)')[0].astype(int)
    data['N_eff_min'] = data.n_configurations/(2*data.tau_int_max)
    data['N_eff_median'] = data.n_configurations/(2*data.tau_int_median)
    return data


def statistics(slides, rows, *, processing_window=None, unused_rows=None):
    """Ensemble statistics figures.

    ``unused_rows`` (optional): diagnostics of ensembles on disk that the analysis
    does not use. They are drawn with the same colour per L/a as hollow markers,
    and the outputs get an ``_all_volumes`` suffix; without it the figures and
    files are exactly the previous ones.
    """
    data = _statistics_frame(rows)
    if data.empty:
        raise RuntimeError('Run the processing/diagnostic export cell first.')
    unused = _statistics_frame(unused_rows or [])
    show_unused = not unused.empty
    suffix = '_all_volumes' if show_unused else ''
    def _stack(frames):
        import warnings
        with warnings.catch_warnings():  # all-NA diagnostic columns in one frame are expected
            warnings.simplefilter('ignore', FutureWarning)
            return pd.concat(frames, ignore_index=True)
    if show_unused:
        _stack([data.assign(used_in_analysis=True), unused.assign(used_in_analysis=False)]
               ).to_csv(slides.root/f'statistics_source{suffix}.csv',index=False)
    else:
        data.to_csv(slides.root/'statistics_source.csv',index=False)
    every = _stack([data, unused]) if show_unused else data
    coverage = (f' Each autocorrelation summary covers all available measured times within '
                rf'$t/a^2\in[{processing_window[0]:g},{processing_window[1]:g}]$.'
                if processing_window is not None else ' Autocorrelations summarize all processed observables and flow times.')
    with slides.style(), mpl.rc_context({'axes.labelsize': 16, 'xtick.labelsize': 13,
                                         'ytick.labelsize': 13, 'legend.fontsize': 12}):
        fig, (top, bottom)=plt.subplots(2,1,figsize=(8,9),sharex=True,layout='constrained')
        colors = plt.get_cmap('tab10').colors
        volumes = sorted(every.L.unique())
        # Used volumes keep the colours of the plain figure; unused-only volumes take the next ones.
        colour_order = sorted(data.L.unique()) + sorted(set(volumes) - set(data.L.unique()))
        volume_colors = {L: colors[i % len(colors)] for i,L in enumerate(colour_order)}
        legend_handles = [Line2D([],[],color=volume_colors[L],marker='o',ls='none',label=rf'$L/a={L}$')
                          for L in volumes]
        strong = every[every.beta_b < 8]
        coupling_values = sorted(every.beta_b.unique())
        strong_couplings = [value for value in coupling_values if value < 8]
        weak_couplings = [value for value in coupling_values if value >= 8]
        # Allocate 40% of the shared categorical axis to the finite-mass ensembles.
        strong_fraction = .4 if strong_couplings and weak_couplings else float(bool(strong_couplings))
        strong_step = strong_fraction/len(strong_couplings) if strong_couplings else 0.
        weak_step = (1-strong_fraction)/len(weak_couplings) if weak_couplings else 0.
        position = {value:(i+.5)*strong_step for i,value in enumerate(strong_couplings)}
        position.update({value:strong_fraction+(i+.5)*weak_step
                         for i,value in enumerate(weak_couplings)})
        masses = sorted(strong.mass.unique(),key=lambda m:float(m.replace('p','.')))
        offsets = dict(zip(masses,np.linspace(-.25*strong_step,.25*strong_step,len(masses))
                           if len(masses)>1 else [0.]))
        mass_markers = dict(zip(masses,('o','s','^','D','v','P')))
        for frame, hollow in ((data, False), (unused, True)):
            if frame.empty:
                continue
            for region, finite_mass in ((frame[frame.beta_b < 8],True),(frame[frame.beta_b >= 8],False)):
                for (L,mass), block in region.groupby(['L','mass'],sort=True):
                    block = block.sort_values('beta_b')
                    x = block.beta_b.map(position).to_numpy(float)
                    if finite_mass:
                        x += offsets[mass]
                    marker = mass_markers[mass] if finite_mass else 'D'
                    color = volume_colors[L]
                    top.plot(x,block.n_configurations,marker=marker,color=color,
                             ls='none',ms=5,**({'markerfacecolor':'none','markeredgewidth':1.2} if hollow else {}))
                    bottom.scatter(x,block.N_eff_min,marker=marker,s=35,zorder=3,
                                   **({'facecolors':'none','edgecolors':color,'linewidths':1.2}
                                      if hollow else {'color':color}))
        top.set(ylabel='Saved configurations',ylim=(0,1.20*every.n_configurations.max()))
        bottom.set(ylabel=r'Estimated minimum $N_{\rm eff}$',yscale='log',
                   xlabel=r'Bare coupling ($\beta_b$)')
        bottom.set_xticks([position[value] for value in coupling_values],[f'{value:g}' for value in coupling_values],
                          rotation=60,ha='right',rotation_mode='anchor',fontsize=12)
        bottom.set_xlim(0,1)
        mass_ticks = [position[value]+offset for value in strong.beta_b.unique()
                      for offset in offsets.values() if offset != 0]
        bottom.set_xticks(mass_ticks,minor=True)
        for ax in (top,bottom):
            ax.set_axisbelow(True)
            ax.grid(True,axis='y',which='major',color='#a9b5bf',alpha=.50,linewidth=.75)
            ax.grid(True,axis='x',which='major',color='#b9c5ce',alpha=.30,linewidth=.65)
            ax.grid(True,axis='x',which='minor',color='#b9c5ce',alpha=.18,linewidth=.5,linestyle=':')
            ax.tick_params(axis='x',which='minor',length=0,labelbottom=False)
            if not strong.empty and (every.beta_b>=8).any():
                ax.axvline(strong_fraction,ymax=.80 if ax is top else 1.,color='.5',lw=1,ls='--')
        mass_handles = [Line2D([],[],ls='none',marker=mass_markers[mass],color='.25',
                              label=rf'$am_f={float(mass.replace("p",".")):g}$') for mass in masses]
        if (every.beta_b>=8).any():
            mass_handles.append(Line2D([],[],ls='none',marker='D',color='.25',label=r'$am_f=0$'))
        top.legend(handles=mass_handles,loc='upper left',ncol=2,frameon=False,fontsize=12)
        if show_unused:
            legend_handles += [Line2D([],[],ls='none',marker='o',color='.25',label='used in the analysis'),
                               Line2D([],[],ls='none',marker='o',color='.25',markerfacecolor='none',
                                      markeredgewidth=1.2,label='not used')]
        fig.legend(handles=legend_handles,loc='outside upper center',
                   ncol=min(4 if show_unused else 3,len(legend_handles)),frameon=False,fontsize=12)
        used_note = (f' Filled: {len(data)} ensembles used in the analysis; hollow: {len(unused)} ensembles '
                     'on disk at volumes the analysis does not use, processed with the same estimator.'
                     if show_unused else '')
        slides.save(fig,f'ensemble_statistics{suffix}',default_grid=False,
                    note=f'{len(every)} ensemble entries. Each point represents one coupling, volume and mass. '
                    f'Each effective count refers to an individual ensemble entry.{used_note}{coverage}')
        fig,axes=plt.subplots(1,2,figsize=(14,6.4))
        axes[0].hist(data.tau_int_median,bins='auto',alpha=.7,label='Median over observables',color='#003366')
        axes[0].hist(data.tau_int_max,bins='auto',histtype='step',lw=2,label='Maximum over observables',color='#b22222')
        if show_unused:
            axes[0].hist(unused.tau_int_max,bins='auto',histtype='step',lw=1.8,ls='--',color='#7f7f7f',
                         label='Maximum, unused volumes')
        axes[0].set(xlabel=r'$\tau_{\rm int}$ (configuration intervals)',ylabel='Processed ensembles')
        axes[0].legend(frameon=False)
        for L in volumes:
            color = volume_colors[L]
            block = data[data.L == L]
            if not block.empty:
                axes[1].scatter(block.n_configurations,block.bandwidth,color=color,s=40,label=rf'$L/a={L}$')
            spare = unused[unused.L == L] if show_unused else unused
            if show_unused and not spare.empty:
                axes[1].scatter(spare.n_configurations,spare.bandwidth,facecolors='none',edgecolors=color,
                                linewidths=1.2,s=40,label=None if not block.empty else rf'$L/a={L}$ (not used)')
        axes[1].set(xlabel='Saved configurations',ylabel='Selected lag bandwidth')
        axes[1].legend(ncol=2,loc='upper left',frameon=True,facecolor='white',framealpha=.95)
        slides.save(fig,f'autocorrelation_and_bandwidth{suffix}',
                    note='The histogram counts one ensemble per simulated coupling, volume, and mass.'
                    + (' Filled histogram and markers: ensembles used in the analysis; dashed histogram and hollow '
                       'markers: unused volumes.' if show_unused else '')+coverage)


def _nearest(mapping, target):
    if not mapping:
        raise ValueError('No stored fit inputs at this coupling/operator.')
    return min(mapping,key=lambda k:abs(float(k)-target))


def chiral_examples(slides,bf,*,flow,operators,couplings,volumes,times):
    volume_colors = plt.get_cmap('tab10').colors
    with slides.style(), mpl.rc_context({'axes.labelsize': 20, 'xtick.labelsize': 13,
                                         'ytick.labelsize': 13}):
        for quantity in ('g2','beta'):
            fig,axes=plt.subplots(len(times),len(couplings),figsize=(4.5*len(couplings),4.2*len(times)),
                                  squeeze=False,layout='constrained')
            handles={}
            for ax,(time,coupling) in zip(axes.flat,((t,c) for t in times for c in couplings)):
                for j,volume in enumerate(volumes):
                    probabilities=[]
                    for op in operators:
                        fits=bf.ch_fits.get(coupling,{}).get(volume,{}).get(quantity,{}).get(flow,{}).get(op,{})
                        if not fits: continue
                        key=_nearest(fits,time)
                        data=bf.chiral.fetch('inputs',(coupling,volume,quantity,flow,op,key))
                        qof=bf.chiral.fetch('quality',(coupling,volume,quantity,flow,op,key))
                        x=np.asarray(data.x,float); y=np.asarray(data.y,object)
                        grid=np.linspace(0,max(x)*1.05,80)
                        curve=np.asarray([bf.chiral.model.evaluate(xx,fits[key]) for xx in grid],object)
                        color=volume_colors[j%len(volume_colors)]
                        volume_label=rf'$L/a={int(volume.split("l")[1])}$'
                        ax.errorbar(x,gv.mean(y),yerr=marginal_sd(y),fmt=('o','s','^')[j%3],ms=4,color=color,
                                    capsize=2)
                        ax.plot(grid,gv.mean(curve),ls=('-','--',':')[j%3],color=color,lw=1.5)
                        ax.fill_between(grid,gv.mean(curve)-marginal_sd(curve),gv.mean(curve)+marginal_sd(curve),alpha=.08,color=color)
                        ax.errorbar(0.,gv.mean(curve[0]),yerr=marginal_sd(curve[0]),fmt='*',ms=9,
                                    color=color,capsize=2,zorder=4)
                        handles[volume]=Line2D([],[],color=color,marker=('o','s','^')[j%3],
                                              ls=('-','--',':')[j%3],label=volume_label)
                        probabilities.append(rf'{op}[{100*qof["p-value"]:.0f}%]')
                    if probabilities:
                        ax.text(.03,.04+.06*(len(volumes)-1-j),', '.join(probabilities),
                                transform=ax.transAxes,fontsize=10.5,color=volume_colors[j%len(volume_colors)])
                ax.text(.02,.98,rf'$\beta_b={float(coupling.replace("p",".")):g}$; $t/a^2\simeq{time:g}$',transform=ax.transAxes,va='top',fontsize=18)
                ax.set(xlabel=r'$am_f$',ylabel=r'$g^2_{\rm GF}$' if quantity=='g2' else r'$\beta_{\rm GF}$')
            legend_handles=[handles[v] for v in volumes if v in handles]
            legend_handles.append(Line2D([],[],marker='*',ms=10,color='.25',ls='none',label='Chiral limit'))
            fig.legend(handles=legend_handles,loc='outside upper center',ncol=len(legend_handles),
                       frameon=False,fontsize=16)
            slides.save(fig,f'chiral_examples_{quantity}',
                note='Stored linear mass fits for '+', '.join(LABELS[op] for op in operators)+'. Colors identify volumes.')


def infinite_volume(slides, bf, *, flow, operators, couplings, time):
    """Plot the existing infinite-volume fits, with one panel per bare coupling."""
    from ._analysis_engine.theory.systems import parse_extents

    if not couplings:
        raise ValueError('No bare couplings with infinite-volume fits.')
    quantities = (
        ('infinite_volume_g2', r'$g^2_{\mathrm{GF}}$'),
        ('infinite_volume_beta', r'$\beta_{\mathrm{GF}}$'),
        ('infinite_volume_beta_over_g4', r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$'),
    )
    ncols = min(5, len(couplings))
    nrows = (len(couplings) + ncols - 1) // ncols
    model = bf.infinite_volume.model
    with slides.style():
        panels = [plt.subplots(nrows, ncols, figsize=(4.2*ncols, 3.5*nrows + .4),
                              squeeze=False, layout='constrained') for _ in quantities]
        volume_ticks = []
        for index, coupling in enumerate(couplings):
            fits = {quantity: [bf.iv_fits[coupling][quantity][flow][op] for op in operators]
                    for quantity in ('g2', 'beta')}
            common_times = set.intersection(*(set(item) for group in fits.values() for item in group))
            if not common_times:
                raise ValueError(f'No common infinite-volume fit time for {coupling}, flow {flow}.')
            key = min(common_times, key=lambda candidate: (abs(float(candidate) - time), float(candidate)))
            axes = [grid.flat[index] for _, grid in panels]
            volumes = {}
            for op, g2_fits, beta_fits in zip(operators, fits['g2'], fits['beta']):
                gd = bf.infinite_volume.fetch('inputs', (coupling, 'g2', flow, op, key))
                bd = bf.infinite_volume.fetch('inputs', (coupling, 'beta', flow, op, key))
                x = np.asarray(gv.mean(gd.x), float)
                if gd.labels != bd.labels or not np.array_equal(x, gv.mean(bd.x)):
                    raise ValueError(f'Ratio IV plot requires matching g² and beta volumes for {coupling}, {op}.')
                volumes.update(zip(x, gd.labels))
                grid = np.linspace(0, x.max(), 100)
                gy, by = np.asarray(gd.y, object), np.asarray(bd.y, object)
                gf = np.asarray([model.evaluate(xx, g2_fits[key]) for xx in grid], object)
                bfit = np.asarray([model.evaluate(xx, beta_fits[key]) for xx in grid], object)
                color = COLORS[op]
                for ax, values, prediction in zip(axes, (gy, by, by/gy**2), (gf, bfit, bfit/gf**2)):
                    mean, sd = gv.mean(prediction), marginal_sd(prediction)
                    ax.errorbar(x, gv.mean(values), xerr=marginal_sd(gd.x), yerr=marginal_sd(values),
                                fmt='o', capsize=2.5, color=color, ms=4.5, zorder=3)
                    ax.plot(grid, mean, color=color, lw=1.45)
                    ax.fill_between(grid, mean-sd, mean+sd, color=color, alpha=.15, linewidth=0)
                    ax.errorbar(0, mean[0], yerr=sd[0], fmt='s', mfc='white', color=color,
                                capsize=2.5, ms=5, zorder=4)
            positions = sorted(volumes)
            extents = [parse_extents(volumes[pos], 4) for pos in positions]
            dimensions = [rf'${lx}^3\!\times\!{nt}$' if lx == ly == lz
                          else rf'${lx}\!\times\!{ly}\!\times\!{lz}\!\times\!{nt}$'
                          for lx, ly, lz, nt in extents]
            compact = [rf'${lx}$' if lx == ly == lz else label
                       for (lx, ly, lz, _), label in zip(extents, dimensions)]
            ticks = [0, *positions]
            full = [r'$\infty$', *dimensions]
            short = [r'$\infty$', *compact]
            volume_ticks.append((ticks, short))
            for ax in axes:
                ax.set_title(rf'$\beta_b={float(coupling.replace("p", ".")):g}$, $t/a^2={float(key):g}$',
                             fontsize=14, pad=4)
                ax.set_xticks(ticks, full, rotation=48, ha='right', rotation_mode='anchor', fontsize=12)
                ax.tick_params(axis='y', labelsize=13)

        handles = [Line2D([], [], marker='o', color=COLORS[op], label=LABELS[op]) for op in operators]
        handles.append(Line2D([], [], marker='s', mfc='white', color='.25', ls='none',
                              label='Infinite-volume limit'))
        for (name, ylabel), (fig, axes) in zip(quantities, panels):
            for ax in axes.flat[len(couplings):]:
                ax.set_visible(False)
            fig.get_layout_engine().set(w_pad=.035, h_pad=.025, wspace=.035, hspace=.035)
            fig.supylabel(ylabel, fontsize=23)
            fig.supxlabel(r'Lattice size at $1/V$ (short labels show $L/a$)', fontsize=15)
            fig.legend(handles=handles, loc='outside upper center', ncol=len(handles),
                       frameon=False, fontsize=13)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for ax, (ticks, short) in zip(axes.flat, volume_ticks):
                bounds = [label.get_window_extent(renderer) for label in ax.get_xticklabels()]
                if any(left.x1 + .16*max(left.width,right.width) > right.x0
                       for left, right in zip(bounds, bounds[1:])):
                    # The largest volumes cluster near 1/V=0. Stagger the
                    # compact labels while keeping the true tick positions.
                    ax.set_xticks(ticks, short, rotation=0, ha='center', fontsize=12)
                    for tick in ax.xaxis.get_major_ticks()[1::2]:
                        tick.set_pad(tick.get_pad() + 15)
            slides.save(fig, name, note='Stored infinite-volume fits. Points and volume ticks are at their fitted inverse-volume coordinates.')


def _save_beta_stack(slides, fig, axes, bf, name, *, xlim, ylims, legend_columns,
                     legend_size, window=None, note='', legend_inside=False):
    for ax, ratio, ylim in zip(axes, (False, True), ylims):
        ax.set(xlim=xlim, ylabel=(r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio
                                 else r'$\beta_{\mathrm{GF}}$'))
        if ylim is not None:
            ax.set_ylim(ylim)
        standard.overlay_perturbative(ax, bf.perturbative_beta_function, ratio=ratio)
        ax.axvline(U0, color='black', ls='--', lw=1.3, label=r'$g^2(t_0)$')
    axes[-1].set_xlabel(r'$g_{\mathrm{GF}}^2$')
    handles, labels = axes[0].get_legend_handles_labels()
    entries = {label: handle.lines[0] if isinstance(handle, ErrorbarContainer) else handle
               for handle, label in zip(handles, labels)}
    legend_options = dict(ncol=legend_columns, fontsize=legend_size, columnspacing=.8,
                          handlelength=1.55, handletextpad=.4)
    if legend_inside:
        axes[0].legend(entries.values(), entries.keys(), loc='best', facecolor='white',
                       edgecolor='#d6dde3', framealpha=.94, **legend_options)
    else:
        fig.legend(entries.values(), entries.keys(), loc='outside lower center', frameon=False, **legend_options)
    slides.save(fig, name, window=window, note=note)


def massless_data(slides,bf,*,flow,operators=('p',),window,color_by_coupling=True,
                  xlim=(0,16.2),ylims=(None,None)):
    palette = ('#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#e66101',
               '#17becf', '#8c564b', '#e377c2', '#556b2f', '#003366',
               '#b8860b', '#008080', '#a50f70', '#525252', '#66a61e')
    with slides.style():
        fig,axes=plt.subplots(2,1,figsize=(8,9),sharex=True,layout='constrained')
        couplings=sorted(bf.iv_fits,key=lambda c:float(c.replace('p','.')),reverse=True)
        for op in operators:
            first=True
            for i,coupling in enumerate(couplings):
                gm=bf.iv_fits[coupling]['g2'][flow][op];bm=bf.iv_fits[coupling]['beta'][flow][op]
                keys=[k for k in gm if k in bm and window[0]<=float(k)<=window[1]]
                if not keys:continue
                x=np.asarray([bf.infinite_volume.model.evaluate(0,gm[k]) for k in keys],object)
                y=np.asarray([bf.infinite_volume.model.evaluate(0,bm[k]) for k in keys],object)
                color=palette[i%len(palette)] if color_by_coupling else COLORS[op]
                label=rf'$\beta_b={float(coupling.replace("p",".")):g}$' if color_by_coupling else (LABELS[op] if first else None)
                for ax, values in zip(axes, (y, y/x**2)):
                    ax.errorbar(gv.mean(x),gv.mean(values),xerr=marginal_sd(x),yerr=marginal_sd(values),
                               fmt='o',color=color,ms=3.5,alpha=.85,label=label)
                first=False
        _save_beta_stack(slides, fig, axes, bf, 'massless_iv_beta_and_ratio', xlim=xlim, ylims=ylims,
                         # Export at 17 pt, two points above the previous 15 pt.
                         legend_columns=5 if color_by_coupling else 3, legend_size=17/SLIDE_LABEL_SCALE,
                         window=window, note='Massless infinite-volume data. Colors label bare couplings.'
                         if color_by_coupling else 'Massless infinite-volume data.')


def continuum_beta_stack(slides, result, bf, *, xlim, ylims, uv_functions=None):
    state=workspace(uv_functions)
    with slides.style():
        fig,axes=plt.subplots(2,1,figsize=(8,9),sharex=True,layout='constrained')
        for ax, ratio in zip(axes, (False, True)):
            if uv_functions is None:
                standard.plot_joint_continuum_curves(ax, result, ratio=ratio)
                continue
            curves = [curve for curve in uv_functions.curves if curve.ultraviolet]
            if not curves:
                plt.close(fig)
                raise ValueError('No UV-eligible continuum beta curve is available')
            for curve in curves:
                op = curve.key[2]
                lo, hi = curve.measured_domain
                for grid, style, label in (
                        (np.linspace(0., lo, 160), '--', None),
                        (np.linspace(lo, hi, 250), '-', LABELS.get(op, op))):
                    # over_g4 has the finite analytic limit at g²=0.
                    mean,sd=continuum_moments(uv_functions,curve,grid,state=state)
                    if not ratio:mean,sd=mean*grid**2,sd*grid**2
                    color = COLORS.get(op, '0.25')
                    ax.plot(grid, mean, color=color, ls=style, lw=1.6, label=label)
                    ax.fill_between(grid, mean-sd, mean+sd, color=color, alpha=.16)
            ax.plot([], [], color='0.3', ls='--', label=r'Continuation to $g^2_{\rm GF}=0$')
        _save_beta_stack(slides, fig, axes, bf, 'compactified_continuum_beta_and_ratio',
                         xlim=xlim, ylims=ylims, legend_columns=2, legend_size=14, legend_inside=True,
                         note=('UV-continued continuum curves and propagated uncertainty bands; '
                               'dashed below measured support, solid within measured support.'
                               if uv_functions is not None else
                               'Stored continuum curves and propagated uncertainty bands.'))


def flow_correlation(slides,bf,*,flow,operators,coupling,window,max_times=16):
    with slides.style():
        fig,axes=plt.subplots(1,len(operators),figsize=(4.5*len(operators),4),squeeze=False)
        for ax,op in zip(axes.flat,operators):
            fits=bf.iv_fits[coupling]['beta'][flow][op]
            keys=sorted((k for k in fits if window[0]<=float(k)<=window[1]),key=float)
            if not keys: raise ValueError('No IV times in the selected correlation window.')
            keys=[keys[i] for i in np.unique(np.linspace(0,len(keys)-1,min(len(keys),max_times),dtype=int))]
            values=[bf.infinite_volume.model.evaluate(0,fits[k]) for k in keys]
            corr=np.asarray(gv.evalcorr(values),float)
            im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm',origin='lower')
            ticks=np.unique(np.linspace(0,len(keys)-1,min(len(keys),5),dtype=int))
            ax.set_xticks(ticks,[f'{float(keys[i]):g}' for i in ticks],rotation=30)
            ax.set_yticks(ticks,[f'{float(keys[i]):g}' for i in ticks])
            ax.set(xlabel=r'$t/a^2$',ylabel=r'$t/a^2$')
            ax.text(.03,.97,LABELS[op],transform=ax.transAxes,va='top',color=COLORS[op],bbox=dict(fc='white',ec='none',alpha=.8))
            fig.colorbar(im,ax=ax,fraction=.046)
        slides.save(fig,'flow_time_correlation',window=window,note=f'Infinite-volume beta inputs, bare coupling {coupling.replace("p",".")}; displayed subset of times only')


def _physical_continuation(result, member, *, points=240, numeric=True):
    """Continue the *fitted* SFTX model, with no new fit or spline extrapolation.

    The physical threshold and its ratio are propagated by implicit
    differentiation, using the same parameter, beta-integral, anchor, and mass
    sources as chiral_scale._joint. Their shared covariance is retained.
    """
    from .physical_plot_moments import cached_display,retain_display
    if numeric:
        cached=cached_display(result,member,points)
        if cached is not None:return cached
    from scipy.optimize import brentq
    from ._analysis_engine.chiral_scale.api import MasslessBeta
    from ._analysis_engine.chiral_scale._numerics import finite_integral
    cfg=result.configuration
    beta=MasslessBeta.from_continuum(result.continuum,region=cfg.region,
        flow=cfg.flow,observable=cfg.observable,extension=cfg.beta_extension)
    plan=member.plan
    tr=plan._trajectory(beta,result.masses,cfg.coefficients)
    parameters=np.asarray(member.parameters,dtype=object)
    center=np.asarray(gv.mean(parameters),dtype=float)
    logt0=float(center[0]);tchi=member.t0_fm2;tchi_mean=float(gv.mean(tchi))
    from ._analysis_engine.lambda_parameter.beta import ContinuumBetaFunctions
    backend=None
    if numeric and isinstance(result.continuum,ContinuumBetaFunctions):
        from .physical_plot_moments import PhysicalPlotMoments
        backend=PhysicalPlotMoments(result,member)

    def parts(times,logt=logt0,**kwargs):
        return tr.parts(logt,np.atleast_1d(times),plan.power_family,plan.wilson_order,**kwargs)

    def continuum(times,logt=logt0,**kwargs):
        chi,mass,power=parts(times,logt,**kwargs)
        return chi+mass['delta']+power@center[1:1+power.shape[1]]

    anchor = None if backend is not None else finite_integral(beta.evaluate, tr.anchor, order=96)

    def integral_shift(coupling):
        integrals = np.array([finite_integral(beta.evaluate, float(u), order=96) for u in coupling])
        return integrals - gv.mean(integrals)

    def physical_response(times):
        chi, mass, power = parts(times)
        h = 2e-5
        log_response = (continuum(times, logt0+h) - continuum(times, logt0-h))/(2*h)
        h = 1e-4
        anchor_response = (continuum(times, istar=tr.Istar+h) - continuum(times, istar=tr.Istar-h))/(2*h)
        mass_responses = []
        for name, value in zip(('mc', 'ratio'), result.masses.values):
            mean = float(gv.mean(value))
            h = mean*1e-4
            response = (continuum(times, **{name:mean+h}) - continuum(times, **{name:mean-h}))/(2*h)
            mass_responses.append((response, value, mean))
        return chi, mass, power, log_response, anchor_response, mass_responses

    def physical_prediction(times):
        chi, mass, power, log_response, anchor_response, mass_responses = physical_response(times)
        if backend is not None:
            mean=chi+mass['delta']+power@center[1:1+power.shape[1]]
            response=backend.physical_response(chi,power,log_response,anchor_response,
                mass_responses,tr.anchor,U0)
            return mean,response
        amplitudes = parameters[1:1+power.shape[1]]
        prediction = chi + mass['delta'] + power@amplitudes
        prediction += log_response*(parameters[0]-logt0) - tr.curve(chi)*integral_shift(chi)
        prediction += anchor_response*(anchor-gv.mean(anchor))
        for response, value, mean in mass_responses:
            prediction += response*(value-mean)
        return prediction

    # Search inside the existing beta/mass domains, stopping at the massless
    # t0 if it already brackets the physical crossing. Extra evaluations are
    # inexpensive mean-model predictions, not new nonlinear fits.
    lower=float(plan.low_fm2)
    candidates=np.linspace(lower,max(tchi_mean,float(plan.high_fm2)),100)
    valid=[]
    for t in candidates:
        try:
            value=float(continuum(t)[0])
        except ValueError:
            continue
        if np.isfinite(value):valid.append((t,value-U0))
    brackets=[(a[0],b[0]) for a,b in zip(valid,valid[1:]) if a[1]*b[1]<0]
    if len(brackets)!=1:
        raise ValueError('The fitted physical-mass curve has no unique supported t0 crossing. '
                         'No scale ratio was inferred from an extrapolated plotting spline.')
    tphys_mean=brentq(lambda t:float(continuum(t)[0])-U0,*brackets[0],xtol=1e-13)
    crossing=physical_prediction(tphys_mean)
    h=tphys_mean*1e-4
    slope=float((continuum(tphys_mean+h)[0]-continuum(tphys_mean-h)[0])/(2*h))
    if slope<=0 or not np.isfinite(slope):
        raise ValueError('The physical t0 crossing must have a finite positive flow-time slope.')
    if backend is None:
        crossing_prediction=crossing[0]
        tphys=tphys_mean-(crossing_prediction-gv.mean(crossing_prediction))/slope
        ratio=gv.sqrt(tphys/tchi)
    else:
        tphys,tchi,ratio=backend.scales(tphys_mean,tchi_mean,-crossing[1][0]/slope)
    # The matching interval is a selection of data. The continuum curves can
    # go to earlier times, down to their beta and coefficient table limits.
    log_uv = max(logt0-float(tr.I(tr.domain[0]))+1e-7, np.log(np.finfo(float).tiny))
    massless_start = np.exp(log_uv)
    physical_start = massless_start
    try:
        physical_response(physical_start)
    except ValueError:
        # The finite-difference responses used for the band must also lie
        # within the tables. Bracket their lower limit in log(t).
        lo, hi = log_uv, np.log(lower)
        physical_response(lower)
        for _ in range(36):
            mid = (lo+hi)/2
            try:
                physical_response(np.exp(mid))
            except ValueError:
                lo = mid
            else:
                hi = mid
        physical_start = np.exp(min(hi+1e-6, np.log(lower)))

    def display_grid(start, end, *landmarks):
        return np.unique(np.r_[np.geomspace(start, lower, points//2),
                               np.linspace(start, end, points), lower, landmarks])

    grid=display_grid(physical_start,max(float(plan.high_fm2),tphys_mean),
                      float(plan.high_fm2),tphys_mean)
    physical=physical_prediction(grid)
    physical_sd=None
    if backend is not None:
        physical_sd=backend.state.sd(physical[1]);physical=physical[0]
    massless_grid=display_grid(massless_start,tchi_mean)
    massless=tr.invI(logt0-np.log(massless_grid))
    if not np.isfinite(massless).all() or not np.isclose(massless[-1],U0,rtol=1e-8):
        raise ValueError('Massless continuation did not reach the exact t0 threshold inside its beta domain.')
    massless_sd=None
    if backend is None:
        massless_prediction = massless + tr.curve(massless)*(parameters[0]-logt0-integral_shift(massless))
    else:
        response=tr.curve(massless)[:,None]*(backend.unit(backend.offset)[None,:]
            -backend.integral_response(massless,U0))
        massless_sd=backend.state.sd(response);massless_prediction=massless
    data=dict(times=grid,physical=physical,massless_times=massless_grid,
        massless=massless,massless_prediction=massless_prediction,t0_physical=tphys,t0_chiral=tchi,ratio=ratio,
        continuum=continuum,trajectory=tr,physical_sd=physical_sd,massless_sd=massless_sd,
        numeric_display_only=backend is not None)
    return retain_display(result,member,points,data) if backend is not None else data


def physical_matching(slides,result,candidate=None):
    """Continuum physical and massless crossings; residuals on separate axes."""
    index=int(np.argmax(result.central.weights)) if candidate is None else candidate
    member=result.central.members[index];fit=member.to_record()['fit'];p=result.physical
    continuation=_physical_continuation(result,member)
    n=member.plan.spacings;times=np.asarray(fit['times_fm2']);nt=len(times)
    inside=np.isin(np.round(p.times_fm2,12),np.round(times,12))
    means=np.asarray(gv.mean(p.couplings),float)
    from ._analysis_engine.core.uncertainty import standard_deviations
    sd=np.vstack(standard_deviations(p.couplings))
    pred=np.asarray(fit['prediction'])[n:].reshape(n,nt)
    source_sd=np.sqrt(np.diag(fit['source_covariance']))[n:].reshape(n,nt)
    colors=plt.get_cmap('tab10').colors
    tphys=continuation['t0_physical'];tchi=continuation['t0_chiral'];ratio=continuation['ratio']
    print(f'Candidate {index}: t0 physical={tphys} fm^2; t0 chiral={tchi} fm^2; '
          f'sqrt(t0 physical/t0 chiral)={ratio}; correlated local propagation.')
    scale_record=dict(candidate=index,t0_physical_mean=float(gv.mean(tphys)),
        t0_chiral_mean=float(gv.mean(tchi)),ratio_mean=float(gv.mean(ratio)),
        ratio_sdev=float(marginal_sd(ratio)),covariance_t0=gv.evalcov([tphys,tchi]).tolist(),
        ratio_definition='sqrt(t0_physical/t0_chiral)',threshold=float(U0),
        physical_curve_start_fm2=float(continuation['times'][0]),
        chiral_curve_start_fm2=float(continuation['massless_times'][0]),
        interpretation='Selected SFTX candidate; continuum physical-mass crossing, including fitted power terms; conditional local error')
    (slides.root/'physical_reference_scales.json').write_text(json.dumps(scale_record,indent=2)+'\n')
    with slides.style():
        fig,ax=plt.subplots(figsize=(12,6.5))
        ax.axvspan(times[0],times[-1],color='#93ac84',alpha=.20,zorder=0)
        fit_colors = ('#b34e79', '#57406e')
        markers = ('o', 's', 'D', '^', 'v', 'P')
        data_handles, data_labels = [], []
        for e in range(n):
            label=f'{float(gv.mean(p.spacings_fm[e])):.3f}'
            bars = ax.errorbar(np.asarray(p.times_fm2)[inside],means[e,inside],yerr=sd[e,inside],
                               fmt=markers[e%len(markers)],color='.24',mfc='.24' if e==0 else 'white',
                               capsize=2,ms=5.5,label=label,zorder=4)
            data_handles.append(bars.lines[0])
            data_labels.append(label)
        grid = continuation['times']
        physical = continuation['physical']
        massless = continuation['massless_prediction']
        physical_sd=continuation['physical_sd']
        if physical_sd is None:physical_sd=marginal_sd(physical)
        massless_sd=continuation['massless_sd']
        if massless_sd is None:massless_sd=marginal_sd(massless)
        for x, values, color, error in ((grid, physical, fit_colors[0],physical_sd),
                                 (continuation['massless_times'], massless, fit_colors[1],massless_sd)):
            mean = gv.mean(values)
            ax.fill_between(x,mean-error,mean+error,color=color,alpha=.23,linewidth=0)
        # Share endpoints between line styles for a continuous curve even
        # when a lattice matching time falls between two display samples.
        start, stop = (int(np.argmin(np.abs(grid-t))) for t in (times[0],times[-1]))
        physical_mean = gv.mean(physical)
        fitted = slice(start,stop+1)
        phys_line, = ax.plot(grid[fitted],physical_mean[fitted],color=fit_colors[0],zorder=3,
                             label=r'$N_f=2+1+1$, physical masses')
        for outside in (slice(None,start+1), slice(stop,None)):
            if len(grid[outside]) > 1:
                ax.plot(grid[outside],physical_mean[outside],color=fit_colors[0],ls='--',zorder=3)
        chi_line, = ax.plot(continuation['massless_times'],gv.mean(massless),color=fit_colors[1],
                            label=r'$N_f=4$, chiral limit')
        ax.plot(0,0,'o',color='.35',ms=4,clip_on=False,zorder=4)
        ax.tick_params(axis='both',labelsize=18)
        ax.xaxis.label.set_fontsize(22)
        ax.yaxis.label.set_fontsize(22)
        curves = ax.legend(handles=[phys_line,chi_line],frameon=False,loc='upper left',fontsize=17)
        ax.add_artist(curves)
        ax.legend(data_handles,data_labels,title=r'Lattice data, $a$ [fm]', frameon=False,
                  ncol=2, loc='upper left', bbox_to_anchor=(0,.77), fontsize=16, title_fontsize=17)
        tphys_mean, tchi_mean = gv.mean(tphys), gv.mean(tchi)
        ymin = min(0,np.min(gv.mean(massless)-massless_sd),
                   np.min(gv.mean(physical)-physical_sd), np.min((means-sd)[:n,inside]))
        ymax = max(U0,np.max(gv.mean(massless)+massless_sd),
                   np.max(gv.mean(physical)+physical_sd),np.max((means+sd)[:n,inside]))
        ax.set(xlabel=r'$t\ [\mathrm{fm}^2]$',ylabel=r'$g^2(t)$',
               xlim=(0,1.18*max(grid[-1],continuation['massless_times'][-1])),
               ylim=(ymin,ymax+.20*(ymax-ymin)))
        ax.hlines(U0,min(tphys_mean,tchi_mean),max(tphys_mean,tchi_mean),color='.4',ls='--',lw=1.2)
        for t,color,label in ((tphys,fit_colors[0],r'$t_0^{\mathrm{phys}}$'),(tchi,fit_colors[1],r'$t_0^{\chi}$')):
            tm = float(gv.mean(t))
            ax.errorbar(tm,U0,xerr=marginal_sd(t),fmt='o',mfc='white',color=color,capsize=4,ms=6,zorder=5)
            ax.vlines(tm,ax.get_ylim()[0],U0,color=color,ls='--',lw=1.1)
            ax.annotate(label,(tm,U0),xytext=(0,9),textcoords='offset points',ha='center',fontsize=19,color=color)
        midpoint = (tphys_mean+tchi_mean)/2
        ax.annotate(r'$g^2(t_0)\approx 8\pi^2/5$',(midpoint,U0),xytext=(0,33),textcoords='offset points',
                    ha='center',va='bottom',fontsize=18,color='.32')
        transform = ax.get_xaxis_transform()
        ax.annotate('',xy=(tchi_mean,.26),xytext=(tphys_mean,.26),
                    xycoords=transform,textcoords=transform,arrowprops=dict(arrowstyle='<->',color='.28'))
        ax.text(.97,.22,rf'$\sqrt{{t_0^{{\mathrm{{phys}}}}/t_0^{{\chi}}}}={ratio}$',
                transform=ax.transAxes,ha='right',va='top',fontsize=18,color='.28')
        ax.text(np.mean(times[[0,-1]]),.045,'SFTX matching window',transform=transform,
                ha='center',fontsize=16,color='#4c6346')
        q=member.diagnostics
        slides.save(fig,'physical_mass_matching',note=rf'Candidate {index}; $\xi={member.plan.xi:g}$; $Q={q.quality:.3g}$. '
                    'Curves are drawn over their supported intervals. The origin marks the common ultraviolet limit. '
                    'Bands and crossing error bars show pointwise propagated ±1 SD for this candidate.')
        fig,res=plt.subplots(figsize=(12,5))
        res.axvspan(times[0],times[-1],color='#87b5d7',alpha=.16)
        for e in range(n):
            color=colors[e]
            res.errorbar(times,means[e,inside]-pred[e],yerr=sd[e,inside],fmt='o',color=color,ms=4,
                label=rf'$a={float(gv.mean(p.spacings_fm[e])):.4f}\ \mathrm{{fm}}$')
            res.fill_between(times,-source_sd[e],source_sd[e],color=color,alpha=.06)
        res.axhline(0,color='.4',lw=1);res.set(xlabel=r'$t\ [\mathrm{fm}^2]$',ylabel=r'$g^2_{\mathrm{data}}-g^2_{\mathrm{fit}}$')
        res.legend(frameon=False,ncol=2)
        slides.save(fig,'physical_mass_residuals',note='Matching interval shaded; residual shading: propagated source SD, not a fit confidence band')
        fig,ax=plt.subplots(figsize=(12,6.5))
        for key,label,color in [('mass_nlo','Mass, NLO','#4477AA'),('mass_nnlo','Mass, NNLO','#66CCEE'),('power_delta_u','Power terms','#CC6677')]:
            ax.plot(times,fit[key],color=color,label=label)
        for e in range(n):ax.plot(times,pred[e]-np.asarray(fit['continuum']),ls='--',color=colors[e],label=rf'Cutoff, $a={float(gv.mean(p.spacings_fm[e])):.3f}$ fm')
        ax.axhline(0,color='.4',lw=1);ax.set(xlabel=r'$t\ [\mathrm{fm}^2]$',ylabel=r'$\Delta g^2_{\mathrm{GF}}$');ax.legend(frameon=False,ncol=2)
        slides.save(fig,'physical_matching_terms',note=f'Candidate {index}; finite-order contributions')
    return scale_record


def chiral_scale_fit_comparison(slides, chiral):
    """Show the existing per-fit scale results and write a key for the slide labels."""
    from dataclasses import asdict
    from ._analysis_engine import ChiralScaleCandidates, PlotStyle

    powers = {
        'D4': 'Dimension 4',
        'D4D6': 'Dimensions 4 and 6',
        'D4D6D8': 'Dimensions 4, 6, and 8',
        'D4logD6': 'Dimensions 4 and 6 with a running dimension-4 term',
        'D4mix': 'Mixed dimension-4 operators',
        'D4mixD6': 'Mixed dimension 4 plus dimension 6',
        'D4mixD6D8': 'Mixed dimension 4 plus dimensions 6 and 8',
    }
    cutoff_orders = {1: 'Linear', 2: 'Quadratic', 3: 'Cubic'}
    log_orders = {'0': 'constant in time', '1': 'linear in log time', '2': 'quadratic in log time'}
    rows = []
    for i, (member, weight) in enumerate(zip(chiral.central.members, chiral.central.weights), 1):
        plan = member.plan
        if plan.cutoff == 'free':
            cutoff = 'all coefficients free at each time'
        elif plan.cutoff.startswith('free2log'):
            cutoff = f'first two free at each time, third {log_orders[plan.cutoff[-1]]}'
        else:
            cutoff = f'all coefficients {log_orders[plan.cutoff[-1]]}'
        rows.append({'Fit': i, 'Flow window (fm²)': f'{plan.low_fm2:g} to {plan.high_fm2:g}',
                     'Lattice cutoff': f'{cutoff_orders[plan.cutoff_degree]}: {cutoff}',
                     'Power corrections': powers[plan.power_family],
                     'Central weight': float(weight), 'Residual dof': member.diagnostics.residual_dof,
                     **asdict(plan)})
    key = pd.DataFrame(rows)
    key_path = slides.root / 'chiral_scale_fit_key.csv'
    key.to_csv(key_path, index=False)
    with slides.style():
        style = PlotStyle(usetex=False, tick_size=15, marker_size=5, band_alpha=.16)
        figure = ChiralScaleCandidates(source=chiral, mark_residual_dof=None, slide_labels=True).render(
            None, style=style, legend=True)
        target = slides.save(figure, 'chiral_scale_fit_comparison',
                             note='Error bars show one propagated SD per fit. Dashed lines and bands '
                             'show the combined estimate and one SD at each scale. A single fit '
                             'has weight one.')
    if slides.show:
        from IPython.display import display

        display(key[['Fit', 'Flow window (fm²)', 'Lattice cutoff', 'Power corrections']])
        print(f'Saved fit key: {key_path.resolve()}')
    return target


def chiral_scale_fit_comparison_from_record(slides, path):
    """Plot saved marginal uncertainties without revisiting live source ancestry.

    These lightweight values are used only for the error bars in this figure.
    The original live scan supplies every subsequent uncertainty calculation.
    """
    from types import SimpleNamespace
    from ._analysis_engine.chiral_scale import ChiralScaleAnalysisResult, ChiralScalePlan

    record = json.loads(Path(path).read_text())
    if record.get('schema') != 'betafn._analysis_engine.chiral-scale-analysis' or record.get('version') != 1:
        raise ValueError('Expected a completed chiral-scale analysis record')
    factory = gv.gvar_factory()

    def marginal(entry):
        mean = np.asarray(entry['mean'], float)
        error = np.asarray(entry['sdev'], float)
        if (mean.shape != (1,) or error.shape != (1,) or not np.isfinite([mean, error]).all()
                or mean[0] <= 0 or error[0] < 0):
            raise ValueError('Invalid saved chiral-scale mean or uncertainty')
        return factory(mean[0], error[0])

    def average(entry):
        members = tuple(SimpleNamespace(plan=ChiralScalePlan(**member['plan']),
                         t0_fm2=marginal(member['t0_fm2']),
                         diagnostics=SimpleNamespace(residual_dof=member['diagnostics']['residual_dof']))
                        for member in entry['members'])
        weights = np.asarray(entry['weights'], float)
        if (not members or weights.shape != (len(members),) or not np.isfinite(weights).all()
                or np.any(weights < 0) or not np.isclose(weights.sum(), 1.)):
            raise ValueError('Invalid saved chiral-scale weights')
        return SimpleNamespace(members=members, weights=weights, t0_fm2=marginal(entry['t0_fm2']),
                               excluded=tuple(entry['excluded']))

    display_result = ChiralScaleAnalysisResult(None, None, average(record['central']),
        tuple((item['xi'], average(item['result'])) for item in record['scale_variations']))
    return chiral_scale_fit_comparison(slides, display_result)


def sftx(slides,chiral,strong=None):
    xi0=float(chiral.central.members[0].plan.xi)
    scenarios=sorted(((xi0,chiral.central),*chiral.scale_variations),key=lambda v:v[0])
    xi=np.asarray([x for x,_ in scenarios]); t0=float(gv.mean(chiral.t0_fm2))
    shifts=100*np.asarray([float(gv.mean(a.t0_fm2))/t0-1 for _,a in scenarios])
    t0sd=100*float(marginal_sd(chiral.t0_fm2))/t0
    with slides.style():
        fig,axes=plt.subplots(2 if strong is not None else 1,1,figsize=(9,7 if strong is not None else 5),sharex=True,squeeze=False)
        ax=axes[0,0];ax.axhspan(-t0sd,t0sd,color='.7',alpha=.25,label='Central propagated ±1 SD')
        ax.plot(xi,shifts,'o-',color='#003366');ax.scatter([xi0],[0],color='black',s=65,zorder=4,label='Central scale')
        ax.axhline(0,color='.5',lw=.9);ax.set_ylabel(r'$t_{0,\chi}$'+'\nrelative shift (%)');ax.legend(frameon=False,fontsize=11)
        rows=[dict(xi=float(x),t0_shift_percent=float(y)) for x,y in zip(xi,shifts)]
        if strong is not None:
            lookup={float(x):float(s) for x,s in strong.scale_shifts};lookup[xi0]=0.
            if set(xi)!=set(lookup):raise ValueError('Chiral and alpha scale scenarios differ; rerun the matching stages consistently.')
            budget=strong.budget.to_record();mean=abs(float(budget['mean']))
            ax=axes[1,0];ax.axhspan(-100*budget['input_sd']/mean,100*budget['input_sd']/mean,color='.7',alpha=.25)
            ashifts=100*np.asarray([lookup[x] for x in xi])/mean
            ax.plot(xi,ashifts,'o-',color='#b22222');ax.scatter([xi0],[0],color='black',s=65,zorder=4);ax.axhline(0,color='.5',lw=.9)
            ax.set_ylabel(r'Blinded $\alpha_s^{(5)}(M_Z)$'+'\nrelative shift (%)')
            for row,y in zip(rows,ashifts):row['alpha_shift_percent']=float(y)
        axes[-1,0].set_xlabel(r'Renormalization-scale multiplier $\xi$')
        axes[-1,0].set_xticks(xi)
        slides.save(fig,'sftx_scale_variation',blinded=strong is not None,note='Separate scale refits; shifts are not independent statistical samples; central bands exclude envelopes')
        pd.DataFrame(rows).to_csv(slides.root/'sftx_scale_shifts.csv',index=False)
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        records=[]
        for x,avg in scenarios:
            for i,m in enumerate(avg.members):
                q=m.diagnostics
                records.append(dict(xi=x,candidate=i,Q=q.quality,loss_over_expected=q.loss/q.expected_loss,weight=avg.weights[i]))
        table=pd.DataFrame(records)
        for i,block in table.groupby('candidate'):
            axes[0].plot(block.xi,100*block.Q,'o-',label=f'Candidate {i}')
            axes[1].plot(block.xi,block.loss_over_expected,'o-')
        axes[0].set(xlabel=r'$\xi$',ylabel='Candidate Q (%)');axes[0].legend(frameon=False)
        axes[1].set(xlabel=r'$\xi$',ylabel='Loss / expected loss');axes[1].axhline(1,color='.5',ls='--')
        slides.save(fig,'sftx_fit_quality',note='Candidate diagnostics; no Q is assigned to a model average')


def lambda_figures(slides,results,bf,*,show_msbar=False):
    from ._analysis_engine.lambda_parameter import LambdaScheme
    if not results:raise RuntimeError('Complete the Lambda cell first.')
    matching_guide = min(result.beta.ultraviolet.measured_domain[0] for result in results.values())
    with slides.style():
        fig,ax=plt.subplots(figsize=(10,6))
        fig2,ax2=plt.subplots(figsize=(10,6))
        for op,result in results.items():
            x=np.linspace(0,result.reference_coupling,300)
            mean,sd,cm,cs=integrand_moments(result,x);color=COLORS.get(op,'.25')
            ax.plot(x,mean,color=color,label=LABELS.get(op,op));ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.15)
            # Preserve cross-coupling correlations in this visualization; the
            # production integral still uses its original adaptive quadrature.
            ax2.plot(x,cm,color=color,label=LABELS.get(op,op))
            ax2.fill_between(x,cm-cs,cm+cs,color=color,alpha=.15)
        for axis in (ax,ax2):
            axis.axvline(matching_guide,color='.35',ls=':',lw=2.1,
                         label=rf'$g_{{\mathrm{{match,min}}}}^2={matching_guide:.6g}$')
            axis.axvline(U0,color='black',ls='--',lw=1.8,label=r'$g^2(t_0)=8\pi^2/5$')
        ax.set(xlabel=r'$g^2_{\mathrm{GF}}$',ylabel=r'$J(g^2_{\mathrm{GF}})$')
        legend_style = dict(frameon=True, facecolor='white', edgecolor='none', framealpha=.94)
        ax.legend(**legend_style)
        slides.save(fig,'lambda_regular_integrand',blinded=True,
            note=f'Regularized integrand. Dotted guide at {matching_guide:.6g} marks the lowest operator UV cutoff.')
        ax2.set(xlabel=r'$g^2_{\rm GF}$',ylabel=r'$\int_0^u J(v)\,dv$');ax2.legend(**legend_style)
        slides.save(fig2,'lambda_cumulative_integral',note='Correlated trapezoid visualization; production Lambda retains its original quadrature')
        fig,ax=plt.subplots(figsize=(8.5,5))
        for j,(op,result) in enumerate(results.items()):
            for scheme,offset,marker in [(LambdaScheme.GradientFlow,-.08,'o'),(LambdaScheme.MSbar,.08,'s')]:
                if scheme==LambdaScheme.MSbar and not show_msbar:continue
                value=result.value(scheme).value
                ax.errorbar(j+offset,gv.mean(value),yerr=marginal_sd(value),fmt=marker,color=COLORS.get(op,'.3'),capsize=3,label=scheme.value if j==0 else None)
        ax.set_xticks(range(len(results)),[LABELS.get(op,op) for op in results]);ax.set_ylabel(r'$\sqrt{8t_{0,\chi}}\,\Lambda$');ax.legend(frameon=False)
        slides.save(fig,'lambda_by_operator',blinded=True)


def alpha_budget(slides,strong):
    record=strong.budget.to_record();mean=abs(record['mean'])
    systematic_labels = {'running and bottom matching': 'Running and bottom matching'}
    names = ['Propagated joint inputs',
             *(systematic_labels.get(r['name'], r['name']) for r in record['systematic_estimates']),
             'Working combined uncertainty']
    vals=[record['input_sd']]+[r['magnitude'] for r in record['systematic_estimates']]+[record['working_combined_sd']]
    with slides.style():
        fig,ax=plt.subplots(figsize=(11,5.2))
        ax.barh(range(len(names)),100*np.asarray(vals)/mean,color=['#003366']+['#228b22']*(len(names)-2)+['#b22222'])
        ax.set_yticks(range(len(names)),[textwrap.fill(n,32) for n in names]);ax.invert_yaxis();ax.set_xlabel('Relative uncertainty / declared envelope (%)')
        for i,v in enumerate(vals):ax.text(100*v/mean,i,f'  {100*v/mean:.3f}%',va='center',fontsize=15)
        ax.set_xlim(0,1.2*100*max(vals)/mean)
        slides.save(fig,'alpha_uncertainty_summary',blinded=True,note='Input covariance retained; declared envelopes combined in quadrature; broader unassessed systematics remain separate')
        terms=record['input_terms'];fig,ax=plt.subplots(figsize=(11,6))
        ax.barh(range(len(terms)),[t['percent'] for t in terms],color=['#b22222' if t['percent']<0 else '#003366' for t in terms])
        labels={'blinded_radius_lambda_msbar':r'$\sqrt{8t_0}\Lambda_{\overline{\rm MS}}$', 'smearing_radius_fm':r'$\sqrt{8t_0}$ [fm]', 'bottom_msbar_mass_at_itself_gev':r'$m_b(m_b)$','z_conventional_mass_gev':r'$M_Z$','z_width_gev':r'$\Gamma_Z$'}
        ax.set_yticks(range(len(terms)),[labels.get(t['name'],'Shared Lambda–radius covariance' if t['name'].startswith('covariance:') else t['name']) for t in terms])
        ax.invert_yaxis();ax.axvline(0,color='.4');ax.set_xlabel('Signed share of propagated input variance (%)')
        slides.save(fig,'alpha_input_covariance_budget',blinded=True,note='Signed covariance terms reconstruct the propagated variance; negative terms are cancellations')


def _interpolation_times(result, window, spacing):
    """Choose display slices from fitted times; never change the fitted input grid."""
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('Presentation flow-time spacing must be positive and finite.')
    times=np.asarray([float(t) for t in result.configuration.flow_times
                      if window[0]-1e-10 <= float(t) <= window[1]+1e-10])
    if not len(times):
        raise ValueError('No fitted times in the presentation window.')
    times=np.unique(times)
    phase=(times-times[0])/spacing
    selected=times[np.isclose(phase,np.rint(phase),atol=1e-8,rtol=0)]
    return selected


def _draw_joint_interpolation(ax, result, bf, *, window, ratio, time_spacing=.2, show_data=True):
    """Stored finite-time marginal bands and original IV GVar error bars."""
    times=_interpolation_times(result,window,time_spacing)
    for curve in result.curves:
        operators=curve.observables if curve.observable=='common' else (curve.observable,)
        for op in operators:
            for t in times:
                x=[];y=[]
                for coupling in bf.iv_fits:
                    if float(coupling.replace('p','.')) not in curve.bare_couplings:continue
                    gm={round(float(k),10):v for k,v in bf.iv_fits[coupling]['g2'][curve.flow][op].items()}
                    bm={round(float(k),10):v for k,v in bf.iv_fits[coupling]['beta'][curve.flow][op].items()}
                    key=round(t,10)
                    if key not in gm or key not in bm:
                        raise ValueError('The current interpolation inputs lack a fitted flow time.')
                    x.append(bf.infinite_volume.model.evaluate(0,gm[key]))
                    y.append(bf.infinite_volume.model.evaluate(0,bm[key]))
                if not x:continue
                x=np.asarray(x,object);y=np.asarray(y,object)
                low=max(min(gv.mean(x)),curve.domain[0]);high=min(max(gv.mean(x)),curve.domain[1])
                if high<=low:continue
                grid=np.linspace(low,high,100)
                members=getattr(curve,'members',())
                if members and not all(m.window[0]<=t<=m.window[1] for m in members):
                    raise ValueError('Choose a common model time window for the presentation interpolation.')
                mean,sd=joint_moments(curve,grid,inverse_time=1/t,observable=op)
                scale=grid**2 if ratio else 1.
                mean,sd=np.asarray(mean)/scale,np.asarray(sd)/scale
                if not np.isfinite(mean).all() or not np.isfinite(sd).all() or np.any(sd<0):
                    raise ValueError('Invalid interpolation prediction or standard deviation.')
                ax.plot(grid,mean,color=COLORS[op],alpha=.65,lw=1.25)
                ax.fill_between(grid,mean-sd,mean+sd,color=COLORS[op],alpha=.12,linewidth=0)
                if show_data:
                    values=y/x**2 if ratio else y
                    ax.errorbar(gv.mean(x),gv.mean(values),xerr=marginal_sd(x),yerr=marginal_sd(values),
                                fmt='o',ms=3,alpha=.65,color=COLORS[op],lw=.8,capsize=1.5)
            ax.plot([],[],color=COLORS[op],label=LABELS[op])
    return times


def joint_interpolation(slides,result,bf,*,window,time_spacing=.2):
    """Display 0.2-spaced fitted-time slices without thinning the fit itself."""
    with slides.style():
        for ratio in (False,True):
            fig,ax=plt.subplots(figsize=(10.5,6.5))
            recording=plot_layers.Recorder(ax)
            times=_draw_joint_interpolation(recording,result,bf,window=window,ratio=ratio,time_spacing=time_spacing)
            if ratio:
                plot_layers.remember(result,'interpolation_ratio',(*map(float,window),float(time_spacing)),recording.layers)
            ax.set(xlabel=r'$g^2_{\rm GF}$',ylabel=r'$\beta_{\rm GF}/g_{\rm GF}^4$' if ratio else r'$\beta_{\rm GF}$',xlim=(0,16.2))
            standard.overlay_perturbative(ax,bf.perturbative_beta_function,ratio=ratio)
            ax.axvline(U0,color='black',ls='--',lw=1.2,label=r'$g^2(t_0)$')
            ax.legend(frameon=False,ncol=2,fontsize=12)
            slides.save(fig,'interpolation_beta_over_g4' if ratio else 'interpolation_beta',window=window,
                note=f'{len(times)} display slices on a {time_spacing:g} flow-time grid; all fitted times retained. '
                     'Bands: marginal fitted SD; horizontal/vertical bars: original IV inputs and correlated beta/g^4.')


def _draw_continuum(ax,result,*,ratio,uv_functions=None):
    if uv_functions is None:
        standard.plot_joint_continuum_curves(ax,result,ratio=ratio)
        return
    curves=[curve for curve in uv_functions.curves if curve.ultraviolet]
    if not curves:raise ValueError('No UV-eligible continuum beta curve is available')
    state=workspace(uv_functions)
    for curve in curves:
        op=curve.key[2];lo,hi=curve.measured_domain
        for grid,style,label in ((np.linspace(0.,lo,160),'--',None),
                                 (np.linspace(lo,hi,250),'-',LABELS.get(op,op))):
            mean,sd=continuum_moments(uv_functions,curve,grid,state=state)
            if not ratio:mean,sd=mean*grid**2,sd*grid**2
            color=COLORS.get(op,'0.25')
            ax.plot(grid,mean,color=color,ls=style,lw=2.6,label=label,zorder=4)
            ax.fill_between(grid,mean-sd,mean+sd,color=color,alpha=.18,linewidth=0,zorder=3)
    ax.plot([],[],color='0.3',ls='--',label=r'Continuation to $g^2_{\rm GF}=0$')


def continuum_beta(slides,result,bf,*,ratio,uv_functions=None):
    """Separate continuum figure with its own notebook x/y limits."""
    with slides.style():
        fig,ax=plt.subplots(figsize=(10.5,6.5))
        recording=plot_layers.Recorder(ax)
        _draw_continuum(recording,result,ratio=ratio,uv_functions=uv_functions)
        ax.set(xlim=(0,16.2),xlabel=r'$g^2_{\mathrm{GF}}$',
               ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
        standard.overlay_perturbative(recording,bf.perturbative_beta_function,ratio=ratio)
        recording.axvline(U0,color='black',ls='--',lw=1.3,label=r'$g^2(t_0)$')
        if ratio:
            plot_layers.remember(result,'continuum_ratio',(),recording.layers)
        ax.legend(frameon=False,ncol=2,fontsize=14)
        slides.save(fig,'compactified_continuum_beta_over_g4' if ratio else 'compactified_continuum_beta',
                    note='Continuum limit with marginal SD bands; dashed continuation below measured support.')


def continuum_with_interpolation(slides,result,bf,*,window,time_spacing=.2,uv_functions=None):
    """Only replay source plot arrays from 7 and 9A. No numerical evaluation."""
    interpolation=plot_layers.require(result,'interpolation_ratio',(*map(float,window),float(time_spacing)))
    continuum=plot_layers.require(result,'continuum_ratio',())
    with slides.style():
        fig,ax=plt.subplots(figsize=(10.5,6.5))
        print('[presentation 9B] Combining already plotted interpolation and continuum data',flush=True)
        plot_layers.replay(ax,interpolation)
        plot_layers.replay(ax,continuum)
        ax.set(xlim=(0,16.2),xlabel=r'$g^2_{\mathrm{GF}}$',ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$')
        ax.plot([],[],color='.35',lw=1.25,alpha=.65,label='Finite-time interpolation')
        ax.plot([],[],color='.35',lw=2.6,label='Continuum limit')
        handles,labels=ax.get_legend_handles_labels();entries=dict(zip(labels,handles))
        ax.legend(entries.values(),entries.keys(),frameon=False,ncol=2,fontsize=13)
        print('[presentation 9B] Exporting PDF, SVG and PNG',flush=True)
        slides.save(fig,'compactified_continuum_with_interpolation_beta_over_g4',window=window,
                    note=f'Exact plot layers from cells 7 and 9A; displayed spacing {time_spacing:g}. '
                         'No fit, prediction, input error bar or covariance is evaluated in 9B.')


def joint_quality(slides,result):
    rows=[]
    for curve in result.curves:
        for j,member in enumerate(getattr(curve,'members',(curve,))):
            q=member.evidence.quality
            rows.append(dict(operator=curve.observable,model=j,loss_over_expected=q.normalized_statistic,
                q_percent=100*q.q_value,q_error_percent=100*q.q_mc_error,
                q_upper_limit_percent=(-100*np.expm1(np.log(.05)/q.q_samples) if q.q_samples and q.q_exceedances==0 else np.nan)))
    data=pd.DataFrame(rows);data.to_csv(slides.root/'joint_quality_source.csv',index=False)
    with slides.style():
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        labels=[]
        for i,row in enumerate(data.itertuples()):
            color=COLORS.get(row.operator,'.3');labels.append(f'{LABELS.get(row.operator,row.operator)} / {row.model}')
            axes[0].plot(i,row.loss_over_expected,'o',color=color,ms=7)
            if np.isfinite(row.q_upper_limit_percent):
                axes[1].errorbar(i,row.q_upper_limit_percent,yerr=.25*row.q_upper_limit_percent,uplims=True,fmt='v',color=color)
            else:axes[1].errorbar(i,row.q_percent,yerr=row.q_error_percent,fmt='o',color=color,ms=7,capsize=3)
        axes[0].axhline(1,color='.5',ls='--');axes[0].set_ylabel('Loss / expected loss')
        axes[1].set_ylabel('Joint-fit Q (%)')
        for ax in axes:ax.set_xticks(range(len(labels)),labels,rotation=15,ha='right',fontsize=12)
        slides.save(fig,'joint_fit_quality',note='Complete joint fit per operator/model; Q from correlated residual distribution')


def source_flow(slides,flow,*,name):
    """Source and stage views retain signed allocations; no new errors are invented."""
    flow.check(); allocations=flow.allocations();total=flow.total_variance
    from collections import defaultdict
    source=defaultdict(float)
    for path,amount in flow.paths:source[path[0]]+=amount
    order=sorted(source,key=lambda k:abs(source[k]),reverse=True)
    chosen=order[:8];amounts=[source[k] for k in chosen]
    short_labels = {
        'continuum/prior': 'Continuum priors',
        'continuum/spread': 'Model spread',
        'systematic/SFTX-scale-variation': 'SFTX scale',
        'systematic/running-and-bottom-matching': 'Running and matching',
        'radius/scale-data': 'Scale data',
        'mass': 'Chiral limit',
        'volume': 'Infinite Volume limit',
        'joint': 'Joint interpolation + continuum',
        'radius/continuum': 'Continuum input to scale',
        'physical-matching': 'Scale inputs other than beta',
        'running': 'Running to the Z mass',
        'lambda/pt-extension': 'UV integral',
        'lambda/intermediate': 'Intermediate integral',
        'lambda/strong': 'Strong-coupling integral',
    }
    def label(key):
        if key.startswith('region/'):
            region = flow.nodes[key]['label'].splitlines()[0]
            return {'PT extension': 'UV integral', 'Intermediate': 'Intermediate integral',
                    'Strong': 'Strong-coupling integral'}.get(region, region)
        return short_labels.get(key, flow.nodes[key]['label'])

    labels=[label(k) for k in chosen]
    if len(order)>8:
        labels.append('Other sources');amounts.append(sum(source[k] for k in order[8:]))
    # The final node always repeats 100% and is still recorded in the JSON.
    stage=[k for k in allocations if flow.nodes[k]['column']>0 and k != flow.target]
    integral_order = {'lambda/pt-extension': 0, 'lambda/intermediate': 1, 'lambda/strong': 2}
    stage.sort(key=lambda k:(flow.nodes[k]['column'], integral_order.get(k, 0), k))
    grouped=all(key in stage for key in ('mass','volume','joint'))
    def stage_group(key):
        if key in ('mass','volume','joint'):return 0
        if key.startswith(('lambda/','region/')) or key=='input/lambda':return 1
        if key.startswith('radius/') or key in ('physical-matching','input/radius'):return 2
        if key=='running':return 3
        return 4
    if grouped:
        preferred={'mass':0,'volume':1,'joint':2,'input/lambda':3,**integral_order}
        stage.sort(key=lambda k:(stage_group(k),preferred.get(k,0),flow.nodes[k]['column'],k))
    with slides.style():
        fig,axes=plt.subplots(1,2,figsize=(16,max(5,.46*max(len(stage),len(labels))+2)))
        for ax,title,names,values in (
                (axes[0],'Sources',labels,amounts),
                (axes[1],'Analysis stages',[label(k) for k in stage],[allocations[k] for k in stage])):
            percentages=100*np.asarray(values)/total
            positions=np.arange(len(names),dtype=float)
            if title=='Analysis stages':
                breaks=([i for i in range(1,len(stage)) if stage_group(stage[i])!=stage_group(stage[i-1])]
                        if grouped else ([3] if len(names)>3 else []))
                for boundary in breaks:
                    positions[boundary:]+=.8
                    ax.axhline((positions[boundary-1]+positions[boundary])/2,color='.6',lw=.8,ls='--')
            ax.barh(positions,percentages,color=['#b22222' if v<0 else '#003366' for v in percentages])
            ax.set_yticks(positions,[textwrap.fill(n,24) if '$' not in n else n for n in names],fontsize=12)
            ax.tick_params(axis='x',labelsize=12)
            ax.set_title(title,fontsize=15)
            ax.invert_yaxis()
            ax.axvline(0,color='.5')
        fig.supxlabel('Signed share of final variance (%)',fontsize=15)
        slides.save(fig,name,blinded=True,note='The stage panel traces shared uncertainty. Its bars are not additive.')
        (slides.root/f'{name}_sources.json').write_text(json.dumps(flow.to_record(),indent=2)+'\n')


def scan_comparison(slides,table,*,operator='c',scheme='MSbar',maximum_cases=30):
    """Display explicitly supplied completed scan rows; never starts a scan."""
    data=pd.DataFrame(table).copy()
    data=data[(data.operator==operator)&(data.scheme==scheme)].copy()
    if data.empty:raise ValueError('No completed systematic rows for that operator/scheme.')
    if len(data)>maximum_cases:
        raise ValueError('Select at most maximum_cases explicit scan rows for a readable slide; no rows were silently dropped.')
    cutoff_column = 'cutoff_powers_tag' if 'cutoff_powers_tag' in data else 'cutoff_degree'
    data=data.sort_values(['lower','upper','degree',cutoff_column,'covariance'])
    cutoff_label = 'd' if cutoff_column == 'cutoff_powers_tag' else 'cutoff degree'
    labels=[f'[{r.lower:g},{r.upper:g}], N={r.degree}, {cutoff_label}={getattr(r, cutoff_column)}'
            for r in data.itertuples()]
    with slides.style():
        fig,ax=plt.subplots(figsize=(11,max(5,.35*len(data)+2)))
        for i,row in enumerate(data.itertuples()):
            accepted=getattr(row,'accepted_for_comparison',True)
            ax.errorbar(row.mean,i,xerr=row.sdev,fmt='o' if accepted else 'x',color=COLORS.get(operator,'.3'),alpha=1 if accepted else .4,capsize=2)
        ax.set_yticks(range(len(data)),labels,fontsize=10);ax.invert_yaxis()
        ax.set_xlabel(r'$\sqrt{8t_0}\Lambda_{\overline{\rm MS}}$' if scheme=='MSbar' else r'$\sqrt{8t_0}\Lambda_{\rm GF}$')
        slides.save(fig,'lambda_systematic_stability',blinded=True,note='Window, degree, cutoff comparison; shared ensembles; selected completed cases, no new fit')
        data.to_csv(slides.root/'lambda_systematic_stability_source.csv',index=False)
