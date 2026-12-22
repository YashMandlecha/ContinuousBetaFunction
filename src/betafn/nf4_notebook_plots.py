"""Read-only presentation of completed Nf=4 fits for nf4_notebook.

No fits, covariance estimates, weights or Lambda values are recomputed here.
All curves, residuals and correlation diagnostics use the stored GVars.
"""
from pathlib import Path
from types import SimpleNamespace
import re
import textwrap
from contextlib import contextmanager
from contextvars import ContextVar

import gvar as gv
from .numeric_uncertainty import marginal_sd
import numpy as np
import pandas as pd

OP_COLORS = {'p': '#d62728', 'c': '#228b22', 's': '#003366'}
OP_LABELS = {'p': 'Wilson', 'c': 'clover', 's': 'Symanzik'}
PT_LABELS = ('1-loop universal', '2-loop universal', '3-loop GF', '4-loop GF (prelim.)')
PT_LINESTYLES = (':', '--', '-.', (0, (5, 1.5, 1, 1.5, 1, 1.5)))
_FIGURE_WRITER = ContextVar('nf4_figure_writer', default=None)


@contextmanager
def figure_writer(writer):
    """Temporarily select an export writer for read-only presentation figures."""
    token = _FIGURE_WRITER.set(writer)
    try:
        yield
    finally:
        _FIGURE_WRITER.reset(token)


def _plain(text):
    return re.sub(r'\\(?:mathrm|mathit|mathbf|rm)|[\s{}_$^\\]', '', text)


def overlay_perturbative(ax, pt, *, ratio=False):
    """Nf=4 beta=-sum B_k*x^(k+2); x=g_GF^2. Finite ratio at zero."""
    if getattr(pt, 'nf', 4) != 4:
        raise ValueError('Nf=4 figures require Nf=4 perturbative coefficients')
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    for line in list(ax.lines):
        if line.get_gid() in ('nf4-pt-1', 'nf4-pt-2', 'nf4-pt-3', 'nf4-pt-4'):
            line.remove()
    grid = np.linspace(0., max(float(xlim[1]), .01), 500)
    # Four-loop GF b3 (theory/four_loop_gf.py) whenever the theory provides it.
    orders = (1, 2, 3, 4)[:getattr(pt, 'max_loops', 3)]
    for loops, linestyle, label in zip(orders, PT_LINESTYLES, PT_LABELS):
        coefficients = pt.series(loops) if hasattr(pt, 'series') else pt.b[:loops]
        value = -sum(b * grid**k / pt.nrm**(k+1) for k, b in enumerate(coefficients))
        if not ratio:
            value = value * grid**2
        line, = ax.plot(grid, value, color='0.4', ls=linestyle, lw=1.6,
                        label=label, zorder=1)
        line.set_gid(f'nf4-pt-{loops}')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def apply_limits(fig, limits=None, *, figure_name=None):
    """Use the notebook's view controls without changing data or fit domains."""
    limits = limits or {}
    overrides = limits.get('figures', {}).get(figure_name, {})
    for index, ax in enumerate(fig.axes):
        x, y = _plain(ax.get_xlabel()), _plain(ax.get_ylabel())
        if 'Residual' in y or 'residual' in y:
            group = 'interpolation_residual'
        elif 'beta' in y:
            ratio = '/' in y and 'g' in y and '4' in y
            if 'a2/t' in x:
                group = 'continuum_beta_over_g4_vs_a2_over_t' if ratio else 'continuum_beta_vs_a2_over_t'
            else:
                group = 'beta_over_g4_vs_g2' if ratio else 'beta_vs_g2'
        else:
            group = None
        settings = dict(limits.get(group, {})) if group else {}
        settings.update({k: v for k, v in overrides.items()
                         if k in ('xlim', 'ylim') and v is not None})
        settings.update(overrides.get('axes', {}).get(index, {}))
        for coordinate in ('x', 'y'):
            bounds = settings.get(f'{coordinate}lim')
            if bounds is not None:
                getattr(ax, f'set_{coordinate}lim')(*bounds)
    return fig


def decorate(fig, pt, *, details, window=None, mode=None, limits=None, figure_name=None):
    """Place details above the legend and add perturbative references."""
    supy = getattr(fig, '_supylabel', None)
    shared_beta_label = next((a.get_ylabel() for a in fig.axes
                              if _plain(a.get_ylabel()).startswith('beta')
                              and 'g' in _plain(a.get_xlabel()) and '2' in _plain(a.get_xlabel())), '')
    for ax in fig.axes:
        title = ax.get_title()
        if title:
            ax.set_title('')
            ax.text(.03, .97, title, transform=ax.transAxes, va='top', fontsize=10,
                    color='0.35', bbox=dict(facecolor='white', edgecolor='none', alpha=.75))
        x = _plain(ax.get_xlabel())
        y = _plain(ax.get_ylabel() or (supy.get_text() if supy else shared_beta_label))
        if 'g' in x and '2' in x and y.startswith('beta'):
            # Legacy comparison lines are superseded, never alter fitted lines.
            for line in list(ax.lines):
                if re.match(r'[1234][- ]loop', line.get_label().lower()) and not line.get_gid():
                    line.remove()
            overlay_perturbative(ax, pt, ratio=('/' in y and 'g' in y and '4' in y))
            if not ('/' in y and 'g' in y and '4' in y):
                for line in list(ax.lines):
                    if line.get_gid() == 'nf4-t0':
                        line.remove()
                xlim, ylim = ax.get_xlim(), ax.get_ylim()
                line = ax.axvline(8*np.pi**2/5, color='black', ls='--', lw=1.3,
                                  label=r'$g_{\mathrm{GF}}^2(t_0)$', zorder=2)
                line.set_gid('nf4-t0')
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
            handles, labels = ax.get_legend_handles_labels()
            handles_and_labels = dict(zip(labels, handles))
            if handles_and_labels:
                ax.legend(handles_and_labels.values(), handles_and_labels.keys(),
                          frameon=False, fontsize=12, ncol=2, loc='lower right')
    # Replace older annotations, retaining g2 labels and blinding.
    if getattr(fig, '_suptitle', None) is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    for owner in (fig, *fig.axes):
        for text in list(owner.texts):
            value = text.get_text()
            if (text.get_gid() in ('nf4-preliminary', 'nf4-details')
                    or 'Preliminary' in value
                    or ('hybridBMA' in value and ('TLN' in value or 't/a' in value))
                    or (owner is fig and 'blind' not in value.lower()
                        and (text.get_position()[1] < .08 or text.get_position()[1] > .94))):
                text.remove()
    text = fig.text(.50, .51, 'Preliminary', ha='center', va='center', rotation=28,
                    fontsize=45 if len(fig.axes) < 4 else 58, color='gray', alpha=.16, zorder=100)
    text.set_gid('nf4-preliminary')
    caption = details
    if window is not None:
        caption += rf'; $t/a^2\in[{window[0]:g},{window[1]:g}]$'
    if mode is not None:
        caption += '; ' + str(mode).replace('_', ' ')
    caption = '\n'.join(textwrap.fill(line, width=54) for line in caption.splitlines())
    anchor = next((ax for ax in fig.axes if ax.get_legend() is not None), fig.axes[0])
    legend = anchor.get_legend()
    if legend is not None:
        legend.set_loc('lower right')
        fig.canvas.draw()
        legend_top = legend.get_window_extent(fig.canvas.get_renderer()).transformed(
            anchor.transAxes.inverted()).y1
    else:
        legend_top = .03
    text = anchor.text(.98, legend_top+.025, caption, transform=anchor.transAxes,
                       ha='right', va='bottom', fontsize=8.5, color='0.35',
                       alpha=.9, zorder=101)
    text.set_gid('nf4-details')
    apply_limits(fig, limits, figure_name=figure_name)
    return fig


def _save(fig, directory, stem, bf, *, details, window=None, mode=None, limits=None, show=True):
    import matplotlib.pyplot as plt
    writer = _FIGURE_WRITER.get()
    if writer is not None:
        apply_limits(fig, limits, figure_name=stem)
        return writer(fig, stem, window=window, mode=mode)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    decorate(fig, bf.perturbative_beta_function, details=details, window=window,
             mode=mode, limits=limits, figure_name=stem)
    for ext in ('pdf', 'png'):
        fig.savefig(directory / f'{stem}.{ext}', bbox_inches='tight', dpi=180)
    if show:
        plt.show()
    plt.close(fig)


def _quality_figure(table, directory, stem, bf, *, coordinate, details, window=None,
                    mode=None, limits=None, show=True):
    import matplotlib.pyplot as plt
    generalized = table.loss_over_expected.notna().any()
    columns = [('nominal_reduced_chi2', r'Nominal $\chi^2/\mathrm{dof}$'),
               ('loss_over_expected', 'Loss / expected loss (Bruno--Sommer)'),
               ('q_percent', 'Generalized Q (%)' if generalized else 'Nominal Q (%)')]
    if 'n_times' in table:
        columns.append(('n_times', 'Included flow times'))
    fig, axes = plt.subplots(1, len(columns), figsize=(5*len(columns), 4.6), squeeze=False)
    for ax, (column, ylabel) in zip(axes.ravel(), columns):
        if column == 'loss_over_expected' and not generalized:
            ax.text(.5, .5, 'No generalized statistic stored\nfor this interpolation fit',
                    ha='center', va='center', transform=ax.transAxes, fontsize=10)
        else:
            for op, values in table.groupby('operator', sort=False):
                values = values.sort_values(coordinate)
                shown = values[column].copy()
                if column == 'q_percent' and 'q_upper_limit_percent' in values:
                    shown = shown.mask(np.isfinite(values.q_upper_limit_percent))
                ax.plot(values[coordinate], shown, '-', color=OP_COLORS[op],
                        marker='o' if len(values) < 30 else None, ms=3, label=OP_LABELS[op])
                if column == 'q_percent' and 'q_upper_limit_percent' in values:
                    upper = values[np.isfinite(values.q_upper_limit_percent)]
                    if len(upper):
                        ax.errorbar(upper[coordinate], upper.q_upper_limit_percent,
                                    yerr=.25*upper.q_upper_limit_percent, uplims=True,
                                    fmt='v', color=OP_COLORS[op], ms=4)
        if column in ('nominal_reduced_chi2', 'loss_over_expected'):
            ax.axhline(1., color='0.5', ls='--', lw=1)
        if column == 'q_percent':
            ax.axhline(5., color='0.5', ls='--', lw=1)
            ax.set_ylim(-2, 102)
        ax.set(xlabel=r'$t/a^2$' if coordinate == 'time' else r'$g_{\mathrm{GF}}^2$', ylabel=ylabel)
    axes.ravel()[0].legend(frameon=False, fontsize=10)
    _save(fig, directory, stem, bf, details=details, window=window, mode=mode,
          limits=limits, show=show)


def single_interpolation_outputs(bf, root, *, flow, operators, windows, details,
                                 fit13_result=None, limits=None, show=True):
    """Every retained time and all three operators on each window's SAME axes."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    if bf.nf != 4:
        raise ValueError('Nf=4 notebook plotting requires Nf=4')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    quality, coefficients, residuals = [], [], []
    records = {} if fit13_result is None else {r['key']: r for r in fit13_result.records}
    for op in operators:
        for time in sorted(bf.ntrp_fits[flow][op], key=float):
            if not any(lo <= float(time) <= hi for lo, hi in windows):
                continue
            q = bf.ntrp_qof[flow][op][time]
            record = records.get((flow, op, round(float(time), 10)))
            nominal = q['chi2']/q['dof'] if q.get('dof', 0) else np.nan
            expected = q.get('expected_loss', np.nan)
            calibrated = q.get('loss_over_expected', np.nan)
            mc_upper = np.nan
            if record is not None:
                qq = record['quality']
                if qq.q_samples and qq.q_exceedances == 0:
                    mc_upper = -100*np.expm1(np.log(.05)/qq.q_samples)
            quality.append(dict(flow=flow, operator=op, time=float(time), chi2=q['chi2'],
                                dof=q['dof'], nominal_reduced_chi2=nominal, expected_loss=expected,
                                loss_over_expected=calibrated, q_percent=100*q['p-value'],
                                q_upper_limit_percent=mc_upper,
                                q_description=q.get('q_description', 'Nominal lsqfit Q')))
            for name, values in bf.ntrp_fits[flow][op][time].items():
                if name == 'x' or name.startswith('_'):
                    continue
                for j, value in enumerate(np.atleast_1d(values)):
                    coefficients.append(dict(flow=flow, operator=op, time=float(time),
                        coefficient=name if len(np.atleast_1d(values)) == 1 else f'{name}[{j}]',
                        mean=float(gv.mean(value)), sdev=float(marginal_sd(value)), fixed=False))
            if fit13_result is not None:
                for k, value in enumerate(fit13_result.model.fixed_coefficients(fit13_result.theory)):
                    coefficients.append(dict(flow=flow, operator=op, time=float(time),
                                             coefficient=f'b{k}', mean=value, sdev=0., fixed=True))
    quality, coefficients = pd.DataFrame(quality), pd.DataFrame(coefficients)
    if quality.empty:
        raise ValueError('No completed single-fit interpolations in the selected windows')
    prefix = 'fit13' if fit13_result is not None else 'single'
    quality.to_csv(root/f'{prefix}_interpolation_quality.csv', index=False)
    coefficients.to_csv(root/f'{prefix}_interpolation_coefficients.csv', index=False)
    (root/f'{prefix}_interpolation_coefficients.txt').write_text(coefficients.to_string(index=False)+'\n')
    (root/f'{prefix}_interpolation_quality.txt').write_text(quality.to_string(index=False)+'\n')
    for window in windows:
        directory = root / f't_{window[0]:g}_{window[1]:g}'.replace('.', 'p')
        selected = quality[quality.time.between(*window)]
        _quality_figure(selected, directory, f'{prefix}_interpolation_quality', bf,
                        coordinate='time', details=details, window=window, limits=limits, show=show)
        curves = {op: [] for op in operators}
        observations = {op: [] for op in operators}
        for op in operators:
            for time in sorted(bf.ntrp_fits[flow][op], key=float):
                if not window[0] <= float(time) <= window[1]:
                    continue
                grid, values, data = bf.interpolation_curve(flow, op, time, points=120)
                grid, values = np.asarray(grid, float), np.asarray(values, object)
                curves[op].append((grid, values))
                x, y = np.asarray(data.x, object), np.asarray(data.y, object)
                observations[op].append((x, y))
                fit_mean = gv.mean(bf.interpolation.model.evaluate(gv.mean(x), bf.ntrp_fits[flow][op][time]))
                for xx, yy, ff in zip(x, y, fit_mean):
                    residuals.append(dict(flow=flow, operator=op, time=float(time), g2_mean=gv.mean(xx),
                        beta_mean=gv.mean(yy), beta_sdev=marginal_sd(yy),
                        display_residual_sigma_beta=(ff-gv.mean(yy))/marginal_sd(yy)))
        for ratio in (False, True):
            fig, ax = plt.subplots(figsize=(10, 7))
            for op in operators:
                segments, bands = [], []
                for x, y in curves[op]:
                    y = y/x**2 if ratio else y
                    mean, sd = gv.mean(y), marginal_sd(y)
                    segments.append(np.column_stack((x, mean)))
                    bands.append(np.column_stack((np.r_[x, x[::-1]], np.r_[mean-sd, (mean+sd)[::-1]])))
                ax.add_collection(PolyCollection(bands, facecolors=OP_COLORS[op], alpha=.025, edgecolors='none'))
                ax.add_collection(LineCollection(segments, colors=OP_COLORS[op], alpha=.42, linewidths=.8))
                x = np.concatenate([v[0] for v in observations[op]])
                y = np.concatenate([v[1]/v[0]**2 if ratio else v[1] for v in observations[op]])
                ax.errorbar(gv.mean(x), gv.mean(y), xerr=marginal_sd(x), yerr=marginal_sd(y),
                            fmt='o', ms=2.4, lw=.5, alpha=.26, color=OP_COLORS[op])
            ax.autoscale_view()
            ax.set(xlabel=r'$g_{\mathrm{GF}}^2$', ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
            for op in operators:
                ax.plot([], [], color=OP_COLORS[op], label=OP_LABELS[op])
            n_times = sorted(set(selected.time))
            ax.text(.025, .025, f'All {len(n_times)} selected flow times; operator colors fixed',
                    transform=ax.transAxes, fontsize=9, color='0.35')
            stem = f'{prefix}_interpolation_beta_over_g4_with_data' if ratio else f'{prefix}_interpolation_beta_with_data'
            _save(fig, directory, stem, bf, details=details, window=window, limits=limits, show=show)
        table = pd.DataFrame(residuals)
        table = table[table.time.between(*window)]
        fig, ax = plt.subplots(figsize=(10, 6))
        for op in operators:
            data = table[table.operator == op]
            ax.scatter(data.g2_mean, data.display_residual_sigma_beta, s=8,
                       color=OP_COLORS[op], alpha=.32, label=OP_LABELS[op], rasterized=True)
        ax.axhline(0, color='0.35', lw=1)
        ax.set(xlabel=r'$g_{\mathrm{GF}}^2$', ylabel=r'Residual $(\mathrm{fit}-\mathrm{data})/\sigma_\beta$')
        ax.legend(frameon=False)
        _save(fig, directory, f'{prefix}_interpolation_residuals', bf,
              details=details+'; display residuals (not independent pulls)', window=window, limits=limits, show=show)
    residuals = pd.DataFrame(residuals).drop_duplicates()
    residuals.to_csv(root/f'{prefix}_interpolation_display_data.csv', index=False)
    return quality, coefficients, residuals


def native_continuum_snapshot(bf, flow, operators):
    """Keep references to stored points/parameters BEFORE the next window replaces them."""
    panels, rows = {}, []
    for op in operators:
        x = np.asarray(bf.g2s[flow][op], float)
        parameters = bf.cnt_fits[flow][op]
        inputs = bf.continuum.inputs[flow][op]
        point_data, point_times, point_x = [], [], []
        for i, g2 in enumerate(x):
            key = min(inputs, key=lambda value: abs(float(value)-g2))
            if not np.isclose(float(key), g2, atol=1e-10, rtol=0):
                raise ValueError('Stored continuum input coupling mismatch')
            datum = inputs[key]
            point_data.append(np.asarray(datum.y, object))
            point_times.append(tuple(float(t) for t in datum.labels))
            point_x.append(np.asarray(datum.x, float))
            q = bf.continuum.quality[flow][op][i]
            reduced = q.get('generalized_reduced_chi2', np.nan)
            q_value = q.get('generalized_p_value', np.nan)
            rows.append(dict(flow=flow, operator=op, g2=g2, nominal_reduced_chi2=q['chi2']/q['dof'] if q['dof'] else np.nan,
                loss_over_expected=reduced, q_percent=100*q_value if q_value is not None else np.nan,
                nominal_q_percent=100*q['p-value'], n_times=len(datum.y),
                expected_loss=q.get('generalized_expectation', np.nan),
                effective_dof=q.get('generalized_effective_dof', np.nan)))
        panels[op] = SimpleNamespace(g2=x, parameters=parameters, point_data=point_data,
            point_times=point_times, point_x=point_x, evaluate=bf.continuum.model.evaluate)
    return panels, rows


def _panel_points(panel, i):
    data = panel.point_data[i]
    x = panel.point_x[i] if hasattr(panel, 'point_x') else 1/np.asarray(panel.point_times[i])
    return np.asarray(x, float), np.asarray(data, object)


def _panel_prediction(panel, i, z):
    p = panel.parameters[i]
    if hasattr(panel, 'evaluate'):
        return np.asarray(panel.evaluate(z, p), object)
    return p[0]+sum(p[j+1]*(4*z)**power for j, power in enumerate(panel.time_powers))


def continuum_outputs(results, root, bf, *, details, limits=None,
                      target_g2=(1., 1.5, 3., 5., 8., 10., 12., 15.8), show=True, prefix='single'):
    """Read stored curve, per-point fit inputs, parameters and generalized quality."""
    import matplotlib.pyplot as plt
    root = Path(root)
    for (window, mode), result in results.items():
        directory = root/f't_{window[0]:g}_{window[1]:g}'.replace('.', 'p')/mode
        rows = pd.DataFrame(result.quality_rows)
        if 'nominal_reduced_chi2' not in rows:
            rows['nominal_reduced_chi2'] = rows['loss']/rows['n_times'].sub(len(next(iter(result.panels.values())).time_powers)+1)
        if 'q_upper_limit_percent' not in rows:
            rows['q_upper_limit_percent'] = np.nan
        directory.mkdir(parents=True, exist_ok=True)
        rows.to_csv(directory/f'{prefix}_continuum_quality.csv', index=False)
        if hasattr(result, 'support_rows'):
            pd.DataFrame(result.support_rows).to_csv(directory/f'{prefix}_continuum_support.csv', index=False)
        _quality_figure(rows, directory, f'{prefix}_continuum_bruno_sommer_quality', bf,
                        coordinate='g2', details=details, window=window, mode=mode, limits=limits, show=show)
        for ratio in (False, True):
            fig, ax = plt.subplots(figsize=(9, 6.5))
            for op, average in result.averages.items():
                x = result.model_variance_by_choice[op]['g2']
                y = average.prediction/x**2 if ratio else average.prediction
                ax.plot(x, gv.mean(y), color=OP_COLORS[op], label=OP_LABELS[op])
                ax.fill_between(x, gv.mean(y)-marginal_sd(y), gv.mean(y)+marginal_sd(y), color=OP_COLORS[op], alpha=.16)
            ax.set(xlabel=r'$g_{\mathrm{GF}}^2$', ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
            _save(fig, directory, f'{prefix}_continuum_beta_over_g4_vs_g2' if ratio else f'{prefix}_continuum_beta_vs_g2',
                  bf, details=details, window=window, mode=mode, limits=limits, show=show)
            # Select nearest supported couplings from the ACTUAL fitted grids.
            union = sorted(set(float(x) for panel in result.panels.values() for x in panel.g2))
            targets = sorted({min(union, key=lambda x: abs(x-target)) for target in target_g2 if union and union[0] <= target <= union[-1]})
            ncols = min(4, max(1, len(targets)))
            fig, axes = plt.subplots(max(1, int(np.ceil(len(targets)/ncols))), ncols,
                                     figsize=(4.5*ncols, 4.5*max(1, int(np.ceil(len(targets)/ncols)))), squeeze=False)
            for ax, target in zip(axes.ravel(), targets):
                counts = []
                for op, panel in result.panels.items():
                    index = np.flatnonzero(np.isclose(panel.g2, target, atol=1e-9, rtol=0))
                    if not len(index):
                        continue
                    i = index.item()
                    z, data = _panel_points(panel, i)
                    grid = np.linspace(0., max(z)*1.05, 160)
                    prediction = _panel_prediction(panel, i, grid)
                    divisor = target**2 if ratio else 1.
                    ax.errorbar(z, gv.mean(data)/divisor, yerr=marginal_sd(data)/divisor,
                                fmt='o', ms=3.5, capsize=2, color=OP_COLORS[op], label=OP_LABELS[op])
                    ax.plot(grid, gv.mean(prediction)/divisor, color=OP_COLORS[op])
                    ax.fill_between(grid, (gv.mean(prediction)-marginal_sd(prediction))/divisor,
                                    (gv.mean(prediction)+marginal_sd(prediction))/divisor, color=OP_COLORS[op], alpha=.14)
                    counts.append(len(z))
                ax.text(.035, .95, rf'$g^2_{{\mathrm{{GF}}}}={target:g}$', transform=ax.transAxes, va='top', fontsize=12)
                ax.set(xlabel=r'$a^2/t$', ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
            for ax in axes.ravel()[len(targets):]:
                fig.delaxes(ax)
            if targets:
                axes.ravel()[0].legend(frameon=False, fontsize=10)
            _save(fig, directory, f'{prefix}_continuum_a2_over_t_beta_over_g4' if ratio else f'{prefix}_continuum_a2_over_t_beta',
                  bf, details=details+'; filled points enter the fit', window=window, mode=mode, limits=limits, show=show)
        # Data AND parameter correlations at one supported fixed coupling.
        fig, axes = plt.subplots(2, len(result.panels), figsize=(5*len(result.panels), 8), squeeze=False)
        for col, (op, panel) in enumerate(result.panels.items()):
            i = int(np.argmin(abs(panel.g2-5.)))
            z, data = _panel_points(panel, i)
            p = panel.parameters[i]
            if hasattr(p, 'keys'):
                values = np.array([v for sequence in p.values() for v in np.atleast_1d(sequence)], object)
                names = [name for name, sequence in p.items() for _ in np.atleast_1d(sequence)]
            else:
                values = np.asarray(p, object)
                names = ['beta(0)']+[f'cutoff {j}' for j in range(1,len(values))]
            for ax, values, title in ((axes[0,col], data, 'Flow-time input correlation'),
                                      (axes[1,col], values, 'Fitted-parameter correlation')):
                correlation = gv.evalcorr(values)
                image = ax.imshow(correlation, vmin=-1, vmax=1, cmap='coolwarm', origin='lower', aspect='auto')
                ax.set_title(f'{OP_LABELS[op]}: {title}\n'+rf'$g^2={panel.g2[i]:g}$', fontsize=11, color=OP_COLORS[op])
                if ax is axes[1,col]:
                    ax.set_xticks(range(len(names)), names, rotation=30)
                    ax.set_yticks(range(len(names)), names)
                fig.colorbar(image, ax=ax, fraction=.046)
        _save(fig, directory, f'{prefix}_continuum_correlation_diagnostic', bf,
              details=details+'; correlations of stored fit inputs and propagated parameters',
              window=window, mode=mode, show=show)


def plot_joint_continuum_curves(ax, result, *, ratio):
    """Draw the same stored continuum predictions in either figure layout."""
    from .plot_moments import joint_moments
    for curve in result.curves:
        x = np.linspace(*curve.domain, 250)
        if ratio:
            x = x[x > 0]
        if hasattr(curve, 'moments'):
            mean, sd = joint_moments(curve,x)
        else:
            value = curve.evaluate(x)
            mean, sd = gv.mean(value), marginal_sd(value)
        if ratio:
            mean, sd = mean/x**2, sd/x**2
        color = OP_COLORS.get(curve.observable, '0.25')
        ax.plot(x, mean, color=color, label=OP_LABELS.get(curve.observable, 'Common continuum'))
        ax.fill_between(x, mean-sd, mean+sd, color=color, alpha=.16)


def joint_continuum_outputs(result, root, bf, *, details, limits=None, show=True):
    """Correct operator colors and reference curves for the existing joint surface."""
    import matplotlib.pyplot as plt
    for ratio in (False, True):
        fig, ax = plt.subplots(figsize=(9, 6.5))
        plot_joint_continuum_curves(ax, result, ratio=ratio)
        ax.set(xlabel=r'$g_{\mathrm{GF}}^2$', ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
        _save(fig, root, 'compactified_continuum_beta_over_g4' if ratio else 'compactified_continuum_beta',
              bf, details=details, limits=limits, show=show)
    (Path(root)/'compactified_joint_report.txt').write_text(result.report()+'\n')


def compactified_uv_continuation_outputs(functions, root, bf, *, details,
                                        limits=None, show=True):
    """Display the exact UV-eligible beta/g^4 curves passed to Lambda integration."""
    import matplotlib.pyplot as plt
    from .plot_moments import continuum_moments,workspace
    state=workspace(functions)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    starts = []
    for curve in functions.curves:
        if not curve.ultraviolet:
            continue
        op = curve.key[2]
        lo, hi = curve.measured_domain
        starts.append(lo)
        color = OP_COLORS.get(op, '0.25')
        for grid, style, label in (
                (np.linspace(0., lo, 160), '--', None),
                (np.linspace(lo, hi, 250), '-', OP_LABELS.get(op, op))):
            mean,sdev=continuum_moments(functions,curve,grid,state=state)
            ax.plot(grid, mean, color=color, ls=style, lw=1.6, label=label)
            ax.fill_between(grid, mean-sdev, mean+sdev, color=color, alpha=.12)
    if not starts:
        plt.close(fig)
        raise ValueError('No UV-eligible continuum beta curve is available')
    ax.plot([], [], color='0.3', ls='--', label=r'Continuation to $g_{\mathrm{GF}}^2=0$')
    ax.set(xlabel=r'$g_{\mathrm{GF}}^2$',
           ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$')
    details += '; dashed: continuation below measured support; at least two fixed UV loops'
    _save(fig, root, 'compactified_uv_continuation_beta_over_g4', bf,
          details=details, limits=limits, show=show)


def _iv_beta_at_target(samples, target):
    """Locally interpolate bracketing IV data at one time, retaining x and y covariance."""
    ordered = {}
    for coupling, beta in samples:
        ordered.setdefault(float(gv.mean(coupling)), (coupling, beta))
    grid = sorted(ordered)
    if len(grid) < 2 or not grid[0] <= target <= grid[-1]:
        return None
    right = min(max(1, np.searchsorted(grid, target)), len(grid)-1)
    g0, b0 = ordered[grid[right-1]]
    g1, b1 = ordered[grid[right]]
    return b0 + (b1-b0)*(target-g0)/(g1-g0)


def joint_cutoff_outputs(result, root, bf, *, details, target_g2, limits=None, show=True, show_data=False):
    """Plot joint finite-time surface and its continuum limit at fixed coupling.

    With show_data, markers use bracketing infinite-volume inputs at each time.
    Otherwise markers are fitted predictions at those times. BMA predictions
    require every member's time support.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    root = Path(root)
    coverage = []
    for window in result.configuration.model.windows:
        selected = tuple(t for t in result.configuration.flow_times if window[0] <= t <= window[1])
        for ratio in (False, True):
            targets = tuple(float(x) for x in target_g2)
            columns = min(4, max(1, len(targets)))
            rows = max(1, int(np.ceil(len(targets)/columns)))
            fig, axes = plt.subplots(rows, columns, figsize=(4.5*columns, 4.3*rows), squeeze=False)
            for ax, x in zip(axes.ravel(), targets):
                plotted = False
                for curve in result.curves:
                    members = getattr(curve, 'members', ())
                    if not curve.domain[0] <= x <= curve.domain[1] or any(
                            not member.domain[0] <= x <= member.domain[1] for member in members):
                        continue
                    operators = curve.observables if curve.observable == 'common' else (curve.observable,)
                    for op in operators:
                        channels = [channel for trajectory in result.source.trajectories
                                    if float(trajectory.key.identity[0]) in curve.bare_couplings
                                    for channel in trajectory.channels
                                    if channel.flow == curve.flow and channel.observable == op]
                        if not channels:
                            continue
                        coupling_at_time = [{round(float(t), 10): v
                                             for t, v in zip(channel.flow_times, channel.coupling)}
                                            for channel in channels]
                        beta_at_time = [{round(float(t), 10): v for t, v in zip(channel.beta_flow_times, channel.beta)}
                                        for channel in channels]
                        valid_times = tuple(t for t in selected
                            if (not members or all(member.window[0] <= t <= member.window[1] for member in members))
                            and all(round(float(t), 10) in values and
                                    round(float(t), 10) in beta_values
                                    for values, beta_values in zip(coupling_at_time, beta_at_time))
                            and min(gv.mean(values[round(float(t), 10)]) for values in coupling_at_time) <= x <=
                                max(gv.mean(values[round(float(t), 10)]) for values in coupling_at_time))
                        if not valid_times:
                            continue
                        z = np.asarray([1/t for t in valid_times], float)
                        # One member has a defined continuation to zero. Multiple
                        # windows define their finite-time average only in common support.
                        grid = (np.linspace(0., max(z), 45) if len(members) <= 1
                                else np.linspace(min(z), max(z), 45))
                        def moments(zz):
                            if hasattr(curve, 'moments'):
                                from .plot_moments import joint_moments
                                mean,sd=joint_moments(curve,np.asarray(x),inverse_time=float(zz),observable=op)
                                return float(np.asarray(mean)), float(np.asarray(sd))
                            value = curve.evaluate(x, inverse_time=float(zz), observable=op)
                            return float(gv.mean(value)), float(marginal_sd(value))
                        if len(members) == 1:
                            line_values = members[0].prediction(np.full(grid.size, x), grid, op, display=True)
                            line = np.column_stack((gv.mean(line_values), marginal_sd(line_values)))
                            if not show_data:
                                point_values = members[0].prediction(np.full(z.size, x), z, op, display=True)
                                points = np.column_stack((gv.mean(point_values), marginal_sd(point_values)))
                        else:
                            line = np.asarray([moments(zz) for zz in grid])
                            if not show_data:
                                points = np.asarray([moments(zz) for zz in z])
                        scale = x*x if ratio else 1.
                        mean, sd = line[:, 0]/scale, line[:, 1]/scale
                        color = OP_COLORS.get(op, '0.25')
                        ax.plot(grid, mean, color=color, label=OP_LABELS.get(op, op))
                        ax.fill_between(grid, mean-sd, mean+sd, color=color, alpha=.15)
                        data_times = 0
                        if show_data:
                            observed = []
                            for t in valid_times:
                                time = round(float(t), 10)
                                value = _iv_beta_at_target(((g[time], b[time])
                                                           for g, b in zip(coupling_at_time, beta_at_time)), x)
                                if value is not None:
                                    observed.append((1/t, value/scale))
                            if observed:
                                positions, data = zip(*observed)
                                data_times = len(data)
                                ax.errorbar(np.asarray(positions, float), gv.mean(data), yerr=marginal_sd(data),
                                            fmt='o', mfc='white', ms=3.2, capsize=1, color=color,
                                            ecolor=to_rgba(color, .55), elinewidth=.8, zorder=4)
                        else:
                            ax.errorbar(z, points[:, 0]/scale, yerr=points[:, 1]/scale,
                                        fmt='o', ms=3.5, capsize=2, color=color)
                        if len(members) > 1:
                            continuum_mean, continuum_sd = moments(0.)
                            ax.errorbar([0.], [continuum_mean/scale], yerr=[continuum_sd/scale],
                                        fmt='s', ms=4, capsize=2, color=color)
                        coverage.append(dict(window=window, operator=op, g2=x,
                                             selected_times=len(valid_times), quantity='beta_over_g4' if ratio else 'beta',
                                             marker_meaning=('bracketing IV inputs interpolated to fixed g2' if show_data
                                                             else 'joint fitted surface at selected times')))
                        if show_data:
                            coverage[-1]['data_times'] = data_times
                        plotted = True
                if plotted:
                    ax.text(.04, .95, rf'$g^2_{{\mathrm{{GF}}}}={x:g}$', transform=ax.transAxes,
                            va='top', fontsize=12)
                else:
                    ax.text(.5, .5, 'Outside fitted coupling or common time support',
                            ha='center', va='center', transform=ax.transAxes, fontsize=9)
                ax.set(xlabel=r'$a^2/t$', ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
            for ax in axes.ravel()[len(targets):]:
                fig.delaxes(ax)
            handles, labels = axes.ravel()[0].get_legend_handles_labels()
            if handles:
                if show_data:
                    handles.append(Line2D([], [], color='0.35', marker='o', mfc='white', ls='none'))
                    labels.append('IV data at fixed coupling')
                axes.ravel()[0].legend(handles, labels, frameon=False, fontsize=10)
            stem = 'compactified_continuum_a2_over_t_beta_over_g4' if ratio else 'compactified_continuum_a2_over_t_beta'
            directory = root/f't_{window[0]:g}_{window[1]:g}'.replace('.', 'p')
            markers = 'bracketing IV data interpolated at each flow time' if show_data else 'joint fitted surface at selected times'
            _save(fig, directory, stem, bf, details=details+'; markers: '+markers,
                  window=window, mode='joint fit', limits=limits, show=show)
    table = pd.DataFrame(coverage)
    table.to_csv(root/'compactified_continuum_a2_over_t_coverage.csv', index=False)
    return table


def compactified_cutoff_slope_outputs(result, root, bf, *, details, limits=None, show=True):
    """Plot the fitted derivative of beta with respect to a²/t.

    This reads the joint fit and its within-member parameter covariance. It is a
    model-implied cutoff slope, not an independent fixed-coupling extrapolation.
    """
    import matplotlib.pyplot as plt
    from betafn._analysis_engine.fitting.joint import CutoffPolynomial

    fig, ax = plt.subplots(figsize=(9, 6.5))
    one_loop = any(getattr(member.bound.model.artifacts, 'one_loop', None) is not None
                   for curve in result.curves for member in getattr(curve, 'members', (curve,)))
    # The exact one-loop Delta can contain z log(z); its derivative at z=0
    # need not be finite. Show a slope inside the fitted flow-time window.
    time_lo, time_hi = result.configuration.times
    reference_z = 0.5*(1/time_lo+1/time_hi) if one_loop else 0.
    for curve in result.curves:
        members = getattr(curve, 'members', (curve,))
        weights = np.asarray(getattr(curve, 'weights', (1.,)), dtype=float)
        if len(members) != len(weights) or not np.isclose(weights.sum(), 1.):
            raise ValueError('Invalid joint-member weights for cutoff-slope plot')
        lo = max(curve.domain[0], *(member.domain[0] for member in members))
        hi = min(curve.domain[1], *(member.domain[1] for member in members))
        if not lo < hi:
            continue
        x = np.linspace(lo, hi, 250)
        operators = curve.observables if curve.observable == 'common' else (curve.observable,)
        for op in operators:
            means, variances = [], []
            for member in members:
                bound = member.bound
                parameters = np.asarray(gv.gvar_factory()(
                    member.evidence.means, member.prediction_covariance), dtype=object)
                artifacts = bound.model.artifacts
                if isinstance(artifacts, CutoffPolynomial) and not artifacts.anomalous_dimension:
                    block = bound.observables.index(op) if bound.observables else 0
                    offset = bound.continuum.parameter_count + block*artifacts.parameter_count
                    slope = np.zeros(x.size, dtype=object)
                    for index, (power, time_power) in enumerate(artifacts.powers):
                        if time_power == 1:
                            slope += (artifacts.reference_time * parameters[offset+index]
                                      * (x/bound.scale)**power)
                else:
                    step = 1e-4
                    lower = reference_z-step/2 if one_loop else 0.
                    upper = reference_z+step/2 if one_loop else step
                    slope = (bound.evaluate(x, upper, parameters, op)
                             - bound.evaluate(x, lower, parameters, op))/step
                means.append(np.asarray(gv.mean(slope), dtype=float))
                variances.append(np.asarray(marginal_sd(slope), dtype=float)**2)
            mean = np.average(means, axis=0, weights=weights)
            variance = np.average(np.asarray(variances) + (np.asarray(means)-mean)**2,
                                  axis=0, weights=weights)
            color = OP_COLORS.get(op, '0.25')
            ax.plot(x, mean, color=color, label=OP_LABELS.get(op, op))
            ax.fill_between(x, mean-np.sqrt(variance), mean+np.sqrt(variance),
                            color=color, alpha=.16)
    if not ax.lines:
        plt.close(fig)
        raise ValueError('No overlapping fitted coupling domain for cutoff slopes')
    ax.axhline(0., color='0.6', lw=.9, ls=':')
    ax.set(xlabel=r'$g_{\mathrm{GF}}^2$',
           ylabel=(rf'$\partial\beta_{{\mathrm{{GF}}}}/\partial(a^2/t)\,|_{{a^2/t={reference_z:.3g}}}$'
                   if one_loop else
                   r'$\partial\beta_{\mathrm{GF}}/\partial(a^2/t)\,|_{a^2/t=0}$'))
    ax.legend(frameon=False, fontsize=11)
    _save(fig, root, 'compactified_cutoff_slope_vs_g2', bf,
          details=details+(f'; fitted cutoff slope at $a^2/t={reference_z:.3g}$' if one_loop else
                           '; slope from fitted cutoff model at $a^2/t=0$'),
          limits=limits, show=show)


def joint_interpolation_outputs(result, bf, root, *, details, windows, limits=None,
                                plot_quality=True, plot_curves=True, show=True):
    """Read finite-time JOINT slices; quality belongs to each entire member fit."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    quality_rows = []
    from .joint_fit_reporting import joint_quality_row
    for curve in result.curves:
        for j, member in enumerate(getattr(curve, 'members', (curve,))):
            q = member.evidence.quality
            diagnostics=joint_quality_row(member,observable=curve.observable,result=result,curve=curve)
            quality_rows.append(dict(operator=curve.observable, model_index=j,
                window=getattr(member, 'window', None), loss=q.statistic,
                chi2_over_nominal_dof=diagnostics['data_chi2_over_nominal_dof'],
                augmented_chi2_over_dof=diagnostics['augmented_chi2_over_dof'],
                augmented_dof=diagnostics['augmented_dof'],prior_penalty=diagnostics['prior_penalty'],
                pointwise_data_chi2=diagnostics['pointwise_data_chi2'],
                pointwise_augmented_chi2=diagnostics['pointwise_augmented_chi2'],
                diagnostic_definition=diagnostics['diagnostic_definition'],
                expected_loss=q.expected_statistic, loss_over_expected=q.normalized_statistic,
                q_percent=100*q.q_value, q_mc_error_percent=100*q.q_mc_error,
                nominal_dof=diagnostics['data_dof'],
                q_upper_limit_percent=(-100*np.expm1(np.log(.05)/q.q_samples)
                                       if q.q_samples and q.q_exceedances == 0 else np.nan)))
    table = pd.DataFrame(quality_rows)
    table.to_csv(root/'compactified_joint_quality.csv', index=False)
    if plot_quality:
        fig, axes = plt.subplots(1, 4, figsize=(19, 5))
        for j, row in enumerate(table.itertuples()):
            color = OP_COLORS.get(row.operator, '0.3')
            axes[0].plot(j, row.loss_over_expected, 'o', color=color)
            axes[2].plot(j, row.chi2_over_nominal_dof, 'o', color=color)
            axes[3].plot(j, row.augmented_chi2_over_dof, 'o', color=color)
            if np.isfinite(row.q_upper_limit_percent):
                axes[1].errorbar(j, row.q_upper_limit_percent, yerr=.25*row.q_upper_limit_percent,
                                 uplims=True, fmt='v', color=color)
            else:
                axes[1].errorbar(j, row.q_percent, yerr=row.q_mc_error_percent, fmt='o', color=color)
        labels = [f'{OP_LABELS.get(r.operator, r.operator)} / {r.model_index}' for r in table.itertuples()]
        for ax in axes:
            ax.set_xticks(range(len(labels)), labels, rotation=25, ha='right', fontsize=9)
        axes[0].axhline(1, ls='--', color='0.5')
        axes[0].set_ylabel('Loss / expected loss (Bruno--Sommer)')
        axes[1].set_ylabel(r'Joint-fit Q ($\%$)')
        axes[2].set_ylabel(r'Pointwise data $\chi^2/(N_{\rm data}-N_{\rm par})$')
        axes[3].set_ylabel(r'Pointwise augmented $\chi^2/\nu_{\rm aug}$')
        _save(fig, root, 'compactified_joint_bruno_sommer_quality', bf, details=details, limits=limits, show=show)
    coverage = []
    for window in windows if plot_curves else ():
        times = [float(t) for t in result.configuration.flow_times if window[0] <= t <= window[1]]
        for ratio in (False, True):
            fig, ax = plt.subplots(figsize=(10, 7))
            for curve in result.curves:
                operators = curve.observables if curve.observable == 'common' else (curve.observable,)
                for op in operators:
                    segments, data_x, data_y = [], [], []
                    for t in times:
                        x, y = [], []
                        for coupling in bf.iv_fits:
                            if float(coupling.replace('p', '.')) not in curve.bare_couplings:
                                continue
                            gm = {round(float(k), 10): v for k, v in bf.iv_fits[coupling]['g2'][curve.flow][op].items()}
                            bm = {round(float(k), 10): v for k, v in bf.iv_fits[coupling]['beta'][curve.flow][op].items()}
                            key = round(t, 10)
                            if key not in gm or key not in bm:
                                raise ValueError('Missing measured time in joint interpolation display')
                            x.append(bf.infinite_volume.model.evaluate(0., gm[key]))
                            y.append(bf.infinite_volume.model.evaluate(0., bm[key]))
                        x, y = np.asarray(x, object), np.asarray(y, object)
                        lo, hi = max(min(gv.mean(x)), curve.domain[0]), min(max(gv.mean(x)), curve.domain[1])
                        grid = np.linspace(lo, hi, 120)
                        members = getattr(curve, 'members', ())
                        common_time = not members or all(m.window[0] <= t <= m.window[1] for m in members)
                        if common_time and hasattr(curve, 'moments'):
                            from .plot_moments import joint_moments
                            mean,sd=joint_moments(curve,grid,inverse_time=1/t,observable=op)
                            segments.append(np.column_stack((grid, mean/grid**2 if ratio else mean)))
                            kind = 'complete model average'
                        elif members:
                            # Do not redefine a window average outside its common time support.
                            # Show each valid member slice instead, explicitly recorded below.
                            for member in members:
                                if member.window[0] <= t <= member.window[1]:
                                    member_grid = grid[(grid >= member.domain[0]) & (grid <= member.domain[1])]
                                    prediction = member.prediction(member_grid, 1/t, op, display=True)
                                    mean = gv.mean(prediction)
                                    segments.append(np.column_stack((member_grid, mean/member_grid**2 if ratio else mean)))
                            kind = 'individual members (outside common average time support)'
                        else:
                            prediction = curve.evaluate(grid, inverse_time=1/t, observable=op)
                            mean, sd = gv.mean(prediction), marginal_sd(prediction)
                            segments.append(np.column_stack((grid, mean/grid**2 if ratio else mean)))
                            kind = 'single joint model'
                        if not ratio:
                            coverage.append(dict(window=window, operator=op, time=t, display=kind))
                        data_x.extend(gv.mean(x))
                        data_y.extend(y/x**2 if ratio else y)
                    ax.add_collection(LineCollection(segments, colors=OP_COLORS[op], alpha=.45, linewidths=.8))
                    ax.errorbar(data_x, gv.mean(data_y), yerr=marginal_sd(data_y), fmt='o', ms=2.5,
                                lw=.5, alpha=.3, color=OP_COLORS[op])
                    ax.plot([], [], color=OP_COLORS[op], label=OP_LABELS[op])
            ax.autoscale_view()
            from .compactified_diagnostics import member_diagnostics
            coefficient_text=[]
            for curve in result.curves:
                for index, member in enumerate(getattr(curve, 'members', (curve,))):
                    values,names,_,_=member_diagnostics(member,curve.observable)
                    coefficient_text.append(f'{curve.observable}, model {index}')
                    coefficient_text.extend(f'{name} = {value}' for name,value in zip(names,values))
                    fixed=member.bound.model.continuum.fixed_coefficients(member.bound.theory)
                    coefficient_text.extend(f'q_{i} = {value:.7g} (fixed)' for i,value in enumerate(fixed))
            fig.set_size_inches(14, max(7, .14*len(coefficient_text)))
            fig.subplots_adjust(right=.67)
            fig.text(.69,.97,'\n'.join(coefficient_text),ha='left',va='top',fontsize=8)
            ax.set(xlabel=r'$g_{\mathrm{GF}}^2$', ylabel=r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
            if any(row['display'].startswith('individual members') for row in coverage):
                ax.text(.025, .025, 'Outside common BMA time support: individual member slices',
                        transform=ax.transAxes, fontsize=9, color='0.35')
            directory = root/f't_{window[0]:g}_{window[1]:g}'.replace('.', 'p')
            _save(fig, directory, 'compactified_interpolation_beta_over_g4_with_data' if ratio else 'compactified_interpolation_beta_with_data',
                  bf, details=details+'; all selected finite-time slices', window=window,
                  limits=limits, show=show)
    if plot_curves:
        pd.DataFrame(coverage).to_csv(root/'compactified_interpolation_display_coverage.csv', index=False)
    return table
