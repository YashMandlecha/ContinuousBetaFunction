#!/usr/bin/env python
"""Tabulate and plot the completed variation runs of a study.

    ~/jupyter-env/bin/python src/betafn/analysis_scripts/collect_study.py [--normalization tln]

Reads only files each full run wrote itself (no refitting, no re-propagation):
  output/strong_coupling/final_statistical_summary.json   blinded alpha_s(M_Z), Lambda^(4), sqrt(8t0)Lambda
  output/strong_coupling/joint-inputs-blinded.json        sqrt(8 t0) [fm] and its SD
  output/joint_birge.json                                 first-pass joint-fit loss/E[loss], Birge factors
  output/compactified_joint_quality.csv                   final joint-fit loss/E[loss], Q
Writes results/<normalization>/comparison.csv, comparison.md and
comparison_<group>.png/.pdf. All values are BLINDED (the same production blinds
in every run), so differences between runs are meaningful; absolute values are not.

Shifts are quoted in units of the baseline's total propagated SD. The runs use the
same data, so they are strongly correlated and that ratio is only a guide; it is
not the significance of a difference.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import studies  # noqa: E402
from run_study import study_root, run_paths  # noqa: E402

OPERATOR_COLOURS = {'c': '#257de0', 'p': '#f47230', 's': '#00b894'}  # validated default slots 1-3
POINT = '#257de0'


def _category_sd(item):
    variance = {}
    for row in item.get('sources', []):
        variance[row['category']] = variance.get(row['category'], 0.0) + row['variance']
    return {k: v ** 0.5 for k, v in variance.items()}


def read_run(root, label):
    paths = run_paths(root, label)
    out = paths['output']
    marker = out / 'CONFIGURABLE_RUN_COMPLETE.json'
    status = json.loads(paths['status'].read_text()) if paths['status'].is_file() else {}
    row = dict(label=label, state=status.get('state', 'not run'),
               minutes=round(status.get('elapsed_seconds', float('nan')) / 60, 1))
    if not marker.is_file() or row['state'] != 'complete':
        return row
    summary = json.loads((out / 'strong_coupling/final_statistical_summary.json').read_text())
    if not summary.get('blinded'):
        raise RuntimeError(f'{label}: summary is not marked blinded; refusing to tabulate it')
    for key, name in (('alpha5_mz', 'alpha'), ('lambda4_msbar_gev', 'lambda4_gev')):
        item = summary[key]
        row[f'{name}_mean'] = item['mean']
        row[f'{name}_stat_sd'] = item['statistical_sd']
        row[f'{name}_total_sd'] = item['propagated_sd']
        for category, sd in _category_sd(item).items():
            row[f'{name}_{category}_sd'] = sd
    for item in summary['dimensionless_lambda']:
        tag = f"r0lambda_{item['operator']}_{item['scheme']}"
        row[f'{tag}_mean'] = item['mean']
        row[f'{tag}_stat_sd'] = item['statistical_sd']
        row[f'{tag}_total_sd'] = item['mean'] * item['propagated_relative_percent'] / 100
    inputs = json.loads((out / 'strong_coupling/joint-inputs-blinded.json').read_text())
    names = inputs['names']
    i = names.index('smearing_radius_fm')
    row['sqrt8t0_fm_mean'] = inputs['mean'][i]
    row['sqrt8t0_fm_sd'] = inputs['covariance'][i][i] ** 0.5
    j = names.index('blinded_radius_lambda_msbar')
    row['alpha_input_r0lambda_mean'] = inputs['mean'][j]
    row['alpha_input_r0lambda_sd'] = inputs['covariance'][j][j] ** 0.5
    birge = json.loads((out / 'joint_birge.json').read_text())
    for entry in birge['first_pass']:
        row[f"first_pass_loss_ratio_{entry['observable']}"] = entry['loss_over_expected']
        row[f"birge_{entry['observable']}"] = entry['scale_factor']
    with (out / 'compactified_joint_quality.csv').open() as handle:
        for entry in csv.DictReader(handle):
            row[f"final_loss_ratio_{entry['operator']}"] = float(entry['loss_over_expected'])
            row[f"final_q_percent_{entry['operator']}"] = float(entry['q_percent'])
    row['pipeline_sha256'] = json.loads(marker.read_text()).get('notebook_sha256')
    records = sorted((paths['base'] / 'run_records').glob('*/run.json'))
    if records:
        row['_implementation'] = json.loads(records[-1].read_text()).get('implementation_sha256', {})
    return row


def fmt(mean, sd, digits=5):
    return f'{mean:.{digits}f} ± {sd:.{digits}f}'


def write_markdown(path, rows, normalization):
    base = next((r for r in rows if r['label'] == 'baseline' and 'alpha_mean' in r), None)
    lines = [f'# Variation study ({normalization}); all values BLINDED', '',
             'Shift = (run − baseline) / baseline total SD. Same data in every run, so the runs are '
             'strongly correlated and this ratio is a guide, not a significance.', '']
    for group, spec in studies.GROUPS.items():
        members = ['baseline'] + list(spec['variations'])
        lines += [f"## {group}: {spec['setting']} (baseline {spec['baseline_value']})", '',
                  '| run | value | α_s(M_Z) ± stat [total] | shift | √(8t₀)Λ_MSbar (α_s input) ± total '
                  '| Λ⁽⁴⁾ GeV ± total | joint loss/E[loss] first pass c/p/s | final Q % c/p/s | min |',
                  '|---|---|---|---|---|---|---|---|---|']
        for label in members:
            r = next((x for x in rows if x['label'] == label), {'label': label, 'state': 'not run'})
            value = spec['baseline_value'] if label == 'baseline' else spec['values'][label]
            if 'alpha_mean' not in r:
                lines.append(f"| {label} | {value} | {r['state']} | | | | | | |")
                continue
            shift = ((r['alpha_mean'] - base['alpha_mean']) / base['alpha_total_sd']) if base else float('nan')
            lines.append(
                f"| {label} | {value} | {r['alpha_mean']:.5f} ± {r['alpha_stat_sd']:.5f} [{r['alpha_total_sd']:.5f}] "
                f"| {shift:+.2f} | {fmt(r['alpha_input_r0lambda_mean'], r['alpha_input_r0lambda_sd'], 4)} "
                f"| {fmt(r['lambda4_gev_mean'], r['lambda4_gev_total_sd'], 4)} "
                f"| {'/'.join(f'{r.get(f'first_pass_loss_ratio_{o}', float('nan')):.2f}' for o in 'cps')} "
                f"| {'/'.join(f'{r.get(f'final_q_percent_{o}', float('nan')):.1f}' for o in 'cps')} "
                f"| {r['minutes']} |")
        lines.append('')
    path.write_text('\n'.join(lines) + '\n')


def plot_group(root, group, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    spec = studies.GROUPS[group]
    members = ['baseline'] + list(spec['variations'])
    data = [(spec['baseline_value'] if m == 'baseline' else spec['values'][m],
             next((r for r in rows if r['label'] == m and 'alpha_mean' in r), None)) for m in members]
    data = sorted([(v, r) for v, r in data if r is not None], key=lambda pair: pair[0])
    if len(data) < 2:
        return None
    base = next(r for v, r in data if r['label'] == 'baseline')
    x = [v for v, _ in data]
    panels = [('alpha', r'$\alpha_s^{(5)}(M_Z)$ (blinded)'),
              ('alpha_input_r0lambda', r'$\sqrt{8t_0}\,\Lambda_{\overline{\rm MS}}^{(4)}$ (blinded)'),
              ('lambda4_gev', r'$\Lambda^{(4)}_{\overline{\rm MS}}$ [GeV] (blinded)')]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)
    axes = axes.ravel()
    for ax, (key, title) in zip(axes, panels):
        mean = [r[f'{key}_mean'] for _, r in data]
        total = [r.get(f'{key}_total_sd', r.get(f'{key}_sd')) for _, r in data]
        b_mean = base[f'{key}_mean']
        b_total = base.get(f'{key}_total_sd', base.get(f'{key}_sd'))
        ax.axhspan(b_mean - b_total, b_mean + b_total, color='#cfcfcf', alpha=0.5, lw=0,
                   label='baseline total SD')
        ax.errorbar(x, mean, yerr=total, fmt='o', color=POINT, ms=7, capsize=3, lw=1.2, label='total SD')
        if f'{key}_stat_sd' in data[0][1]:
            ax.errorbar(x, mean, yerr=[r[f'{key}_stat_sd'] for _, r in data], fmt='none',
                        ecolor=POINT, lw=4, alpha=0.55, label='statistical SD')
        ax.set_title(title, fontsize=12)
        ax.set_xlabel(spec['setting'], fontsize=10)
    axes[0].legend(fontsize=8, loc='best')
    ax = axes[3]
    for o, colour in OPERATOR_COLOURS.items():
        ax.plot(x, [r.get(f'first_pass_loss_ratio_{o}', float('nan')) for _, r in data], 'o-',
                color=colour, ms=7, lw=2, label=f'{o}')
    ax.axhline(1.0, color='#777777', lw=1, ls='--')
    ax.set_title('joint fit loss/E[loss], first pass', fontsize=12)
    ax.set_xlabel(spec['setting'], fontsize=10)
    ax.legend(title='operator', fontsize=8)
    if group == 'time_spacing' or group == 'pole_scale':
        for a in axes:
            a.set_xscale('log')
            a.set_xticks(x)
            a.set_xticklabels([f'{v:g}' for v in x])
            a.minorticks_off()
    fig.suptitle(f'{group} study ({root.name}); filled band = baseline ± total SD; all values blinded', fontsize=12)
    stem = root / f'comparison_{group}'
    fig.savefig(stem.with_suffix('.png'), dpi=150)
    fig.savefig(stem.with_suffix('.pdf'))
    plt.close(fig)
    return stem.with_suffix('.png')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--normalization', default='tln', choices=sorted(studies.NORMALIZATIONS))
    args = parser.parse_args(argv)
    root = study_root(args.normalization)
    labels = studies.labels(sorted(studies.GROUPS))
    rows = [read_run(root, label) for label in labels]
    implementations = {r['label']: r.pop('_implementation') for r in rows if '_implementation' in r}
    if len({json.dumps(v, sort_keys=True) for v in implementations.values()}) > 1:
        reference = implementations.get('baseline') or next(iter(implementations.values()))
        for label, impl in implementations.items():
            changed = sorted(k for k in set(reference) | set(impl) if reference.get(k) != impl.get(k))
            if changed:
                print(f'WARNING: {label} ran with different code than the baseline: {changed[:8]}')
    pipelines = {r.get('pipeline_sha256') for r in rows if r.get('pipeline_sha256')}
    if len(pipelines) > 1:
        print('WARNING: runs used different pipeline snapshots (--refresh-notebook between runs)')
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'label', k))
    with (root / 'comparison.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(root / 'comparison.md', rows, args.normalization)
    figures = [plot_group(root, group, rows) for group in studies.GROUPS]
    print((root / 'comparison.md').read_text())
    print('Wrote', root / 'comparison.csv', *[f for f in figures if f], sep='\n  ')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
