"""Blind-safe Lambda uncertainty accounting from the live continuum sources.

No fit or integral is repeated. Independent source variances add; integration
regions are correlated and are reported as a second view, never added again.
"""
from pathlib import Path
import json

import gvar as gv
import numpy as np
import pandas as pd


SYSTEMATIC_STUDIES = {
    'mass': 'Quark-mass extrapolation form',
    'volume': 'Infinite-volume extrapolation form',
    'interpolation': 'Interpolation model set / order',
    'cutoff': 'Continuum cutoff model',
    'window': 'Flow-time window',
    'covariance': 'Covariance estimator / bandwidth',
    'uv': 'Weak-coupling continuation',
    'perturbative': 'Perturbative truncation / scheme conversion',
}
# Every source category must be listed: the category table, legend and bars are built from it.
# 'normalization numerics' = numerical-integration error of the one-loop normalization divisor
# (shared GVar sources; present only with CORRECTION='one-loop-normalization').
COLORS = {'statistical': '#003366', 'coefficient prior': '#777777',
          'model spread': '#9467bd', 'normalization numerics': '#c77c11',
          'assessed systematic': '#228b22'}


def _close(actual, expected, message):
    scale = max(float(np.max(np.abs(expected))), 1e-300)
    if not np.allclose(actual, expected, rtol=2e-5, atol=2e-6*scale):
        raise ValueError(message)


def lambda_source_breakdown(result, partition):
    """Return ONLY relative errors/covariances; never export integral means.

    Gradients are mapped to the exact compact coordinates, including mixture
    coordinates, using the same map as the final alpha covariance graph.
    Full source and regional covariance closure is required before reporting.
    """
    from .compact_source_budget import budget_workspace

    functions = result.functions
    workspace = budget_workspace(partition, functions)
    cached = workspace.cached_breakdown(result)
    if cached is not None:
        return cached
    coordinates = functions.coordinates()
    value = result.gradient_flow.value  # already blinded
    mean = float(gv.mean(value))
    if not np.isfinite(mean) or mean == 0:
        raise ValueError('Lambda percentages require a finite nonzero blinded estimate')
    region_keys = tuple(f'region/{i}' for i in range(len(result.regions)))
    fluctuations = {key: -(region.integral - gv.mean(region.integral))
                    for key, region in zip(region_keys, result.regions)}
    fluctuations['total'] = (value - mean)/mean
    gradients = workspace.space.responses(tuple(fluctuations.values()))
    _close(gradients[:-1].sum(axis=0), gradients[-1],
           'Regional responses do not reproduce the Lambda response')

    # C[g,r,s] retains all within-source cross-region terms. The independent
    # ensemble/prior/mixture blocks, not regions, are the additive sources.
    covariance = np.einsum('ri,gij,sj->grs', gradients[:-1],
                           partition.covariances, gradients[:-1], optimize=True)
    regional = covariance.sum(axis=0)
    _close(regional, np.asarray(result.regional_covariance),
           'Lambda source decomposition does not reproduce the regional covariance')
    variances = covariance.sum(axis=(1, 2))
    total = float(gv.var(fluctuations['total']))
    if not np.isfinite(total) or total < 0 or not np.isfinite(covariance).all():
        raise ValueError('Nonfinite or negative Lambda variance')
    _close(variances.sum(), total, 'Lambda source variances do not close')
    tolerance = 128*np.finfo(float).eps*max(len(coordinates), 1)*max(total, 1e-300)
    if np.any(variances < -tolerance):
        raise ValueError('Negative independent-source Lambda variance')
    variances = np.maximum(variances, 0.)  # negative summation roundoff only
    rows = []
    categories = {'ensemble': 'statistical', 'model-prior': 'coefficient prior',
                  'model-spread': 'model spread', 'normalization': 'normalization numerics'}
    for group, variance in zip(partition.groups, variances):
        if group.kind not in categories:
            raise ValueError(f'Unclassified continuum source kind: {group.kind}')
        attributes = dict(group.attributes)
        rows.append(dict(source=group.key, name=group.label, category=categories[group.kind],
                         relative_variance=float(variance),
                         relative_sd_percent=100*np.sqrt(variance),
                         propagated_variance_share_percent=100*variance/total if total else 0.,
                         bare_coupling=attributes.get('bare coupling', ''),
                         volume=attributes.get('volume', ''), mass=attributes.get('mass', ''),
                         attributes=attributes))
    regions = []
    for i, region in enumerate(result.regions):
        regions.append(dict(name=region.name, lower=region.lower, upper=region.upper,
                            relative_sd_percent=100*np.sqrt(max(regional[i, i], 0.)),
                            covariance_allocation_percent=100*regional[i].sum()/total if total else 0.))
    # Welch--Satterthwaite: how many effective dof the TOTAL variance estimate
    # carries, given each ensemble covariance's own dof (priors/model: known).
    from .processing.covariance_uncertainty import welch_satterthwaite, coverage_factor, scale_mixture_interval
    dofs = []
    for group in partition.groups:
        value = dict(group.attributes).get('covariance dof', 'inf') if group.kind == 'ensemble' else 'inf'
        try:
            dofs.append(float(value))
        except ValueError:
            dofs.append(float('inf'))
    effective_dof = welch_satterthwaite(variances, dofs)
    covariance_folding = dict(
        effective_dof=effective_dof if np.isfinite(effective_dof) else 'inf',
        coverage_factor_68=coverage_factor(effective_dof) if effective_dof > 2 else None,
        coverage_factor_95=coverage_factor(effective_dof, .95) if effective_dof > 2 else None,
        folded=any(np.isfinite(d) for d in dofs),
        bayesian_interval=(scale_mixture_interval(variances, dofs)
                           if any(np.isfinite(d) for d in dofs) and float(np.sum(variances)) > 0 else None),
        note='Ensemble covariances carry fixed-b posterior-mean factors when folded; the SD is already '
             'the posterior-mean SD. Multiply it by coverage_factor_68/95 for Student-t intervals; '
             'bayesian_interval gives the exact scale-mixture half-widths (preferred). '
             'When not folded (dof=inf) the factors are Gaussian.')
    denominators = np.sqrt(np.maximum(np.diag(regional), 0.))
    correlation = np.divide(regional, np.outer(denominators, denominators),
                            out=np.zeros_like(regional),
                            where=np.outer(denominators, denominators) > 0)
    breakdown = dict(blinded=True, propagated_relative_variance=total,
                propagated_relative_sd_percent=100*np.sqrt(total), sources=rows, regions=regions,
                reference_g2=float(result.reference_coupling), nf=functions.nf, nc=functions.nc,
                integration_tolerance=result.configuration.tolerance,
                integration_steps=result.integration_steps,
                numerical_accuracy_policy='Adaptive quadrature tolerance is an accuracy control, '
                    'not an independent stochastic uncertainty or a truncation error estimate.',
                inputs_not_required=('physical t0 calibration', 'quark-threshold matching',
                                     'five-flavor running'),
                regional_covariance=regional.tolist(), regional_correlation=correlation.tolist(),
                source_region_covariance=covariance.tolist(),
                source_variance_closure=float(variances.sum()-total),
                covariance_estimation=covariance_folding,
                policy='Independent source variances sum to the propagated Lambda variance. '
                       'Regional partial errors are correlated views of those same sources, '
                       'not additional uncertainties. Conditional on the selected models, '
                       'covariance estimate, model weights and empirical-Bayes treatment. '
                       'No unblinded normalization, integral means or blind factor are exported.')
    workspace.save_breakdown(result, breakdown)
    return breakdown


def _systematic_rows(systematics):
    rows, covered = [], set()
    names = set()
    for item in systematics:
        if not item.get('name') or not item.get('provenance'):
            raise ValueError('Each systematic needs a name and assessment provenance')
        if item['name'] in names:
            raise ValueError('Duplicate systematic assessment name')
        names.add(item['name'])
        percent = float(item['relative_sd_percent'])
        if not np.isfinite(percent) or percent < 0:
            raise ValueError('Systematic relative uncertainty must be finite and nonnegative')
        covers = item.get('covers', ())
        covers = (covers,) if isinstance(covers, str) else tuple(covers)
        if set(covers) - SYSTEMATIC_STUDIES.keys():
            raise ValueError('Unknown systematic study code in covers')
        covered.update(covers)
        rows.append(dict(source='systematic/'+item['name'], name=item['name'],
                         category='assessed systematic', relative_variance=(percent/100)**2,
                         relative_sd_percent=percent, provenance=item['provenance'], covers=covers))
    studies = [dict(study=key, name=label, status='assessed' if key in covered else 'not assessed')
               for key, label in SYSTEMATIC_STUDIES.items()]
    return rows, studies


def _pretty_source(row):
    if row['category'] != 'statistical':
        return row['name']
    volume = row['volume']
    import re
    match = re.match(r'l(\d+)', volume)
    length = match[1] if match else volume
    return (rf'$\beta_b={row["bare_coupling"].replace("p", ".")}$; '
            rf'$L/a={length}$; $am_f={row["mass"].replace("p", ".")}$')


def write_lambda_source_budget(result, partition, output_root, *, name, scheme,
                               breakdown=None, systematics=(), details='', show=True):
    """Write summary, ALL sources, regional correlations and their cross table.

    No physical calibration or alpha_s stage is required. All saved percentages
    are invariant under the existing multiplicative Lambda blind.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from IPython.display import display
    from .nf4_notebook_plots import decorate

    record = dict(lambda_source_breakdown(result, partition) if breakdown is None else breakdown)
    assessed, studies = _systematic_rows(systematics)
    rows = [dict(row) for row in record['sources']] + assessed
    propagated = record['propagated_relative_variance']
    working = propagated + sum(row['relative_variance'] for row in assessed)
    for row in rows:
        row['working_variance_share_percent'] = 100*row['relative_variance']/working if working else 0.
    unassessed = [row['name'] for row in studies if row['status'] == 'not assessed']
    record.update(quantity=name, scheme=str(scheme), sources=rows,
                  statistical_relative_sd_percent=100*np.sqrt(sum(
                      row['relative_variance'] for row in rows if row['category']=='statistical')),
                  statistical_sd=abs(float(gv.mean(result.value(scheme).value)))*np.sqrt(sum(
                      row['relative_variance'] for row in rows if row['category']=='statistical')),
                  statistical_source_partition_complete=True,
                  systematic_studies=studies, unassessed=unassessed,
                  complete_propagated_source_budget=True,
                  complete_physical_systematic_budget=not bool(unassessed),
                  systematic_assessment_supplied=bool(assessed),
                  assessed_systematic_relative_percent=(100*np.sqrt(working-propagated) if assessed else None),
                  working_combined_relative_percent=100*np.sqrt(working))
    root = Path(output_root); root.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(root/f'{name}_error_sources.csv', index=False)
    pd.DataFrame(studies).to_csv(root/f'{name}_systematic_studies.csv', index=False)
    regions = pd.DataFrame(record['regions'])
    regions.to_csv(root/f'{name}_regional_partial_errors.csv', index=False)
    pd.DataFrame(record['regional_correlation'], index=regions['name'], columns=regions['name']).to_csv(
        root/f'{name}_regional_correlations.csv')
    covariance = np.asarray(record['source_region_covariance'])
    cross = [dict(source=source['source'], category=source['category'], region=region['name'],
                  lower=region['lower'], upper=region['upper'],
                  relative_sd_percent=100*np.sqrt(max(covariance[g, r, r], 0.)),
                  covariance_allocation_percent=(100*covariance[g, r].sum()/propagated if propagated else 0.))
             for g, source in enumerate(record['sources'][:len(partition.groups)])
             for r, region in enumerate(record['regions'])]
    pd.DataFrame(cross).to_csv(root/f'{name}_source_by_region.csv', index=False)
    (root/f'{name}_error_budget.json').write_text(json.dumps(record, indent=2)+'\n')

    unknown = {row['category'] for row in rows} - COLORS.keys()
    if unknown:
        raise ValueError(f'Lambda budget categories without a summary entry: {sorted(unknown)}')
    categories = []
    for category in COLORS:
        variance = sum(row['relative_variance'] for row in rows if row['category'] == category)
        present = any(row['category'] == category for row in rows)
        if (category != 'assessed systematic' or assessed) and (category != 'normalization numerics' or present):
            categories.append(dict(name=category.capitalize(), category=category,
                                   relative_sd_percent=100*np.sqrt(variance)))
    pd.DataFrame(categories).to_csv(root/f'{name}_error_categories.csv', index=False)
    summary = (f'Propagated relative error: {record["propagated_relative_sd_percent"]:.3f} %\n'
               + (f'With assessed envelopes: {100*np.sqrt(working):.3f} %\n' if assessed else '')
               +
               f'Propagated source closure verified\n'
               f'{len(partition.groups)} independent source groups\n'
               + ('Unassessed systematic studies remain' if unassessed else 'Declared systematic studies assessed'))
    caption = (details + f'\n{str(scheme)}; operator {result.beta.ultraviolet.key[-1]}; '
               + r'$\sqrt{8t_0}\Lambda$; all propagated sources')

    def canvas(height=6.5):
        fig, axes = plt.subplots(1, 2, figsize=(14, height), gridspec_kw={'width_ratios': (1.35, 1)})
        panel = axes[1]; panel.axis('off')
        legend = [Patch(color=COLORS[item['category']], label=item['name']) for item in categories]
        panel.legend(handles=legend, loc='lower right', frameon=False, fontsize=10)
        label = summary.replace('%', r'\%') if plt.rcParams['text.usetex'] else summary
        panel.text(.98, .97, label, transform=panel.transAxes, ha='right', va='top', fontsize=10)
        return fig, axes[0]

    def save(fig, stem):
        import textwrap
        fig.tight_layout(w_pad=3)
        decorate(fig, None, details=caption)
        # The dedicated legend column keeps long model settings clear of the
        # data/table. Reflow locally; other notebook plot styles are untouched.
        for axis in fig.axes:
            for text in axis.texts:
                if text.get_gid() == 'nf4-details':
                    text.set_text('\n'.join(textwrap.fill(line, width=40, break_long_words=False,
                                                       break_on_hyphens=False)
                                            for line in caption.splitlines()))
        fig.text(.5, .52, 'BLINDED', rotation=28, ha='center', fontsize=43, color='0.75', alpha=.22)
        for ext in ('pdf', 'png'):
            fig.savefig(root/f'{name}_{stem}.{ext}', bbox_inches='tight', dpi=180)
        if show: display(fig)
        plt.close(fig)

    def bars(items, stem):
        fig, ax = canvas(max(6.5, .34*len(items)+1.5))
        values = [item['relative_sd_percent'] for item in items]
        ax.barh(np.arange(len(items)), values, color=[COLORS[item['category']] for item in items])
        ax.set_yticks(np.arange(len(items)), [item['name'] for item in items], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(max(values, default=0.)*1.2, .001))
        percent = r'\%' if plt.rcParams['text.usetex'] else '%'
        ax.set_xlabel(f'Partial relative uncertainty ({percent})')
        for index, value in enumerate(values):
            ax.text(value+ax.get_xlim()[1]*.012, index, f'{value:.3g}', va='center', fontsize=9)
        save(fig, stem)

    bars(categories, 'statistical_systematic_errors')
    fig, ax = canvas()
    ax.axis('off')
    assessment = ax.table(cellText=[[row['name'], row['status']] for row in studies],
                          colLabels=['Systematic study', 'Assessment'],
                          colWidths=(.73, .27), loc='center', cellLoc='left')
    assessment.auto_set_font_size(False); assessment.set_fontsize(9); assessment.scale(1., 2.)
    for (row, _), cell in assessment.get_celld().items():
        cell.set_edgecolor('0.85')
        if row == 0: cell.set_facecolor('0.92')
    save(fig, 'systematic_studies')
    # A second, additive view groups the independent ensemble terms by bare
    # coupling. Every original volume/mass is retained in the following pages.
    grouped = []
    ensemble_rows = [row for row in rows if row['category'] == 'statistical']
    for bare in sorted({row['bare_coupling'] for row in ensemble_rows},
                       key=lambda b: float(b.replace('p', '.')), reverse=True):
        variance = sum(row['relative_variance'] for row in ensemble_rows if row['bare_coupling'] == bare)
        grouped.append(dict(name=rf'$\beta_b={bare.replace("p", ".")}$', category='statistical',
                            relative_sd_percent=100*np.sqrt(variance)))
    grouped.extend(dict(row) for row in rows if row['category'] != 'statistical')
    pd.DataFrame(grouped).to_csv(root/f'{name}_sources_by_bare_coupling.csv', index=False)
    bars(grouped, 'sources_by_bare_coupling')
    for page, start in enumerate(range(0, len(rows), 22), 1):
        items = [dict(row, name=_pretty_source(row)) for row in rows[start:start+22]]
        bars(items, f'all_sources_{page:02d}')

    # Regional errors are a correlated diagnostic, not another set of sources.
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), gridspec_kw={'width_ratios': (1, 1, 1.15)})
    labels = [rf'$g^2\in[{r["lower"]:.3g},{r["upper"]:.3g}]$' for r in record['regions']]
    ax = axes[0]
    ax.barh(np.arange(len(regions)), regions.relative_sd_percent, color='#003366')
    ax.set_yticks(np.arange(len(regions)), labels, fontsize=10); ax.invert_yaxis()
    ax.set_xlabel(r'Regional partial relative error ($\%$)')
    for i, error in enumerate(regions.relative_sd_percent):
        ax.text(error, i, f' {error:.3g}', va='center', fontsize=10)
    ax.set_xlim(0, max(float(regions.relative_sd_percent.max())*1.25, .001))
    image = axes[1].imshow(record['regional_correlation'], vmin=-1, vmax=1, cmap='coolwarm')
    axes[1].set_xticks(np.arange(len(regions)), labels, rotation=45, ha='right', fontsize=8)
    axes[1].set_yticks(np.arange(len(regions)), labels, fontsize=8)
    for i in range(len(regions)):
        for j in range(len(regions)):
            axes[1].text(j, i, f'{record["regional_correlation"][i][j]:.2f}', ha='center', va='center', fontsize=9)
    fig.colorbar(image, ax=axes[1], fraction=.046, pad=.04, label='Correlation')
    axes[2].axis('off')
    axes[2].legend(handles=[Patch(color='#003366', label='Regional partial error')],
                   loc='lower right', frameon=False, fontsize=10)
    percent = r'\%' if plt.rcParams['text.usetex'] else '%'
    axes[2].text(.98, .97, f'Total propagated relative error: {100*np.sqrt(propagated):.3f} {percent}\n'
                 'Regions share the same fitted data and parameters.\n'
                 'Their covariance is included in the total.\n'
                 'Regional errors are not additional source errors.',
                 transform=axes[2].transAxes, ha='right', va='top', fontsize=9)
    save(fig, 'regional_errors_and_correlations')
    return table, record
