"""Correlated Lambda propagation for a completed continuum model average.

Returned estimates contain private, unblinded quantities. Only the output of
blind_lambda_estimate and the relative budget may be exported. This module
does not supply a physical reference radius or infer alpha_s without one.
"""
from __future__ import annotations

import numpy as np
import gvar as gv

from .weak_coupling import constrained_smooth_match, lambda_parameter_from_smooth_beta


def continuum_lambda_analysis(g2, average, perturbative, *, reference_g2,
                              match_window=(0.9, 1.2), correction_powers=(3, 4),
                              integration_points=801, relative_tolerance=1e-5):
    """Use one full-covariance fit for the mean and every variance component.

The budget is the fixed-weight local response J C_component J.T, conditional
on the selected model mixture, UV form, and matching window. Within-model
variance may contain coefficient-prior contributions; it is not pure MC noise.
Two quadrature resolutions check both the central value and source response.
No alternative covariance is used to refit a variance component.
"""
    x = np.asarray(g2, dtype=float)
    beta = np.asarray(average.prediction, dtype=object)
    if (x.ndim != 1 or x.shape != beta.shape or len(x) < 3
            or not np.all(np.isfinite(x)) or np.any(x <= 0)
            or np.any(np.diff(x) <= 0)):
        raise ValueError("Continuum couplings must be finite, positive, ordered and aligned")
    lower, upper = map(float, match_window)
    if not 0 < lower < upper <= reference_g2 <= x[-1] or x[0] > lower:
        raise ValueError("Continuum support must cover the overlap and reference coupling")
    if not 0 < relative_tolerance < 1 or integration_points < 101:
        raise ValueError("Invalid integration accuracy or grid size")
    covariance = np.asarray(gv.evalcov(beta), dtype=float)
    within = np.asarray(average.within_covariance, dtype=float)
    between = np.asarray(average.between_covariance, dtype=float)
    if (within.shape != covariance.shape or between.shape != covariance.shape
            or not np.allclose(within + between, covariance, rtol=1e-7, atol=1e-14)):
        raise ValueError("Model-average variance components do not reproduce source covariance")

    def pt_ratio(points, loops):
        points = np.asarray(points, dtype=float)
        return sum(-b * points**k / perturbative.nrm**(k + 1)
                   for k, b in enumerate(perturbative.b[:loops]))

    def calculate(values, count):
        ratio = values / x**2
        smooth = constrained_smooth_match(
            x, ratio, pt_ratio, match_window=match_window,
            correction_powers=correction_powers, preserve_source_covariance=True,
        )
        result = lambda_parameter_from_smooth_beta(
            x, ratio, smooth, perturbative, reference_g2, integration_points=count,
        )
        return smooth, result

    _, coarse = calculate(beta, integration_points)
    smooth, estimate = calculate(beta, 2 * integration_points - 1)
    value = estimate['lambda_gf_over_mu']
    previous = coarse['lambda_gf_over_mu']
    mean = float(gv.mean(value))
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError("Lambda calculation produced an invalid normalization")
    mean_change = abs(float(gv.mean(value - previous))) / mean
    response_change = float(gv.sdev(value - previous)) / mean
    if max(mean_change, response_change) > relative_tolerance:
        raise RuntimeError("Lambda quadrature has not converged; increase integration_points")

    # This auxiliary copy is for derivatives only. The reported estimate above
    # retains the original continuum ancestry, including future scale covariance.
    primaries = gv.gvar(gv.mean(beta), covariance)
    _, probe = calculate(primaries, 2 * integration_points - 1)
    response = np.asarray(gv.deriv(probe['lambda_gf_over_mu'], primaries), dtype=float)
    variances = {'within_model': float(response @ within @ response),
                 'between_model': float(response @ between @ response)}
    total = float(gv.sdev(value)**2)
    if not np.isclose(sum(variances.values()), total, rtol=1e-5, atol=1e-20):
        raise RuntimeError("Lambda covariance components fail the total-variance check")
    if any(v < -1e-10 * max(total, 1e-30) for v in variances.values()):
        raise ValueError("Lambda covariance component has negative projected variance")
    relative = {name + '_partial_percent': 100 * np.sqrt(max(v, 0)) / mean
                for name, v in variances.items()}
    relative.update(total_relative_percent=100 * gv.sdev(value) / mean,
                    quadrature_mean_relative_change=mean_change,
                    quadrature_response_relative_change=response_change)
    return {'estimate': estimate, 'smooth': smooth, 'relative_budget': relative,
            'integration_points': 2 * integration_points - 1}


def write_hybrid_lambda_outputs(results, perturbative, output_root, operators,
                               operator_labels, operator_colors, *, reference_g2,
                               match_window=(0.9, 1.2), correction_powers=(3, 4),
                               integration_points=801, relative_tolerance=1e-5,
                               show_msbar=False, show=True, central_window=None,
                               output_stem='hybrid_bma', footer='hybridBMA', figure_hook=None):
    """Report every correlated window; retain private gvars only in memory."""
    from pathlib import Path
    import pandas as pd
    import matplotlib.pyplot as plt
    from .blinding import blind_lambda_estimate, add_blinded_watermark
    from .weak_coupling import smooth_blended_ratio, smooth_weak_regular_integrand

    root = Path(output_root)
    normalization = ('sqrt8t0' if np.isclose(reference_g2, 8*np.pi**2/5, rtol=0, atol=1e-12)
                     else 'sqrt8tref')
    rows, private_results = [], {}
    windows = sorted({window for window, mode in results if mode == 'correlated'})
    if not windows:
        raise ValueError("No correlated continuum windows are available")
    for wi, window in enumerate(windows, 1):
        result = results[(window, 'correlated')]
        tag = f't_{window[0]:g}_{window[1]:g}'.replace('.', 'p')
        directory = root / tag / 'correlated'
        directory.mkdir(parents=True, exist_ok=True)
        window_rows = []
        fig_beta, ax_beta = plt.subplots(figsize=(9, 6))
        fig_integrand, ax_integrand = plt.subplots(figsize=(9, 6))
        try:
            for oi, operator in enumerate(operators, 1):
                print(f'[Lambda window {wi}/{len(windows)}, operator {oi}/{len(operators)}] '
                      f'{tag} {operator}: UV fit and covariance propagation', flush=True)
                x = np.asarray(result.model_variance_by_choice[operator]['g2'], dtype=float)
                average = result.averages[operator]
                analysis = continuum_lambda_analysis(
                    x, average, perturbative, reference_g2=reference_g2,
                    match_window=match_window, correction_powers=correction_powers,
                    integration_points=integration_points, relative_tolerance=relative_tolerance,
                )
                private_results[(window, operator)] = analysis
                blinded = blind_lambda_estimate(analysis['estimate'])
                row = dict(window=tag, operator=operator, operator_label=operator_labels[operator],
                           g2_reference=reference_g2, lambda_values_blinded=True,
                           **analysis['relative_budget'])
                for scheme, key in [('GF', 'lambda_gf_over_mu'), ('MSbar', 'lambda_msbar_over_mu')]:
                    value = blinded[key]
                    row[f'{normalization}_lambda_{scheme}_central'] = float(gv.mean(value))
                    row[f'{normalization}_lambda_{scheme}_low'] = float(gv.mean(value)-gv.sdev(value))
                    row[f'{normalization}_lambda_{scheme}_high'] = float(gv.mean(value)+gv.sdev(value))
                window_rows.append(row)
                smooth = analysis['smooth']
                grid = np.linspace(0, reference_g2, 241)
                ratio = smooth_blended_ratio(grid, smooth, x, average.prediction / x**2)
                b0, b1 = perturbative.b[0]/perturbative.nrm, perturbative.b[1]/perturbative.nrm**2
                integrand = np.empty(len(grid), dtype=object)
                weak = grid < match_window[0]
                integrand[weak] = smooth_weak_regular_integrand(grid[weak], smooth, perturbative)
                u = grid[~weak]
                integrand[~weak] = 1/(u**2*ratio[~weak]) + 1/(b0*u**2) - b1/(b0**2*u)
                for ax, values in [(ax_beta, ratio), (ax_integrand, integrand)]:
                    mean, sd = gv.mean(values), gv.sdev(values)
                    ax.plot(grid, mean, color=operator_colors[operator], label=operator_labels[operator])
                    ax.fill_between(grid, mean-sd, mean+sd, color=operator_colors[operator], alpha=.15)
            for fig, ax, name, ylabel in [
                (fig_beta, ax_beta, f'{output_stem}_uv_continuation', r'$\beta_{\rm GF}/g_{\rm GF}^4$'),
                (fig_integrand, ax_integrand, f'{output_stem}_lambda_regular_integrand',
                 r'$1/\beta(g^2)+1/[b_0(g^2)^2]-b_1/(b_0^2g^2)$'),
            ]:
                ax.set_xlabel(r'$g_{\rm GF}^2$'); ax.set_ylabel(ylabel)
                ax.legend(frameon=False, fontsize=12)
                fig.text(.99, .01, footer, ha='right', fontsize=11)
                fig.tight_layout(rect=(0, .03, 1, 1))
                if figure_hook is not None:
                    figure_hook(fig, window=window, mode='correlated', figure_name=name)
                for extension in ('pdf', 'png'):
                    fig.savefig(directory / f'{name}.{extension}', dpi=200, bbox_inches='tight')
                if show: plt.show()
        finally:
            plt.close(fig_beta); plt.close(fig_integrand)
        table = pd.DataFrame(window_rows)
        table.to_csv(directory / f'{output_stem}_lambda_blinded.csv', index=False)
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for i, row in table.iterrows():
            for scheme, offset, marker in [('GF', 0., 'o')] + ([('MSbar', .15, 's')] if show_msbar else []):
                center = row[f'{normalization}_lambda_{scheme}_central']
                sd = row[f'{normalization}_lambda_{scheme}_high'] - center
                ax.errorbar(i+offset, center, yerr=sd, fmt=marker, capsize=4,
                            color=operator_colors[row.operator],
                            label=f'{row.operator_label} ({scheme})')
        ax.set_xticks(range(len(table)), table.operator_label)
        ax.set_ylabel(r'$\sqrt{8t_0}\Lambda$ (blinded)' if normalization == 'sqrt8t0'
                      else r'$\sqrt{8t_{\rm ref}}\Lambda$ (blinded)')
        ax.legend(frameon=False, fontsize=11)
        add_blinded_watermark(fig)
        fig.text(.99, .01, footer, ha='right', fontsize=11)
        fig.tight_layout(rect=(0, .03, 1, 1))
        if figure_hook is not None:
            figure_hook(fig, window=window, mode='correlated',
                        figure_name=f'{output_stem}_lambda_blinded')
        for extension in ('pdf', 'png'):
            fig.savefig(directory / f'{output_stem}_lambda_blinded.{extension}', dpi=200, bbox_inches='tight')
            if window == central_window:
                fig.savefig(root / f'{output_stem}_lambda_blinded.{extension}', dpi=200, bbox_inches='tight')
        if show: plt.show()
        plt.close(fig)
        rows.extend(window_rows)
    table = pd.DataFrame(rows)
    table.to_csv(root / f'{output_stem}_lambda_blinded.csv', index=False)
    return table, private_results
