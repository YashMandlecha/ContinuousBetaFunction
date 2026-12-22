"""Read-only figures for the toolkit's blinded five-flavor result."""
from pathlib import Path
from dataclasses import replace
import json

import gvar as gv
from .numeric_uncertainty import marginal_sd
import numpy as np


def _bottom_matching_summary(result, *, scale_result=None, input_components=()):
    """Propagate the joint input covariance and assess each threshold observable."""
    from betafn._analysis_engine.strong_coupling.api import BlindedValue, SmearingRadius

    names = ('lambda4_gev', 'lambda5_coupling_gev', 'lambda5_direct_gev',
             'alpha4_at_threshold', 'alpha5_at_threshold')
    prediction = result.prediction
    inputs = prediction.inputs
    record = inputs.to_record()
    center = np.asarray(record['mean'], float)
    covariance = np.asarray(record['covariance'], float)
    seeds = gv.gvar_factory()(center, np.ones(len(center)))
    seeded = replace(inputs,
        normalization=BlindedValue(seeds[0], 'MSbar', inputs.normalization.blind_id,
                                   inputs.normalization.normalization),
        radius=SmearingRadius(seeds[1], inputs.radius.definition),
        bottom_mass_gev=seeds[2], z_mass_gev=seeds[3], z_width_gev=seeds[4])
    propagated = prediction.configuration.run(seeded)
    values = [propagated.value(name).value for name in names]
    jacobian = np.asarray(gv.deriv(values, seeds), float)
    variance = np.einsum('ij,jk,ik->i', jacobian, covariance, jacobian)
    if np.any(variance < 0):
        raise ValueError('Negative propagated variance in the bottom-matching summary')

    statistical = None
    if input_components:
        total = sum(np.asarray(c.covariance, float) for c in input_components)
        sd = np.sqrt(np.maximum(np.diag(covariance), 0))
        sd = np.where(sd > 0, sd, 1.)
        if np.max(np.abs(total-covariance)/np.outer(sd, sd)) > 2e-6:
            raise ValueError('Bottom-matching source components must reconstruct the joint covariance')
        sampling = sum((np.asarray(c.covariance, float) for c in input_components
                        if c.category == 'statistical'), np.zeros_like(covariance))
        statistical = np.einsum('ij,jk,ik->i', jacobian, sampling, jacobian)
        if np.any(statistical < -1e-12*np.maximum(variance, 1e-30)):
            raise ValueError('Negative statistical variance in the bottom-matching summary')
        statistical = np.maximum(statistical, 0.)

    mean = np.asarray(gv.mean(values), float)

    def numerical(configuration, radius=None):
        numeric = replace(seeded,
            normalization=BlindedValue(center[0], 'MSbar', inputs.normalization.blind_id,
                                       inputs.normalization.normalization),
            radius=SmearingRadius(center[1] if radius is None else radius, inputs.radius.definition),
            bottom_mass_gev=center[2], z_mass_gev=center[3], z_width_gev=center[4])
        from betafn.full_strong_coupling import RunDecStrongCouplingCalculation
        if isinstance(configuration, RunDecStrongCouplingCalculation):
            # Only central shifts enter a scenario envelope. The covariance
            # above still uses the full checked derivative propagation.
            estimates = configuration._evaluate_numeric(np.asarray(numeric.values, float))[:5].copy()
        else:
            varied = configuration.run(numeric)
            estimates = np.array([gv.mean(varied.value(name).value) for name in names], float)
        # Matching-scale variations must be compared at one fixed physical
        # scale. Otherwise ordinary running would be mislabeled as an error.
        origin = configuration.bottom_scale_ratio*center[2]
        target = prediction.configuration.bottom_scale_ratio*center[2]
        if origin != target:
            from betafn.full_strong_coupling import RunDecStrongCouplingResult
            if isinstance(prediction, RunDecStrongCouplingResult):
                # Evolve in the alpha_s reporting convention (alpha-blind aware).
                for index, nf in ((3, 4), (4, 5)):
                    estimates[index] = configuration._evolve_alpha(estimates[index], origin, target, nf)
            else:
                from betafn._analysis_engine.theory.msbar import MSbarRunning
                for index, nf in ((3, 4), (4, 5)):
                    estimates[index] = MSbarRunning(nf, configuration.loops,
                        rtol=configuration.rtol).evolve(estimates[index], origin, target)
        return estimates

    perturbative = []
    budget = result.budget.to_record()
    if budget.get('perturbative_diagnostics'):
        scenarios=budget['perturbative_diagnostics'].get('scenarios')
        if scenarios is not None:
            for scenario in scenarios:
                if 'plan' not in scenario:
                    raise ValueError('Perturbative plotting requires each declared scenario plan')
                perturbative.append(numerical(replace(prediction.configuration,**scenario['plan']))-mean)
        else:
            for ratio in (.5, 2.):
                perturbative.append(numerical(replace(prediction.configuration, bottom_scale_ratio=ratio))-mean)
            if prediction.configuration.loops > 1:
                perturbative.append(numerical(replace(prediction.configuration, loops=prediction.configuration.loops-1))-mean)
        # The two Lambda routes supply the same finite-order crosscheck for
        # each Lambda5 entry. Alpha5 uses the direct-route Lambda at mu_b.
        from betafn._analysis_engine.theory.msbar import MSbarRunning
        mu = prediction.configuration.bottom_scale_ratio*center[2]
        from betafn.full_strong_coupling import RunDecStrongCouplingResult
        if isinstance(prediction, RunDecStrongCouplingResult):
            direct_alpha = prediction.configuration._reported_alpha_from_lambda(mean[2],mu,5)
        else:
            direct_alpha = MSbarRunning(5, prediction.configuration.loops,
                rtol=prediction.configuration.rtol).alpha_from_lambda(mean[2], mu)
        perturbative.append(np.array([0., mean[2]-mean[1], mean[1]-mean[2], 0.,
                                      float(direct_alpha)-mean[4]]))
    pt_sd = np.max(np.abs(perturbative), axis=0) if perturbative else None
    sftx = None
    if scale_result is not None and scale_result.scale_variations:
        sftx = np.max([np.abs(numerical(prediction.configuration,
                      float(gv.mean(varied.smearing_radius_fm)))-mean)
                      for _, varied in scale_result.scale_variations], axis=0)
    rows = []
    for i, name in enumerate(names):
        terms = [term[i] for term in (sftx, pt_sd) if term is not None]
        rows.append(dict(quantity=name, mean=float(mean[i]), propagated_sd=float(np.sqrt(variance[i])),
            statistical_sd=None if statistical is None else float(np.sqrt(statistical[i])),
            other_input_sd=None if statistical is None else float(np.sqrt(max(variance[i]-statistical[i], 0.))),
            sftx_systematic=None if sftx is None else float(sftx[i]),
            perturbative_systematic=None if pt_sd is None else float(pt_sd[i]),
            assessed_systematic=None if not terms else float(np.linalg.norm(terms)),
            units='GeV' if name.startswith('lambda') else '', blinded=True))
    return rows


def _rundec_running_band(alpha5, mu_b, scales, loops, configuration=None):
    """Propagate the joint matched coupling and matching scale at fixed target scales.

    With an alpha_s-blinded configuration the curve is alpha_true(mu)+offset,
    so it ends exactly on the reported blinded alpha_s(MZ).
    """
    import rundec

    rd = rundec.CRunDec()
    if configuration is not None and getattr(configuration, 'alpha_blinding', None) is not None:
        def _exact(alpha, origin, target, nf, order):
            return configuration._evolve_alpha(alpha, origin, target, nf, loops=order)
    else:
        _exact = rd.AlphasExact
    alpha_center = float(gv.mean(alpha5))
    scale_center = float(gv.mean(mu_b))
    ha, hm = 1e-4*alpha_center, 1e-4*scale_center

    def evolve(alpha, origin, target):
        return alpha if origin == target else _exact(alpha, origin, float(target), 5, loops)

    values = []
    for target in scales:
        center = evolve(alpha_center, scale_center, target)
        da = (evolve(alpha_center+ha, scale_center, target)-evolve(alpha_center-ha, scale_center, target))/(2*ha)
        dm = (evolve(alpha_center, scale_center+hm, target)-evolve(alpha_center, scale_center-hm, target))/(2*hm)
        values.append(center + da*(alpha5-alpha_center) + dm*(mu_b-scale_center))
    return np.asarray(values, dtype=object)


def write_strong_intermediate_plots(result, output_dir, *, show=True,
                                    running_points=24, figure_writer=None,
                                    scale_result=None, input_components=()):
    """Plot the live toolkit handoff, bottom matching, running, and error budget.

    The plotting code neither changes the fit nor unblinds Lambda or alpha_s.
    Systematic envelopes remain separate from the propagated GVar band.
    """
    from IPython.display import display
    import matplotlib.pyplot as plt
    from betafn._analysis_engine.strong_coupling.analysis import StrongCouplingAnalysisResult
    from betafn._analysis_engine.theory.msbar import MSbarRunning

    if not isinstance(result, StrongCouplingAnalysisResult):
        raise TypeError('Expected a live toolkit StrongCouplingAnalysisResult')
    if not isinstance(running_points, int) or running_points < 3:
        raise ValueError('running_points must be an integer at least 3')
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    prediction = result.prediction
    inputs = prediction.inputs
    figures = {}
    presentation = figure_writer is not None

    def save(name, figure, *, blinded=True):
        if figure_writer is not None:
            figure_writer(figure, name, blinded=blinded)
            figures[name] = root / f'{name}.pdf'
            return
        if blinded:
            figure.text(.5, .5, 'BLINDED', rotation=25, ha='center', va='center',
                        fontsize=48, color='0.7', alpha=.18)
        for ext in ('pdf', 'png'):
            figure.savefig(root / f'{name}.{ext}', bbox_inches='tight',
                           dpi=300 if ext == 'png' else None)
        if show:
            display(figure)
        plt.close(figure)
        figures[name] = root / f'{name}.pdf'

    # The full five-input covariance, including the Lambda--radius cross term.
    covariance = np.asarray(inputs.to_record()['covariance'], dtype=float)
    scale = np.sqrt(np.maximum(np.diag(covariance), 0.))
    denominator = np.outer(scale, scale)
    correlation = np.divide(covariance, denominator, out=np.zeros_like(covariance),
                            where=denominator > 0)
    np.fill_diagonal(correlation, np.where(scale > 0, 1., 0.))
    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(correlation, vmin=-1, vmax=1, cmap='coolwarm')
    labels = ('radius Lambda', 'radius [fm]', 'm_b(m_b)', 'M_Z', 'Gamma_Z')
    if presentation:
        labels = (r'$\sqrt{8t_0}\,\Lambda_{\overline{\mathrm{MS}}}^{(4)}$',
                  r'$\sqrt{8t_0}$ [fm]', r'$m_b(m_b)$', r'$M_Z$', r'$\Gamma_Z$')
    ax.set_xticks(range(5), labels, rotation=30, ha='right')
    ax.set_yticks(range(5), labels)
    fig.colorbar(image, ax=ax, label='Input correlation')
    fig.tight_layout()
    save('alpha5_joint_input_correlation', fig)

    # Values on either side of the bottom threshold and both Lambda routes.
    bottom_summary = _bottom_matching_summary(result, scale_result=scale_result,
                                              input_components=input_components) if presentation else None
    if bottom_summary is not None:
        (root/'alpha5_bottom_matching_values.json').write_text(json.dumps(dict(
            blinded=True, blind_id=inputs.normalization.blind_id, values=bottom_summary,
            systematic_assessment_complete=False,
            included_systematics=['SFTX renormalization scale', 'perturbative matching scale, order and route'],
            uncertainty='Propagated joint inputs; statistical split only from a complete input source partition. '
                        'Assessed systematic = quadrature of SFTX and perturbative envelopes. '
                        'Additional upstream model and calibration systematics remain conditional.'), indent=2)+'\n')
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), layout='constrained') if presentation else plt.subplots(1, 2, figsize=(12, 5))
    groups = (
        (axes[0], ('lambda4_gev', 'lambda5_coupling_gev', 'lambda5_direct_gev'),
         (r'$\Lambda^{(4)}_{\overline{\mathrm{MS}}}$',
          r'$\Lambda^{(5)}_{\overline{\mathrm{MS}}}$ (coupling route)',
          r'$\Lambda^{(5)}_{\overline{\mathrm{MS}}}$ (direct route)'), 'GeV'),
        (axes[1], ('alpha4_at_threshold', 'alpha5_at_threshold'),
         (r'$\alpha_s^{(4)}(\mu_b)$', r'$\alpha_s^{(5)}(\mu_b)$'), ''),
    )
    for panel, (ax, names, labels, unit) in enumerate(groups):
        y = np.arange(len(names))
        if presentation:
            rows = [next(r for r in bottom_summary if r['quantity'] == name) for name in names]
            means = np.array([r['mean'] for r in rows])
            errors = np.array([r['propagated_sd'] for r in rows])
            systematic = np.array([r['assessed_systematic'] or 0. for r in rows])
            combined = np.hypot(errors, systematic)
            ax.errorbar(means, y, xerr=combined, fmt='none', ecolor='#86a4bf', elinewidth=5,
                        alpha=.65, label='Propagated + assessed systematic')
            ax.errorbar(means, y, xerr=errors, fmt='o', capsize=4, color='#003366',
                        label='Propagated inputs')
            low, high = float(min(means-combined)), float(max(means+combined))
            span = max(high-low, .1*abs(float(means.mean())))
            ax.set_xlim(low-.18*span, high+.18*span)
            for row, yy in zip(rows, y):
                positive_errors = [error for error in (row['propagated_sd'],row['assessed_systematic'])
                                   if error is not None and error > 0]
                decimals = max(3, int(1-np.floor(np.log10(min(positive_errors))))) if positive_errors else 5
                center_text = f"{row['mean']:.{decimals}f}"
                input_digits = round(row['propagated_sd']*10**decimals)
                systematic_digits = ('?' if row['assessed_systematic'] is None
                                     else str(round(row['assessed_systematic']*10**decimals)))
                label = f'{center_text}({input_digits})({systematic_digits})'
                left = row['mean'] <= (low+high)/2
                ax.annotate(label,(row['mean'],yy),xytext=(6 if left else -6,12),
                            textcoords='offset points',ha='left' if left else 'right',
                            va='bottom',fontsize=16)
            ax.set_ylim(len(names)+.2 if panel==1 else len(names)-.55, -.65)
        else:
            values = np.asarray([prediction.value(name).value for name in names], dtype=object)
            ax.errorbar(gv.mean(values), y, xerr=marginal_sd(values), fmt='o', capsize=3,
                        color='#003366')
        ax.set_yticks(y, labels)
        if not presentation:
            ax.invert_yaxis()
        if presentation:
            ax.set_xlabel((r'$\Lambda_{\overline{\mathrm{MS}}}$ [GeV]' if panel == 0
                           else r'$\alpha_s(\mu_b)$'), fontsize=16)
            ax.tick_params(axis='both', labelsize=13)
        else:
            ax.set_xlabel(('Blinded value ' + unit).strip())
        ax.grid(axis='x', alpha=.25)
    if presentation:
        axes[1].legend(*axes[0].get_legend_handles_labels(), loc='lower right',
                       frameon=False, fontsize=12)
    else:
        fig.tight_layout()
    save('alpha5_bottom_matching', fig)

    # Use the same running backend as the final prediction. The conventional
    # M_Z point is independently evolved from the matched threshold coupling.
    mu_b = prediction.configuration.bottom_scale_ratio * inputs.bottom_mass_gev
    mu = np.geomspace(float(gv.mean(mu_b)), float(gv.mean(inputs.z_mass_gev)),
                      running_points)
    alpha5 = prediction.value('alpha5_at_threshold').value
    from betafn.full_strong_coupling import RunDecStrongCouplingResult
    if isinstance(prediction, RunDecStrongCouplingResult):
        running = _rundec_running_band(alpha5, mu_b, mu, prediction.configuration.loops,
                                       prediction.configuration)
        endpoint_label = (r'$\alpha_s^{(5)}(M_Z)$' if presentation
                          else r'$\alpha_s^{(5)}(M_Z)$, RunDec endpoint')
    else:
        high = MSbarRunning(5, prediction.configuration.loops,
                           rtol=prediction.configuration.rtol)
        running = np.asarray([high.evolve(alpha5, mu_b, scale) for scale in mu], dtype=object)
        endpoint_label = r'$\alpha_s^{(5)}(M_Z)$, evolved endpoint'
    mean, sd = np.asarray(gv.mean(running), float), np.asarray(marginal_sd(running), float)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(mu, mean, color='#003366', label=r'$N_f=5$ running')
    ax.fill_between(mu, mean-sd, mean+sd, color='#003366', alpha=.18,
                    label='Propagated input uncertainty')
    endpoint_scale = float(gv.mean(inputs.z_mass_gev))
    endpoint_mean = float(gv.mean(prediction.alpha_s_mz.value))
    endpoint_sd = float(marginal_sd(prediction.alpha_s_mz.value))
    if presentation:
        endpoint_budget = result.budget.to_record()
        if (not np.isclose(endpoint_budget['mean'], endpoint_mean, rtol=1e-10, atol=1e-14)
                or not np.isclose(endpoint_budget['input_sd'], endpoint_sd, rtol=2e-6, atol=1e-14)):
            raise ValueError('Running-plot endpoint and error budget belong to different results')
        systematic_sd = np.linalg.norm([item['magnitude'] for item in endpoint_budget['systematic_estimates']])
        ax.errorbar([endpoint_scale], [endpoint_mean],
                    yerr=[np.hypot(endpoint_sd, systematic_sd)], fmt='none',
                    ecolor='#d38b8b', elinewidth=5, alpha=.65, zorder=4)
        positive = [s for s in (endpoint_sd, systematic_sd) if s > 0]
        decimals = max(3, int(1-np.floor(np.log10(min(positive))))) if positive else 5
        estimate = (f'{endpoint_mean:.{decimals}f}'
                    f'({round(endpoint_sd*10**decimals)})({round(systematic_sd*10**decimals)})')
        if not endpoint_budget['systematic_estimates']:
            estimate = f'{endpoint_mean:.{decimals}f}({round(endpoint_sd*10**decimals)})(?)'
        ax.annotate(r'$\alpha_s^{(5)}(M_Z)=$'+'\n'+estimate,
                    xy=(endpoint_scale, endpoint_mean), xytext=(.97, .57),
                    textcoords='axes fraction', ha='right', va='center', fontsize=17,
                    color='#8c2020', arrowprops=dict(arrowstyle='->', color='#8c2020', lw=1.2),
                    zorder=6)
    ax.errorbar([endpoint_scale], [endpoint_mean], yerr=[endpoint_sd],
                fmt='o', color='#b22222', capsize=3,
                label=endpoint_label)
    ax.set(xscale='log', xlabel=r'$\mu$ [GeV]', ylabel=r'$\alpha_s^{(5)}(\mu)$')
    if presentation:
        ax.set_xlim(mu[0]*.9, endpoint_scale*1.16)
        ax.axvline(mu[0], color='0.3', ls='--', lw=1.5,
                   label=rf'Bottom threshold ($\mu_b={mu[0]:.4g}$ GeV)')
    ax.legend(frameon=False,loc='upper right' if presentation else 'best')
    ax.grid(alpha=.25)
    fig.tight_layout()
    save('alpha5_running_to_mz', fig)

    # Signed covariance terms can be negative; systematic envelopes are not
    # added to the live propagated GVar as fictitious independent samples.
    budget = result.budget.to_record()
    terms = budget['input_terms']
    systematics = budget['systematic_estimates']
    fig, axes = plt.subplots(1, 2, figsize=(13, max(5, .55*len(terms)+1)))
    y = np.arange(len(terms))
    axes[0].barh(y, [row['percent'] for row in terms],
                 color=['#b22222' if row['percent'] < 0 else '#003366' for row in terms])
    budget_labels = {
        'blinded_radius_lambda_msbar': r'$\sqrt{8t_0}\,\Lambda_{\overline{\mathrm{MS}}}^{(4)}$',
        'smearing_radius_fm': r'$\sqrt{8t_0}$',
        'bottom_msbar_mass_at_itself_gev': r'$m_b(m_b)$',
        'z_conventional_mass_gev': r'$M_Z$',
        'z_width_gev': r'$\Gamma_Z$',
    }
    term_labels = [row['name'].replace('_', ' ') for row in terms]
    if presentation:
        term_labels = [budget_labels.get(row['name'], 'Lambda–scale covariance'
                       if row['name'].startswith('covariance:') else label)
                       for row, label in zip(terms, term_labels)]
    axes[0].set_yticks(y, term_labels, fontsize=12 if presentation else 8)
    axes[0].invert_yaxis()
    if presentation:
        from matplotlib.ticker import MaxNLocator

        axes[0].set_xlabel('Signed input variance share (%)', fontsize=15)
        axes[1].set_xlabel(r'$|\Delta\alpha_s^{(5)}(M_Z)|$', fontsize=15)
        for ax in axes:
            ax.tick_params(axis='x', labelsize=12)
        axes[1].xaxis.set_major_locator(MaxNLocator(nbins=5))
        axes[1].ticklabel_format(axis='x', style='sci', scilimits=(0, 0), useMathText=True)
    else:
        axes[0].set_xlabel('Signed share of propagated input variance (%)')
        axes[1].set_xlabel(r'Separate absolute $\alpha_s^{(5)}(M_Z)$ estimate')
    axes[0].axvline(0, color='0.5', lw=.8)
    axes[1].barh(np.arange(len(systematics)),
                 [row['magnitude'] for row in systematics], color='#228b22')
    systematic_labels = [row['name'] for row in systematics]
    if presentation:
        from textwrap import fill

        systematic_labels = [fill(label[:1].upper()+label[1:], width=17)
                             for label in systematic_labels]
    axes[1].set_yticks(np.arange(len(systematics)), systematic_labels,
                       fontsize=12 if presentation else 9)
    axes[1].invert_yaxis()
    if presentation:
        fig.set_layout_engine('constrained', w_pad=.12, wspace=.09)
    else:
        fig.tight_layout()
    save('alpha5_error_budget', fig)

    if result.scale_shifts:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        xi, shifts = zip(*result.scale_shifts)
        ax.plot(xi, shifts, 'o-', color='#b22222')
        ax.axhline(0, color='0.5', lw=.8)
        ax.set(xlabel=r'SFTX scale factor $\xi$',
               ylabel=(r'$\Delta\alpha_s^{(5)}(M_Z)$' if presentation
                       else r'Shift in blinded $\alpha_s^{(5)}(M_Z)$'))
        fig.tight_layout()
        save('alpha5_sftx_scale_shifts', fig)

    return figures
