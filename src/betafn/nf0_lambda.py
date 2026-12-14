"""Explicitly unblinded Nf=0 reporting only; no change to the Nf=4 blind."""
import numpy as np
import gvar as gv
from .lambda_analysis import continuum_lambda_analysis


def require_zero_theory(pt):
    from .perturbative import PerturbativeBetaFunction
    zero=PerturbativeBetaFunction(0,3)
    if not np.allclose(pt.b,zero.b,rtol=1e-12,atol=1e-14):
        raise ValueError('Unblinded reporting is restricted to the SU(3), Nf=0 notebook')


def native_lambda_partial_errors(results_by_flow, perturbative):
    """Read the native estimator's stored two-part integral decomposition.

    Its weak integral ends at the lower UV-match boundary; the continuum
    integral includes the overlap blend. No refit, integration or independent
    reconstruction of correlated GVars is performed here. These are relative
    marginal errors on Lambda, not variance shares or an analysis-stage budget.
    """
    import pandas as pd
    require_zero_theory(perturbative)
    rows=[]
    for flow,results in results_by_flow.items():
        for (window,operator),analysis in results.items():
            estimate=analysis['estimate']
            weak=estimate['weak_regular_integral']
            continuum=estimate['continuum_regular_integral']
            value=estimate['lambda_gf_over_mu']
            total=100*float(gv.sdev(value))/abs(float(gv.mean(value)))
            reconstructed=50*float(gv.sdev(weak+continuum))
            if not np.isclose(total,reconstructed,rtol=1e-7,atol=1e-10):
                raise ValueError('Native regional integral errors do not reproduce the Lambda uncertainty')
            split=float(estimate['blend_window'][0]);reference=float(estimate['reference_g2'])
            for name,lower,upper,integral in (
                ('weak continuation',0.,split,weak),
                ('continuum including overlap',split,reference,continuum),
            ):
                rows.append(dict(flow=flow,operator=operator,
                    window=f't_{window[0]:g}_{window[1]:g}'.replace('.','p'),region=name,
                    lower=lower,upper=upper,partial_error_percent=50*float(gv.sdev(integral)),
                    total_relative_percent=total,lambda_values_blinded=False))
    if not rows:raise ValueError('No completed native Lambda results available; run the Lambda cell first')
    return pd.DataFrame(rows)


def write_zero_lambda_outputs(results, perturbative, output_root, operators,
                               operator_labels, operator_colors, *, reference_g2,
                               match_window=(0.9, 1.2), correction_powers=(3, 4),
                               integration_points=801, relative_tolerance=1e-5,
                               show_msbar=False, show=True, central_window=None,
                               output_stem='hybrid_bma', footer='hybridBMA',figure_limits=None):
    """Report every correlated window; retain private gvars only in memory."""
    from pathlib import Path
    import pandas as pd
    import matplotlib.pyplot as plt
    require_zero_theory(perturbative)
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
                if len(x)<3 or x[0]>match_window[0] or x[-1]<reference_g2 or match_window[1]>reference_g2:
                    low,high=(x[0],x[-1]) if len(x) else (np.nan,np.nan)
                    raise ValueError(
                        f'Lambda support unavailable for {operator}, window {window}: '
                        f'continuum g² range [{low:.10g}, {high:.10g}], '
                        f'UV overlap {match_window}, requested reference g²={reference_g2:.12g}. '
                        'The reference must be supported; do not extrapolate it silently. '
                        'For Fit13, inspect fit13_continuum_support.csv and the selected domain policy.')
                analysis = continuum_lambda_analysis(
                    x, average, perturbative, reference_g2=reference_g2,
                    match_window=match_window, correction_powers=correction_powers,
                    integration_points=integration_points, relative_tolerance=relative_tolerance,
                )
                private_results[(window, operator)] = analysis
                estimate = analysis['estimate']
                row = dict(window=tag, operator=operator, operator_label=operator_labels[operator],
                           g2_reference=reference_g2, lambda_values_blinded=False,
                           **analysis['relative_budget'])
                for scheme, key in [('GF', 'lambda_gf_over_mu'), ('MSbar', 'lambda_msbar_over_mu')]:
                    value = estimate[key]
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
                from .nf0_plotting import apply_limits
                apply_limits(fig,figure_limits,figure_name=name)
                for extension in ('pdf', 'png'):
                    fig.savefig(directory / f'{name}.{extension}', dpi=200, bbox_inches='tight')
                if show: plt.show()
        finally:
            plt.close(fig_beta); plt.close(fig_integrand)
        table = pd.DataFrame(window_rows)
        table.to_csv(directory / f'{output_stem}_lambda_unblinded.csv', index=False)
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for i, row in table.iterrows():
            for scheme, offset, marker in [('GF', 0., 'o')] + ([('MSbar', .15, 's')] if show_msbar else []):
                center = row[f'{normalization}_lambda_{scheme}_central']
                sd = row[f'{normalization}_lambda_{scheme}_high'] - center
                ax.errorbar(i+offset, center, yerr=sd, fmt=marker, capsize=4,
                            color=operator_colors[row.operator],
                            label=f'{row.operator_label} ({scheme})')
        ax.set_xticks(range(len(table)), table.operator_label)
        ax.set_ylabel(r'$\sqrt{8t_0}\Lambda$ (unblinded)' if normalization == 'sqrt8t0'
                      else r'$\sqrt{8t_{\rm ref}}\Lambda$ (unblinded)')
        ax.legend(frameon=False, fontsize=11)
        fig.text(.99, .01, footer, ha='right', fontsize=11)
        fig.tight_layout(rect=(0, .03, 1, 1))
        apply_limits(fig,figure_limits,figure_name=f'{output_stem}_lambda_unblinded')
        for extension in ('pdf', 'png'):
            fig.savefig(directory / f'{output_stem}_lambda_unblinded.{extension}', dpi=200, bbox_inches='tight')
            if window == central_window:
                fig.savefig(root / f'{output_stem}_lambda_unblinded.{extension}', dpi=200, bbox_inches='tight')
        if show: plt.show()
        plt.close(fig)
        rows.extend(window_rows)
    table = pd.DataFrame(rows)
    table.to_csv(root / f'{output_stem}_lambda_unblinded.csv', index=False)
    return table, private_results


def zero_toolkit_lambda_results(result, *, reference_g2=8*np.pi**2/5, tolerance=1e-8):
    """Run reference quadrature with an identity normalization, guarded to Nf=0.

    Toolkit result containers require the PersistentBlind protocol; an explicit
    identity is used here only. Never call toolkit's blinded exporter for these.
    """
    from betafn._analysis_engine.lambda_parameter import (ContinuumBetaFunctions, LambdaParameter,
        BetaCombination)
    from betafn._analysis_engine.lambda_parameter.blinding import PersistentBlind,BlindedValue
    functions=ContinuumBetaFunctions.from_joint(result,uv_region='all',minimum_uv_loops=2)
    if (functions.nf,functions.nc)!=(0,3):
        raise ValueError('Identity normalization is restricted to SU(3), Nf=0')
    class ZeroIdentity(PersistentBlind):
        __slots__=()
        def __init__(self):pass
        @property
        def identity(self):return 'NF0-EXPLICITLY-UNBLINDED'
        def _apply_log(self,logarithm,*,scheme='GF'):
            return BlindedValue(gv.exp(logarithm),scheme,self.identity)
    outputs={}
    for curve in functions.curves:
        region,flow,op=curve.key;lo,hi=curve.measured_domain
        plan=LambdaParameter(blind=ZeroIdentity(),reference_coupling=reference_g2,
            beta=BetaCombination(ultraviolet_region=region,infrared_region=region,
                transition=(lo+.25*(hi-lo),lo+.5*(hi-lo)),flow=flow,observable=op),tolerance=tolerance)
        outputs[op]=plan.run(functions)
    return functions,outputs


def write_zero_toolkit_outputs(results, output_root, *, show_msbar=True, show=True,figure_limits=None):
    """Export actual Nf=0 normalizations with no secret access or watermark."""
    from pathlib import Path
    import pandas as pd
    import matplotlib.pyplot as plt
    from betafn._analysis_engine.lambda_parameter import LambdaScheme
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    from .nf0_channels import label
    rows=[];budgets=[]
    fig,ax=plt.subplots(figsize=(9,6))
    for channel,result in results.items():
        _,flow,op=result.beta.ultraviolet.key
        channel_label=label(flow,op)
        if result.functions.nf!=0 or result.gradient_flow.blind_id!='NF0-EXPLICITLY-UNBLINDED':
            raise ValueError('Only explicitly unblinded Nf=0 results may use this exporter')
        for scheme in (LambdaScheme.GradientFlow,LambdaScheme.MSbar):
            value=result.value(scheme).value
            rows.append(dict(flow=flow,operator=op,label=channel_label,scheme=scheme.value,mean=float(gv.mean(value)),
                             sdev=float(gv.sdev(value)),blinded=False,reference_g2=result.reference_coupling))
        x=np.linspace(0,result.reference_coupling,401);y=2*result.integrand(x)
        color={'p':'tab:blue','c':'tab:orange','s':'tab:green','common':'tab:purple'}[op]
        style='-' if flow=='Zflow' else '--'
        ax.plot(x,gv.mean(y),label=channel_label,color=color,ls=style)
        ax.fill_between(x,gv.mean(y)-gv.sdev(y),gv.mean(y)+gv.sdev(y),alpha=.15,color=color)
        for j,region in enumerate(result.regions):
            budgets.append(dict(flow=flow,operator=op,lower=region.lower,upper=region.upper,
                partial_error_percent=100*np.sqrt(result.regional_covariance[j,j]),
                total_relative_percent=100*result.fractional_error))
    ax.set(xlabel=r'$g_{\rm GF}^2$',ylabel=r'$1/\beta(x)+1/(b_0x^2)-b_1/(b_0^2x)$')
    ax.legend(fontsize=10,frameon=False,ncol=2);fig.tight_layout()
    from .nf0_plotting import apply_limits
    apply_limits(fig,figure_limits,figure_name='nf0_lambda_regular_integrand')
    for ext in ('pdf','png'):fig.savefig(root/f'nf0_lambda_regular_integrand.{ext}',bbox_inches='tight')
    if show:plt.show()
    plt.close(fig)
    table=pd.DataFrame(rows);table.to_csv(root/'nf0_lambda_unblinded.csv',index=False)
    pd.DataFrame(budgets).to_csv(root/'nf0_lambda_partial_errors.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,5))
    labels=list(dict.fromkeys(table['label']))
    for scheme,offset,marker in ((LambdaScheme.GradientFlow,-.10,'o'),(LambdaScheme.MSbar,.10,'s')):
        if scheme==LambdaScheme.MSbar and not show_msbar:continue
        data=table[table.scheme==scheme.value]
        positions=[labels.index(value)+offset for value in data['label']]
        ax.errorbar(positions,data['mean'],yerr=data.sdev,fmt=marker,capsize=3,label=scheme.value)
    ax.set_xticks(range(len(labels)),labels,rotation=20,ha='right',fontsize=9)
    ax.set_ylabel(r'$\sqrt{8t_0}\Lambda$ (unblinded, $N_f=0$)');ax.legend();fig.tight_layout()
    apply_limits(fig,figure_limits,figure_name='nf0_lambda_unblinded')
    for ext in ('pdf','png'):fig.savefig(root/f'nf0_lambda_unblinded.{ext}',bbox_inches='tight')
    if show:plt.show()
    plt.close(fig)
    return table


def audit_zero_lambda(results, *, output_root=None, relative_tolerance=1e-5):
    """Independent central-value quadrature of Eq. (2), reusing fitted curves.

    scipy.quad integrates the FULL subtracted expression, not the toolkit's
    half-integrand/ODE. Two positive UV cutoffs plus the analytic endpoint test
    cancellation and convergence. This is a normalization audit, not a new
    uncertainty estimator or a refit. Explicitly unblinded Nf=0 only.
    """
    import pandas as pd
    from scipy.integrate import quad
    from .nf0_theory import zero_coefficients
    from betafn._analysis_engine.lambda_parameter import LambdaScheme
    b0,b1,b2=zero_coefficients()
    target=8*np.pi**2/5
    endpoint=b2/b0**2-b1**2/b0**3
    rows=[]
    for channel,result in results.items():
        _,flow,op=result.beta.ultraviolet.key
        if result.functions.nf!=0 or result.gradient_flow.blind_id!='NF0-EXPLICITLY-UNBLINDED':
            raise ValueError('The Lambda audit is restricted to explicitly unblinded Nf=0')
        reference=float(result.reference_coupling)
        if not np.isclose(reference,target,rtol=0,atol=1e-12):
            raise ValueError('Reference coupling is not the exact t0 threshold 8*pi^2/5')
        uv,ir=result.beta.ultraviolet,result.beta.infrared
        if uv.key!=ir.key:
            raise ValueError('This independent audit expects the same full-range curve on both branches')
        if any(getattr(member.bound.model,'matching_loops',0)<3 for member in uv.members):
            raise ValueError('This audit endpoint requires three-loop matched continuum members')

        def beta(x):
            x=np.atleast_1d(float(x))
            return float(sum(m.weight*m.central(x)[0] for m in uv.members))

        def integrand(x):
            value=beta(x)
            if value>=0:raise ValueError('Central beta crosses zero on the Lambda integration path')
            return 1/value+1/(b0*x*x)-b1/(b0*b0*x)

        prefactor=-1/(2*b0*reference)-b1/(2*b0*b0)*np.log(b0*reference)
        independent=[]
        for epsilon in (1e-3,5e-4):
            # The remaining tail approximation error is O(epsilon^2); doubling
            # resolution below verifies its effect on the final normalization.
            integral,error=quad(integrand,epsilon,reference,epsabs=1e-9,epsrel=1e-9,
                                points=[uv.measured_domain[0]],limit=250)
            integral+=endpoint*epsilon
            value=np.exp(prefactor-.5*integral)
            independent.append(value)
        estimate=float(gv.mean(result.value(LambdaScheme.GradientFlow).value))
        conversion=float(gv.mean(result.value(LambdaScheme.MSbar).value))/estimate
        difference=abs(independent[-1]/estimate-1)
        cutoff_change=abs(independent[-1]/independent[0]-1)
        rows.append(dict(flow=flow,operator=op,nf=0,reference_g2=reference,
            t0_squared_energy=3*reference/(16*np.pi**2),
            mu_definition='1/sqrt(8*t0)',integral_lower=0.,integral_upper=reference,
            integrand_limit_at_zero=endpoint,full_regular_integral=integral,
            canonical_log_prefactor=prefactor,
            sqrt8t0_lambda_GF_toolkit=estimate,
            sqrt8t0_lambda_GF_independent=independent[-1],
            lambda_MSbar_over_GF=conversion,
            sqrt8t0_lambda_MSbar_independent=conversion*independent[-1],
            relative_quadrature_difference=difference,relative_UV_cutoff_change=cutoff_change,
            audit_passed=bool(max(difference,cutoff_change)<relative_tolerance)))
    table=pd.DataFrame(rows)
    if output_root is not None:
        from pathlib import Path
        root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
        table.to_csv(root/'nf0_lambda_integral_audit.csv',index=False)
    if not table.audit_passed.all():
        raise RuntimeError('Independent Lambda quadrature did not meet the declared tolerance; inspect audit table')
    return table
