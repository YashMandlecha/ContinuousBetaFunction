"""Opt-in bridge from a live compactified continuum to its chiral-scale analysis.

The physical projection is an explicit input. The verified massive-energy
coefficient table is bundled, with an optional explicit-table override. A
raw-flow archive must be jointly reconstructed with local scale setting before
it can replace the correlated tree-normalized Symanzik/Symanzik projection.
"""
from dataclasses import replace
from itertools import product
from pathlib import Path
import hashlib
import json


def make_chiral_analysis(*, projection_npz, projection_json, candidate_specs,
                         model_priors, reference_spec=None, average=True,
                         coefficient_table=None, coefficient_degree=5,
                         coefficient_sha256=None, minimum_residual_dof=0,
                         physical_weight_shrinkage=None, scale_variations=(),
                         shrinkage_sensitivity=(), region='all', flow='wilson',
                         observable='c', beta_extension=None, workers=1,
                         verbosity=1):
    """Construct the reference calculation without running an expensive fit.

    Each candidate is a complete ChiralScalePlan keyword dictionary.  The
    reference plan declares the common likelihood support for BAIC; it is not
    fitted as an extra candidate unless also listed in candidate_specs.
    """
    from betafn._analysis_engine.chiral_scale import (
        ChiralScaleAnalysis, ChiralScaleModelAverage, ChiralScalePlan,
        EnergyCoefficients, PhysicalFlowProjection,
    )

    archive, metadata = Path(projection_npz), Path(projection_json)
    missing = [str(p) for p in (archive, metadata) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            'Chiral-scale physical projection missing: ' + ', '.join(missing)
            + '. Supply the audited tree-normalized Symanzik/Symanzik '
              'physical-channels.npz and .json; a raw ZIP is not itself a joint physical projection.'
        )
    if not candidate_specs or len(candidate_specs) != len(model_priors):
        raise ValueError('Declare one positive model prior per chiral-scale candidate')
    if not average and len(candidate_specs) != 1:
        raise ValueError('With chiral-scale BMA disabled, select exactly one candidate')
    plans = tuple(ChiralScalePlan(**dict(spec)) for spec in candidate_specs)
    reference = ChiralScalePlan(**dict(reference_spec)) if reference_spec is not None else plans[0]
    coefficients = None
    if coefficient_table is None and any(plan.mass_order == 2 for plan in (*plans, reference)):
        from importlib import resources
        from betafn._analysis_engine.theory.flow_energy import HARLANDER_MASON_SHA256
        if coefficient_sha256 is not None and coefficient_sha256 != HARLANDER_MASON_SHA256:
            raise ValueError('Requested coefficient digest differs from the bundled author table')
        if coefficient_degree == 5:
            coefficients = EnergyCoefficients.bundled()
        else:
            resource = resources.files('betafn._analysis_engine.theory').joinpath(
                'harlander_mason', 'massive_flow_coefficients.py')
            with resources.as_file(resource) as path:
                coefficients = EnergyCoefficients.from_file(
                    path, degree=coefficient_degree, expected_sha256=HARLANDER_MASON_SHA256)
    elif coefficient_table is not None:
        path = Path(coefficient_table)
        if not path.is_file():
            raise FileNotFoundError(f'Author energy coefficient table missing: {path}')
        coefficients = EnergyCoefficients.from_file(
            path, degree=coefficient_degree, expected_sha256=coefficient_sha256)
    model = ChiralScaleModelAverage(
        plans=plans, prior_probabilities=tuple(model_priors),
        reference_plan=reference, minimum_residual_dof=minimum_residual_dof,
        physical_weight_shrinkage=physical_weight_shrinkage,
    )
    return ChiralScaleAnalysis(
        data=PhysicalFlowProjection(archive, metadata), model=model,
        coefficients=coefficients, scale_variations=tuple(scale_variations),
        shrinkage_sensitivity=tuple(shrinkage_sensitivity), region=region,
        flow=flow, observable=observable, beta_extension=beta_extension,
        workers=workers, verbosity=verbosity,
    )


def write_chiral_outputs(result, output_dir):
    """Save conditional fit and BAIC evidence without calling it exact evidence."""
    import gvar as gv
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    record = result.central.to_record()
    (root / 'chiral_scale_model_average.json').write_text(
        json.dumps(record, indent=2, allow_nan=False) + '\n')
    # Keep the central average and separate scale scenarios in one plotting record.
    # Downstream alpha_s must still consume the live result, never this JSON.
    result.save(root / 'chiral_scale_analysis.json')
    rows = []
    for index, (member, weight, prior, score) in enumerate(zip(
            result.central.members, result.central.weights,
            result.central.prior_probabilities, result.central.weight_evidence)):
        t0=record['members'][index]['t0_fm2']
        rows.append(dict(index=index, plan=member.plan.__dict__,
                         prior_probability=float(prior), weight=float(weight),
                         criterion=score.criterion.value, score=float(score.score),
                         t0_fm2=str(gv.gvar_factory()(t0['mean'][0],t0['sdev'][0])),
                         fit_quality=float(member.diagnostics.quality),
                         residual_dof=int(member.diagnostics.residual_dof)))
    (root / 'chiral_scale_candidates.json').write_text(
        json.dumps(rows, indent=2, default=str, allow_nan=False) + '\n')
    return rows


def make_chiral_slide_scan(configuration, *, workers=2):
    """Recreate the slide's 27 candidates on the notebook's physical inputs."""
    reference = replace(
        configuration.model.reference_plan,
        low_fm2=.008, high_fm2=.020, spacings=4, xi=2.,
        cutoff='free2log2', cutoff_degree=3, power_family='D4mixD6',
        mass_order=2, wilson_order=2, allow_asymptotic_operators=True,
    )
    cutoffs = (('free', 2), ('free2log1', 3), ('free2log2', 3))
    families = ('D4mix', 'D4mixD6', 'D4mixD6D8')
    plans = tuple(
        replace(reference, low_fm2=low, cutoff=cutoff, cutoff_degree=degree, power_family=family)
        for low, (cutoff, degree), family in product((.008, .012, .016), cutoffs, families)
    )
    model = replace(configuration.model, plans=plans, reference_plan=reference,
                    prior_probabilities=(1.,)*len(plans), minimum_residual_dof=5)
    # Reproduces the slide's grid, including its SFTX scales (1.5, 3); the production
    # analysis uses CHIRAL_SCALE_SCALE_VARIATIONS (since 19 Dec 2026: 2/sqrt(2), 2*sqrt(2)).
    return replace(configuration, model=model, scale_variations=(1.5, 3.),
                   shrinkage_sensitivity=(), workers=workers)


def compatible_chiral_result(configuration, continuum, *completed):
    """Reuse only a matching LIVE result, retaining Lambda--scale covariance.

    Worker count and verbosity may differ; all scientific settings, the actual
    projection bytes, coefficient-table identity and continuum object must match.
    A detached JSON summary is deliberately not sufficient for this handoff.
    """
    from betafn._analysis_engine.chiral_scale.analysis import ChiralScaleAnalysisResult

    def coefficients(value):
        return None if value is None else (value.degree, value.sha256)

    expected = []
    for label, path in (('physical-npz-sha256', configuration.data.archive),
                        ('physical-json-sha256', configuration.data.metadata)):
        path = Path(path)
        if not path.is_file():
            return None
        expected.append(label + ':' + hashlib.sha256(path.read_bytes()).hexdigest())
    for result in completed:
        if (not isinstance(result, ChiralScaleAnalysisResult)
                or result.continuum is not continuum or result.physical is None):
            continue
        previous = result.configuration
        if coefficients(previous.coefficients) != coefficients(configuration.coefficients):
            continue
        same = replace(previous, workers=configuration.workers,
                       verbosity=configuration.verbosity) == configuration
        if same and set(expected) <= set(result.physical.provenance):
            return result
    return None


def require_chiral_model_average(configuration, continuum, result):
    """Prevent an old single-model result from entering the final alpha stage."""
    if (len(configuration.model.plans) < 2
            or compatible_chiral_result(configuration, continuum, result) is None
            or len(result.central.members) < 2):
        raise RuntimeError(
            'The final result requires the configured live BAIC chiral-scale '
            'model average. Rerun the analysis controls and the chiral-scale '
            'calculation before the alpha_s cell; do not use a single candidate '
            'or reconstruct the scale from marginal JSON values.'
        )
    return result


def write_chiral_intermediate_plots(result, output_dir, *, show=True, usetex=True,
                                    matching_candidates=3, display_names=None):
    """Render the reference toolkit's physical matching and scale diagnostics."""
    from IPython.display import Image, display
    import matplotlib.pyplot as plt
    from betafn._analysis_engine import (ChiralScaleMatching, ChiralScaleCandidates,
                             ChiralScaleScenarios, ChiralScaleShifts, PlotStyle)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    style = PlotStyle(usetex=usetex)
    figures = {}

    def save(name, figure):
        print(f'[Chiral diagnostics] exporting {name}',flush=True)
        for ext in ('pdf', 'png'):
            figure.savefig(root / f'{name}.{ext}', bbox_inches='tight',
                           dpi=300 if ext == 'png' else None)
        if show and (display_names is None or name in display_names):
            # PlotFigure suppresses direct auto-display. Publish the PNG just
            # exported, immediately; never wait for every diagnostic to finish.
            display(Image(filename=str(root/f'{name}.png')))
        plt.close(figure)
        figures[name] = root / f'{name}.pdf'

    print('[Chiral diagnostics] rendering matching curves from completed fits',flush=True)
    matching = ChiralScaleMatching(
        source=result, candidates=min(matching_candidates, len(result.central.members))
    ).render(None, style=style, legend=True)
    for index, figure in enumerate(matching.figures.values(), start=1):
        save(f'chiral_physical_matching_candidate_{index}', figure)
    print('[Chiral diagnostics] rendering candidate comparison',flush=True)
    save('chiral_t0_candidates', ChiralScaleCandidates(source=result).render(
        None, style=style, legend=True))
    print('[Chiral diagnostics] rendering scale scenarios',flush=True)
    save('chiral_t0_scenarios', ChiralScaleScenarios(source=result).render(
        None, style=style, legend=True))
    if result.scale_variations:
        save('chiral_t0_scale_shifts', ChiralScaleShifts(source=result).render(
            None, style=style, legend=True))
    return figures


def write_chiral_quality_plot(result, output_dir, *, include_scale_variations=True,
                             limits=None, show=True, figure_writer=None):
    """Read completed candidate diagnostics only; never traverse live GVar sources.

    A model average has no single residual distribution. Each plotted Q is the
    saved candidate's projected-covariance tail probability; zero sampled hits
    are shown with a one-sided 95% binomial upper limit from its declared trials.
    """
    from dataclasses import asdict
    import numpy as np
    import pandas as pd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    root=Path(output_dir);root.mkdir(parents=True,exist_ok=True)
    limits=limits or {}
    scenarios=[('Central',result.central)]
    if include_scale_variations:
        scenarios.extend((f'xi={xi:g}',average) for xi,average in result.scale_variations)
    candidate_ids={};rows=[]
    for label,average in scenarios:
        for member,weight in zip(average.members,average.weights):
            plan=asdict(member.plan)
            key=json.dumps({k:v for k,v in plan.items() if k!='xi'},sort_keys=True,default=str)
            candidate_ids.setdefault(key,len(candidate_ids)+1)
            d=member.diagnostics
            if not np.isfinite([d.loss,d.expected_loss,d.quality,d.quality_mc_error]).all() or d.expected_loss<=0:
                raise ValueError('Invalid stored chiral-scale fit-quality diagnostics')
            trials=int(member.plan.quality_trials)
            if not 0<=d.quality<=1 or d.quality_mc_error<0 or trials<=0:
                raise ValueError('Invalid stored chiral-scale Q or Monte Carlo trial count')
            rows.append(dict(candidate=candidate_ids[key],scenario=label,xi=float(member.plan.xi),
                weight=float(weight),loss=float(d.loss),expected_loss=float(d.expected_loss),
                loss_over_expected=float(d.loss/d.expected_loss),residual_dof=int(d.residual_dof),
                q_percent=100*float(d.quality),q_mc_error_percent=100*float(d.quality_mc_error),
                q_upper95_percent=float(-100*np.expm1(np.log(.05)/trials)) if d.quality==0 else None,
                q_trials=trials,converged=bool(d.converged),at_boundary=bool(d.at_boundary),
                plan=plan))
    if not rows:raise ValueError('No completed chiral-scale candidate diagnostics are available')
    data=pd.DataFrame(rows)
    data.drop(columns='plan').to_csv(root/'chiral_t0_fit_quality.csv',index=False)
    (root/'chiral_t0_fit_quality.txt').write_text(data.drop(columns='plan').to_string(index=False)+'\n')
    from .run_records import atomic
    atomic(root/'chiral_t0_fit_quality.json',dict(candidates=rows,
        model_average_has_single_q=False,refitted=False,
        q_error_definition='Monte Carlo sampling standard error of the quality estimate, not the t0 uncertainty.',
        policy='Saved candidate-level projected-covariance Q; no naive chi-square p-value or Q of an average.'))
    with mpl.rc_context({'text.usetex':False}):
        fig,axes=plt.subplots(1,2,figsize=(max(12,.6*len(candidate_ids)+3),5.5),layout='constrained')
        colors=('#003366','#4477AA','#CC6677','#228833')
        offsets=np.linspace(-.22,.22,len(scenarios)) if len(scenarios)>1 else [0.]
        for index,(label,_) in enumerate(scenarios):
            block=data[data.scenario==label];color=colors[index%len(colors)]
            x=block.candidate.to_numpy(float)+offsets[index]
            axes[0].plot(x,block.loss_over_expected,('o','s','^','D')[index%4],color=color,
                         label=rf'$\xi={block.xi.iloc[0]:g}$'+(' (central)' if index==0 else ''),ms=5)
            for position,row in zip(x,block.itertuples()):
                if row.q_percent==0:
                    axes[1].errorbar(position,row.q_upper95_percent,yerr=.25*row.q_upper95_percent,
                                     uplims=True,fmt='v',color=color,capsize=2)
                else:
                    axes[1].errorbar(position,row.q_percent,yerr=row.q_mc_error_percent,
                                     fmt=('o','s','^','D')[index%4],color=color,capsize=2,ms=5)
        axes[0].axhline(1,color='.5',ls='--',lw=1)
        axes[0].set_ylabel('Loss / expected loss',fontsize=17)
        axes[1].set_ylabel(r'Fit quality $Q$ (%)',fontsize=17)
        axes[1].set_ylim(0,100)
        for ax,name in zip(axes,('loss_over_expected','quality_percent')):
            ax.set_xticks(range(1,len(candidate_ids)+1))
            ax.set_xlabel('Fit candidate',fontsize=17)
            ax.tick_params(labelsize=12)
            if len(candidate_ids)>16:
                plt.setp(ax.get_xticklabels(),rotation=45,ha='right',rotation_mode='anchor')
            ax.grid(alpha=.22)
            if limits.get(name) is not None:ax.set_ylim(limits[name])
        fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',
                   ncol=len(scenarios),frameon=False,fontsize=14)
        if figure_writer is not None:
            figure_writer(fig,'chiral_t0_fit_quality')
        else:
            fig.text(.5,.5,'Preliminary',rotation=25,fontsize=36,color='.45',alpha=.15,ha='center')
            for extension in ('pdf','png'):
                fig.savefig(root/f'chiral_t0_fit_quality.{extension}',bbox_inches='tight',dpi=300)
            if show:
                from IPython.display import display
                display(fig)
            plt.close(fig)
    return data,root/'chiral_t0_fit_quality.pdf'
