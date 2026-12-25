"""Compactified joint fits of this analysis's native infinite-volume gvars.

The numerical engine is included in this repository, with attributed upstream
source and audited local extensions. No external analysis checkout is loaded.
The original gvar ancestry passes through the projection without reconstruction.
"""
from dataclasses import dataclass
from pathlib import Path
import math
import json
import hashlib
from types import SimpleNamespace
import numpy as np
import gvar as gv


@dataclass(frozen=True)
class NativeIVDescription:
    pooling: object = None
    def report(self):
        return ('ContinuousBetaFunction native infinite-volume projection: g2 and beta fitted separately; '
                'original gvar ancestry retained; no toolkit reprocessing or redifferentiation.')


def check_exact_one_loop_assets(gf):
    """Fail before processing when the reference one-loop values are unavailable."""
    package = Path(gf.__file__).resolve().parent
    data = package / 'theory/lattice_pt/one_loop/data'
    required = ('one_loop_all_t_lw_hisq.json', 'one_loop_all_t_fast_table.npz')
    missing = [str(data / name) for name in required if not (data / name).is_file()]
    if missing:
        raise FileNotFoundError(
            'Exact one-loop cutoff needs the reference toolkit numerical artifacts; '
            'the installed checkout is missing: ' + ', '.join(missing)
        )
    artifact = data / required[0]
    table = data / required[1]
    record = json.loads(artifact.read_text())
    if not record.get('ready_for_fit', False):
        raise ValueError(f'The one-loop artifact is not marked ready for fits: {artifact}')
    with np.load(table) as contents:
        metadata = json.loads(str(contents['meta']))
    if metadata.get('artifact_sha256') != hashlib.sha256(artifact.read_bytes()).hexdigest():
        raise ValueError('The one-loop fast table was built from a different artifact')


def _exact_one_loop_processing_record(bf, gf, *, flow, operators, couplings):
    """Reconstruct correction provenance from the native processed ensembles.

    The toolkit checks this record before using its one-loop lattice artifact.
    Never label a merely finite-volume-corrected or differently discretized
    dataset as tree-level normalized.
    """
    process = getattr(bf, '_process_config', None)
    if process is None or process.correction not in ('tln', 'tree-level-normalization'):
        raise ValueError('Exact one-loop cutoff requires native tree-level-normalized data')
    if bf.nf != 4 or bf.gauge_action != 's' or flow != 'wilson':
        raise ValueError('Exact Nf=4 one-loop cutoff requires Symanzik gauge action and Wilson flow')
    if not operators or not set(operators) <= {'p', 'c', 's'}:
        raise ValueError('Exact one-loop cutoff supports only plaquette, clover and Symanzik operators')
    if not set(operators) <= set(bf.os):
        raise ValueError('One-loop cutoff operators must have been processed by the native analysis')
    if 's' in operators:
        combination = (process.combine or {}).get('s', {})
        if set(combination) != {'p', 's'} or not np.isclose(combination['p'], 5/3) or not np.isclose(combination['s'], -2/3):
            raise ValueError('Exact one-loop cutoff requires the raw 5/3 plaquette - 2/3 rectangle Symanzik energy')
    if not getattr(bf, 'data', None) or not getattr(bf, 'avg_data', None):
        raise ValueError('Exact one-loop cutoff requires the live native processing record')
    ensembles = []
    for coupling in couplings:
        if coupling not in bf.data or coupling not in bf.avg_data:
            raise ValueError(f'Missing processed ensemble provenance for {coupling}')
        for volume, masses in bf.data[coupling].items():
            for mass in masses:
                try:
                    processed = bf.avg_data[coupling][volume][mass][flow]
                except KeyError as error:
                    raise ValueError(f'Missing processed {flow} channel for {coupling}/{volume}/{mass}') from error
                channels = []
                for op in operators:
                    if f'g2_{op}' not in processed or f'beta_{op}' not in processed:
                        raise ValueError(f'Missing processed {op} coupling/beta for {coupling}/{volume}/{mass}')
                    evidence = gf.CorrectionEvidence(
                        method='finite-lattice-tree-level-normalization',
                        source='betafn.processing.tln.delta_tln (native processing)',
                        volume=volume, flow_action=flow, gauge_action=bf.gauge_action,
                        energy_density_operator=op, flow_time_units='t/a^2',
                        interpolation_spacing=0.01,
                        implementation_notes=('native normalization applied before beta differentiation',),
                    )
                    channels.append(SimpleNamespace(flow=flow, observable=op, correction=evidence))
                ensembles.append(SimpleNamespace(key=(coupling, volume, mass), channels=tuple(channels)))
    if not ensembles:
        raise ValueError('No processed ensembles support the exact one-loop cutoff')
    return SimpleNamespace(source=SimpleNamespace(ensembles=tuple(ensembles)))


def _scaled(value, factor):
    """mean + S (value - mean): linear, keeps every correlation, variance x S^2."""
    return value if factor == 1 else gv.mean(value) + factor * (value - gv.mean(value))


def project_native_iv(bf, gf, *, flow, operators, couplings, exact_one_loop_cutoff=False,
                      input_scale=None):
    """Translate values only. Never infer/rebuild covariance from marginal errors.

    ``input_scale``: optional {operator: S} (or one float) Birge factor >= 1
    applied linearly to every IV g2 and beta of that operator (joint-fit
    second pass, see ``run_joint_analysis(birge_second_pass=True)``).
    """
    if input_scale is None:
        input_scale = {}
    elif not isinstance(input_scale, dict):
        input_scale = {op: float(input_scale) for op in operators}
    if any(not np.isfinite(v) or v < 1 for v in input_scale.values()):
        raise ValueError('Joint input scale factors must be finite and >= 1')
    from betafn._analysis_engine.stages.differentiation import DerivativePoint, DerivativeResult
    class NativeIVProjection(gf.InfiniteVolumeResult):
        def report(self):
            return self.configuration.report()
    trajectories=[]
    for coupling in couplings:
        if coupling not in bf.iv_fits:
            raise ValueError(f'Missing native infinite-volume coupling {coupling}')
        channels=[]
        for op in operators:
            g=bf.iv_fits[coupling]['g2'][flow][op]
            b=bf.iv_fits[coupling]['beta'][flow][op]
            factor=float(input_scale.get(op,1.))
            gm={float(t):_scaled(bf.infinite_volume.model.evaluate(0.,p),factor) for t,p in g.items()}
            bm={float(t):_scaled(bf.infinite_volume.model.evaluate(0.,p),factor) for t,p in b.items()}
            if len(gm)!=len(g) or len(bm)!=len(b):
                raise ValueError('Duplicate numeric IV flow times')
            times=tuple(sorted(set(gm)&set(bm)))
            if len(times)<2: raise ValueError('Insufficient common g2/beta IV times')
            # Values were differentiated upstream and then volume-extrapolated.
            # Empty stencil metadata explicitly means this adapter did not differentiate.
            derivative=DerivativeResult(tuple(DerivativePoint(t,bm[t],(),()) for t in times),())
            channels.append(gf.InfiniteVolumeChannel(flow,op,times,tuple(gm[t] for t in times),
                                                     (),(),derivative,times))
        trajectories.append(gf.InfiniteVolumeTrajectory(gf.InfiniteVolumeKey(coupling),tuple(channels)))
    provenance = (_exact_one_loop_processing_record(bf, gf, flow=flow,
                  operators=operators, couplings=couplings) if exact_one_loop_cutoff else bf)
    return NativeIVProjection(NativeIVDescription(),provenance,tuple(trajectories),())


def check_four_loop_matching(configuration, theory):
    """Every four-loop-matched continuum must carry this theory's b3^GF."""
    for model in configuration.model.models:
        continuum = getattr(model, 'continuum', model)
        if getattr(continuum, 'matching_loops', 0) == 4:
            expected = theory.four_loop_coefficient
            if expected is None or not np.isclose(continuum.four_loop_coefficient, expected, rtol=1e-12, atol=0):
                raise ValueError(f'four-loop matched model does not carry b3^GF for nf={theory.nf}; '
                                 'pass nf to make_joint_configuration')


def make_joint_configuration(gf, *, windows, degrees=(5,), pole_scales=(8.,),
                             matching_loops=3, strong_power=1, prior_mode='empirical_bayes',
                             prior_basis='hybrid', prior_width=.05, prior_decay=1.,
                             free_basis='power', prior_start=None,
                             positive_four_loop=False, empirical_bayes_decay=True,
                             hyperparameter_penalty=None, empirical_bayes_taylor=True,
                             taylor_orders=1, taylor_width=.001, taylor_decay=.5,
                             smooth_scale=.1, smooth_range=(.1,100.), smooth_ridge=1.,
                             cutoff_coupling_powers=(0,1,2), cutoff_time_powers=(1,),
                             cutoff_prior_width=None,
                             exact_one_loop_cutoff=False, one_loop_cutoff_degree=2,
                             model_averaging=False, weighting='correlated_risk',
                             time_spacing=.1, covariance='bruno_sommer', coupling_errors=True,
                             common_continuum=False, workers=1, maximum_covariance_points=1024,
                             model_priors=None, window_priors=None, time_coordinate='time',
                             explicit_models=None, checkpoint_path=None,
                             load_checkpoint=False, save_checkpoint=False,
                             flow='wilson', operators=('p','c','s'), nf=4, nc=3):
    # This route feeds the Lambda integral directly. Its universal one- and
    # two-loop coefficients must therefore remain exact even though the newer
    # compactified constructor also permits one-loop-only exploratory fits.
    if matching_loops not in (2,3,4):
        raise ValueError('matching_loops must be 2, 3 or 4 for the joint Lambda analysis')
    # matching_loops=4 also fixes b3^GF (theory/four_loop_gf.py) for this nf;
    # run_joint_analysis re-checks it against the analysed ensemble's nf.
    four_loop = None
    if matching_loops == 4:
        four_loop = gf.PerturbativeBetaFunction(nf=int(nf), nc=int(nc)).four_loop_coefficient
        if four_loop is None:
            raise ValueError(f'no four-loop GF coefficient is available for nf={nf}, nc={nc}')
        if positive_four_loop:
            raise ValueError('positive_four_loop constrains a fitted four-loop coefficient; it is fixed with matching_loops=4')
    if prior_mode not in ('none','fixed','empirical_bayes'):
        raise ValueError('prior_mode must be none, fixed, or empirical_bayes')
    if cutoff_prior_width is not None and (not np.isfinite(cutoff_prior_width) or cutoff_prior_width<=0):
        raise ValueError('cutoff_prior_width must be finite and positive')
    if covariance not in ('bruno_sommer','full'):
        raise ValueError('Toolkit covariance must be bruno_sommer or full')
    if prior_mode!='none' and covariance!='bruno_sommer':
        raise ValueError('Toolkit Gaussian-prior/EB solver requires bruno_sommer working weights')
    if hyperparameter_penalty not in (None,'gamma2'):
        raise ValueError("hyperparameter_penalty must be None or 'gamma2'")
    if hyperparameter_penalty is not None and prior_mode!='empirical_bayes':
        raise ValueError('hyperparameter_penalty applies only to prior_mode="empirical_bayes"')
    if not isinstance(empirical_bayes_taylor,bool):
        raise ValueError('empirical_bayes_taylor must be bool')
    if not empirical_bayes_taylor and (prior_mode!='empirical_bayes' or prior_basis!='hybrid'):
        raise ValueError('empirical_bayes_taylor=False applies only to the empirical-Bayes hybrid prior')
    if prior_basis=='smooth' and prior_mode!='fixed':
        raise ValueError('The toolkit supports smooth priors only as explicitly fixed priors')
    if not np.isfinite(time_spacing) or time_spacing<=0:
        raise ValueError('Positive explicit toolkit time spacing required')
    if exact_one_loop_cutoff:
        if not common_continuum:
            raise ValueError('Exact one-loop cutoff requires common_continuum=True for operator-specific artifacts')
        if tuple(cutoff_time_powers) != (1,):
            raise ValueError('Exact one-loop cutoff requires cutoff_time_powers=(1,)')
        if explicit_models is not None:
            raise ValueError('Choose the exact one-loop cutoff or explicit_models, not both')
        check_exact_one_loop_assets(gf)
    windows=tuple(tuple(map(float,w)) for w in windows)
    times=set()
    for lo,hi in windows:
        if not 0<lo<hi: raise ValueError('Invalid toolkit window')
        times.update(np.round(np.arange(lo,hi+1e-9,time_spacing),10))
        times.add(hi)
    models=[]
    for n in degrees:
        for c in pole_scales:
            kwargs=dict(degree=n,pole_scale=c,matching_loops=matching_loops,strong_power=strong_power,
                        prior_basis=prior_basis,empirical_bayes=prior_mode=='empirical_bayes',
                        free_basis=free_basis,prior_start=prior_start,
                        positive_four_loop=positive_four_loop,
                        empirical_bayes_decay=empirical_bayes_decay,
                        hyperparameter_penalty=(hyperparameter_penalty if prior_mode=='empirical_bayes' else None),
                        empirical_bayes_taylor=empirical_bayes_taylor,
                        four_loop_coefficient=four_loop)
            if prior_basis=='smooth':
                kwargs.update(smooth_scale=smooth_scale,smooth_range=smooth_range,smooth_ridge=smooth_ridge,
                              taylor_orders=taylor_orders,taylor_width=taylor_width if taylor_orders else None)
            else:
                kwargs.update(prior_width=None if prior_mode=='none' else prior_width,prior_decay=prior_decay,
                              taylor_orders=taylor_orders if prior_basis=='hybrid' else 0,
                              taylor_width=(taylor_width if prior_basis=='hybrid' and prior_mode!='none' else None),
                              taylor_decay=taylor_decay)
            continuum=gf.CompactifiedPolynomialModel(**kwargs)
            artifact = (gf.CutoffCompactified(
                degree=one_loop_cutoff_degree, level='beta', strong_power=strong_power,
                time_powers=(1,), one_loop=gf.OneLoopArtifact(4))
                if exact_one_loop_cutoff else gf.CutoffPolynomial(
                coupling_powers=tuple(cutoff_coupling_powers),time_powers=tuple(cutoff_time_powers),
                prior_widths=(None if prior_mode=='none' or cutoff_prior_width is None else (cutoff_prior_width,)*(
                    len(cutoff_coupling_powers)*len(cutoff_time_powers))),
                empirical_bayes=prior_mode=='empirical_bayes' and cutoff_prior_width is not None))
            models.append(gf.JointModel(continuum,artifact))
    if explicit_models is not None:
        models = list(build_explicit_joint_models(explicit_models))
    if not model_averaging and (len(models)!=1 or len(windows)!=1):
        raise ValueError('Without model averaging choose exactly one degree, pole scale and window')
    if weighting not in ('correlated_risk','equal'):
        raise ValueError('Toolkit averaging weights: correlated_risk or equal (not Bayesian evidence)')
    # One-member average is an exact single-model wrapper required by the public Lambda adapter.
    average=gf.JointModelAverage(tuple(models),windows=windows,weighting=(
        gf.JointWeighting.CorrelatedRisk if weighting=='correlated_risk' else gf.JointWeighting.Equal),
        model_priors=model_priors, window_priors=window_priors, time_coordinate=time_coordinate)
    return gf.JointInterpolationContinuum(model=average,
        covariance=gf.UncorrelatedFit() if covariance=='bruno_sommer' else gf.FullCovariance(),
        times=(min(w[0] for w in windows),max(w[1] for w in windows)),
        flow_times=tuple(sorted(times)),flows=(flow,),observables=tuple(operators),
        common_continuum=common_continuum,range_selection=None,
        fit=gf.InterpolationFitOptions(coupling_errors=coupling_errors),workers=workers,verbosity=1,
        maximum_covariance_points=maximum_covariance_points,
        checkpoint_path=checkpoint_path, load_checkpoint=load_checkpoint, save_checkpoint=save_checkpoint)


def build_explicit_joint_models(specifications):
    """Explicit public toolkit continuum/artifact constructors, no silent fallback.

    Nested diagnostic constraints can be supplied as live objects in the
    notebook; JSON batch configurations support the ordinary constructor fields.
    Toolkit constructors validate their physics and supported combinations.
    """
    from betafn._analysis_engine.fitting import (PolynomialModel, AdditivePerturbativeModel,
        MultiplicativePerturbativeModel, RationalModel)
    from betafn._analysis_engine.fitting.compactified import CompactifiedPolynomialModel
    from betafn._analysis_engine.fitting.gaussian_process import GaussianProcessRemainder
    from betafn._analysis_engine.fitting.joint import JointModel, CutoffPolynomial
    from betafn._analysis_engine.fitting.cutoff_rational import CutoffRational
    from betafn._analysis_engine.fitting.cutoff_compactified import CutoffCompactified
    continuum = dict(polynomial=PolynomialModel, additive=AdditivePerturbativeModel,
        multiplicative=MultiplicativePerturbativeModel, rational=RationalModel,
        compactified=CompactifiedPolynomialModel, gaussian_process=GaussianProcessRemainder)
    artifacts = dict(polynomial=CutoffPolynomial, rational=CutoffRational,
                     compactified=CutoffCompactified)
    out = []
    for spec in specifications:
        if set(spec) != {'continuum', 'artifacts'}:
            raise ValueError('Each explicit joint model needs continuum and artifacts records')
        c, a = dict(spec['continuum']), dict(spec['artifacts'])
        ck, ak = c.pop('family'), a.pop('family')
        if ck not in continuum or ak not in artifacts:
            raise ValueError('Unknown explicit continuum or artifact family')
        out.append(JointModel(continuum[ck](**c), artifacts[ak](**a)))
    if not out:
        raise ValueError('Explicit toolkit model list is empty')
    return tuple(out)


def joint_birge_factors(result):
    """Per-operator S = sqrt(max(1, loss/E[loss])) from a completed joint fit.

    loss/E[loss] is the generalized (Bruno--Sommer) statistic of each member,
    weight-averaged over model members.  For a common-continuum fit the single
    curve's factor applies to all of its operators.
    """
    factors, rows = {}, []
    for curve in result.curves:
        ratio = float(sum(w * m.evidence.quality.normalized_statistic
                          for m, w in zip(curve.members, curve.weights)))
        q = float(sum(w * m.evidence.quality.q_value for m, w in zip(curve.members, curve.weights)))
        factor = float(np.sqrt(max(1.0, ratio)))
        targets = curve.observables if curve.observable == 'common' else (curve.observable,)
        for op in targets:
            factors[op] = max(factor, factors.get(op, 1.0))
        rows.append(dict(observable=curve.observable, loss_over_expected=ratio, Q=q, scale_factor=factor))
    return factors, rows


def run_joint_analysis(bf,gf,configuration,*,flow,operators,couplings,
                       input_scale=None,birge_second_pass=False,verbosity=1):
    """Joint compactified fit.  ``birge_second_pass=True``: if loss/E[loss] > 1,
    refit once with every IV input of that operator widened by S=sqrt(loss/E[loss])
    (PDG/Birge), so that parameter, Lambda and t0 errors reflect the observed
    misfit while all correlations and the EB hyperparameter response are kept.
    The factors and the first-pass quality are attached as ``result.birge``."""
    if birge_second_pass and input_scale is not None:
        raise ValueError('Give explicit input_scale OR birge_second_pass, not both')
    if birge_second_pass:
        first = run_joint_analysis(bf,gf,configuration,flow=flow,operators=operators,couplings=couplings)
        factors, rows = joint_birge_factors(first)
        if verbosity:
            for row in rows:
                print(f"[joint Birge] {row['observable']}: loss/E[loss]={row['loss_over_expected']:.3f}, "
                      f"Q={row['Q']:.3g} -> S={row['scale_factor']:.3f}", flush=True)
        if all(f <= 1.0 for f in factors.values()):
            object.__setattr__(first, 'birge', dict(factors=factors, first_pass=rows, refit=False))
            return first
        second = run_joint_analysis(bf,gf,configuration,flow=flow,operators=operators,
                                    couplings=couplings,input_scale=factors)
        _, after = joint_birge_factors(second)
        object.__setattr__(second, 'birge', dict(factors=factors, first_pass=rows, second_pass=after, refit=True,
            note='IV inputs widened by S before refit; Q of the second pass is conditional on the inflation.'))
        return second
    theory=gf.PerturbativeBetaFunction(nf=int(bf.nf),nc=int(bf.nc))
    native=tuple(float(b)/bf.perturbative_beta_function.nrm**(k+1)
                 for k,b in enumerate(bf.perturbative_beta_function.b[:3]))
    if not np.allclose(native,theory.coefficients,rtol=1e-10,atol=1e-13):
        raise ValueError('Native and toolkit GF perturbative conventions disagree')
    check_four_loop_matching(configuration, theory)
    exact_one_loop_cutoff = any(
        isinstance(model.artifacts, gf.CutoffCompactified)
        and model.artifacts.one_loop is not None
        for model in configuration.model.models
    )
    source=project_native_iv(bf,gf,flow=flow,operators=operators,couplings=couplings,
                             exact_one_loop_cutoff=exact_one_loop_cutoff,input_scale=input_scale)
    result=configuration.run(source,theory=theory)
    expected=1 if configuration.common_continuum else len(operators)
    if result.exclusions or len(result.curves)!=expected:
        raise RuntimeError(f'Toolkit fit incomplete: {len(result.curves)}/{expected} curves, exclusions={result.exclusions}')
    return result


def native_blind_adapter():
    """Use the established CBF factor, never create a different toolkit blind."""
    from betafn._analysis_engine.lambda_parameter.blinding import PersistentBlind, BlindedValue
    from .blinding import load_lambda_blinding_factor
    class NativeBlind(PersistentBlind):
        __slots__=()
        def __init__(self): pass
        @property
        def identity(self): return 'CBF-existing-external-factor-protocol'
        def _apply_log(self,logarithm,*,scheme='GF'):
            value=gv.exp(logarithm+math.log(load_lambda_blinding_factor()))
            if not np.isfinite(float(gv.mean(value))) or not np.isfinite(float(gv.sdev(value))):
                raise ValueError('Nonfinite blinded normalization')
            return BlindedValue(value,scheme,self.identity)
    return NativeBlind()


def toolkit_lambda_results(result, *, reference_g2=8*np.pi**2/5, tolerance=1e-8,
                           functions=None, blind=None):
    from betafn._analysis_engine.lambda_parameter import ContinuumBetaFunctions, LambdaParameter, BetaCombination
    if functions is None:
        functions=ContinuumBetaFunctions.from_joint(result,uv_region='all',minimum_uv_loops=2)
    # The comparison notebook passes one existing shared PersistentBlind.
    # Other workflows retain their explicit historical CBF protocol by default.
    active_blind=native_blind_adapter() if blind is None else blind
    outputs={}
    for curve in functions.curves:
        _,flow,op=curve.key
        lo,hi=curve.measured_domain
        # The same full-range function supplies both branches; this introduces no blend change.
        transition=(lo+.25*(hi-lo),lo+.5*(hi-lo))
        plan=LambdaParameter(blind=active_blind,reference_coupling=reference_g2,
             beta=BetaCombination(ultraviolet_region='all',infrared_region='all',
                                  transition=transition,flow=flow,observable=op),tolerance=tolerance)
        outputs[op]=plan.run(functions)
    return functions,outputs


def plot_joint_continuum(result,output_root,*,show=True):
    """Native matplotlib display: no toolkit TeX style or global rc changes."""
    import matplotlib.pyplot as plt
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    for ratio in (False,True):
        fig,ax=plt.subplots(figsize=(9,6))
        for curve in result.curves:
            x=np.linspace(*curve.domain,300)
            y=curve.evaluate(x)
            if ratio:y=y/x**2
            ax.plot(x,gv.mean(y),label=curve.observable)
            ax.fill_between(x,gv.mean(y)-gv.sdev(y),gv.mean(y)+gv.sdev(y),alpha=.18)
        ax.set_xlabel(r'$g_{\mathrm{GF}}^2$')
        ax.set_ylabel(r'$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$' if ratio else r'$\beta_{\mathrm{GF}}$')
        ax.legend();fig.tight_layout()
        name='compactified_continuum_beta_over_g4' if ratio else 'compactified_continuum_beta'
        for ext in ('pdf','png'):fig.savefig(root/f'{name}.{ext}',bbox_inches='tight')
        if show:plt.show()
        plt.close(fig)
    (root/'compactified_joint_report.txt').write_text(result.report()+'\n')


def write_toolkit_lambda_outputs(results, output_root, *, show_msbar=False, show=True,
                                figure_hook=None, operator_colors=None, operator_labels=None):
    """Export blinded normalizations and blind-invariant partial errors only."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from betafn._analysis_engine.lambda_parameter import LambdaScheme
    from betafn._analysis_engine.lambda_parameter.api import LambdaResult
    from .blinding import add_blinded_watermark
    from .plot_moments import integrand_moments
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    rows,budgets=[],[]
    fig,ax=plt.subplots(figsize=(9,6))
    for op,result in results.items():
        if not hasattr(result,'marginal_stats'):
            # An interrupted notebook may retain an instance of the pre-reload
            # class. Reuse its exact scientific objects in a display-only view;
            # no integration, fit, blinding or covariance reconstruction occurs.
            from dataclasses import fields
            result=LambdaResult(**{f.name:getattr(result,f.name) for f in fields(LambdaResult)})
        result.save(root/f'compactified_lambda_{op}_blinded.json')
        for scheme in (LambdaScheme.GradientFlow,LambdaScheme.MSbar):
            mean,sd=result.marginal_stats(scheme)
            rows.append(dict(operator=op,scheme=scheme.value,mean=mean,
                             sdev=sd,blinded=True,
                             blind_id=result.gradient_flow.blind_id))
        x=np.linspace(0,result.reference_coupling,401)
        # Toolkit integrates one half of the requested regularized quantity.
        mean,sd=integrand_moments(result,x,cumulative=False)
        color=operator_colors.get(op) if operator_colors else None
        label=operator_labels.get(op,op) if operator_labels else op
        ax.plot(x,mean,label=label,color=color)
        ax.fill_between(x,mean-sd,mean+sd,alpha=.15,color=color)
        for j,region in enumerate(result.regions):
            budgets.append(dict(operator=op,lower=region.lower,upper=region.upper,
                partial_error_percent=100*np.sqrt(result.regional_covariance[j,j]),
                total_relative_percent=100*result.fractional_error))
    ax.set_xlabel(r'$g_{\mathrm{GF}}^2$')
    ax.set_ylabel(r'$1/\beta(g^2)+1/[b_0(g^2)^2]-b_1/(b_0^2g^2)$')
    ax.legend();fig.tight_layout()
    if figure_hook is not None:figure_hook(fig,figure_name='compactified_lambda_regular_integrand')
    for ext in ('pdf','png'):fig.savefig(root/f'compactified_lambda_regular_integrand.{ext}',bbox_inches='tight')
    if show:plt.show()
    plt.close(fig)
    table=pd.DataFrame(rows);table.to_csv(root/'compactified_lambda_blinded.csv',index=False)
    pd.DataFrame(budgets).to_csv(root/'compactified_lambda_partial_errors.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,5))
    for scheme in (LambdaScheme.GradientFlow,LambdaScheme.MSbar):
        if scheme==LambdaScheme.MSbar and not show_msbar:continue
        data=table[table.scheme==scheme.value]
        if operator_colors:
            for _,row in data.iterrows():
                label=operator_labels.get(row.operator,row.operator) if operator_labels else row.operator
                ax.errorbar(row.operator,row['mean'],yerr=row.sdev,
                            fmt='s' if scheme==LambdaScheme.MSbar else 'o',
                            color=operator_colors.get(row.operator),label=f'{label} ({scheme.value})')
        else:
            ax.errorbar(data.operator,data['mean'],yerr=data.sdev,fmt='o',label=scheme.value)
    ax.set_ylabel(r'$\sqrt{8t_0}\Lambda$ (blinded)');ax.legend()
    add_blinded_watermark(fig);fig.tight_layout()
    if figure_hook is not None:figure_hook(fig,figure_name='compactified_lambda_blinded')
    for ext in ('pdf','png'):fig.savefig(root/f'compactified_lambda_blinded.{ext}',bbox_inches='tight')
    if show:plt.show()
    plt.close(fig)
    return table
