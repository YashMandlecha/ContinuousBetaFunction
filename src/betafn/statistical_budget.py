"""Complete conditional source covariance, including within-model mixture noise.

No fit or running is repeated. BAIC probabilities and estimated input covariance
are held fixed. The source matrices must reconstruct the original covariance;
unknown physics/covariance-estimator uncertainties are never relabeled statistics.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import gvar as gv


@dataclass(frozen=True)
class PhysicalSourceCovariance:
    names: tuple
    categories: tuple
    covariances: np.ndarray
    input_mean: np.ndarray
    provenance: tuple = ()
    limitations: tuple = ()


def _close(actual, expected, message, tolerance=2e-5):
    actual, expected = np.asarray(actual, float), np.asarray(expected, float)
    scale = max(float(np.max(np.abs(expected), initial=0.)), 1e-300)
    if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=tolerance, atol=tolerance*scale):
        raise ValueError(message)


def _derivative_vector(value):
    if not isinstance(value, gv.GVar):
        return np.zeros(0, dtype=np.intp), np.zeros(0)
    d = value.internaldata[1]
    return np.asarray(d.indices(), dtype=np.intp), np.asarray(d.values(), dtype=float)


def _linear_combination_matches(value, parts, coefficients, rtol):
    """d(value) == sum_k c_k d(part_k), entry by entry, relative to the largest term.

    An exact statement about the GVar derivative vectors (linear response), so
    var(value) = c C c^T with C the joint covariance of the parts. It costs
    O(number of primaries); gvar's own variance costs O(n^2) per value, which
    is minutes for the ~1e6 ancestors of the final alpha_s.
    """
    stores = {id(v.cov) for v in (value, *parts) if isinstance(v, gv.GVar)}
    if len(stores) > 1:
        return False
    indices, terms = zip(*((i, sign*d) for (i, d), sign in
                           [(_derivative_vector(value), -1.)]
                           + [((ip, c*dp), 1.) for c, (ip, dp) in
                              zip(coefficients, map(_derivative_vector, parts))]))
    indices, terms = np.concatenate(indices), np.concatenate(terms)
    if not len(indices):
        return True
    unique, inverse = np.unique(indices, return_inverse=True)
    residual = np.zeros(len(unique))
    np.add.at(residual, inverse, terms)
    return float(np.max(np.abs(residual))) <= rtol*float(np.max(np.abs(terms)))


def _same_fluctuation(a, b):
    """True if a-b has exactly zero variance: identical derivative vectors (fast,
    exact), else the variance of a-b relative to b through the primary factors."""
    if a is b or _linear_combination_matches(a, (b,), (1.,), 1e-12):
        return True
    from ._analysis_engine.fitting.source_covariance import source_covariance
    C = source_covariance((a-b, b))
    return np.sqrt(max(C[0, 0], 0.)) <= 1e-10*max(np.sqrt(max(C[1, 1], 0.)), 1e-300)


def _psd(C, name):
    """Reject material non-PSD pieces; do not change any covariance or add noise."""
    C = np.asarray(C, float)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or not np.isfinite(C).all():
        raise ValueError(f'{name}: covariance must be finite and square')
    sd = np.sqrt(np.maximum(np.diag(C), 0.))
    scale = np.maximum(sd, np.sqrt(max(np.max(np.diag(C), initial=0.), 1e-300))*1e-12)
    R = C/scale[:, None]/scale[None, :]
    tolerance = 256*np.finfo(float).eps*max(1, len(C))*max(1., np.linalg.norm(R, ord=np.inf))
    if np.max(np.abs(R-R.T), initial=0.) > tolerance or np.linalg.eigvalsh((R+R.T)/2).min(initial=0.) < -tolerance:
        raise ValueError(f'{name}: source covariance is not positive semidefinite')
    return C


def _covariance_close(actual, expected, message):
    C=np.asarray(expected,float)
    sd=np.sqrt(np.maximum(np.diag(C),0.));sd=np.where(sd>0,sd,1.)
    _close(np.asarray(actual)/sd[:,None]/sd[None,:],C/sd[:,None]/sd[None,:],message)


def physical_projection_sources(scale, *, supplied=None):
    """Separate the projection's published w0 mode from local MC covariance.

    Under the projection's explicit zero calibration/history cross-covariance
    assumption, C_cal = C_yw C_ww^-1 C_wy and C_MC = C_yy-C_cal.
    The calibration mode is EXTERNAL, not pure Monte Carlo. Missing w0/source
    information requires an explicit audited partition, never a guessed split.
    """
    physical = scale.physical
    values = (*physical.spacings_fm, *(x for row in physical.couplings for x in row))
    from ._analysis_engine.fitting.source_covariance import source_covariance
    covariance = source_covariance(values)
    if supplied is not None:
        if not np.allclose(supplied.input_mean,gv.mean(values),rtol=1e-10,atol=1e-12):
            raise ValueError('Physical source partition belongs to different input means')
        _covariance_close(np.sum(supplied.covariances, axis=0), covariance,
               'Physical source partition does not reconstruct the projected covariance')
        if len(supplied.names) != len(supplied.categories) or len(supplied.names) != len(supplied.covariances):
            raise ValueError('Physical source partition dimensions disagree')
        for name, C in zip(supplied.names, supplied.covariances): _psd(C, name)
        return supplied
    projection = scale.configuration.data
    archive, metadata = Path(projection.archive), Path(projection.metadata)
    expected = {f'physical-npz-sha256:{hashlib.sha256(archive.read_bytes()).hexdigest()}',
                f'physical-json-sha256:{hashlib.sha256(metadata.read_bytes()).hexdigest()}'}
    if not expected <= set(physical.provenance):
        raise ValueError('Physical projection files changed after the fit; refit before budgeting')
    meta = json.loads(metadata.read_text())
    if meta.get('unknown_calibration_history_covariance') != 'set to zero conditionally; not measured':
        raise ValueError('An audited physical source partition is required for this calibration/history convention')
    with np.load(archive, allow_pickle=False) as data:
        labels = list(data['labels']); mean = data['mean']; full = data['covariance']
    if 'w0_phys_fm' not in labels:
        raise ValueError('No physical w0 calibration mode: supply an audited physical source partition')
    selected = [labels.index(n+'/a_fm') for n in physical.ensembles]
    selected += [labels.index(n+f'/{physical.convention.channel}/u/{t:g}')
                 for n in physical.ensembles for t in physical.times_fm2]
    if not np.allclose(mean[selected],gv.mean(values),rtol=1e-10,atol=1e-12):
        raise ValueError('Physical archive means do not match the fitted inputs')
    C = full[np.ix_(selected, selected)]
    _covariance_close(C, covariance, 'Physical archive covariance does not match the fitted inputs')
    w = labels.index('w0_phys_fm'); cross = full[selected, w]
    if full[w, w] <= 0: raise ValueError('Physical w0 calibration variance must be positive')
    calibration = np.outer(cross, cross)/full[w, w]
    local = C-calibration
    _psd(local, 'Physical local covariance'); _psd(calibration, 'Physical w0 calibration')
    from .processing.autocorrelation_audit import physical_projection_audit
    history_report = physical_projection_audit(metadata)
    history_limitations = (() if history_report['autocorrelation_resolved'] else
        ('Physical autocorrelation assessment remains unresolved for: '
         + ', '.join(history_report['unresolved_ensembles']) + '.',))
    return PhysicalSourceCovariance(
        ('Physical-ensemble/local-scale Monte Carlo (conditional)', 'Published physical w0 calibration'),
        ('statistical', 'external'), np.array([local, calibration]), np.asarray(gv.mean(values)),
        ('Gaussian calibration-mode partition of the supplied joint NPZ; zero unknown cross-covariance assumed.',),
        (*history_limitations,
         'Unknown calibration/history covariance was set to zero by the projection authors; not measured.',
         'The published w0 uncertainty is not split into statistical and systematic subcomponents.'))


def joint_input_source_components(normalization, scale, partition, inputs, *, physical_sources=None):
    """5x5 covariance pieces for F, sqrt(8t0), mb, MZ, GammaZ, before RunDec.

    For each source g, average the member covariance matrices, not just the
    covariance of the weighted estimator. The F-radius cross term uses the same
    live continuum in every member. Between-model variance enters only once.
    """
    from ._analysis_engine.strong_coupling import InputCovarianceComponent
    from ._analysis_engine.strong_coupling.graph import _store, _check_blocks
    from .compact_source_budget import budget_workspace, CompactSourceSpace, primary_indices
    from ._analysis_engine.lambda_parameter import LambdaScheme
    if normalization.functions is not scale.continuum:
        raise ValueError('Lambda and physical scale must share the same live continuum')
    functions = normalization.functions
    workspace = budget_workspace(partition, functions)
    F = normalization.value(LambdaScheme.MSbar).value
    _close(gv.mean(inputs.values[:2]), gv.mean([F, scale.smearing_radius_fm]), 'Wrong final inputs')
    if not _same_fluctuation(inputs.values[0], F):
        raise ValueError('Final normalization lost its live covariance')
    if not _same_fluctuation(inputs.values[1], scale.smearing_radius_fm):
        raise ValueError('Final physical radius lost its live covariance')
    members = tuple(m.t0_fm2 for m in scale.central.members)
    weights = np.asarray(scale.central.weights, float)
    _close(weights.sum(), 1., 'Model probabilities do not sum to one')
    T = float(gv.mean(scale.t0_fm2)); rprime = 4/float(gv.mean(scale.smearing_radius_fm))
    if T <= 0: raise ValueError('Nonpositive chiral reference scale')
    physical = scale.physical
    pvalues = (*physical.spacings_fm, *(x for row in physical.couplings for x in row))
    masses = tuple(scale.masses.values)
    z = functions.coordinates()
    outputs = (F, *members)
    named = (*outputs, *inputs.values[2:])
    store = _store((*named, *z, *pvalues, *masses))
    sets = {'continuum': primary_indices(z), 'physical': primary_indices(pvalues),
            'masses': primary_indices(masses)}
    sets.update({f'external/{i}': primary_indices((v,)) for i,v in enumerate(inputs.values[2:],2)})
    claimed = np.concatenate(list(sets.values()))
    if len(np.unique(claimed)) != len(claimed):
        raise ValueError('Source blocks overlap: supply an explicit joint covariance partition')
    _check_blocks(store, sets)
    if len(np.setdiff1d(primary_indices(named), claimed)):
        raise ValueError('Uncertainty outside the audited source groups')
    gz = workspace.space.responses(outputs, restrict=True)
    physical_space = CompactSourceSpace(pvalues)
    mass_space = CompactSourceSpace(masses)
    gp = physical_space.responses(outputs, restrict=True)
    gm = mass_space.responses(outputs, restrict=True)
    def mixture_piece(gradient, C):
        answer = np.zeros((5,5))
        for i, w in enumerate(weights):
            J = np.zeros((5,len(C))); J[0] = gradient[0]; J[1] = rprime*gradient[i+1]
            answer += w*(J@C@J.T)
        return (answer+answer.T)/2
    pieces = []
    kinds = {'ensemble':'statistical', 'model-prior':'model', 'model-spread':'model', 'normalization':'other'}
    for group,C in zip(partition.groups,partition.covariances):
        if group.kind not in kinds: raise ValueError(f'Unclassified continuum group {group.kind}')
        pieces.append(InputCovarianceComponent(group.label,kinds[group.kind],mixture_piece(gz,C)))
    ps = physical_projection_sources(scale,supplied=physical_sources)
    for name,category,C in zip(ps.names,ps.categories,ps.covariances):
        if category not in ('statistical','model','external','other'): raise ValueError('Unknown physical source category')
        pieces.append(InputCovarianceComponent(name,category,mixture_piece(gp,C)))
    # Keep any correlation between these external inputs together, not split.
    pieces.append(InputCovarianceComponent('Charm/strange external mass inputs','external',
                                           mixture_piece(gm,mass_space.covariance)))
    between = float(weights@((np.asarray(gv.mean(members))-T)**2))
    _close(between, scale.central.between_model_sd_fm2**2, 'Between-model variance changed')
    C = np.zeros((5,5)); C[1,1] = rprime**2*between
    pieces.append(InputCovarianceComponent('Chiral-scale between-model spread','model',C))
    for i,name in enumerate(('Bottom mass input','Z mass input','Z width input'),2):
        C=np.zeros((5,5)); C[i,i]=float(gv.var(inputs.values[i]))
        pieces.append(InputCovarianceComponent(name,'external',C))
    expected = np.asarray(inputs.to_record()['covariance'])  # exact MZ/width inputs included
    total = sum(np.asarray(p.covariance) for p in pieces)
    sd=np.sqrt(np.maximum(np.diag(expected),0.));sd=np.where(sd>0,sd,1.)
    _close(total/sd[:,None]/sd[None,:], expected/sd[:,None]/sd[None,:],
           'Source components do not reconstruct the full Lambda-radius/external covariance')
    for piece in pieces: _psd(piece.covariance,piece.name)
    return tuple(pieces), ps


def scalar_source_summary(value, components, jacobian, *, label, inputs=None):
    """Project an audited input partition; report statistics separately from priors/model/external.

    inputs: optional live GVars the jacobian refers to. If value's derivative
    vector equals sum_k jacobian_k d(inputs_k) (checked entry by entry), the
    propagated variance is jacobian C jacobian^T with C the summed components,
    which is exact and avoids gvar's O(n^2) variance of a value with ~1e6
    ancestors. Otherwise (or without inputs) gvar's own variance is used.
    """
    gradient=np.asarray(jacobian,float); rows=[]
    mean=float(gv.mean(value))
    if inputs is not None and len(inputs)==len(gradient) and _linear_combination_matches(
            value, tuple(inputs), gradient, 1e-5):
        joint=sum(np.asarray(p.covariance,float) for p in components)
        total=float(gradient@joint@gradient)
    else:
        total=float(gv.var(value))
    for p in components:
        variance=float(gradient@np.asarray(p.covariance)@gradient)
        if variance < -2e-8*max(total,1e-300): raise ValueError('Negative source variance')
        variance=max(variance,0.)
        rows.append(dict(name=p.name,category=p.category,variance=variance,
                         sd=float(np.sqrt(variance)),relative_sd_percent=100*np.sqrt(variance)/abs(mean)))
    _close(sum(row['variance'] for row in rows),total,'Final scalar source variance does not close')
    stat=sum(row['variance'] for row in rows if row['category']=='statistical')
    return dict(quantity=label,blinded=True,mean=mean,statistical_sd=float(np.sqrt(stat)),
                statistical_relative_percent=100*np.sqrt(stat)/abs(mean),propagated_sd=float(np.sqrt(total)),
                sources=rows,conditional_on_estimated_covariance_and_fixed_model_weights=True,
                variance_closure=float(sum(row['variance'] for row in rows)-total))


def covariance_estimation_interval(summary, partition):
    """Covariance-estimation dof and the Bayesian scale-mixture interval for a
    scalar summary from ``scalar_source_summary``.

    Each source row named after an ensemble group of ``partition`` carries that
    ensemble's covariance dof (pooled when cross-ensemble pooling is on); every
    other source (priors, model spread, physical projection, external inputs)
    is treated as known.  Returns None when no ensemble covariance was folded.
    """
    from .processing.covariance_uncertainty import (welch_satterthwaite, coverage_factor,
                                                    scale_mixture_interval)
    dof_by_label = {}
    for group in partition.groups:
        if group.kind == 'ensemble':
            try:
                dof_by_label[group.label] = float(dict(group.attributes).get('covariance dof', 'inf'))
            except ValueError:
                dof_by_label[group.label] = float('inf')
    variances = np.array([row['variance'] for row in summary['sources']], float)
    dofs = np.array([dof_by_label.get(row['name'], float('inf')) for row in summary['sources']], float)
    if not np.isfinite(dofs).any() or variances.sum() <= 0:
        return None
    effective = welch_satterthwaite(variances, dofs)
    return dict(effective_dof=effective if np.isfinite(effective) else 'inf',
                coverage_factor_68=coverage_factor(effective) if effective > 2 else None,
                coverage_factor_95=coverage_factor(effective, .95) if effective > 2 else None,
                bayesian_interval=scale_mixture_interval(variances, dofs),
                matched_ensemble_sources=int(np.isfinite(dofs).sum()))
