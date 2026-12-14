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
    return PhysicalSourceCovariance(
        ('Physical-ensemble/local-scale Monte Carlo (conditional)', 'Published physical w0 calibration'),
        ('statistical', 'external'), np.array([local, calibration]), np.asarray(gv.mean(values)),
        ('Gaussian calibration-mode partition of the supplied joint NPZ; zero unknown cross-covariance assumed.',),
        ('Physical autocorrelation assessment is unresolved in the supplied projection.',
         'Unknown calibration/history covariance was set to zero by the projection authors; not measured.',
         'The published w0 uncertainty is not split into statistical and systematic subcomponents.'))


def joint_input_source_components(normalization, scale, partition, inputs, *, physical_sources=None):
    """5x5 covariance pieces for F, sqrt(8t0), mb, MZ, GammaZ, before RunDec.

    For each source g, average the member covariance matrices, not just the
    covariance of the weighted estimator. The F-radius cross term uses the same
    live continuum in every member. Between-model variance enters only once.
    """
    from ._analysis_engine.strong_coupling import InputCovarianceComponent
    from ._analysis_engine.strong_coupling.graph import _Linear, _sparse, _archive_basis, _check_blocks
    from ._analysis_engine.fitting.source_covariance import source_covariance
    from ._analysis_engine.lambda_parameter import LambdaScheme
    if normalization.functions is not scale.continuum:
        raise ValueError('Lambda and physical scale must share the same live continuum')
    functions = normalization.functions; partition.check(functions)
    F = normalization.value(LambdaScheme.MSbar).value
    _close(gv.mean(inputs.values[:2]), gv.mean([F, scale.smearing_radius_fm]), 'Wrong final inputs')
    if gv.sdev(inputs.values[0]-F) > 1e-10*max(gv.sdev(F), 1e-300):
        raise ValueError('Final normalization lost its live covariance')
    if gv.sdev(inputs.values[1]-scale.smearing_radius_fm) > 1e-10*max(gv.sdev(scale.smearing_radius_fm), 1e-300):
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
    named = {'F': F, **{f'T/{i}': t for i, t in enumerate(members)},
             **{f'external/{i}': v for i, v in enumerate(inputs.values[2:], 2)}}
    linear = _Linear(named, (*z, *pvalues, *masses))
    def positions(values):
        return linear.positions(np.concatenate([_sparse(v)[0] for v in values]))
    sets = {'continuum': positions(z), 'physical': positions(pvalues), 'masses': positions(masses)}
    sets.update({f'external/{i}': positions((v,)) for i,v in enumerate(inputs.values[2:],2)})
    claimed = np.concatenate(list(sets.values()))
    if len(np.unique(claimed)) != len(claimed):
        raise ValueError('Source blocks overlap: supply an explicit joint covariance partition')
    _check_blocks(linear.store, {k: linear.index[v] for k,v in sets.items()})
    for key, row in linear.rows.items():
        if np.any(row[np.setdiff1d(np.arange(len(row)), claimed)]):
            raise ValueError(f'{key}: uncertainty outside the audited source groups')
    def gradients(values, selected):
        archive = _archive_basis(values, linear, selected)
        rows = np.asarray([linear.rows['F'][selected],
                           *(linear.rows[f'T/{i}'][selected] for i in range(len(members)))])
        gradient = rows @ archive.T
        # Reproduction is checked in covariance units as redundant zero modes
        # can make raw derivative coordinates nonunique.
        expected = np.array([[linear.covariance(a,b,selected) for b in ('F',*(f'T/{i}' for i in range(len(members))))]
                             for a in ('F',*(f'T/{i}' for i in range(len(members))))])
        _close(gradient @ source_covariance(values) @ gradient.T, expected,
               'Source-coordinate response failed covariance closure')
        return gradient
    gz = gradients(z, sets['continuum'])
    gp = gradients(pvalues, sets['physical'])
    gm = gradients(masses, sets['masses'])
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
                                           mixture_piece(gm,source_covariance(masses))))
    between = float(weights@((np.asarray(gv.mean(members))-T)**2))
    _close(between, scale.central.between_model_sd_fm2**2, 'Between-model variance changed')
    C = np.zeros((5,5)); C[1,1] = rprime**2*between
    pieces.append(InputCovarianceComponent('Chiral-scale between-model spread','model',C))
    for i,name in enumerate(('Bottom mass input','Z mass input','Z width input'),2):
        C=np.zeros((5,5)); C[i,i]=float(gv.var(inputs.values[i]))
        pieces.append(InputCovarianceComponent(name,'external',C))
    from ._analysis_engine.strong_coupling.api import _covariance
    expected = _covariance(inputs.values)  # includes exact float-valued MZ/width inputs
    total = sum(np.asarray(p.covariance) for p in pieces)
    sd=np.sqrt(np.maximum(np.diag(expected),0.));sd=np.where(sd>0,sd,1.)
    _close(total/sd[:,None]/sd[None,:], expected/sd[:,None]/sd[None,:],
           'Source components do not reconstruct the full Lambda-radius/external covariance')
    for piece in pieces: _psd(piece.covariance,piece.name)
    return tuple(pieces), ps


def scalar_source_summary(value, components, jacobian, *, label):
    """Project an audited input partition; report statistics separately from priors/model/external."""
    from ._analysis_engine.fitting.source_covariance import source_covariance
    gradient=np.asarray(jacobian,float); rows=[]
    total=float(gv.var(value)); mean=float(gv.mean(value))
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
