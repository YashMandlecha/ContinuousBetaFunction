"""Publication-facing input status and influence-projection diagnostics.

Wolff, hep-lat/0306017; Bruno and Sommer, arXiv:2209.14188. A fit response
can project each independent ensemble's history onto its contribution to a
final observable. This tests that observable's statistical variance, not merely
the marginal errors of energy-density coordinates. Independent source results
are added as variances; priors and model mixtures are not Monte Carlo histories.
"""
from pathlib import Path
import json
import numpy as np
from .robust import bartlett_factor


def physical_projection_audit(metadata_path, *, require_resolved=False):
    """Audit supplied evidence without relabeling unobserved raw histories.

    A covariance snapshot alone cannot reconstruct a long autocorrelation tail,
    local w0/history correlations or thermalization. It is incorrect to inflate
    its marginals using a calibration from the massless Nf=4 simulation.
    """
    meta = json.loads(Path(metadata_path).read_text())
    rows = []
    for e in meta.get('ensembles',[]):
        layout = e.get('layout',{}).get('replicas',())
        rows.append(dict(ensemble=e['ensemble'],configurations=e.get('configurations'),
            autocorrelation=e.get('autocorrelation','not-assessed'),
            replica_count=len(layout),cadences=sorted({r['cadence'] for r in layout if 'cadence' in r}),
            cadence_complete=bool(layout) and all('cadence' in r for r in layout),
            lag_comparison=e.get('lag_comparison',()),
            scale_evidence=e.get('scale_evidence',{})))
    unresolved = [r['ensemble'] for r in rows if r['autocorrelation']!='resolved']
    if not rows: unresolved=['no ensemble autocorrelation evidence supplied']
    report = dict(ensembles=rows, unresolved_ensembles=unresolved,
        autocorrelation_resolved=not unresolved,
        complete_statistical_evidence=False if unresolved else None,
        unknown_calibration_history_covariance=meta.get('unknown_calibration_history_covariance','not supplied'),
        requirements=['joint per-configuration flow and local w0 inputs with replica IDs, cadence and cuts',
            're-estimate their covariance together, preserving spacing/coupling response and calibration mode',
            'check projected final-observable stability; do not overwrite source flags with modeled resolution'])
    if require_resolved and unresolved:
        raise ValueError('Physical projection autocorrelation remains unresolved for: '+', '.join(unresolved))
    return report


def projected_history_audit(histories, response, *, lags, estimator_variance=None):
    """Lag stability for declared linear influence rows on one regular stream.

    response has shape (final quantities, history columns) and must come from
    the completed fit's response, not from a new fit to averaged points. This
    function never guesses those derivatives or covariance between ensembles.
    """
    from .robust import _engine
    X = np.asarray(histories,float); response = np.atleast_2d(np.asarray(response,float))
    if X.ndim!=2 or response.shape[1]!=X.shape[1] or not np.isfinite(response).all():
        raise ValueError('Influence rows must match the aligned history columns')
    projected = X@response.T
    if not lags: raise ValueError('Declare at least one comparison lag')
    rows = []
    for lag in lags:
        F,_ = bartlett_factor(projected,lag)
        variance = np.sum(F*F,axis=0)
        rows.append(dict(lag=int(lag),variance=variance.tolist()))
    tau = _engine().wolff_integrated_times(projected)
    result = dict(conditional_linear_response=True,tau_int=tau.tolist(),
                  effective_count=(len(X)/(2*tau)).tolist(),bandwidth_variances=rows)
    if estimator_variance is not None:
        reference = np.asarray(estimator_variance,float)
        if reference.shape!=(response.shape[0],) or np.any(reference<=0):
            raise ValueError('Supply a positive variance for each projected quantity')
        result['se_ratio_to_current']=[np.sqrt(np.asarray(r['variance'])/reference).tolist() for r in rows]
    return result
