"""Separate final Lambda/alpha input uncertainty from assessed systematics.

Statistical source groups must be live sampling ancestors. Systematic magnitudes
must come from assessed variations; their absence is never evidence of zero.
"""
from pathlib import Path
from collections.abc import Mapping
import json
import numpy as np
import pandas as pd
import gvar as gv


def native_sampling_sources(bf):
    """Sampling ancestors retained by the prior-free native mass/volume stages."""
    found=[]
    def visit(value):
        if isinstance(value,gv.GVar):found.append(value)
        elif isinstance(value,(Mapping,gv.BufferDict)):
            for item in value.values():visit(item)
        elif isinstance(value,(tuple,list,np.ndarray)):
            for item in value:visit(item)
    visit(bf.iv_fits)
    if not found:raise ValueError('No live infinite-volume sampling ancestors are available')
    return found


def write_final_budget(value,output_root,*,name,statistical_sources=(),
                       systematics=(),source_terms=None,unassessed=(),show=True,variance=None):
    """Report one blinded final quantity with uncertainty categories kept explicit.

    systematics: dicts with name, relative_sd_percent, provenance. These are
    pre-assessed symmetric error envelopes, not posterior random variables.
    source_terms optionally supplies a COMPLETE partition of propagated variance
    using category, name and variance (the alpha engine validates its inputs).
    """
    import matplotlib.pyplot as plt
    from IPython.display import display
    # variance: optional already-verified propagated variance of value (gvar's own
    # costs O(n^2) in its ancestors: minutes for alpha_s with ~1e6 of them).
    mean=float(gv.mean(value))
    variance=float(gv.sdev(value))**2 if variance is None else float(variance)
    if not np.isfinite(mean) or mean==0 or not np.isfinite(variance):
        raise ValueError('Error percentages require a finite nonzero final estimate')
    rows=[]
    if source_terms:
        if not np.isclose(sum(row['variance'] for row in source_terms),variance,
                          rtol=2e-5,atol=1e-24):
            raise ValueError('Source partition does not reconstruct the final propagated variance')
        for row in source_terms:
            rows.append(dict(name=row['name'],category=row['category'],
                variance=float(row['variance']),provenance='Validated joint-input covariance partition'))
    else:
        stat=float(value.partialsdev(statistical_sources))**2 if statistical_sources else 0.
        tolerance=2e-5*max(variance,1e-30)
        if stat>variance+tolerance:
            raise ValueError('Declared sampling sources do not provide an independent variance partition')
        stat=min(stat,variance)
        if statistical_sources:
            rows.append(dict(name='Monte Carlo sampling (identified ancestors)',
                category='statistical',variance=stat,
                provenance='Partial GVar variance from the live native IV sampling ancestors; correlations retained'))
        rows.append(dict(name='Remaining propagated uncertainty (unclassified)',
            category='unclassified',variance=max(variance-stat,0.),
            provenance='Includes any unresolved prior, mixture, physical calibration or other input sources; not relabeled as systematic'))
    for item in systematics:
        if not item.get('name') or not item.get('provenance'):
            raise ValueError('Each systematic requires a name and assessment provenance')
        percent=float(item['relative_sd_percent'])
        if not np.isfinite(percent) or percent<0:raise ValueError('Invalid systematic size')
        rows.append(dict(name=item['name'],category='assessed systematic',
            variance=(mean*percent/100)**2,provenance=item['provenance']))
    for row in rows:
        row['relative_sd_percent']=100*np.sqrt(row['variance'])/abs(mean)
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame(rows)
    table.to_csv(root/f'{name}_error_sources.csv',index=False)
    assessed=sum(row['variance'] for row in rows if row['category']=='assessed systematic')
    statistical=sum(row['variance'] for row in rows if row['category']=='statistical')
    record=dict(blinded=True,quantity=name,propagated_relative_sd_percent=100*np.sqrt(variance)/abs(mean),
        statistical_sd=float(np.sqrt(statistical)),
        statistical_relative_sd_percent=100*np.sqrt(statistical)/abs(mean),
        statistical_source_partition_complete=bool(source_terms),
        assessed_systematic_relative_percent=(100*np.sqrt(assessed)/abs(mean) if systematics else None),
        systematic_assessment_supplied=bool(systematics),
        working_combined_relative_percent=100*np.sqrt(variance+assessed)/abs(mean),
        complete_physical_systematic_budget=not bool(unassessed),unassessed=list(unassessed),sources=rows,
        policy='Local propagated Gaussian errors; assessed variation envelopes combined in quadrature by declared policy. Unclassified and unassessed sources are explicit.')
    (root/f'{name}_error_budget.json').write_text(json.dumps(record,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(10,max(4.5,.55*len(rows)+2)))
    colors={'statistical':'#003366','assessed systematic':'#228b22','external':'#8c564b',
            'model':'#9467bd','other':'#777777','unclassified':'#aaaaaa'}
    ax.barh(range(len(rows)),table.relative_sd_percent,
            color=[colors.get(row['category'],'0.5') for row in rows])
    ax.set_yticks(range(len(rows)),[row['name'] for row in rows],fontsize=9)
    ax.invert_yaxis();ax.set_xlabel('Partial relative uncertainty (%)')
    ax.text(.98,.02,('Unassessed systematics remain' if unassessed else 'Declared assessed sources'),
            transform=ax.transAxes,ha='right',fontsize=9,color='0.35')
    fig.text(.5,.5,'BLINDED',rotation=25,ha='center',fontsize=45,color='0.8',alpha=.25)
    fig.tight_layout()
    for ext in ('pdf','png'):fig.savefig(root/f'{name}_statistical_systematic_errors.{ext}',bbox_inches='tight')
    if show:display(fig)
    plt.close(fig)
    return table,record


def lambda_error_budgets(results,bf,output_root,*,systematics=(),show=True,
                         partition=None,details=''):
    from ._analysis_engine.lambda_parameter import LambdaScheme
    sampling=native_sampling_sources(bf) if partition is None else ()
    tables={}
    for op,result in results.items():
        if partition is not None:
            from .lambda_source_budget import lambda_source_breakdown, write_lambda_source_budget
            breakdown=lambda_source_breakdown(result,partition)
        for scheme in (LambdaScheme.GradientFlow,LambdaScheme.MSbar):
            if partition is not None:
                tables[(op,scheme.value)]=write_lambda_source_budget(
                    result,partition,output_root,name=f'lambda_{op}_{scheme.value}',
                    scheme=scheme.value,breakdown=breakdown,systematics=systematics,
                    details=details,show=show)
                continue
            tables[(op,scheme.value)]=write_final_budget(result.value(scheme).value,output_root,
                name=f'lambda_{op}_{scheme.value}',statistical_sources=sampling,
                systematics=systematics,show=show,
                unassessed=('mass/volume ansatz','continuum and interpolation forms/windows',
                            'covariance-estimator sensitivity','UV continuation and PT truncation'))
    return tables


def alpha_error_budget(result,bf,output_root,*,show=True):
    budget=result.budget.to_record();value=result.alpha_s_mz.value
    systematics=[dict(name=row['name'],relative_sd_percent=100*row['magnitude']/abs(float(gv.mean(value))),
                      provenance=row['provenance']) for row in budget['systematic_estimates']]
    return write_final_budget(value,output_root,name='alpha5_mz',
        statistical_sources=() if budget['source_terms'] else native_sampling_sources(bf),systematics=systematics,
        source_terms=budget['source_terms'] or None,show=show,
        # J C J^T over the joint inputs; the engine budget checked it against the
        # propagated (primary-factor) variance of this value to 2e-6.
        variance=budget['input_variance'],
        unassessed=('unprovided upstream model/volume/mass variations',
                    *budget.get('source_partition_limitations',
                        ('unresolved physical autocorrelation and unmeasured calibration/history covariance',)),
                    'physical finite-volume and sea-tuning corrections'))
