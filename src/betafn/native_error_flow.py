"""Exact source attribution from native preparation to the final error-flow diagram."""
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from collections.abc import Mapping
import numpy as np
import gvar as gv


def native_processing_sources(bf):
    """Register ORIGINAL ensemble primary groups, excluding synthetic massless rows.

    Only source identities are read. No fit, covariance estimator, or measurement
    is changed. Independence and complete ownership are checked by the partition.
    """
    from ._analysis_engine.setup import EnsembleKey
    ensembles=[]
    raw=getattr(bf,'data',{})
    for coupling,volumes in bf.avg_data.items():
        for volume,masses in volumes.items():
            originals=raw.get(coupling,{}).get(volume)
            if originals is None:
                # A generated massless row is correlated with the finite-mass
                # ensembles and must never be counted as a new ensemble.
                originals=[m for m in masses if m!='0p00'] or list(masses)
            for mass in originals:
                if mass not in masses:
                    raise ValueError(f'Missing original processed ensemble {coupling}/{volume}/{mass}')
                channels=[]
                for flow,channel in masses[mass].items():
                    if not isinstance(channel,Mapping):continue
                    coupling_values=[];beta_values=[]
                    for name,series in channel.items():
                        target=(coupling_values if name.startswith('g2_') else
                                beta_values if name.startswith('beta_') else None)
                        if target is None:continue
                        values=series.values() if isinstance(series,Mapping) else np.ravel(series)
                        target.extend(v for v in values if isinstance(v,gv.GVar))
                    if coupling_values or beta_values:
                        channels.append(SimpleNamespace(coupling=tuple(coupling_values),beta=tuple(beta_values)))
                if channels:
                    ensembles.append(SimpleNamespace(key=EnsembleKey(coupling,volume,mass),
                                                     channels=tuple(channels)))
    if not ensembles:
        raise ValueError('No original processed ensemble ancestry is available; use the live prepared bf object')
    processor = getattr(bf, '_one_loop_processor', None)
    numerical = (() if processor is None else
                 tuple(processor.cache.get(('numerical sources',), {}).values()))
    return SimpleNamespace(ensembles=tuple(ensembles), normalization_sources=numerical)


def continuum_source_partition(result,functions,bf,output_root):
    from ._analysis_engine.strong_coupling.graph import ContinuumSourcePartition
    partition=ContinuumSourcePartition.from_joint(
        result,functions,processing=native_processing_sources(bf))
    from .base.catalog import EnsembleKey
    groups=[]
    for group in partition.groups:
        if group.kind=='ensemble':
            a=dict(group.attributes)
            key=EnsembleKey(a['bare coupling'],a['volume'],a['mass'])
            diagnostics=getattr(bf,'covariance_estimator_diagnostics',{}).get(key,{})
            group=replace(group,attributes=(*group.attributes,
                ('history status',str(diagnostics.get('history_status','not-assessed'))),
                ('autocorrelation status',str(diagnostics.get('autocorrelation_status','not-assessed'))),
                # Effective dof of the ensemble covariance estimate (fixed-b); 'inf' if not folded.
                # With cross-ensemble pooling the pooled posterior dof/multiplier replace the own ones.
                ('covariance dof',str(diagnostics.get('pooled_covariance_dof') or diagnostics.get('covariance_dof') or 'inf')),
                ('covariance kappa',str(diagnostics.get('pooled_variance_multiplier') or diagnostics.get('covariance_kappa',1.0)))))
        groups.append(group)
    partition=replace(partition,groups=tuple(groups))
    partition.check(functions)
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    partition.save(root/'continuum_source_partition.npz')
    return partition


def write_alpha_error_flow(alpha_result,normalization,scale,partition,output_root,*,
                           show=True,usetex=True,profile_rows=18):
    from ._analysis_engine.strong_coupling.graph import AlphaErrorGraph
    from ._analysis_engine.plotting.error_graph import AlphaErrorFlow
    from ._analysis_engine.plotting import PlotStyle
    from IPython.display import display
    import matplotlib.pyplot as plt
    partition.check(normalization.functions)
    graph=AlphaErrorGraph.build(alpha_result,normalization,scale,sources=partition)
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    graph.save(root/'alpha_s_error_flow_blinded.json')
    (root/'alpha_s_error_flow_report.txt').write_text(graph.report()+'\n')
    figure=AlphaErrorFlow(source=graph,profile_rows=profile_rows).render(
        None,style=PlotStyle(usetex=usetex),legend=True)
    for ext in ('pdf','png'):
        figure.savefig(root/f'alpha_s_error_flow_blinded.{ext}',bbox_inches='tight',dpi=200)
    if show:display(figure)
    plt.close(figure)
    return graph
