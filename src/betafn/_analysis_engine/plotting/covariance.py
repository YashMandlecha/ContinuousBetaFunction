"""Covariance-stage diagnostics, distinct from fitted-mean credible bands."""
from dataclasses import dataclass
import numpy as np
from ..core.errors import PlottingError
from ..stages.covariance_analysis import CovarianceAnalysisResult
from .plots import Plot


@dataclass(frozen=True)
class CovariancePreparationOverview(Plot):
    source: CovarianceAnalysisResult

    def render(self, coupling, *, style, legend):
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        with mpl.rc_context({'text.usetex':style.usetex}):
            any_prepared=any(r.prepared is not None for r in self.source.records)
            figure,axes=plt.subplots(3 if any_prepared else 2,1,figsize=(10,9 if any_prepared else 7),constrained_layout=True)
            for i,r in enumerate(self.source.records):
                unresolved=any('autocorrelation=unresolved' in a for a in r.advisories)
                color='tab:orange' if unresolved else 'tab:blue'
                axes[0].scatter(i,r.configuration_count-1,color=color)
                axes[0].scatter(i,r.dimension,marker='_',color='.3')
                if r.prepared is None:
                    axes[1].scatter(i,1,marker='x',color='tab:red')
                    continue
                m=r.prepared.metadata
                axes[1].scatter(i,m['prior_ess'],color=color)
                axes[2].scatter(i,m['covariance_condition_number'],color=color)
            axes[0].set_ylabel('History rank bound / joint dimension')
            axes[1].set_ylabel('Prior-weight ESS (cross = unavailable)')
            if any_prepared: axes[2].set_ylabel('Selected covariance condition')
            for axis in axes:
                axis.set_yscale('log');axis.set_xlabel('Ensemble index (inventory order)');style.decorate(axis)
            if legend:
                from matplotlib.lines import Line2D
                axes[0].legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=l) for c,l in
                        [('tab:blue','history diagnostics resolved / unassessed'),
                         ('tab:orange','unresolved history (advisory)')]]+
                        [Line2D([],[],marker='_',ls='',color='.3',label='joint observable dimension')],fontsize=9)
            figure.suptitle('Covariance preparation: integration and conditioning')
            return figure


@dataclass(frozen=True)
class CovariancePosterior(Plot):
    source: CovarianceAnalysisResult
    ensemble_index: int = 0
    probability: float = .9

    def render(self, coupling, *, style, legend):
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        if not 0 <= self.ensemble_index < len(self.source.records):
            raise PlottingError('Ensemble index outside covariance inventory')
        record=self.source.records[self.ensemble_index]
        if record.prepared is None:
            raise PlottingError(f'No covariance posterior for ensemble: {record.error}')
        intervals=record.covariance_intervals(self.probability)
        labels=[f'{f}/{o}@{t:g}' for f,o,t in record.summary.coordinates]
        with mpl.rc_context({'text.usetex':style.usetex}):
            figure,axes=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
            axis=axes[0,0]; q=intervals.standard_deviation_ratios
            axis.errorbar(np.arange(len(q)),q[:,1],yerr=[q[:,1]-q[:,0],q[:,2]-q[:,1]],fmt='o')
            axis.axhline(1,color='.5',ls='--');axis.set_yscale('log')
            axis.set_xticks(range(len(labels)),labels,rotation=60,ha='right',fontsize=8)
            axis.set_ylabel('Mean SD / Bartlett mean SD')
            axis.set_title(f'{self.probability:.0%} covariance-posterior intervals')
            for axis,values,title,limits in (
                (axes[0,1],intervals.correlations[:,:,1],'Median correlation',(-1,1)),
                (axes[1,0],intervals.correlations[:,:,2]-intervals.correlations[:,:,0],
                 'Correlation interval width',(0,2))):
                im=axis.imshow(values,vmin=limits[0],vmax=limits[1],cmap='coolwarm' if limits[0]<0 else 'viridis')
                axis.set_xticks(range(len(labels)),labels,rotation=60,ha='right',fontsize=8)
                axis.set_yticks(range(len(labels)),labels,fontsize=8);axis.set_title(title)
                figure.colorbar(im,ax=axis,shrink=.7)
            axis=axes[1,1]; contrasts=intervals.contrast_variance_ratios
            if contrasts:
                q=np.array([v for i,j,v in contrasts])
                axis.errorbar(np.arange(len(q)),q[:,1],yerr=[q[:,1]-q[:,0],q[:,2]-q[:,1]],fmt='o')
                axis.set_xticks(range(len(q)),[f'{labels[j]} - {labels[i]}' for i,j,v in contrasts],rotation=60,ha='right',fontsize=8)
                axis.set_yscale('log');axis.axhline(1,color='.5',ls='--')
            axis.set_ylabel('Difference variance / Bartlett variance')
            axis.set_title('Adjacent selected-time contrasts')
            for axis in (axes[0,0],axes[1,1]):style.decorate(axis)
            figure.suptitle(' / '.join(record.identity)+'\nCovariance conditional on S; before a physics mean fit')
            return figure
