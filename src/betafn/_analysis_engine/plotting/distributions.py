"""Numeric plots of joint uncertainty; no dense-grid GVar lineage is created."""
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr, ndtri
from ..core.errors import PlottingError
from ..core.distributions import JointDistribution
from .plots import Plot


def _source(value, *, channel=None, indices=None):
    from ..stages.distributions import DistributionResult
    if isinstance(value, DistributionResult):
        joint=value.joint
        if channel is not None:
            keep=[i for i,c in enumerate(value.coordinates) if c[:2]==tuple(channel)]
            if not keep:
                raise PlottingError('Requested channel absent from distribution result')
        else:
            keep=list(range(len(value.coordinates)))
        x=tuple(value.coordinates[i][2] for i in keep)
        joint=joint.select(tuple(joint.coordinates[i] for i in keep))
    else:
        if channel is not None:
            raise PlottingError('Channel selection requires a DistributionResult')
        joint,x=value,None
    if indices is not None:
        if any(isinstance(i,bool) or not isinstance(i,int) or not 0<=i<len(joint.coordinates) for i in indices):
            raise PlottingError('Diagnostic coordinate index outside distribution')
        joint=joint.select(tuple(joint.coordinates[i] for i in indices))
    return joint,x


def _samples(source, draws, seed):
    return source.sample(draws, seed=seed) if source.latent_dimension else source


def _probability(p):
    if not np.isfinite(p) or not 0 < p < 1:
        raise PlottingError('Interval probability must lie strictly between zero and one')
    return ((1-p)/2, .5, (1+p)/2)


@dataclass(frozen=True)
class JointDistributionBands(Plot):
    """Marginal equal-tail bands on a declared ordered numeric coordinate grid.

    All coordinates remain in the joint source. These are pointwise intervals,
    not a simultaneous credible region. Finite samples retain their weights.
    """
    source: JointDistribution
    x: tuple[float, ...] | None = None
    label: str = ''
    channel: tuple[str, str] | None = None
    probability: float = .9
    draws: int = 4096
    seed: int = 20261102
    xlabel: str = 'Flow time'
    ylabel: str = 'Observable'

    def render(self, coupling, *, style, legend):
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        source, grid = _source(self.source, channel=self.channel)
        probabilities = _probability(self.probability)
        x = np.asarray(grid if self.x is None else self.x, dtype=float)
        if (x.shape != (len(source.coordinates),) or not np.all(np.isfinite(x))
                or np.any(np.diff(x) <= 0)):
            raise PlottingError('Bands require one finite strictly ordered x per coordinate')
        mean, sd = source.mean(), np.sqrt(source.variance())
        gaussian = mean[None] + ndtri(np.array(probabilities))[:, None]*sd
        if source.component_count == 1 and source.latent_dimension:
            quantiles, method = gaussian, 'analytic Gaussian component'
        else:
            quantiles = _samples(source, self.draws, self.seed).quantiles(probabilities)
            method = 'weighted empirical quantiles' if not source.latent_dimension else f'{self.draws} joint draws, seed={self.seed}'
        with mpl.rc_context({'text.usetex':style.usetex}):
            figure, axis = plt.subplots(figsize=(10,5), constrained_layout=True)
            axis.fill_between(x, quantiles[0], quantiles[2], alpha=.25, label=f'{self.probability:.0%} pointwise equal-tail interval')
            axis.plot(x, quantiles[1], label='Median')
            axis.plot(x, gaussian[0], '--', color='.4', lw=1, label='Moment Gaussian interval')
            axis.plot(x, gaussian[2], '--', color='.4', lw=1)
            axis.set(xlabel=self.xlabel, ylabel=self.ylabel, title=self.label+'\n'+method)
            style.decorate(axis)
            if legend: axis.legend()
            return figure


@dataclass(frozen=True)
class JointDistributionDiagnostics(Plot):
    """Marginal shape, paired dependence and component-weight concentration.

    Select one or two scientifically relevant quantities before constructing this
    plot. An empirical CDF includes original weights; pair scatter selection reflects
    their relative weight and retains simultaneous row identities.
    """
    source: JointDistribution
    label: str
    draws: int = 8192
    seed: int = 20261102
    scatter_limit: int = 2000
    indices: tuple[int, ...] | None = None

    def render(self, coupling, *, style, legend):
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        source, _ = _source(self.source, indices=self.indices)
        if len(source.coordinates) not in (1,2):
            raise PlottingError('Select one or two joint quantities for distribution diagnostics')
        if not isinstance(self.scatter_limit,int) or self.scatter_limit < 1:
            raise PlottingError('Scatter limit must be a positive integer')
        samples = _samples(source, self.draws, self.seed)
        values = np.broadcast_to(samples.means, (samples.component_count,len(samples.coordinates)))
        weights = samples.weights
        mean, sd = source.mean(), np.sqrt(source.variance())
        with mpl.rc_context({'text.usetex':style.usetex}):
            figure, axes = plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
            for j, name in enumerate(samples.coordinates):
                axis=axes[0,j]
                order=np.argsort(values[:,j],kind='stable'); order=order[weights[order]>0]
                axis.step(values[order,j],np.cumsum(weights[order]),where='post',label='Weighted joint-sample CDF')
                if sd[j]>0:
                    grid=np.linspace(min(values[order[0],j],mean[j]-4*sd[j]),max(values[order[-1],j],mean[j]+4*sd[j]),400)
                    axis.plot(grid,ndtr((grid-mean[j])/sd[j]),'--',label='Moment Gaussian CDF')
                axis.set(xlabel=name,ylabel='Cumulative probability',ylim=(0,1))
                style.decorate(axis)
                if legend:axis.legend(fontsize=8)
            if len(samples.coordinates)==1:axes[0,1].set_visible(False)
            axis=axes[1,0]
            if len(samples.coordinates)==2:
                # Stratified resampling of the weighted joint rows for bounded,
                # equal-area scatter; never independently resample marginals.
                cdf=np.cumsum(weights);cdf[-1]=1
                n=min(self.scatter_limit,samples.component_count)
                indices=np.searchsorted(cdf,(np.arange(n)+.5)/n)
                axis.scatter(values[indices,0],values[indices,1],s=8,alpha=.3)
                axis.set(xlabel=samples.coordinates[0],ylabel=samples.coordinates[1],title='Paired joint draws (weight-stratified display)')
                style.decorate(axis)
            else:axis.set_visible(False)
            axis=axes[1,1]
            w=np.sort(source.weights)[::-1]
            axis.plot(np.arange(1,len(w)+1),np.cumsum(w))
            axis.set(xlabel='Components / particles, ordered by weight',ylabel='Cumulative weight',ylim=(0,1.02),
                     title=f'Weight concentration count = {source.weight_effective_count:.1f}\nNot autocorrelation ESS or a tail-accuracy certificate')
            style.decorate(axis)
            figure.suptitle(self.label+f'\nJoint sampling seed={self.seed}; finite-measure diagnostics')
            return figure
