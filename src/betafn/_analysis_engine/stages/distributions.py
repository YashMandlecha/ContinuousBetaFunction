"""Notebook-facing configuration and execution of joint uncertainty extraction."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from ..core.distributions import JointDistribution, DistributionError
from ..fitting.source_covariance import source_distribution
from .covariance_analysis import CovarianceAnalysisResult


@dataclass(frozen=True)
class DistributionResult:
    """One ensemble's joint measure with typed physical coordinate metadata."""
    identity: tuple[str, ...]
    coordinates: tuple[tuple[str, str, float], ...]
    joint: JointDistribution
    source: str

    def report(self):
        return (f'Distribution: {self.source}; ensemble={" / ".join(self.identity)}\n'
                f'Coordinates={len(self.coordinates)}; components={self.joint.component_count}; '
                f'numeric storage={self.joint.storage_nbytes/1024**2:.2f} MiB\n'
                + ('Observational Gaussian estimate' if self.source=='observational'
                   else 'Finite covariance-bank noise conditional on S'))

    def save(self, path):
        """Save the joint measure and its ensemble selection in one numeric archive."""
        self.joint._save(path, details={
            'stage': 'distribution-analysis', 'ensemble_identity': self.identity,
            'physical_coordinates': self.coordinates, 'source': self.source,
        })


@dataclass(frozen=True)
class DistributionAnalysis:
    """Declare the ensemble, input interpretation and memory budget once.

    observational imports existing Gaussian GVars; covariance_noise exports the
    prepared S-conditioned Bayesian bank. No automatic fallback between them.
    Channels=None preserves every processed channel and retained flow time.
    """
    source: str | None = None
    ensemble_index: int = 0
    channels: tuple[tuple[str, str], ...] | None = None
    covariance: CovarianceAnalysisResult | None = None
    memory_limit_mib: float = 768
    production: bool | str = False
    _production_origin: str | None = None

    def __post_init__(self):
        from .production import validate_production_selector
        validate_production_selector(self.production)
        if self.production:
            return
        if self.source not in ('observational', 'covariance_noise'):
            raise DistributionError('Source must be observational or covariance_noise')
        if isinstance(self.ensemble_index,bool) or not isinstance(self.ensemble_index,int) or self.ensemble_index < 0:
            raise DistributionError('Ensemble index must be a nonnegative integer')
        if not np.isfinite(self.memory_limit_mib) or self.memory_limit_mib <= 0:
            raise DistributionError('Memory limit must be positive and finite')
        if self.channels is not None:
            channels=tuple(tuple(c) for c in self.channels)
            if not channels or len(set(channels))!=len(channels) or any(len(c)!=2 for c in channels):
                raise DistributionError('Declare distinct flow/operator channels')
            object.__setattr__(self,'channels',channels)
        if (self.source=='covariance_noise') != (self.covariance is not None):
            raise DistributionError('Supply covariance results exactly when source=covariance_noise')

    def run(self, processed):
        if self.production:
            from .production import resolve_from_source
            return resolve_from_source(self, processed).run(processed)
        if processed is None:
            raise DistributionError('Complete averaging before distribution analysis')
        if self.ensemble_index >= len(processed.ensembles):
            raise DistributionError('Ensemble index outside processed inventory')
        ensemble=processed.ensembles[self.ensemble_index]
        identity=tuple(str(v) for v in ensemble.key.identity)
        if self.source=='covariance_noise':
            if self.ensemble_index >= len(self.covariance.records):
                raise DistributionError('Ensemble index outside covariance inventory')
            record=self.covariance.records[self.ensemble_index]
            if record.identity!=identity:
                raise DistributionError('Covariance and processed ensemble identities disagree')
            if record.prepared is None:
                raise DistributionError(f'Covariance distribution unavailable: {record.error}')
            from .covariance_uncertainty import EnsembleMeanSummary
            d=len(record.prepared.summary.mean)
            if 32*d*d > self.memory_limit_mib*1024**2:
                raise DistributionError('Covariance input verification exceeds memory budget')
            current=EnsembleMeanSummary.from_processed(ensemble,
                channels=self.covariance.channels,times=self.covariance.times)
            prior=record.prepared.summary
            if (current.coordinates!=prior.coordinates
                    or current.configuration_count!=prior.configuration_count
                    or current.maximum_lag!=prior.maximum_lag
                    or current.centering_multiplier!=prior.centering_multiplier
                    or not np.array_equal(current.mean,prior.mean)
                    or not np.array_equal(current.covariance,prior.covariance)):
                raise DistributionError('Covariance preparation does not match current averaging snapshot')
            coords=record.prepared.summary.coordinates
            joint=record.prepared.reference_noise_distribution(memory_limit_mib=self.memory_limit_mib)
            # Selection happens AFTER exporting the declared covariance measure.
            # Never restart its prior on a smaller coordinate domain.
            if self.channels is not None:
                available={(f,o) for f,o,t in coords}
                if not set(self.channels)<=available:
                    raise DistributionError('Requested covariance channel absent')
                keep=[i for i,c in enumerate(coords) if c[:2] in self.channels]
                joint=joint.select(tuple(joint.coordinates[i] for i in keep))
                coords=tuple(coords[i] for i in keep)
            return DistributionResult(identity,coords,joint,self.source)
        available={(c.flow,c.observable):c for c in ensemble.channels}
        channels=tuple(available) if self.channels is None else self.channels
        if not set(channels)<=set(available):
            raise DistributionError('Requested processed channel absent')
        selected=tuple(available[key] for key in channels)
        coords=tuple((c.flow,c.observable,float(t)) for c in selected for t in c.flow_times)
        values=tuple(v for c in selected for v in c.coupling)
        labels=tuple(json.dumps(c,separators=(',',':')) for c in coords)
        metadata=json.dumps(dict(identity=identity,coordinates=coords,source=self.source),sort_keys=True)
        joint=source_distribution(values,coordinates=labels,
            source_id='observational:'+hashlib.sha256(metadata.encode()).hexdigest(),
            provenance=tuple(processed.provenance)+('Normalized Bartlett observational Gaussian estimate',metadata),
            memory_limit_mib=self.memory_limit_mib)
        return DistributionResult(identity,coords,joint,self.source)
