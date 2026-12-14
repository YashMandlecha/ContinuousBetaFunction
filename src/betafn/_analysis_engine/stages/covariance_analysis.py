"""Dataset-wide covariance preparation with advisory history diagnostics.

This stage records every processed ensemble, including numerical failures.
An unresolved autocorrelation diagnostic never vetoes preparation.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from ..core._artifact_bundle import member_directory, open_member, publish_bundle
from ..core.artifact_metadata import file_sha256, json_sha256, make_manifest, save_npz, verify_manifest
from .covariance_uncertainty import (
    CovariancePreparationError, EnsembleMeanSummary, FixedBartlettPreparation,
    InvariantCovariancePrior, PreparedCovarianceLikelihood, _array,
)


_ARTIFACT_KIND = 'covariance-analysis'
_SUMMARY_KIND = 'covariance-analysis-summary'


def _inventory_members(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get('ensembles'), list):
        raise CovariancePreparationError('Invalid covariance analysis inventory')
    if 'version' in payload and payload['version'] != 1:
        raise CovariancePreparationError('Unsupported covariance analysis inventory version')
    ensembles = payload['ensembles']
    names = ['report.txt']
    for index, row in enumerate(ensembles):
        prepared = row['prepared']
        name = row['checkpoint']
        expected = f'ensemble-{index:03d}' + ('.npz' if prepared else '-summary.npz')
        if not isinstance(prepared, bool) or (name is None and prepared):
            raise CovariancePreparationError('Invalid covariance inventory preparedness')
        if name is not None:
            if name != expected:
                raise CovariancePreparationError('Invalid covariance inventory member')
            names.append(name)
    complete = bool(ensembles) and all(row['prepared'] for row in ensembles)
    if payload['complete'] is not complete:
        raise CovariancePreparationError('Invalid covariance inventory completeness')
    return tuple(names)


def _quantiles(values, weights, probabilities):
    order = np.argsort(values)
    return np.interp(probabilities, np.cumsum(weights[order]), values[order])


@dataclass(frozen=True)
class EnsembleCovarianceAnalysis:
    identity: tuple[str, ...]
    summary: EnsembleMeanSummary | None
    prepared: PreparedCovarianceLikelihood | None
    advisories: tuple[str, ...]
    error: str | None
    seconds: float
    dimension: int
    configuration_count: int

    def covariance_intervals(self, probability=.9):
        """Approximate covariance-posterior quantiles given S, before a mean fit.

        Uses the reference bank and its prior weights; no covariance moments
        assumed to exist. These diagnostic quantiles have finite MC error.
        """
        if not 0 < probability < 1:
            raise CovariancePreparationError('Interval probability must lie in (0,1)')
        if self.prepared is None:
            raise CovariancePreparationError(self.error or 'No prepared covariance')
        p = self.prepared
        root = np.linalg.cholesky(p.summary.covariance)
        # root @ inv(Q) @ root.T, computed by Cholesky solves.
        factors = np.linalg.cholesky(p.precision_draws)
        inverse_times_root = np.linalg.solve(factors, root.T)
        cov = inverse_times_root.swapaxes(1, 2) @ inverse_times_root
        variances = np.diagonal(cov, axis1=1, axis2=2)
        sd = np.sqrt(variances)
        corr = cov/sd[:, :, None]/sd[:, None, :]
        weights = np.exp(p.log_weights)
        probabilities = ((1-probability)/2, .5, (1+probability)/2)
        reference_sd = np.sqrt(np.diag(p.summary.covariance))
        sd_intervals = np.array([_quantiles(sd[:, i]/reference_sd[i], weights, probabilities)
                                 for i in range(len(reference_sd))])
        corr_intervals = np.empty((len(reference_sd), len(reference_sd), 3))
        for i in range(len(reference_sd)):
            for j in range(len(reference_sd)):
                corr_intervals[i,j] = _quantiles(corr[:,i,j],weights,probabilities)
        # Adjacent selected-time contrasts within each flow/operator.
        contrasts=[]
        for i, a in enumerate(p.summary.coordinates):
            next_indices=[j for j,b in enumerate(p.summary.coordinates)
                          if b[:2]==a[:2] and b[2]>a[2]]
            if not next_indices: continue
            j=min(next_indices,key=lambda j:p.summary.coordinates[j][2])
            ref=p.summary.covariance[i,i]+p.summary.covariance[j,j]-2*p.summary.covariance[i,j]
            if ref <= 0: continue
            ratio=(cov[:,i,i]+cov[:,j,j]-2*cov[:,i,j])/ref
            # Only roundoff-level negative contrast values can occur here;
            # rejection avoids presenting an invalid covariance draw.
            if np.any(ratio < 0):
                raise CovariancePreparationError('Negative posterior contrast variance')
            contrasts.append((i,j,tuple(_quantiles(ratio,weights,probabilities))))
        return CovarianceIntervals(probability, _array(sd_intervals), _array(corr_intervals),
                                   tuple(contrasts))


@dataclass(frozen=True)
class CovarianceIntervals:
    probability: float
    standard_deviation_ratios: np.ndarray
    correlations: np.ndarray
    contrast_variance_ratios: tuple[tuple[int,int,tuple[float,...]], ...]


@dataclass(frozen=True)
class CovarianceAnalysisResult:
    records: tuple[EnsembleCovarianceAnalysis, ...]
    processing_report: str
    channels: tuple[tuple[str,str], ...]
    times: tuple[float, ...] | None

    @property
    def complete(self):
        return bool(self.records) and all(r.prepared is not None for r in self.records)

    def require_complete(self):
        """Guard later joint inference against silently dropping failed ensembles."""
        if not self.complete:
            raise CovariancePreparationError('Covariance analysis has unavailable ensembles; inspect report')
        return tuple(r.prepared for r in self.records)

    def report(self):
        lines=[self.processing_report, '', 'Bayesian covariance preparation (conditional on S)',
               f'channels: {self.channels}; exact flow times: {self.times}',
               'Unresolved history diagnostics are advisory; all processed ensembles are attempted.',
               'Numerical failures are retained below and are not valid likelihood evaluations.']
        for r in self.records:
            lines.append(f"{' / '.join(r.identity)}: {'prepared' if r.prepared else 'unavailable'} ({r.seconds:.2f}s)")
            lines.append(f'  joint dimension={r.dimension}; Ncfg={r.configuration_count}')
            lines.extend(f'  advisory: {message}' for message in r.advisories)
            if r.prepared is not None:
                m=r.prepared.metadata
                lines.append(f"  prior={m['prior']}; d={len(r.summary.mean)}; "
                             f"condition={m['covariance_condition_number']:.4g}; "
                             f"prior ESS={m['prior_ess']:.1f}; kernel steps={m['configuration']['kernel_steps']}; "
                             f"kernel variance error={m['kernel_variance_relative_error']:.3g}")
            if r.error: lines.append(f'  numerical failure: {r.error}')
        lines.append(f'prepared: {sum(r.prepared is not None for r in self.records)}/{len(self.records)}; '
                     'prior ESS is an integration diagnostic, not a history effective sample size.')
        return '\n'.join(lines)

    def save(self, directory):
        """Save numeric ensemble checkpoints plus a complete status inventory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            staged = Path(staging)
            inventory = []
            checksums = {}
            for index, record in enumerate(self.records):
                name = None
                prepared = record.prepared is not None
                if prepared:
                    name = f'ensemble-{index:03d}.npz'
                    record.prepared.save(staged/name)
                elif record.summary is not None:
                    name = f'ensemble-{index:03d}-summary.npz'
                    summary = record.summary
                    save_npz(staged/name, _SUMMARY_KIND,
                             details=dict(identity=record.identity, prepared=False,
                                          configuration_count=summary.configuration_count,
                                          maximum_lag=summary.maximum_lag,
                                          centering_multiplier=summary.centering_multiplier,
                                          provenance=summary.provenance),
                             mean=summary.mean, covariance=summary.covariance,
                             coordinates=np.array(json.dumps(summary.coordinates)))
                if name is not None:
                    checksums[name] = file_sha256(staged/name)
                inventory.append(dict(identity=record.identity, checkpoint=name, prepared=prepared,
                                      advisories=record.advisories, error=record.error, seconds=record.seconds,
                                      dimension=record.dimension, configuration_count=record.configuration_count))
            (staged/'report.txt').write_text(self.report()+'\n', encoding='utf-8')
            checksums['report.txt'] = file_sha256(staged/'report.txt')
            payload = dict(version=1, channels=self.channels, times=self.times,
                           complete=self.complete, ensembles=inventory)
            payload['artifact_metadata'] = make_manifest(
                _ARTIFACT_KIND, {'inventory.json': json_sha256(payload), **checksums},
                details=dict(complete=self.complete, ensemble_count=len(inventory),
                             prepared_count=sum(row['prepared'] for row in inventory)),
            )
            (staged/'inventory.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n',
                                                encoding='utf-8')
            publish_bundle(staged, directory, 'inventory.json', payload, tuple(checksums), _inventory_members)

    @staticmethod
    def read_inventory(directory):
        """Read a saved inventory, checking its report and referenced member files."""
        directory = Path(directory)
        try:
            payload = json.loads((directory/'inventory.json').read_text(encoding='utf-8'))
            names = _inventory_members(payload)
            if 'artifact_metadata' in payload:
                body = dict(payload)
                manifest = body.pop('artifact_metadata')
                checksums = {}
                for name in names:
                    with open_member(directory, 'inventory.json', payload, name) as stream:
                        checksums[name] = file_sha256(stream)
                verify_manifest(manifest, _ARTIFACT_KIND,
                                {'inventory.json': json_sha256(body), **checksums})
            else:
                if 'version' in payload:
                    raise CovariancePreparationError('Missing covariance inventory artifact metadata')
                source = member_directory(directory, 'inventory.json', payload)
                if any(not (source/name).is_file() for name in names):
                    raise CovariancePreparationError('Missing legacy covariance inventory member')
            return payload
        except (KeyError, OSError, TypeError, ValueError) as exc:
            if isinstance(exc, CovariancePreparationError):
                raise
            raise CovariancePreparationError(f'Invalid covariance analysis checkpoint: {exc}') from exc


@dataclass(frozen=True)
class BayesianCovarianceAnalysis:
    """Explicit joint coordinate domain; no unresolved-history filtering."""
    channels: tuple[tuple[str,str], ...]
    prior: object
    times: tuple[float, ...] | None = None
    preparation: FixedBartlettPreparation = FixedBartlettPreparation()

    def __post_init__(self):
        object.__setattr__(self,'channels',tuple(tuple(c) for c in self.channels))
        if self.times is not None:
            object.__setattr__(self,'times',tuple(self.times))
        if not self.channels or len(set(self.channels))!=len(self.channels):
            raise CovariancePreparationError('Declare distinct nonempty channels')
        if self.times is not None and (not self.times or len(set(self.times))!=len(self.times) or not np.all(np.isfinite(self.times))):
            raise CovariancePreparationError('Declare distinct finite exact flow times')

    def run(self, processed, *, verbosity=1):
        records=[]
        for index,ensemble in enumerate(processed.ensembles):
            start=time.monotonic(); summary=None; prepared=None; error=None
            evidence=ensemble.channels[0].statistics
            advisories=(f'autocorrelation={evidence.autocorrelation.status.value}',
                        *evidence.autocorrelation.diagnostics)
            if evidence.rank_deficient:
                advisories+=('Dense processing covariance is rank deficient; selected-domain rank is checked separately.',)
            dimension=sum((len(c.coupling) if self.times is None else len(self.times))
                          for c in ensemble.channels if (c.flow,c.observable) in self.channels)
            try:
                # Centered N-history covariance has rank at most N-1. Reject
                # an impossible SPD model before constructing any dense matrix.
                # This is an algebraic support constraint, not a history-quality gate.
                if dimension >= evidence.configuration_count:
                    raise CovariancePreparationError(
                        f'Joint dimension {dimension} exceeds centered-history rank bound '
                        f'{evidence.configuration_count-1}. The invariant SPD-summary '
                        'model cannot be evaluated on this singular domain; no coordinates were removed.')
                summary=EnsembleMeanSummary.from_processed(ensemble,channels=self.channels,
                            times=self.times,provenance=processed.provenance)
                prepared=self.preparation.prepare(summary,prior=self.prior)
            except CovariancePreparationError as exc:
                error=str(exc)
            record=EnsembleCovarianceAnalysis(tuple(str(v) for v in ensemble.key.identity),summary,
                      prepared,advisories,error,time.monotonic()-start,dimension,evidence.configuration_count)
            records.append(record)
            if verbosity:
                print(f'[Bayesian covariance {index+1}/{len(processed.ensembles)}] '
                      f"{' / '.join(record.identity)}: {'prepared' if prepared else error}",flush=True)
        return CovarianceAnalysisResult(tuple(records),processed.report(),self.channels,self.times)
