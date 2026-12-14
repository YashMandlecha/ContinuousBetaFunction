"""Bartlett covariance for independent replicas with explicitly located gaps.

This is a coordinate-aware extension of the Bartlett kernel, not an automatic
thermalization or bandwidth selector. See docs/flow-scales.md for the finite-N
centering correction and the independent dense-kernel test oracle.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from .bartlett import BandwidthStabilityCheck
from .core import (
    AutocorrelationResolutionEvidence, AutocorrelationResolutionStatus,
    BandwidthComparisonEvidence, CovarianceFactorEstimate, CovarianceProjectionEvidence,
    LongRunCovarianceEvidence, StatisticsError, UnresolvedAutocorrelation,
    UnresolvedAutocorrelationAction, factor_spectrum, validate_histories,
)


@dataclass(frozen=True)
class Replica:
    """One independent stream, with ordered labels and a declared label cadence.

    A missing label remains a gap. Cadence gives the units of maximum_lag;
    it does not assert that these units are molecular-dynamics time.
    """

    name: str
    coordinates: tuple[int, ...]
    cadence: int = 1

    def __post_init__(self):
        coordinates = tuple(self.coordinates)
        if not isinstance(self.name, str) or not self.name:
            raise ConfigurationError("replica name must be a nonempty string")
        if isinstance(self.cadence, bool) or not isinstance(self.cadence, int) or self.cadence < 1:
            raise ConfigurationError("replica cadence must be a positive integer")
        if len(coordinates) < 2 or any(isinstance(x, bool) or not isinstance(x, int) for x in coordinates):
            raise ConfigurationError("replicas require at least two integer configuration labels")
        if any(b <= a or (b - a) % self.cadence for a, b in zip(coordinates, coordinates[1:])):
            raise ConfigurationError("replica labels must increase on the declared cadence grid")
        object.__setattr__(self, "coordinates", coordinates)

    @property
    def grid(self):
        return (np.asarray(self.coordinates, dtype=np.int64) - self.coordinates[0]) // self.cadence

    @property
    def missing_count(self):
        return int(self.grid[-1] + 1 - len(self.coordinates))


@dataclass(frozen=True)
class ReplicaLayout:
    """Row order: each replica in the declared order, then its ordered labels."""

    replicas: tuple[Replica, ...]

    def __post_init__(self):
        replicas = tuple(self.replicas)
        if not replicas or any(not isinstance(r, Replica) for r in replicas):
            raise ConfigurationError("layout requires Replica values")
        if len({r.name for r in replicas}) != len(replicas):
            raise ConfigurationError("replica names must be unique")
        object.__setattr__(self, "replicas", replicas)

    @property
    def configuration_count(self):
        return sum(len(r.coordinates) for r in self.replicas)


@dataclass(frozen=True)
class ReplicaBartlett:
    """Independent-stream covariance, triangular lags in declared cadence units.

    Each replica is centered separately. Estimates are combined with fixed
    configuration-count weights. Missing rows are zero contributions to the
    lag sum, never observations or neighbours. Cross-replica lag pairs do not
    exist. The finite-N correction is exactly unbiased for IID measurements,
    including gaps, and reduces to BartlettLongRunCovariance for one full grid.
    """

    layout: ReplicaLayout = field(repr=False)
    maximum_lag: int
    stability: BandwidthStabilityCheck | None = None
    on_unresolved: UnresolvedAutocorrelationAction = UnresolvedAutocorrelationAction.Record

    def __post_init__(self):
        if not isinstance(self.layout, ReplicaLayout):
            raise ConfigurationError("ReplicaBartlett requires a ReplicaLayout")
        if isinstance(self.maximum_lag, bool) or not isinstance(self.maximum_lag, int) or self.maximum_lag < 0:
            raise ConfigurationError("maximum_lag must be a non-negative integer")
        if self.stability is not None:
            if not isinstance(self.stability, BandwidthStabilityCheck):
                raise ConfigurationError("stability must be a BandwidthStabilityCheck")
            if self.stability.comparison_lags[-1] >= self.maximum_lag:
                raise ConfigurationError("comparison lags must be smaller than maximum_lag")
        if not isinstance(self.on_unresolved, UnresolvedAutocorrelationAction):
            raise ConfigurationError("invalid unresolved-autocorrelation action")

    def estimate(self, histories):
        return self.estimate_numeric(histories).correlated()

    def _factor(self, values, lag):
        factors, corrections = [], []
        start, total = 0, len(values)
        bandwidth = lag + 1
        for replica in self.layout.replicas:
            count = len(replica.coordinates)
            grid = replica.grid
            if grid[-1] > 1_000_000:
                raise StatisticsError("replica span exceeds the explicit dense-grid resource limit")
            sample = values[start:start + count]
            start += count
            dense = np.zeros((int(grid[-1]) + 1, values.shape[1]))
            dense[grid] = sample - sample.mean(axis=0)
            mask = np.zeros(len(dense)); mask[grid] = 1
            padded = np.pad(dense, ((bandwidth - 1, bandwidth - 1), (0, 0)))
            cumulative = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(padded, axis=0)))
            rolling = cumulative[bandwidth:] - cumulative[:-bandwidth]
            counts = np.concatenate(([0.], np.cumsum(np.pad(mask, bandwidth - 1))))
            window_counts = counts[bandwidth:] - counts[:-bandwidth]
            kernel_sum = float(window_counts @ window_counts) / bandwidth
            denominator = count * count - kernel_sum
            if denominator <= np.finfo(float).eps * count * count:
                raise StatisticsError("bandwidth leaves no identifiable centered replica variance")
            factors.append((count / total) * rolling / np.sqrt(bandwidth * denominator))
            corrections.append(count * count / denominator)
        return np.concatenate(factors, axis=0), max(corrections)

    def estimate_numeric(self, histories):
        values = validate_histories(histories, method_name="replica Bartlett covariance")
        if len(values) != self.layout.configuration_count:
            raise StatisticsError("history row count disagrees with the replica layout")
        factor, correction = self._factor(values, self.maximum_lag)
        variance = np.sum(factor**2, axis=0)
        comparisons, diagnostics = [], []
        status = AutocorrelationResolutionStatus.NotAssessed
        if self.stability is not None:
            status = AutocorrelationResolutionStatus.Resolved
            for lag in self.stability.comparison_lags:
                other, _ = self._factor(values, lag)
                other_variance = np.sum(other**2, axis=0)
                scale = np.maximum(np.maximum(variance, other_variance), np.finfo(float).tiny)
                change = float(np.max(np.abs(variance - other_variance) / scale))
                comparisons.append(BandwidthComparisonEvidence(lag, self.maximum_lag, change))
            if max(x.maximum_relative_variance_change for x in comparisons) > self.stability.relative_tolerance:
                status = AutocorrelationResolutionStatus.Unresolved
                diagnostics.append("replica Bartlett variance changes exceed the declared bandwidth tolerance")
        # A plateau on fewer than four bandwidths is weak evidence, not resolution.
        short = [r.name for r in self.layout.replicas if len(r.coordinates) < 4 * (self.maximum_lag + 1)]
        if short:
            status = AutocorrelationResolutionStatus.Unresolved
            diagnostics.append("fewer than four bandwidths of observations in replicas: " + ", ".join(short))
        diagnostics.append("lags use each replica's declared cadence; gaps and independent boundaries are retained")
        diagnostics.append("IID-centering field is the largest replica correction; factors use each replica's own correction")
        if status is AutocorrelationResolutionStatus.Unresolved and self.on_unresolved is UnresolvedAutocorrelationAction.Raise:
            raise UnresolvedAutocorrelation("; ".join(diagnostics))
        spectrum = factor_spectrum(factor)
        evidence = LongRunCovarianceEvidence(
            method=self, configuration_count=len(values), value_count=values.shape[1],
            maximum_lag=self.maximum_lag, iid_centering_correction=correction,
            numerical_rank=spectrum.numerical_rank, rank_tolerance=spectrum.rank_tolerance,
            covariance=CovarianceProjectionEvidence(None, 0, spectrum.minimum_eigenvalue,
                                                   spectrum.maximum_eigenvalue, 0.),
            estimator="replica-bartlett-with-gaps", source="https://doi.org/10.2307/1913610",
            autocorrelation=AutocorrelationResolutionEvidence(status, tuple(diagnostics)),
            bandwidth_scan_lags=(() if self.stability is None else (*self.stability.comparison_lags, self.maximum_lag)),
            bandwidth_comparisons=tuple(comparisons),
            maximum_relative_variance_change=(max(x.maximum_relative_variance_change for x in comparisons) if comparisons else None),
            covariance_representation="positive-semidefinite-factor",
        )
        return CovarianceFactorEstimate(values.mean(axis=0), factor, evidence)
