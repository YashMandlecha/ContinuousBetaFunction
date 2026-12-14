"""Opt-in Bayesian covariance preparation after ensemble averaging.

Sampling law: Kiefer & Vogelsang (2005), Econometric Theory 21, 1130,
Definition 1/Theorem 1, https://kiefer.economics.cornell.edu/newasym2.pdf;
Sun (2014), J. Econometrics 178, 659, manuscript equations (7)-(9),
https://escholarship.org/content/qt8x8307rz/qt8x8307rz.pdf.

Bayesian invariant-prior inversion and proper-prior importance reweighting
are toolkit derivations documented in docs/covariance-uncertainty.md.
Finite kernel quadrature and finite Monte Carlo integration are explicit
numerical approximations. This does not supply unobserved slow-tail covariance.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import platform
from pathlib import Path
import tempfile
import time

import gvar as gv
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from ..core.artifact_metadata import load_npz, save_npz
from .process import ProcessedEnsemble
from .statistics.bartlett import BartlettLongRunCovariance, TieredBartlettLongRunCovariance


_ARTIFACT_KIND = 'prepared-covariance-likelihood'
_CHECKPOINT_ARRAYS = ('mean', 'covariance', 'precision', 'determinants', 'weights')


class CovariancePreparationError(ValueError):
    """Invalid summary, unsupported approximation, or exhausted resource budget."""


def _array(value):
    result = np.array(value, dtype=float, copy=True)
    if not np.all(np.isfinite(result)):
        raise CovariancePreparationError('Nonfinite numerical summary')
    # bytes-backed arrays cannot be made writeable by a result consumer.
    return np.frombuffer(result.tobytes(), dtype=float).reshape(result.shape)


def _digest(header, arrays):
    digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
    for array in arrays:
        digest.update(str(array.shape).encode())
        for block in np.nditer(array, flags=['external_loop', 'buffered', 'zerosize_ok'],
                               op_flags=['readonly'], op_dtypes=['<f8'],
                               order='C', buffersize=65536):
            digest.update(block.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class EnsembleMeanSummary:
    """Normalized coupling means with one jointly extracted ensemble covariance.

    Coordinates are (flow, operator, time). Input provenance is descriptive;
    a digest computed from current input files would not certify a past run.
    """
    identity: tuple[str, ...]
    coordinates: tuple[tuple[str, str, float], ...]
    mean: np.ndarray
    covariance: np.ndarray
    configuration_count: int
    maximum_lag: int
    centering_multiplier: float
    provenance: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, 'mean', _array(self.mean))
        object.__setattr__(self, 'covariance', _array(self.covariance))
        object.__setattr__(self, 'identity', tuple(self.identity))
        object.__setattr__(self, 'coordinates', tuple(tuple(c) for c in self.coordinates))
        object.__setattr__(self, 'provenance', tuple(self.provenance))
        d = len(self.coordinates)
        if not d or self.mean.shape != (d,) or self.covariance.shape != (d, d):
            raise CovariancePreparationError('Summary coordinate/array shapes disagree')
        if len(set(self.coordinates)) != d:
            raise CovariancePreparationError('Duplicate observation coordinates')
        if not all(np.isfinite(c[2]) for c in self.coordinates):
            raise CovariancePreparationError('Nonfinite flow coordinate')
        n, m = self.configuration_count, self.maximum_lag
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (n, m)) or not 0 <= m < n or n < 2:
            raise CovariancePreparationError('Require integer N >= 2 and 0 <= lag < N')
        if not np.isfinite(self.centering_multiplier) or self.centering_multiplier <= 0:
            raise CovariancePreparationError('Invalid Bartlett centering multiplier')
        if not np.allclose(self.covariance, self.covariance.T, rtol=1e-12, atol=0):
            raise CovariancePreparationError('Covariance is not symmetric')

    @classmethod
    def from_processed(cls, ensemble: ProcessedEnsemble, *, channels,
                       times: tuple[float, ...] | None = None, provenance=()):
        """Batch-extract selected channels and exact recorded times; no thinning default.

        Derivative beta values are not added as independent observations.
        Selecting coordinates declares the domain of a NEW covariance analysis.
        """
        channels = tuple(channels)
        if not channels or len(set(channels)) != len(channels):
            raise CovariancePreparationError('Declare distinct nonempty channels')
        lookup = {(c.flow, c.observable): c for c in ensemble.channels}
        try:
            selected = [lookup[key] for key in channels]
        except KeyError as exc:
            raise CovariancePreparationError(f'Missing channel {exc.args[0]}') from exc
        evidence = selected[0].statistics
        if not isinstance(evidence.method, (BartlettLongRunCovariance, TieredBartlettLongRunCovariance)):
            raise CovariancePreparationError('Fixed-b preparation requires a Bartlett estimate')
        if any(c.statistics is not evidence for c in selected):
            raise CovariancePreparationError('Selected channels do not share statistics evidence')
        if times is not None:
            times = tuple(times)
            if not times or len(set(times)) != len(times):
                raise CovariancePreparationError('Declare distinct nonempty times')
        values, coordinates = [], []
        for channel in selected:
            indices = range(len(channel.flow_times)) if times is None else []
            if times is not None:
                try:
                    indices = [channel.flow_times.index(t) for t in times]
                except ValueError as exc:
                    raise CovariancePreparationError('A requested time is absent from a channel') from exc
            for i in indices:
                coordinates.append((channel.flow, channel.observable, channel.flow_times[i]))
                values.append(channel.coupling[i])
        values = np.asarray(values, dtype=object)
        diagnostic = f'autocorrelation-resolution:{evidence.autocorrelation.status.value}'
        return cls(tuple(str(v) for v in ensemble.key.identity), tuple(coordinates),
                   gv.mean(values), gv.evalcov(values), evidence.configuration_count,
                   evidence.maximum_lag, evidence.iid_centering_correction,
                   tuple(provenance) + (diagnostic, repr(evidence.method),
                     *(repr(c.correction) for c in selected if hasattr(c, 'correction')),
                     'gvar-lineage-cut; selected joint covariance retained'))


@dataclass(frozen=True)
class InvariantCovariancePrior:
    """Explicit improper reference prior |Omega|^(-(d+1)/2).

    Dimension-dependent; not a selected production prior. Only conditional
    density given the covariance summary is normalized; absolute evidence has
    an arbitrary prior constant.
    """


@dataclass(frozen=True)
class InverseWishartCovariancePrior:
    """Proper prior on the LONG-RUN covariance Omega, not covariance of mean.

    The caller declares degrees of freedom and a positive definite scale in
    the actual normalized observation coordinates. No data-derived default.
    """
    degrees_of_freedom: float
    scale: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, 'scale', _array(self.scale))
        if self.scale.ndim != 2 or self.scale.shape[0] != self.scale.shape[1]:
            raise CovariancePreparationError('Prior scale must be square')
        d = len(self.scale)
        if not np.isfinite(self.degrees_of_freedom) or self.degrees_of_freedom <= d-1:
            raise CovariancePreparationError('Proper inverse-Wishart requires df > d-1')
        _cholesky(self.scale)


@dataclass(frozen=True)
class HuangWandCovariancePrior:
    """Proper hierarchical IW prior, specified by nu and long-run SD scales.

    Huang & Wand (2013), equation (2), doi:10.1214/13-BA815.
    Marginal SDs are half-t(nu, scales); nu=2 gives uniform marginal
    correlations, but not conditional independence of scales and shape.
    Finite scales are mandatory; broad scales do not recover the invariant
    prior. No scale is inferred from the observed covariance.
    """
    degrees_of_freedom: float
    scales: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, 'scales', _array(self.scales))
        if (isinstance(self.degrees_of_freedom, bool)
                or not np.isfinite(self.degrees_of_freedom)
                or self.degrees_of_freedom <= 0):
            raise CovariancePreparationError('Huang-Wand requires finite nu > 0')
        if self.scales.ndim != 1 or not self.scales.size or np.any(self.scales <= 0):
            raise CovariancePreparationError('Declare finite positive long-run SD scales')


def _huang_wand_log_weights(q, logdet, inverse_root, count, prior):
    """Marginal HW/reference prior ratio, up to one Q-independent constant.

    P=L_C^-T Q L_C^-1/N. Integrating latent scales here preserves their
    conditioning on S; mixing normalized IW likelihoods with p(a) would not.
    """
    # Cholesky squares avoid cancellation in precision diagonal quadratic forms.
    transformed = np.linalg.cholesky(q).swapaxes(1, 2) @ inverse_root
    log_diagonal = np.log(np.sum(transformed**2, axis=1))-np.log(count)
    nu = prior.degrees_of_freedom
    d = len(prior.scales)
    brackets = np.logaddexp(np.log(nu)+log_diagonal, -2*np.log(prior.scales))
    result = .5*(nu+(d-1))*logdet-.5*(nu+d)*brackets.sum(axis=1)
    if not np.all(np.isfinite(result)):
        raise CovariancePreparationError('Huang-Wand weights are numerically nonfinite')
    return result


def _cholesky(matrix):
    if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=0):
        raise CovariancePreparationError('Matrix is not symmetric')
    try:
        return np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise CovariancePreparationError('Positive definite covariance required; no automatic rank repair') from exc


def _continuous_kernel_moments(b):
    """Exact first two spectral moments of centered triangular kernel.

    tr(PKP)=1-h; tr((PKP)^2)=int K^2-2 int g^2+h^2,
    with g(r)=int K(r,s)ds and h=int g. g is piecewise quadratic;
    three-point Gauss integration integrates g^2 exactly on each piece.
    This algebraic resolution oracle is a toolkit derivation.
    """
    nodes, weights = np.polynomial.legendre.leggauss(3)
    cuts = sorted(set((0., b, 1-b, 1.)))
    integral = 0.
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        r = (lo+hi)/2 + (hi-lo)*nodes/2
        g = b-np.maximum(b-r, 0)**2/(2*b)-np.maximum(b-1+r, 0)**2/(2*b)
        integral += (hi-lo)/2*np.dot(weights, g*g)
    h = b-b*b/3
    return 1-h, 2*(2*b/3-b*b/6-2*integral+h*h)


@dataclass(frozen=True)
class FixedBartlettPreparation:
    """Explicit finite quadrature and Monte Carlo configuration; deterministic seed."""
    kernel_steps: int = 256
    draws: int = 2048
    batch_size: int = 32
    seed: int = 0
    memory_limit_mib: float = 512
    deadline_seconds: float = 240
    minimum_prior_ess: float = 100
    kernel_moment_tolerance: float = .01

    def __post_init__(self):
        for key in ('kernel_steps', 'draws', 'batch_size', 'seed'):
            v = getattr(self, key)
            if isinstance(v, bool) or not isinstance(v, int) or v < (0 if key == 'seed' else 2):
                raise CovariancePreparationError(f'Invalid {key}')
        for key in ('memory_limit_mib', 'deadline_seconds', 'minimum_prior_ess', 'kernel_moment_tolerance'):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise CovariancePreparationError(f'Invalid {key}')
        if self.minimum_prior_ess > self.draws:
            raise CovariancePreparationError('Minimum ESS exceeds draw count')

    def prepare(self, summary: EnsembleMeanSummary, *, prior):
        """Prepare a conditional covariance mixture; prior choice is mandatory.

        Uses one worker; cap BLAS threads through the caller's execution setup.
        Memory is preflighted before allocating the kernel or draw bank.
        The deadline is checked between batches (not a hard subprocess limit).
        """
        start = time.monotonic()
        d, k = len(summary.mean), self.kernel_steps
        if d >= k or d >= summary.configuration_count:
            raise CovariancePreparationError('Dimension must be below kernel steps and history length')
        # Conservative live-array estimate, including eigensolver and sample work.
        estimated = 8*(8*k*k + 8*self.draws*d*d + 6*self.batch_size*k*d + 4*d*d)
        if estimated > self.memory_limit_mib*1024**2:
            raise CovariancePreparationError(f'Preparation estimate {estimated/1024**2:.1f} MiB exceeds budget')
        root = _cholesky(summary.covariance)
        covariance_eigenvalues = np.linalg.eigvalsh(summary.covariance)
        rank_tolerance = d*np.finfo(float).eps*max(covariance_eigenvalues)
        rank = int(np.count_nonzero(covariance_eigenvalues > rank_tolerance))
        if rank < d:
            raise CovariancePreparationError('Selected covariance is numerically rank deficient; declare a supported domain')
        b = (summary.maximum_lag+1)/summary.configuration_count
        grid = (np.arange(k)+.5)/k
        kernel = np.maximum(1-abs(grid[:, None]-grid[None, :])/b, 0)
        kernel = kernel-kernel.mean(0)-kernel.mean(1)[:, None]+kernel.mean()
        eig = np.linalg.eigvalsh(kernel/k)*summary.centering_multiplier
        tolerance = k*np.finfo(float).eps*max(abs(eig))
        if min(eig) < -tolerance:
            raise CovariancePreparationError('Kernel quadrature is not positive semidefinite')
        eig = eig[eig > tolerance]
        if len(eig) < d:
            raise CovariancePreparationError('Too few kernel modes for observation dimension')
        expected_trace, expected_variance = _continuous_kernel_moments(b)
        expected_trace *= summary.centering_multiplier
        expected_variance *= summary.centering_multiplier**2
        moment_errors = (abs(sum(eig)/expected_trace-1),
                         abs(2*np.sum(eig**2)/expected_variance-1))
        if max(moment_errors) > self.kernel_moment_tolerance:
            raise CovariancePreparationError(
                f'Kernel grid under-resolved: trace/variance relative errors {moment_errors}; '
                'increase kernel_steps within the resource budget')
        if isinstance(prior, InverseWishartCovariancePrior):
            if prior.scale.shape != (d, d):
                raise CovariancePreparationError('Prior scale/domain mismatch')
            # S=N*C; whiten the prior scale into Q coordinates.
            left = solve_triangular(root, prior.scale, lower=True)
            scale = solve_triangular(root, left.T, lower=True).T/summary.configuration_count
            prior_info = {'kind': 'inverse-wishart', 'df': prior.degrees_of_freedom,
                          'scale': prior.scale.tolist(), 'units': 'long-run-covariance'}
        elif isinstance(prior, InvariantCovariancePrior):
            prior_info = {'kind': 'improper-congruence-invariant', 'dimension': d}
        elif isinstance(prior, HuangWandCovariancePrior):
            if prior.scales.shape != (d,):
                raise CovariancePreparationError('Prior scales/domain mismatch')
            inverse_root = solve_triangular(root, np.eye(d), lower=True)
            prior_info = {'kind': 'huang-wand', 'df': prior.degrees_of_freedom,
                          'scales': prior.scales.tolist(), 'units': 'long-run-standard-deviation'}
        else:
            raise CovariancePreparationError('Declare a supported explicit covariance prior')
        rng = np.random.default_rng(self.seed)
        matrices, determinants, weights = [], [], []
        for first in range(0, self.draws, self.batch_size):
            if time.monotonic()-start > self.deadline_seconds:
                raise CovariancePreparationError('Covariance preparation deadline exceeded')
            count = min(self.batch_size, self.draws-first)
            z = rng.normal(size=(count, len(eig), d))*np.sqrt(eig)[None, :, None]
            q = np.einsum('rki,rkj->rij', z, z)
            sign, ld = np.linalg.slogdet(q)
            if not np.all(sign > 0):
                raise CovariancePreparationError('A covariance draw is singular')
            lw = np.zeros(count)
            if isinstance(prior, InverseWishartCovariancePrior):
                lw = prior.degrees_of_freedom*ld/2 - np.einsum('ij,rji->r', scale, q)/2
            elif isinstance(prior, HuangWandCovariancePrior):
                lw = _huang_wand_log_weights(q, ld, inverse_root,
                                             summary.configuration_count, prior)
            matrices.append(q); determinants.append(ld); weights.append(lw)
        q = np.concatenate(matrices)
        ld = np.concatenate(determinants)
        lw = np.concatenate(weights); lw -= logsumexp(lw)
        ess = float(np.exp(-logsumexp(2*lw)))
        if ess < self.minimum_prior_ess:
            raise CovariancePreparationError(f'Prior importance ESS {ess:.1f} below declared minimum')
        metadata = {'schema': 1, 'sampling_model': 'fixed-b-bartlett-summary',
                    'implementation': 'centered-kernel-gaussian-tilting-v3',
                    'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    'python_version': platform.python_version(), 'numpy_version': np.__version__,
                    'prior': prior_info, 'configuration': self.__dict__,
                    'selected_covariance_rank': rank, 'rank_tolerance': float(rank_tolerance),
                    'covariance_condition_number': float(max(covariance_eigenvalues)/min(covariance_eigenvalues)),
                    'prior_ess': ess, 'kernel_trace': float(sum(eig)),
                    'kernel_modes': len(eig), 'bandwidth_ratio': b,
                    'kernel_eigenvalues': eig.tolist(),
                    'kernel_trace_relative_error': float(moment_errors[0]),
                    'kernel_variance_relative_error': float(moment_errors[1]),
                    'seconds': time.monotonic()-start,
                    'estimated_memory_mib': estimated/1024**2}
        return PreparedCovarianceLikelihood(summary, q, ld, lw, json.dumps(metadata, sort_keys=True))


@dataclass(frozen=True)
class LikelihoodEvaluation:
    log_density: float
    relative_mc_standard_error: float
    residual_effective_draws: float


@dataclass(frozen=True)
class PreparedCovarianceLikelihood:
    """Prepared normalized covariance integral on one observation domain.

    Reusable for new mean predictions in these coordinates. This object is
    not the final covariance posterior after observing a physics residual.
    Kernel/seed metadata drive residual-dependent tilted integration. The
    stored precision bank remains a reference, not the tail quadrature rule.
    """
    summary: EnsembleMeanSummary
    precision_draws: np.ndarray
    log_determinants: np.ndarray
    log_weights: np.ndarray
    _metadata_json: str

    def __post_init__(self):
        for key in ('precision_draws', 'log_determinants', 'log_weights'):
            object.__setattr__(self, key, _array(getattr(self, key)))
        d, r = len(self.summary.mean), len(self.log_weights)
        if self.precision_draws.shape != (r, d, d) or self.log_determinants.shape != (r,) or r < 2:
            raise CovariancePreparationError('Invalid mixture shapes')
        if not np.allclose(self.precision_draws, self.precision_draws.swapaxes(1, 2), rtol=1e-12, atol=0):
            raise CovariancePreparationError('Mixture precision is not symmetric')
        if abs(logsumexp(self.log_weights)) > 1e-10:
            raise CovariancePreparationError('Mixture weights are not normalized')
        _cholesky(self.summary.covariance)
        try:
            roots = np.linalg.cholesky(self.precision_draws)
        except np.linalg.LinAlgError as exc:
            raise CovariancePreparationError('Mixture precision is not positive definite') from exc
        ld = 2*np.log(np.diagonal(roots, axis1=1, axis2=2)).sum(axis=1)
        if not np.allclose(ld, self.log_determinants, atol=1e-10, rtol=1e-10):
            raise CovariancePreparationError('Mixture determinant metadata mismatch')
        if self.metadata.get('schema') != 1:
            raise CovariancePreparationError('Unsupported covariance metadata schema')

    @property
    def metadata(self):
        """Detached metadata copy; callers cannot mutate the scientific record."""
        return json.loads(self._metadata_json)

    def reference_noise_distribution(self, *, memory_limit_mib=512):
        """Joint noise under the finite covariance bank conditioned on S.

        Carries the existing invariant/proper-prior bank weights and covariance
        C=L Q^-1 L.T. This is a finite-bank approximation for propagation, not
        the residual-tilted evaluator, a physics posterior, or a tail-accuracy
        certificate. Use evaluate() for the established likelihood integration.
        """
        from ..core.distributions import JointDistribution, DistributionError
        estimate = 3 * self.precision_draws.nbytes + 4 * self.summary.covariance.nbytes
        if not np.isfinite(memory_limit_mib) or memory_limit_mib <= 0 or estimate > memory_limit_mib * 1024**2:
            raise DistributionError('Bartlett distribution adapter exceeds memory budget')
        labels = tuple(json.dumps(c, separators=(',', ':')) for c in self.summary.coordinates)
        identity = _digest({'identity': self.summary.identity, 'coordinates': self.summary.coordinates},
                           [self.summary.mean, self.summary.covariance, self.precision_draws, self.log_weights])
        return JointDistribution(
            labels, np.zeros((1, len(labels))), self.log_weights,
            _cholesky(self.summary.covariance)[None], 'Bartlett-S-bank:' + identity,
            self.summary.provenance + (
                'Finite reference-bank approximation: covariance conditioned on S; zero-mean observation noise',
                'Not the residual-tilted likelihood evaluator; not a physics posterior',
                json.dumps(self.metadata, sort_keys=True),
            ), np.linalg.cholesky(self.precision_draws), True, memory_limit_mib,
        )

    def evaluate(self, mean_prediction, *, maximum_relative_mc_error=.05,
                 minimum_residual_ess=100) -> LikelihoodEvaluation:
        """Evaluate with residual-dependent Gaussian tilting and accuracy guards.

        The exact expectation is normalized. Finite tilted integration is an
        approximation to it, rather than a frozen normalized Gaussian mixture.
        An externally supplied finite bank without kernel metadata is evaluated
        directly (useful for analytic numerical oracles).
        """
        for value in (maximum_relative_mc_error, minimum_residual_ess):
            if not np.isfinite(value) or value <= 0:
                raise CovariancePreparationError('Invalid likelihood integration accuracy threshold')
        prediction = np.asarray(mean_prediction, dtype=float)
        if prediction.shape != self.summary.mean.shape or not np.all(np.isfinite(prediction)):
            raise CovariancePreparationError('Mean prediction/domain mismatch')
        root = _cholesky(self.summary.covariance)
        residual = solve_triangular(root, self.summary.mean-prediction, lower=True)
        if 'kernel_eigenvalues' in self.metadata:
            result = self._evaluate_tilted(root, residual)
            if result.relative_mc_standard_error > maximum_relative_mc_error or result.residual_effective_draws < minimum_residual_ess:
                raise CovariancePreparationError('Residual likelihood integration accuracy insufficient; increase draws and check independent seeds')
            return result
        log_density = (.5*self.log_determinants - .5*len(residual)*np.log(2*np.pi)
                       - np.log(np.diag(root)).sum()
                       - .5*np.einsum('i,rij,j->r', residual, self.precision_draws, residual))
        if not np.all(np.isfinite(log_density)):
            raise CovariancePreparationError('Residual exceeds numerical likelihood range')
        total = float(logsumexp(log_density+self.log_weights))
        posterior_weights = np.exp(log_density+self.log_weights-total)
        delta = posterior_weights-np.exp(self.log_weights)
        r = len(delta)
        # Self-normalized importance-ratio delta-method SE, conditional on kernel quadrature.
        error = float(np.sqrt(r/(r-1)*np.sum(delta**2)))
        ess = float(1/np.sum(posterior_weights**2))
        if error > maximum_relative_mc_error or ess < minimum_residual_ess:
            raise CovariancePreparationError('Residual likelihood integration accuracy insufficient')
        return LikelihoodEvaluation(total, error, ess)

    def _evaluate_tilted(self, root, residual):
        """Analytically absorb exp[-tr(AQ)/2] into independent Gaussian rows.

        For Q=sum lambda_j z_j z_j^T, Z(A)=prod det(I+lambda_j A)^(-1/2).
        Tilted rows have covariance (I+lambda_j A)^(-1). The remaining
        determinant moment is integrated with common standard-normal draws.
        This Gaussian change of measure is a toolkit algebraic derivation.
        """
        metadata = self.metadata
        eig = np.asarray(metadata['kernel_eigenvalues'])
        config = metadata['configuration']
        d = len(residual)
        prior = metadata['prior']
        hw_prior = None
        inverse_root = None
        scale = np.zeros((d, d)); nu = 0.
        if prior['kind'] == 'inverse-wishart':
            left = solve_triangular(root, np.asarray(prior['scale']), lower=True)
            scale = solve_triangular(root, left.T, lower=True).T/self.summary.configuration_count
            nu = prior['df']
        elif prior['kind'] == 'huang-wand':
            hw_prior = HuangWandCovariancePrior(prior['df'], prior['scales'])
            if hw_prior.scales.shape != (d,):
                raise CovariancePreparationError('Prior scales/domain mismatch')
            inverse_root = solve_triangular(root, np.eye(d), lower=True)
        elif prior['kind'] != 'improper-congruence-invariant':
            raise CovariancePreparationError('Unknown covariance prior in kernel metadata')
        start = time.monotonic()

        def moment(matrix, power):
            if power == 0 and hw_prior is None:
                return 0., np.zeros(config['draws'])
            a, u = np.linalg.eigh(matrix)
            if min(a) < -1e-10*max(1., max(a)):
                raise CovariancePreparationError('Gaussian tilt is not positive semidefinite')
            a = np.maximum(a, 0)
            factors = 1+eig[:, None]*a[None, :]
            log_z = -.5*np.log(factors).sum()
            inverse_roots = 1/np.sqrt(factors)
            rng = np.random.default_rng(config['seed'])
            terms = []
            for first in range(0, config['draws'], config['batch_size']):
                if time.monotonic()-start > config['deadline_seconds']:
                    raise CovariancePreparationError('Tilted likelihood evaluation deadline exceeded')
                count = min(config['batch_size'], config['draws']-first)
                z = rng.normal(size=(count, len(eig), d))
                z = ((z@u)*inverse_roots[None, :, :])@u.T
                q = np.einsum('rki,k,rkj->rij', z, eig, z)
                sign, ld = np.linalg.slogdet(q)
                if not np.all(sign > 0) or not np.all(np.isfinite(ld)):
                    raise CovariancePreparationError('Tilted determinant moment failed')
                log_term = power*ld
                if hw_prior is not None:
                    log_term += _huang_wand_log_weights(q, ld, inverse_root,
                                      self.summary.configuration_count, hw_prior)
                terms.extend(log_term)
            return float(log_z), np.asarray(terms)

        log_z_num, numerator = moment(scale+np.outer(residual, residual), (nu+1)/2)
        log_z_den, denominator = moment(scale, nu/2)
        log_num, log_den = logsumexp(numerator), logsumexp(denominator)
        density = (-.5*d*np.log(2*np.pi)-np.log(np.diag(root)).sum()
                   +log_z_num+log_num-log_z_den-log_den)
        if not np.isfinite(density):
            raise CovariancePreparationError('Tilted likelihood is nonfinite')
        num_weights = np.exp(numerator-log_num)
        den_weights = np.exp(denominator-log_den)
        r = len(num_weights)
        error = np.sqrt(r/(r-1)*np.sum((num_weights-den_weights)**2))
        ess = min(1/np.sum(num_weights**2), 1/np.sum(den_weights**2))
        return LikelihoodEvaluation(float(density), float(error), float(ess))

    def save(self, path):
        """Atomic numeric checkpoint; preserves kernel, seed and reference bank."""
        path = Path(path)
        s = self.summary
        header = {'preparation': self.metadata, 'identity': s.identity,
                  'coordinates': s.coordinates, 'configuration_count': s.configuration_count,
                  'maximum_lag': s.maximum_lag, 'centering_multiplier': s.centering_multiplier,
                  'provenance': s.provenance}
        header['sha256'] = _digest(header, (s.mean, s.covariance, self.precision_draws,
                                           self.log_determinants, self.log_weights))
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            try:
                save_npz(output, _ARTIFACT_KIND,
                         details=dict(identity=s.identity, configuration_count=s.configuration_count,
                                      coordinate_count=len(s.coordinates), complete=True),
                         header=np.array(json.dumps(header, sort_keys=True)), mean=s.mean,
                         covariance=s.covariance, precision=self.precision_draws,
                         determinants=self.log_determinants, weights=self.log_weights)
                output.flush(); os.fsync(output.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        try:
            with load_npz(path, _ARTIFACT_KIND) as record:
                h = json.loads(str(record['header']))
                expected = h.pop('sha256')
                arrays = tuple(record[key] for key in _CHECKPOINT_ARRAYS)
            if expected != _digest(h, arrays):
                raise CovariancePreparationError('Covariance checkpoint checksum mismatch')
            if h['preparation']['schema'] != 1:
                raise CovariancePreparationError('Unsupported covariance checkpoint schema')
            mean, covariance, precision, determinants, weights = arrays
            summary = EnsembleMeanSummary(tuple(h['identity']), tuple(tuple(c) for c in h['coordinates']),
                                          mean, covariance, h['configuration_count'], h['maximum_lag'],
                                          h['centering_multiplier'], tuple(h['provenance']))
            return cls(summary, precision, determinants, weights,
                       json.dumps(h['preparation'], sort_keys=True))
        except (KeyError, OSError, TypeError, ValueError, EOFError) as exc:
            if isinstance(exc, CovariancePreparationError):
                raise
            raise CovariancePreparationError(f'Invalid covariance checkpoint: {exc}') from exc
