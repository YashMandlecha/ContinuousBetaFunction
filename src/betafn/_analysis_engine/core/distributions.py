"""Joint weighted distributions with shared conditional Gaussian noise.

This is a representation of an explicitly supplied probability measure, not
a covariance estimator or likelihood construction. Gaussian components use
rectangular factors; neither inversion nor rank truncation is needed.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import os
import tempfile
import zipfile

import gvar as gv
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from .artifact_metadata import load_npz, save_npz


_ARTIFACT_KIND = 'joint-distribution'


class DistributionError(ValueError):
    """Invalid distribution, lost dependence, or exceeded allocation budget."""


def _frozen(value):
    a = np.asarray(value, dtype=np.float64)
    # Share only intrinsically immutable buffers, never a mutable caller array.
    base = a
    while isinstance(base, np.ndarray):
        base = base.base
    if isinstance(base, bytes) and not a.flags.writeable:
        return a
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(a.shape)


def _hash(header, arrays=()):
    h = hashlib.sha256(json.dumps(header, sort_keys=True, allow_nan=False).encode())
    for a in arrays:
        h.update(str(a.shape).encode())
        # Preserve C-order checkpoint identities without a whole-array byte copy.
        for chunk in np.nditer(a, flags=['external_loop', 'buffered', 'zerosize_ok'],
                               op_flags=['readonly'], op_dtypes=['<f8'],
                               order='C', buffersize=65536):
            h.update(chunk.tobytes())
    return h.hexdigest()


def _budget(nbytes, limit):
    if not np.isfinite(limit) or limit <= 0:
        raise DistributionError('Memory limit must be finite and positive')
    if nbytes > limit * 1024**2:
        raise DistributionError(f'Allocation estimate {nbytes / 1024**2:.1f} MiB exceeds {limit:g} MiB budget')


def _center_logs(values):
    """Center in extended precision; never silently zero finite log support."""
    values = np.asarray(values, dtype=np.longdouble)
    active = np.isfinite(values)
    if not np.any(active) or np.any(np.isnan(values)) or np.any(values == np.inf):
        raise DistributionError('Invalid log weights')
    shift = np.max(values[active])
    centered = values - shift
    if np.any(centered[active] < -np.finfo(float).max):
        raise DistributionError('Finite log-weight range exceeds numerical representation')
    return np.asarray(centered, dtype=float), shift


@dataclass(frozen=True, eq=False)
class JointDistribution:
    """A finite weighted joint measure, optionally with Gaussian components.

    Conditional on component k, x = means[k] + basis[k] R[k] z, z~N(0,I).
    A leading dimension of one shares means/basis/roots across components.
    If precision_roots=True, R[k]=inv(roots[k].T), evaluated by a solve.
    With roots=None, R=I. With zero factor columns this is a weighted empirical
    measure. Coordinates label outputs, not independent random variables.

    source_id is an explicit identity for the same joint source/realization,
    not merely a distribution family name. Use different IDs for independent
    realizations, even if their numerical parameters coincide. Derived objects
    retain component ordering and latent noise axes. Join only related objects.
    Finite-bank moments do not establish existence of target-distribution moments.
    """
    coordinates: tuple[str, ...]
    means: np.ndarray
    log_weights: np.ndarray
    basis: np.ndarray
    source_id: str
    provenance: tuple[str, ...]
    roots: np.ndarray | None = None
    precision_roots: bool = False
    memory_limit_mib: float = 512
    _coupling: str = field(default='', repr=False)

    def __post_init__(self):
        coords = tuple(self.coordinates)
        provenance = tuple(self.provenance)
        if not coords or any(not isinstance(c, str) or not c for c in coords) or len(set(coords)) != len(coords):
            raise DistributionError('Require distinct nonempty string coordinates')
        if not isinstance(self.source_id, str) or not self.source_id:
            raise DistributionError('Declare a joint source identity')
        if not provenance or any(not isinstance(p, str) or not p for p in provenance):
            raise DistributionError('Declare distribution conditioning/provenance')
        m, w, b = (np.asarray(a, dtype=float) for a in (self.means, self.log_weights, self.basis))
        k, d = w.size, len(coords)
        if w.ndim != 1 or not k or np.any(np.isnan(w)) or np.any(w == np.inf) or not np.any(np.isfinite(w)):
            raise DistributionError('Invalid log weights')
        if m.ndim != 2 or m.shape[0] not in (1, k) or m.shape[1] != d:
            raise DistributionError('Component mean shapes disagree')
        if b.ndim != 3 or b.shape[0] not in (1, k) or b.shape[1] != d:
            raise DistributionError('Conditional factor shapes disagree')
        arrays = [m, b]
        if self.roots is not None:
            r = np.asarray(self.roots, dtype=float)
            if r.ndim != 3 or r.shape[0] not in (1, k) or r.shape[1:] != (b.shape[2], b.shape[2]):
                raise DistributionError('Latent root shapes disagree')
            if self.precision_roots and (np.any(np.diagonal(r, axis1=1, axis2=2) <= 0) or np.any(np.triu(r, 1) != 0)):
                raise DistributionError('Precision roots must be lower triangular with positive diagonals')
            arrays.append(r)
        elif self.precision_roots:
            raise DistributionError('Precision roots missing')
        if not all(np.all(np.isfinite(a)) for a in arrays):
            raise DistributionError('Nonfinite distribution values')
        _budget(2 * (sum(a.nbytes for a in arrays) + w.nbytes), self.memory_limit_mib)
        centered_weights, weight_offset = _center_logs(w)
        normalizer = weight_offset + np.longdouble(logsumexp(centered_weights))
        if abs(normalizer) > 8 * np.finfo(float).eps:
            # Subtract the offset first: max+log(sum(exp(...))) may round
            # back to max for huge offsets, otherwise yielding weights summing
            # to K instead of one even though every input log weight is finite.
            w = centered_weights - logsumexp(centered_weights)
        for key, value in [('coordinates', coords), ('provenance', provenance),
                           ('means', _frozen(m)), ('basis', _frozen(b)), ('log_weights', _frozen(w))]:
            object.__setattr__(self, key, value)
        if self.roots is not None:
            object.__setattr__(self, 'roots', _frozen(r))
        if not self._coupling:
            object.__setattr__(self, '_coupling', _hash([self.source_id, self.precision_roots], arrays))

    @classmethod
    def from_samples(cls, samples, *, coordinates, source_id, provenance,
                     log_weights=None, memory_limit_mib=512):
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 2:
            raise DistributionError('Samples must be a draws-by-coordinates matrix')
        w = np.zeros(len(samples)) if log_weights is None else log_weights
        return cls(tuple(coordinates), samples, w, np.empty((1, samples.shape[1], 0)),
                   source_id, tuple(provenance), memory_limit_mib=memory_limit_mib)

    @property
    def component_count(self):
        return len(self.log_weights)

    @property
    def latent_dimension(self):
        return self.basis.shape[2]

    @property
    def weights(self):
        return _frozen(np.exp(self.log_weights))

    @property
    def weight_effective_count(self):
        """Weight concentration only; not MCMC ESS or a tail-accuracy guarantee."""
        return float(np.exp(-logsumexp(2 * self.log_weights)))

    @property
    def storage_nbytes(self):
        return sum(a.nbytes for a in (self.means, self.log_weights, self.basis, self.roots) if a is not None)

    def _mean(self, k):
        return self.means[0 if len(self.means) == 1 else k]

    def _basis(self, k):
        return self.basis[0 if len(self.basis) == 1 else k]

    def component_factor(self, k):
        """One rectangular factor, without forming a covariance or bank of factors."""
        if not isinstance(k, (int, np.integer)) or not 0 <= k < self.component_count:
            raise DistributionError('Component index outside distribution')
        b = self._basis(k)
        if self.roots is None:
            return b
        root = self.roots[0 if len(self.roots) == 1 else k]
        result = solve_triangular(root, b.T, lower=True).T if self.precision_roots else b @ root
        if not np.all(np.isfinite(result)):
            raise DistributionError('Conditional factor exceeds numerical range')
        return _frozen(result)

    def _derive(self, coordinates, means, basis, operation, *, weights=None):
        return JointDistribution(tuple(coordinates), means,
                                 self.log_weights if weights is None else weights,
                                 basis, self.source_id, self.provenance + (operation,),
                                 self.roots, self.precision_roots, self.memory_limit_mib, self._coupling)

    def select(self, coordinates):
        coordinates = tuple(coordinates)
        try:
            indices = [self.coordinates.index(c) for c in coordinates]
        except ValueError as exc:
            raise DistributionError('Unknown coordinate') from exc
        return self._derive(coordinates, self.means[:, indices], self.basis[:, indices, :], 'coordinate selection')

    def affine(self, matrix, *, coordinates, offset=None):
        """Exact affine pushforward, including singular/duplicate derived quantities."""
        a = np.asarray(matrix, dtype=float)
        if a.shape != (len(coordinates), len(self.coordinates)) or not np.all(np.isfinite(a)):
            raise DistributionError('Affine map shape/values disagree')
        offset = np.zeros(len(coordinates)) if offset is None else np.asarray(offset, dtype=float)
        if offset.shape != (len(coordinates),) or not np.all(np.isfinite(offset)):
            raise DistributionError('Affine offset shape/values disagree')
        _budget(16 * len(coordinates) * (len(self.means) + len(self.basis) * self.latent_dimension), self.memory_limit_mib)
        return self._derive(coordinates, self.means @ a.T + offset, a @ self.basis, 'exact affine pushforward')

    def join(self, other):
        """Join descendants of the same measure; never infer independence."""
        if (self._coupling != other._coupling or self.source_id != other.source_id
                or not np.array_equal(self.log_weights, other.log_weights)
                or self.latent_dimension != other.latent_dimension
                or self.precision_roots != other.precision_roots
                or (self.roots is None) != (other.roots is None)
                or (self.roots is not None and not np.array_equal(self.roots, other.roots))):
            raise DistributionError('Join requires shared components, weights and latent noise; propagate/reweight jointly')
        nm, nb = max(len(self.means), len(other.means)), max(len(self.basis), len(other.basis))
        d = len(self.coordinates) + len(other.coordinates)
        _budget(16 * d * (nm + nb * self.latent_dimension), self.memory_limit_mib)
        means = np.concatenate([np.broadcast_to(x.means, (nm, len(x.coordinates))) for x in (self, other)], axis=1)
        basis = np.concatenate([np.broadcast_to(x.basis, (nb, len(x.coordinates), self.latent_dimension)) for x in (self, other)], axis=1)
        result = self._derive(self.coordinates + other.coordinates, means, basis, 'joint descendants concatenated')
        object.__setattr__(result, 'provenance', self.provenance + other.provenance + ('joint descendants concatenated',))
        return result

    def reweight(self, log_component_factor, *, reason):
        """Change component probabilities only; conditional Gaussians stay fixed.

        For Gaussian components, a likelihood depending on x generally ALSO
        updates the conditional law: this operation alone is not that update.
        Recompute weights whenever their parameter-dependent factors change.
        """
        a = np.asarray(log_component_factor, dtype=float)
        if a.shape != self.log_weights.shape or not isinstance(reason, str) or not reason:
            raise DistributionError('Declare one log factor per component and its conditioning reason')
        if np.any(np.isnan(a)) or np.any(a == np.inf) or not np.any(np.isfinite(a)):
            raise DistributionError('Invalid log weights in component update')
        active = np.isfinite(a) & np.isfinite(self.log_weights)
        if not np.any(active):
            raise DistributionError('Invalid log weights: old and new support do not overlap')
        shift = np.longdouble(np.max(a[active]))
        if np.array_equal(active, np.isfinite(self.log_weights)) and np.all(a[active] == shift):
            # Constant factors leave the measure (and sibling joins) identical.
            updated, normalizer = self.log_weights, shift
        else:
            updated = np.full(a.shape, -np.inf, dtype=np.longdouble)
            updated[active] = (a[active].astype(np.longdouble) - shift
                               + self.log_weights[active].astype(np.longdouble))
            updated, offset = _center_logs(updated)
            normalizer = shift + offset + np.longdouble(logsumexp(updated))
        return self._derive(self.coordinates, self.means, self.basis,
                            f'component reweighting: {reason}; log normalizer={normalizer}',
                            weights=updated)

    def mean(self):
        return self.means[0].copy() if len(self.means) == 1 else self.weights @ self.means

    def expectation_gradient(self, component_values, value_gradients, log_weight_gradients):
        """Derivative of a normalized weighted expectation, including weight changes.

        Inputs are (components, outputs), (components, outputs, parameters),
        and (components, parameters). Component values/derivatives must already
        include any within-component expectation. This does not differentiate
        an arbitrary likelihood or assume covariance weights are constant.
        """
        v, dv, score = (np.asarray(a, dtype=float) for a in
                        (component_values, value_gradients, log_weight_gradients))
        k = self.component_count
        if (v.ndim != 2 or v.shape[0] != k or score.ndim != 2 or score.shape[0] != k
                or dv.shape != (*v.shape, score.shape[1])
                or not all(np.all(np.isfinite(a)) for a in (v, dv, score))):
            raise DistributionError('Expectation derivative shapes/values disagree')
        w = self.weights
        result = np.einsum('k,kop->op', w, dv) + np.einsum('k,ko,kp->op', w, v - w @ v, score)
        if not np.all(np.isfinite(result)):
            raise DistributionError('Expectation gradient exceeds numerical range')
        return result

    def variance(self):
        """Finite-measure variance, evaluated through factors without d-by-d storage."""
        center = self.mean()
        result = np.zeros(len(center))
        for k, w in enumerate(self.weights):
            if w:
                f = self.component_factor(k)
                result += w * (np.einsum('ij,ij->i', f, f) + (self._mean(k) - center)**2)
        if not np.all(np.isfinite(result)):
            raise DistributionError('Variance exceeds numerical range')
        return result

    def covariance(self):
        """Explicit dense finite-measure covariance; select outputs first for large grids."""
        d = len(self.coordinates)
        _budget(24 * d * d + 16 * d * self.latent_dimension, self.memory_limit_mib)
        center, result = self.mean(), np.zeros((d, d))
        for k, w in enumerate(self.weights):
            if w:
                f, delta = self.component_factor(k), self._mean(k) - center
                result += w * (f @ f.T + np.outer(delta, delta))
        if not np.all(np.isfinite(result)):
            raise DistributionError('Covariance exceeds numerical range')
        return result

    def gaussian_approximation(self):
        """Explicit moment-matched GVars. Jointly export all quantities needing correlation.

        This discards mixture tails and cuts external ancestry. Separate calls
        create independent GVar sources; joining distributions first avoids that.
        """
        return gv.gvar_factory()(self.mean(), self.covariance())

    def linearize(self, function, *, coordinates, label):
        """Conditional first-order GVar AD; mixture weights are held fixed.

        Callable is a deterministic value map consuming/returning 1-D arrays.
        It must not inspect GVar uncertainty metadata or introduce additional
        random sources. This is explicitly a local approximation.
        For nonlinear pushforwards use sample(...).map_samples(...) instead.
        """
        if not self.latent_dimension:
            return self.map_samples(function, coordinates=coordinates, label=label)
        # Root differences do not change a deterministic value map's Jacobian
        # at shared means/basis. Retain shared output factors as well.
        k, d, r = max(len(self.means), len(self.basis)), len(coordinates), self.latent_dimension
        _budget(24 * k * d * (r + 1) + 32 * len(self.coordinates) * r, self.memory_limit_mib)
        means, basis = np.empty((k, d)), np.empty((k, d, r))
        # Differentiate with respect to latent coordinates BEFORE the component
        # root. Keep that root and its shared axes, permitting joins with inputs.
        for i in range(k):
            factory = gv.gvar_factory()
            z = factory(np.zeros(r), np.ones(r))
            allowed = {int(a.internaldata[1].indices()[0]) for a in z}
            x = np.array([gv.gvar_function(z, m, row) for m, row in zip(self._mean(i), self._basis(i))], dtype=object)
            y = np.asarray(function(x), dtype=object)
            if y.shape != (d,):
                raise DistributionError('Transform output shape disagrees with coordinates')
            for j, value in enumerate(y):
                if isinstance(value, gv.GVar):
                    if value.cov is not z[0].cov:
                        raise DistributionError('Transform introduced foreign GVar sources')
                    if not set(map(int, value.internaldata[1].indices())).issubset(allowed):
                        raise DistributionError('Transform introduced additional GVar sources')
                    means[i, j], basis[i, j] = gv.mean(value), gv.deriv(value, z)
                else:
                    means[i, j], basis[i, j] = float(value), 0
        return self._derive(coordinates, means, basis, 'conditional first-order GVar approximation: ' + label)

    def sample(self, count, *, seed, batch_size=256):
        """Draw the joint finite mixture. Same seed/count couples related descendants.

        Component choices and latent normal draws use separate deterministic
        streams; results do not depend on batching or selected output dimension.
        """
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1 for v in (count, batch_size)):
            raise DistributionError('Count and batch size must be positive integers')
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise DistributionError('Declare a nonnegative integer sampling seed')
        seed, count, batch_size = int(seed), int(count), int(batch_size)
        d, r = len(self.coordinates), self.latent_dimension
        _budget(24 * count * d + 16 * batch_size * (d + r) + 16 * d * r, self.memory_limit_mib)
        sequences = np.random.SeedSequence(seed).spawn(2)
        choices = np.random.default_rng(sequences[0]).choice(self.component_count, count, p=self.weights)
        rng = np.random.default_rng(sequences[1])
        values = np.empty((count, d))
        for start in range(0, count, batch_size):
            stop = min(count, start + batch_size)
            z = rng.standard_normal((stop - start, r))
            for component in np.unique(choices[start:stop]):
                indices = np.flatnonzero(choices[start:stop] == component)
                latent = z[indices]
                if self.roots is not None:
                    root = self.roots[0 if len(self.roots) == 1 else component]
                    latent = (solve_triangular(root.T, latent.T, lower=False).T
                              if self.precision_roots else latent @ root.T)
                values[start + indices] = self._mean(component) + latent @ self._basis(component).T
        result = self.from_samples(values, coordinates=self.coordinates, source_id=self.source_id,
                                   provenance=self.provenance + (f'joint mixture sampling: seed={seed}, count={count}',),
                                   memory_limit_mib=self.memory_limit_mib)
        object.__setattr__(result, '_coupling', _hash([self._coupling, seed, count, np.__version__], [self.log_weights]))
        return result

    def map_samples(self, function, *, coordinates, label, batch_size=256):
        """Exact pushforward of a finite empirical measure, one joint row at a time."""
        if self.latent_dimension:
            raise DistributionError('Sample Gaussian components before nonlinear sample pushforward')
        if not isinstance(batch_size, int) or batch_size < 1:
            raise DistributionError('Batch size must be positive')
        _budget(24 * len(self.means) * len(coordinates), self.memory_limit_mib)
        values = np.empty((len(self.means), len(coordinates)))
        for start in range(0, len(values), batch_size):
            for i in range(start, min(len(values), start + batch_size)):
                row = np.asarray(function(self.means[i]), dtype=float)
                if row.shape != (len(coordinates),):
                    raise DistributionError('Transform output shape disagrees with coordinates')
                values[i] = row
        return self._derive(coordinates, values, np.empty((1, len(coordinates), 0)), 'joint sample pushforward: ' + label)

    def quantiles(self, probabilities):
        """Inverse empirical marginal CDFs; sample Gaussian components first."""
        if self.latent_dimension:
            raise DistributionError('Quantiles require joint samples')
        p = np.asarray(probabilities, dtype=float)
        if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
            raise DistributionError('Probabilities must lie in [0,1]')
        result = np.empty((len(p), len(self.coordinates)))
        values = np.broadcast_to(self.means, (self.component_count, len(self.coordinates)))
        weights = self.weights
        for j in range(len(self.coordinates)):
            order = np.argsort(values[:, j], kind='stable')
            order = order[weights[order] > 0]
            cdf = np.cumsum(weights[order]); cdf[-1] = 1
            result[:, j] = values[order[np.minimum(np.searchsorted(cdf, p), len(order)-1)], j]
        return result

    def save(self, path):
        """Atomic, numeric-only checkpoint including dependence identity."""
        self._save(path)

    def _save(self, path, *, details=None):
        path = Path(path)
        arrays = dict(means=self.means, log_weights=self.log_weights, basis=self.basis)
        if self.roots is not None:
            arrays['roots'] = self.roots
        header = dict(schema=1, coordinates=self.coordinates, source_id=self.source_id,
                      provenance=self.provenance, precision_roots=self.precision_roots,
                      coupling=self._coupling, memory_limit_mib=self.memory_limit_mib,
                      numpy_version=np.__version__, gvar_version=gv.__version__)
        header['checksum'] = _hash(header, arrays.values())
        details = dict(details or {}, source_id=self.source_id,
                       component_count=self.component_count, coordinate_count=len(self.coordinates),
                       complete=True)
        fd, temp = tempfile.mkstemp(dir=path.parent, suffix='.npz')
        try:
            with os.fdopen(fd, 'wb') as stream:
                save_npz(stream, _ARTIFACT_KIND, details=details,
                         metadata=np.array(json.dumps(header)), **arrays)
            os.replace(temp, path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)

    @classmethod
    def load(cls, path, *, memory_limit_mib=512):
        """Restore with an external size budget and content-integrity checks."""
        try:
            source = nullcontext(path) if hasattr(path, 'read') else Path(path).open('rb')
            with source as stream:
                with zipfile.ZipFile(stream) as archive:
                    _budget(3 * sum(i.file_size for i in archive.infolist()), memory_limit_mib)
                stream.seek(0)
                with load_npz(stream, _ARTIFACT_KIND) as data:
                    header = json.loads(str(data['metadata']))
                    if header['schema'] != 1:
                        raise DistributionError('Unsupported distribution schema')
                    arrays = {name: data[name] for name in ('means', 'log_weights', 'basis')}
                    if 'roots' in data.files:
                        arrays['roots'] = data['roots']
                    checksum = header.pop('checksum')
                    if checksum != _hash(header, arrays.values()):
                        raise DistributionError('Distribution checkpoint checksum mismatch')
            return cls(tuple(header['coordinates']), arrays['means'], arrays['log_weights'], arrays['basis'],
                       header['source_id'], tuple(header['provenance']), arrays.get('roots'),
                       header['precision_roots'], memory_limit_mib, header['coupling'])
        except (KeyError, OSError, TypeError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            if isinstance(exc, DistributionError):
                raise
            raise DistributionError(f'Invalid distribution checkpoint: {exc}') from exc
