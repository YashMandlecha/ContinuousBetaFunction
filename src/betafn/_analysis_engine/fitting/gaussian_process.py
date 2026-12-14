"""Gaussian-process remainder beyond the three exact gradient-flow loops.

    beta(u) = beta_3(u) F_p(z) + u^5 (1-z)^(5-p) sum_j c_j psi_j(z),  z = u/(u+u_c),

with independent standard-normal prior coefficients c_j. F_p is the polynomial
(1-z)^(4-p) sum_{j<3} C(3-p+j, j) z^j: it equals 1 + O(z^3), so the three known
loops stay exact, and vanishes like (1-z)^(4-p), so the mean function grows at
most like u^p at strong coupling. The remainder factor keeps both properties for
every realization. The psi_j are Karhunen--Loeve modes of a stationary kernel on
z in [0,1], computed by the Nystrom method on a fixed grid and truncated at a
declared fraction of the prior variance. The declared asymptotic power is a
smoothness/curvature prior for continuation; measured data need not reach it.

Kernels and Nystrom eigenfunctions: Rasmussen and Williams, Gaussian Processes
for Machine Learning (MIT Press, 2006), Secs. 4.2 and 4.3.2. The additive
three-loop structure, compactification, asymptotic factor and prior scale are
toolkit choices; see docs/gaussian-process-continuum.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import gvar as gv
import numpy as np
from scipy import linalg

from betafn._analysis_engine.core.errors import ConfigurationError

KERNELS = ('matern32', 'matern52', 'squared_exponential')
_RESOLUTION = 1e4      # retained eigenvectors resolved to ~1e-4 of their own norm or better


def _distance(z: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """|z - grid| for float or GVar z; the sign comes from the means (GVar lacks abs).

    Every kernel here has zero slope at r = 0, so a coincident point's sign is
    immaterial to the derivative the automatic differentiation propagates.
    """
    difference = z[:, None]-grid[None, :]
    if difference.dtype == object:
        return difference*np.sign(gv.mean(difference))
    return np.abs(difference)


def _kernel(name: str, distance: np.ndarray) -> np.ndarray:
    """Unit-amplitude stationary correlation at |z-z'|/length (float or GVar)."""
    r = distance if np.asarray(distance).dtype == object else np.asarray(distance, dtype=float)
    if name == 'matern32':
        s = np.sqrt(3.)*r
        return (1+s)*np.exp(-s)
    if name == 'matern52':
        s = np.sqrt(5.)*r
        return (1+s+s*s/3)*np.exp(-s)
    return np.exp(-r*r/2)


@dataclass(frozen=True)
class _Modes:
    grid: np.ndarray
    projector: np.ndarray      # grid x modes: sqrt(w) v_j / sqrt(lambda_j)
    eigenvalues: np.ndarray
    retained_fraction: float


def _reference(size: int) -> np.ndarray:
    """Fixed generic vector without the reflection symmetry z -> 1-z of the kernel matrix.

    Kernel eigenvectors are even or odd about z = 1/2, so a symmetric reference
    (or the largest component, which ties with its mirror image) cannot fix the
    sign of every mode. Golden-ratio phases give a deterministic generic vector.
    """
    return np.sin(1.+(np.sqrt(5.)-1.)/2*np.arange(1, size+1)*np.pi)


def _canonical_eigenbasis(matrix: np.ndarray, driver: str = 'evr') -> tuple[np.ndarray, np.ndarray]:
    """Descending eigenpairs with a sign convention independent of the eigensolver.

    A coefficient multiplies one eigenvector, so its meaning must not depend on
    the LAPACK driver or BLAS thread count, which choose signs arbitrarily.
    Each vector is oriented so its projection on _reference is positive. The
    caller rejects near-degenerate retained eigenvalues, whose vectors are not
    unique even up to sign.
    """
    eigenvalues, vectors = linalg.eigh(matrix, driver=driver)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = eigenvalues[order], vectors[:, order]
    projection = _reference(len(matrix))@vectors
    if np.any(abs(projection) <= 1e-8*np.linalg.norm(_reference(len(matrix)))):
        raise ConfigurationError('Gaussian-process mode orientation is ill-defined for this grid')
    return eigenvalues, vectors*np.sign(projection)[None, :]


@lru_cache(maxsize=64)
def _modes(model: GaussianProcessRemainder) -> _Modes:
    grid = np.linspace(0., 1., model.grid_points)
    weights = np.full(model.grid_points, 1./(model.grid_points-1))
    weights[[0, -1]] /= 2
    root = np.sqrt(weights)
    kernel = model.amplitude**2*_kernel(model.kernel, abs(grid[:, None]-grid[None, :])/model.length_scale)
    eigenvalues, vectors = _canonical_eigenbasis(root[:, None]*kernel*root[None, :])
    total = float(np.sum(eigenvalues))
    cumulative = np.cumsum(eigenvalues)/total
    count = int(np.searchsorted(cumulative, model.retained_variance*(1-1e-15)))+1
    # Orientation fixes a sign, not a rotation. An eigenvector is determined to
    # about (n eps lambda_0)/gap, so retain only modes whose eigenvalue and gaps
    # to both neighbours exceed RESOLUTION times that floor: every kept vector,
    # and hence every coefficient's meaning, is then reproducible to ~1/RESOLUTION
    # across eigensolvers, thread counts and processes.
    floor = _RESOLUTION*len(eigenvalues)*np.finfo(float).eps*eigenvalues[0]
    resolved = 0
    for j, value in enumerate(eigenvalues):
        below = eigenvalues[j+1] if j+1 < len(eigenvalues) else 0.
        above = eigenvalues[j-1] if j else np.inf
        if value <= floor or value-below <= floor or above-value <= floor:
            break
        resolved = j+1
    count = max(1, min(count, model.maximum_modes, resolved))
    if resolved == 0:
        raise ConfigurationError('no Gaussian-process mode is resolved above eigensolver roundoff')
    kept = eigenvalues[:count]
    projector = root[:, None]*vectors[:, :count]/np.sqrt(kept)[None, :]
    for array in (grid, projector, kept):
        array.setflags(write=False)
    return _Modes(grid, projector, kept, float(np.sum(kept)/total))


@dataclass(frozen=True)
class GaussianProcessRemainder:
    """Three exact loops plus a Gaussian-process remainder; see the module docstring.

    strong_power p in 0..4 declares beta = O(u^p) at strong coupling for the
    mean function and every realization; None imposes no asymptotic structure
    (the remainder factor is u^5 alone). amplitude is the prior standard
    deviation of the dimensionless process w(z); its natural scale is set by
    the size of the first unknown coefficient, not fitted here.
    """
    kernel: str = 'matern52'
    length_scale: float = .3
    amplitude: float = 1e-3
    compactification: float = 8.
    strong_power: int | None = 1
    retained_variance: float = 1-1e-8
    maximum_modes: int = 48
    grid_points: int = 256

    def __post_init__(self) -> None:
        if self.kernel not in KERNELS:
            raise ConfigurationError(f'kernel must be one of {KERNELS}')
        for name in ('length_scale', 'amplitude', 'compactification'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ConfigurationError(f'{name} must be a positive finite number')
            object.__setattr__(self, name, float(value))
        if self.strong_power is not None and (isinstance(self.strong_power, bool)
                                              or not isinstance(self.strong_power, int)
                                              or not 0 <= self.strong_power <= 4):
            raise ConfigurationError('strong_power must be None or an integer in 0..4')
        if not isinstance(self.retained_variance, float) or not .5 <= self.retained_variance <= 1.:
            raise ConfigurationError('retained_variance must be a float in [0.5, 1]')
        for name, minimum in (('maximum_modes', 1), ('grid_points', 16)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ConfigurationError(f'{name} must be an integer >= {minimum}')

    # -- structure -----------------------------------------------------------
    @property
    def asymptotic_order(self) -> int:
        """q = 4-p: order of the zero of F_p at z=1 (0 without a declared asymptote)."""
        return 0 if self.strong_power is None else 4-self.strong_power

    @property
    def remainder_power(self) -> int:
        """Exponent e in the remainder factor u^5 (1-z)^e."""
        return 0 if self.strong_power is None else 5-self.strong_power

    @property
    def mean_polynomial(self) -> np.ndarray:
        """Power-series coefficients of F_p(z) = (1-z)^q sum_{j<3} C(q-1+j, j) z^j."""
        q = self.asymptotic_order
        series = np.array([1., *(float(comb(q-1+j, j)) for j in (1, 2))])
        poly = np.polynomial.polynomial
        return poly.polymul(poly.polypow([1., -1.], q), series)

    def mean_factor(self, z: np.ndarray) -> np.ndarray:
        """F_p(z) in factored form; the expanded power series cancels catastrophically near z=1."""
        q = self.asymptotic_order
        series = np.array([1., *(float(comb(q-1+j, j)) for j in (1, 2))])
        return (1-z)**q*np.polynomial.polynomial.polyval(z, series)

    @property
    def deficit_polynomial(self) -> np.ndarray:
        """P_p(z) = (F_p(z)-1)/z^3, exact in the coefficients (F_p = 1 + O(z^3))."""
        coefficients = np.array(self.mean_polynomial, dtype=float)
        coefficients[0] -= 1.
        if np.max(np.abs(coefficients[:3])) > 1e-12:
            raise ConfigurationError('mean polynomial does not keep three loops exact')
        return coefficients[3:] if len(coefficients) > 3 else np.zeros(1)

    # -- basis ---------------------------------------------------------------
    @property
    def parameter_count(self) -> int:
        return len(_modes(self).eigenvalues)

    @property
    def retained_fraction(self) -> float:
        """Fraction of the prior variance carried by the retained modes."""
        return _modes(self).retained_fraction

    def coordinate(self, x: np.ndarray) -> np.ndarray:
        """z = u/(u+u_c) for float or GVar couplings (the fit differentiates through x)."""
        x = np.asarray(x)
        if x.dtype != object:
            x = x.astype(float)
        center = np.asarray(gv.mean(x), dtype=float) if x.dtype == object else x
        if not np.all(np.isfinite(center)) or np.any(center < 0):
            raise ValueError('Gaussian-process coordinate requires finite nonnegative couplings')
        return x/(x+self.compactification)

    def basis(self, z: np.ndarray) -> np.ndarray:
        """psi_j(z) = k(z, grid) sqrt(w) v_j / sqrt(lambda_j); shape (len(z), modes)."""
        modes = _modes(self)
        z = np.asarray(z)
        if z.dtype != object:
            z = z.astype(float)
        center = np.asarray(gv.mean(z), dtype=float) if z.dtype == object else z
        if np.any(center < 0) or np.any(center > 1):
            raise ValueError('Gaussian-process basis is defined on z in [0, 1]')
        kernel = self.amplitude**2*_kernel(self.kernel, _distance(z, modes.grid)/self.length_scale)
        return kernel@modes.projector

    def prior_covariance(self, z: np.ndarray) -> np.ndarray:
        """Retained-mode approximation of k(z, z')."""
        psi = self.basis(z)
        return psi@psi.T

    # -- evaluation ----------------------------------------------------------
    def _pieces(self, x: np.ndarray, theory: tuple[float, float, float]):
        x = np.asarray(x)
        if x.dtype != object:
            x = x.astype(float)
        flat = x.ravel()
        z = self.coordinate(flat)
        b0, b1, b2 = theory
        three = -(b0*flat**2+b1*flat**3+b2*flat**4)
        factor = (1-z)**self.remainder_power
        return x.shape, flat, z, three, factor

    def evaluate(self, x: np.ndarray, theory: tuple[float, float, float], parameters: np.ndarray) -> np.ndarray:
        """beta(u) for float or GVar couplings and coefficients (automatic differentiation passes through)."""
        shape, flat, z, three, factor = self._pieces(x, theory)
        mean = three*self.mean_factor(z)
        remainder = flat**5*factor*(self.basis(z)@np.asarray(parameters))
        return np.asarray(mean+remainder).reshape(shape)

    def remainder(self, x: np.ndarray, theory: tuple[float, float, float], parameters: np.ndarray) -> np.ndarray:
        """H(u) in beta/u^2 = -b0 - b1 u + u^2 H(u), without cancellation at small u."""
        shape, flat, z, _, factor = self._pieces(x, theory)
        b0, b1, b2 = theory
        deficit = np.polynomial.polynomial.polyval(z, self.deficit_polynomial)
        mean = -b2-(b0*flat+b1*flat**2+b2*flat**3)*deficit/(flat+self.compactification)**3
        return np.asarray(mean+flat*factor*(self.basis(z)@np.asarray(parameters))).reshape(shape)

    def gradient(self, x: np.ndarray, *, remainder: bool = False) -> np.ndarray:
        """d beta/d c_j (or d H/d c_j); shape (modes, len(x))."""
        flat = np.asarray(x, dtype=float).ravel()
        z = self.coordinate(flat)
        factor = (flat if remainder else flat**5)*(1-z)**self.remainder_power
        return (factor[:, None]*self.basis(z)).T

    def describe(self) -> str:
        p = 'none' if self.strong_power is None else f'u^{self.strong_power}'
        return (f'GP remainder: {self.kernel}, length {self.length_scale:g} in z=u/(u+{self.compactification:g}), '
                f'amplitude {self.amplitude:g}, asymptote {p}, {self.parameter_count} modes '
                f'({self.retained_fraction:.10g} of prior variance)')
