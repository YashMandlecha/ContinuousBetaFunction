"""Internal numerical kernels; no statistical covariance modification."""
from functools import lru_cache
import numpy as np
import gvar as gv
import mpmath as mp
from ._constants import U0

def covariance_factor(covariance, inverse=False):
    """Factor the actual saved covariance at 60 digits, retaining every mode.

    Correlation condition numbers reach 1e15. Double-precision normalization
    and Cholesky can visibly change the smallest modes. This changes arithmetic
    precision only, never the covariance or its spectrum. Nonpositive inputs
    fail explicitly. High-precision checks include rounding the returned factor.
    """
    C = np.asarray(covariance, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or not len(C) or not np.isfinite(C).all():
        raise ValueError('covariance must be a finite nonempty square matrix')
    if not np.allclose(C, C.T, rtol=1e-13, atol=0):
        raise ValueError('asymmetric covariance')
    context = mp.mp.clone()
    context.dps = 60
    M = context.matrix([[context.mpf(float(C[i,j]))/2+context.mpf(float(C[j,i]))/2
                         for j in range(len(C))] for i in range(len(C))])
    try:
        L = context.cholesky(M)
    except ValueError as error:
        raise ValueError('original covariance is not positive definite at 60 digits; no repair') from error
    root = np.array(L.tolist(), float)
    if not inverse:
        return root
    W = np.array((L**-1).tolist(), float)
    rounded = context.matrix(W.tolist())
    error = float(max(abs(x) for x in rounded*M*rounded.T-context.eye(len(C))))
    return W, error

def sampling_factor(covariance):
    """A square root of a source covariance, used only to draw goodness-of-fit samples.

    Tries the exact 60-digit Cholesky first. A positive-semidefinite source covariance
    whose smallest modes sit at rounding level (the full source with beta and anchor
    parts, condition ~1e15) can fail that Cholesky by rounding alone; it then gets an
    eigenvalue root with only roundoff-negative eigenvalues (above -1e-10 of the largest)
    set to zero. Anything more negative still fails. Fit weights never use this; they
    go through covariance_factor(inverse=True), which refuses non-positive input.
    Returns the root and the method used.
    """
    try:
        return covariance_factor(covariance), 'cholesky (60 digits)'
    except ValueError:
        C = np.asarray(covariance, dtype=float); C = (C+C.T)/2
        w, v = np.linalg.eigh(C)
        if w[0] < -1e-10*w[-1]:
            raise
        return v*np.sqrt(np.clip(w, 0, None)), 'eigenvalue root (roundoff-negative modes zeroed)'

def record(values) -> dict:
    values = np.asarray(values, dtype=object)
    examples = [x for x in values.flat if isinstance(x, gv.GVar)]
    if examples:
        zero = 0 * examples[0]
        values = np.array([x if isinstance(x, gv.GVar) else x + zero for x in values.flat]).reshape(values.shape)
        covariance = np.asarray(gv.evalcov(values))
    else:
        covariance = np.zeros(values.shape + values.shape)
    # evalcov already evaluated every required variance. Do not traverse the
    # same upstream store again for sdev; all cross-covariances remain present.
    sd=np.sqrt(np.diag(covariance.reshape(values.size,values.size))).reshape(values.shape)
    return dict(mean=gv.mean(values).tolist(), sdev=sd.tolist(),
                covariance=covariance.tolist())


@lru_cache(None)
def quadrature(order: int):
    return np.polynomial.legendre.leggauss(order)


def finite_integral(beta, u, reference=U0, order=64):
    center = float(gv.mean(u))
    nodes, weights = quadrature(order)
    x = reference + (center - reference) * (nodes + 1) / 2
    result = sum(weights / beta(x)) * (center - reference) / 2
    return result + (u - center) / np.asarray(beta(center)).item()
