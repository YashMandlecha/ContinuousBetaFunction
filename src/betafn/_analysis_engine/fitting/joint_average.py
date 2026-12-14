"""Continuous-time, covariance-aware information-criterion model averaging.

The quadratic-risk/optimism correction is the local Gaussian version of the
TIC trace correction (Neil--Sitison, PRD 109, 014510, Eqs. 29--34). Saturated
predictions outside a window follow their data-subset construction (Sec. V).
Normalizing the time measure is a toolkit choice, not a claim of exact Bayesian
evidence or of the PPIC. See docs/joint-model-averaging.md for the derivation.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.special import ndtr

from .joint import JointModel
from .covariance import FitQuality


class JointWeighting(Enum):
    CorrelatedRisk = 'continuous-time correlated quadratic risk'
    Equal = 'declared prior weights only'


@dataclass(frozen=True)
class FlowTimeMeasure:
    """Unit-mass measure on a fixed outer interval, independent of grid size.

    Trapezoidal quadrature is restricted to each candidate window WITHOUT
    renormalizing that window. A common continuum averages the operator loss,
    so merely duplicating an operator does not change its statistical weight.
    """
    interval: tuple[float, float]
    coordinate: str = 'time'

    def __post_init__(self) -> None:
        bounds = tuple(float(t) for t in self.interval)
        if len(bounds) != 2 or not np.all(np.isfinite(bounds)) or not 0 < bounds[0] < bounds[1]:
            raise ValueError('flow-time measure requires finite 0 < lower < upper')
        if self.coordinate not in ('time', 'log_time', 'inverse_time'):
            raise ValueError('measure coordinate must be time, log_time, or inverse_time')
        object.__setattr__(self, 'interval', bounds)

    def transform(self, times: np.ndarray) -> np.ndarray:
        return (np.log(times) if self.coordinate == 'log_time' else
                -1 / times if self.coordinate == 'inverse_time' else times)

    def weights(self, times: np.ndarray) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
            raise ValueError('quadrature needs at least two distinct ordered flow times')
        if times[0] < self.interval[0] or times[-1] > self.interval[1]:
            raise ValueError('quadrature window outside the declared reference interval')
        widths = np.diff(self.transform(times))
        weights = np.r_[widths, 0.] + np.r_[0., widths]
        return weights / (2 * np.diff(self.transform(np.asarray(self.interval)))[0])


@dataclass(frozen=True)
class JointModelAverage:
    models: tuple[JointModel, ...]
    windows: tuple[tuple[float, float], ...]
    weighting: JointWeighting = JointWeighting.CorrelatedRisk
    model_priors: tuple[float, ...] | None = None
    window_priors: tuple[float, ...] | None = None
    time_coordinate: str = 'time'

    def __post_init__(self) -> None:
        models = tuple(self.models)
        windows = tuple(tuple(float(t) for t in w) for w in self.windows)
        if not models or any(not isinstance(m, JointModel) for m in models):
            raise ValueError('joint average requires JointModel members')
        if len(set(models)) != len(models):
            raise ValueError('duplicate joint models would unintentionally change their prior weight')
        if not windows or len(set(windows)) != len(windows):
            raise ValueError('joint windows must be nonempty and distinct')
        for window in windows:
            FlowTimeMeasure(window, self.time_coordinate)
        if not isinstance(self.weighting, JointWeighting):
            raise ValueError('weighting must be a JointWeighting')
        object.__setattr__(self, 'models', models)
        object.__setattr__(self, 'windows', windows)
        for name, count in (('model_priors', len(models)), ('window_priors', len(windows))):
            original = getattr(self, name)
            values = tuple(float(p) for p in original) if original is not None else (1.,) * count
            if len(values) != count or not np.all(np.isfinite(values)) or min(values) <= 0:
                raise ValueError(f'{name} requires one positive finite weight per member')
            scaled = tuple(p/max(values) for p in values)
            object.__setattr__(self, name, tuple(p/sum(scaled) for p in scaled))

    @property
    def measure(self) -> FlowTimeMeasure:
        return FlowTimeMeasure((min(w[0] for w in self.windows), max(w[1] for w in self.windows)),
                               self.time_coordinate)


@dataclass(frozen=True)
class JointWeightEvidence:
    score: float
    fitted_optimism: float
    excluded_optimism: float
    retained_measure: float
    reference_trace: float


def joint_information_score(quality: FitQuality, retained_trace: float,
                            reference_trace: float) -> JointWeightEvidence:
    """Training loss + 2 tr(W H C), including saturated excluded data.

    H is the fitted-data response, including latent measured x. In the
    Gauss--Newton tangent model tr(W H C) = tr(W C) - E[loss]. Thus the score
    is loss - 2 E[loss] + 2 tr(W C)_reference. No nominal N-p substitution,
    inverse sampling covariance, or chi-square/error rescaling is involved.
    """
    if not 0 < retained_trace <= reference_trace * (1 + 1e-12):
        raise ValueError('invalid retained/reference flow-time measure')
    # A penalized (Gaussian-prior) smoother is not a projector: its E[loss]
    # contains the prior variance, so it reports tr(W H C) directly instead.
    fitted = (2 * (retained_trace - quality.expected_statistic) if quality.fitted_optimism is None
              else 2 * quality.fitted_optimism)
    excluded = 2 * (reference_trace - retained_trace)
    if fitted < -1e-8 * reference_trace:
        raise ValueError('negative tangent optimism indicates inconsistent fit evidence')
    return JointWeightEvidence(quality.statistic + fitted + excluded, fitted, excluded,
                               retained_trace / reference_trace, reference_trace)


def gaussian_mixture_interval(means: np.ndarray, errors: np.ndarray, weights: np.ndarray,
                              probability: float = .68) -> tuple[np.ndarray,np.ndarray]:
    """Equal-tailed marginal interval of the declared local-Gaussian mixture.

    Moment matching need not describe these quantiles. This does not improve
    the local Gaussian approximation within nonlinear fit members.
    """
    if not np.isfinite(probability) or not 0 < probability < 1:
        raise ValueError('mixture probability must lie strictly between zero and one')
    means,errors,weights = np.asarray(means),np.asarray(errors),np.asarray(weights)
    if means.shape != errors.shape or means.ndim<1 or weights.shape!=(len(means),):
        raise ValueError('mixture means/errors/weights have incompatible shapes')
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(errors)) or np.any(errors<0):
        raise ValueError('mixture means and nonnegative errors must be finite')
    if not np.all(np.isfinite(weights)) or np.any(weights<0) or not np.isclose(weights.sum(),1.):
        raise ValueError('mixture weights must be nonnegative and sum to one')
    weighted = weights.reshape((-1,)+(1,)*(means.ndim-1))
    lower = np.min(means-12*errors,axis=0)
    upper = np.max(means+12*errors,axis=0)
    safe = np.where(errors>0,errors,1.)
    quantiles = []
    for target in ((1-probability)/2,(1+probability)/2):
        lo,hi = lower.copy(),upper.copy()
        for _ in range(80):
            mid = lo/2+hi/2
            cdf = np.sum(weighted*np.where(errors>0,ndtr((mid-means)/safe),mid>=means),axis=0)
            hi,lo = np.where(cdf>=target,mid,hi),np.where(cdf<target,mid,lo)
        quantiles.append(hi)
    return quantiles[0],quantiles[1]
