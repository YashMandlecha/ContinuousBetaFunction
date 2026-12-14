"""Stable local prediction coordinates for rational joint-fit uncertainties.

For f(z)=z^w P(z)/Q(z), its first variation is
    df(z)=z^w [dP(z) Q(z)-P(z) dQ(z)] / Q(z)^2.
We retain the polynomial coefficients of the bracket as uncertainty coordinates.
This is exactly the same local response, not a different fit or statistical
approximation. Exact perturbative matching makes the first `matching_loops`
coefficients identically zero. Normalizing P and Q by the same fixed positive
number improves arithmetic without changing the function or its response.

No covariance modes are discarded. The original fit parameters remain available;
this representation avoids forming their badly conditioned dense covariance as
an intermediate step in predictions. General-weight response: Bruno/Sommer,
DOI 10.1016/j.cpc.2022.108643. Rational family/positivity: model module references.
The coefficient identity and this numerical organization are toolkit choices.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import comb
import numpy as np

from .interpolation_models import BoundInterpolationModel, RationalModel
from .joint import BoundJointModel


@dataclass(frozen=True)
class RationalPredictionCoordinates:
    denominator: tuple[float, ...]
    transform: np.ndarray
    artifact_parameters: tuple[float, ...] = ()

    @classmethod
    def from_fit(cls, bound: BoundJointModel,
                 parameters: np.ndarray) -> RationalPredictionCoordinates | None:
        model = bound.model.continuum
        if not isinstance(model, RationalModel):
            return None
        # The coefficient derivatives below are specific to log-Bernstein
        # coordinates. A different binding can represent the same RationalModel
        # with different parameter meanings, giving plausible but wrong errors
        # if those values are silently interpreted as logarithms here.
        if type(bound.continuum) is not BoundInterpolationModel:
            raise ValueError('stable rational prediction coordinates require the standard '
                             'log-Bernstein parameterization; a custom binding must supply '
                             'its own prediction response')
        degree, order = model.denominator_degree, model.numerator_degree
        free, k = order+1-model.matching_loops, model.parameter_count
        # Extended-precision arithmetic is used only for the small polynomial
        # transformation. In particular, p_N=-exp(a)*q_D may nearly cancel.
        b = np.r_[np.longdouble(1.), np.exp(np.asarray(parameters[free:k], dtype=np.longdouble))]
        q = np.zeros(degree+1, dtype=np.longdouble)
        dq = np.zeros((degree+1, k), dtype=np.longdouble)
        for i in range(degree+1):
            for j in range(i+1):
                coefficient = comb(degree, i)*(-1)**(i-j)*comb(i, j)
                q[i] += coefficient*b[j]
                if j:
                    dq[i, free+j-1] = coefficient*b[j]
        p = np.zeros(order+1, dtype=np.longdouble)
        dp = np.zeros((order+1, k), dtype=np.longdouble)
        for i in range(model.matching_loops):
            for j in range(i+1):
                if i-j <= degree:
                    coefficient = -np.longdouble(bound.theory[j])*np.longdouble(bound.scale)**(j+2)
                    p[i] += coefficient*q[i-j]
                    dp[i] += coefficient*dq[i-j]
        for i in range(model.matching_loops, order+1):
            column = i-model.matching_loops
            if i == order and model.strong_sign is not None:
                amplitude = model.strong_sign*np.exp(np.longdouble(parameters[column]))
                p[i] = amplitude*q[-1]
                dp[i] = amplitude*dq[-1]
                dp[i, column] += p[i]
            else:
                p[i] = parameters[column]
                dp[i, column] = 1.
        normalizer = np.sum(b)
        p, q, dp, dq = p/normalizer, q/normalizer, dp/normalizer, dq/normalizer
        h = np.column_stack([np.convolve(dp[:, j], q)-np.convolve(p, dq[:, j]) for j in range(k)])
        transform = np.eye(bound.parameter_count, dtype=np.longdouble)
        transform[:k, :k] = h[model.matching_loops:]
        transform.setflags(write=False)
        return cls(tuple(float(value) for value in b/normalizer), transform,
                   tuple(float(value) for value in parameters[k:]))

    def response(self, original: np.ndarray) -> np.ndarray:
        return np.asarray(self.transform@np.asarray(original, dtype=np.longdouble), dtype=float)

    def gradient(self, bound: BoundJointModel, x: np.ndarray, inverse_time: float,
                 observable: str | None) -> np.ndarray:
        model = bound.model.continuum
        assert isinstance(model, RationalModel)
        z = np.asarray(x, dtype=float).ravel()/bound.scale
        degree = model.denominator_degree
        q = sum(value*comb(degree, j)*z**j*(1-z)**(degree-j)
                for j, value in enumerate(self.denominator))
        k = model.parameter_count
        result = np.zeros((len(z), bound.parameter_count))
        for column, power in enumerate(range(model.matching_loops, model.numerator_degree+degree+1)):
            result[:, column] = z**(model.weak_power+power)/q**2
        if inverse_time:
            if bound.observables:
                if observable not in bound.observables:
                    raise ValueError('finite-spacing prediction requires a fitted observable')
                selectors = [observable == op for op in bound.observables]
            else:
                selectors = [True]
            size = bound.model.artifacts.parameter_count
            if getattr(bound.model.artifacts, 'anomalous_dimension', 0.):
                raise ValueError('rational prediction coordinates do not support log-modified (anomalous) cutoff terms')
            for block, selected in enumerate(selectors):
                if selected:
                    result[:,k+block*size:k+(block+1)*size] = bound.model.artifacts.gradient(z,
                        np.asarray(bound.model.artifacts.reference_time*inverse_time),
                        np.asarray(self.artifact_parameters[block*size:(block+1)*size]))
        return result
