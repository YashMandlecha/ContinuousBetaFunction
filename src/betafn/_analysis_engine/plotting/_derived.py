"""Beta diagnostics from existing coupling polynomials, without fitting beta."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..fitting.polynomial import PolynomialCurve, PolynomialFit
from ..stages.differentiation import FlowDerivative


@dataclass(frozen=True)
class DiagnosticCurve:
    flow_time: float
    fit: PolynomialCurve


def beta_curves(
    fits: Sequence[tuple[float, PolynomialFit]], times: Sequence[float], derivative: FlowDerivative,
    *, flow_times: Sequence[float] | None = None,
) -> tuple[DiagnosticCurve, ...]:
    by_time = dict(fits)
    intercepts = [by_time[t].coefficients[0] if t in by_time else None for t in times]
    support = derivative.apply(times, intercepts, flow_times=flow_times)
    curves: list[DiagnosticCurve] = []
    for point in support.points:
        local = [by_time[t] for t in point.support_times]
        template = local[0]
        if any(fit.model != template.model or fit.coordinates != template.coordinates for fit in local):
            raise ValueError("beta diagnostic requires a fixed model and fit-input set across its stencil")
        coefficients = tuple(sum(weight * fit.coefficients[index] for weight, fit in zip(point.weights, local))
                             for index in range(len(template.coefficients)))
        values = tuple(sum(weight * fit.values[index] for weight, fit in zip(point.weights, local))
                       for index in range(len(template.values)))
        curves.append(DiagnosticCurve(point.flow_time, PolynomialCurve(template.model, template.coordinates, values, coefficients)))
    return tuple(curves)


def beta_curve_times(fits: Sequence[float], times: Sequence[float], derivative: FlowDerivative) -> tuple[float, ...]:
    """Available centered stencils from metadata, without propagating any GVars."""
    available = frozenset(fits)
    half = derivative.stencil_size // 2
    return tuple(times[i] for i in range(half, len(times)-half)
                 if all(t in available for t in times[i-half:i+half+1]))
