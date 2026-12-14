"""Build bounded perturbative comparison curves without changing data."""

from __future__ import annotations

from dataclasses import dataclass

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from ..theory import PerturbativeBetaFunction
from ._selection import _Series


@dataclass(frozen=True)
class _ReferenceCurve:
    loops: int
    x: tuple[float, ...]
    y: tuple[float, ...]
    label: str | None = None       # set by theories whose reference is not a loop expansion


def beta_curves(
    theory: PerturbativeBetaFunction, series: tuple[_Series, ...], *,
    loops: tuple[int, ...], coupling_range: tuple[float, float] | None,
    normalized: bool = False,
) -> tuple[_ReferenceCurve, ...]:
    if not loops:
        return ()
    if not isinstance(theory, PerturbativeBetaFunction):
        # A theory with its own analytic reference draws what is known about its ends.
        if normalized:
            raise PlottingError("beta/g^4 is a gauge-theory normalization; it is not defined for this theory")
        curves = getattr(theory, "reference_curves", None)
        if curves is None:
            raise PlottingError("this theory has no analytic reference curve")
        return tuple(_ReferenceCurve(order, x, y, label) for order, label, x, y in curves(coupling_range))
    bounds = coupling_range if coupling_range is not None else (
        0., max(float(np.max(gv.mean(item.x))) for item in series),
    )
    if bounds[1] <= bounds[0]:
        raise PlottingError("specify a positive perturbative_range for these data")
    g2 = np.linspace(*bounds, 300)
    evaluate = theory.over_g4 if normalized else theory
    return tuple(_ReferenceCurve(order, tuple(g2), tuple(evaluate(g2, loops=order))) for order in loops)


def flow_curves(
    theory: PerturbativeBetaFunction, series: tuple[_Series, ...], *,
    loops: tuple[int, ...], coupling_range: tuple[float, float] | None,
    reference: tuple[float, float] | None,
) -> tuple[_ReferenceCurve, ...]:
    if reference is None or not loops:
        return ()
    if not isinstance(theory, PerturbativeBetaFunction):
        raise PlottingError("perturbative flow-time trajectories are defined for lattice gauge theories only")
    lower_time = min(item.times[0] for item in series)
    upper_time = max(item.times[-1] for item in series)
    if lower_time <= 0:
        raise PlottingError("perturbative flow-time comparisons require positive flow times")
    times = np.geomspace(lower_time, upper_time, 300) if lower_time < upper_time else [lower_time]
    bounds = coupling_range if coupling_range is not None else (
        0., max(reference[1], max(float(np.max(gv.mean(item.y))) for item in series)),
    )
    curves: list[_ReferenceCurve] = []
    for order in loops:
        trajectory = theory.integrate(times, reference=reference, coupling_range=bounds, loops=order)
        if not trajectory.flow_times:
            raise PlottingError(f"{order}-loop reference does not reach the selected times inside perturbative_range")
        curves.append(_ReferenceCurve(order, trajectory.flow_times, trajectory.coupling))
    return tuple(curves)
