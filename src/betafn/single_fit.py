"""One interpolation ansatz across the full infinite-volume NF4 data set.

These specifications match the established fit1--fit12 batch definitions.
There is no weak/strong partition or finite-coupling matching in this stage.
"""

from __future__ import annotations

import numpy as np

from .base.specs import InterpolationSpec
from . import fit12 as fit12_model


FIT_FAMILIES = tuple(f"fit{index}" for index in range(1, 13))


def interpolation_spec(beta_function, family: str, order: int,
                       *, fit4_prior_width: float | None = None) -> InterpolationSpec:
    """Build the established finite-flow-time interpolation for one family."""
    if family not in FIT_FAMILIES:
        raise ValueError(f"Unknown single-fit family: {family}")
    if not isinstance(order, int) or order < 1:
        raise ValueError("Single-fit order must be a positive integer")
    if family == "fit8" and order < 2:
        raise ValueError("Fit 8 requires order at least 2")
    if family in ("fit9", "fit10") and order < 3:
        raise ValueError("Fits 9 and 10 require order at least 3")
    if family != "fit4" and fit4_prior_width is not None:
        raise ValueError("Coefficient width is supported only for Fit 4")
    if fit4_prior_width is not None and fit4_prior_width <= 0:
        raise ValueError("Fit 4 prior width must be positive")

    pt = beta_function.perturbative_beta_function
    powers = tuple(range(3, 3 + order)) if family in ("fit5", "fit6", "fit7") else tuple(range(1, order + 1))

    if family == "fit1":
        def evaluate(x, p):
            x = np.asarray(x)
            return sum(p[f"p{k}"][0] * x**k for k in range(order + 1))
        p0 = {f"p{k}": [0.0] for k in range(order + 1)}
    elif family == "fit2":
        def evaluate(x, p):
            x = np.asarray(x)
            return p["p0"][0] + x**2 * sum(
                p[f"p{k}"][0] * x**(k - 1) for k in range(1, order + 1)
            )
        p0 = {f"p{k}": [0.0] for k in range(order + 1)}
    elif family == "fit3":
        def evaluate(x, p):
            x = np.asarray(x)
            return x**2 * sum(
                p[f"p{k}"][0] * x**(k - 1) for k in range(1, order + 1)
            )
        p0 = {f"p{k}": [0.0] for k in range(1, order + 1)}
    elif family == "fit4":
        if fit4_prior_width is not None:
            return beta_function.perturbative_interpolation(
                loops=3, correction_order=order, free_intercept=False,
                width=fit4_prior_width, xerrors=True,
            )

        def evaluate(x, p):
            u = np.asarray(x) / pt.nrm
            correction = 1.0
            term = 1.0
            for k in powers:
                term = term * u
                correction = correction + p[f"pt_c{k}"][0] * term
            return pt(x, loops=3) * correction
        p0 = {f"pt_c{k}": [0.0] for k in powers}
    elif family == "fit5":
        def evaluate(x, p):
            x = np.asarray(x)
            u = x / pt.nrm
            return pt(x, loops=3) + x**2 * sum(
                p[f"d{k}"][0] * u**k for k in powers
            )
        p0 = {f"d{k}": [0.0] for k in powers}
    elif family == "fit6":
        def evaluate(x, p):
            x = np.asarray(x)
            u = x / pt.nrm
            ratio = -pt.b[0] / pt.nrm - pt.b[2] / pt.nrm * u**2
            ratio = ratio + p["b1"][0] * u + sum(p[f"d{k}"][0] * u**k for k in powers)
            return x**2 * ratio
        p0 = {"b1": [0.0], **{f"d{k}": [0.0] for k in powers}}
    elif family == "fit7":
        def evaluate(x, p):
            x = np.asarray(x)
            u = x / pt.nrm
            ratio = -pt.b[0] / pt.nrm - pt.b[1] / pt.nrm * u
            ratio = ratio + p["b2"][0] * u**2 + sum(p[f"d{k}"][0] * u**k for k in powers)
            return x**2 * ratio
        p0 = {"b2": [0.0], **{f"d{k}": [0.0] for k in powers}}
    elif family in ("fit8", "fit9", "fit10"):
        if family == "fit8":
            free_powers, fixed = tuple(range(2, order + 1)), {0: 1.0, 1: 0.0}
        elif family == "fit9":
            free_powers, fixed = (1,) + tuple(range(3, order + 1)), {0: 1.0, 2: 0.0}
        else:
            free_powers, fixed = (0,) + tuple(range(3, order + 1)), {1: 0.0, 2: 0.0}

        def evaluate(x, p):
            u = np.asarray(x) / pt.nrm
            correction = sum(value * u**k for k, value in fixed.items())
            correction = correction + sum(p[f"pt_c{k}"][0] * u**k for k in free_powers)
            return pt(x, loops=3) * correction
        p0 = {f"pt_c{k}": [0.0] for k in free_powers}
    elif family == "fit11":
        def evaluate(x, p):
            u = np.asarray(x) / pt.nrm
            correction = 1.0 + sum(p[f"pt_c{k}"][0] * u**k for k in powers)
            return p["beta_const"][0] + pt(x, loops=3) * correction
        p0 = {"beta_const": [0.0], **{f"pt_c{k}": [0.0] for k in powers}}
    else:  # fit12: fit the identifiable product a0=z*A0 at each flow time.
        def evaluate(x, p):
            return fit12_model.interpolation_beta(x, p, pt, order)
        p0 = fit12_model.interpolation_p0(order)

    return InterpolationSpec(fcn=evaluate, prior=None, p0=p0, xerrors=False)


def reparameterize_fit12_interpolations(beta_function, order: int,
                                        *, flow: str, tau0: float = 0.0) -> None:
    """Store Fit 12 as z*A0, preserving every fitted interpolation curve."""
    for operator, fits_by_time in beta_function.ntrp_fits[flow].items():
        for flow_time, parameters in list(fits_by_time.items()):
            shifted_time = float(flow_time) - tau0
            if shifted_time <= 0.0:
                raise ValueError(f"Fit 12 shifted flow time is non-positive: {flow_time}")
            fits_by_time[flow_time] = fit12_model.rescale_interpolation_parameters(
                parameters, 1.0 / shifted_time, order
            )

    def rescaled(x, parameters):
        return fit12_model.rescaled_interpolation_beta(
            x, parameters, beta_function.perturbative_beta_function, order
        )

    beta_function.interpolation.model.fcn = rescaled
    beta_function.ntrp_fcn = beta_function.interpolation.model.evaluate
