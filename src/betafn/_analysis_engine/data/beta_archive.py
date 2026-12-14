"""Versioned, non-executable continuum exports with joint uncertainty.

Saving is a record of an analysis, not a certification of its validity. Loading
retains covariance between every exported curve; correlations to objects outside
the archive cannot survive a separate process. The object returned by save keeps
the original GVars and their ancestry.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Mapping
import json
from pathlib import Path
from typing import Literal

import gvar as gv
import numpy as np
from scipy import linalg

from betafn._analysis_engine.core.artifact_metadata import load_npz, save_npz
from betafn._analysis_engine.fitting.interpolation_models import (
    AdditivePerturbativeModel, BoundInterpolationModel, ConstantOffsetModel,
    MultiplicativePerturbativeModel, RationalModel,
)
from betafn._analysis_engine.fitting.compactified import CompactifiedPolynomialModel
from betafn._analysis_engine.fitting.gaussian_process import GaussianProcessRemainder
from betafn._analysis_engine.fitting.polynomial import PolynomialModel
from betafn._analysis_engine.fitting.source_covariance import source_covariance
from betafn._analysis_engine.stages.continuum import ContinuumError, ContinuumResult
from betafn._analysis_engine.stages.joint import JointResult


_ARCHIVE_KIND = "betafn._analysis_engine.continuum-beta"


@dataclass(frozen=True)
class BetaFunctionValidation:
    """Explicit interpretation supplied by the analyst, retained in the file."""

    status: Literal["exploratory", "validated"] = "exploratory"
    evidence: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in ("exploratory", "validated"):
            raise ValueError("validation status must be exploratory or validated")
        for key in ("evidence", "limitations"):
            entries = tuple(getattr(self, key))
            if any(not isinstance(s, str) or not s.strip() for s in entries):
                raise ValueError(f"{key} must contain nonempty strings")
            object.__setattr__(self, key, entries)
        if self.status == "validated" and not self.evidence:
            raise ValueError("a validated export requires explicit validation evidence")


@dataclass(frozen=True)
class ArchivedBetaCurve:
    key: tuple[str, str, str]
    domain: tuple[float, float]
    values: tuple[gv.GVar, ...]
    model: BoundInterpolationModel | None = None
    couplings: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        for name in ("key", "domain", "values", "couplings"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if len(self.key) != 3 or any(not isinstance(s, str) or not s for s in self.key):
            raise ValueError("curve key must identify region, flow and observable")
        if len(self.domain) != 2 or not np.all(np.isfinite(self.domain)) or not 0 <= self.domain[0] <= self.domain[1]:
            raise ValueError("invalid beta-function domain")
        if not self.values or not np.all(np.isfinite(gv.mean(self.values))) or not np.all(np.isfinite(gv.sdev(self.values))):
            raise ValueError("beta-function values must have finite means and errors")
        if self.model is not None:
            if self.couplings or len(self.values) != self.model.parameter_count:
                raise ValueError("parametric curve has inconsistent parameters")
            if (not np.isfinite(self.model.scale) or self.model.scale <= 0
                    or len(self.model.theory) != 3 or not np.all(np.isfinite(self.model.theory))):
                raise ValueError("invalid model scale or theory coefficients")
            if isinstance(self.model.base.model, RationalModel) and self.domain[1] > self.model.scale:
                raise ValueError("rational domain exceeds its pole-free interval")
        elif (len(self.couplings) != len(self.values) or not np.all(np.isfinite(self.couplings))
              or any(b <= a for a, b in zip(self.couplings, self.couplings[1:]))
              or self.domain != (self.couplings[0], self.couplings[-1])):
            raise ValueError("tabulated curve needs ordered couplings spanning its domain")

    def evaluate(self, coupling: float | np.ndarray) -> np.ndarray:
        """Exact fitted function, or exact exported knots for a sequential fit.

        No implicit extrapolation or invented interpolation between independently
        extrapolated continuum points. In particular, zero is not added to a
        measured domain merely because a fit imposes perturbative coefficients.
        """
        x = np.asarray(coupling, dtype=float)
        if not np.all(np.isfinite(x)) or np.any(x < self.domain[0]) or np.any(x > self.domain[1]):
            raise ContinuumError("requested coupling lies outside the exported domain")
        if self.model is not None:
            return np.asarray(self.model.evaluate(x, np.asarray(self.values, dtype=object)))
        lookup = dict(zip(self.couplings, self.values))
        if any(float(v) not in lookup for v in x.flat):
            raise ContinuumError("sequential export is tabulated; request an exported coupling")
        return np.asarray([lookup[float(v)] for v in x.flat], dtype=object).reshape(x.shape)


@dataclass(frozen=True)
class BetaFunctionArchive:
    nf: int
    nc: int
    gauge_action: str
    curves: tuple[ArchivedBetaCurve, ...]
    validation: BetaFunctionValidation
    report: str
    provenance: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "curves", tuple(self.curves))
        object.__setattr__(self, "provenance", tuple(tuple(p) for p in self.provenance))
        if type(self.nf) is not int or self.nf < 0 or type(self.nc) is not int or self.nc < 2:
            raise ValueError("invalid archived theory")
        if self.gauge_action not in ("s", "w") or not self.curves:
            raise ValueError("archive requires an action and at least one curve")
        if len({c.key for c in self.curves}) != len(self.curves):
            raise ValueError("duplicate archived curve keys")
        if not isinstance(self.validation, BetaFunctionValidation) or not isinstance(self.report, str):
            raise ValueError("archive needs validation metadata and a report")
        if any(len(p) != 2 or any(not isinstance(s, str) for s in p) for p in self.provenance):
            raise ValueError("provenance must contain string key/value pairs")

    def curve(self, region: str, flow: str = "wilson", observable: str = "common") -> ArchivedBetaCurve:
        for curve in self.curves:
            if curve.key == (region, flow, observable):
                return curve
        raise KeyError((region, flow, observable))


_MODEL_TYPES = {t.__name__: t for t in (PolynomialModel, AdditivePerturbativeModel,
               MultiplicativePerturbativeModel, RationalModel, GaussianProcessRemainder,
               CompactifiedPolynomialModel)}


def _encode_model(bound: BoundInterpolationModel) -> dict[str, object]:
    def encode(model: object) -> dict[str, object]:
        if isinstance(model, ConstantOffsetModel):
            return {"type": "ConstantOffsetModel", "arguments": {"model": encode(model.model)}}
        if type(model).__name__ not in _MODEL_TYPES:
            raise ValueError("unsupported export model")
        return {"type": type(model).__name__, "arguments": asdict(model)}
    return {"model": encode(bound.model), "theory": bound.theory, "scale": bound.scale}


def _decode_model(record: dict[str, object]) -> BoundInterpolationModel:
    def decode(item: dict[str, object]) -> object:
        name, arguments = item["type"], item["arguments"]
        if name == "ConstantOffsetModel":
            return ConstantOffsetModel(decode(arguments["model"]))
        if name not in _MODEL_TYPES:
            raise ValueError("unknown archived model type")
        return _MODEL_TYPES[name](**arguments)
    return BoundInterpolationModel(decode(record["model"]), tuple(record["theory"]), record["scale"])


def save_beta_function(path: str | Path, result: JointResult | ContinuumResult, *, nf: int, nc: int,
                       gauge_action: str, validation: BetaFunctionValidation,
                       provenance: tuple[tuple[str, str], ...] = (),
                       couplings: tuple[float, ...] | Mapping[tuple[str, str, str], tuple[float, ...]] | None = None) -> BetaFunctionArchive:
    """Save all selected curves in one NPZ, with their complete cross-covariance."""
    from betafn._analysis_engine.stages.joint_average import JointAverageResult
    if isinstance(result, JointAverageResult):
        if (result.theory.nf, result.theory.nc) != (nf, nc):
            raise ValueError("result theory differs from export theory")
        if couplings is None:
            raise ValueError('joint averages require explicit couplings for a correlated knot export')
        keys = tuple((c.region, c.flow, c.observable) for c in result.curves)
        if isinstance(couplings, Mapping) and set(couplings) != set(keys):
            raise ValueError('export coupling grids must match every result curve key exactly')
        grids = tuple(np.asarray(couplings[key] if isinstance(couplings, Mapping) else couplings,
                                 dtype=float) for key in keys)
        for grid in grids:
            if grid.ndim != 1 or len(grid)<2 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid)<=0):
                raise ValueError('export couplings must be finite and strictly increasing')
        curves = tuple(ArchivedBetaCurve(key,(float(grid[0]),float(grid[-1])),
                       tuple(c.evaluate(grid)),couplings=tuple(float(x) for x in grid))
                       for c, key, grid in zip(result.curves, keys, grids))
        for live, saved, grid in zip(result.curves, curves, grids):
            _check_average_covariance(live, grid, saved.values)
    elif isinstance(result, JointResult):
        if (result.theory.nf, result.theory.nc) != (nf, nc):
            raise ValueError("result theory differs from export theory")
        curves = tuple(ArchivedBetaCurve((c.region, c.flow, c.observable), c.domain,
                       c.parameters[:c.bound.continuum.parameter_count], c.bound.continuum)
                       for c in result.curves)
    elif isinstance(result, ContinuumResult):
        if (result.source.theory.nf, result.source.theory.nc) != (nf, nc):
            raise ValueError("result theory differs from export theory")
        curves = tuple(ArchivedBetaCurve((c.region, c.flow, c.observable),
                       (c.points[0].coupling, c.points[-1].coupling),
                       tuple(p.beta for p in c.points), couplings=tuple(p.coupling for p in c.points))
                       for c in result.channels)
    else:
        raise TypeError("export requires a completed joint or sequential continuum result")
    archive = BetaFunctionArchive(nf, nc, gauge_action, curves, validation, result.report(), tuple(provenance))
    records = [dict(key=c.key, domain=c.domain, count=len(c.values), couplings=c.couplings,
                   model=None if c.model is None else _encode_model(c.model)) for c in curves]
    values = tuple(v for c in curves for v in c.values)
    metadata = dict(schema=_ARCHIVE_KIND, version=1, nf=nf, nc=nc,
                    gauge_action=gauge_action, convention="beta(u) = -t du/dt; u = g_GF^2",
                    normalization="infinite-volume GF; mu = 1/sqrt(8t)",
                    validation=asdict(validation), report=archive.report, provenance=provenance,
                    curves=records, uncertainty="joint GVar covariance; conditional local propagation; "
                    "loaded values retain internal correlations but have no external live ancestors")
    destination = Path(path)
    if destination.suffix != ".npz":
        raise ValueError("beta-function export path must end in .npz")
    save_npz(destination, _ARCHIVE_KIND, compressed=True,
             metadata=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)),
             mean=np.asarray(gv.mean(values)), covariance=source_covariance(values))
    return archive


def _check_average_covariance(curve: object, grid: np.ndarray,
                              values: tuple[gv.GVar, ...]) -> None:
    """Audit mixture variance against original-source responses before writing.

    Forming a dense parameter covariance can lose predictive directions when
    parameters nearly cancel. Contract the prediction derivative with the
    response FIRST, then use the original primary covariance factors. Compare
    this independent evaluation with both plotted and exported uncertainty.
    This is a numerical identity check, not error inflation or a covariance cut.
    Full mixture variance: Neil/Sitison DOI 10.1103/PhysRevD.109.014510, Eq.(7).
    """
    from betafn._analysis_engine.stages.joint_average import JointAveragedCurve
    if not isinstance(curve, JointAveragedCurve):
        raise TypeError('mixture covariance check requires a joint averaged curve')
    mean = np.zeros_like(grid)
    covariance = np.zeros((len(grid), len(grid)))
    mass = 0.
    for member, weight in zip(curve.members, curve.weights):
        if weight == 0:
            continue
        center, derivative = member.linearized_prediction(grid, 0., None)
        gradient = derivative @ member.prediction_response
        sources = tuple(gv.gvar_function(member.sources, 0., row) for row in gradient)
        member_covariance = source_covariance(sources)
        if member.prior_covariance is not None:
            # Gaussian-prior members carry data-independent shrinkage covariance.
            member_covariance = member_covariance + derivative @ member.prior_covariance @ derivative.T
        delta = center - mean
        total = mass + weight
        covariance += weight * member_covariance + mass * weight / total * np.outer(delta, delta)
        mean += weight / total * delta
        mass = total
    plotted_mean, plotted_sd = curve.moments(grid)
    exported_covariance = source_covariance(values)
    variance = np.diag(covariance)
    # One part per million in variance is a consistency requirement for two
    # evaluations of the SAME covariance, not a statistical tolerance. The
    # absolute term only permits bounded arithmetic at exactly known points.
    floor = 128 * np.finfo(float).eps * max(float(np.max(variance)), np.finfo(float).tiny)
    covariance_scale = np.sqrt(np.outer(variance, variance))
    if (not np.allclose(plotted_sd**2, variance, rtol=1e-6, atol=floor)
            or not np.all(abs(exported_covariance-covariance) <= 1e-6*covariance_scale+floor)
            or not np.allclose(gv.mean(values), mean, rtol=1e-12, atol=1e-14)
            or not np.allclose(plotted_mean, mean, rtol=1e-12, atol=1e-14)):
        raise ValueError('model-average covariance is numerically inconsistent between original-source '
                         'responses, displayed moments, and exported GVars; inspect parameter conditioning '
                         'before exporting (destination was not changed)')


def load_beta_function(path: str | Path) -> BetaFunctionArchive:
    """Load without pickle, validating the schema and joint covariance first."""
    with load_npz(path, _ARCHIVE_KIND, allow_pickle=False) as data:
        if set(data.files) != {"metadata", "mean", "covariance"}:
            raise ValueError("invalid beta-function archive members")
        record = json.loads(str(data["metadata"]))
        mean, covariance = data["mean"].copy(), data["covariance"].copy()
    if record.get("schema") != _ARCHIVE_KIND or record.get("version") != 1:
        raise ValueError("unsupported beta-function archive schema")
    if record.get("convention") != "beta(u) = -t du/dt; u = g_GF^2":
        raise ValueError("unsupported beta-function convention")
    n = len(mean)
    if mean.shape != (n,) or covariance.shape != (n, n) or not n or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covariance)):
        raise ValueError("invalid archived means or covariance")
    bound = 128*n*np.finfo(float).eps*max(float(linalg.norm(covariance, ord=np.inf)), np.finfo(float).tiny)
    if np.max(abs(covariance-covariance.T)) > bound or linalg.eigvalsh((covariance+covariance.T)/2)[0] < -bound:
        raise ValueError("archived covariance is asymmetric or not positive semidefinite")
    # Only roundoff-negative eigenvalues can be projected to zero; every positive
    # direction survives. No statistical regularization or error inflation.
    ev, vectors = linalg.eigh((covariance+covariance.T)/2)
    factor = vectors*np.sqrt(np.maximum(ev, 0.))
    values = gv.gvar(mean, factor@factor.T)
    curves: list[ArchivedBetaCurve] = []
    start = 0
    for item in record["curves"]:
        count = item["count"]
        if type(count) is not int or count <= 0 or start+count > n:
            raise ValueError("invalid archived curve offsets")
        curves.append(ArchivedBetaCurve(tuple(item["key"]), tuple(item["domain"]),
            tuple(values[start:start+count]), None if item["model"] is None else _decode_model(item["model"]),
            tuple(item["couplings"])))
        start += count
    if start != n:
        raise ValueError("unassigned archived parameters")
    return BetaFunctionArchive(record["nf"], record["nc"], record["gauge_action"], tuple(curves),
        BetaFunctionValidation(**record["validation"]), record["report"],
        tuple(tuple(p) for p in record["provenance"]))
