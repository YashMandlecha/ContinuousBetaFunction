"""Process-parallel chiral-scale candidates on one explicit linear source basis.

Workers never receive GVars. A candidate fit can only see the regional beta
curve on its measured domain plus the physical and mass inputs. The parent
collects the live vector R = (beta on a dense grid over the domain, physical
inputs, masses). The two blocks come from different datasets; their
independence is checked, not assumed.

The curve block is reduced. The correlation matrix of beta on the grid is
factored as V L V^T and every eigenvalue above _TOLERANCE of the largest is
kept (correlation units keep a cut from acting on scale alone). A worker draws
independent unit primaries eta and rebuilds the curve with coefficients
  X = mean(X) + C_XB D^-1 V L^(-1/2) eta,
the best linear predictor of the member prediction coordinates X from beta on
the grid. It reproduces beta exactly on the grid and is exact everywhere
whenever X is recoverable from beta on the domain (every small parametric
curve). The physical/mass block keeps its full eigenbasis, every positive mode,
as independent primaries z: strongly correlated flow-time couplings have real
correlation eigenvalues below any such tolerance.

The worker runs the unchanged serial calculation and returns derivatives with
respect to (eta, z); the parent maps them to R (L^(-1/2) V^T D^-1 for the curve,
the orthogonal eigenvectors for the rest) and attaches them to the LIVE R, so
every upstream correlation, including with Lambda, is retained. Nothing is
inverted except the retained eigenvalues.

Workers then carry rank(R) primaries, about 30-200 for a regional curve,
instead of every member coefficient (~1600 for a Gaussian-process average),
which is what made those candidates slow. The dropped spectrum is bounded and
checked; it is a numerical, not a statistical, truncation.

Independent primaries matter: covariances computed from one dense correlated
block are symmetric only to summation order, which fails the fit's strict
symmetry check on strongly correlated sources. On real inputs, candidate fits
amplify rounding-level input changes into percent-level t0 uncertainties, so
parallel and serial members agree only to that level. The serial calculation
shows the same sensitivity when its own input covariance is rescaled by
1+-1e-15 (docs/chiral-scale.md).
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace

import gvar as gv
import numpy as np

from ..data.beta_archive import BetaFunctionValidation
from ..execution import ordered_map
from ..lambda_parameter.beta import ContinuumBeta
from .api import (ChiralScaleCalculation, ChiralScaleError, ChiralScalePlan, ChiralScaleResult,
                  EnergyCoefficients, FlowConvention, MassInputs, MasslessBeta, PhysicalFlowData)


_GRID = 512
_TOLERANCE = 1e-12     # retained correlation eigenvalues, relative to the largest


def _coordinates(beta: MasslessBeta) -> tuple[gv.GVar, ...]:
    return tuple(v for m in beta.curve.members for v in (*m.fluctuation, m.spread))


def _others(physical: PhysicalFlowData, masses: MassInputs) -> tuple[gv.GVar, ...]:
    return (*physical.spacings_fm, *(x for row in physical.couplings for x in row), *masses.values)


@dataclass(frozen=True)
class _Reduction:
    """Numeric factors of the live candidate inputs; see the module docstring."""
    mean_x: np.ndarray
    loading_x: np.ndarray          # curve coordinates <- unit curve primaries
    curve_reattach: np.ndarray     # unit curve primaries -> live beta grid
    mean_others: np.ndarray
    others_vectors: np.ndarray     # physical/mass inputs = mean + V z, z of variance sdev^2
    others_sdev: np.ndarray

    @property
    def curve_rank(self) -> int:
        return self.curve_reattach.shape[0]

    @classmethod
    def build(cls, physical: PhysicalFlowData, beta: MasslessBeta,
              masses: MassInputs) -> tuple[np.ndarray, _Reduction]:
        grid = np.linspace(*beta.curve.domain, _GRID)
        coordinates, others = _coordinates(beta), _others(physical, masses)
        curve = beta.curve.evaluate(grid)
        everything = np.array((*coordinates, *curve, *others), dtype=object)
        covariance = np.asarray(gv.evalcov(everything), dtype=float)
        p, g = len(coordinates), len(grid)
        sd = np.sqrt(np.clip(np.diag(covariance), 0., None))
        cross = covariance[:p+g, p+g:]
        bound = 1e-12*np.outer(sd[:p+g], sd[p+g:])
        if np.any(abs(cross) > bound):
            raise ChiralScaleError('the beta curve and the physical/mass inputs are correlated; the '
                                   'reduced worker basis assumes independent blocks')
        # Curve: correlation spectrum of beta on the grid, cut at a numerical tolerance.
        c_bb = (covariance[p:p+g, p:p+g]+covariance[p:p+g, p:p+g].T)/2
        scale = sd[p:p+g]
        if np.any(scale == 0):
            raise ChiralScaleError('beta has zero variance on its measured domain; nothing to propagate')
        values, vectors = np.linalg.eigh(c_bb/np.outer(scale, scale))
        keep = values > _TOLERANCE*values[-1]
        if values[0] < -1e-9*values[-1]:
            raise ChiralScaleError('beta-grid correlation is not positive semidefinite beyond roundoff')
        whiten = vectors[:, keep]/np.sqrt(values[keep])[None, :]     # D^-1 (beta - mean) -> eta
        loading_x = (covariance[:p, p:p+g]/scale[None, :])@whiten
        # Physical and mass inputs: every positive mode, independent primaries (unchanged behaviour).
        c_oo = covariance[p+g:, p+g:]
        variance, other_vectors = np.linalg.eigh((c_oo+c_oo.T)/2)
        live = np.array((*curve, *others), dtype=object)
        return live, cls(np.asarray(gv.mean(coordinates), dtype=float), loading_x, (whiten/scale[:, None]).T,
                         np.asarray(gv.mean(others), dtype=float), other_vectors,
                         np.sqrt(np.clip(variance, 0., None)))

    def primaries(self) -> tuple[np.ndarray, np.ndarray]:
        return (gv.gvar(np.zeros(self.curve_rank), np.ones(self.curve_rank)),
                gv.gvar(np.zeros(len(self.others_sdev)), self.others_sdev))

    def reattach(self, derivatives: np.ndarray) -> np.ndarray:
        """Derivatives with respect to (curve primaries, other primaries) -> live (beta grid, others)."""
        r = self.curve_rank
        return np.c_[derivatives[:, :r]@self.curve_reattach, derivatives[:, r:]@self.others_vectors.T]


@dataclass(frozen=True)
class _Candidate:
    """Numeric-only payload: the curve's float coefficients plus the reduction factors."""
    plan: ChiralScalePlan
    curve: ContinuumBeta = field(repr=False)
    validation: BetaFunctionValidation
    beta_provenance: tuple[str, ...]
    nf: int
    nc: int
    ensembles: tuple[str, ...]
    times_fm2: tuple[float, ...]
    convention: FlowConvention
    physical_provenance: tuple[str, ...]
    physical_limitations: tuple[str, ...]
    mass_provenance: tuple[str, ...]
    coefficients: EnergyCoefficients | None = field(repr=False)
    weighting_covariance: np.ndarray = field(repr=False)
    reduction: _Reduction = field(repr=False)

    def rebuild(self) -> tuple[PhysicalFlowData, MasslessBeta, MassInputs, np.ndarray]:
        r = self.reduction
        eta, z = r.primaries()
        values = r.mean_x+r.loading_x@eta
        others = r.mean_others+r.others_vectors@z
        primaries = np.r_[eta, z]
        start, members = 0, []
        for member in self.curve.members:
            k = len(member.fluctuation)
            members.append(replace(member, fluctuation=tuple(values[start:start+k]), spread=values[start+k]))
            start += k+1
        beta = MasslessBeta._from_curve(replace(self.curve, members=tuple(members)), self.validation,
                                        self.beta_provenance, nf=self.nf, nc=self.nc)
        n, nt = len(self.ensembles), len(self.times_fm2)
        couplings = others[n:n+n*nt].reshape(n, nt)
        physical = PhysicalFlowData(self.ensembles, self.times_fm2, tuple(others[:n]),
                                    tuple(tuple(row) for row in couplings), self.convention,
                                    self.physical_provenance, self.physical_limitations)
        masses = MassInputs(*others[n+n*nt:], self.mass_provenance)
        return physical, beta, masses, primaries


@dataclass(frozen=True)
class _Outcome:
    result: ChiralScaleResult | None
    mean: np.ndarray | None = None
    derivatives: np.ndarray | None = None
    failure: str | None = None


def _solve(task: _Candidate) -> _Outcome:
    physical, beta, masses, primaries = task.rebuild()
    try:
        result = ChiralScaleCalculation(task.plan).run(
            physical, beta, masses=masses, coefficients=task.coefficients,
            weighting_covariance=task.weighting_covariance)
    except ChiralScaleError as error:
        return _Outcome(None, failure=str(error))
    outputs = np.array((result.t0_fm2, *result.parameters), dtype=object)
    return _Outcome(replace(result, t0_fm2=None, parameters=()),
                    np.asarray(gv.mean(outputs), dtype=float),
                    task.reduction.reattach(np.asarray(gv.deriv(outputs, primaries), dtype=float)))


def _tasks(
    plans: tuple[ChiralScalePlan, ...], covariances: tuple[np.ndarray, ...], physical: PhysicalFlowData,
    beta: MasslessBeta, masses: MassInputs, coefficients: EnergyCoefficients | None,
) -> tuple[np.ndarray, Iterator[_Candidate]]:
    live, reduction = _Reduction.build(physical, beta, masses)
    curve = replace(beta.curve, members=tuple(
        replace(m, fluctuation=tuple(float(gv.mean(x)) for x in m.fluctuation), spread=float(gv.mean(m.spread)))
        for m in beta.curve.members))
    tasks = (_Candidate(plan, curve, beta.validation, beta.provenance, beta.nf, beta.nc,
                        physical.ensembles, physical.times_fm2, physical.convention, physical.provenance,
                        physical.limitations, masses.provenance, coefficients, weighting, reduction)
             for plan, weighting in zip(plans, covariances))
    return live, tasks


def run_candidates(
    plans: tuple[ChiralScalePlan, ...], covariances: tuple[np.ndarray, ...], physical: PhysicalFlowData,
    beta: MasslessBeta, masses: MassInputs, coefficients: EnergyCoefficients | None, *, workers: int,
    on_wait=None,
) -> Iterator[ChiralScaleResult | ChiralScaleError]:
    """Yield each candidate result or its typed failure, in plan order."""
    basis, tasks = _tasks(plans, covariances, physical, beta, masses, coefficients)
    for outcome in ordered_map(_solve, tasks, workers=workers, on_wait=on_wait):
        if outcome.failure is not None:
            yield ChiralScaleError(outcome.failure)
            continue
        t0, *parameters = (gv.gvar_function(basis, m, row) for m, row in zip(outcome.mean, outcome.derivatives))
        yield replace(outcome.result, t0_fm2=t0, parameters=tuple(parameters))
