"""Forward blind-range checks against attributed public Lambda hypotheses.

For each reference compute alpha_s^(5)(MZ; f Lambda_MSbar^(4)), with
f uniform on DECLARED_FACTOR_RANGE. Multiply Lambda BEFORE bottom matching.
References: Bruno et al., DOI 10.1103/PhysRevLett.119.102001, Table III;
Dalla Brida et al., DOI 10.1140/epjc/s10052-022-10998-3, Eq. (5.1).
Running and matching: theory/msbar.py and its primary authorities.

This module accepts no blind object, path, seed, factor, continuum curve or
unblinded analysis normalization. It never estimates the actual factor. The
literature hypotheses are not averaged or used as scale-setting inputs.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import json

import gvar as gv
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr

from ..lambda_parameter.blinding import DECLARED_FACTOR_RANGE
from ..theory.msbar import MSbarRunning, StrongCouplingError, match_bottom_coupling
from .analysis import StrongCouplingAnalysisResult
from .api import StrongCouplingCalculation, _save

PROBABILITIES = (.01, .025, .05, .16, .25, .5, .75, .84, .95, .975, .99)


@dataclass(frozen=True)
class PublishedLambda:
    label: str
    mean: float
    errors: tuple[tuple[str, float], ...]
    citation: str
    doi: str
    url: str
    location: str

    def __post_init__(self) -> None:
        object.__setattr__(self, 'errors', tuple((name, float(sd)) for name, sd in self.errors))
        if (not np.isfinite(self.mean) or self.mean <= 0 or not self.errors
                or any(not name or not np.isfinite(sd) or sd <= 0 for name, sd in self.errors)
                or any(not text for text in (self.label, self.citation, self.doi, self.url, self.location))):
            raise StrongCouplingError('published Lambda needs positive inputs and full attribution')

    @property
    def sd(self) -> float:
        return float(np.sqrt(sum(sd*sd for _, sd in self.errors)))

    @classmethod
    def load(cls, path: str | Path) -> tuple[PublishedLambda, ...]:
        record = json.loads(Path(path).read_text())
        if ((record.get('schema'), record.get('version'), record.get('scheme'), record.get('units'),
             record.get('nf'), record.get('nc')) != ('betafn._analysis_engine.published-lambda', 1, 'MSbar', 'GeV', 4, 3)):
            raise StrongCouplingError('expected attributed SU(3), nf=4 MSbar Lambda references in GeV')
        references = tuple(cls(**r) for r in record['references'])
        if not references or len({r.label for r in references}) != len(references):
            raise StrongCouplingError('literature references need distinct labels')
        return references


@dataclass(frozen=True)
class LiteraturePrediction:
    reference: PublishedLambda
    factors: tuple[float, ...]
    means: tuple[float, ...]
    errors: tuple[float, ...]
    weights: tuple[float, ...]

    def cdf(self, alpha: float | np.ndarray) -> np.ndarray:
        x = np.asarray(alpha)
        return ndtr((x[..., None]-self.means)/self.errors) @ np.asarray(self.weights)

    def density(self, alpha: float | np.ndarray) -> np.ndarray:
        z = (np.asarray(alpha)[..., None]-self.means)/self.errors
        return (np.exp(-z*z/2)/(np.sqrt(2*np.pi)*np.asarray(self.errors))) @ np.asarray(self.weights)

    @property
    def domain(self) -> tuple[float, float]:
        m, s = np.asarray(self.means), np.asarray(self.errors)
        return float(np.min(m-9*s)), float(np.max(m+9*s))

    def quantiles(self, probabilities: tuple[float, ...] = PROBABILITIES) -> tuple[float, ...]:
        if any(not np.isfinite(q) or not 0 < q < 1 for q in probabilities):
            raise StrongCouplingError('predictive probabilities must lie strictly between zero and one')
        return tuple(float(brentq(lambda x: float(self.cdf(x))-q, *self.domain)) for q in probabilities)

    @property
    def mean(self) -> float:
        return float(np.asarray(self.weights) @ np.asarray(self.means))

    @property
    def mode(self) -> float:
        grid = np.linspace(*self.domain, 2001)
        d = self.density(grid)
        candidates = [grid[0], grid[-1]]
        for i in np.flatnonzero((d[1:-1] >= d[:-2]) & (d[1:-1] >= d[2:]))+1:
            candidates.append(minimize_scalar(lambda x: -float(self.density(x)),
                                              bounds=(grid[i-1], grid[i+1]), method='bounded').x)
        return float(max(candidates, key=lambda x: float(self.density(x))))


@dataclass(frozen=True)
class LiteratureBlindCompatibility:
    predictions: tuple[LiteraturePrediction, ...]
    observed: float
    observed_sd: float
    running: StrongCouplingCalculation
    bottom_mass_gev: float
    z_mass_gev: float

    @classmethod
    def from_result(cls, alpha: StrongCouplingAnalysisResult, *,
                    references: tuple[PublishedLambda, ...], points: int = 96) -> LiteratureBlindCompatibility:
        """Extract ONLY the blinded alpha and public running/mass settings."""
        if not isinstance(alpha, StrongCouplingAnalysisResult):
            raise StrongCouplingError('pass a blinded StrongCouplingAnalysisResult')
        if type(points) is not int or points < 16 or not references:
            raise StrongCouplingError('use at least 16 factor quadrature points and a literature reference')
        calculation = alpha.configuration.running
        inputs = alpha.prediction.inputs
        # Never inspect inputs.normalization or inputs.radius, or any blind ID.
        mb = float(gv.mean(inputs.bottom_mass_gev))
        mz = float(gv.mean(inputs.z_mass_gev))
        low, high = (MSbarRunning(n, calculation.loops, rtol=calculation.rtol) for n in (4, 5))
        nodes, weights = np.polynomial.legendre.leggauss(points)
        a, b = DECLARED_FACTOR_RANGE
        factors = a+(b-a)*(nodes+1)/2
        rows = []
        for reference in references:
            factory = gv.gvar_factory()
            lam = factory(reference.mean, reference.sd)
            values = []
            for factor in factors:
                mu = calculation.bottom_scale_ratio*mb
                a4 = low.alpha_from_lambda(factor*lam, mu)
                a5 = match_bottom_coupling(a4, mb, loops=calculation.loops,
                    scale_ratio=calculation.bottom_scale_ratio, rtol=calculation.rtol)
                values.append(high.evolve(a5, mu, mz))
            rows.append(LiteraturePrediction(reference, tuple(map(float, factors)),
                tuple(map(float, gv.mean(values))), tuple(map(float, gv.sdev(values))), tuple(weights/2)))
        return cls(tuple(rows), float(gv.mean(alpha.alpha_s_mz.value)),
                   float(alpha.budget.to_record()['working_combined_sd']), calculation, mb, mz)

    def to_record(self) -> dict[str, object]:
        return dict(schema='betafn._analysis_engine.forward-literature-blind-check', version=1,
            observed=dict(blinded=True, alpha_s_mz=self.observed, working_sd=self.observed_sd),
            declared_factor_range=list(DECLARED_FACTOR_RANGE), running=asdict(self.running),
            bottom_mass_gev=self.bottom_mass_gev, z_mass_gev=self.z_mass_gev,
            interpretation='Forward hypotheses alpha_s(f*Lambda_literature), not a posterior for the actual factor or true analysis result. References remain separate and may be correlated.',
            uncertainty='Uniform factor, Gaussian local propagation of quoted Lambda errors; bottom/Z masses held at declared central values. Observed SD displayed separately, not convolved into predictive percentile. Running/matching settings match the analysis; no extra truncation envelope.',
            references=[dict(**asdict(row), quantile_probabilities=list(PROBABILITIES),
                quantiles=list(row.quantiles()), mean=row.mean, mode=row.mode,
                observed_predictive_percentile=100*float(row.cdf(self.observed))) for row in self.predictions])

    def save(self, path: str | Path) -> None:
        _save(path, self.to_record())

    def report(self) -> str:
        lines = ['Forward literature/blind-range comparison; observed alpha_s remains BLINDED',
                 f'Observed blinded alpha_s={self.observed:.5f}; working SD={self.observed_sd:.5f}']
        for row in self.predictions:
            lo, median, hi = row.quantiles((.025, .5, .975))
            lines.extend((f'{row.reference.label}: forward 95% interval [{lo:.5f}, {hi:.5f}]; median {median:.5f}; '
                          f'observed percentile {100*float(row.cdf(self.observed)):.1f}%',
                          f'  Forward mean {row.mean:.5f}; mode {row.mode:.5f}',
                          f'  DOI: {row.reference.doi}; {row.reference.location}'))
        lines.append('Separate literature hypotheses; no factor is inferred and no blind file is accessed.')
        return '\n'.join(lines)
