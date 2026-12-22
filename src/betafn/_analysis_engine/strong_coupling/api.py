"""Blinded r*Lambda + calibrated smearing radius -> alpha_MSbar^(5)(M_Z)."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import gvar as gv
import numpy as np
import qcdevol
from ..lambda_parameter import BlindedValue, LambdaResult, LambdaScheme, W0LambdaResult
from ..chiral_scale import ChiralScaleResult, ChiralScaleAverageResult
from ..fitting.source_covariance import source_covariance
from ..theory.msbar import (StrongCouplingError, MSbarRunning, positive,
                       match_bottom_coupling, match_bottom_lambda)
from ..theory.flow_constants import HBARC_GEV_FM
from ..core.artifact_metadata import json_sha256, make_manifest, verify_manifest

_DEFINITIONS = ('sqrt(8*t0)', 'sqrt(8)*w0')


def _definition(label):
    # These are two spellings of the same radius, not distinct conventions.
    return 'sqrt(8*t0)' if label == 'sqrt(8t0)' else label


def _factory(values):
    return next((gv.gvar_factory(v.cov) for v in values if isinstance(v, gv.GVar)), gv.gvar)


def _covariance(values):
    # Preserve numerically delicate fitted-source covariances on export.
    factory = _factory(values)
    v = tuple(x if isinstance(x, gv.GVar) else factory(float(x), 0.) for x in values)
    try:
        return source_covariance(v)
    except (ValueError, AssertionError) as error:
        raise StrongCouplingError('inputs must share one GVar source space; load a JOINT archive') from error


@dataclass(frozen=True)
class SmearingRadius:
    """A calibrated CHIRAL smearing radius in fm, never t0 or w0 itself."""
    fm: object
    definition: str

    def __post_init__(self):
        positive(self.fm, 'smearing radius [fm]')
        if self.definition not in _DEFINITIONS:
            raise StrongCouplingError('declare sqrt(8*t0) or sqrt(8)*w0 for the smearing radius')

    @classmethod
    def from_chiral_result(cls, result, *, scales=None):
        if not isinstance(result, (ChiralScaleResult, ChiralScaleAverageResult)):
            raise StrongCouplingError('expected a live chiral-scale result')
        # Consume the chiral module's explicitly normalized output. Do not
        # reinterpret sqrt(t0), t0, or a physical rather than chiral w0 here.
        if scales is not None:
            return cls(result.smearing_radius_at_w0_fm(scales), 'sqrt(8)*w0')
        return cls(result.smearing_radius_fm, result.smearing_radius_definition)

    @classmethod
    def from_w0(cls, w0_chiral_fm):
        """Explicit adapter for a calibrated chiral w0, including sqrt(8)."""
        positive(w0_chiral_fm, 'chiral w0 [fm]')
        return cls(np.sqrt(8)*w0_chiral_fm, 'sqrt(8)*w0')


@dataclass(frozen=True, repr=False)
class BlindedPrediction:
    """A derived blinded observable; NOT a multiplicatively blinded alpha.

    Deliberately distinct from lambda_parameter.BlindedValue: its release
    routine cannot apply an inverse Lambda blind to this nonlinear result.
    """
    value: object
    observable: str
    units: str
    blind_id: str

    def __repr__(self):
        return f'BLINDED {self.observable} = {self.value} {self.units} [blind_id={self.blind_id}]'


@dataclass(frozen=True, repr=False)
class StrongCouplingInputs:
    """Jointly correlated inputs. The normalization is ALREADY blinded.

    The radius and normalization must refer to the same all-four-massless
    reference scale. Separate marginal archives do not determine their
    covariance. Use live results or this class's joint JSON archive.
    """
    normalization: BlindedValue
    radius: SmearingRadius
    normalization_definition: str
    bottom_mass_gev: object
    z_mass_gev: object = 91.1876
    z_width_gev: object = 2.4952
    provenance: tuple[str, ...] = ()
    nf: int = 4
    nc: int = 3

    def __post_init__(self):
        if (not isinstance(self.normalization, BlindedValue)
                or self.normalization.scheme != LambdaScheme.MSbar.value
                or not isinstance(self.normalization.blind_id, str)
                or not self.normalization.blind_id.strip()):
            raise StrongCouplingError('expected an already-blinded MSbar radius*Lambda with a blind ID')
        if not isinstance(self.radius, SmearingRadius) or self.normalization_definition != self.radius.definition:
            raise StrongCouplingError('normalization and calibrated smearing radius definitions must agree')
        if _definition(self.normalization.normalization) != self.radius.definition:
            raise StrongCouplingError('upstream normalization is not the declared smearing radius (check sqrt(8))')
        if type(self.nf) is not int or type(self.nc) is not int or (self.nf, self.nc) != (4, 3):
            raise StrongCouplingError('this application requires SU(3), nf=4 input and nf=5 output')
        object.__setattr__(self, 'provenance', tuple(self.provenance))
        if not self.provenance or any(not isinstance(s, str) or not s.strip() for s in self.provenance):
            raise StrongCouplingError('declare input provenance and the cross-covariance policy')
        for name, value in zip(self.input_names, self.values):
            positive(value, name)
        if float(gv.mean(self.z_mass_gev)) <= 2*float(gv.mean(self.bottom_mass_gev)):
            raise StrongCouplingError('the Z scale must be above the bottom matching window')
        # Validates the shared source space; kept, since the evaluation costs minutes
        # for inputs with ~1e6 ancestors (replace() builds a new instance and recomputes).
        object.__setattr__(self, '_joint_covariance', _covariance(self.values))

    @property
    def input_names(self):
        return ('blinded_radius_lambda_msbar', 'smearing_radius_fm',
                'bottom_msbar_mass_at_itself_gev', 'z_conventional_mass_gev', 'z_width_gev')

    @property
    def values(self):
        return (self.normalization.value, self.radius.fm, self.bottom_mass_gev,
                self.z_mass_gev, self.z_width_gev)

    @property
    def complex_pole_mass_gev(self):
        """sqrt(Re s_pole), with s_pole=Mbar^2-i Mbar*Gammabar."""
        return self.z_mass_gev/gv.sqrt(1+(self.z_width_gev/self.z_mass_gev)**2)

    @classmethod
    def from_results(cls, lambda_result, chiral_result, *, bottom_mass_gev=None,
                     z_mass_gev=91.1876, z_width_gev=2.4952, provenance):
        """Combine LIVE t0 results; retain their shared beta-function ancestry.

        Default mb(mb)=4.195(14) GeV (nf=5), Bazavov et al. 1802.04248,
        is created independent of other inputs in the same GVar source space.
        Supply a correlated mass explicitly when its joint covariance exists.
        Z defaults are fixed conventional LEP reference energies, not a claim
        of exact measured mass/width; correlated GVars can be supplied instead.
        """
        if not isinstance(lambda_result, (LambdaResult, W0LambdaResult)):
            raise StrongCouplingError('expected a live LambdaResult or W0LambdaResult')
        reference = lambda_result.reference if isinstance(lambda_result, W0LambdaResult) else lambda_result
        target = .3*16*np.pi**2/3
        if not np.isclose(reference.reference_coupling, target, rtol=2e-14, atol=0):
            raise StrongCouplingError('Lambda reference is not the t0 definition of this chiral result')
        members = chiral_result.members if isinstance(chiral_result, ChiralScaleAverageResult) else (chiral_result,)
        if any(not isinstance(m, ChiralScaleResult) or not m.diagnostics.converged
               or m.diagnostics.at_boundary for m in members):
            raise StrongCouplingError('chiral scale must have converged away from a domain boundary')
        normalization = lambda_result.value(LambdaScheme.MSbar)
        radius = SmearingRadius.from_chiral_result(chiral_result,
            scales=lambda_result.scales if isinstance(lambda_result, W0LambdaResult) else None)
        source = tuple(provenance)
        if bottom_mass_gev is None:
            bottom_mass_gev = _factory((normalization.value, radius.fm))(4.195, .014)
            source += ('mb(mb), nf=5: Bazavov et al. arXiv:1802.04248; independent external mass input.',)
        return cls(normalization, radius, radius.definition, bottom_mass_gev,
                   z_mass_gev, z_width_gev, source,
                   reference.functions.nf, reference.functions.nc)

    def __repr__(self):
        return f'StrongCouplingInputs(BLINDED, {self.normalization_definition}, nf=4, blind_id={self.normalization.blind_id})'

    def to_record(self):
        return dict(schema='betafn._analysis_engine.blinded-strong-coupling-inputs', version=1,
                    blinded=True, blind_id=self.normalization.blind_id, scheme='MSbar',
                    nf=self.nf, nc=self.nc, normalization_definition=self.normalization_definition,
                    names=list(self.input_names), mean=np.asarray(gv.mean(self.values)).tolist(),
                    covariance=np.array(self._joint_covariance).tolist(), provenance=list(self.provenance),
                    uncertainty='Joint local Gaussian propagation; shared input covariance retained.')

    def save(self, path):
        record = self.to_record()
        record["artifact_metadata"] = make_manifest(record["schema"], {"record": json_sha256(record)})
        _save(path, record)

    @classmethod
    def load(cls, path):
        r = json.loads(Path(path).read_text())
        if "artifact_metadata" in r:
            manifest = r.pop("artifact_metadata")
            try:
                verify_manifest(manifest, "betafn._analysis_engine.blinded-strong-coupling-inputs", {"record": json_sha256(r)})
            except ValueError as exc:
                raise StrongCouplingError(str(exc)) from exc
        if (r.get('schema') != 'betafn._analysis_engine.blinded-strong-coupling-inputs' or r.get('version') != 1
                or r.get('blinded') is not True or r.get('scheme') != 'MSbar'):
            raise StrongCouplingError('expected a labelled, blinded JOINT strong-coupling archive')
        mean, covariance = np.asarray(r['mean'], float), np.asarray(r['covariance'], float)
        if (mean.shape != (5,) or covariance.shape != (5, 5) or not np.isfinite(mean).all()
                or not np.isfinite(covariance).all() or np.any(np.diag(covariance)<0)):
            raise StrongCouplingError('invalid joint input mean/covariance')
        scale = np.sqrt(np.diag(covariance)); scale = np.where(scale>0, scale, 1.)
        corr = covariance/scale[:, None]/scale[None, :]
        if not np.allclose(corr, corr.T, rtol=0, atol=1e-13):
            raise StrongCouplingError('asymmetric joint covariance')
        eigen, vectors = np.linalg.eigh((corr+corr.T)/2)
        if eigen[0] < -1e-12:
            raise StrongCouplingError('joint covariance is not positive semidefinite')
        factory = gv.gvar_factory()
        values = mean + (scale[:, None]*vectors*np.sqrt(np.maximum(eigen, 0))[None, :])@factory(np.zeros(5), np.ones(5))
        result = cls(BlindedValue(values[0], 'MSbar', r['blind_id'], r['normalization_definition']),
                     SmearingRadius(values[1], r['normalization_definition']), r['normalization_definition'],
                     *values[2:], tuple(r['provenance']), r['nf'], r['nc'])
        if r['names'] != list(result.input_names):
            raise StrongCouplingError('joint input order/units do not match the schema')
        return result


def _save(path, record):
    path = Path(path)
    if path.suffix != '.json':
        raise StrongCouplingError('safe archives must end in .json')
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / 'record.json'
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False)+'\n',
                             encoding='utf-8')
        temporary.replace(path)


@dataclass(frozen=True)
class StrongCouplingCalculation:
    """N-loop running, (N-1)-loop bottom matching, both Z conventions."""
    loops: int = 5
    bottom_scale_ratio: float = 1.
    rtol: float = 1e-10

    def __post_init__(self):
        MSbarRunning(4, self.loops, rtol=self.rtol)
        if not np.isfinite(self.bottom_scale_ratio) or not .5 <= self.bottom_scale_ratio <= 2:
            raise StrongCouplingError('bottom scale ratio must lie in [0.5,2]')

    def run(self, inputs):
        if not isinstance(inputs, StrongCouplingInputs):
            raise StrongCouplingError('pass joint StrongCouplingInputs')
        low, high = (MSbarRunning(n, self.loops, rtol=self.rtol) for n in (4, 5))
        # The calibration is already a smearing radius. No hidden sqrt(8)
        # belongs in this conversion, regardless of t0 versus w0 reference.
        lam4 = HBARC_GEV_FM*inputs.normalization.value/inputs.radius.fm
        mb = inputs.bottom_mass_gev; mu = self.bottom_scale_ratio*mb
        a4 = low.alpha_from_lambda(lam4, mu)
        a5 = match_bottom_coupling(a4, mb, loops=self.loops,
                                  scale_ratio=self.bottom_scale_ratio, rtol=self.rtol)
        lam5_c = high.lambda_from_alpha(a5, mu)
        lam5_l = match_bottom_lambda(lam4, mb, loops=self.loops)
        conventional, pole = inputs.z_mass_gev, inputs.complex_pole_mass_gev
        quantities = (
            ('lambda4_gev', lam4, 'GeV'), ('lambda5_coupling_gev', lam5_c, 'GeV'),
            ('lambda5_direct_gev', lam5_l, 'GeV'), ('alpha4_at_threshold', a4, ''),
            ('alpha5_at_threshold', a5, ''),
            ('alpha_s_mz', high.evolve(a5, mu, conventional), ''),
            ('alpha_s_mz_direct', high.alpha_from_lambda(lam5_l, conventional), ''),
            ('alpha_s_complex_pole', high.evolve(a5, mu, pole), ''),
            ('alpha_s_complex_pole_direct', high.alpha_from_lambda(lam5_l, pole), ''),
        )
        values = tuple(BlindedPrediction(v, name, units, inputs.normalization.blind_id)
                       for name, v, units in quantities)
        return StrongCouplingResult(self, inputs, values)

    def sensitivities(self, inputs):
        """Declared finite-order diagnostics, not independent Gaussian errors.

        The direct Lambda relation always matches at mb(mb); threshold-scale
        variation concerns the coupling route. Nothing is silently BMA'd.
        """
        baseline = self.run(inputs)
        scenarios = [(f'bottom_scale_{r:g}', replace(self, bottom_scale_ratio=r).run(inputs))
                     for r in (.5, 1., 2.) if r != self.bottom_scale_ratio]
        if self.loops>1:
            scenarios.append((f'loops_{self.loops-1}', replace(self, loops=self.loops-1).run(inputs)))
        central = baseline.alpha_s_mz.value
        return dict(blinded=True, blind_id=inputs.normalization.blind_id,
                    policy='Differences from central; diagnostics only, no automatic variance or BMA weight.',
                    route_difference_mean=float(gv.mean(baseline.route_difference.value)),
                    scenarios=[dict(name=name, alpha_s_mz_mean=float(gv.mean(r.alpha_s_mz.value)),
                                    shift=float(gv.mean(r.alpha_s_mz.value-central)), plan=asdict(r.configuration))
                               for name, r in scenarios])


@dataclass(frozen=True, repr=False)
class StrongCouplingResult:
    configuration: StrongCouplingCalculation
    inputs: StrongCouplingInputs = field(repr=False)
    predictions: tuple[BlindedPrediction, ...]

    def value(self, name):
        for prediction in self.predictions:
            if prediction.observable == name:
                return prediction
        raise StrongCouplingError(f'unknown observable {name!r}')

    @property
    def alpha_s_mz(self):return self.value('alpha_s_mz')

    @property
    def alpha_s_mz_direct(self):return self.value('alpha_s_mz_direct')

    @property
    def route_difference(self):
        return BlindedPrediction(self.alpha_s_mz_direct.value-self.alpha_s_mz.value,
            'direct Lambda minus coupling route at conventional MZ', '', self.inputs.normalization.blind_id)

    def __repr__(self):return self.report()

    def _joint_output_covariance(self):
        """Covariance of (predictions..., radius, route difference) in ONE
        primary-factor evaluation; the nearly cancelling route difference is
        evaluated directly rather than from C_cc + C_dd - 2 C_cd."""
        return _covariance((*(p.value for p in self.predictions), self.inputs.radius.fm,
                            self.route_difference.value))

    def report(self, covariance=None):
        """covariance: optional output of _joint_output_covariance (avoids re-evaluation)."""
        p, x = self.configuration, self.inputs
        # Formatting a GVar needs only its mean and SD. gvar's own SD costs
        # O(n^2) in the number n of ancestral primaries (n ~ 1e6 here, minutes
        # per value), so take all SDs from one evaluation through the exact
        # primary factorization used for every exported covariance, then format.
        C = self._joint_output_covariance() if covariance is None else np.asarray(covariance, float)
        names = [q.observable for q in self.predictions]
        i = {name: names.index(name) for name in ('alpha_s_mz', 'alpha_s_mz_direct',
                                                    'alpha_s_complex_pole', 'alpha_s_complex_pole_direct')}
        c, d = i['alpha_s_mz'], i['alpha_s_mz_direct']
        e, f = i['alpha_s_complex_pole'], i['alpha_s_complex_pole_direct']
        variances = (C[-2, -2], C[c, c], C[d, d], C[e, e], C[f, f], C[-1, -1])
        shown = (x.radius.fm, self.alpha_s_mz.value, self.alpha_s_mz_direct.value,
                 self.value('alpha_s_complex_pole').value,
                 self.value('alpha_s_complex_pole_direct').value, self.route_difference.value)
        display = gv.gvar_factory()  # private store: adds nothing to the analysis store
        radius, mz, mz_direct, pole, pole_direct, difference = (
            display(float(gv.mean(v)), float(np.sqrt(max(float(var), 0.)))) for v, var in zip(shown, variances))
        return '\n'.join((
            f'BLINDED alpha_MSbar^(5)(MZ); blind ID={x.normalization.blind_id}',
            f'Calibrated smearing radius {x.radius.definition} = {radius} fm; nf=4 -> 5.',
            f'{p.loops}-loop running / {p.loops-1}-loop matching; mu_b/mb(mb)={p.bottom_scale_ratio:g}.',
            f'Conventional MZ={x.z_mass_gev} GeV: coupling route {mz}; direct Lambda route {mz_direct}.',
            f'Complex-pole MZ={x.complex_pole_mass_gev} GeV: coupling route {pole}; direct Lambda route {pole_direct}.',
            f'Correlated direct-minus-coupling difference: {difference}.',
            'Errors propagate the supplied joint inputs. Perturbative scenarios are separate.',
            'The inherited Lambda blind acts nonlinearly on alpha_s; no unblinding is performed.'))

    def to_record(self):
        values = tuple(p.value for p in self.predictions)
        joint = self._joint_output_covariance()
        return dict(schema='betafn._analysis_engine.blinded-strong-coupling-result', version=1, blinded=True,
                    blind_id=self.inputs.normalization.blind_id, scheme='MSbar', nf=5, nc=3,
                    plan=asdict(self.configuration), inputs=self.inputs.to_record(),
                    names=[p.observable for p in self.predictions], units=[p.units for p in self.predictions],
                    mean=np.asarray(gv.mean(values)).tolist(), covariance=joint[:-2, :-2].tolist(),
                    backend=dict(qcdevol=qcdevol.__version__, gvar=gv.__version__, numpy=np.__version__),
                    lambda_route='RunDec Eq.35 / CRunDec3.1 DecLambdaUp, matching at mb(mb)',
                    report=self.report(joint))

    def save(self, path):_save(path, self.to_record())

    def error_budget(self, *, components=(), additional_systematics=(), perturbative_checks=True):
        from .budget import error_budget
        return error_budget(self, components=components, additional_systematics=additional_systematics,
                            perturbative_checks=perturbative_checks)
