"""Physical flow data + finite massless running -> conditional chiral t0.

This vertical slice supports SU(3) with four fundamental flavours. It never
constructs a Lambda parameter. Correlated GVars retain their input ancestry.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from functools import lru_cache
from functools import cached_property
from importlib import resources
from pathlib import Path
from typing import Callable, TYPE_CHECKING
import hashlib
import json

import gvar as gv
import numpy as np
from scipy import interpolate, linalg

from betafn._analysis_engine.data.beta_archive import BetaFunctionValidation
from ..theory.flow_energy import HARLANDER_MASON_SHA256, HARLANDER_MASON_SOURCE
from ._coefficients import Coefficients
from ._constants import MC, RATIO, TREF, U0
from ._joint import Problem, freeze_full_metric
from ._numerics import record
from ._trajectory import Trajectory
from ._operators import MATCHED_FAMILIES, SOURCE as OPERATOR_SOURCE

if TYPE_CHECKING:
    from ..lambda_parameter import ContinuumBetaFunctions
    from ..lambda_parameter.beta import ContinuumBeta


class ChiralScaleError(ValueError):
    """Unsupported input, domain, covariance, or unresolved scale fit."""


class FitMetric(str, Enum):
    FULL = 'full'
    BRUNO_SOMMER = 'bruno-sommer'


@dataclass(frozen=True)
class MasslessBeta:
    """One correlated continuum curve, reused for every finite integral.

    ``central_evaluator`` is an optional equivalent fast mean evaluator; its
    agreement is checked. Validation status is never inferred from fit quality.
    ``curve`` is the regional continuum curve behind ``evaluator``, when there
    is one; parallel candidates need it to carry the curve's GVar coordinates.
    """
    evaluator: Callable = field(repr=False, compare=False)
    domain: tuple[float, float]
    validation: BetaFunctionValidation
    provenance: tuple[str, ...]
    central_evaluator: Callable | None = field(default=None, repr=False, compare=False)
    nf: int = 4
    nc: int = 3
    convention: str = 'beta=-t du/dt'
    normalization: str = 'u=(16*pi^2/3)*t^2<E>'
    curve: ContinuumBeta | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self,'domain',tuple(self.domain))
        object.__setattr__(self,'provenance',tuple(self.provenance))
        if (self.nf,self.nc)!=(4,3) or self.convention!='beta=-t du/dt' or self.normalization!='u=(16*pi^2/3)*t^2<E>':
            raise ChiralScaleError('chiral scale matching currently requires the declared SU(3), Nf=4 flow convention')
        if len(self.domain)!=2 or not np.isfinite(self.domain).all() or not 0<self.domain[0]<U0<=self.domain[1]:
            raise ChiralScaleError('finite beta domain must contain the t0 threshold and start above zero')
        if not isinstance(self.validation,BetaFunctionValidation) or not self.provenance:
            raise ChiralScaleError('massless curve requires validation status and provenance')
        grid=np.linspace(*self.domain,33)
        truth=np.asarray(gv.mean(self.evaluate(grid)))
        if np.any(truth>=0):raise ChiralScaleError('beta must be negative on the finite integration path')
        if self.central_evaluator is not None:
            fast=np.asarray(self.central_evaluator(grid))
            if fast.shape!=truth.shape or not np.allclose(fast,truth,rtol=2e-11,atol=1e-13):
                raise ChiralScaleError('central beta evaluator disagrees with the correlated curve')

    def evaluate(self,u):
        x=np.asarray(u)
        if not np.isfinite(x).all() or np.any(x<self.domain[0]) or np.any(x>self.domain[1]):
            raise ChiralScaleError('requested coupling outside the finite beta domain')
        result=np.asarray(self.evaluator(x))
        if result.shape!=x.shape or not np.isfinite(gv.mean(result)).all():
            raise ChiralScaleError('beta evaluator returned invalid values or shape')
        return result

    def mean(self,u):
        x=np.asarray(u)
        if not np.isfinite(x).all() or np.any(x<self.domain[0]) or np.any(x>self.domain[1]):
            raise ChiralScaleError('central coupling outside the finite beta domain')
        result=np.asarray(gv.mean(self.evaluate(x))) if self.central_evaluator is None else np.asarray(self.central_evaluator(x))
        if result.shape!=x.shape or not np.isfinite(result).all() or np.any(result>=0):
            raise ChiralScaleError('central beta is not finite and negative')
        return result

    def gvar_factory(self):
        """Factory for independent physical inputs in this curve's source space."""
        value=self.evaluate(U0).item()
        return gv.gvar_factory(value.cov) if isinstance(value,gv.GVar) else gv.gvar

    @classmethod
    def from_continuum(
        cls, functions: ContinuumBetaFunctions, *, region: str = 'all',
        flow: str = 'wilson', observable: str = 'common', extension: float | None = None,
    ) -> MasslessBeta:
        """Select a finite regional curve without detaching its source covariance.

        A UV-continued curve (single-region continuum) extends to u = 0; the chiral
        scale uses its measured domain only, with the same members and sources.

        ``extension`` (off by default) is a declared upper coupling above the measured
        domain. The fitted form is then used beyond its data, which only members whose
        form is pole-free for u >= 0 with a declared strong-coupling asymptote may do
        (compactified polynomials). Its uncertainty there is the members' propagated
        parameter covariance and model spread; no extra error is added. Recorded in
        the provenance. User decision, 2026-10-28.
        """
        from ..fitting.compactified import CompactifiedPolynomialModel
        curve = functions.curve(region, flow, observable)
        note = f'Finite matching curve: {region}/{flow}/{observable}'
        if curve.ultraviolet:
            curve = replace(curve, ultraviolet=False)
            note += ' (measured domain of a UV-continued curve)'
        if extension is not None:
            top = curve.measured_domain[1]
            if not np.isfinite(extension) or extension <= top:
                raise ChiralScaleError('beta extension must be a finite coupling above the measured domain')
            if not all(isinstance(m.bound.model, CompactifiedPolynomialModel) for m in curve.members):
                raise ChiralScaleError('beta extension requires compactified-polynomial members (pole-free, declared asymptote)')
            curve = replace(curve, measured_domain=(curve.measured_domain[0], float(extension)))
            note += f'; EXTRAPOLATED from the measured top u={top:.6g} to u={float(extension):.6g} with the fitted form'
        return cls._from_curve(curve, functions.validation, (*functions.provenance, note),
                               nf=functions.nf, nc=functions.nc)

    @classmethod
    def _from_curve(cls, curve: ContinuumBeta, validation: BetaFunctionValidation,
                    provenance: tuple[str, ...], *, nf: int, nc: int) -> MasslessBeta:
        def central(u: object) -> np.ndarray:
            x = np.asarray(u)
            return sum(m.weight*m.central(x.ravel()) for m in curve.members).reshape(x.shape)

        return cls(curve.evaluate, curve.domain, validation, provenance,
                   central_evaluator=_fast_central(curve, central), nf=nf, nc=nc, curve=curve)


def _fast_central(curve: ContinuumBeta, exact: Callable) -> Callable:
    """Exact mixture mean with Gaussian-process members sharing a model combined.

    The trajectory ODE calls the central curve at one coupling at a time, about
    10^5 times per candidate, and a Gaussian-process member evaluates its kernel
    against every Nystrom node per call. Such a member is affine in its
    coefficients, so members sharing one bound model (differing only in window
    or cutoff) sum algebraically: sum_m w_m f(c_m) = W f(sum_m w_m c_m / W).
    The combined evaluator is checked against the exact sum. Polynomial
    interpolation is not used: Matern sample paths are only finitely smooth.
    Curves without Gaussian-process members keep the exact sum unchanged.
    """
    from ..fitting.gaussian_process import GaussianProcessRemainder
    if not any(isinstance(m.bound.model, GaussianProcessRemainder) for m in curve.members):
        return exact
    groups: dict[object, list[float | np.ndarray]] = {}
    others = []
    for member in curve.members:
        if isinstance(member.bound.model, GaussianProcessRemainder):
            entry = groups.setdefault(member.bound, [0., np.zeros(len(member.parameters))])
            entry[0] += member.weight
            entry[1] = entry[1]+member.weight*np.asarray(member.parameters, dtype=float)
        else:
            others.append(member)
    combined = tuple((bound, weight, coefficients/weight) for bound, (weight, coefficients) in groups.items())

    def fast(u: object) -> np.ndarray:
        x = np.asarray(u, dtype=float)
        flat = x.ravel()
        total = sum(weight*np.asarray(bound.evaluate(flat, coefficients), dtype=float)
                    for bound, weight, coefficients in combined)
        if others:
            total = total+sum(m.weight*m.central(flat) for m in others)
        return np.asarray(total).reshape(x.shape)

    check = np.linspace(*curve.domain, 257)
    truth = np.asarray(exact(check), dtype=float)
    if np.max(abs(fast(check)-truth)) > 1e-12*np.max(abs(truth)):
        raise ChiralScaleError('combined Gaussian-process central evaluator disagrees with the exact mixture')
    return fast


@dataclass(frozen=True)
class FlowConvention:
    flow: str = 'symanzik'
    operator: str = 's'
    step_size: float = .025
    tree_normalized: bool = True
    local_w0_tree_normalized: bool = True
    normalization: str = 'u=(16*pi^2/3)*t^2<E>'

    def __post_init__(self):
        if self.flow not in ('wilson','symanzik') or self.operator not in ('c','p','s'):
            raise ChiralScaleError('unsupported physical measurement channel')
        if not np.isfinite(self.step_size) or self.step_size<=0:
            raise ChiralScaleError('flow step must be positive')
        if not self.tree_normalized or not self.local_w0_tree_normalized:
            raise ChiralScaleError('this calculation requires tree normalization for coupling and local w0/a')
        if self.normalization!='u=(16*pi^2/3)*t^2<E>':
            raise ChiralScaleError('unsupported physical coupling normalization')

    @property
    def channel(self):
        return f'{self.flow}/{self.operator}/{self.step_size:g}'


@dataclass(frozen=True)
class PhysicalFlowData:
    """Jointly correlated physical inputs, already projected at common times.

    Coupling rows follow the explicit ensemble order; all values share their
    calibration and time correlations. No labels are parsed for physics.
    """
    ensembles: tuple[str, ...]
    times_fm2: tuple[float, ...]
    spacings_fm: tuple[object, ...]
    couplings: tuple[tuple[object, ...], ...]
    convention: FlowConvention
    provenance: tuple[str, ...]
    limitations: tuple[str, ...] = ()

    def __post_init__(self):
        for key in ('ensembles','times_fm2','spacings_fm','provenance','limitations'):
            object.__setattr__(self,key,tuple(getattr(self,key)))
        object.__setattr__(self,'couplings',tuple(tuple(row) for row in self.couplings))
        times=np.asarray(self.times_fm2)
        if times.ndim!=1 or len(times)<2 or not np.isfinite(times).all() or np.any(times<=0) or np.any(np.diff(times)<=0):
            raise ChiralScaleError('physical flow times must be positive, finite, and strictly ordered')
        n=len(self.ensembles)
        if n<2 or len(set(self.ensembles))!=n or len(self.spacings_fm)!=n or len(self.couplings)!=n or any(len(r)!=len(times) for r in self.couplings):
            raise ChiralScaleError('physical ensemble, spacing, and coupling shapes disagree')
        values=(*self.spacings_fm,*(x for r in self.couplings for x in r))
        if not np.isfinite(gv.mean(values)).all() or np.any(gv.mean(values)<=0) or not np.isfinite(gv.sdev(values)).all() or np.any(gv.sdev(values)<=0):
            raise ChiralScaleError('physical inputs require positive finite means and marginal uncertainties')
        if not isinstance(self.convention,FlowConvention) or not self.provenance:
            raise ChiralScaleError('physical data require convention and provenance')

    @classmethod
    def from_projection(cls, archive, metadata, *, factory, convention=FlowConvention()):
        """Read the non-executable joint physical NPZ/JSON projection format.

        The factory is explicit so serialized physical inputs share a GVar
        source store with the massless curve. Their statistical independence
        from that curve is a declared property of this adapter.
        """
        archive,metadata=Path(archive),Path(metadata)
        meta=json.loads(metadata.read_text())
        scale=meta.get('spacing_convention',{})
        # Production: tree-normalized Symanzik-flow local w0/a of the Symanzik observable.
        # The clover observable (A. Bazavov's w0 default) is accepted as a declared
        # scale-setting discretization scenario; the continuum w0 is the same.
        if (scale.get('flow'),scale.get('tree_level_correction'))!=('symanzik',True) or scale.get('observable') not in ('s','c'):
            raise ChiralScaleError('projection does not declare tree-normalized Symanzik-flow local w0 (observable s or c)')
        if not meta.get('tree_level_normalization'):
            raise ChiralScaleError('projection has no coupling tree-normalization evidence')
        with np.load(archive,allow_pickle=False) as d:
            labels=list(d['labels']);mean=d['mean'];cov=d['covariance']
        if len(set(labels))!=len(labels) or mean.shape!=(len(labels),) or cov.shape!=(len(labels),len(labels)):
            raise ChiralScaleError('invalid joint physical archive shapes or labels')
        if not np.isfinite(mean).all() or not np.isfinite(cov).all() or not np.allclose(cov,cov.T,rtol=1e-13,atol=0):
            raise ChiralScaleError('physical archive has nonfinite or asymmetric covariance')
        names=tuple(r['ensemble'] for r in meta['ensembles']);times=tuple(meta['times_fm2'])
        indices=[labels.index(n+'/a_fm') for n in names]
        indices += [labels.index(n+f'/{convention.channel}/u/{t:g}') for n in names for t in times]
        v=factory(mean[indices],cov[np.ix_(indices,indices)])
        n=len(names);rows=tuple(tuple(r) for r in v[n:].reshape(n,len(times)))
        provenance=(f'physical-npz-sha256:{hashlib.sha256(archive.read_bytes()).hexdigest()}',
                    f'physical-json-sha256:{hashlib.sha256(metadata.read_bytes()).hexdigest()}')
        limitations=(meta.get('unknown_calibration_history_covariance','calibration/history covariance unspecified'),
                     'Physical finite-volume and sea-tuning budgets remain external inputs.')
        return cls(names,times,tuple(v[:n]),rows,convention,provenance,limitations)


@dataclass(frozen=True)
class MassInputs:
    charm_msbar_3gev: object
    charm_over_strange: object
    provenance: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self,'provenance',tuple(self.provenance))
        if not np.isfinite(gv.mean(self.values)).all() or np.any(gv.mean(self.values)<=0) or not self.provenance:
            raise ChiralScaleError('mass inputs require positive finite means and provenance')

    @property
    def values(self):
        return (self.charm_msbar_3gev,self.charm_over_strange)

    @classmethod
    def reference(cls,factory):
        values=factory([MC,RATIO],[.0056,.025])
        return cls(*values,('arXiv:1802.04248; mc(3 GeV), mc/ms; zero covariance assumed',))


@dataclass(frozen=True)
class EnergyCoefficients:
    """Bounded interpolation of the Harlander–Mason massive-energy coefficients."""
    _table: object = field(repr=False,compare=False)
    degree: int = 5

    @classmethod
    @lru_cache(maxsize=1)
    def bundled(cls):
        """Load Harlander and Mason's arXiv:2512.19613v1 ancillary table."""
        resource = resources.files('betafn._analysis_engine.theory').joinpath(
            'harlander_mason', 'massive_flow_coefficients.py')
        with resources.as_file(resource) as path:
            return cls.from_file(path, expected_sha256=HARLANDER_MASON_SHA256)

    @classmethod
    def from_file(cls,path,*,degree=5,expected_sha256=None):
        if degree not in (3,5,7):raise ChiralScaleError('coefficient spline degree must be 3, 5, or 7')
        table=Coefficients(path)
        if expected_sha256 is not None and table.sha256!=expected_sha256:
            raise ChiralScaleError('author coefficient digest mismatch')
        table.interpolants={name:interpolate.make_interp_spline(np.log(table.grid),v,k=degree)
                            for name,v in table.arrays.items() if name!='m2tE'}
        return cls(table,degree)

    @property
    def sha256(self):return self._table.sha256

    @property
    def provenance(self):
        digest = (f'energy-coefficients-sha256:{self.sha256}',)
        return digest + (HARLANDER_MASON_SOURCE,) if self.sha256 == HARLANDER_MASON_SHA256 else digest

    @property
    def domain(self):return (float(self._table.grid[0]),float(self._table.grid[-1]))

    def e20_vector(self,z):
        z=np.asarray(z)
        if not np.isfinite(z).all() or np.any(z<self.domain[0]) or np.any(z>self.domain[1]):
            raise ChiralScaleError('charm m^2 t outside author coefficient support')
        x=np.log(z)
        return (self._table.interpolants['e200RSOS'](x)+3*self._table.interpolants['e201RSOS'](x)
                +9*(-20/81+2*np.pi**2/27))

    @cached_property
    def _small_mass_form(self):
        """Coefficients c of e20(z)-C20 = z(c0+c1 ln z+c2 ln^2 z) below the table.

        Value and slope match the author spline at the lowest node exactly (no
        kink for the optimizer); the remaining freedom is a least-squares fit to
        the first six nodes. Used only for z below the support (u, d quarks,
        z ~ 1e-6..1e-5), where |e20-C20| <~ 3e-3 and the different admissible
        small-z forms differ by about that much: below 1e-5 of the coupling.
        """
        from ..theory.flow_constants import C20
        grid=np.asarray(self._table.grid[:6],float)
        values=self.e20_vector(grid)-C20
        z1=grid[0];x1=np.log(z1)
        slope=sum(float(self._table.interpolants[name].derivative()(x1))*weight
                  for name,weight in (('e200RSOS',1.),('e201RSOS',3.)))/z1
        basis=lambda z:np.stack([z,z*np.log(z),z*np.log(z)**2],axis=-1)
        dbasis=np.array([1.,np.log(z1)+1.,np.log(z1)**2+2*np.log(z1)])
        constraints=np.vstack([basis(np.array([z1]))[0],dbasis]);target=np.array([values[0],slope])
        particular=np.linalg.lstsq(constraints,target,rcond=None)[0]
        null=np.linalg.svd(constraints)[2][-1]
        design=basis(grid)
        step=float(np.linalg.lstsq((design@null)[:,None],values-design@particular,rcond=None)[0][0])
        coefficients=particular+step*null
        if not np.allclose(constraints@coefficients,target,rtol=1e-10,atol=1e-12):
            raise ChiralScaleError('small-mass e20 continuation failed to match the table')
        return coefficients

    def e20_extended(self,z):
        """e20 for 0 < z <= support maximum: the author table on its support and
        the matched small-mass continuation below it (light flavours only)."""
        from ..theory.flow_constants import C20
        z=np.asarray(z,float)
        if not np.isfinite(z).all() or np.any(z<=0) or np.any(z>self.domain[1]):
            raise ChiralScaleError('quark m^2 t outside author coefficient support')
        low=z<self.domain[0]
        result=np.empty(z.shape)
        if np.any(~low):result[~low]=self.e20_vector(z[~low])
        if np.any(low):
            zl=z[low]
            result[low]=C20+np.stack([zl,zl*np.log(zl),zl*np.log(zl)**2],axis=-1)@self._small_mass_form
        return result


@dataclass(frozen=True)
class ChiralScalePlan:
    low_fm2: float = .008
    high_fm2: float = .020
    spacings: int = 4
    cutoff: str = 'free2log2'
    cutoff_degree: int = 3
    power_family: str = 'D4D6'
    wilson_order: int = 0
    mass_order: int = 2
    xi: float = 2.
    anchor_coupling: float = 4.
    metric: FitMetric = FitMetric.FULL
    allow_exploratory: bool = False
    quality_trials: int = 8192
    allow_asymptotic_operators: bool = False

    def __post_init__(self):
        try:object.__setattr__(self,'metric',FitMetric(self.metric))
        except ValueError as error:raise ChiralScaleError('unknown fit metric') from error
        if not np.isfinite([self.low_fm2,self.high_fm2,self.xi,self.anchor_coupling]).all() or not 0<self.low_fm2<self.high_fm2 or self.xi<=0 or self.anchor_coupling<=0:
            raise ChiralScaleError('invalid fit window or finite matching scales')
        if self.cutoff not in ('free','log0','log1','log2','free2log0','free2log1','free2log2'):
            raise ChiralScaleError('unsupported cutoff time dependence')
        if self.cutoff_degree not in (1,2,3) or (self.cutoff.startswith('free2') and self.cutoff_degree!=3):
            raise ChiralScaleError('cutoff degree and time dependence disagree')
        if self.power_family not in ('D4','D4D6','D4D6D8','D4logD6',*MATCHED_FAMILIES) or self.wilson_order not in (0,1,2) or self.mass_order not in (1,2):
            raise ChiralScaleError('unsupported SFTX correction family or order')
        if self.power_family in MATCHED_FAMILIES:
            if self.wilson_order not in (1,2):
                raise ChiralScaleError('mixed dimension-four matching requires wilson_order=1 or 2')
            if not self.allow_asymptotic_operators:
                raise ChiralScaleError('leading small-flow-time operator matching requires allow_asymptotic_operators=True; finite-mass operator terms remain omitted')
        if not isinstance(self.spacings,int) or isinstance(self.spacings,bool) or self.spacings<2 or not isinstance(self.quality_trials,int) or self.quality_trials<128:
            raise ChiralScaleError('invalid spacing count or quality Monte Carlo size')

    def _trajectory(self, beta, masses, coefficients):
        if self.mass_order == 2 and coefficients is None:
            coefficients = EnergyCoefficients.bundled()
        return Trajectory(beta, coefficients, xi=self.xi, anchor=self.anchor_coupling,
                          order=self.mass_order, mc=float(gv.mean(masses.charm_msbar_3gev)),
                          ratio=float(gv.mean(masses.charm_over_strange)))


@dataclass(frozen=True)
class FitDiagnostics:
    converged: bool
    at_boundary: bool
    loss: float
    quality: float
    quality_mc_error: float
    expected_loss: float
    residual_dof: int
    hessian_condition: float
    minimum_t_over_a2: float
    maximum_spacing_pull: float


@dataclass(frozen=True)
class ChiralScaleResult:
    t0_fm2: object
    parameters: tuple[object, ...]
    plan: ChiralScalePlan
    diagnostics: FitDiagnostics
    beta_validation: BetaFunctionValidation
    provenance: tuple[str, ...]
    limitations: tuple[str, ...]
    _record_json: str = field(repr=False,compare=False)

    @cached_property
    def _display_moments(self):
        from ..core.uncertainty import standard_deviations
        center=float(gv.mean(self.t0_fm2))
        sd=float(standard_deviations([[self.t0_fm2]])[0][0])
        radius=float(np.sqrt(8*center))
        return center,sd,radius,4/radius*sd

    @property
    def sqrt_t0_fm(self):return gv.sqrt(self.t0_fm2)

    @property
    def smearing_radius_fm(self):
        """The calibrated radius sqrt(8*t0), retaining input correlations."""
        return gv.sqrt(8*self.t0_fm2)

    @property
    def smearing_radius_definition(self):return 'sqrt(8*t0)'

    def smearing_radius_at_w0_fm(self, scales):
        """Calibrate sqrt(8)*w0 with a correlated continuum reference ratio."""
        from ..stages.continuum_scales import ContinuumReferenceScaleResult
        if not isinstance(scales,ContinuumReferenceScaleResult) or not np.isclose(scales.t0_coupling,U0,rtol=2e-14,atol=0):
            raise ChiralScaleError('w0 ratio must use the same standard t0 definition')
        return self.smearing_radius_fm*scales.w0_over_sqrt_t0

    def to_record(self):
        """Return a detached versioned record; mutating it cannot alter this result."""
        result=json.loads(self._record_json)
        # Evaluate the immutable live marginal once, including after an
        # explicit dataclasses.replace; never trust stale detached metadata.
        center,sd,radius,radius_sd=self._display_moments
        radius_variance=radius_sd**2
        result['t0_fm2']=dict(mean=[center],sdev=[sd],covariance=[[sd**2]])
        result['smearing_radius_fm']=dict(mean=[float(radius)],
            sdev=[float(np.sqrt(radius_variance))],covariance=[[float(radius_variance)]])
        result['smearing_radius_definition']=self.smearing_radius_definition
        return result

    def report(self):
        center,sd,_,_=self._display_moments
        display=gv.gvar_factory()(center,sd)
        return (f'Conditional all-four-massless t0 = {display} fm^2\n'
                f'Metric: {self.plan.metric.value}; Q={self.diagnostics.quality:.4g}; '
                f'converged={self.diagnostics.converged}; boundary={self.diagnostics.at_boundary}\n'
                'Original physical, beta and mass covariance propagated; weights fixed.\n'
                'Finite-order SFTX and cutoff assumptions remain conditional; no total error budget.')


class _DataView:
    def __init__(self,physical,beta,masses):
        self.physical=physical;self.beta=beta;self.masses=np.array(masses.values,dtype=object)

    def select(self,low,high,spacings,channel):
        d=self.physical
        if spacings>len(d.ensembles):raise ChiralScaleError('requested more physical spacings than supplied')
        if channel!=d.convention.channel:raise ChiralScaleError('requested physical channel disagrees with data')
        ix=np.flatnonzero((np.array(d.times_fm2)>=low)&(np.array(d.times_fm2)<=high))
        if len(ix)<2:raise ChiralScaleError('fit window has fewer than two physical flow times')
        a=np.array(d.spacings_fm[:spacings]);y=np.array(d.couplings,dtype=object)[:spacings,ix]
        return np.array(d.times_fm2)[ix],np.r_[a*a/TREF,y.ravel()]


@dataclass(frozen=True)
class ChiralScaleCalculation:
    plan: ChiralScalePlan = ChiralScalePlan()

    def run(self,physical: PhysicalFlowData,beta: MasslessBeta,*,masses: MassInputs,
            coefficients: EnergyCoefficients | None = None,weighting_covariance=None):
        """Fit once, with an explicit exploratory gate and optional common metric.

        A supplied weighting covariance is an explicit fixed metric for model
        comparison. It never replaces the measured source covariance.
        """
        plan=self.plan
        if beta.validation.status!='validated' and not plan.allow_exploratory:
            raise ChiralScaleError('exploratory beta input requires allow_exploratory=True')
        if weighting_covariance is not None and plan.metric is not FitMetric.FULL:
            raise ChiralScaleError('explicit common covariance requires the full metric')
        try:
            tr = plan._trajectory(beta, masses, coefficients)
            view=_DataView(physical,beta,masses)
            p=Problem(view,tr,low=plan.low_fm2,high=plan.high_fm2,spacings=plan.spacings,
                      degree=plan.cutoff_degree,cutoff=plan.cutoff,family=plan.power_family,
                      wilson=plan.wilson_order,channel=physical.convention.channel)
            fit=p.fit()
            whitening=None
            if plan.metric is FitMetric.FULL:
                covariance=gv.evalcov(p.source(fit['p'])) if weighting_covariance is None else weighting_covariance
                if np.shape(covariance)!=(len(p.mu),len(p.mu)):
                    raise ChiralScaleError('weighting covariance shape disagrees with selected data')
                whitening=freeze_full_metric(p,covariance)
                fit=p.fit(start=fit['p']);evidence=p.quantify(fit,trials=plan.quality_trials)
            else:evidence=p.quantify(fit,trials=plan.quality_trials)
            source=p.source(fit['p'])
            parameters=fit['p']+np.asarray(evidence['response'])@source
            t0=gv.exp(parameters[0])
        except (ValueError,linalg.LinAlgError) as error:
            if isinstance(error,ChiralScaleError):raise
            raise ChiralScaleError(str(error)) from error
        diagnostics=FitDiagnostics(evidence['success'],evidence['at_boundary'],evidence['loss'],evidence['Q'],
            evidence['Q_MC_error'],evidence['expected_loss'],evidence['residual_dof'],
            evidence['scaled_hessian_condition'],evidence['minimum_t_over_a2'],evidence['maximum_spacing_pull'])
        provenance=physical.provenance+beta.provenance+masses.provenance
        if tr.table is not None:
            provenance += tr.table.provenance
        if plan.power_family in MATCHED_FAMILIES:provenance+=(OPERATOR_SOURCE,)
        limitations=physical.limitations+beta.validation.limitations+(
            'All four masses tend to zero at fixed Nf=4 UV normalization.',
            'Massive NNLO: D2 for c and s from the author table, u and d from its matched small-mass continuation, plus mixed D11 pair terms.' if plan.mass_order==2 else 'Massive identity coefficient is truncated at NLO.',
            'Finite-order matching, power corrections and cutoff choices are not a completed systematic budget.',
            'Local source propagation holds the estimated covariance and fit weights fixed; nonlinear closure required.')
        if plan.power_family in MATCHED_FAMILIES:
            limitations+=(
                'Dimension-four mixing is leading small-flow-time matching; finite charm-mass operator coefficients and higher-dimensional mixing are not supplied.',
                'Power amplitudes describe vacuum-subtracted condensate differences in a common prescription; no separate perturbative m^4 term is added.',)
        if not diagnostics.converged:limitations+=('Solver did not converge; retain candidate and do not assign model probabilities.',)
        if diagnostics.at_boundary:limitations+=('Fit is at a declared domain boundary; local Gaussian uncertainty is not adequate.',)
        payload=dict(schema_version=1,status='conditional',target='all-four-massless SU(3), fixed Nf=4 UV normalization',
            t0_fm2=record([t0]),plan=asdict(plan),diagnostics=asdict(diagnostics),
            beta_validation=asdict(beta.validation),provenance=provenance,limitations=limitations,
            physical_convention=asdict(physical.convention),beta_domain=beta.domain,
            beta_convention=beta.convention,coefficient_degree=None if tr.table is None else tr.table.degree,
            fit=evidence,whitening_error=whitening,
            operator_matching=None if plan.power_family not in MATCHED_FAMILIES else dict(
                source=OPERATOR_SOURCE,order=plan.wilson_order,
                amplitude_basis=['invariant gluon difference','invariant quark scalar'],
                beta_convention='beta=d log(alpha_s/pi)/d log(mu^2)',
                gamma_convention='gamma=d log(m)/d log(mu^2)',
                invariant_basis='G=-(beta*O1+2*gamma*O2)/b0; Q=O2',
                identity_policy='full perturbative mass term already included; no duplicate m^4 identity term',
                charm_m2t_range=[min(evidence['charm_m2t']),max(evidence['charm_m2t'])],
                applicability='leading small-flow-time operator expansion explicitly allowed; not exact finite-mass matching'),
            metric_policy='explicit common covariance' if weighting_covariance is not None else 'source covariance frozen at diagonal pilot' if plan.metric is FitMetric.FULL else 'diagonal working weights, original full source covariance')
        return ChiralScaleResult(t0,tuple(parameters),plan,diagnostics,beta.validation,provenance,limitations,
                                 json.dumps(payload,sort_keys=True,allow_nan=False))
