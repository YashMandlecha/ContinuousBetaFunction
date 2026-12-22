"""Conditional BAIC averaging on a declared common Gaussian likelihood.

Neil--Sitison, Phys. Rev. D 109, 014510, Eqs. (7), (65), (97).
This facility is not PPIC, exact evidence, or a BAIC interpretation of a
Bruno--Sommer diagonal loss. Estimated likelihood covariance is held fixed.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property
import json
import hashlib
import numpy as np
import gvar as gv
from ..execution import validate_workers
from ..execution.progress import Progress, validate_verbosity

from ..fitting.model_average import (IndependentFluctuations, InformationCriterion,
                                    ModelWeightEvidence, model_weights)
from .api import (ChiralScaleCalculation, ChiralScalePlan, ChiralScaleResult,
                  ChiralScaleError, FitMetric, _DataView, PhysicalFlowData,
                  MasslessBeta, MassInputs, EnergyCoefficients)
from ._joint import Problem
from ._numerics import record


@dataclass(frozen=True)
class CandidateFailure:
    index: int
    plan: ChiralScalePlan
    reason: str


class ModelAverageError(ChiralScaleError):
    def __init__(self,members,failures):
        self.members=tuple(members);self.failures=tuple(failures)
        super().__init__('Unresolved or boundary candidates prevent BAIC weights; inspect failures. No candidate was assigned zero probability.')


@dataclass(frozen=True)
class CandidateExclusion:
    """A converged candidate left out of the weights by a declared adequacy rule."""
    index: int
    plan: ChiralScalePlan
    residual_dof: int
    reason: str


@dataclass(frozen=True)
class ChiralScaleAverageResult:
    t0_fm2: object
    members: tuple[ChiralScaleResult, ...]
    weights: tuple[float, ...]
    prior_probabilities: tuple[float, ...]
    weight_evidence: tuple[ModelWeightEvidence, ...]
    common_covariance_sha256: str
    within_model_sd_fm2: float
    between_model_sd_fm2: float
    excluded: tuple[CandidateExclusion, ...] = ()
    # How the common weighting metric was built (ChiralScaleModelAverage.weighting).
    weighting: str = ''

    @cached_property
    def _display_moments(self):
        from ..core.uncertainty import standard_deviations
        mean=float(gv.mean(self.t0_fm2))
        sd=float(standard_deviations([[self.t0_fm2]])[0][0])
        radius=np.sqrt(8*mean)
        return mean,sd,float(radius),float(4/radius*sd)

    @property
    def sqrt_t0_fm(self):return gv.sqrt(self.t0_fm2)

    @property
    def smearing_radius_fm(self):
        """The calibrated radius sqrt(8*t0), retaining mixture ancestry."""
        return gv.sqrt(8*self.t0_fm2)

    @property
    def smearing_radius_definition(self):return 'sqrt(8*t0)'

    def smearing_radius_at_w0_fm(self, scales):
        """Calibrate sqrt(8)*w0 with the original correlated ratio."""
        return ChiralScaleResult.smearing_radius_at_w0_fm(self,scales)

    def report(self):
        mean,sd,_,_=self._display_moments
        display=gv.gvar_factory()(mean,sd)
        return (f'Conditional BAIC average t0 = {display} fm^2\n'
                f'{len(self.members)} candidates; within-model SD={self.within_model_sd_fm2:.6g}; '
                f'between-model SD={self.between_model_sd_fm2:.6g} fm^2\n'
                + (f'{len(self.excluded)} candidates excluded by a declared adequacy rule: '
                   + '; '.join(f'#{x.index} ({x.reason})' for x in self.excluded) + '\n' if self.excluded else '')
                + (f'Weighting metric: {self.weighting}\n' if self.weighting else '')
                + 'Weights and common estimated covariance fixed for propagation; '
                'no calibrated average Q or total systematic uncertainty.')

    @cached_property
    def _display_record_json(self):
        mean,sd,radius,radius_sd=self._display_moments
        def marginal(center,error):
            return dict(mean=[center],sdev=[error],covariance=[[error**2]])
        result=dict(schema_version=1,status='conditional BAIC mixture',t0_fm2=marginal(mean,sd),
            smearing_radius_fm=marginal(radius,radius_sd),
            smearing_radius_definition=self.smearing_radius_definition,
            weights=list(self.weights),prior_probabilities=list(self.prior_probabilities),
            scores=[dict(criterion=x.criterion.value,score=x.score,detail=x.detail) for x in self.weight_evidence],
            common_covariance_sha256=self.common_covariance_sha256,weighting=self.weighting,
            within_model_sd_fm2=self.within_model_sd_fm2,between_model_sd_fm2=self.between_model_sd_fm2,
            members=[x.to_record() for x in self.members],
            excluded=[dict(index=x.index,residual_dof=x.residual_dof,reason=x.reason,low_fm2=x.plan.low_fm2,
                           cutoff=x.plan.cutoff,power_family=x.plan.power_family) for x in self.excluded],
            limitation='Information-criterion approximation, not exact Bayesian evidence or PPIC; nonlinear reweighting and omitted theory errors remain separate.')
        return json.dumps(result,allow_nan=False)

    def to_record(self):
        """Detached display snapshot; never replace the live scientific GVars."""
        return json.loads(self._display_record_json)


def _mixture(values,weights):
    """ADR 0001 mixture moments with weighted covariance to every ancestor."""
    weights=np.asarray(weights);values=np.asarray(values,dtype=object)
    average=sum(weights*values);estimator=average;mean=float(gv.mean(average))
    noise=IndependentFluctuations(tuple(values))
    if sum(weights>0)>1:
        for i,(value,w) in enumerate(zip(values,weights)):
            if w==0:continue
            average+=np.sqrt(w)*noise.copy(np.asarray(value-estimator),world=i).item()
            average+=np.sqrt(w)*(float(gv.mean(value))-mean)*noise.spread(i)
    within=float(weights@(gv.sdev(values)**2))
    between=float(weights@((gv.mean(values)-mean)**2))
    return average,np.sqrt(within),np.sqrt(between)


def _symmetric_source_covariance(covariance):
    """Remove only roundoff asymmetry from a GVar-generated covariance.

    The source covariance is mathematically symmetric, but accumulating many
    shared GVar derivatives may round the two triangles differently. Scale the
    discrepancy by marginal standard deviations so nearly zero covariances do
    not fail a relative elementwise comparison. Material asymmetry still fails.
    """
    C=np.asarray(covariance,dtype=float)
    if C.ndim!=2 or C.shape[0]!=C.shape[1] or not np.isfinite(C).all():
        raise ChiralScaleError('pilot source covariance must be a finite square matrix')
    diagonal=np.diag(C)
    if np.any(diagonal<=0):
        raise ChiralScaleError('pilot source covariance has nonpositive marginal variance')
    scale=np.sqrt(np.outer(diagonal,diagonal))
    discrepancy=float(np.max(np.abs(C-C.T)/scale))
    if discrepancy>1e-12:
        raise ChiralScaleError(
            f'pilot source covariance has material asymmetry: '
            f'maximum normalized difference={discrepancy:.3g} (limit 1e-12)')
    return (C+C.T)/2


@dataclass(frozen=True)
class ChiralScaleModelAverage:
    plans: tuple[ChiralScalePlan, ...]
    prior_probabilities: tuple[float, ...]
    reference_plan: ChiralScalePlan
    # Declared adequacy rule: candidates with fewer residual degrees of freedom
    # are recorded as excluded and carry no weight. A near-saturated fit on a
    # short flow-time window can win BAIC while its extra power terms absorb
    # t0 (docs/research/chiral-scale-bimodality-2026-10-27.md). 0 disables it.
    minimum_residual_dof: int = 0
    # Declared physical-only weighting metric W(λ) = (1-λ)C + λ diag(C), with C the
    # covariance of the reference physical data alone (shared w0 mode and local
    # statistics). Beta, anchor and mass uncertainties stay out of the weight and are
    # propagated through the response of each fit, as before. The metric does not
    # depend on the continuum, so no pilot fit is needed. None keeps the reference
    # pilot's source covariance (beta included). λ=1 is the diagonal Bruno--Sommer
    # weight; λ=0 the full physical covariance (condition ~1e14).
    # docs/research/chiral-t0-bruno-sommer-tests-2026-10-29.md
    physical_weight_shrinkage: float | None = None

    def __post_init__(self):
        object.__setattr__(self,'plans',tuple(self.plans))
        if isinstance(self.minimum_residual_dof,bool) or not isinstance(self.minimum_residual_dof,int) or self.minimum_residual_dof<0:
            raise ChiralScaleError('minimum_residual_dof must be a non-negative integer')
        if self.physical_weight_shrinkage is not None:
            lam=self.physical_weight_shrinkage
            if isinstance(lam,bool) or not isinstance(lam,(int,float)) or not 0<=lam<=1:
                raise ChiralScaleError('physical_weight_shrinkage must be a number in [0, 1] or None')
            object.__setattr__(self,'physical_weight_shrinkage',float(lam))
        priors=np.asarray(self.prior_probabilities,dtype=float)
        if not len(self.plans) or priors.shape!=(len(self.plans),) or not np.isfinite(priors).all() or np.any(priors<=0):
            raise ChiralScaleError('declare one positive prior probability per candidate')
        object.__setattr__(self,'prior_probabilities',tuple(priors/priors.sum()))
        ref=self.reference_plan
        for p in (*self.plans,ref):
            if not isinstance(p,ChiralScalePlan) or p.metric is not FitMetric.FULL:
                raise ChiralScaleError('BAIC requires full Gaussian likelihood fits; diagonal working losses are not likelihood chi-square')
            if (p.xi,p.anchor_coupling,p.mass_order,p.spacings)!=(ref.xi,ref.anchor_coupling,ref.mass_order,ref.spacings):
                raise ChiralScaleError('renormalization scale, anchor, mass order and spacing selection must be common; compare them as separate sensitivities')
            if p.low_fm2<ref.low_fm2 or p.high_fm2>ref.high_fm2:
                raise ChiralScaleError('reference likelihood must contain every candidate window')

    def _reference_problem(self, physical, beta, masses, coefficients):
        ref=self.reference_plan
        if beta.validation.status!='validated' and (not ref.allow_exploratory or any(not p.allow_exploratory for p in self.plans)):
            raise ChiralScaleError('all plans must explicitly allow exploratory beta input')
        tr = ref._trajectory(beta, masses, coefficients)
        view=_DataView(physical,beta,masses)
        return Problem(view,tr,low=ref.low_fm2,high=ref.high_fm2,spacings=ref.spacings,
                       degree=ref.cutoff_degree,cutoff=ref.cutoff,family=ref.power_family,
                       wilson=ref.wilson_order,channel=physical.convention.channel)

    def _pilot(self, p):
        fit=p.fit()
        if not fit['success'] or fit['at_boundary']:
            raise ModelAverageError((),(CandidateFailure(-1,self.reference_plan,'reference covariance pilot unresolved or at boundary'),))
        return _symmetric_source_covariance(gv.evalcov(p.source(fit['p'])))

    @property
    def weighting(self) -> str:
        if self.physical_weight_shrinkage is None:
            return 'reference pilot source covariance (physical, beta, anchor and masses)'
        return f'physical-only shrinkage W(lambda) = (1-lambda) C + lambda diag(C), lambda = {self.physical_weight_shrinkage:g}'

    def _physical_weight(self, p):
        C=np.asarray(p.physical_cov,dtype=float);C=(C+C.T)/2
        lam=self.physical_weight_shrinkage
        return (1-lam)*C+lam*np.diag(np.diag(C))

    def weighting_metric(self, physical: PhysicalFlowData, beta: MasslessBeta, *, masses: MassInputs,
                         coefficients: EnergyCoefficients | None = None) -> np.ndarray:
        """The declared common weighting metric over the reference data.

        With physical_weight_shrinkage set, the shrunk physical covariance of the
        reference data; otherwise pilot_covariance(). Either way it is built from the
        inputs passed here, never stored.
        """
        p=self._reference_problem(physical,beta,masses,coefficients)
        return self._pilot(p) if self.physical_weight_shrinkage is None else self._physical_weight(p)

    def pilot_covariance(self, physical: PhysicalFlowData, beta: MasslessBeta, *, masses: MassInputs,
                         coefficients: EnergyCoefficients | None = None) -> np.ndarray:
        """The common weighting metric from the reference pilot fit with THIS beta curve.

        It holds the source covariance of the reference data, including the current
        continuum's uncertainty. Build it from the live continuum on every run: a metric
        frozen from an earlier continuum mis-scores candidates when the continuum changes
        (docs/research/compactified-cutoff-and-t0-robustness-2026-10-28.md).
        """
        return self._pilot(self._reference_problem(physical,beta,masses,coefficients))

    def run(
        self, physical: PhysicalFlowData, beta: MasslessBeta, *, masses: MassInputs,
        coefficients: EnergyCoefficients | None = None,
        weighting_covariance: np.ndarray | tuple[tuple[float, ...], ...] | None = None,
        verbosity: int = 0, workers: int = 1,
    ) -> ChiralScaleAverageResult:
        """Average with one full Gaussian metric over the reference data.

        An explicit covariance allows separately reported theory scenarios to
        use the same likelihood metric. It never replaces source uncertainty.
        workers>1 fits candidates in separate processes; see _parallel.py for
        how their GVar outputs are reattached to the live inputs.
        """
        validate_verbosity(verbosity)
        validate_workers(workers)
        if workers>1 and beta.curve is None:
            raise ChiralScaleError('parallel candidates require a beta curve built from continuum functions')
        progress = Progress(verbosity, 'Chiral scale', len(self.plans), unit='candidates')
        covariance,weighting,digest,kept_indices,metrics=self._prepare(
            physical,beta,masses,coefficients,weighting_covariance)
        if workers==1:
            def serial():
                for plan,metric in zip(self.plans,metrics):
                    try:
                        yield ChiralScaleCalculation(plan).run(physical,beta,masses=masses,coefficients=coefficients,
                                                               weighting_covariance=metric)
                    except ChiralScaleError as error:
                        yield error
            outcomes=serial()
        else:
            from ._parallel import run_candidates
            progress.message(f'{workers} workers')
            outcomes=run_candidates(self.plans,metrics,physical,beta,masses,coefficients,
                                    workers=workers,on_wait=progress.waiting)
        return self._assemble(outcomes,covariance,weighting,digest,kept_indices,progress)

    def _prepare(self, physical, beta, masses, coefficients, weighting_covariance):
        """Common metric, its digest and each candidate's kept rows and metric block."""
        p=self._reference_problem(physical,beta,masses,coefficients)
        if weighting_covariance is None:
            covariance=self._pilot(p) if self.physical_weight_shrinkage is None else self._physical_weight(p)
            weighting=self.weighting
        else:
            weighting='explicit common covariance'
            covariance=np.asarray(weighting_covariance,dtype=float)
            if covariance.shape!=(len(p.mu),len(p.mu)):
                raise ChiralScaleError('common weighting covariance must cover the reference data')
            # Validate the complete reference matrix, including observations
            # that a candidate may cut. No submatrix can hide an invalid mode.
            from ._numerics import covariance_factor
            try:covariance_factor(covariance)
            except ValueError as error:raise ChiralScaleError(str(error)) from error
        digest=hashlib.sha256(np.asarray(covariance,dtype='<f8').tobytes()).hexdigest()
        kept_indices=[]
        for plan in self.plans:
            kept=np.flatnonzero((p.ts>=plan.low_fm2)&(p.ts<=plan.high_fm2))
            kept_indices.append(np.r_[np.arange(p.n),np.concatenate([p.n+e*p.nt+kept for e in range(p.n)])])
        metrics=tuple(covariance[np.ix_(ix,ix)] for ix in kept_indices)
        return covariance,weighting,digest,kept_indices,metrics

    def _assemble(self, outcomes, covariance, weighting, digest, kept_indices, progress):
        """BAIC average from the candidates' results or typed failures, in plan order."""
        members=[];failures=[];evidence=[]
        for j,(plan,ix,member) in enumerate(zip(self.plans,kept_indices,outcomes)):
            try:
                if isinstance(member,ChiralScaleError):raise member
                members.append(member)
                if not member.diagnostics.converged or member.diagnostics.at_boundary:
                    failures.append(CandidateFailure(j,plan,'fit unresolved or at a domain boundary'))
                score=member.diagnostics.loss+2*len(member.parameters)+2*(len(covariance)-len(ix))
                evidence.append(ModelWeightEvidence(InformationCriterion.BAIC,float(score),
                    'common fixed Gaussian covariance; saturated removed observations; Neil--Sitison Eqs. 65, 97'))
            except ChiralScaleError as error:failures.append(CandidateFailure(j,plan,str(error)))
            progress.advance(rejected=bool(failures and failures[-1].index == j))
        if failures:raise ModelAverageError(members,failures)
        keep=[j for j,m in enumerate(members) if m.diagnostics.residual_dof>=self.minimum_residual_dof]
        excluded=tuple(CandidateExclusion(j,members[j].plan,members[j].diagnostics.residual_dof,
                                          f'residual dof {members[j].diagnostics.residual_dof} < {self.minimum_residual_dof}')
                       for j in range(len(members)) if j not in keep)
        if not keep:
            raise ChiralScaleError('no candidate meets the declared minimum residual dof')
        priors=np.asarray(self.prior_probabilities)[keep]
        members=[members[j] for j in keep];evidence=[evidence[j] for j in keep]
        weights=model_weights(evidence,tuple(priors/priors.sum()))
        average,within,between=_mixture([m.t0_fm2 for m in members],weights)
        return ChiralScaleAverageResult(average,tuple(members),weights,tuple(priors/priors.sum()),tuple(evidence),digest,
                                        float(within),float(between),excluded,weighting)


def run_pooled(jobs, physical: PhysicalFlowData, beta: MasslessBeta, masses: MassInputs,
               coefficients: EnergyCoefficients | None = None, *, workers: int,
               verbosity: int = 0) -> list[ChiralScaleAverageResult]:
    """Fit the candidates of several model averages in ONE process pool.

    jobs is a sequence of (model, weighting_covariance or None, label). Scheduling
    only: each candidate is the identical task model.run(..., workers=workers)
    would send (same reduced basis, plan and metric block), and each average is
    assembled exactly as run() assembles it. Sharing the pool lets the next
    scenario's candidates fill workers that would otherwise idle at the end of
    each scenario. Results are returned in job order.
    """
    from itertools import islice
    from ._parallel import run_candidates
    validate_verbosity(verbosity)
    validate_workers(workers)
    if workers<2:
        raise ChiralScaleError('a pooled run needs at least two workers; use run() serially')
    if beta.curve is None:
        raise ChiralScaleError('parallel candidates require a beta curve built from continuum functions')
    jobs=tuple(jobs)
    prepared=[model._prepare(physical,beta,masses,coefficients,weighting)
              for model,weighting,_ in jobs]
    plans=tuple(plan for model,_,_ in jobs for plan in model.plans)
    metrics=tuple(metric for prep in prepared for metric in prep[4])
    announce=Progress(verbosity,'Chiral scale')
    announce.message(f'{len(plans)} candidates of {len(jobs)} scenarios in one pool of {workers} workers')
    state={'progress':announce}
    outcomes=run_candidates(plans,metrics,physical,beta,masses,coefficients,workers=workers,
                            on_wait=lambda:state['progress'].waiting())
    results=[]
    try:
        for (model,_,label),(covariance,weighting,digest,kept_indices,_) in zip(jobs,prepared):
            announce.message(label)
            state['progress']=progress=Progress(verbosity,'Chiral scale',len(model.plans),unit='candidates')
            results.append(model._assemble(islice(outcomes,len(model.plans)),covariance,weighting,
                                           digest,kept_indices,progress))
    finally:
        outcomes.close()
    return results
