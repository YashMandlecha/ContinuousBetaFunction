from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from betafn._analysis_engine.core.errors import ConfigurationError
from .plotting import Plot, PlotEncodings, PlotStyle
from .setup import ProcessingConfiguration
from .stages.process import ProcessingResult, process_dataset
from .stages.chiral import ChiralError, ChiralExtrapolation, ChiralResult
from .stages.iv import InfiniteVolumeError, InfiniteVolumeExtrapolation, InfiniteVolumeResult
from .theory import PerturbativeBetaFunction
from .theory.systems import LatticeGaugeTheory, Theory, TheoryError
from .stages.interpolation import IntermediateInterpolation, InterpolationError, InterpolationResult
from .stages.continuum import ContinuumExtrapolation, ContinuumResult, ContinuumError
from .stages.joint import JointInterpolationContinuum, JointResult
from .stages.windows import ScalingWindowScan, ScalingWindowResult
from betafn._analysis_engine.data.beta_archive import BetaFunctionArchive, BetaFunctionValidation

if TYPE_CHECKING:
    from .stages.continuum_scales import ContinuumReferenceScales, ContinuumReferenceScaleResult, ContinuumScaleCurve
    from .lambda_parameter import LambdaParameter, LambdaResult, W0LambdaResult, ContinuumBetaFunctions
    from .stages.joint_average import JointAverageResult
    from matplotlib.figure import Figure
    from .plotting import FigureCollection, TimeRange, VectorFormat
    from .plotting.types import PlotFormat
    from .plotting.joint_continuum_animation import AnimationCollection


@dataclass(init=False)
class RunningCoupling:
    """Facade for analysis of running coupling.

    Construct it with the theory under analysis, e.g. ``RunningCoupling(LatticeGaugeTheory(nf=4))``
    or ``RunningCoupling(XYModel())``. The theory decides which stages apply and how data are read;
    an operation that is not defined for it raises ``TheoryError``. For lattice gauge theories the
    spellings ``RunningCoupling(4)`` and ``RunningCoupling(nf=4, nc=3, gauge_action="s")`` remain.
    """
    theory: Theory
    _processing_result: ProcessingResult | None = field(
        default = None,
        init = False,
        repr = False,
    )
    _plot_encodings: PlotEncodings = field(default_factory=PlotEncodings, init=False, repr=False)
    _chiral_result: ChiralResult | None = field(default=None, init=False, repr=False)
    _infinite_volume_result: InfiniteVolumeResult | None = field(default=None, init=False, repr=False)

    _interpolation_result: InterpolationResult | None = field(default=None, init=False, repr=False)

    _continuum_result: ContinuumResult | None = field(default=None, init=False, repr=False)
    _joint_result: JointResult | None = field(default=None, init=False, repr=False)
    _lambda_result: LambdaResult | None = field(default=None, init=False, repr=False)
    _scaling_window_result: ScalingWindowResult | None = field(default=None, init=False, repr=False)

    def __init__(self, theory: Theory | int | None = None, nc: int | None = None,
                 gauge_action: str | None = None, fermion_action: str | None = None, *,
                 nf: int | None = None) -> None:
        legacy = (nc, gauge_action, fermion_action, nf)
        if isinstance(theory, Theory):
            if any(value is not None for value in legacy):
                raise ConfigurationError("pass either a theory object or nf, nc, gauge_action, not both")
        else:
            if theory is not None and nf is not None:
                raise ConfigurationError("nf was given twice")
            flavours = nf if theory is None else theory
            if flavours is None:
                raise ConfigurationError("pass the theory under analysis, e.g. LatticeGaugeTheory(nf=4)")
            theory = LatticeGaugeTheory(
                nf=flavours, nc=3 if nc is None else nc,
                gauge_action="s" if gauge_action is None else gauge_action,
                fermion_action="HISQ" if fermion_action is None else fermion_action,
            )
        self.theory = theory
        self._processing_result = None
        self._plot_encodings = PlotEncodings()
        self._chiral_result = None
        self._infinite_volume_result = None
        self._interpolation_result = None
        self._continuum_result = None
        self._joint_result = None
        self._lambda_result = None
        self._scaling_window_result = None

    def _gauge_theory(self, parameter: str) -> LatticeGaugeTheory:
        if not isinstance(self.theory, LatticeGaugeTheory):
            raise TheoryError(f"{parameter} is a parameter of a lattice gauge theory; this analysis is of the {self.theory.label}")
        return self.theory

    @property
    def nf(self) -> int:
        return self._gauge_theory("nf").nf

    @property
    def nc(self) -> int:
        return self._gauge_theory("nc").nc

    @property
    def gauge_action(self) -> str:
        return self._gauge_theory("gauge_action").gauge_action

    @property
    def fermion_action(self) -> str:
        return self._gauge_theory("fermion_action").fermion_action

    @property
    def processing_result(self) -> ProcessingResult | None:
        return self._processing_result

    @property
    def chiral_result(self) -> ChiralResult | None:
        return self._chiral_result

    @property
    def infinite_volume_result(self) -> InfiniteVolumeResult | None:
        return self._infinite_volume_result

    @property
    def interpolation_result(self) -> InterpolationResult | None:
        return self._interpolation_result

    @property
    def continuum_result(self) -> ContinuumResult | None:
        return self._continuum_result

    @property
    def joint_result(self) -> JointResult | None:
        return self._joint_result

    @property
    def lambda_result(self) -> LambdaResult | None:
        """The latest blinded normalization; previously returned results stay valid."""
        return self._lambda_result

    @property
    def scaling_window_result(self) -> ScalingWindowResult | None:
        return self._scaling_window_result

    def scan_scaling_windows(self, configuration: ScalingWindowScan) -> ScalingWindowResult:
        """Assess separate-operator scaling windows without replacing existing fits."""
        self.theory.require("scaling-windows")
        self._scaling_window_result = None
        if not isinstance(configuration, ScalingWindowScan):
            raise ConfigurationError('pass a ScalingWindowScan configuration')
        if configuration.production:
            from .stages.production import resolve_production
            configuration = resolve_production(self.theory, configuration, source=self._infinite_volume_result)
        if self._infinite_volume_result is None:
            raise ContinuumError('complete infinite-volume extrapolation before scanning scaling windows')
        result = configuration.run(self._infinite_volume_result, theory=self.perturbative_beta_function)
        self._scaling_window_result = result
        return result

    @property
    def perturbative_beta_function(self) -> PerturbativeBetaFunction:
        """Analytic reference of this theory's flow.

        For a lattice gauge theory: the massless infinite-volume GF beta function for its nf and nc.
        Other theories return their own reference (see ``theory/``).
        """
        return self.theory.reference

    @property
    def plot_encodings(self) -> PlotEncodings:
        """Stable presentation identities, extended by each successful run."""
        if self._processing_result is not None:
            self._plot_encodings = self._plot_encodings.extended(self._processing_result)
        if self._chiral_result is not None:
            self._plot_encodings = self._plot_encodings.extended(self._chiral_result)
        if self._infinite_volume_result is not None:
            self._plot_encodings = self._plot_encodings.extended(self._infinite_volume_result)
        return self._plot_encodings

    def distributions(self, configuration):
        """Execute a DistributionAnalysis configuration on current averaging data.

        Returns an immutable snapshot without installing hidden mutable state.
        """
        from .stages.distributions import DistributionAnalysis
        if not isinstance(configuration, DistributionAnalysis):
            raise ConfigurationError('pass a DistributionAnalysis configuration')
        if configuration.production:
            from .stages.production import resolve_production
            configuration = resolve_production(self.theory, configuration, source=self._processing_result)
        return configuration.run(self._processing_result)

    def process(self, configuration: ProcessingConfiguration) -> ProcessingResult:
        self.theory.require("process")
        if not isinstance(configuration, ProcessingConfiguration):
            raise ConfigurationError("pass a ProcessingConfiguration")
        from .data.checkpoints import StageCheckpoint, CheckpointError
        from .stages.production import resolve_production
        configuration = resolve_production(self.theory, configuration)
        if configuration.load_checkpoint:
            result = StageCheckpoint.load(configuration.checkpoint_path, stage="processing")
            if not isinstance(result, ProcessingResult):
                raise CheckpointError("processing checkpoint result type is invalid")
            result = self._processing_for_theory(result)
            saved = result.configuration
            if saved is None or any(getattr(saved, key) != getattr(configuration, key)
                                    for key in ("dataset", "correction", "averaging")):
                raise CheckpointError("saved scientific configuration differs from requested configuration")
            if configuration.save_checkpoint:
                StageCheckpoint.save(configuration.checkpoint_path, result, stage="processing")
            self._restore_checkpoint_sources(result)
            self._plot_encodings = self._plot_encodings.extended(result)
            return result
        self._scaling_window_result = None
        self._continuum_result = None
        self._joint_result = None
        self._lambda_result = None
        self._interpolation_result = None
        self._infinite_volume_result = None
        self._chiral_result = None
        self._processing_result = None
        if isinstance(self.theory, LatticeGaugeTheory):
            result = process_dataset(
                configuration,
                theory=self.theory,
                nc=self.nc,
                nf=self.nf,
                fermion_action=self.fermion_action,
                gauge_action=self.gauge_action,
            )
        else:
            result = process_dataset(configuration, theory=self.theory)
        if configuration.save_checkpoint:
            StageCheckpoint.save(configuration.checkpoint_path, result, stage="processing")
        self._plot_encodings = self._plot_encodings.extended(result)
        self._processing_result = result
        return result

    def _processing_for_theory(self, result: ProcessingResult) -> ProcessingResult:
        from .data.checkpoints import CheckpointError
        saved = getattr(result, "theory", None)
        if saved == self.theory:
            return result
        if (isinstance(saved, Theory) and saved.phase is None and self.theory.phase is not None
                and replace(self.theory, phase=None) == saved):
            return replace(result, theory=self.theory, provenance=(*result.provenance,
                f"Shared processing data assigned phase {self.theory.phase!r}; ensemble selection is the analyst's responsibility."))
        raise CheckpointError("checkpoint theory differs from requested theory")

    def restore_checkpoint(self, path: str | Path, *, stage: str):
        """Restore a saved stage and its complete upstream correlation graph.

        The processing ancestor must record this facade's theory. Independent
        checkpoint loads create independent GVar graphs.
        """
        from .data.checkpoints import StageCheckpoint, CheckpointError
        kinds = {"processing": ProcessingResult, "chiral": ChiralResult,
                 "infinite-volume": InfiniteVolumeResult, "interpolation": InterpolationResult,
                 "continuum": ContinuumResult, "joint": JointResult}
        if stage not in kinds:
            raise CheckpointError(f"unsupported stage {stage!r}")
        result = StageCheckpoint.load(path, stage=stage)
        if not isinstance(result, kinds[stage]):
            raise CheckpointError("checkpoint result type does not match its stage")
        ancestor = result
        while ancestor is not None and not isinstance(ancestor, ProcessingResult):
            ancestor = getattr(ancestor, "source", None)
        if ancestor is None:
            raise CheckpointError("checkpoint has no processing ancestor")
        if stage == "processing":
            result = ancestor = self._processing_for_theory(ancestor)
        elif getattr(ancestor, "theory", None) != self.theory:
            raise CheckpointError("checkpoint has no matching processing theory")
        self._restore_checkpoint_sources(result)
        self._plot_encodings = self._plot_encodings.extended(ancestor)
        return result

    def save_checkpoint(self, path: str | Path, *, stage: str):
        """Save an already completed stage and its upstream graph."""
        from .data.checkpoints import StageCheckpoint, CheckpointError
        slots = {"processing": self._processing_result, "chiral": self._chiral_result,
                 "infinite-volume": self._infinite_volume_result, "interpolation": self._interpolation_result,
                 "continuum": self._continuum_result, "joint": self._joint_result}
        if stage not in slots or slots[stage] is None:
            raise CheckpointError(f"no completed stage {stage!r} to save")
        return StageCheckpoint.save(path, slots[stage], stage=stage)

    def _load_stage(self, configuration, upstream, **kwargs):
        # If a later stage is resumed directly, check the nearest live ancestor.
        if upstream is None:
            kwargs["_active_source"] = next((s for s in (
                self._interpolation_result, self._infinite_volume_result,
                self._chiral_result, self._processing_result
            ) if s is not None), None)
        restored = configuration.run(upstream, **kwargs)
        self._restore_checkpoint_sources(restored)
        return restored

    def extrapolate_chiral(self, stage: ChiralExtrapolation | None = None) -> ChiralResult:
        """Install a new massless stage; previously returned results stay valid."""
        self.theory.require("chiral")
        if isinstance(stage, ChiralExtrapolation) and stage.production:
            from .stages.production import resolve_production
            stage = resolve_production(self.theory, stage)
        if isinstance(stage, ChiralExtrapolation) and stage.load_checkpoint:
            return self._load_stage(stage, self._processing_result)
        self._scaling_window_result = None
        self._continuum_result = None
        self._joint_result = None
        self._lambda_result = None
        self._interpolation_result = None
        self._infinite_volume_result = None
        self._chiral_result = None
        if self._processing_result is None and not getattr(stage, "load_checkpoint", False):
            raise ChiralError("call coupling.process(...) successfully before chiral extrapolation")
        configuration = ChiralExtrapolation() if stage is None else stage
        if not isinstance(configuration, ChiralExtrapolation):
            raise ConfigurationError("pass a ChiralExtrapolation stage")
        result = configuration.run(self._processing_result)
        self._chiral_result = result
        return result

    def process_histories(self, histories, configuration):
        """Process one typed ensemble without a file/filename compatibility adapter.

        Replica and gap semantics are supplied by HistoryProcessing. Like process,
        a new attempt invalidates downstream state, including after failure.
        """
        self.theory.require("gauge-normalization")
        self._scaling_window_result = None
        from .stages.history_processing import HistoryProcessing
        if not isinstance(configuration, HistoryProcessing):
            raise ConfigurationError("pass a HistoryProcessing configuration")
        if configuration.production:
            from .stages.production import resolve_production
            configuration = resolve_production(self.theory, configuration)
        self._continuum_result = None
        self._joint_result = None
        self._lambda_result = None
        self._interpolation_result = None
        self._infinite_volume_result = None
        self._chiral_result = None
        self._processing_result = None
        result = configuration.run(histories, nc=self.nc, gauge_action=self.gauge_action)
        result = replace(result, theory=self.theory)
        self._plot_encodings = self._plot_encodings.extended(result)
        self._processing_result = result
        return result

    def extract_scales(self, histories, *, averaging, stage=None):
        """Independent raw-energy stage; coupling corrections never enter t0/w0."""
        self.theory.require("reference-scales")
        from .stages.scales import GradientFlowScales
        configuration = GradientFlowScales() if stage is None else stage
        if not isinstance(configuration, GradientFlowScales):
            raise ConfigurationError("pass a GradientFlowScales configuration")
        if configuration.production:
            from .stages.production import resolve_production
            configuration = resolve_production(self.theory, configuration)
        return configuration.run(histories, averaging=averaging)

    @classmethod
    def combine(cls, couplings, theory: Theory | None = None) -> "RunningCoupling":
        """A coupling for one joint fit over several datasets of one theory (e.g. CDT at several Delta).

        couplings: {label: RunningCoupling} after their infinite-volume stage. Their results are combined
        (``stages.iv.combine_infinite_volume``): each dataset becomes an operator of its own. Fit with
        ``JointInterpolationContinuum(common_continuum=True)`` for one shared continuum with dataset-specific cutoff
        coefficients. theory: the theory of the combined coupling (default: that of the first dataset).
        """
        from .stages.iv import combine_infinite_volume
        items = tuple(couplings.items())
        for label, coupling in items:
            if not isinstance(coupling, RunningCoupling) or coupling.infinite_volume_result is None:
                raise ConfigurationError(f"{label}: combine RunningCoupling objects after extrapolate_infinite_volume")
        if len({type(coupling.theory) for _, coupling in items}) != 1:
            raise ConfigurationError("combined datasets must belong to one theory")
        combined = cls(theory if theory is not None else items[0][1].theory)
        combined._infinite_volume_result = combine_infinite_volume(
            {label: coupling.infinite_volume_result for label, coupling in items})
        return combined

    def extrapolate_infinite_volume(self, stage: InfiniteVolumeExtrapolation | None = None) -> InfiniteVolumeResult:
        """Extrapolate the massless coupling, then derive beta in the parent process."""
        self.theory.require("infinite-volume")
        if isinstance(stage, InfiniteVolumeExtrapolation) and stage.production:
            from .stages.production import resolve_production
            stage = resolve_production(self.theory, stage)
        if isinstance(stage, InfiniteVolumeExtrapolation) and stage.load_checkpoint:
            return self._load_stage(stage, self._chiral_result)
        self._scaling_window_result = None
        self._continuum_result = None
        self._joint_result = None
        self._lambda_result = None
        self._interpolation_result = None
        self._infinite_volume_result = None
        if "chiral" not in self.theory.capabilities and self._chiral_result is None and self._processing_result is not None:
            # No mass to extrapolate in: the measured ensembles pass through unchanged (no fit is made),
            # exactly as measured zero-mass ensembles of a gauge theory do.
            self._chiral_result = ChiralExtrapolation(verbosity=0).run(self._processing_result)
        if self._chiral_result is None and not getattr(stage, "load_checkpoint", False):
            raise InfiniteVolumeError(
                "call coupling.extrapolate_chiral(...) successfully before infinite volume"
                if "chiral" in self.theory.capabilities else "call coupling.process(...) successfully before infinite volume")
        configuration = InfiniteVolumeExtrapolation() if stage is None else stage
        if not isinstance(configuration, InfiniteVolumeExtrapolation):
            raise ConfigurationError("pass an InfiniteVolumeExtrapolation stage")
        result = configuration.run(self._chiral_result)
        self._infinite_volume_result = result
        return result

    def interpolate(self, stage: ContinuumExtrapolation | ContinuumResult | JointInterpolationContinuum | JointResult | IntermediateInterpolation | None = None) -> InterpolationResult:
        """Fit beta versus g² at fixed flow times in named bare-coupling regions."""
        self.theory.require("interpolation")
        if isinstance(stage, IntermediateInterpolation) and stage.production:
            from .stages.production import resolve_production
            stage = resolve_production(self.theory, stage)
        if isinstance(stage, IntermediateInterpolation) and stage.load_checkpoint:
            return self._load_stage(stage, self._infinite_volume_result, theory=self.perturbative_beta_function)
        self._continuum_result = None
        self._interpolation_result = None
        if self._infinite_volume_result is None and not getattr(stage, "load_checkpoint", False):
            raise InterpolationError("call coupling.extrapolate_infinite_volume(...) before interpolation")
        configuration = IntermediateInterpolation() if stage is None else stage
        if not isinstance(configuration, IntermediateInterpolation):
            raise ConfigurationError("pass an IntermediateInterpolation configuration")
        result = configuration.run(self._infinite_volume_result, theory=self.perturbative_beta_function)
        self._interpolation_result = result
        return result

    def extrapolate_continuum(self, stage: ContinuumExtrapolation | None = None) -> ContinuumResult:
        """Take the fixed-g² continuum limit of a completed interpolation."""
        self.theory.require("continuum")
        if isinstance(stage, ContinuumExtrapolation) and stage.production:
            from .stages.production import resolve_production
            stage = resolve_production(self.theory, stage)
        if isinstance(stage, ContinuumExtrapolation) and stage.load_checkpoint:
            return self._load_stage(stage, self._interpolation_result)
        self._lambda_result = None
        self._continuum_result = None
        if self._interpolation_result is None and not getattr(stage, "load_checkpoint", False):
            raise ContinuumError("call coupling.interpolate(...) before continuum extrapolation")
        configuration = ContinuumExtrapolation() if stage is None else stage
        if not isinstance(configuration, ContinuumExtrapolation):
            raise ConfigurationError("pass a ContinuumExtrapolation configuration")
        result = configuration.run(self._interpolation_result)
        self._continuum_result = result
        return result

    def fit_joint(self, stage: JointInterpolationContinuum | None = None) -> JointResult:
        """Fit interpolation and continuum together directly from infinite volume."""
        self.theory.require("joint")
        if isinstance(stage, JointInterpolationContinuum) and stage.production:
            from .stages.production import resolve_production
            upstream = self._infinite_volume_result
            if upstream is None and stage.load_checkpoint:
                from .data.checkpoints import StageCheckpoint
                upstream = StageCheckpoint.load(stage.checkpoint_path, stage="joint").source
            stage = resolve_production(self.theory, stage, source=upstream)
        if isinstance(stage, JointInterpolationContinuum) and stage.load_checkpoint:
            reference = self._stage_reference(
                (stage.model, *(region.model for region in stage.regions if region.model is not None)))
            return self._load_stage(stage, self._infinite_volume_result, theory=reference)
        self._joint_result = None
        self._lambda_result = None
        if self._infinite_volume_result is None and not getattr(stage, "load_checkpoint", False):
            raise ContinuumError("call coupling.extrapolate_infinite_volume(...) before a joint fit")
        configuration = JointInterpolationContinuum() if stage is None else stage
        if not isinstance(configuration, JointInterpolationContinuum):
            raise ConfigurationError("pass a JointInterpolationContinuum configuration")
        result = configuration.run(self._infinite_volume_result, theory=self._stage_reference(
            (configuration.model, *(region.model for region in configuration.regions if region.model is not None))))
        self._joint_result = result
        return result

    def _stage_reference(self, models):
        """The theory object for the interpolation and continuum stages.

        A gauge theory hands over its perturbative beta function. A theory without a weak-coupling
        expansion may use only models that need none, and hands over a stand-in.
        """
        if isinstance(self.theory, LatticeGaugeTheory):
            return self.perturbative_beta_function
        from .theory.systems import NoPerturbativeExpansion, require_theory_free
        try:
            reference = self.theory.reference
        except TheoryError:
            reference = None
        require_theory_free(models, self.theory.label, reference)
        return NoPerturbativeExpansion(self.theory)

    def _restore_checkpoint_sources(self, result: object) -> None:
        """Install the single restored correlation graph, including its sources."""
        self._lambda_result = None
        self._scaling_window_result = None
        slots = {
            ProcessingResult: "_processing_result",
            ChiralResult: "_chiral_result",
            InfiniteVolumeResult: "_infinite_volume_result",
            InterpolationResult: "_interpolation_result",
            ContinuumResult: "_continuum_result",
            JointResult: "_joint_result",
        }
        for slot in slots.values():
            setattr(self, slot, None)
        current = result
        while current is not None:
            for kind, slot in slots.items():
                if isinstance(current, kind):
                    setattr(self, slot, current)
                    break
            current = getattr(current, "source", None)

    def extract_continuum_scales(
        self, configuration: ContinuumReferenceScales, *, source: ContinuumScaleCurve,
    ) -> ContinuumReferenceScaleResult:
        """Compute w0/sqrt(t0) from an explicitly selected correlated beta curve."""
        self.theory.require("reference-scales")
        from .stages.continuum_scales import ContinuumReferenceScales
        if not isinstance(configuration, ContinuumReferenceScales):
            raise ConfigurationError('pass a ContinuumReferenceScales configuration')
        if configuration.production:
            from .stages.production import resolve_production
            configuration = resolve_production(self.theory, configuration)
        return configuration.run(source, nc=self.nc)

    def calculate_lambda(
        self, configuration: LambdaParameter, *,
        source: ContinuumBetaFunctions | JointAverageResult | str | Path | None = None,
    ) -> LambdaResult:
        """Integrate correlated regional beta functions; expose only blinded Lambda.

        Source can be live joint model averages, compact continuum functions,
        or a safe continuum-functions archive. No fitting is performed here.
        """
        self.theory.require("lambda")
        from .lambda_parameter import LambdaParameter, ContinuumBetaFunctions, LambdaError
        self._lambda_result = None
        if not isinstance(configuration, LambdaParameter):
            raise ConfigurationError('pass a LambdaParameter configuration with a persistent blind')
        if source is None:
            source = self._joint_result
        if isinstance(source, (str, Path)):
            functions = ContinuumBetaFunctions.load(source)
        elif isinstance(source, ContinuumBetaFunctions):
            functions = source
        else:
            functions = ContinuumBetaFunctions.from_joint(
                source, uv_region=configuration.beta.ultraviolet_region,
                minimum_uv_loops=configuration.beta.minimum_uv_loops,
            )
        if (functions.nf, functions.nc) != (self.nf, self.nc):
            raise LambdaError('continuum input differs from the RunningCoupling theory')
        result = configuration.run(functions)
        self._lambda_result = result
        return result

    def save_beta_function(
        self, path: str | Path, *, result: JointResult | ContinuumResult | None = None,
        validation: BetaFunctionValidation | None = None,
        provenance: tuple[tuple[str, str], ...] = (),
        couplings: tuple[float, ...] | Mapping[tuple[str, str, str], tuple[float, ...]] | None = None,
    ) -> BetaFunctionArchive:
        """Export a continuum result, its joint covariance, domain and evidence.

        Specify result if both sequential and joint results exist. Exporting
        does not certify validity; the default status is exploratory. The
        returned object retains original GVar ancestry; a separately loaded
        archive retains all internal correlations.
        For model averages, couplings can be a shared grid or a mapping from
        (region, flow, observable) to grids spanning different regional domains.
        """
        from betafn._analysis_engine.data.beta_archive import save_beta_function
        if result is None:
            available = [r for r in (self._joint_result, self._continuum_result) if r is not None]
            if len(available) != 1:
                raise ConfigurationError("specify a completed continuum result to export")
            result = available[0]
        return save_beta_function(path, result, nf=self.nf, nc=self.nc, gauge_action=self.gauge_action,
                                  validation=validation or BetaFunctionValidation(), provenance=provenance,
                                  couplings=couplings)

    def plot(
        self,
        plot: Plot,
        *,
        xlim: TimeRange | None = None,
        ylim: TimeRange | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        style: PlotStyle | None = None,
        legend: bool | None = None,
        publication: bool = False,
        save: str | Path | None = None,
        format: PlotFormat = "svg",
        show: bool = True,
    ) -> Figure | FigureCollection | AnimationCollection:
        """Execute a plot description with shared presentation controls.

        Plot-specific selections and calculations belong to the supplied
        dataclass, e.g. BetaVsCoupling(times=(3.0, 6.0), volumes=(32, 48)).
        Limits, labels, title, style, display, and export are common controls.
        Displays SVG automatically unless show=False; returns a Figure or a
        named FigureCollection. Export defaults to SVG, with PDF optional.
        publication=True loads model and figure presentation from packaged metadata;
        presentation overrides are rejected in that mode.
        """
        from .plotting._display import execute_plot

        if publication:
            if any(value is not None for value in (xlim, ylim, xlabel, ylabel, title, style, legend)):
                from .core.errors import PlottingError
                raise PlottingError("publication presentation is controlled by shipped metadata; edit it before plotting")
            from .plotting.publication import publication_options, publication_plot
            options = publication_options(self.theory, plot)
            plot = publication_plot(plot, options)
            xlim, ylim = options.get("xlim"), options.get("ylim")
            xlabel, ylabel, title = options.get("xlabel"), options.get("ylabel"), options.get("title")
            style, legend = options["style"], options["legend"]
        elif legend is None:
            legend = True

        return execute_plot(
            self, plot, xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel=ylabel,
            title=title, style=style, legend=legend, save=save, format=format, show=show,
        )

    def report(
        self, stage: ContinuumReferenceScales | ContinuumReferenceScaleResult | LambdaParameter | LambdaResult | W0LambdaResult | ScalingWindowScan | ScalingWindowResult | ContinuumExtrapolation | ContinuumResult | JointInterpolationContinuum | JointResult | IntermediateInterpolation | InterpolationResult | ProcessingConfiguration | ChiralExtrapolation | InfiniteVolumeExtrapolation | ProcessingResult | ChiralResult | InfiniteVolumeResult | None = None,
    ) -> str:
        """Report all completed stages, a particular result, or its configuration.

        Passing a configuration selects its current completed result when it
        matches. Otherwise only the explicitly labelled configuration is shown.
        Results can also be passed directly, including snapshots from old runs.
        """
        if isinstance(self.theory, LatticeGaugeTheory):
            heading = f"Running coupling: Nf={self.nf}, Nc={self.nc}, gauge action={self.gauge_action}, fermion action={self.fermion_action}"
        else:
            heading = f"Running coupling: {self.theory.label}"
        results = tuple(result for result in (self._processing_result, self._chiral_result, self._infinite_volume_result, self._interpolation_result, self._continuum_result, self._joint_result, self._scaling_window_result, self._lambda_result) if result is not None)
        if stage is not None:
            for result in results:
                if stage is result.configuration or stage == result.configuration:
                    return f"{heading}\n{result.report()}"
            return f"{heading}\n{stage.report()}"
        reports = "\n\n".join(result.report() for result in results) or "processing: no completed result"
        return f"{heading}\n{reports}"

    def __str__(self) -> str:
        return self.report()


class RunningCouplings:
    """Coordinate named independent analyses; each member owns its own stages.

    Stage methods accept either one shared configuration or a mapping from
    member names to configurations. Pass ``only`` to run one or more members.
    Execution is sequential; each stage can use its own configured workers.
    """

    def __init__(self, couplings: Mapping[str, RunningCoupling]):
        from types import MappingProxyType
        if not isinstance(couplings, Mapping) or not couplings:
            raise ConfigurationError("pass a nonempty mapping of names to RunningCoupling instances")
        if any(not isinstance(k, str) or not k for k in couplings):
            raise ConfigurationError("analysis names must be nonempty strings")
        if any(not isinstance(value, RunningCoupling) for value in couplings.values()):
            raise ConfigurationError("each analysis must be a RunningCoupling instance")
        if len({id(value) for value in couplings.values()}) != len(couplings):
            raise ConfigurationError("each name must refer to a distinct RunningCoupling")
        self._members = MappingProxyType(dict(couplings))

    @property
    def members(self) -> Mapping[str, RunningCoupling]:
        return self._members

    def __getitem__(self, name: str) -> RunningCoupling:
        return self._members[name]

    def _selected(self, only):
        names = tuple(self._members) if only is None else (only,) if isinstance(only, str) else tuple(only)
        if not names or len(set(names)) != len(names) or any(name not in self._members for name in names):
            raise ConfigurationError("only must select distinct existing analysis names")
        return names

    def _run(self, method, configuration, only, **kwargs):
        names = self._selected(only)
        if isinstance(configuration, Mapping):
            if set(configuration) != set(names):
                raise ConfigurationError("configuration mapping must contain exactly the selected analysis names")
            configurations = configuration
        else:
            configurations = {name: configuration for name in names}
        if method == "save_checkpoint":
            paths = [Path(configurations[name]).resolve() for name in names]
        else:
            paths = [Path(value.checkpoint_path).resolve() for value in configurations.values()
                     if getattr(value, "save_checkpoint", False) and value.checkpoint_path is not None]
        if len(set(paths)) != len(paths):
            raise ConfigurationError("members must not save to the same checkpoint path")
        return {name: getattr(self._members[name], method)(configurations[name], **kwargs) for name in names}

    def process(self, configuration, *, only=None):
        return self._run("process", configuration, only)

    def extrapolate_chiral(self, configuration=None, *, only=None):
        return self._run("extrapolate_chiral", configuration, only)

    def extrapolate_infinite_volume(self, configuration=None, *, only=None):
        return self._run("extrapolate_infinite_volume", configuration, only)

    def interpolate(self, configuration=None, *, only=None):
        return self._run("interpolate", configuration, only)

    def extrapolate_continuum(self, configuration=None, *, only=None):
        return self._run("extrapolate_continuum", configuration, only)

    def fit_joint(self, configuration=None, *, only=None):
        return self._run("fit_joint", configuration, only)

    def scan_scaling_windows(self, configuration, *, only=None):
        return self._run("scan_scaling_windows", configuration, only)

    def distributions(self, configuration, *, only=None):
        return self._run("distributions", configuration, only)

    def _values(self, value, names):
        if isinstance(value, Mapping):
            if set(value) != set(names):
                raise ConfigurationError("mapping must contain exactly the selected analysis names")
            return value
        return {name: value for name in names}

    def process_histories(self, histories, configuration, *, only=None):
        names = self._selected(only)
        histories = self._values(histories, names)
        configs = self._values(configuration, names)
        return {name: self._members[name].process_histories(histories[name], configs[name]) for name in names}

    def extract_scales(self, histories, *, averaging, stage=None, only=None):
        names = self._selected(only)
        histories = self._values(histories, names)
        averaging = self._values(averaging, names)
        stages = self._values(stage, names)
        return {name: self._members[name].extract_scales(histories[name], averaging=averaging[name],
                                                        stage=stages[name]) for name in names}

    def extract_continuum_scales(self, configuration, *, source, only=None):
        names = self._selected(only)
        configs = self._values(configuration, names)
        sources = self._values(source, names)
        return {name: self._members[name].extract_continuum_scales(configs[name], source=sources[name]) for name in names}

    def calculate_lambda(self, configuration, *, source=None, only=None):
        names = self._selected(only)
        configs = self._values(configuration, names)
        sources = self._values(source, names)
        return {name: self._members[name].calculate_lambda(configs[name], source=sources[name]) for name in names}

    def save_checkpoint(self, paths, *, stage, only=None):
        return self._run("save_checkpoint", paths, only, stage=stage)

    def restore_checkpoint(self, paths, *, stage, only=None):
        return self._run("restore_checkpoint", paths, only, stage=stage)

    def plot(self, plot, *, only=None, **kwargs):
        """Render one figure or collection per member, using each member's plot API."""
        names = self._selected(only)
        if len(names) > 1 and kwargs.get("save") is not None:
            raise ConfigurationError("save each member separately to avoid overwriting figures")
        return self._run("plot", plot, names, **kwargs)

    def report(self, *, only=None):
        return {name: self._members[name].report() for name in self._selected(only)}
