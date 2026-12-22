"""Plot descriptions own their selection, transformations, and rendering."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar

import gvar as gv
import numpy as np

from betafn._analysis_engine.core.errors import PlottingError
from ..stages.differentiation import FlowDerivative
from ..theory import PerturbativeBetaFunction, PerturbativeError
from ..theory.perturbative import validate_coupling_range, validate_loops, validate_reference
from .style import PlotStyle
from .types import NumericLabel, TimeRange, UncertaintyStyle, Values
from .collection import FigureCollection

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from .joint_continuum_animation import AnimationCollection
    from ..coupling import RunningCoupling
    from ._perturbative import _ReferenceCurve
    from ._selection import _Series
    from ..stages.process import ProcessingResult
    from ..stages.chiral import ChiralResult
    from ..stages.iv import InfiniteVolumeResult


class Plot(ABC):
    """Behavior executed by RunningCoupling.plot, without a plot-kind registry.

    Each implementation owns the analysis stage(s) it needs. The facade owns
    shared axis overrides, display, and export, and never branches on plot type.
    """

    @abstractmethod
    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> Figure | FigureCollection | AnimationCollection:
        """Draw this plot using the available analysis state."""


@dataclass(frozen=True, kw_only=True)
class _ProcessedPlot(Plot):
    """Common selection and uncertainty controls for finite-ensemble curves."""

    times: TimeRange | None = None
    volumes: Sequence[int | str] | None = None
    couplings: Sequence[NumericLabel] | None = None
    masses: Sequence[NumericLabel] | None = None
    flows: Sequence[str] | None = None
    observables: Sequence[str] | None = None
    uncertainty: UncertaintyStyle = "band"
    error_every: int = 1
    #: Loop orders of the perturbative reference; None draws every order known in the selected coupling scheme.
    perturbative_loops: tuple[int, ...] | None = None
    perturbative_range: tuple[float, float] | None = None
    source: ProcessingResult | ChiralResult | InfiniteVolumeResult | None = None
    derivative: FlowDerivative | None = None
    # Pooled infinite-volume source only: "pooled", "unpooled" (each coupling's own volume fit) or "both";
    # None uses the InfiniteVolumeExtrapolation's display.
    pooling: str | None = None

    needs_beta: ClassVar[bool] = True

    default_xlabel: ClassVar[str]
    default_ylabel: ClassVar[str]

    def __post_init__(self) -> None:
        from ._selection import _numeric_labels, _time_bounds

        for name in ("times", "volumes", "couplings", "masses", "flows", "observables",
                     "perturbative_loops", "perturbative_range"):
            values = getattr(self, name)
            if values is not None:
                if isinstance(values, (str, bytes)):
                    raise PlottingError(f"{name} must be a sequence of selections, not a string")
                object.__setattr__(self, name, tuple(values))
        if self.derivative is not None and not isinstance(self.derivative, FlowDerivative):
            raise PlottingError("derivative must be a FlowDerivative")
        from ..stages.iv import DISPLAY_MODES
        if self.pooling is not None and self.pooling not in DISPLAY_MODES:
            raise PlottingError(f"pooling must be one of {DISPLAY_MODES} or None")
        _time_bounds(self.times)
        _numeric_labels(self.couplings)
        _numeric_labels(self.masses)
        if self.needs_beta and self.uncertainty != "band":
            raise PlottingError("beta-versus-coupling plots always use uncertainty='band'")
        if self.uncertainty not in ("bars", "band", "none"):
            raise PlottingError("uncertainty must be 'bars', 'band', or 'none'")
        if isinstance(self.error_every, bool) or not isinstance(self.error_every, int) or self.error_every < 1:
            raise PlottingError("error_every must be a positive integer")
        if self.perturbative_loops is not None and len(set(self.perturbative_loops)) != len(self.perturbative_loops):
            raise PlottingError("perturbative_loops must not contain duplicates")
        try:
            for order in self.perturbative_loops or ():
                validate_loops(order, 4)
            if self.perturbative_range is not None:
                validate_coupling_range(self.perturbative_range)
        except PerturbativeError as error:
            raise PlottingError(str(error)) from error

    def render(self, coupling: RunningCoupling, *, style: PlotStyle, legend: bool) -> Figure:
        from .processing import _render_processed

        result = self.source if self.source is not None else coupling.processing_result
        if result is None:
            raise PlottingError("call coupling.process(...) successfully before plotting processed estimates")
        plot, labels, xlabel, ylabel = self._for_schemes(result, coupling.theory.plot_labels)
        return _render_processed(
            result, plot, style=style, legend=legend,
            theory=coupling.perturbative_beta_function, encodings=coupling.plot_encodings.extended(result),
            labels=labels, xlabel=xlabel, ylabel=ylabel,
        )

    def _for_schemes(self, result, labels):
        """Resolve the reference orders and the symbols for the coupling schemes of the selected channels.

        Processed channels carry their scheme. One scheme: its symbols and the orders known in it. Several: generic
        symbols and the orders known in all of them. Results of later stages, and theories that form their own
        coupling, keep the energy-density symbols and three orders."""
        from ..stages.process import ProcessingResult
        from ..theory.coupling_schemes import EnergyDensityCoupling
        schemes = set()
        if isinstance(result, ProcessingResult):
            schemes = {channel.scheme for ensemble in result.ensembles for channel in ensemble.channels
                       if (self.flows is None or channel.flow in self.flows)
                       and (self.observables is None or channel.observable in self.observables)}
        if not schemes or None in schemes:
            loops = self.perturbative_loops if self.perturbative_loops is not None else (1, 2, 3, 4)
            return replace(self, perturbative_loops=loops), labels, self.default_xlabel, self.default_ylabel
        known = min(scheme.known_loops for scheme in schemes)
        loops = self.perturbative_loops if self.perturbative_loops is not None else tuple(range(1, known + 1))
        if any(order > known for order in loops):
            names = ", ".join(sorted(scheme.name for scheme in schemes))
            raise PlottingError(f"the beta function of the selected scheme(s) ({names}) is known through {known} loops; "
                                f"requested perturbative_loops={loops}")
        if len(schemes) == 1:
            scheme = next(iter(schemes))
            coupling_symbol, beta_symbol, title = scheme.coupling_symbol, scheme.beta_symbol, scheme.reference_title
        else:
            coupling_symbol, beta_symbol, title = "g^2", r"\beta", "Universal perturbation theory"
        def symbols(label: str) -> str:
            return (label.replace(EnergyDensityCoupling.coupling_symbol, coupling_symbol)
                    .replace(EnergyDensityCoupling.beta_symbol, beta_symbol))
        return (replace(self, perturbative_loops=loops), replace(labels, reference_title=title),
                symbols(self.default_xlabel), symbols(self.default_ylabel))

    @property
    def reference_label(self) -> str:
        return "GF perturbation theory"

    @abstractmethod
    def reference_curves(
        self, theory: PerturbativeBetaFunction, series: tuple[_Series, ...],
    ) -> tuple[_ReferenceCurve, ...]:
        """Build this quantity's perturbative comparisons."""

    @abstractmethod
    def coordinates(self, times: tuple[float, ...], coupling: Values, beta: Values) -> tuple[Values, Values]:
        """Transform selected correlated estimates before extracting errors."""


@dataclass(frozen=True, kw_only=True)
class BetaVsCoupling(_ProcessedPlot):
    """Plot beta_GF = -t dg^2/dt against g_GF^2 for selected ensembles."""

    default_xlabel: ClassVar[str] = r"$g_{\mathrm{GF}}^2$"
    default_ylabel: ClassVar[str] = r"$\beta_{\mathrm{GF}}(g_{\mathrm{GF}}^2)$"

    def coordinates(self, times: tuple[float, ...], coupling: Values, beta: Values) -> tuple[Values, Values]:
        return coupling, beta

    def reference_curves(
        self, theory: PerturbativeBetaFunction, series: tuple[_Series, ...],
    ) -> tuple[_ReferenceCurve, ...]:
        from ._perturbative import beta_curves
        return beta_curves(theory, series, loops=self.perturbative_loops, coupling_range=self.perturbative_range)


@dataclass(frozen=True, kw_only=True)
class OneLoopNormalizedBetaVsCoupling(_ProcessedPlot):
    """Plot beta_GF/g^4; no extra division by the theory's one-loop coefficient."""

    default_xlabel: ClassVar[str] = r"$g_{\mathrm{GF}}^2$"
    default_ylabel: ClassVar[str] = r"$\beta_{\mathrm{GF}}(g_{\mathrm{GF}}^2)/g_{\mathrm{GF}}^4$"

    def coordinates(self, times: tuple[float, ...], coupling: Values, beta: Values) -> tuple[Values, Values]:
        if any(gv.mean(value) == 0 for value in coupling):
            raise PlottingError("zero mean coupling in beta/g^4")
        # Transform fresh (g², beta) pairs carrying each point's exact 2x2 covariance: same linear
        # propagation, without pushing lineage-heavy GVars through the division (GBs for pooled
        # infinite-volume values; AGENTS.md, cost of correlated values).
        from ..core.uncertainty import paired_moments
        vg, vb, cgb = paired_moments(coupling, beta)
        # Each pair's Cholesky factor on two fresh unit primaries per point (one vectorized gvar call).
        l00 = np.sqrt(vg)
        l10 = np.divide(cgb, l00, out=np.zeros_like(cgb), where=l00 > 0)
        l11 = np.sqrt(np.clip(vb - l10**2, 0., None))
        z = gv.gvar(np.zeros((2, len(vg))), np.ones((2, len(vg))))
        g2 = np.asarray(gv.mean(coupling)) + l00*z[0]
        b = np.asarray(gv.mean(beta)) + l10*z[0] + l11*z[1]
        return tuple(g2), tuple(b / g2**2)

    def reference_curves(
        self, theory: PerturbativeBetaFunction, series: tuple[_Series, ...],
    ) -> tuple[_ReferenceCurve, ...]:
        from ._perturbative import beta_curves
        return beta_curves(theory, series, loops=self.perturbative_loops,
                           coupling_range=self.perturbative_range, normalized=True)


@dataclass(frozen=True, kw_only=True)
class CouplingVsFlowTime(_ProcessedPlot):
    """Plot g_GF^2 against t/a^2 for selected ensembles."""

    needs_beta: ClassVar[bool] = False
    default_xlabel: ClassVar[str] = r"$t/a^2$"
    default_ylabel: ClassVar[str] = r"$g_{\mathrm{GF}}^2$"
    perturbative_reference: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.perturbative_reference is not None:
            object.__setattr__(self, "perturbative_reference", tuple(self.perturbative_reference))
            try:
                validate_reference(self.perturbative_reference)
            except PerturbativeError as error:
                raise PlottingError(str(error)) from error

    @property
    def reference_label(self) -> str:
        if self.perturbative_reference is None:
            return super().reference_label
        time, g2 = self.perturbative_reference
        return (super().reference_label + "\n"
                + rf"$t_0/a^2={time:g},\quad g^2(t_0)={g2:g}$")

    def coordinates(self, times: tuple[float, ...], coupling: Values, beta: Values) -> tuple[Values, Values]:
        return times, coupling

    def reference_curves(
        self, theory: PerturbativeBetaFunction, series: tuple[_Series, ...],
    ) -> tuple[_ReferenceCurve, ...]:
        from ._perturbative import flow_curves
        return flow_curves(theory, series, loops=self.perturbative_loops,
                           coupling_range=self.perturbative_range, reference=self.perturbative_reference)
