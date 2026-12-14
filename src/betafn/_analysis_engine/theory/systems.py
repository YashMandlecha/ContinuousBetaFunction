"""Physical systems whose running coupling the toolkit analyses.

A theory object is passed to ``RunningCoupling``. It owns what distinguishes one system from
another: its parameters, the analysis stages that are meaningful for it, its analytic reference
(``theory/perturbative.py`` for gauge theories), and, for systems other than lattice gauge
theories, how its data files are named and how a coupling is formed from measured histories.
Applying a stage or a formula that does not belong to the system raises ``TheoryError``
(invariants 11 and 20 of AGENTS.md: unsupported combinations reject instead of guessing).

Sources.
- Lattice gauge theory: the gradient-flow coupling of Luscher, JHEP 08 (2010) 071,
  arXiv:1006.4518; see ``stages/process.py``.
- XY model: linear gradient flow of the spin field, phi_t = exp(t Laplacian) n, with
  A(t) = <|phi_t|^2>, B(t) = <(1/2)|grad phi_t|^2> = -(1/4) dA/dt, and the coupling
  g^2 = 16 pi t B / A = -4 pi dlnA/dlnt, which equals 2 pi eta wherever the two-point function is a
  pure power law. Fixed-point and universal flow data: ``theory/kosterlitz_thouless.py``.
- Causal dynamical triangulations: heat flow on the dual graph, probe coupling g_GF^2 = (pi/18)(4 - d_s) with
  d_s = 2 tau Q/P from the heat trace; ``theory/causal_dynamical_triangulations.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import ClassVar

import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from .perturbative import PerturbativeBetaFunction


class TheoryError(ConfigurationError):
    """Raised when an operation is not defined for the theory under analysis."""


class TheoryAttributeError(TheoryError, AttributeError):
    """A perturbative attribute requested from a theory without a weak-coupling expansion.

    Also an AttributeError, so that ``hasattr`` and ``getattr(..., default)`` behave as usual.
    """


#: Analysis capabilities a theory may declare.
CAPABILITIES: frozenset[str] = frozenset({
    "process",            # finite-ensemble processing of measured histories
    "chiral",             # extrapolation in a fermion mass
    "infinite-volume",
    "interpolation",
    "continuum",
    "joint",
    "scaling-windows",
    "reference-scales",   # t0, w0
    "lambda",             # Lambda parameter from asymptotic freedom
    "gauge-normalization",  # the 128 pi^2 t^2 <E> / (3 (Nc^2 - 1)) coupling and its tree-level corrections
})


@dataclass(frozen=True)
class PlotLabels:
    """How a theory's bare coupling, analytic reference and mass appear in figures."""

    bare_symbol: str = r"\beta"
    bare_title: str = r"Bare coupling $\beta$"
    reference_title: str = "GF perturbation theory"
    #: Whether ensembles carry a mass worth showing in a legend.
    mass: bool = True
    #: Symbols of the running coupling and of the flow time in figures of a theory without a weak-coupling expansion
    #: (axes beta(coupling) against coupling, flow times as flow_time/a^2).
    coupling_symbol: str = "g^2"
    flow_time_symbol: str = "t"
    beta_symbol: str = r"\beta"


@dataclass(frozen=True)
class Theory:
    """Base of the systems a ``RunningCoupling`` can analyse."""

    phase: str | None = field(default=None, kw_only=True)

    def _validate_phase(self) -> None:
        if self.phase is not None and (not isinstance(self.phase, str) or not self.phase.strip()):
            raise ConfigurationError("phase must be a nonempty string or None")

    def _with_phase(self, label: str) -> str:
        return label if self.phase is None else f"{label}, phase={self.phase}"

    capabilities: ClassVar[frozenset[str]] = frozenset()
    plot_labels: ClassVar[PlotLabels] = PlotLabels()
    #: Correction methods (``CorrectionConfiguration``) the theory applies in its own coupling besides RawCoupling.
    corrections: ClassVar[tuple[type, ...]] = ()
    #: Number of lattice directions of a geometry label.
    dimension: ClassVar[int] = 4

    @property
    def label(self) -> str:
        raise NotImplementedError

    def require(self, capability: str) -> None:
        """Reject an operation that this theory does not support."""
        if capability not in CAPABILITIES:
            raise ConfigurationError(f"unknown analysis capability {capability!r}")
        if capability not in self.capabilities:
            raise TheoryError(f"{capability} is not defined for {self.label}")

    @property
    def reference(self):
        """Analytic reference of the coupling's flow, passed to fits and plots as ``theory``."""
        raise TheoryError(f"no analytic reference is implemented for {self.label}")


@dataclass(frozen=True)
class LatticeGaugeTheory(Theory):
    """SU(nc) gauge theory with nf fundamental flavours on a four-dimensional lattice.

    gauge_action: 's' (Symanzik), 'w' (Wilson) or 'rectangle'. fermion_action names the sea
    discretization; it is used by the one-loop normalization only.
    """

    nf: int = 0
    nc: int = 3
    gauge_action: str = "s"
    fermion_action: str = "HISQ"

    capabilities: ClassVar[frozenset[str]] = CAPABILITIES
    dimension: ClassVar[int] = 4

    def __post_init__(self) -> None:
        self._validate_phase()
        if isinstance(self.nf, bool) or not isinstance(self.nf, int) or self.nf < 0:
            raise ValueError("nf must be a non-negative integer")
        if isinstance(self.nc, bool) or not isinstance(self.nc, int) or self.nc < 2:
            raise ValueError("nc must be an integer of at least two")
        if not isinstance(self.fermion_action, str) or not self.fermion_action.strip():
            raise ConfigurationError("fermion_action must be a nonempty action name")
        if self.fermion_action.strip().casefold() == "hisq":
            object.__setattr__(self, "fermion_action", "HISQ")
        if self.gauge_action not in {"s", "w", "rectangle"}:
            raise ValueError("gauge_action must be 's' (Symanzik), 'w' (Wilson) or 'rectangle'")

    @property
    def label(self) -> str:
        return self._with_phase(f"lattice gauge theory: Nf={self.nf}, Nc={self.nc}, gauge action={self.gauge_action}, "
                                f"fermion action={self.fermion_action}")

    @property
    def reference(self) -> PerturbativeBetaFunction:
        """Massless infinite-volume gradient-flow beta function for this nf and nc."""
        return PerturbativeBetaFunction(nf=self.nf, nc=self.nc)


@dataclass(frozen=True)
class XYModel(Theory):
    """Two-dimensional XY model, S = -(1/T) sum over neighbours of cos(theta_i - theta_j).

    lattice: 'square' (the only one implemented). action: 'cosine' (the standard action; other
    actions in the same universality class are separate values, e.g. the O(2) loop model).
    flow: 'linear', the flow phi_t = exp(t Laplacian) n of the unit spin n; the coupling of the
    observable 'e' is g^2 = 16 pi t <B> / <A> (module docstring). The temperature is the bare
    coupling of an ensemble; there is no mass.
    """

    lattice: str = "square"
    action: str = "cosine"
    flow: str = "linear"

    # The sequential interpolation and continuum stages bind perturbative families and are not opened
    # to theories without a weak-coupling expansion; the joint stage is (coupling._stage_reference).
    capabilities: ClassVar[frozenset[str]] = frozenset({"process", "infinite-volume", "joint"})
    dimension: ClassVar[int] = 2
    plot_labels: ClassVar[PlotLabels] = PlotLabels("T", "Temperature $T$", "Known behaviour at the two ends", False)
    #: Raw histories (file keys without the leading 'E') needed for each coupling observable.
    histories: ClassVar[dict[str, tuple[str, ...]]] = {"e": ("A", "B")}

    #: Flow names that may appear in data-file names.
    flows: ClassVar[tuple[str, ...]] = ("linear",)
    #: <temperature>_<l#l#>_<flow>.bin, e.g. 0p9300_l4096l4096_linear.bin (decimal point written as p).
    data_file_pattern: ClassVar[re.Pattern[str]] = re.compile(
        r"^(?P<coupling>[^_]+)_(?P<volume>l\d+l\d+)_(?P<flow>[^_]+)\.bin$"
    )

    def data_file_name(self, coupling: str, volume: str, flow: str) -> str:
        return f"{coupling}_{volume}_{flow}.bin"

    def coupling(self, observable: str, means, flow_times):
        """g^2 = 16 pi t <B> / <A> from the correlated means of the histories A and B.

        means maps a history name to its values at flow_times (arrays of correlated estimates);
        the ratio is formed from the means, so its error carries their covariance.
        """
        if observable != "e":
            raise TheoryError(f"coupling observable {observable!r} is not defined for the {self.label}")
        times = np.asarray(flow_times, dtype=float)
        return 16.0 * np.pi * times * means["B"] / means["A"]

    def __post_init__(self) -> None:
        self._validate_phase()
        if self.lattice != "square":
            raise ConfigurationError("XYModel lattice must be 'square'")
        if self.action != "cosine":
            raise ConfigurationError("XYModel action must be 'cosine'")
        if self.flow != "linear":
            raise ConfigurationError("XYModel flow must be 'linear'")

    @property
    def label(self) -> str:
        return self._with_phase(f"XY model: {self.lattice} lattice, {self.action} action, {self.flow} flow")

    @property
    def reference(self):
        from .kosterlitz_thouless import KosterlitzThoulessFlow
        return KosterlitzThoulessFlow()


class NoPerturbativeExpansion:
    """What a theory without a weak-coupling expansion hands to the interpolation and continuum stages.

    Those stages were written around ``PerturbativeBetaFunction``: they read its loop coefficients to
    bind models with perturbative matching. For a theory without such an expansion only models that
    do not use the coefficients are admissible (``require_theory_free``); the coefficients exposed
    here are NaN so that any model that did use them could not produce a finite result. The analytic
    reference of the theory (fixed points, end behaviour) is still reachable for plots.

    A reference that declares its exact expansion at the end where the coupling vanishes (``weak_power``
    r and ``coefficients``, the first coefficients of -beta/u^r in u, NaN where unknown) hands those
    over instead, for the theory-adapted compactified family (``require_theory_free``).
    """

    coefficients = (float("nan"), float("nan"), float("nan"))

    def __init__(self, theory: "Theory") -> None:
        self.theory = theory
        self.reference = theory.reference
        declared = declared_expansion(self.reference)
        if declared is not None:
            self.coefficients = declared[1]

    def require_gradient_flow(self) -> None:
        return None

    def reference_curves(self, coupling_range=None, **fitted):
        """The reference's curves; ``fitted`` passes coefficients fitted by the continuum family (e.g. two_loop)."""
        return self.reference.reference_curves(coupling_range, **fitted)

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        raise TheoryAttributeError(f"{name} belongs to perturbation theory and is not defined for the {self.theory.label}")

    def __repr__(self) -> str:
        return f"NoPerturbativeExpansion({self.theory.label})"

    def __eq__(self, other) -> bool:
        return isinstance(other, NoPerturbativeExpansion) and other.theory == self.theory

    def __hash__(self) -> int:
        return hash(("NoPerturbativeExpansion", self.theory))

    def __reduce__(self):
        return (NoPerturbativeExpansion, (self.theory,))


def declared_expansion(reference) -> tuple[int, tuple[float, float, float]] | None:
    """(r, coefficients) of a reference that declares its exact expansion where the coupling vanishes, else None."""
    if not (hasattr(type(reference), "weak_power") and hasattr(type(reference), "coefficients")):
        return None
    coefficients = tuple(float(b) for b in reference.coefficients)
    return int(reference.weak_power), (coefficients + (float("nan"),) * 3)[:3]


def require_theory_free(models, label: str, reference=None) -> None:
    """Reject joint or interpolation models that rely on a weak-coupling expansion.

    Admissible: a ``PolynomialModel`` or ``AnchoredPolynomialModel`` continuum family in g^2 and a
    ``CutoffPolynomial`` in (g^2, a^2/t) without a leading-log factor or a ``CutoffMarginal``.
    Everything else binds perturbative coefficients. A theory whose reference declares its exact
    expansion (``declared_expansion``) also admits the theory-adapted ``CompactifiedPolynomialModel``
    with that weak_power, matching no more coefficients than are known.
    """
    from ..fitting.anchored import AnchoredPolynomialModel
    from ..fitting.compactified import CompactifiedPolynomialModel
    from ..fitting.cutoff_marginal import CutoffMarginal
    from ..fitting.joint import CutoffPolynomial, JointModel
    from ..fitting.polynomial import PolynomialModel
    for model in models:
        if isinstance(model, JointModel):
            continuum, artifacts = model.continuum, model.artifacts
            if not isinstance(artifacts, (CutoffPolynomial, CutoffMarginal)) or artifacts.anomalous_dimension:
                raise TheoryError(f"the cutoff model {type(artifacts).__name__} uses perturbation theory, which is not "
                                  f"defined for the {label}; use CutoffPolynomial without anomalous_dimension, or CutoffMarginal")
        else:
            continuum = model
        if isinstance(continuum, CompactifiedPolynomialModel):
            declared = declared_expansion(reference) if reference is not None else None
            if declared is None:
                raise TheoryError(f"the continuum family {type(continuum).__name__} matches a weak-coupling expansion, which is "
                                  f"not defined for the {label}; use PolynomialModel or AnchoredPolynomialModel")
            power, coefficients = declared
            known = next((i for i, b in enumerate(coefficients) if not np.isfinite(b)), len(coefficients))
            if continuum.weak_power != power or continuum.matching_loops > known:
                raise TheoryError(f"the {label} declares its expansion as -beta/u^{power} with {known} known coefficient(s); "
                                  f"the compactified family has weak_power={continuum.weak_power} and matches "
                                  f"{continuum.matching_loops}")
            continue
        if not isinstance(continuum, (PolynomialModel, AnchoredPolynomialModel)):
            raise TheoryError(f"the continuum family {type(continuum).__name__} matches a weak-coupling expansion, which is "
                              f"not defined for the {label}; use PolynomialModel or AnchoredPolynomialModel")


def decimal_label(value: float, digits: int) -> str:
    """A number as it appears in file names and ensemble keys: fixed decimals, the point written as p."""
    return f"{value:.{digits}f}".replace(".", "p")


@dataclass(frozen=True)
class LoopModel(Theory):
    """O(n) loop model on the honeycomb lattice, Z = sum x^bonds n^loops (theory/loop_model.py).

    n: the loop weight. field: which field is flowed, 'spin' (the O(n) spin; a sign per cluster of
    the loop-model graph representation) or 'potts' (the spin of the Potts model with q = n^2 states
    whose domain walls are the loops; a sign per domain). The coupling of the observable 'e' is
    g^2 = 16 pi t <B> / <A> as for the XY model. The bond weight x is the bare coupling of an
    ensemble; there is no mass. Data files carry n and the field in their names:
    n<n>_<field>_<x>_<l#l#>_<flow>.bin with n to six and x to eight decimals (point written as p).
    """

    n: float = 1.0
    lattice: str = "honeycomb"
    field: str = "spin"
    flow: str = "linear"

    # The sequential interpolation and continuum stages bind perturbative families and are not opened
    # to theories without a weak-coupling expansion; the joint stage is (coupling._stage_reference).
    capabilities: ClassVar[frozenset[str]] = frozenset({"process", "infinite-volume", "joint"})
    dimension: ClassVar[int] = 2
    plot_labels: ClassVar[PlotLabels] = PlotLabels("x", "Bond weight $x$", "Exact fixed points and end behaviour", False)
    histories: ClassVar[dict[str, tuple[str, ...]]] = {"e": ("A", "B")}
    flows: ClassVar[tuple[str, ...]] = ("linear",)

    def __post_init__(self) -> None:
        self._validate_phase()
        if isinstance(self.n, bool) or not isinstance(self.n, (int, float)) or not -2.0 <= self.n <= 3.0:
            raise ConfigurationError("LoopModel n must be a number in [-2, 3]")
        if self.n > 2.0 + 1e-12 and self.field != "spin":
            raise ConfigurationError("past the merger (n > 2) only the spin field is implemented")
        object.__setattr__(self, "n", float(self.n))
        if self.lattice != "honeycomb":
            raise ConfigurationError("LoopModel lattice must be 'honeycomb'")
        if self.field not in ("spin", "potts"):
            raise ConfigurationError("LoopModel field must be 'spin' or 'potts'")
        if self.flow != "linear":
            raise ConfigurationError("LoopModel flow must be 'linear'")

    @property
    def file_prefix(self) -> str:
        return f"n{decimal_label(self.n, 6)}_{self.field}"

    @property
    def data_file_pattern(self) -> re.Pattern[str]:
        return re.compile(rf"^{re.escape(self.file_prefix)}_(?P<coupling>[^_]+)_(?P<volume>l\d+l\d+)_(?P<flow>[^_]+)\.bin$")

    def data_file_name(self, coupling: str, volume: str, flow: str) -> str:
        return f"{self.file_prefix}_{coupling}_{volume}_{flow}.bin"

    def coupling(self, observable: str, means, flow_times):
        """g^2 = 16 pi t <B> / <A> from the correlated means of the histories A and B."""
        if observable != "e":
            raise TheoryError(f"coupling observable {observable!r} is not defined for the {self.label}")
        return 16.0 * np.pi * np.asarray(flow_times, dtype=float) * means["B"] / means["A"]

    @property
    def label(self) -> str:
        return self._with_phase(f"O(n) loop model: n = {self.n:.6g}, {self.lattice} lattice, {self.field} field, {self.flow} flow")

    @property
    def reference(self):
        from .loop_model import LoopModelFlow
        return LoopModelFlow(self.n, self.field)


@dataclass(frozen=True)
class HeightModel(Theory):
    """Height (solid-on-solid) model on the square lattice (theory/height_model.py).

    action: 'dual_xy' (exact dual of the XY model; bare coupling T), 'discrete_gaussian' (bare
    coupling K) or 'sine_gordon' (bare coupling K at the fixed strength ``potential`` of the periodic
    potential). The coupling of the observable 'e' is g^2_h = <B> / S_W(t, L); data files hold the
    history G = B / S_W(t, L) per configuration (the lattice sum depends on the volume, which a
    data file knows and ``coupling`` does not), so the coupling is the mean of G. It is a different
    coupling from the spin coupling of ``XYModel``: the two agree only through
    ``theory.height_spin_map``, and results in it must be converted before they are compared.
    Data files: height_<action>[_lam<potential>]_<coupling>_<l#l#>_<flow>.bin.
    """

    action: str = "dual_xy"
    potential: float | None = None
    lattice: str = "square"
    flow: str = "linear"

    capabilities: ClassVar[frozenset[str]] = frozenset({"process", "infinite-volume", "joint"})
    dimension: ClassVar[int] = 2
    histories: ClassVar[dict[str, tuple[str, ...]]] = {"e": ("G",)}
    flows: ClassVar[tuple[str, ...]] = ("linear",)

    def __post_init__(self) -> None:
        self._validate_phase()
        from .height_model import ACTIONS
        if self.action not in ACTIONS:
            raise ConfigurationError(f"HeightModel action must be one of {ACTIONS}")
        if self.action == "sine_gordon":
            if isinstance(self.potential, bool) or not isinstance(self.potential, (int, float)) or not self.potential > 0:
                raise ConfigurationError("a sine_gordon HeightModel needs a positive potential strength")
            object.__setattr__(self, "potential", float(self.potential))
        elif self.potential is not None:
            raise ConfigurationError("potential is defined for the sine_gordon action only")
        if self.lattice != "square":
            raise ConfigurationError("HeightModel lattice must be 'square'")
        if self.flow != "linear":
            raise ConfigurationError("HeightModel flow must be 'linear'")

    @property
    def plot_labels(self) -> PlotLabels:
        if self.action == "dual_xy":
            return PlotLabels("T", "Temperature $T$ of the dual XY model", "Universal critical flow", False)
        return PlotLabels("K", "Coupling $K$", "Universal critical flow", False)

    @property
    def file_prefix(self) -> str:
        strength = f"_lam{decimal_label(self.potential, 4)}" if self.action == "sine_gordon" else ""
        return f"height_{self.action.replace('_', '')}{strength}"

    @property
    def data_file_pattern(self) -> re.Pattern[str]:
        return re.compile(rf"^{re.escape(self.file_prefix)}_(?P<coupling>[^_]+)_(?P<volume>l\d+l\d+)_(?P<flow>[^_]+)\.bin$")

    def data_file_name(self, coupling: str, volume: str, flow: str) -> str:
        return f"{self.file_prefix}_{coupling}_{volume}_{flow}.bin"

    def coupling(self, observable: str, means, flow_times):
        """g^2_h = <B> / S_W(t, L): the mean of the stored history G = B / S_W(t, L)."""
        if observable != "e":
            raise TheoryError(f"coupling observable {observable!r} is not defined for the {self.label}")
        return means["G"]

    @property
    def label(self) -> str:
        strength = f" (potential {self.potential:g})" if self.action == "sine_gordon" else ""
        return self._with_phase(f"height model: {self.action.replace('_', ' ')}{strength}, {self.lattice} lattice, {self.flow} flow")

    @property
    def reference(self):
        from .height_model import HeightModelFlow
        return HeightModelFlow()


@dataclass(frozen=True)
class CausalDynamicalTriangulations(Theory):
    """Four-dimensional causal dynamical triangulations, spatial S^3 x time S^1 (theory/causal_dynamical_triangulations.py).

    S = -(kappa0 + 6 delta) N0 + kappa4 (N41 + N32) + delta (2 N41 + N32), with kappa4 tuned to the volume N41.
    delta: the bare anisotropy, fixed for a dataset (it names the data files, as n does for ``LoopModel``); kappa0
    is the bare coupling of an ensemble; there is no mass. flow: 'linear', the heat flow exp(-tau L) on the dual
    graph, with flow time tau. Geometry label n<N41>t<T> (e.g. n20000t80): N41 (4,1)-simplices and T slices; the
    infinite-volume coordinate is 1/N41.

    Observables and the histories they need (per configuration, Hutchinson estimates averaged over probe groups):
      'bulk'     P, Q: heat trace and Tr L exp(-tau L) per simplex of the blob (slabs with at least half the
                 largest slab 4-volume; the stalk excluded); the primary coupling.
      'uniform'  PU, QU: the same over all simplices.
    Both also read Z = 1/N4 per configuration, the exactly known zero-mode part of the trace per simplex.
    The coupling is g_GF^2 = (pi/18) (4 - 2 tau <Q> / <P>) from the correlated means; with the correction method
    ``ZeroModeNormalization`` the zero mode is subtracted first, P -> P - Z. Data files:
    cdt_d<delta>_<kappa0>_n<N41>t<T>_<flow>.bin, delta and kappa0 with two decimals (point written as p).
    """

    delta: float = 0.6
    topology: str = "S3xS1"
    flow: str = "linear"

    capabilities: ClassVar[frozenset[str]] = frozenset({"process", "infinite-volume", "joint"})
    dimension: ClassVar[int] = 4
    plot_labels: ClassVar[PlotLabels] = PlotLabels(r"\kappa_0", r"Bare coupling $\kappa_0$", "Gaussian end", False,
                                                   coupling_symbol=r"g_{\mathrm{GF}}^2", flow_time_symbol=r"\tau",
                                                   beta_symbol=r"\beta_{\mathrm{GF}}")
    histories: ClassVar[dict[str, tuple[str, ...]]] = {"bulk": ("P", "Q", "Z"), "uniform": ("PU", "QU", "Z")}
    flows: ClassVar[tuple[str, ...]] = ("linear",)

    def __post_init__(self) -> None:
        self._validate_phase()
        if isinstance(self.delta, bool) or not isinstance(self.delta, (int, float)) or not np.isfinite(self.delta):
            raise ConfigurationError("CausalDynamicalTriangulations delta must be a finite number")
        object.__setattr__(self, "delta", float(self.delta))
        if self.topology != "S3xS1":
            raise ConfigurationError("CausalDynamicalTriangulations topology must be 'S3xS1'")
        if self.flow != "linear":
            raise ConfigurationError("CausalDynamicalTriangulations flow must be 'linear'")

    @property
    def file_prefix(self) -> str:
        return f"cdt_d{decimal_label(self.delta, 2)}"

    @property
    def data_file_pattern(self) -> re.Pattern[str]:
        return re.compile(rf"^{re.escape(self.file_prefix)}_(?P<coupling>[^_]+)_(?P<volume>n\d+t\d+)_(?P<flow>[^_]+)\.bin$")

    def data_file_name(self, coupling: str, volume: str, flow: str) -> str:
        return f"{self.file_prefix}_{coupling}_{volume}_{flow}.bin"

    @property
    def corrections(self) -> tuple[type, ...]:
        from .causal_dynamical_triangulations import ZeroModeNormalization
        return (ZeroModeNormalization,)

    def coupling(self, observable: str, means, flow_times, correction=None):
        """g_GF^2 = (pi/18)(4 - 2 tau <Q>/<P>) from the correlated means of the histories (class docstring); with
        ``ZeroModeNormalization`` the trace is P - Z."""
        from .causal_dynamical_triangulations import ZeroModeNormalization
        times = np.asarray(flow_times, dtype=float)
        if observable == "bulk":
            trace, moment = means["P"], means["Q"]
        elif observable == "uniform":
            trace, moment = means["PU"], means["QU"]
        else:
            raise TheoryError(f"coupling observable {observable!r} is not defined for the {self.label}")
        if isinstance(correction, ZeroModeNormalization):
            trace = trace - means["Z"]
        elif correction is not None:
            raise TheoryError(f"{correction} is not a correction of the {self.label}")
        return (np.pi / 18.0) * (4.0 - 2.0 * times * moment / trace)

    @property
    def label(self) -> str:
        return self._with_phase(f"causal dynamical triangulations: delta = {self.delta:g}, {self.topology}, {self.flow} flow")

    @property
    def reference(self):
        from .causal_dynamical_triangulations import CausalDynamicalTriangulationsFlow
        return CausalDynamicalTriangulationsFlow()


_VOLUME = {
    2: re.compile(r"l(\d+)l(\d+)"),
    4: re.compile(r"l(\d+)l(\d+)l(\d+)t(\d+)"),
}


def parse_extents(volume: str, dimension: int) -> tuple[int, ...]:
    """Positive periodic extents of a geometry label: 'l32l32l32t64' (4D) or 'l1024l1024' (2D)."""
    pattern = _VOLUME.get(dimension)
    if pattern is None:
        raise ConfigurationError(f"no geometry syntax for {dimension} dimensions")
    match = pattern.fullmatch(volume)
    example = "l24l24l24t48" if dimension == 4 else "l1024l1024"
    if match is None:
        raise ConfigurationError(f"volume must have form {example}")
    extents = tuple(int(value) for value in match.groups())
    if any(value <= 0 for value in extents):
        raise ConfigurationError("volume extents must be positive")
    return extents
