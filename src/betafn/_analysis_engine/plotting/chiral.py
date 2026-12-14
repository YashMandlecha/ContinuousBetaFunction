"""Mass-fit diagnostics, including beta derived from fitted coupling curves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from betafn._analysis_engine.core.errors import PlottingError
from ..stages.chiral import ChiralResult
from ._limits import _LimitFitPlot

if TYPE_CHECKING:
    from ..coupling import RunningCoupling


@dataclass(frozen=True, kw_only=True)
class _ChiralMassPlot(_LimitFitPlot):
    def result(self, coupling: RunningCoupling) -> ChiralResult:
        result = self.source if self.source is not None else coupling.chiral_result
        if not isinstance(result, ChiralResult):
            raise PlottingError("call coupling.extrapolate_chiral(...) successfully before plotting chiral diagnostics")
        return result


@dataclass(frozen=True, kw_only=True)
class ChiralCouplingVsMass(_ChiralMassPlot):
    """One mass-fit figure per bare coupling and geometry, three times by default."""

    default_ylabel: ClassVar[str] = r"$g_{\mathrm{GF}}^2$"


@dataclass(frozen=True, kw_only=True)
class ChiralBetaVsMass(_ChiralMassPlot):
    """Differentiate coupling-fit coefficients and inputs; never fit beta."""

    derived_beta: ClassVar[bool] = True
    default_ylabel: ClassVar[str] = r"$\beta_{\mathrm{GF}}(g_{\mathrm{GF}}^2)$"
