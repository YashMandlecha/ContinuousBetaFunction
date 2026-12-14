"""Independent volume-limit diagnostic figures at each bare coupling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from betafn._analysis_engine.core.errors import PlottingError
from ..stages.iv import DISPLAY_MODES, InfiniteVolumeResult, display_mode
from ._limits import _LimitFitPlot

if TYPE_CHECKING:
    from ..coupling import RunningCoupling


@dataclass(frozen=True, kw_only=True)
class _InfiniteVolumePlot(_LimitFitPlot):
    """For a pooled result, ``pooling`` ('pooled', 'unpooled' or 'both'; None = the infinite-volume
    configuration's ``display``) selects the pooled fit (the value used downstream), each coupling's
    own fit, or both. Pooling changes the line and its intercept, not the data points."""

    pooling: str | None = None
    coordinate_power: ClassVar[int] = 4
    default_xlabel: ClassVar[str] = r"$(a/L)^4$"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.pooling is not None and self.pooling not in DISPLAY_MODES:
            raise PlottingError(f"pooling must be one of {DISPLAY_MODES} or None")

    def display_mode(self, result: InfiniteVolumeResult) -> str:
        return display_mode(result, self.pooling)

    def axis(self, result: InfiniteVolumeResult) -> tuple[int, str]:
        """The leading finite-volume power of the fitted model: (a/L)^4 for the gauge default.

        A constant model has no such power; the axis is then (a/L)^d for a d-dimensional lattice.
        """
        from ..stages.tree_level import LatticeGeometry
        powers = [p for p in (*result.configuration.model.powers, *result.configuration.model.log_powers) if p > 0]
        if powers:
            power = min(powers)
        else:
            power = len(LatticeGeometry.parse(result.trajectories[0].channels[0].sources[0].volume).extents)
        return power, (r"$a/L$" if power == 1 else rf"$(a/L)^{{{power}}}$")

    def pooled_fits(self, result: InfiniteVolumeResult, bare, channel, times, cache: dict) -> dict:
        """{time: PolynomialCurve} of the pooled (intercept, slope) of one channel; empty when unpooled.

        Pooled moments come from the figures' numpy route (fv_pooling._pooled, tested against the
        stage), as gvars correlated across the requested times for the flow derivative."""
        import gvar as gv
        import numpy as np
        from ..fitting.polynomial import PolynomialCurve
        from .fv_pooling import _Layout, _pooled
        config = result.configuration.pooling
        if config is None or result.pooling is None:
            return {}
        volumes = tuple(key.volume for key in channel.sources)
        members = sorted(((t.key.identity[0], c) for t in result.trajectories for c in t.channels
                          if (c.flow, c.observable) == (channel.flow, channel.observable)
                          and tuple(key.volume for key in c.sources) == volumes), key=lambda item: item[0])
        if len(members) < config.minimum_couplings:
            return {}
        common = set.intersection(*({item.flow_time for item in c.fits} for _, c in members))
        times = tuple(sorted(t for t in times if t in common))
        if not times:
            return {}
        key = (channel.flow, channel.observable, volumes, times)
        if key not in cache:
            layout = _Layout(channel.flow, channel.observable, volumes, *map(tuple, zip(*members)))
            cache[key] = (layout.bares, _pooled(config, layout, times))
        bares, pooled = cache[key]
        b = bares.index(bare)
        T = len(times)
        mean = np.ravel(np.stack([pooled.g[b], pooled.s[b]], 1))
        covariance = np.zeros((2*T, 2*T))
        for i, a in enumerate(("g", "s")):
            for j, c in enumerate(("g", "s")):
                covariance[i::2, j::2] = pooled.block(a, c, b, b)
        coefficients = gv.gvar(mean, (covariance + covariance.T)/2)
        fits = {item.flow_time: item.fit for item in channel.fits}
        return {t: PolynomialCurve(fits[t].model, fits[t].coordinates, fits[t].values,
                                   (coefficients[2*i], coefficients[2*i + 1])) for i, t in enumerate(times)}

    def result(self, coupling: RunningCoupling) -> InfiniteVolumeResult:
        result = self.source if self.source is not None else coupling.infinite_volume_result
        if not isinstance(result, InfiniteVolumeResult):
            raise PlottingError("call coupling.extrapolate_infinite_volume(...) successfully before plotting volume diagnostics")
        if self.volumes is not None:
            raise PlottingError("select volumes on InfiniteVolumeExtrapolation; the diagnostic shows the fitted volume set")
        return result


@dataclass(frozen=True, kw_only=True)
class InfiniteVolumeCouplingVsInverseVolume(_InfiniteVolumePlot):
    """g² versus (a/L)^4, one figure per bare coupling; at most three times by default."""

    default_ylabel: ClassVar[str] = r"$g_{\mathrm{GF}}^2$"


@dataclass(frozen=True, kw_only=True)
class InfiniteVolumeBetaVsInverseVolume(_InfiniteVolumePlot):
    """beta derived from coupling polynomials; no independent beta fit."""

    derived_beta: ClassVar[bool] = True
    default_ylabel: ClassVar[str] = r"$\beta_{\mathrm{GF}}(g_{\mathrm{GF}}^2)$"
