"""Shared result and evidence values for tree-level corrections."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Protocol, runtime_checkable

import numpy as np


class TreeLevelCorrectionError(ValueError):
    """Raised when a tree-level correction is undefined for a request."""


@dataclass(frozen=True)
class LatticeGeometry:
    """Positive periodic lattice extents parsed from canonical syntax.

    Four extents, 'l24l24l24t48', for a four-dimensional gauge lattice; two, 'l1024l1024', for a
    two-dimensional lattice; one, 'n20000t80', for a causal triangulation with N41 = 20000 (4,1)-simplices
    and T = 80 slices, whose single extent N41 makes 1/N41 the infinite-volume coordinate
    (theory/systems.py, CausalDynamicalTriangulations). Gauge-theory corrections require four (they check it themselves).
    """

    extents: tuple[int, ...]

    @classmethod
    def parse(cls, volume: str) -> LatticeGeometry:
        match = re.fullmatch(r"l(\d+)l(\d+)l(\d+)t(\d+)", volume) or re.fullmatch(r"l(\d+)l(\d+)", volume)
        triangulation = re.fullmatch(r"n(\d+)t(\d+)", volume) if match is None else None
        if triangulation is not None:
            if any(int(value) <= 0 for value in triangulation.groups()):
                raise TreeLevelCorrectionError("volume must contain positive extents")
            return cls(extents=(int(triangulation.group(1)),))
        if match is None:
            raise TreeLevelCorrectionError(
                "volume must have form l24l24l24t48"
            )
        extents = tuple(int(value) for value in match.groups())
        if any(value <= 0 for value in extents):
            raise TreeLevelCorrectionError(
                "volume must contain positive extents"
            )
        return cls(extents=extents)

    @property
    def spatial(self) -> tuple[int, ...]:
        """Spatial extents: the first three of a four-dimensional lattice, all of a two-dimensional one."""
        return self.extents[:-1] if len(self.extents) == 4 else self.extents

    @property
    def cubic_size(self) -> int | None:
        """The common spatial extent, or None when the spatial extents differ."""
        return self.spatial[0] if len(set(self.spatial)) == 1 else None

    @classmethod
    def parse_four_dimensional(cls, volume: str) -> LatticeGeometry:
        """Parse a gauge-lattice geometry; a two-dimensional label is rejected."""
        geometry = cls.parse(volume)
        if len(geometry.extents) != 4:
            raise TreeLevelCorrectionError("volume must have form l24l24l24t48")
        return geometry


@dataclass(frozen=True)
class CorrectionEvidence:
    """Identity, authority, and applicability of an applied correction."""

    method: str
    source: str
    volume: str
    flow_action: str | None
    gauge_action: str | None
    energy_density_operator: str | None
    flow_time_units: str
    interpolation_spacing: float | None
    validity_domain: str | None = None
    numerical_tolerance: float | None = None
    implementation_notes: tuple[str, ...] = ()

    @property
    def report_description(self) -> str:
        details = [f"source: {self.source}"]
        if self.flow_action is not None:
            details.append(f"flow: {self.flow_action}")
        if self.gauge_action is not None:
            details.append(f"gauge action: {self.gauge_action}")
        if self.energy_density_operator is not None:
            details.append(f"energy: {self.energy_density_operator}")
        if self.validity_domain is not None:
            details.append(f"domain: {self.validity_domain}")
        if self.numerical_tolerance is not None:
            details.append(
                f"numerical tolerance: {self.numerical_tolerance:.3g}"
            )
        if self.implementation_notes:
            details.append(
                "implementation: " + ", ".join(self.implementation_notes)
            )
        return f"{self.method} [{'; '.join(details)}]"


@dataclass(frozen=True)
class CorrectionEstimate:
    """A correction factor minus one and the evidence supporting it."""

    delta: np.ndarray
    evidence: CorrectionEvidence


@dataclass(frozen=True)
class CorrectionRequest:
    """Scientific inputs needed by a correction method."""

    flow_times: tuple[float, ...]
    volume: str
    flow_action: str
    gauge_action: str
    energy_density_operator: str


@dataclass(frozen=True)
class RawCoupling:
    """No finite-lattice normalization: the coupling as defined in infinite volume.

    The explicit choice for theories whose finite-volume behaviour is handled by the
    infinite-volume stage and not by a tree-level factor (e.g. the XY model).
    """

    def estimate(self, request: CorrectionRequest) -> CorrectionEstimate:
        return CorrectionEstimate(
            delta=np.zeros(len(request.flow_times)),
            evidence=CorrectionEvidence(
                method="raw coupling", source="no finite-lattice normalization applied",
                volume=request.volume, flow_action=request.flow_action,
                gauge_action=request.gauge_action or None,
                energy_density_operator=request.energy_density_operator,
                flow_time_units="lattice", interpolation_spacing=None,
            ),
        )

    def __str__(self) -> str:
        return "raw coupling (no finite-lattice normalization)"


@runtime_checkable
class CorrectionMethod(Protocol):
    """Interface implemented by finite-lattice correction methods."""

    def estimate(self, request: CorrectionRequest) -> CorrectionEstimate:
        """Return a correction and its applicability evidence."""
