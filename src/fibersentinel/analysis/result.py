"""Result types of the trace analyser."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class EventKind(str, Enum):
    LAUNCH = "launch"
    REFLECTIVE = "reflective"
    NON_REFLECTIVE = "non_reflective"
    END_REFLECTIVE = "end_reflective"
    END_NON_REFLECTIVE = "end_non_reflective"

    @property
    def is_end(self) -> bool:
        return self in (EventKind.END_REFLECTIVE, EventKind.END_NON_REFLECTIVE)


# flag vocabulary -----------------------------------------------------------
GAINER = "GAINER"  # negative apparent loss (back-scatter step); needs bidirectional average
GHOST = "GHOST"  # multiple-reflection echo, not a physical element
SATURATED = "SATURATED"  # receiver clipped: reflectance is a lower bound on |R|
BEYOND_DR = "BEYOND_DR"  # located where the back-scatter is below the noise
LOW_CONFIDENCE = "LOW_CONFIDENCE"  # loss estimate rests on very short fit segments
UNRESOLVED = "UNRESOLVED"  # closer than one pulse length to a neighbour
AFTER_END = "AFTER_END"  # beyond the far end of the fibre (artefact)


@dataclass
class Event:
    index: int
    kind: EventKind
    position_m: float
    position_sigma_m: float
    loss_db: float | None
    loss_sigma_db: float | None
    reflectance_db: float | None
    slope_before_db_km: float | None
    snr_db: float | None
    footprint_m: tuple[float, float]
    flags: tuple[str, ...] = ()

    @property
    def is_reflective(self) -> bool:
        return self.kind in (EventKind.REFLECTIVE, EventKind.END_REFLECTIVE) or (
            self.kind == EventKind.LAUNCH and self.reflectance_db is not None
        )

    @property
    def significance(self) -> float | None:
        if self.loss_db is None or not self.loss_sigma_db:
            return None
        return abs(self.loss_db) / self.loss_sigma_db

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["flags"] = list(self.flags)
        d["footprint_m"] = list(self.footprint_m)
        return _clean(d)


@dataclass
class Segment:
    start_m: float
    end_m: float
    slope_db_km: float
    slope_sigma_db_km: float
    n_points: int
    chi2_red: float

    def to_dict(self) -> dict[str, Any]:
        return _clean(asdict(self))


@dataclass
class NoiseInfo:
    floor: float  # linear (relative to the trace maximum)
    sigma: float
    has_floor: bool
    floor_start_m: float | None
    clipped_fraction: float


@dataclass
class AnalysisResult:
    events: list[Event]
    segments: list[Segment]
    ignored: list[Event]  # ghosts / artefacts beyond the end
    noise: NoiseInfo
    end_position_m: float | None
    noise_limited: bool
    measurable_end_m: float
    total_loss_db: float | None
    attenuation_db_km: float | None
    dynamic_range_db: float | None
    orl_db: float | None
    start_level_db: float | None
    warnings: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _clean(
            {
                "meta": self.meta,
                "end_position_m": self.end_position_m,
                "noise_limited": self.noise_limited,
                "measurable_end_m": self.measurable_end_m,
                "total_loss_db": self.total_loss_db,
                "attenuation_db_km": self.attenuation_db_km,
                "dynamic_range_db": self.dynamic_range_db,
                "orl_db": self.orl_db,
                "noise": asdict(self.noise),
                "events": [e.to_dict() for e in self.events],
                "segments": [s.to_dict() for s in self.segments],
                "ignored": [e.to_dict() for e in self.ignored],
                "warnings": list(self.warnings),
            }
        )


def _clean(obj: Any) -> Any:
    """Make a structure JSON-safe (NaN/inf -> None, numpy scalars -> python)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item"):
        return _clean(obj.item())
    return obj
