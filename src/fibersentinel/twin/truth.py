"""Ground-truth records produced alongside every simulated trace."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TruthEvent:
    index: int
    kind: str  # launch | connector | fusion_splice | mechanical_splice | bend | end
    position_m: float
    loss_db: float | None  # true one-way insertion loss (None for the end)
    apparent_loss_db: float | None  # what a perfect OTDR displays (includes back-scatter step)
    reflectance_db: float | None
    saturated: bool
    snr_db: float  # one-way SNR of the back-scatter just before the event
    in_range: bool
    label: str = ""

    @property
    def is_reflective(self) -> bool:
        return self.reflectance_db is not None

    @property
    def is_end(self) -> bool:
        return self.kind == "end"


@dataclass
class TruthGhost:
    position_m: float
    level_db: float  # round-trip dB relative to the launch power
    parents: tuple[int, int]  # indices (into GroundTruth.events) of the two reflectors


@dataclass
class TruthSegment:
    start_m: float
    end_m: float | None
    atten_db_km: float
    backscatter_db: float


@dataclass
class GroundTruth:
    events: list[TruthEvent]
    ghosts: list[TruthGhost]
    segments: list[TruthSegment]
    wavelength_nm: float
    pulse_width_ns: float
    pulse_length_m: float
    dx_m: float
    n_group: float
    end_position_m: float | None
    sigma: float  # RMS noise, linear power relative to launch power
    start_level: float  # back-scatter level at fibre start, linear rel. to launch
    dynamic_range_db: float
    orl_db: float  # true optical return loss of the fibre (launch & ghosts excluded)
    total_loss_db: float  # one-way, launch to far end (fibre + events)
    saturation_level: float
    meta: dict[str, float | str] = field(default_factory=dict)

    def real_events(self) -> list[TruthEvent]:
        """Events excluding the launch connector."""
        return [e for e in self.events if e.kind != "launch"]
