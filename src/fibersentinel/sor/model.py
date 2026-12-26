"""Typed data model of a Telcordia SR-4731 (SOR) file.

Engineering units are used wherever the file stores scaled integers; times are
kept as the raw integer tick counts so that read -> write is loss-free.

Time conventions (verified against real instrument files):

* ``KeyEvent.t_*`` are **one-way** travel times in units of 100 ps, so
  ``distance = t * 1e-10 s * c / n_g``.
* ``FixedParams.sample_spacing_units`` are **one-way** times in units of 1e-14 s
  (10 fs): ``dx = units * 1e-14 s * c / n_g``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..units import C0

TIME_UNIT_S = 1e-10
SPACING_UNIT_S = 1e-14
DB_PER_COUNT = 1e-3

BUILD_CONDITIONS = {"BC": "as-built", "CC": "as-current", "RC": "as-repaired", "OT": "other"}


@dataclass
class GeneralParams:
    language: str = "EN"
    cable_id: str = ""
    fiber_id: str = ""
    fiber_type: int = 652
    nominal_wavelength_nm: int = 1550
    location_a: str = ""
    location_b: str = ""
    cable_code: str = ""
    build_condition: str = "CC"
    user_offset: int = 0
    user_offset_distance: int = 0
    operator: str = ""
    comments: str = ""


@dataclass
class SupplierParams:
    supplier: str = "FiberSentinel"
    otdr: str = "digital-twin"
    otdr_serial: str = ""
    module: str = ""
    module_serial: str = ""
    software: str = ""
    other: str = ""


@dataclass
class FixedParams:
    timestamp: int = 0
    distance_unit: str = "mt"
    wavelength_nm: float = 1550.0
    acquisition_offset: int = 0
    acquisition_offset_distance: int = 0
    pulse_widths_ns: list[int] = field(default_factory=lambda: [1000])
    sample_spacing_units: list[int] = field(default_factory=lambda: [0])
    num_data_points: list[int] = field(default_factory=lambda: [0])
    group_index: float = 1.4682
    backscatter_db: float = -81.5
    num_averages: int = 0
    averaging_time_s: float = 0.0
    acquisition_range_units: int = 0
    acquisition_range_distance: int = 0
    front_panel_offset: int = 0
    noise_floor_level: int = 65535
    noise_floor_scale: int = 0
    power_offset_first_point: int = 0
    loss_threshold_db: float = 0.05
    reflectance_threshold_db: float = -65.0
    eof_threshold_db: float = 5.0
    trace_type: str = "ST"
    window: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def pulse_width_ns(self) -> int:
        return self.pulse_widths_ns[0]

    @property
    def sample_spacing_s(self) -> float:
        return self.sample_spacing_units[0] * SPACING_UNIT_S

    @property
    def dx_m(self) -> float:
        """One-way fibre distance per sample [m]."""
        return self.sample_spacing_s * C0 / self.group_index


@dataclass
class KeyEvent:
    number: int
    t_event: int
    slope_db_km: float = 0.0
    loss_db: float = 0.0
    reflectance_db: float = 0.0
    type_code: str = "0F9999LS"
    t_end_prev: int = 0
    t_start: int = 0
    t_end: int = 0
    t_start_next: int = 0
    t_peak: int = 0
    comment: str = ""

    @property
    def is_reflective(self) -> bool:
        return self.type_code[:1] in ("1", "2")

    @property
    def is_end(self) -> bool:
        return self.type_code[1:2] == "E"

    def distance_m(self, n_group: float) -> float:
        return self.t_event * TIME_UNIT_S * C0 / n_group


@dataclass
class KeyEventTable:
    events: list[KeyEvent] = field(default_factory=list)
    total_loss_db: float = 0.0
    loss_start: int = 0
    loss_end: int = 0
    orl_db: float = 0.0
    orl_start: int = 0
    orl_end: int = 0


@dataclass
class DataPoints:
    """Raw 16-bit trace samples.  Larger raw value == lower power."""

    raw: np.ndarray
    scale_factor: int = 1000

    def y_db(self) -> np.ndarray:
        """One-way dB trace, lowest-power sample shifted to 0 (the most widely
        used convention; absolute level is not recoverable from the file)."""
        raw = self.raw.astype(np.float64)
        return (raw.max() - raw) * (self.scale_factor * 1e-6)


@dataclass
class RawBlock:
    """A block this library does not interpret (vendor extensions, LnkParams)."""

    name: str
    version: int
    payload: bytes


@dataclass
class SorFile:
    version: int = 200
    general: GeneralParams = field(default_factory=GeneralParams)
    supplier: SupplierParams = field(default_factory=SupplierParams)
    fixed: FixedParams = field(default_factory=FixedParams)
    events: KeyEventTable = field(default_factory=KeyEventTable)
    data: DataPoints = field(default_factory=lambda: DataPoints(np.zeros(0, np.uint16)))
    extra_blocks: list[RawBlock] = field(default_factory=list)
    crc_ok: bool | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def is_v2(self) -> bool:
        return self.version >= 200
