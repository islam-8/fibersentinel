"""In-memory representation of an OTDR trace."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .units import pulse_length_m


@dataclass
class Trace:
    """A single-wavelength, single-direction OTDR acquisition.

    Attributes
    ----------
    y_db:
        Trace level in one-way dB (``5*log10(P)``); the absolute offset is
        arbitrary (SOR files do not preserve it), only differences matter.
    dx_m:
        Sample spacing expressed as fibre distance (one-way) in metres.
    wavelength_nm, pulse_width_ns, n_group:
        Acquisition settings.
    backscatter_db:
        Backscatter coefficient ``K`` (round-trip, 1 ns reference), e.g. -81.5.
    x0_m:
        Distance of sample 0 (normally 0).
    """

    y_db: np.ndarray
    dx_m: float
    wavelength_nm: float
    pulse_width_ns: float
    n_group: float
    backscatter_db: float = -81.5
    averaging_s: float = 0.0
    n_averages: int = 0
    x0_m: float = 0.0
    label: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.y_db = np.ascontiguousarray(self.y_db, dtype=np.float64)
        if self.y_db.ndim != 1 or self.y_db.size < 16:
            raise ValueError("trace must be a 1-D array with at least 16 samples")
        if not np.all(np.isfinite(self.y_db)):
            raise ValueError("trace contains non-finite samples")
        if self.dx_m <= 0 or self.pulse_width_ns <= 0 or self.n_group <= 1.0:
            raise ValueError("invalid acquisition settings (dx, pulse width or index)")

    @property
    def n(self) -> int:
        return int(self.y_db.size)

    @property
    def x_m(self) -> np.ndarray:
        """Distance of each sample [m]."""
        return self.x0_m + self.dx_m * np.arange(self.n)

    @property
    def pulse_length_m(self) -> float:
        """Resolution-cell length ``v_g W / 2`` [m]."""
        return pulse_length_m(self.pulse_width_ns, self.n_group)

    @property
    def range_m(self) -> float:
        return self.dx_m * self.n

    def linear(self) -> np.ndarray:
        """Linear power relative to the largest sample (max == 1.0)."""
        return 10.0 ** ((self.y_db - self.y_db.max()) / 5.0)
