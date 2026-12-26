"""OTDR instrument model (acquisition settings and receiver imperfections)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument:
    """Acquisition settings and receiver model of a simulated OTDR.

    Parameters
    ----------
    wavelength_nm, pulse_width_ns, dx_m, range_m, n_group:
        Acquisition settings.  ``dx_m`` is the one-way fibre distance per sample.
    dynamic_range_db:
        One-way dB between the back-scatter level at the start of the fibre and
        the **RMS** noise level, *for these settings* (pulse width, averaging).
        Vendor "98 % dynamic range" figures are about 1.6 dB lower.
    saturation_db:
        Receiver saturation level relative to the launch power (round-trip dB).
        Reflections stronger than this are clipped (flat-topped).
    tail_fraction, tail_min_length_m, tail_pulse_factor:
        Receiver recovery tail: a fraction ``tail_fraction`` of the (clipped)
        optical energy is smeared exponentially over
        ``tail_min_length_m + tail_pulse_factor * pulse_length`` metres.  This
        produces realistic event/attenuation dead zones.
    noise_offset_sigma:
        0 (default) reproduces the zero-mean, clipped-at-the-digital-floor noise
        seen in real instrument files; a positive value adds a DC offset of
        that many sigmas (an "offset floor" instrument).
    averaging_s:
        Averaging time; only used to report the number of averages.
    x0_m:
        Distance of sample 0 (acquisition offset); sample ``k`` integrates the
        cell ``[x0 + (k-1/2) dx, x0 + (k+1/2) dx)``.
    header_backscatter_db:
        Backscatter coefficient written to the file header.  ``None`` uses the
        true value of the first fibre section (a perfectly calibrated unit);
        set e.g. ``-81.5`` to model the usual nominal-value mismatch.
    """

    wavelength_nm: float = 1550.0
    pulse_width_ns: float = 1000.0
    dx_m: float = 4.0
    range_m: float = 100_000.0
    dynamic_range_db: float = 33.0
    n_group: float = 1.4682
    saturation_db: float = -30.0
    tail_fraction: float = 3e-4
    tail_min_length_m: float = 3.0
    tail_pulse_factor: float = 0.5
    noise_offset_sigma: float = 0.0
    averaging_s: float = 30.0
    header_backscatter_db: float | None = None
    x0_m: float = 0.0

    def __post_init__(self) -> None:
        if self.pulse_width_ns <= 0 or self.dx_m <= 0 or self.range_m <= 10 * self.dx_m:
            raise ValueError("invalid pulse width, sample spacing or range")
        if not 1.0 < self.n_group < 2.0:
            raise ValueError("group index must be in (1, 2)")
        if not 0.0 <= self.tail_fraction < 0.1:
            raise ValueError("tail_fraction must be in [0, 0.1)")
        if self.noise_offset_sigma < 0 or self.dynamic_range_db <= 0:
            raise ValueError("invalid noise settings")

    @property
    def n_samples(self) -> int:
        return int(round(self.range_m / self.dx_m))
