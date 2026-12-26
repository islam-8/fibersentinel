"""Conversion between :class:`~fibersentinel.trace.Trace` and :class:`SorFile`."""

from __future__ import annotations

import numpy as np

from ..trace import Trace
from ..units import C0
from .errors import SorError, SorFormatError
from .model import (
    SPACING_UNIT_S,
    TIME_UNIT_S,
    DataPoints,
    FixedParams,
    GeneralParams,
    KeyEventTable,
    SorFile,
    SupplierParams,
)

_COUNT_DB = 1e-3  # one raw count == 0.001 dB (scale factor 1000)


def sor_to_trace(sor: SorFile, label: str = "") -> Trace:
    """Build a :class:`Trace` from a parsed file.

    The absolute power offset is not stored in SOR files, so the lowest-power
    sample is mapped to 0 dB (the convention used by most viewers).  Everything
    downstream is offset-invariant.
    """
    fx = sor.fixed
    if fx.pulse_width_ns <= 0:
        raise SorFormatError("FxdParams: pulse width must be positive")
    try:
        return Trace(
            y_db=sor.data.y_db(),
            dx_m=fx.dx_m,
            wavelength_nm=fx.wavelength_nm,
            pulse_width_ns=float(fx.pulse_width_ns),
            n_group=fx.group_index,
            backscatter_db=fx.backscatter_db,
            averaging_s=fx.averaging_time_s,
            n_averages=fx.num_averages,
            label=label or sor.general.cable_id,
            meta={
                "supplier": sor.supplier.supplier,
                "otdr": sor.supplier.otdr,
                "timestamp": fx.timestamp,
                "sor_version": sor.version,
                "crc_ok": sor.crc_ok,
                "instrument_events": len(sor.events.events),
                "fiber_id": sor.general.fiber_id,
            },
        )
    except ValueError as exc:  # invalid acquisition settings
        raise SorFormatError(f"cannot build a trace from this file: {exc}") from exc


def trace_to_sor(
    trace: Trace,
    *,
    events: KeyEventTable | None = None,
    general: GeneralParams | None = None,
    supplier: SupplierParams | None = None,
    timestamp: int = 0,
    loss_threshold_db: float = 0.05,
    reflectance_threshold_db: float = -65.0,
    eof_threshold_db: float = 5.0,
    trace_type: str = "ST",
) -> SorFile:
    """Build a :class:`SorFile` (v2.0) from a trace and an optional event table."""
    if not 1 <= round(trace.pulse_width_ns) <= 65535:
        raise SorError("pulse width must be 1..65535 ns to fit the SOR format")
    spacing_units = round(trace.dx_m * trace.n_group / C0 / SPACING_UNIT_S)
    if not 1 <= spacing_units < 2**32:
        raise SorError("sample spacing does not fit the SOR format")
    y = trace.y_db
    raw = np.clip(np.rint((y.max() - y) / _COUNT_DB), 0, 65535).astype(np.uint16)
    range_units = round(trace.n * trace.dx_m * trace.n_group / C0 / TIME_UNIT_S)

    fixed = FixedParams(
        timestamp=int(timestamp),
        distance_unit="mt",
        wavelength_nm=round(trace.wavelength_nm * 10) / 10.0,
        pulse_widths_ns=[round(trace.pulse_width_ns)],
        sample_spacing_units=[spacing_units],
        num_data_points=[trace.n],
        group_index=round(trace.n_group * 1e5) / 1e5,
        backscatter_db=round(trace.backscatter_db * 10) / 10.0,
        num_averages=int(trace.n_averages),
        averaging_time_s=round(trace.averaging_s * 10) / 10.0,
        acquisition_range_units=range_units,
        loss_threshold_db=loss_threshold_db,
        reflectance_threshold_db=reflectance_threshold_db,
        eof_threshold_db=eof_threshold_db,
        trace_type=trace_type,
    )
    gen = general or GeneralParams(
        cable_id=trace.label[:60],
        nominal_wavelength_nm=round(trace.wavelength_nm),
    )
    return SorFile(
        version=200,
        general=gen,
        supplier=supplier or SupplierParams(),
        fixed=fixed,
        events=events or KeyEventTable(),
        data=DataPoints(raw=raw, scale_factor=1000),
    )
