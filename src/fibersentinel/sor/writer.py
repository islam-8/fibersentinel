"""Writer for Telcordia SR-4731 version 2.0 (SOR) files.

Only the 2.0 layout is emitted (every modern OTDR viewer reads it).  Blocks are
written in the order used by commercial instruments:
``GenParams, SupParams, FxdParams, KeyEvents, DataPts, <vendor blocks>, Cksum``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .crc import crc16_ccitt_false
from .errors import SorError
from .model import FixedParams, GeneralParams, KeyEventTable, SorFile, SupplierParams

_VERSION = 200


def _s(text: str) -> bytes:
    if "\x00" in text:
        raise SorError("strings must not contain NUL characters")
    return text.encode("utf-8") + b"\x00"


def _fixed(text: str, n: int, what: str) -> bytes:
    b = text.encode("ascii", "replace")
    if len(b) != n:
        raise SorError(f"{what} must be exactly {n} ASCII characters, got {text!r}")
    return b


def _u(value: int, n: int, what: str) -> bytes:
    v = int(value)
    if not 0 <= v < (1 << (8 * n)):
        raise SorError(f"{what}={v} does not fit an unsigned {8 * n}-bit field")
    return v.to_bytes(n, "little")


def _i(value: int, n: int, what: str) -> bytes:
    v = int(value)
    lim = 1 << (8 * n - 1)
    if not -lim <= v < lim:
        raise SorError(f"{what}={v} does not fit a signed {8 * n}-bit field")
    return v.to_bytes(n, "little", signed=True)


def _gen(g: GeneralParams) -> bytes:
    return (
        b"GenParams\x00"
        + _fixed(g.language, 2, "language")
        + _s(g.cable_id)
        + _s(g.fiber_id)
        + _u(g.fiber_type, 2, "fiber_type")
        + _u(g.nominal_wavelength_nm, 2, "nominal wavelength")
        + _s(g.location_a)
        + _s(g.location_b)
        + _s(g.cable_code)
        + _fixed(g.build_condition, 2, "build condition")
        + _i(g.user_offset, 4, "user offset")
        + _i(g.user_offset_distance, 4, "user offset distance")
        + _s(g.operator)
        + _s(g.comments)
    )


def _sup(p: SupplierParams) -> bytes:
    return b"SupParams\x00" + b"".join(
        _s(x) for x in (p.supplier, p.otdr, p.otdr_serial, p.module, p.module_serial, p.software, p.other)
    )


def _fxd(f: FixedParams) -> bytes:
    n = len(f.pulse_widths_ns)
    if not (n == len(f.sample_spacing_units) == len(f.num_data_points)) or n < 1:
        raise SorError("pulse-width, spacing and point-count lists must have equal length")
    out = b"FxdParams\x00"
    out += _u(f.timestamp, 4, "timestamp")
    out += _fixed(f.distance_unit, 2, "distance unit")
    out += _u(round(f.wavelength_nm * 10), 2, "wavelength")
    out += _i(f.acquisition_offset, 4, "acquisition offset")
    out += _i(f.acquisition_offset_distance, 4, "acquisition offset distance")
    out += _u(n, 2, "pulse width count")
    out += b"".join(_u(v, 2, "pulse width") for v in f.pulse_widths_ns)
    out += b"".join(_u(v, 4, "sample spacing") for v in f.sample_spacing_units)
    out += b"".join(_u(v, 4, "data point count") for v in f.num_data_points)
    out += _u(round(f.group_index * 1e5), 4, "group index")
    out += _u(round(-f.backscatter_db * 10), 2, "backscatter coefficient")
    out += _u(f.num_averages, 4, "number of averages")
    out += _u(round(f.averaging_time_s * 10), 2, "averaging time")
    out += _u(f.acquisition_range_units, 4, "acquisition range")
    out += _i(f.acquisition_range_distance, 4, "acquisition range distance")
    out += _i(f.front_panel_offset, 4, "front panel offset")
    out += _u(f.noise_floor_level, 2, "noise floor level")
    out += _i(f.noise_floor_scale, 2, "noise floor scale")
    out += _u(f.power_offset_first_point, 2, "power offset")
    out += _u(round(f.loss_threshold_db * 1000), 2, "loss threshold")
    out += _u(round(-f.reflectance_threshold_db * 1000), 2, "reflectance threshold")
    out += _u(round(f.eof_threshold_db * 1000), 2, "end-of-fibre threshold")
    out += _fixed(f.trace_type, 2, "trace type")
    out += b"".join(_i(v, 4, "window") for v in f.window)
    return out


def _events(t: KeyEventTable) -> bytes:
    out = b"KeyEvents\x00" + _u(len(t.events), 2, "event count")
    for ev in t.events:
        out += _u(ev.number, 2, "event number")
        out += _u(ev.t_event, 4, "event time")
        out += _i(round(ev.slope_db_km * 1000), 2, "slope")
        out += _i(round(ev.loss_db * 1000), 2, "event loss")
        out += _i(round(ev.reflectance_db * 1000), 4, "reflectance")
        out += _fixed(ev.type_code, 8, "event type")
        out += _u(ev.t_end_prev, 4, "end of previous")
        out += _u(ev.t_start, 4, "start of event")
        out += _u(ev.t_end, 4, "end of event")
        out += _u(ev.t_start_next, 4, "start of next")
        out += _u(ev.t_peak, 4, "peak position")
        out += _s(ev.comment)
    out += _i(round(t.total_loss_db * 1000), 4, "total loss")
    out += _i(t.loss_start, 4, "loss start")
    out += _u(t.loss_end, 4, "loss end")
    out += _u(round(t.orl_db * 1000), 2, "ORL")
    out += _i(t.orl_start, 4, "ORL start")
    out += _u(t.orl_end, 4, "ORL end")
    return out


def _data(raw: np.ndarray, scale_factor: int) -> bytes:
    raw = np.asarray(raw)
    if raw.ndim != 1 or raw.size < 16:
        raise SorError("trace must be a 1-D array of at least 16 samples")
    n = raw.size
    return (
        b"DataPts\x00"
        + _u(n, 4, "point count")
        + _u(1, 2, "scale factor count")
        + _u(n, 4, "point count")
        + _u(scale_factor, 2, "scale factor")
        + raw.astype("<u2").tobytes()
    )


def write_sor_bytes(sor: SorFile) -> bytes:
    """Serialise *sor* as an SR-4731 v2.0 byte string (with valid CRC)."""
    fixed = sor.fixed
    if fixed.num_data_points[0] != sor.data.raw.size:
        raise SorError(
            f"FxdParams declares {fixed.num_data_points[0]} points but the trace has {sor.data.raw.size}"
        )
    blocks: list[tuple[str, int, bytes]] = [
        ("GenParams", _VERSION, _gen(sor.general)),
        ("SupParams", _VERSION, _sup(sor.supplier)),
        ("FxdParams", _VERSION, _fxd(fixed)),
        ("KeyEvents", _VERSION, _events(sor.events)),
        ("DataPts", _VERSION, _data(sor.data.raw, sor.data.scale_factor)),
    ]
    for rb in sor.extra_blocks:
        if rb.name in ("Map", "Cksum"):
            continue
        blocks.append((rb.name, rb.version, rb.payload))
    blocks.append(("Cksum", _VERSION, b"Cksum\x00" + b"\x00\x00"))

    entries = b"".join(_s(name) + _u(ver, 2, "block version") + _u(len(body), 4, "block size")
                       for name, ver, body in blocks)
    map_size = 4 + 2 + 4 + 2 + len(entries)
    head = b"Map\x00" + _u(_VERSION, 2, "version") + _u(map_size, 4, "map size")
    head += _u(len(blocks) + 1, 2, "block count") + entries
    assert len(head) == map_size
    body = head + b"".join(b[2] for b in blocks[:-1]) + blocks[-1][2][:-2]
    return body + _u(crc16_ccitt_false(body), 2, "crc")


def write_sor(sor: SorFile, path: str | os.PathLike[str]) -> Path:
    """Write *sor* to *path* and return the path."""
    p = Path(path)
    p.write_bytes(write_sor_bytes(sor))
    return p
