"""Hardened reader for Telcordia SR-4731 (SOR) OTDR files.

Supports the Bellcore 1.x layout (no ``Map`` tag, no per-block name headers)
and the 2.x layout.  Unknown blocks (vendor extensions, ``LnkParams``) are kept
verbatim in :attr:`SorFile.extra_blocks`.

Robustness contract: *any* byte string either yields a :class:`SorFile` or
raises a :class:`~fibersentinel.sor.errors.SorError` subclass -- no other
exception type, no unbounded allocation.  This is enforced by the fuzz tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .crc import crc16_ccitt_false
from .errors import SorChecksumError, SorFormatError, SorUnsupportedError
from .model import (
    DataPoints,
    FixedParams,
    GeneralParams,
    KeyEvent,
    KeyEventTable,
    RawBlock,
    SorFile,
    SupplierParams,
)

_KNOWN = ("GenParams", "SupParams", "FxdParams", "KeyEvents", "DataPts", "Cksum")
_MAX_EVENTS = 20_000


class _Cursor:
    """Bounds-checked little-endian reader over ``buf[start:end]``."""

    def __init__(self, buf: bytes, start: int, end: int, what: str) -> None:
        self.buf, self.pos, self.end, self.what = buf, start, end, what

    def remaining(self) -> int:
        return self.end - self.pos

    def raw(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.end:
            raise SorFormatError(f"{self.what}: read of {n} bytes runs past end of block")
        out = self.buf[self.pos : self.pos + n]
        self.pos += n
        return out

    def u(self, n: int) -> int:
        return int.from_bytes(self.raw(n), "little", signed=False)

    def s(self, n: int) -> int:
        return int.from_bytes(self.raw(n), "little", signed=True)

    def cstr(self) -> str:
        nul = self.buf.find(b"\x00", self.pos, self.end)
        if nul < 0:
            raise SorFormatError(f"{self.what}: unterminated string")
        out = self.buf[self.pos : nul]
        self.pos = nul + 1
        return _decode(out)

    def fixed_str(self, n: int) -> str:
        return _decode(self.raw(n))


def _decode(b: bytes) -> str:
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("latin-1")


@dataclass
class _Entry:
    name: str
    version: int
    size: int
    start: int = 0


def read_sor(
    source: bytes | bytearray | memoryview | str | os.PathLike[str],
    *,
    on_bad_crc: str = "raise",
) -> SorFile:
    """Parse a SOR file.

    Parameters
    ----------
    source:
        File path or the raw bytes.
    on_bad_crc:
        ``"raise"`` (default) raises :class:`SorChecksumError` on mismatch,
        ``"warn"`` records a warning, ``"ignore"`` skips verification.
    """
    if on_bad_crc not in ("raise", "warn", "ignore"):
        raise ValueError("on_bad_crc must be 'raise', 'warn' or 'ignore'")
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        data = Path(source).read_bytes()
    if len(data) < 24:
        raise SorFormatError("file too short to be a SOR file")

    sor = SorFile()
    v2 = data[:4] == b"Map\x00"
    cur = _Cursor(data, 4 if v2 else 0, len(data), "Map block")
    sor.version = cur.u(2)
    map_size = cur.u(4)
    n_blocks = cur.u(2)
    if n_blocks < 2 or not (cur.pos <= map_size <= len(data)):
        raise SorFormatError("implausible Map block (block count or size)")
    if v2 != (sor.version >= 200):
        sor.warnings.append(f"Map tag/version mismatch (version={sor.version}, tag={v2})")

    entries: list[_Entry] = []
    for _ in range(n_blocks - 1):
        name = cur.cstr()
        entries.append(_Entry(name=name, version=cur.u(2), size=cur.u(4)))
    pos = map_size
    for e in entries:
        e.start = pos
        pos += e.size
    if pos > len(data):
        raise SorFormatError("Map block declares blocks extending past end of file")
    if pos < len(data):
        sor.warnings.append(f"{len(data) - pos} trailing bytes after last block")

    by_name: dict[str, _Entry] = {}
    for e in entries:
        if e.name in _KNOWN and e.name in by_name:
            raise SorFormatError(f"duplicate {e.name} block")
        by_name[e.name] = e
    for required in ("FxdParams", "DataPts"):
        if required not in by_name:
            raise SorFormatError(f"mandatory block {required} is missing")

    def cursor_for(e: _Entry) -> _Cursor:
        c = _Cursor(data, e.start, e.start + e.size, e.name)
        if v2:
            tag = c.raw(len(e.name) + 1)
            if tag != e.name.encode("latin-1", "replace") + b"\x00":
                raise SorFormatError(f"{e.name}: block header tag mismatch")
        return c

    if "GenParams" in by_name:
        sor.general = _parse_gen(cursor_for(by_name["GenParams"]), v2)
    else:
        sor.warnings.append("GenParams block missing; defaults used")
    if "SupParams" in by_name:
        sor.supplier = _parse_sup(cursor_for(by_name["SupParams"]))
    sor.fixed = _parse_fxd(cursor_for(by_name["FxdParams"]), v2)
    if "KeyEvents" in by_name:
        sor.events = _parse_events(cursor_for(by_name["KeyEvents"]), v2)
    sor.data = _parse_data(cursor_for(by_name["DataPts"]))
    if sor.data.raw.size != sor.fixed.num_data_points[0]:
        sor.warnings.append(
            f"DataPts holds {sor.data.raw.size} samples but FxdParams declares "
            f"{sor.fixed.num_data_points[0]}"
        )

    for e in entries:
        if e.name not in _KNOWN:
            sor.extra_blocks.append(RawBlock(e.name, e.version, data[e.start : e.start + e.size]))

    if "Cksum" in by_name and on_bad_crc != "ignore":
        e = by_name["Cksum"]
        c = cursor_for(e)
        stored = c.u(2)
        calc = crc16_ccitt_false(data[: c.pos - 2])
        sor.crc_ok = stored == calc
        if not sor.crc_ok:
            msg = f"CRC mismatch: stored 0x{stored:04X}, computed 0x{calc:04X}"
            if on_bad_crc == "raise":
                raise SorChecksumError(msg)
            sor.warnings.append(msg)
    return sor


# --------------------------------------------------------------------------- #
# block parsers
# --------------------------------------------------------------------------- #
def _parse_gen(c: _Cursor, v2: bool) -> GeneralParams:
    g = GeneralParams()
    g.language = c.fixed_str(2)
    g.cable_id = c.cstr()
    g.fiber_id = c.cstr()
    if v2:
        g.fiber_type = c.u(2)
    g.nominal_wavelength_nm = c.u(2)
    g.location_a = c.cstr()
    g.location_b = c.cstr()
    g.cable_code = c.cstr()
    g.build_condition = c.fixed_str(2)
    g.user_offset = c.s(4)
    if v2:
        g.user_offset_distance = c.s(4)
    g.operator = c.cstr()
    g.comments = c.cstr()
    return g


def _parse_sup(c: _Cursor) -> SupplierParams:
    return SupplierParams(
        supplier=c.cstr(),
        otdr=c.cstr(),
        otdr_serial=c.cstr(),
        module=c.cstr(),
        module_serial=c.cstr(),
        software=c.cstr(),
        other=c.cstr(),
    )


def _parse_fxd(c: _Cursor, v2: bool) -> FixedParams:
    f = FixedParams()
    f.timestamp = c.u(4)
    f.distance_unit = c.fixed_str(2)
    f.wavelength_nm = c.u(2) * 0.1
    f.acquisition_offset = c.s(4)
    if v2:
        f.acquisition_offset_distance = c.s(4)
    n_pw = c.u(2)
    if not 1 <= n_pw <= 64:
        raise SorFormatError(f"FxdParams: implausible pulse-width count {n_pw}")
    f.pulse_widths_ns = [c.u(2) for _ in range(n_pw)]
    f.sample_spacing_units = [c.u(4) for _ in range(n_pw)]
    f.num_data_points = [c.u(4) for _ in range(n_pw)]
    f.group_index = c.u(4) * 1e-5
    f.backscatter_db = -0.1 * c.u(2)
    f.num_averages = c.u(4)
    if v2:
        f.averaging_time_s = c.u(2) * 0.1
    f.acquisition_range_units = c.u(4)
    if v2:
        f.acquisition_range_distance = c.s(4)
    f.front_panel_offset = c.s(4)
    f.noise_floor_level = c.u(2)
    f.noise_floor_scale = c.s(2)
    f.power_offset_first_point = c.u(2)
    f.loss_threshold_db = c.u(2) * 1e-3
    f.reflectance_threshold_db = -c.u(2) * 1e-3
    f.eof_threshold_db = c.u(2) * 1e-3
    if v2:
        f.trace_type = c.fixed_str(2)
        f.window = (c.s(4), c.s(4), c.s(4), c.s(4))
    if not (1.0 < f.group_index < 2.0):
        raise SorFormatError(f"FxdParams: implausible group index {f.group_index}")
    if f.sample_spacing_units[0] == 0:
        raise SorFormatError("FxdParams: zero sample spacing")
    return f


def _parse_events(c: _Cursor, v2: bool) -> KeyEventTable:
    table = KeyEventTable()
    n = c.u(2)
    if n > _MAX_EVENTS:
        raise SorFormatError(f"KeyEvents: implausible event count {n}")
    for _ in range(n):
        ev = KeyEvent(number=c.u(2), t_event=c.u(4))
        ev.slope_db_km = c.s(2) * 1e-3
        ev.loss_db = c.s(2) * 1e-3
        ev.reflectance_db = c.s(4) * 1e-3
        ev.type_code = c.fixed_str(8)
        if v2:
            ev.t_end_prev, ev.t_start, ev.t_end, ev.t_start_next, ev.t_peak = (
                c.u(4),
                c.u(4),
                c.u(4),
                c.u(4),
                c.u(4),
            )
        ev.comment = c.cstr()
        table.events.append(ev)
    table.total_loss_db = c.s(4) * 1e-3
    table.loss_start = c.s(4)
    table.loss_end = c.u(4)
    table.orl_db = c.u(2) * 1e-3
    table.orl_start = c.s(4)
    table.orl_end = c.u(4)
    return table


def _parse_data(c: _Cursor) -> DataPoints:
    n = c.u(4)
    n_scale = c.u(2)
    if n_scale != 1:
        raise SorUnsupportedError(f"DataPts: {n_scale} scale-factor groups are not supported")
    n2 = c.u(4)
    sf = c.u(2)
    if n2 != n:
        raise SorFormatError("DataPts: inconsistent point counts")
    if n < 16 or n * 2 > c.remaining():
        raise SorFormatError("DataPts: declared sample count does not fit in the block")
    raw = np.frombuffer(c.raw(n * 2), dtype="<u2").astype(np.uint16)
    return DataPoints(raw=raw, scale_factor=sf)


__all__ = ["read_sor"]
