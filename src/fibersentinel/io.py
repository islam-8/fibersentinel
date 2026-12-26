"""Load links, scenarios and traces from disk."""

from __future__ import annotations

from pathlib import Path

from .sor import read_sor, sor_to_trace
from .trace import Trace
from .twin import Instrument, Link
from .twin.link import tomllib


def load_instrument(path: str | Path) -> Instrument:
    """Instrument from the optional ``[instrument]`` table of a TOML file."""
    with open(path, "rb") as fh:
        return Instrument(**tomllib.load(fh).get("instrument", {}))


def load_trace(source: bytes | str | Path, label: str = "") -> Trace:
    """Read a SOR file; a bad checksum is tolerated and recorded in ``meta``."""
    return sor_to_trace(read_sor(source, on_bad_crc="warn"), label=label)
