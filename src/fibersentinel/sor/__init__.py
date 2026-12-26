"""Telcordia SR-4731 (SOR) OTDR file codec."""

from .convert import sor_to_trace, trace_to_sor
from .crc import crc16_ccitt_false
from .errors import SorChecksumError, SorError, SorFormatError, SorUnsupportedError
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
from .reader import read_sor
from .writer import write_sor, write_sor_bytes

__all__ = [
    "DataPoints",
    "FixedParams",
    "GeneralParams",
    "KeyEvent",
    "KeyEventTable",
    "RawBlock",
    "SorChecksumError",
    "SorError",
    "SorFile",
    "SorFormatError",
    "SorUnsupportedError",
    "SupplierParams",
    "crc16_ccitt_false",
    "read_sor",
    "sor_to_trace",
    "trace_to_sor",
    "write_sor",
    "write_sor_bytes",
]
