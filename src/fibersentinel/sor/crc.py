"""CRC-16 used by the SR-4731 ``Cksum`` block.

The checksum is CRC-16/CCITT-FALSE (polynomial 0x1021, initial value 0xFFFF,
no reflection, no final XOR) computed over every byte of the file that precedes
the two checksum bytes.  This was determined by cross-checking against files
written by independent commercial OTDR vendors (see ``tests/`` and
``docs/VALIDATION.md``); the common "X.25" assumption is *wrong*.
"""

from __future__ import annotations

import binascii

CRC_INIT = 0xFFFF


def crc16_ccitt_false(data: bytes, init: int = CRC_INIT) -> int:
    """Return the CRC-16/CCITT-FALSE of *data* (``binascii.crc_hqx`` is C speed)."""
    return binascii.crc_hqx(data, init) & 0xFFFF
