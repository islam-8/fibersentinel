"""Exception hierarchy for the SOR codec.

Every malformed-input condition is reported as a :class:`SorError` subclass so
that callers (and the fuzz tests) can rely on *never* seeing a bare
``struct.error``/``IndexError``/``MemoryError`` for hostile input.
"""

from __future__ import annotations


class SorError(Exception):
    """Base class for all SOR parsing/writing errors."""


class SorFormatError(SorError):
    """The byte stream is not a structurally valid SR-4731 file."""


class SorChecksumError(SorError):
    """The CRC-16 stored in the ``Cksum`` block does not match the file."""


class SorUnsupportedError(SorError):
    """A valid but unsupported feature (e.g. several scale-factor groups)."""
