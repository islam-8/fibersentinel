"""Physics-based OTDR digital twin."""

from .forward import SimResult, simulate
from .instrument import Instrument
from .link import (
    Event,
    Fiber,
    Link,
    LinkLayout,
    bend,
    connector,
    end,
    fusion_splice,
    mechanical_splice,
)
from .truth import GroundTruth, TruthEvent, TruthGhost, TruthSegment

__all__ = [
    "Event",
    "Fiber",
    "GroundTruth",
    "Instrument",
    "Link",
    "LinkLayout",
    "SimResult",
    "TruthEvent",
    "TruthGhost",
    "TruthSegment",
    "bend",
    "connector",
    "end",
    "fusion_splice",
    "mechanical_splice",
    "simulate",
]
