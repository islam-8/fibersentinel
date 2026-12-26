"""Automated OTDR trace analysis."""

from .analyzer import analyze
from .config import AnalysisConfig
from .result import AnalysisResult, Event, EventKind

__all__ = ["AnalysisConfig", "AnalysisResult", "Event", "EventKind", "analyze"]
