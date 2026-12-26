"""Compare a current trace with a baseline and raise alarms."""

from .compare import Alarm, MonitorConfig, compare

__all__ = ["Alarm", "MonitorConfig", "compare"]
