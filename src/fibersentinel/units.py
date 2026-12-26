"""Physical constants and unit conventions used throughout FiberSentinel.

Conventions (identical to the ones used by commercial OTDRs and by the
Telcordia SR-4731 "SOR" file format):

* Trace levels ``y`` are in **one-way dB**: ``y = 5 * log10(P)``.  A fibre with
  an attenuation of 0.20 dB/km therefore shows a trace slope of -0.20 dB/km
  even though the light travels the fibre twice.
* Distances are *optical-fibre* distances, ``x = (c / n_g) * t / 2``.
* The backscatter coefficient ``K`` is the round-trip power ratio
  ``10*log10(P_backscatter / P_launch)`` for a 1 ns pulse (typically -82 dB
  at 1550 nm, -79 dB at 1310 nm for G.652 fibre).
"""

from __future__ import annotations

import math

C0 = 299_792_458.0
"""Speed of light in vacuum [m/s]."""

LN10 = math.log(10.0)
ONE_WAY_DB_PER_NEPER = 5.0 / LN10
"""d(y)/d(ln P) for the one-way dB trace scale (= 2.1715 dB)."""


def group_velocity(n_group: float) -> float:
    """Group velocity ``c / n_g`` in m/s."""
    return C0 / n_group


def pulse_length_m(pulse_width_ns: float, n_group: float) -> float:
    """Spatial extent of the OTDR resolution cell, ``v_g * W / 2`` [m].

    The back-scatter seen at one instant comes from a fibre section of this
    length, because the pulse (length ``v_g * W``) is traversed twice.
    """
    return group_velocity(n_group) * pulse_width_ns * 1e-9 / 2.0


def distance_from_time(t_one_way_s: float, n_group: float) -> float:
    """Convert a *one-way* travel time to a fibre distance [m]."""
    return t_one_way_s * group_velocity(n_group)


def time_from_distance(x_m: float, n_group: float) -> float:
    """Convert a fibre distance [m] to a *one-way* travel time [s]."""
    return x_m / group_velocity(n_group)
