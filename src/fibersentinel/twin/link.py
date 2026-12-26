"""Physical description of a fibre link as seen from one OTDR port.

A :class:`Link` is an ordered list of :class:`Fiber` sections and zero-length
:class:`Event` objects (connectors, splices, bends, the far end).  The launch
connector of the OTDR itself is implicit and sits at ``z = 0``.

All losses are *true one-way insertion losses*; what an OTDR actually displays
additionally depends on the back-scatter coefficient step across the event (see
:meth:`LinkLayout.apparent_loss_db`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

try:  # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

EventKind = Literal["connector", "fusion_splice", "mechanical_splice", "bend", "end"]
_KINDS = ("connector", "fusion_splice", "mechanical_splice", "bend", "end")
_BEND_REF_NM = 1550.0
_BEND_SPAN_NM = 240.0  # 1550 - 1310


def _at(value: float | Mapping[float, float], wavelength_nm: float, what: str) -> float:
    """Evaluate a scalar-or-per-wavelength parameter (linear interpolation)."""
    if not isinstance(value, Mapping):
        return float(value)
    pts = sorted((float(k), float(v)) for k, v in value.items())
    wl = float(wavelength_nm)
    if wl < pts[0][0] - 1e-9 or wl > pts[-1][0] + 1e-9:
        raise ValueError(f"{what}: no data covering {wl} nm (have {[p[0] for p in pts]})")
    return float(np.interp(wl, [p[0] for p in pts], [p[1] for p in pts]))


@dataclass(frozen=True)
class Fiber:
    """A homogeneous fibre section."""

    length_m: float
    atten_db_km: float | Mapping[float, float] = 0.20
    backscatter_db: float | Mapping[float, float] = -81.5
    label: str = ""

    def __post_init__(self) -> None:
        if not (self.length_m > 0 and math.isfinite(self.length_m)):
            raise ValueError("fibre length must be positive and finite")

    def atten_at(self, wavelength_nm: float) -> float:
        a = _at(self.atten_db_km, wavelength_nm, "attenuation")
        if a < 0:
            raise ValueError("attenuation must be >= 0")
        return a

    def k_at(self, wavelength_nm: float) -> float:
        return _at(self.backscatter_db, wavelength_nm, "backscatter coefficient")


@dataclass(frozen=True)
class Event:
    """A point event.  ``reflectance_db=None`` means non-reflective."""

    kind: EventKind
    loss_db: float = 0.0
    reflectance_db: float | None = None
    bend_ratio: float = 3.0
    label: str = ""

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"unknown event kind {self.kind!r}")
        if self.reflectance_db is not None and not (-90.0 <= self.reflectance_db <= -5.0):
            raise ValueError("reflectance must be in [-90, -5] dB (or None)")
        if self.kind == "bend" and (self.loss_db < 0 or self.bend_ratio < 1.0):
            raise ValueError("bend needs loss >= 0 and ratio >= 1")
        if self.kind == "end" and self.reflectance_db is None:
            object.__setattr__(self, "reflectance_db", -75.0)  # effectively non-reflective

    def loss_at(self, wavelength_nm: float) -> float:
        """True one-way loss at *wavelength_nm* (bends grow with wavelength)."""
        if self.kind == "bend":
            return self.loss_db * self.bend_ratio ** ((wavelength_nm - _BEND_REF_NM) / _BEND_SPAN_NM)
        return self.loss_db


def connector(loss_db: float = 0.3, reflectance_db: float = -45.0, label: str = "") -> Event:
    return Event("connector", loss_db, reflectance_db, label=label)


def fusion_splice(loss_db: float = 0.05, label: str = "") -> Event:
    return Event("fusion_splice", loss_db, None, label=label)


def mechanical_splice(loss_db: float = 0.2, reflectance_db: float = -40.0, label: str = "") -> Event:
    return Event("mechanical_splice", loss_db, reflectance_db, label=label)


def bend(loss_db_1550: float = 0.5, ratio_1550_over_1310: float = 3.0, label: str = "") -> Event:
    return Event("bend", loss_db_1550, None, bend_ratio=ratio_1550_over_1310, label=label)


def end(reflectance_db: float = -14.7, label: str = "end") -> Event:
    """Far end (or break).  -14.7 dB is the Fresnel reflection of a clean cleave."""
    return Event("end", 0.0, reflectance_db, label=label)


@dataclass
class LinkLayout:
    """Numeric layout of a link at one wavelength (all arrays are positional)."""

    wavelength_nm: float
    # fibre sections
    seg_z0: np.ndarray
    seg_z1: np.ndarray  # may be +inf for an open-ended last section
    seg_atten_db_km: np.ndarray
    seg_k_db: np.ndarray
    seg_a_start_db: np.ndarray  # cumulative one-way loss at the section start
    # events (including the launch connector at index 0)
    ev_z: np.ndarray
    ev_kind: list[str]
    ev_loss_db: np.ndarray
    ev_refl_db: np.ndarray  # nan == non-reflective
    ev_a_before_db: np.ndarray  # cumulative one-way loss just before the event
    ev_label: list[str]
    end_z: float | None

    def apparent_loss_db(self, i: int) -> float:
        """Loss a perfect OTDR shows at event *i*: true loss plus half the
        back-scatter step (``(K_before - K_after)/2``, one-way dB)."""
        z = self.ev_z[i]
        before = np.where(self.seg_z1 <= z + 1e-9)[0]
        after = np.where(self.seg_z0 >= z - 1e-9)[0]
        k_before = self.seg_k_db[before[-1]] if before.size else None
        k_after = self.seg_k_db[after[0]] if after.size else None
        step = 0.0 if (k_before is None or k_after is None) else (k_before - k_after) / 2.0
        return float(self.ev_loss_db[i] + step)


@dataclass(frozen=True)
class Link:
    """An ordered fibre link.  See module docstring."""

    elements: tuple[Fiber | Event, ...]
    name: str = ""
    launch_reflectance_db: float = -40.0
    launch_loss_db: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not self.elements or not isinstance(self.elements[0], Fiber):
            raise ValueError("a link must start with a fibre section (launch cable)")
        for i, el in enumerate(self.elements):
            if isinstance(el, Event) and el.kind == "end" and i != len(self.elements) - 1:
                raise ValueError("an 'end' event must be the last element")
        if not -90.0 <= self.launch_reflectance_db <= -5.0:
            raise ValueError("launch reflectance must be in [-90, -5] dB")
        if not self.has_end and not isinstance(self.elements[-1], Fiber):
            raise ValueError("a link must end with an 'end' event or an open-ended fibre section")

    # ------------------------------------------------------------------ #
    @property
    def has_end(self) -> bool:
        last = self.elements[-1]
        return isinstance(last, Event) and last.kind == "end"

    @property
    def length_m(self) -> float | None:
        """Total fibre length, or ``None`` for an open-ended link."""
        return sum(e.length_m for e in self.elements if isinstance(e, Fiber)) if self.has_end else None

    def layout(self, wavelength_nm: float) -> LinkLayout:
        z = 0.0
        a = self.launch_loss_db
        s_z0: list[float] = []
        s_z1: list[float] = []
        s_att: list[float] = []
        s_k: list[float] = []
        s_a: list[float] = []
        e_z = [0.0]
        e_kind = ["launch"]
        e_loss = [self.launch_loss_db]
        e_refl = [self.launch_reflectance_db]
        e_abefore = [0.0]
        e_label = ["launch"]
        end_z: float | None = None
        last_fiber_idx = max(i for i, el in enumerate(self.elements) if isinstance(el, Fiber))
        for i, el in enumerate(self.elements):
            if isinstance(el, Fiber):
                att = el.atten_at(wavelength_nm)
                s_z0.append(z)
                s_att.append(att)
                s_k.append(el.k_at(wavelength_nm))
                s_a.append(a)
                z_next = z + el.length_m
                open_ended = (i == last_fiber_idx) and not self.has_end and i == len(self.elements) - 1
                s_z1.append(math.inf if open_ended else z_next)
                a += att * el.length_m / 1000.0
                z = z_next
            else:
                loss = el.loss_at(wavelength_nm)
                e_z.append(z)
                e_kind.append(el.kind)
                e_loss.append(loss if el.kind != "end" else math.inf)
                e_refl.append(float("nan") if el.reflectance_db is None else el.reflectance_db)
                e_abefore.append(a)
                e_label.append(el.label or el.kind)
                a += loss if el.kind != "end" else 0.0
                if el.kind == "end":
                    end_z = z
        return LinkLayout(
            wavelength_nm=wavelength_nm,
            seg_z0=np.array(s_z0),
            seg_z1=np.array(s_z1),
            seg_atten_db_km=np.array(s_att),
            seg_k_db=np.array(s_k),
            seg_a_start_db=np.array(s_a),
            ev_z=np.array(e_z),
            ev_kind=e_kind,
            ev_loss_db=np.array(e_loss),
            ev_refl_db=np.array(e_refl),
            ev_a_before_db=np.array(e_abefore),
            ev_label=e_label,
            end_z=end_z,
        )

    # ------------------------------------------------------------------ #
    def reversed(self, far_end_reflectance_db: float = -14.7) -> Link:
        """The same physical link measured from the opposite end.

        The same instrument is assumed (identical launch connector); the old
        launch side becomes the new far end, an open cleaved fibre by default.
        """
        if not self.has_end:
            raise ValueError("cannot reverse an open-ended link")
        body = tuple(reversed(self.elements[:-1]))
        return Link(
            body + (end(far_end_reflectance_db, label="end"),),
            name=(self.name + " (reversed)").strip(),
            launch_reflectance_db=self.launch_reflectance_db,
            launch_loss_db=self.launch_loss_db,
        )

    def truncated(self, at_m: float, reflectance_db: float = -14.7) -> Link:
        """Link broken at distance *at_m* (fibre cut) with a new far end there."""
        total = self.length_m
        if total is not None and at_m >= total - 0.5:
            raise ValueError("cut position beyond the end of the link")
        z = 0.0
        out: list[Fiber | Event] = []
        for el in self.elements:
            if isinstance(el, Fiber):
                if z + el.length_m > at_m:
                    keep = at_m - z
                    if keep > 0.5:
                        out.append(replace(el, length_m=keep))
                    break
                out.append(el)
                z += el.length_m
            else:
                if el.kind == "end":
                    break
                out.append(el)
        else:
            raise ValueError("cut position beyond the end of the link")  # open-ended link
        if not out or not isinstance(out[0], Fiber):
            raise ValueError("cut too close to the launch connector")
        out.append(end(reflectance_db, label="break"))
        return Link(tuple(out), name=self.name + f" (cut @ {at_m:.0f} m)",
                    launch_reflectance_db=self.launch_reflectance_db,
                    launch_loss_db=self.launch_loss_db)

    # ------------------------------------------------------------------ #
    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Link:
        els: list[Fiber | Event] = []
        for raw in d.get("element", d.get("elements", [])):
            r = dict(raw)
            typ = r.pop("type")
            if typ == "fiber":
                if "length_km" in r:
                    r["length_m"] = float(r.pop("length_km")) * 1000.0
                els.append(Fiber(**r))
            elif typ in _KINDS:
                if "ratio_1550_over_1310" in r:
                    r["bend_ratio"] = r.pop("ratio_1550_over_1310")
                els.append(Event(kind=typ, **r))
            else:
                raise ValueError(f"unknown element type {typ!r}")
        return cls(
            tuple(els),
            name=str(d.get("name", "")),
            launch_reflectance_db=float(d.get("launch_reflectance_db", -40.0)),
            launch_loss_db=float(d.get("launch_loss_db", 0.0)),
        )

    @classmethod
    def from_toml(cls, path: str | Path) -> Link:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
        # TOML keys for per-wavelength tables are strings; convert to floats
        for el in data.get("element", []):
            for key in ("atten_db_km", "backscatter_db"):
                if isinstance(el.get(key), dict):
                    el[key] = {float(k): float(v) for k, v in el[key].items()}
        return cls.from_dict(data)
