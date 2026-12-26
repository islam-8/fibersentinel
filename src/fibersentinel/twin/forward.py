"""Physics-based OTDR forward model.

Notation (all powers are relative to the launched pulse power ``P0``):

* ``L_p = v_g W / 2`` -- resolution-cell length; the back-scatter seen at
  distance ``x`` comes from the fibre section ``[x - L_p, x]``.
* ``K`` -- back-scatter coefficient (round-trip dB for a 1 ns pulse),
  ``K_lin = 10**(K/10) / L_1ns`` is the capture-weighted scattering density
  ``S * alpha_s`` in 1/m.
* Round-trip power transmission to depth ``z``: ``T2(z) = 10**(-2 a(z) / 10)``
  with ``a(z)`` the cumulative one-way loss in dB.

Noise-free received power at distance ``x``::

    p(x) = I(x) - I(x - L_p)                      back-scatter,  I(z) = int K_lin T2 dz
         + sum_e  R_e T2(z_e-) * rect[z_e, z_e + L_p](x)      Fresnel/connector reflections
         + sum_g  A_g          * rect[x_g, x_g + L_p](x)      second-order ghost echoes

``I`` is evaluated *exactly* (piecewise closed form), so there is no
discretisation error.  The receiver then clips at ``p_sat``, adds a recovery
tail, integrates over each sample cell and adds white Gaussian noise whose
level follows from the requested dynamic range.

Ghost (double-reflection) echoes: light reflected at ``j``, re-reflected at an
earlier reflector ``i`` and reflected at ``j`` again reaches the detector at
apparent distance ``2 z_j - z_i`` with level
``R_i + 2 R_j - 4 a_j + 2 (a_i + L_i)`` dB (``a`` = cumulative one-way loss
before the event, ``L_i`` = loss of event ``i``).  ``i`` may be the launch
connector (apparent distance ``2 z_j``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from ..trace import Trace
from ..units import C0, LN10, pulse_length_m
from .instrument import Instrument
from .link import Link, LinkLayout
from .truth import GroundTruth, TruthEvent, TruthGhost, TruthSegment


def _int_exp(a2: np.ndarray, u: np.ndarray) -> np.ndarray:
    """``int_0^u exp(-a2 s) ds`` (stable for a2 -> 0; ``u`` may be +inf if a2 > 0)."""
    a2 = np.asarray(a2, dtype=float)
    u = np.asarray(u, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = a2 * u
        full = -np.expm1(-x) / a2
        return np.where(x < 1e-9, u * (1.0 - 0.5 * x), full)


class _Cumulative:
    """Exact cumulative back-scatter integral ``I(z) = int_0^z K_lin T2 dz'``."""

    def __init__(self, lay: LinkLayout, l_1ns: float) -> None:
        self.z0 = lay.seg_z0
        self.a2 = 2.0 * lay.seg_atten_db_km * LN10 / 10.0 / 1000.0  # round-trip, 1/m
        k_lin = 10.0 ** (lay.seg_k_db / 10.0) / l_1ns
        t2 = 10.0 ** (-2.0 * lay.seg_a_start_db / 10.0)
        self.c = k_lin * t2
        self.length = lay.seg_z1 - lay.seg_z0
        seg_int = self.c * _int_exp(self.a2, self.length)
        csum = np.cumsum(seg_int)
        self.i0 = np.concatenate(([0.0], csum[:-1]))

    def __call__(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        idx = np.clip(np.searchsorted(self.z0, z, side="right") - 1, 0, len(self.z0) - 1)
        u = np.clip(z - self.z0[idx], 0.0, self.length[idx])
        out = self.i0[idx] + self.c[idx] * _int_exp(self.a2[idx], u)
        return np.where(z <= 0.0, 0.0, out)


def _add_plateau(p: np.ndarray, edge0: float, h: float, z_start: float, length: float, amp: float) -> None:
    """Add ``amp * rect[z_start, z_start+length]`` to the fine-cell averages in *p*."""
    i0 = max(0, int(math.floor((z_start - edge0) / h)))
    i1 = min(p.size, int(math.ceil((z_start + length - edge0) / h)) + 1)
    if i1 <= i0:
        return
    e = edge0 + np.arange(i0, i1) * h
    overlap = np.clip(np.minimum(e + h, z_start + length) - np.maximum(e, z_start), 0.0, h) / h
    p[i0:i1] += amp * overlap


@dataclass
class SimResult:
    trace: Trace
    truth: GroundTruth
    power: np.ndarray  # noise-free received power per sample (after the receiver)


def _ghosts(lay: LinkLayout, x_max: float) -> list[tuple[float, float, int, int]]:
    """Second-order ghost echoes as ``(apparent_position, level_db, i, j)``."""
    refl = [k for k in range(len(lay.ev_z)) if not math.isnan(lay.ev_refl_db[k])]
    out: list[tuple[float, float, int, int]] = []
    for ai, i in enumerate(refl):
        loss_i = float(lay.ev_loss_db[i]) if math.isfinite(lay.ev_loss_db[i]) else 0.0
        for j in refl[ai + 1 :]:
            if lay.ev_z[j] <= lay.ev_z[i]:
                continue
            xg = 2.0 * lay.ev_z[j] - lay.ev_z[i]
            if xg >= x_max:
                continue
            lvl = (
                lay.ev_refl_db[i]
                + 2.0 * lay.ev_refl_db[j]
                - 4.0 * lay.ev_a_before_db[j]
                + 2.0 * (lay.ev_a_before_db[i] + loss_i)
            )
            out.append((float(xg), float(lvl), i, j))
    return out


def simulate(
    link: Link,
    inst: Instrument,
    rng: np.random.Generator | None = None,
    *,
    noiseless: bool = False,
    label: str = "",
) -> SimResult:
    """Simulate one OTDR acquisition of *link* with instrument *inst*."""
    lay = link.layout(inst.wavelength_nm)
    n = inst.n_samples
    dx = inst.dx_m
    lp = pulse_length_m(inst.pulse_width_ns, inst.n_group)
    l_1ns = pulse_length_m(1.0, inst.n_group)
    v_g = C0 / inst.n_group
    edge0 = inst.x0_m - dx / 2.0
    x_max = edge0 + n * dx

    m = int(np.clip(math.ceil(4.0 * dx / lp), 4, 64))
    h = dx / m
    cent = edge0 + (np.arange(n * m) + 0.5) * h
    cum = _Cumulative(lay, l_1ns)

    backscatter = cum(cent) - cum(cent - lp)
    plateau_no_launch = np.zeros_like(backscatter)  # for the (receiver-independent) ORL
    plateaus = np.zeros_like(backscatter)

    p_sat = 10.0 ** (inst.saturation_db / 10.0)
    ev_amp: list[float] = []
    for i, z in enumerate(lay.ev_z):
        r_db = lay.ev_refl_db[i]
        if math.isnan(r_db):
            ev_amp.append(0.0)
            continue
        amp = 10.0 ** (r_db / 10.0) * 10.0 ** (-2.0 * lay.ev_a_before_db[i] / 10.0)
        ev_amp.append(amp)
        _add_plateau(plateaus, edge0, h, float(z), lp, amp)
        if i > 0:
            _add_plateau(plateau_no_launch, edge0, h, float(z), lp, amp)

    ghosts = _ghosts(lay, x_max + lp)
    for xg, lvl, _, _ in ghosts:
        _add_plateau(plateaus, edge0, h, xg, lp, 10.0 ** (lvl / 10.0))

    # ----- receiver: saturation, recovery tail, sample integration ---------
    raw = backscatter + plateaus
    clipped = np.minimum(raw, p_sat)
    ell = inst.tail_min_length_m + inst.tail_pulse_factor * lp
    alpha = math.exp(-h / ell)
    tail = lfilter([1.0 - alpha], [1.0, -alpha], clipped)
    rx = clipped + inst.tail_fraction * tail
    power = rx.reshape(n, m).mean(axis=1)

    # ----- ORL truth (energy returned by the fibre, launch & ghosts excluded)
    returned = (backscatter + plateau_no_launch).sum() * h / lp
    orl_db = -10.0 * math.log10(returned) if returned > 0 else math.inf

    # ----- noise ---------------------------------------------------------
    k_first = float(lay.seg_k_db[0])
    start_level = 10.0 ** (k_first / 10.0) * inst.pulse_width_ns * 10.0 ** (-2.0 * link.launch_loss_db / 10.0)
    sigma = start_level * 10.0 ** (-inst.dynamic_range_db / 5.0)
    if noiseless:
        meas = np.maximum(power, 1e-300)
    else:
        gen = rng if rng is not None else np.random.default_rng()
        meas = power + gen.normal(0.0, sigma, n) + inst.noise_offset_sigma * sigma
        meas = np.maximum(meas, 1e-4 * sigma)
    y_db = 5.0 * np.log10(meas)

    n_avg = max(1, int(round(inst.averaging_s * v_g / (2.0 * inst.range_m))))
    trace = Trace(
        y_db=y_db,
        dx_m=dx,
        wavelength_nm=inst.wavelength_nm,
        pulse_width_ns=inst.pulse_width_ns,
        n_group=inst.n_group,
        backscatter_db=inst.header_backscatter_db if inst.header_backscatter_db is not None else k_first,
        averaging_s=inst.averaging_s,
        n_averages=n_avg,
        x0_m=inst.x0_m,
        label=label or link.name,
    )

    # ----- ground truth ----------------------------------------------------
    events: list[TruthEvent] = []
    for i, z in enumerate(lay.ev_z):
        kind = lay.ev_kind[i]
        r_db = None if math.isnan(lay.ev_refl_db[i]) else float(lay.ev_refl_db[i])
        b_before = float(cum(np.array([z]))[0] - cum(np.array([z - lp]))[0]) if z > 0 else start_level
        b_before = max(b_before, 1e-300)
        events.append(
            TruthEvent(
                index=i,
                kind=kind,
                position_m=float(z),
                loss_db=None if kind == "end" else float(lay.ev_loss_db[i]),
                apparent_loss_db=None if kind in ("end", "launch") else lay.apparent_loss_db(i),
                reflectance_db=r_db,
                saturated=bool(r_db is not None and ev_amp[i] + b_before >= p_sat),
                snr_db=5.0 * math.log10(b_before / sigma),
                in_range=bool(z < x_max - dx / 2.0),
                label=lay.ev_label[i],
            )
        )
    segs = [
        TruthSegment(
            float(lay.seg_z0[k]),
            None if not math.isfinite(lay.seg_z1[k]) else float(lay.seg_z1[k]),
            float(lay.seg_atten_db_km[k]),
            float(lay.seg_k_db[k]),
        )
        for k in range(len(lay.seg_z0))
    ]
    end_idx = [i for i, k in enumerate(lay.ev_kind) if k == "end"]
    total_loss = float(lay.ev_a_before_db[end_idx[0]]) if end_idx else math.nan
    truth = GroundTruth(
        events=events,
        ghosts=[TruthGhost(xg, lvl, (i, j)) for xg, lvl, i, j in ghosts],
        segments=segs,
        wavelength_nm=inst.wavelength_nm,
        pulse_width_ns=inst.pulse_width_ns,
        pulse_length_m=lp,
        dx_m=dx,
        n_group=inst.n_group,
        end_position_m=lay.end_z,
        sigma=sigma,
        start_level=start_level,
        dynamic_range_db=inst.dynamic_range_db,
        orl_db=orl_db,
        total_loss_db=total_loss,
        saturation_level=p_sat,
    )
    return SimResult(trace=trace, truth=truth, power=power)
