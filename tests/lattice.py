"""Independent first-principles reference simulator for the OTDR forward model.

An explicit *power-wave lattice*: the link is divided into cells of length
``delta``.  At every time step each forward/backward wave advances by exactly
one cell; every interface (connector, splice, launch port, far end) splits the
incident power into a reflected part ``R`` and a transmitted part ``T``; every
cell attenuates both waves and converts a fraction of the forward power into
backward Rayleigh scatter.  Multiple reflections (ghosts) therefore emerge to
*all* orders without any closed-form ghost formula, which makes this an
independent check of ``fibersentinel.twin.forward`` -- the two implementations
share only the physical specification.
"""

from __future__ import annotations

import math

import numpy as np

LN10 = math.log(10.0)


def simulate_lattice(
    *,
    delta: float,
    pulse_cells: int,
    seg_lengths: list[float],
    seg_atten_db_km: list[float],
    seg_k_db: list[float],
    interfaces: list[tuple[float, float | None, float]],
    launch_refl_db: float,
    end_refl_db: float,
    l_1ns: float,
    n_steps: int,
) -> np.ndarray:
    """Return the detected power (relative to the launched power) per time step.

    ``interfaces`` is a list of ``(position_m, reflectance_db or None, loss_db)``
    for the interior events.  Sample ``t`` corresponds to the distance interval
    ``[t*delta/2, (t+1)*delta/2)``.
    """
    bounds = np.concatenate(([0.0], np.cumsum(seg_lengths)))
    n_cells = int(round(bounds[-1] / delta))
    assert abs(n_cells * delta - bounds[-1]) < 1e-6, "length must be a multiple of delta"

    # per-cell attenuation and scatter
    g = np.empty(n_cells)
    s = np.empty(n_cells)
    for c in range(n_cells):
        zc = (c + 0.5) * delta
        k = int(np.searchsorted(bounds, zc, side="right") - 1)
        a = seg_atten_db_km[k] * LN10 / 10.0 / 1000.0  # power attenuation 1/m
        k_lin = 10.0 ** (seg_k_db[k] / 10.0) / l_1ns
        g[c] = math.exp(-a * delta)
        s[c] = k_lin * delta if a == 0 else k_lin * (-math.expm1(-2.0 * a * delta)) / (2.0 * a)

    # interface parameters (index j sits between cell j-1 and cell j)
    r = np.zeros(n_cells + 1)
    t = np.ones(n_cells + 1)
    r[0] = 10.0 ** (launch_refl_db / 10.0)
    for pos, refl_db, loss_db in interfaces:
        j = int(round(pos / delta))
        r[j] = 0.0 if refl_db is None else 10.0 ** (refl_db / 10.0)
        t[j] = 10.0 ** (-loss_db / 10.0)
    r[n_cells] = 10.0 ** (end_refl_db / 10.0)
    t[n_cells] = 0.0

    f_in = np.zeros(n_cells + 1)
    b_in = np.zeros(n_cells + 1)
    detected = np.zeros(n_steps)
    for step in range(n_steps):
        p_in = 1.0 if step < pulse_cells else 0.0
        f_out = t * f_in + r * b_in
        b_out = r * f_in + t * b_in
        f_out[0] += p_in  # light injected through the OTDR port
        detected[step] = b_in[0] + r[0] * p_in
        # propagate one cell
        f_new = np.zeros_like(f_in)
        b_new = np.zeros_like(b_in)
        f_new[1:] = g * f_out[:-1]
        b_new[:-1] = g * b_out[1:] + s * f_out[:-1]
        f_in, b_in = f_new, b_new
    return detected
