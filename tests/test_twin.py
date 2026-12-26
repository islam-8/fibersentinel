"""The closed-form forward model against the independent power-wave lattice."""

import numpy as np
from lattice import simulate_lattice

from fibersentinel.twin import Fiber, Instrument, Link, connector, end, simulate
from fibersentinel.units import C0


def test_forward_matches_lattice():
    delta, cells, n_group = 5.0, 40, 1.4682
    inst = Instrument(pulse_width_ns=2 * (cells * delta / 2) / (C0 / n_group) * 1e9, dx_m=delta / 2,
                      x0_m=delta / 4, range_m=1500, n_group=n_group, saturation_db=0, tail_fraction=0)
    link = Link((Fiber(400), connector(0.5, -40), Fiber(600), end(-20)))
    ref = simulate_lattice(delta=delta, pulse_cells=cells, seg_lengths=[400, 600],
                           seg_atten_db_km=[0.2, 0.2], seg_k_db=[-81.5, -81.5],
                           interfaces=[(400, -40, 0.5)], launch_refl_db=-40, end_refl_db=-20,
                           l_1ns=C0 / n_group * 1e-9 / 2, n_steps=inst.n_samples)
    got = simulate(link, inst, noiseless=True).power
    # away from plateau edges, where the lattice has a one-step parity ripple
    for x in (100, 250, 450, 700, 950, 1050):
        i = int(x / inst.dx_m)
        assert np.isclose(got[i : i + 8].mean(), ref[i : i + 8].mean(), rtol=0.03)
