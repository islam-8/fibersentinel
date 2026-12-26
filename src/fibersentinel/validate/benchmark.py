"""Random links -> simulate -> analyse -> score against ground truth."""

from __future__ import annotations

import numpy as np

from ..analysis import analyze
from ..twin import Fiber, Instrument, Link, bend, connector, end, fusion_splice, simulate


def _random_link(rng: np.random.Generator) -> Link:
    els: list = [Fiber(rng.uniform(1500, 4000))]
    for _ in range(rng.integers(1, 5)):
        k = rng.integers(3)
        if k == 0:
            els.append(connector(rng.uniform(0.15, 0.8), rng.uniform(-55, -35)))
        elif k == 1:
            els.append(fusion_splice(rng.uniform(0.1, 0.6)))
        else:
            els.append(bend(rng.uniform(0.3, 1.5)))
        els.append(Fiber(rng.uniform(1500, 6000)))
    els.append(end())
    return Link(tuple(els))


def run_benchmark(trials: int = 50, seed: int = 0) -> dict:
    """Score detection over *trials* random links (100 ns pulse, 2 m sampling)."""
    rng = np.random.default_rng(seed)
    inst = Instrument(pulse_width_ns=100, dx_m=2.0, range_m=60_000, dynamic_range_db=28)
    truth_n = hits = false = ends = 0
    pos_err: list[float] = []
    loss_err: list[float] = []
    for _ in range(trials):
        sim = simulate(_random_link(rng), inst, rng)
        res = analyze(sim.trace)
        truth = [e for e in sim.truth.events if e.kind not in ("launch", "end")]
        found = [e for e in res.events[1:] if not e.kind.is_end]
        truth_n += len(truth)
        for t in truth:
            near = [f for f in found if abs(f.position_m - t.position_m) <= 25]
            if near:
                f = min(near, key=lambda e: abs(e.position_m - t.position_m))
                found.remove(f)
                hits += 1
                pos_err.append(abs(f.position_m - t.position_m))
                if f.loss_db is not None:
                    loss_err.append(abs(f.loss_db - t.apparent_loss_db))
        false += len(found)
        true_end = sim.truth.end_position_m
        ends += res.end_position_m is not None and abs(res.end_position_m - true_end) <= 25
    return {
        "trials": trials,
        "events": truth_n,
        "detection_rate": hits / max(truth_n, 1),
        "false_alarms_per_trace": false / trials,
        "end_detection_rate": ends / trials,
        "median_position_error_m": float(np.median(pos_err)) if pos_err else None,
        "median_loss_error_db": float(np.median(loss_err)) if loss_err else None,
    }
