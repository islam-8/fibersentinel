import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from fibersentinel.analysis import EventKind, analyze
from fibersentinel.cli import main
from fibersentinel.monitor import compare
from fibersentinel.sor import trace_to_sor, write_sor_bytes
from fibersentinel.twin import simulate
from fibersentinel.validate import run_benchmark
from fibersentinel.web import Handler

ROUTE = str(Path(__file__).parents[1] / "examples/routes/metro.toml")


def test_events(sim):
    r = analyze(sim.trace)
    ev = r.events[1:]
    assert [e.kind for e in ev] == [EventKind.REFLECTIVE, EventKind.NON_REFLECTIVE, EventKind.END_REFLECTIVE]
    assert np.allclose([e.position_m for e in ev], [2000, 10000, 20000], atol=10)
    assert np.allclose([ev[0].loss_db, ev[1].loss_db], [0.3, 0.2], atol=0.03)
    assert abs(ev[0].reflectance_db + 45) < 1
    json.dumps(r.to_dict(), allow_nan=False)


def test_break_alarm(link, inst, sim):
    cut = simulate(link.truncated(7000), inst, np.random.default_rng(2))
    codes = {a.code for a in compare(analyze(sim.trace), analyze(cut.trace))}
    assert "FIBER_BREAK" in codes
    assert not compare(analyze(sim.trace), analyze(sim.trace))


def test_benchmark():
    r = run_benchmark(20, seed=3)
    assert r["detection_rate"] > 0.95 and r["end_detection_rate"] > 0.95
    assert r["false_alarms_per_trace"] < 0.1


def test_cli(tmp_path, capsys):
    out = str(tmp_path / "a.sor")
    assert main(["simulate", ROUTE, "-o", out]) == 0
    assert main(["analyze", out, "--json"]) == 0
    assert main(["monitor", out, out]) == 0
    assert main(["analyze", str(tmp_path / "missing.sor")]) == 1


def test_web(sim):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        assert b"FiberSentinel" in urllib.request.urlopen(base + "/").read()
        body = write_sor_bytes(trace_to_sor(sim.trace))
        res = json.load(urllib.request.urlopen(base + "/api/analyze", data=body))
        assert len(res["events"]) == 4 and res["trace"]["x_m"]
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + "/api/analyze", data=b"junk" * 20)
        assert err.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
