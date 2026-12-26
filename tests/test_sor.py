import numpy as np
import pytest

from fibersentinel.sor import SorChecksumError, SorError, read_sor, sor_to_trace, trace_to_sor, write_sor_bytes


def test_roundtrip(sim):
    data = write_sor_bytes(trace_to_sor(sim.trace))
    back = sor_to_trace(read_sor(data))
    assert back.n == sim.trace.n
    assert abs(back.dx_m - sim.trace.dx_m) < 1e-3
    assert np.allclose(np.diff(back.y_db), np.diff(sim.trace.y_db), atol=2e-3)


def test_bad_crc(sim):
    data = bytearray(write_sor_bytes(trace_to_sor(sim.trace)))
    data[-1] ^= 0xFF
    with pytest.raises(SorChecksumError):
        read_sor(bytes(data))


def test_fuzz_only_raises_sor_errors(sim):
    good = write_sor_bytes(trace_to_sor(sim.trace))
    rng = np.random.default_rng(0)
    for _ in range(400):
        data = bytearray(good[: rng.integers(0, 600)] if rng.random() < 0.3 else good)
        for _ in range(rng.integers(1, 8)):
            if data:
                data[rng.integers(0, min(len(data), 300))] = rng.integers(256)
        try:
            sor_to_trace(read_sor(bytes(data), on_bad_crc="ignore"))
        except SorError:
            pass
