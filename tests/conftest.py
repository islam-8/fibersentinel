import numpy as np
import pytest

from fibersentinel.twin import Fiber, Instrument, Link, connector, end, fusion_splice, simulate


@pytest.fixture
def link():
    return Link((Fiber(2000), connector(), Fiber(8000), fusion_splice(0.2), Fiber(10000), end()), name="t")


@pytest.fixture
def inst():
    return Instrument(pulse_width_ns=100, dx_m=2.0, range_m=50_000, dynamic_range_db=28)


@pytest.fixture
def sim(link, inst):
    return simulate(link, inst, np.random.default_rng(1))
