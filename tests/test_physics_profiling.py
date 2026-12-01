"""P1 instrumentation must preserve the committed simulation contract exactly."""
from pathlib import Path
from math import ceil

import numpy as np
import pytest

from physics.profiling import COUNTERS, SerialPhysicsProfile

def test_nested_region_accounting_is_exclusive(monkeypatch):
    clock = iter([0., 1., 3., 5.])
    monkeypatch.setattr("physics.profiling.perf_counter", lambda: next(clock))
    profile = SerialPhysicsProfile()
    with profile.region("outer"):
        with profile.region("inner"):
            pass
    assert profile.seconds == {"inner": 2., "outer": 3.}
    assert profile.inclusive_seconds == {"inner": 2., "outer": 5.}
    profile.clear()
    assert not profile.seconds and not profile.calls
    np.testing.assert_array_equal(profile.counters, np.zeros(len(COUNTERS)))
