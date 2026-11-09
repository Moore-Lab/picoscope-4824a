"""Parameter limits below the HTTP layer: the controller and the devices.

The web layer refuses what cannot be cast, but the controller is also called
in-process (the xsphere-daq panel, ``--local``, presets), so the limits that
matter to the instrument live here too:

* the simple trigger's auto timer is an int16 of ms and its delay a uint32,
  which ctypes would otherwise wrap without a word;
* an analogue offset must be a finite number inside what the range allows;
* sweep-trace returns a bounded number of bins, whatever is asked for;
* a refusal names the parameter and shows the value as given.

No scope needed: the driver is a stand-in, or the simulator.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a import ps4000a as ps                        # noqa: E402
from picoscope_4824a.controller import ScopeController           # noqa: E402
from picoscope_4824a.ps4000a import Channel, Range               # noqa: E402
from picoscope_4824a.ps4000a import ThresholdDirection as D      # noqa: E402
from picoscope_4824a.scope import Capture, PicoScope4824A        # noqa: E402
from picoscope_4824a.sim import SimScope                         # noqa: E402
from picoscope_4824a.sweep import Sweep, SweepConfig, SweepPlan  # noqa: E402


class TriggerDriver:
    """Just the calls set_simple_trigger and set_channel make, recorded."""

    def __init__(self):
        self.calls = []

    def ps4000aSetSimpleTrigger(self, handle, enable, source, threshold,
                                direction, delay, auto_ms):
        self.calls.append(("SetSimpleTrigger", delay.value, auto_ms.value))
        return ps.PICO_OK

    def ps4000aSetChannel(self, *args):
        self.calls.append(("SetChannel",))
        return ps.PICO_OK


@pytest.fixture
def hw(monkeypatch):
    drv = TriggerDriver()
    monkeypatch.setattr(ps, "load_library", lambda *a, **k: drv)
    scope = PicoScope4824A()
    scope._open = True                    # as if ps4000aOpenUnit had succeeded
    return scope, drv


@pytest.fixture
def ctrl(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path / "rec"),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


# --------------------------------------------------------------------------
# m21: the trigger's timer and delay, before ctypes sees them
# --------------------------------------------------------------------------

@pytest.mark.parametrize("delay, auto_ms, word", [
    (0, 32768, "auto_trigger_ms"),        # arrived as -32768
    (0, 40000, "auto_trigger_ms"),        # arrived as -25536
    (0, 65536, "auto_trigger_ms"),        # arrived as 0: wait for ever
    (0, 70000, "auto_trigger_ms"),        # a 4.5 s timer, labelled triggered
    (0, -1, "auto_trigger_ms"),
    (-1, 1000, "delay"),                  # arrived as 4294967295
    (2 ** 32, 1000, "delay"),
])
def test_the_device_refuses_what_ctypes_would_wrap(hw, delay, auto_ms, word):
    scope, drv = hw
    with pytest.raises(ValueError, match=word):
        scope.set_simple_trigger(True, Channel.A, 0.5, D.RISING, delay, auto_ms)
    assert not drv.calls, "nothing may reach the driver"
    assert scope.trigger.auto_trigger_ms == 1000, "the stored trigger is unchanged"


def test_the_device_still_takes_the_limits_themselves(hw):
    scope, drv = hw
    scope.set_simple_trigger(True, Channel.A, 0.5, D.RISING, 2 ** 32 - 1, 32767)
    assert drv.calls == [("SetSimpleTrigger", 2 ** 32 - 1, 32767)]


def test_the_simulator_refuses_the_same(tmp_path):
    sim = SimScope()
    sim.open()
    with pytest.raises(ValueError, match="auto_trigger_ms"):
        sim.set_simple_trigger(True, Channel.A, 0.5, D.RISING, 0, 70000)
    with pytest.raises(ValueError, match="delay"):
        sim.set_simple_trigger(True, Channel.A, 0.5, D.RISING, -1, 1000)
    assert sim.trigger.auto_trigger_ms == 1000


@pytest.mark.parametrize("kw, word", [
    ({"auto_trigger_ms": 40000}, "32767"),
    ({"auto_trigger_ms": 70000}, "32767"),
    ({"delay": -1}, "delay"),
    ({"auto_trigger_ms": 1000.5}, "auto_trigger_ms"),
    ({"threshold": float("nan")}, "threshold"),
])
def test_trigger_set_says_which_limit(ctrl, kw, word):
    before = ctrl.scope.trigger
    out = ctrl.set_trigger(**kw)
    assert out["ok"] is False and word in out["error"], out
    assert ctrl.scope.trigger == before


def test_trigger_set_on_the_hardware_path_sends_nothing(monkeypatch, tmp_path):
    drv = TriggerDriver()
    monkeypatch.setattr(ps, "load_library", lambda *a, **k: drv)
    ctrl = ScopeController(simulate=False, recordings_dir=str(tmp_path))
    ctrl.scope._open = True               # as if ps4000aOpenUnit had succeeded
    for kw in ({"auto_trigger_ms": 40000}, {"auto_trigger_ms": 70000},
               {"delay": -1}):
        out = ctrl.set_trigger(**kw)
        assert out["ok"] is False, out
    assert not drv.calls, "nothing may reach the driver"
    assert ctrl.set_trigger(auto_trigger_ms=32767)["ok"]
    assert drv.calls == [("SetSimpleTrigger", 0, 32767)]


# --------------------------------------------------------------------------
# m28: analogue offsets
# --------------------------------------------------------------------------

@pytest.mark.parametrize("offset", [float("nan"), "nan", float("inf"), "-inf", "abc"])
def test_a_non_finite_offset_is_refused(ctrl, offset):
    out = ctrl.set_channel("A", True, "R_5V", "DC", offset)
    assert out["ok"] is False and "offset" in out["error"], out
    assert ctrl.scope.channels[Channel.A].analogue_offset == 0.0
    json.dumps(ctrl.status(), allow_nan=False)    # status still serialises


def test_an_offset_outside_the_ranges_limits_is_refused(ctrl):
    hi, lo = ctrl.scope.analogue_offset_limits(Range.R_1V)
    out = ctrl.set_channel("A", True, "R_1V", "DC", hi + 1.0)
    assert out["ok"] is False and "offset" in out["error"], out
    a = ctrl.scope.channels[Channel.A]
    assert (a.voltage_range, a.analogue_offset) == (Range.R_5V, 0.0), \
        "a refused change changes nothing, the range included"


def test_an_offset_inside_the_limits_still_applies(ctrl):
    hi, _ = ctrl.scope.analogue_offset_limits(Range.R_1V)
    assert ctrl.set_channel("A", True, "R_1V", "DC", hi / 2)["ok"]
    assert ctrl.scope.channels[Channel.A].analogue_offset == hi / 2


def test_offset_limits_are_checked_on_the_sweep_thread_too(ctrl):
    """While sweeps run, a channel change runs between captures; the limit
    check, which asks the driver, goes with it."""
    assert ctrl.start_sweep(mode="auto")["ok"]
    try:
        out = ctrl.set_channel("A", True, "R_1V", "DC", 10.0)
        assert out["ok"] is False and "offset" in out["error"], out
        assert ctrl.sweep.running
        assert ctrl.scope.channels[Channel.A].voltage_range == Range.R_5V
    finally:
        ctrl.stop_sweep()


# --------------------------------------------------------------------------
# m31: sweep-trace returns a bounded document
# --------------------------------------------------------------------------

def _sweep(n_channels, n_samples):
    labels = "ABCDEFGH"[:n_channels]
    rng = np.random.default_rng(1)
    volts = {l: rng.normal(0, 1, n_samples) for l in labels}
    counts = {l: (v * 1000).astype(np.int16) for l, v in volts.items()}
    cap = Capture([Channel[l] for l in labels], counts, volts, 25.0, n_samples)
    plan = SweepPlan(1, 25.0, n_samples, n_samples // 2, tuple(labels),
                     (n_samples - 1) * 25e-9)
    return Sweep(1, cap, SweepConfig(), plan, {l: 5.0 for l in labels}, time.time())


def test_trace_bins_are_capped():
    sweep = _sweep(8, 100_000)
    out = sweep.to_dict(max_points=10 ** 9)
    assert out["bins"] == 8192
    assert all(len(t["min"]) == len(t["max"]) == 8192 for t in out["traces"].values())
    assert len(json.dumps(out)) < 3_000_000


def test_a_short_sweep_is_still_sent_whole():
    out = _sweep(1, 500).to_dict(max_points=4000)
    assert out["bins"] == 500 and len(out["traces"]["A"]["min"]) == 500


# --------------------------------------------------------------------------
# n3: messages that name the parameter and show the value as given
# --------------------------------------------------------------------------

@pytest.mark.parametrize("changes, words", [
    ({"samples": "abc"}, ["samples", "'abc'"]),
    ({"auto_ms": "soon"}, ["auto_ms", "'soon'"]),
    ({"level": "0.5V"}, ["level", "'0.5V'"]),
    ({"position": 100.0001}, ["position", "100.0001"]),
    ({"time_per_div": 10.000001}, ["time_per_div", "10.000001"]),
    ({"samples": 2000.5}, ["samples", "2000.5"]),
    ({"level": True}, ["level"]),
])
def test_sweep_settings_name_the_parameter(changes, words):
    with pytest.raises(ValueError) as err:
        SweepConfig().updated(**changes)
    for word in words:
        assert word in str(err.value), str(err.value)


def test_sweep_trace_names_a_bad_argument(ctrl):
    for kw, word in (({"since": "abc"}, "since"), ({"max_points": "x"}, "max_points"),
                     ({"since": math.inf}, "since")):
        out = ctrl.sweep_trace(**kw)
        assert out["ok"] is False and word in out["error"], out


def test_sweep_save_does_not_talk_about_presets(ctrl):
    assert ctrl.start_sweep(mode="none")["ok"]
    end = time.perf_counter() + 5
    while ctrl.sweep.latest() is None and time.perf_counter() < end:
        time.sleep(0.01)
    ctrl.stop_sweep()
    out = ctrl.save_sweep(name="///")
    assert out["ok"] is False
    assert "sweep name" in out["error"] and "preset" not in out["error"], out
