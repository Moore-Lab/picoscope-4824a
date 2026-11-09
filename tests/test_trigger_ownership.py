"""m2: the one-shot capture owns its trigger.

A sweep or a DAQ run arms its own trigger every capture and leaves it armed
when it stops, and the device holds a threshold in ADC counts on the range it
had when it was set. So `capture` used to inherit whatever was armed last: a
normal sweep's trigger made the next capture wait out its timeout, and a range
change after trigger-set moved the level. The controller now keeps the block
trigger itself (trigger-set and presets set it) and re-sends it before every
capture, on the ranges as they are then.
"""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from picoscope_4824a import ps4000a as ps                    # noqa: E402
from picoscope_4824a.controller import ScopeController       # noqa: E402
from picoscope_4824a.ps4000a import Range                    # noqa: E402
from test_controller_races import rig, wait_for              # noqa: E402,F401


@pytest.fixture
def sim(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


def stopped_normal_sweep(ctrl, level=4.9):
    """A normal-mode sweep on a level the signal never reaches, stopped while
    it waits: the device is left armed, with no auto timer."""
    out = ctrl.start_sweep(mode="normal", source="A", level=level,
                           time_per_div=1e-4)
    assert out["ok"], out
    assert wait_for(lambda: ctrl.sweep.state()["phase"] == "armed")
    time.sleep(0.1)
    assert ctrl.stop_sweep()["ok"]


def test_a_stopped_normal_sweep_does_not_hold_up_the_next_capture(sim):
    assert sim.set_trigger(enabled=False)["ok"]
    stopped_normal_sweep(sim)
    t0 = time.perf_counter()
    out = sim.capture_block(samples=1000, rate=1e6, timeout=2.0)
    took = time.perf_counter() - t0
    assert out["ok"], out
    assert took < 0.5, f"waited {took:.2f} s on the sweep's trigger"
    assert out["capture"]["trigger_index"] is None


def test_an_auto_sweep_does_not_trigger_a_disarmed_capture(sim):
    assert sim.set_trigger(enabled=False)["ok"]
    assert sim.start_sweep(mode="auto", level=0.0, time_per_div=1e-4)["ok"]
    assert wait_for(lambda: sim.sweep.state()["sweeps"] >= 2)
    assert sim.stop_sweep()["ok"]
    out = sim.capture_block(samples=1000, rate=1e6, timeout=2.0)
    assert out["ok"], out
    assert out["capture"]["triggered"] is None


def test_a_free_run_sweep_does_not_disarm_the_capture_trigger(sim):
    assert sim.set_trigger(enabled=True, source="A", threshold=0.0,
                           direction="RISING", auto_trigger_ms=500)["ok"]
    assert sim.start_sweep(mode="none", time_per_div=1e-4)["ok"]
    assert wait_for(lambda: sim.sweep.state()["sweeps"] >= 2)
    assert sim.stop_sweep()["ok"]
    out = sim.capture_block(samples=1000, rate=1e6, pre_trigger=500, timeout=2.0)
    assert out["ok"], out
    assert out["capture"]["triggered"] is True
    assert out["capture"]["trigger_index"] == 500


def test_the_threshold_follows_a_range_change_made_after_trigger_set(rig):
    ctrl, drv = rig()
    assert ctrl.set_trigger(enabled=True, source="A", threshold=0.5,
                            auto_trigger_ms=100)["ok"]
    assert drv.triggers[-1] == (ps.volts_to_adc(0.5, Range.R_5V), int(Range.R_5V))
    assert ctrl.set_channel("A", True, "R_1V")["ok"]
    out = ctrl.capture_block(samples=1000, rate=1e6, timeout=2.0)
    assert out["ok"], out
    order = [c for _, c in drv.log if c in ("SetSimpleTrigger", "RunBlock")]
    assert order[-2:] == ["SetSimpleTrigger", "RunBlock"]
    # 0.5 V on ±1 V, not the 3277 counts of 0.5 V on ±5 V (which is 0.1 V).
    assert drv.triggers[-1] == (16384, int(Range.R_1V))


def test_a_preset_saved_after_a_sweep_keeps_the_capture_trigger(sim):
    assert sim.set_trigger(enabled=False, threshold=0.25)["ok"]
    stopped_normal_sweep(sim)
    assert sim.save_preset("after")["ok"]
    with open(os.path.join(sim.presets_dir, "after.json"), encoding="utf-8") as fh:
        trig = json.load(fh)["trigger"]
    assert trig["enabled"] is False
    assert trig["threshold_volts"] == 0.25
    assert trig["auto_trigger_ms"] == 1000


def test_a_preset_loaded_while_the_scope_runs_still_sets_the_capture_trigger(sim):
    assert sim.set_trigger(enabled=True, threshold=0.0, auto_trigger_ms=300)["ok"]
    # Free-run in the preset too, so no sweep trigger is left armed to stand
    # in for the capture's.
    assert sim.set_sweep(mode="none", time_per_div=1e-4)["ok"]
    assert sim.save_preset("armed")["ok"]
    assert sim.set_trigger(enabled=False)["ok"]
    assert sim.start_sweep(mode="none", time_per_div=1e-4)["ok"]
    assert sim.load_preset("armed")["ok"]
    assert sim.stop_sweep()["ok"]
    out = sim.capture_block(samples=1000, rate=1e6, pre_trigger=200, timeout=2.0)
    assert out["ok"], out
    assert out["capture"]["triggered"] is True
    assert out["capture"]["trigger_index"] == 200
    assert sim.status()["block_trigger"]["enabled"] is True


def test_a_capture_says_when_its_trigger_source_is_switched_off(sim):
    # A sweep refuses this; a capture still runs, but says so.
    assert sim.set_trigger(enabled=True, source="B", threshold=0.0,
                           auto_trigger_ms=10)["ok"]
    assert sim.set_channel("B", False)["ok"]
    out = sim.capture_block(samples=1000, rate=1e6, timeout=2.0)
    assert out["ok"], out
    assert any("trigger source B is switched off" in w for w in out["warnings"])
    assert sim.set_trigger(enabled=False, source="B")["ok"]
    assert "warnings" not in sim.capture_block(samples=1000, rate=1e6, timeout=2.0)
