"""Presets: a preset either loads whole or changes nothing.

preset-load used to apply the channels and the trigger first and only then
validate the sweep block, so a bad value late in the file left the scope half
reconfigured behind an error. Presets the software saves always load; these
are the hand-edited ones, and ones written before a limit changed.

Against the simulator; no scope needed.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a.controller import ScopeController           # noqa: E402
from picoscope_4824a.ps4000a import Channel, Range               # noqa: E402


@pytest.fixture
def ctrl(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path / "rec"),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


def saved_doc(ctrl, name="base"):
    """A preset of the current setup, as the software writes it."""
    out = ctrl.save_preset(name)
    assert out["ok"], out
    with open(out["path"], encoding="utf-8") as fh:
        return json.load(fh)


def write(ctrl, name, doc):
    with open(os.path.join(ctrl.presets_dir, f"{name}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(doc, fh)                # NaN goes out as a NaN literal


def snapshot(ctrl, trigger=True):
    # A running scope re-arms the device trigger itself every sweep.
    return ([c.to_dict() for c in ctrl.scope.channels.values()],
            ctrl.scope.trigger.to_dict() if trigger else None,
            ctrl.sweep.config.to_dict())


def entry(doc, label):
    return next(e for e in doc["channels"] if e["channel"] == label)


def refuses(ctrl, name, *words, trigger=True):
    before = snapshot(ctrl, trigger)
    out = ctrl.load_preset(name)
    assert out["ok"] is False, out
    for word in words:
        assert word in out["error"], out["error"]
    assert snapshot(ctrl, trigger) == before, "a refused preset must change nothing"
    return out


def test_an_invalid_sweep_block_changes_nothing(ctrl):
    """The audit's case: channel C on at ±10 V, then sweep.samples = 5."""
    doc = saved_doc(ctrl)
    entry(doc, "C").update(enabled=True, range="R_10V")
    doc["sweep"]["samples"] = 5
    write(ctrl, "bad", doc)
    refuses(ctrl, "bad", "samples")
    c = ctrl.scope.channels[Channel.C]
    assert (c.enabled, c.voltage_range) == (False, Range.R_5V)


def test_a_bad_range_on_the_third_entry_changes_nothing(ctrl):
    doc = saved_doc(ctrl)
    entry(doc, "A").update(range="R_2V")
    entry(doc, "B").update(enabled=True, range="R_1V")
    entry(doc, "C").update(range="R_7V")
    write(ctrl, "bad", doc)
    refuses(ctrl, "bad", "entry 3", "R_7V")


@pytest.mark.parametrize("field, value, words", [
    ("direction", "SIDEWAYS", ["direction", "SIDEWAYS"]),
    ("auto_trigger_ms", 40000, ["auto_trigger_ms", "32767"]),
    ("delay_samples", -1, ["delay"]),
    ("threshold_volts", float("nan"), ["threshold"]),
])
def test_a_bad_trigger_changes_nothing(ctrl, field, value, words):
    doc = saved_doc(ctrl)
    entry(doc, "B").update(enabled=True, range="R_1V")
    doc["trigger"][field] = value
    write(ctrl, "bad", doc)
    refuses(ctrl, "bad", "trigger", *words)


def test_a_nan_offset_changes_nothing(ctrl):
    doc = saved_doc(ctrl)
    entry(doc, "A").update(range="R_2V")
    entry(doc, "D").update(analogue_offset=float("nan"))
    write(ctrl, "bad", doc)
    refuses(ctrl, "bad", "offset")
    json.dumps(ctrl.status(), allow_nan=False)


def test_an_offset_beyond_its_ranges_limit_changes_nothing(ctrl):
    """Checked against the driver's limits, which only the device can give —
    so on the device's side of the queue, but still before any change."""
    hi, _ = ctrl.scope.analogue_offset_limits(Range.R_1V)
    doc = saved_doc(ctrl)
    entry(doc, "A").update(range="R_2V")
    entry(doc, "E").update(range="R_1V", analogue_offset=hi + 1.0)
    write(ctrl, "bad", doc)
    refuses(ctrl, "bad", "channel E", "offset")


def test_a_bad_preset_changes_nothing_on_a_running_scope_either(ctrl):
    doc = saved_doc(ctrl)
    entry(doc, "A").update(range="R_2V")
    doc["sweep"]["position"] = 101
    write(ctrl, "bad", doc)
    assert ctrl.start_sweep(mode="auto")["ok"]
    try:
        refuses(ctrl, "bad", "position", trigger=False)
        assert ctrl.sweep.running
    finally:
        ctrl.stop_sweep()


def test_a_saved_preset_still_restores_everything(ctrl):
    assert ctrl.set_channel("B", True, "R_1V", "AC", 0.25)["ok"]
    assert ctrl.set_trigger(True, "B", 0.1, "FALLING", 10, 500)["ok"]
    assert ctrl.set_sweep(level=0.2, position=30, samples=4000)["ok"]
    want = snapshot(ctrl)
    saved_doc(ctrl, "good")
    assert ctrl.set_channel("B", False, "R_5V", "DC", 0.0)["ok"]
    assert ctrl.set_trigger(False)["ok"]
    assert ctrl.set_sweep(level=0.0, position=50, samples=2000)["ok"]
    assert ctrl.load_preset("good")["ok"]
    assert snapshot(ctrl) == want
