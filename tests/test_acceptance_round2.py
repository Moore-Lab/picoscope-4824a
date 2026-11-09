"""Loose ends from the second acceptance round, each pinned where it was wrong.

* A recording outlived the stream that ended itself: recording-status said
  "recording" with its chunk count frozen, and the writer thread lived on,
  until the next stream command.
* preset-save swapped a temporary file in with os.replace, which Windows
  refuses while any other handle has the preset open (another process's
  load, a backup or indexing tool): the save failed and left <name>.json.part.
* daq-plan said nothing of a trigger that cannot work (a level past the
  source's window, which the run clamps and arms anyway, or a source that is
  switched off), though Scope mode warns of both.
* A CLI usage error under --json was argparse prose on stderr, though the CLI
  promises one JSON document on stdout for every error.
"""

from __future__ import annotations

import json
import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from picoscope_4824a.controller import ScopeController        # noqa: E402
from test_controller_races import wait_for                    # noqa: E402

h5py = pytest.importorskip("h5py")


@pytest.fixture
def ctrl(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path / "rec"),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


def recorder_threads():
    return [t for t in threading.enumerate()
            if t.name == "ps4000a-recorder" and t.is_alive()]


# --- a recording ends with the stream that ended itself ----------------------

def test_a_recording_ends_when_its_stream_ends_itself(ctrl):
    assert ctrl.start_stream(rate=1e5)["ok"]
    rec = ctrl.start_recording(name="gone", format="hdf5")
    assert rec["ok"], rec
    path = rec["recording"]["path"]
    assert wait_for(lambda: ctrl.recorder.state()["chunks_written"] > 0, timeout=5.0)
    real = ctrl.scope.poll_streaming
    ctrl.scope.poll_streaming = lambda cb: 0x3          # the unit stops answering
    try:
        assert wait_for(lambda: not ctrl.session.running, timeout=10.0)
    finally:
        ctrl.scope.poll_streaming = real

    # No stream command follows: the status alone must tell the truth.
    assert wait_for(lambda: not ctrl.recording_status()["recorder"]["recording"],
                    timeout=3.0)
    state = ctrl.recording_status()["recorder"]
    assert state["stopped_reason"].startswith("the stream stopped by itself"), state
    assert "PICO_NOT_FOUND" in state["stopped_reason"]
    assert wait_for(lambda: not recorder_threads(), timeout=3.0)
    # Closed as a stop by hand closes it: the end is stamped in the file.
    with h5py.File(path, "r") as f:
        assert "ended_at" in f["meta"].attrs
        assert int(f["meta"].attrs["samples_per_channel"]) == state["samples_per_channel"]
    assert ctrl.stop_recording()["was_recording"] is False


def test_a_recording_stopped_by_hand_still_says_stopped(ctrl):
    """The stream stops after its recorder on every path by hand, so only a
    stream that ended itself is reported as one."""
    assert ctrl.start_stream(rate=1e5)["ok"]
    assert ctrl.start_recording(name="hand", format="hdf5")["ok"]
    assert wait_for(lambda: ctrl.recorder.state()["chunks_written"] > 0, timeout=5.0)
    out = ctrl.stop_stream()
    assert out["ok"] and out["recording"]["stopped_reason"] == "stopped", out


# --- preset-save beside another handle on the file ---------------------------

def test_preset_save_while_another_handle_has_the_file_open(ctrl):
    assert ctrl.save_preset(name="p")["ok"]
    path = os.path.join(ctrl.presets_dir, "p.json")
    with open(path, encoding="utf-8"):          # as another process's load holds it
        out = ctrl.save_preset(name="p")
    assert out["ok"], out
    assert not [f for f in os.listdir(ctrl.presets_dir) if f.endswith(".part")]
    with open(path, encoding="utf-8") as fh:
        assert json.load(fh)["name"] == "p"
    assert ctrl.load_preset(name="p")["ok"]


# --- the DAQ plan warns of a trigger that cannot work -------------------------

def daq_warnings(ctrl, **kw):
    out = ctrl.plan_daq(bits=10, rate=10_000.0, files=1, **kw)
    assert out["ok"], out
    return out["projection"]["warnings"]


def test_the_daq_plan_warns_of_a_level_out_of_the_sources_window(ctrl):
    # A is on ±5 V: a level of 6 V is clamped to 5 V and armed anyway.
    warned = daq_warnings(ctrl, trigger="normal", source="A", level=6.0)
    assert any("6 V is at or beyond channel A's -5..5 V" in w
               and "waits for ever" in w for w in warned), warned
    warned = daq_warnings(ctrl, trigger="auto", source="A", level=-7.0)
    assert any("auto timer" in w for w in warned), warned
    warned = daq_warnings(ctrl, trigger="normal", source="A", level=-6.0,
                          direction="ABOVE")
    assert any("ABOVE is always met" in w for w in warned), warned
    # In reach, or the trigger off: nothing to say.
    assert daq_warnings(ctrl, trigger="normal", source="A", level=0.5) == []
    assert daq_warnings(ctrl, trigger="off", source="A", level=6.0) == []


def test_the_daq_plan_warns_of_a_trigger_source_that_is_off(ctrl):
    assert "B" not in [c.label for c in ctrl.scope.enabled_channels]
    warned = daq_warnings(ctrl, trigger="normal", source="B", level=0.0)
    assert "trigger source B is switched off" in warned, warned


# --- CLI usage errors are structured under --json ------------------------------

@pytest.mark.parametrize("argv, says", [
    (["--json", "sweep-set", "--levle", "0.5"], "unrecognized arguments: --levle"),
    (["sweep-set", "--level", "abc", "--json"], "invalid float value: 'abc'"),
    (["--json", "channel-set", "--channel", "Z"], "invalid choice: 'Z'"),
    (["--json", "channel-set", "--channel", "A", "--enabled", "ture"],
     "expected true or false"),
])
def test_a_cli_usage_error_under_json_is_one_json_document(argv, says, capsys):
    from picoscope_4824a import cli
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == cli.EXIT_USAGE
    out = capsys.readouterr()
    assert out.err == ""
    doc = json.loads(out.out)
    assert doc["ok"] is False and doc["error_type"] == "UsageError"
    assert says in doc["error"], doc


def test_a_cli_usage_error_without_json_is_still_prose(capsys):
    from picoscope_4824a import cli
    with pytest.raises(SystemExit) as exc:
        cli.main(["sweep-set", "--levle", "0.5"])
    assert exc.value.code == cli.EXIT_USAGE
    out = capsys.readouterr()
    assert out.out == "" and "unrecognized arguments" in out.err
