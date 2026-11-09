"""The scope's standing trigger mode, and edits that race a single sweep
(audit m10, m11, m18).

* m10: Single is a one-shot on top of the standing mode (auto / normal / none).
  The server keeps that mode, so a reloaded page or a second client still
  knows what Run goes back to.
* m11: whether a single sweep stops is decided under the session lock against
  the settings at that moment, and sweep-run starts or re-arms in one step.
* m18: every state carries config_gen, so a client can tell an answer with
  older settings from one with newer, whichever arrives last.

Against the simulator, whose channel A is a 100 Hz tone of 1.5 V peak on ±5 V:
a level of 0 V fires every period, 3 V never does. No scope needed.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a.controller import ScopeController          # noqa: E402

NEVER = 3.0        # volts: above the simulator's 1.5 V peak


def wait_for(predicate, timeout=5.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if predicate():
            return True
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


@pytest.fixture
def ctrl(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path / "rec"),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


def config(ctrl):
    return ctrl.sweep.state()["config"]


# --------------------------------------------------------------------------
# m10: the standing mode lives on the server
# --------------------------------------------------------------------------

def test_single_keeps_standing_mode(ctrl):
    """Normal -> Single -> it lands: the server still says normal, and a start
    with no mode resumes normal rather than auto or another single."""
    assert ctrl.start_sweep(mode="normal", level=0.0, time_per_div=1e-3)["ok"]
    assert ctrl.set_sweep(mode="single")["ok"]
    wait_for(lambda: not ctrl.sweep.running)
    st = ctrl.sweep.state()
    assert st["stopped_reason"] == "single sweep captured"
    cfg = st["config"]
    # What a freshly loaded page or a second client reads.
    assert cfg["run_mode"] == "normal"
    assert cfg["mode"] == "normal" and cfg["single"] is False

    assert ctrl.start_sweep(level=NEVER)["ok"]
    assert config(ctrl)["mode"] == "normal"
    # Really normal: auto would have fired untriggered after 200 ms.
    time.sleep(0.6)
    assert ctrl.sweep.state()["sweeps"] == 0 and ctrl.sweep.running


def test_single_from_free_run_goes_back_to_free_run(ctrl):
    assert ctrl.start_sweep(mode="none", time_per_div=1e-3)["ok"]
    assert ctrl.set_sweep(mode="single", level=0.0)["ok"]
    assert config(ctrl)["run_mode"] == "none" and config(ctrl)["single"]
    wait_for(lambda: not ctrl.sweep.running)
    assert config(ctrl)["mode"] == "none"


def test_stopping_a_waiting_single_restores_the_standing_mode(ctrl):
    assert ctrl.start_sweep(mode="normal", level=NEVER, time_per_div=1e-3)["ok"]
    assert ctrl.set_sweep(mode="single")["ok"]
    assert config(ctrl)["single"] is True
    out = ctrl.stop_sweep()
    assert out["ok"] and out["clean"]
    cfg = out["sweep"]["config"]
    assert cfg["mode"] == "normal" and cfg["run_mode"] == "normal"
    assert cfg["single"] is False


def test_a_standing_mode_cancels_a_waiting_single(ctrl):
    assert ctrl.start_sweep(mode="normal", level=NEVER, time_per_div=1e-3)["ok"]
    assert ctrl.set_sweep(mode="single")["ok"]
    assert ctrl.set_sweep(mode="auto")["ok"]
    cfg = config(ctrl)
    assert cfg["mode"] == "auto" and cfg["run_mode"] == "auto"
    # Auto fires untriggered, and keeps going: no single is left to stop it.
    wait_for(lambda: ctrl.sweep.state()["sweeps"] >= 2, timeout=3.0)
    assert ctrl.sweep.running


def test_a_preset_keeps_the_standing_mode_not_a_waiting_single(ctrl):
    assert ctrl.start_sweep(mode="normal", level=NEVER, time_per_div=1e-3)["ok"]
    assert ctrl.set_sweep(mode="single")["ok"]
    assert ctrl.save_preset("waiting")["ok"]
    assert ctrl.stop_sweep()["ok"]
    assert ctrl.set_sweep(mode="auto")["ok"]
    loaded = ctrl.load_preset("waiting")
    assert loaded["ok"], loaded
    assert loaded["sweep"]["mode"] == "normal"
    assert loaded["sweep"]["run_mode"] == "normal"


# --------------------------------------------------------------------------
# m10: when a single ends — at the stop, not when the thread is gone
# --------------------------------------------------------------------------

def _slow_exit(ctrl, seconds=0.3):
    """Keep the loop's thread alive *seconds* after the loop has finished:
    the window between a stop and the thread leaving, made wide."""
    orig = ctrl.sweep._work

    def slow():
        orig()
        time.sleep(seconds)

    ctrl.sweep._work = slow


def _stop_in_background(ctrl):
    """stop_sweep on another thread; returns once the scope reads stopped,
    with its thread still on the way out."""
    stopper = threading.Thread(target=ctrl.stop_sweep)
    stopper.start()
    wait_for(lambda: not ctrl.sweep.running)
    assert ctrl.sweep._thread.is_alive()
    return stopper


def test_a_single_stored_while_the_scope_stops_is_kept(ctrl):
    """A sweep-set mode=single after the stop is answered 'stopped' with the
    single stored for the next run, as on a stopped scope. The thread leaving
    afterwards must not take it away."""
    _slow_exit(ctrl)
    assert ctrl.start_sweep(mode="normal", level=NEVER, time_per_div=1e-3)["ok"]
    stopper = _stop_in_background(ctrl)
    reply = ctrl.set_sweep(mode="single")["sweep"]
    assert reply["running"] is False and reply["config"]["single"] is True
    stopper.join(5.0)
    wait_for(lambda: not ctrl.sweep.active)
    cfg = config(ctrl)
    assert cfg["mode"] == "single" and cfg["single"] is True
    assert cfg["run_mode"] == "normal"


def test_a_single_stored_after_one_landed_is_kept(ctrl):
    _slow_exit(ctrl)
    assert ctrl.start_sweep(mode="single", level=0.0, time_per_div=1e-3)["ok"]
    wait_for(lambda: not ctrl.sweep.running)
    assert ctrl.sweep._thread.is_alive()
    reply = ctrl.set_sweep(mode="single", level=NEVER)["sweep"]
    assert reply["running"] is False and reply["config"]["single"] is True
    wait_for(lambda: not ctrl.sweep.active)
    assert config(ctrl)["single"] is True


def test_answers_while_the_scope_stops_say_what_it_keeps(ctrl):
    """A single armed on a running scope ends with the Stop, at once: a change
    made while the thread is leaving is answered with the standing mode, and
    that is what stays."""
    _slow_exit(ctrl)
    assert ctrl.start_sweep(mode="normal", level=NEVER, time_per_div=1e-3)["ok"]
    assert ctrl.set_sweep(mode="single")["sweep"]["running"] is True
    stopper = _stop_in_background(ctrl)
    reply = ctrl.set_sweep(level=2.5)["sweep"]
    stopper.join(5.0)
    wait_for(lambda: not ctrl.sweep.active)
    assert reply["config"] == config(ctrl)
    assert config(ctrl)["mode"] == "normal" and config(ctrl)["single"] is False


def test_a_loop_that_dies_ends_its_single(ctrl):
    """No stop was asked for, so the thread leaving is where the single ends."""
    def boom(sweep):
        raise RuntimeError("bang")

    assert ctrl.set_sweep(mode="normal")["ok"]
    ctrl.sweep._hold = boom            # fails as the sweep lands, outside every handler
    # The crash is deliberate and the loop re-raises it for the log; keep it
    # out of the test report.
    previous, threading.excepthook = threading.excepthook, lambda args: None
    try:
        assert ctrl.start_sweep(mode="single", level=0.0, time_per_div=1e-3)["ok"]
        wait_for(lambda: not ctrl.sweep.active)
    finally:
        threading.excepthook = previous
    st = ctrl.sweep.state()
    assert "bang" in st["stopped_reason"]
    assert st["config"]["mode"] == "normal" and st["config"]["single"] is False


# --------------------------------------------------------------------------
# m11: a change racing a single sweep's completion
# --------------------------------------------------------------------------

def _change_after_first_capture(ctrl, **changes):
    """Make set_sweep(**changes) land after the first triggered capture has
    been taken but before the loop has looked at it: the capture's tail
    (GetValues, conversion), where the race was. Returns the reply box."""
    orig = ctrl.scope.capture_block
    box = {}

    def hooked(*a, **k):
        cap = orig(*a, **k)
        if not box and cap.triggered:
            th = threading.Thread(
                target=lambda: box.setdefault("reply", ctrl.set_sweep(**changes)))
            th.start()
            th.join(2.0)
        return cap

    ctrl.scope.capture_block = hooked
    return box


def test_mode_change_at_single_completion(ctrl):
    """A set_sweep(mode='auto') answered 'running' must not be followed by the
    loop stopping with 'single sweep captured'."""
    box = _change_after_first_capture(ctrl, mode="auto")
    assert ctrl.start_sweep(mode="single", level=0.0, time_per_div=1e-3)["ok"]
    wait_for(lambda: "reply" in box)
    reply = box["reply"]
    assert reply["ok"] and reply["sweep"]["running"] is True
    t0 = ctrl.sweep.state()["sweeps"]
    time.sleep(0.5)
    st = ctrl.sweep.state()
    assert st["running"], st["stopped_reason"]
    assert st["config"]["mode"] == "auto"
    assert st["sweeps"] - t0 >= 3


def test_a_level_change_at_single_completion_gets_its_own_single(ctrl):
    """The sweep that landed was taken at the old level; the single goes on
    and stops on one taken at the new level."""
    box = _change_after_first_capture(ctrl, level=0.1)
    assert ctrl.start_sweep(mode="single", level=0.0, time_per_div=1e-3)["ok"]
    wait_for(lambda: "reply" in box and not ctrl.sweep.running)
    assert box["reply"]["sweep"]["running"] is True
    st = ctrl.sweep.state()
    assert st["stopped_reason"] == "single sweep captured"
    assert st["sweeps"] == 2
    assert ctrl.sweep.latest().config.level == pytest.approx(0.1)


def test_sweep_run_starts_a_stopped_scope_and_rearms_a_running_one(ctrl):
    out = ctrl.run_sweep(mode="single", level=NEVER, time_per_div=1e-3)
    assert out["ok"], out
    assert out["sweep"]["running"] is True and out["sweep"]["config"]["single"]
    thread = ctrl.sweep._thread
    out = ctrl.run_sweep(mode="auto")
    assert out["ok"] and out["sweep"]["running"]
    assert out["sweep"]["config"]["mode"] == "auto"
    wait_for(lambda: ctrl.sweep.state()["sweeps"] >= 2, timeout=3.0)
    # One loop throughout: re-armed, not restarted.
    assert ctrl.sweep._thread is thread and thread.is_alive()


def test_sweep_run_after_a_single_landed_arms_again(ctrl):
    """The page's Single, sent while its last poll still said running: the
    single has landed and the scope stopped. sweep-set only stores the mode;
    sweep-run arms a new single."""
    assert ctrl.start_sweep(mode="single", level=0.0, time_per_div=1e-3)["ok"]
    wait_for(lambda: not ctrl.sweep.running)
    stale = ctrl.set_sweep(mode="single", level=NEVER)
    assert stale["ok"] and stale["sweep"]["running"] is False
    out = ctrl.run_sweep(mode="single")
    assert out["ok"] and out["sweep"]["running"] is True


def test_sweep_run_waits_for_a_single_thread_on_its_way_out(ctrl):
    """Between a single landing and its thread exiting, sweep-start refuses
    ('still finishing'); sweep-run lets the thread go and starts."""
    orig = ctrl.sweep._work

    def slow_exit():
        orig()
        time.sleep(0.3)            # landed and stopping, thread still alive

    ctrl.sweep._work = slow_exit
    assert ctrl.start_sweep(mode="single", level=0.0, time_per_div=1e-3)["ok"]
    wait_for(lambda: not ctrl.sweep.running)
    assert ctrl.sweep._thread.is_alive()
    out = ctrl.run_sweep(mode="single", level=NEVER)
    assert out["ok"], out
    assert out["sweep"]["running"] is True


def test_sweep_run_refuses_what_sweep_start_refuses(ctrl):
    assert ctrl.start_stream(rate=1e4)["ok"]
    out = ctrl.run_sweep(mode="auto")
    assert not out["ok"] and "stream" in out["error"]
    assert ctrl.stop_stream()["ok"]
    assert not ctrl.run_sweep(level=float("nan"))["ok"]
    assert ctrl.close()["ok"]
    out = ctrl.run_sweep(mode="auto")
    assert not out["ok"] and "not open" in out["error"]


# --------------------------------------------------------------------------
# m18: config_gen
# --------------------------------------------------------------------------

def test_config_gen_counts_effective_changes_only(ctrl):
    g0 = ctrl.sweep.state()["config_gen"]
    assert ctrl.set_sweep(level=0.2)["sweep"]["config_gen"] == g0 + 1
    # The same settings again change nothing, so the number stands.
    assert ctrl.set_sweep(level=0.2)["sweep"]["config_gen"] == g0 + 1
    assert ctrl.set_sweep()["sweep"]["config_gen"] == g0 + 1
    # A refused change changes nothing either.
    assert not ctrl.set_sweep(position=101)["ok"]
    assert ctrl.sweep.state()["config_gen"] == g0 + 1
    started = ctrl.start_sweep(mode="normal", level=0.0, time_per_div=1e-3)
    assert started["sweep"]["config_gen"] == g0 + 2
    # Every surface that carries the state carries the number.
    assert ctrl.sweep_trace()["state"]["config_gen"] == g0 + 2
    assert ctrl.status()["sweep"]["config_gen"] == g0 + 2


def test_config_gen_moves_when_a_single_gives_way(ctrl):
    """The mode changes back when a single lands, and that is a change of
    settings like any other: a client holding the single's number takes it."""
    started = ctrl.start_sweep(mode="single", level=0.0, time_per_div=1e-3)
    g = started["sweep"]["config_gen"]
    wait_for(lambda: not ctrl.sweep.running)
    st = ctrl.sweep.state()
    assert st["config_gen"] > g and st["config"]["mode"] == "auto"
