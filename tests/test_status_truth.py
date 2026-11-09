"""What the scope says about itself: the corner indicator, the error state,
the plan readout, and that saying it never calls the driver.

Status is polled every 700 ms by the page and the dashboard, from HTTP
threads, while a sweep or DAQ thread owns the device. So these pin two kinds
of claim. That the answer describes now: the settings as they are, a scope
that has stopped, a trigger that is arriving. And that no answer is bought
with a driver call beside the acquisition's own: the device object is not
thread-safe, and the real DLL's thread-safety is unknown.

Against the simulator and a stand-in for ps4000a.dll; no scope needed.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a import ps4000a as ps                     # noqa: E402
from picoscope_4824a import registry                          # noqa: E402
from picoscope_4824a.controller import ScopeController        # noqa: E402
from picoscope_4824a.ps4000a import Channel, PicoError        # noqa: E402
from picoscope_4824a.sim import SimScope                      # noqa: E402

from test_capture_block import make_scope                      # noqa: E402
from test_controller_races import FakeDriver, wait_for         # noqa: E402


@pytest.fixture
def ctrl(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path / "rec"),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


def sample(fn, seconds, step=0.05):
    """fn() every *step* s for *seconds*: what a poll would have seen."""
    out = []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        out.append(fn())
        time.sleep(step)
    return out


class OwnedDriver(FakeDriver):
    """The race tests' driver, which logs the thread of every call, plus the
    calls an open and the read-only commands make."""

    def __init__(self, getvalues_s=0.0, **kw):
        super().__init__(**kw)
        self.getvalues_s = getvalues_s        # every loop GetValues takes this
        self.ping_status = ps.PICO_OK         # what PingUnit answers
        self.ping_s = 0.0                     # how long PingUnit takes
        self.open_s = 0.0                     # how long OpenUnit takes

    def ps4000aOpenUnit(self, handle, serial):
        self.handle_open = True                   # a CloseUnit before it ended it

        def body():
            time.sleep(self.open_s)
            handle._obj.value = 1
        return self._call("OpenUnit", body)

    def ps4000aMaximumValue(self, handle, mx):
        def body():
            mx._obj.value = ps.MAX_ADC
        return self._call("MaximumValue", body)

    def ps4000aGetUnitInfo(self, handle, buf, n, required, info):
        def body():
            buf.value = b"FAKE/%d" % info.value
        return self._call("GetUnitInfo", body)

    def ps4000aPingUnit(self, handle):
        def body():
            time.sleep(self.ping_s)
            return self.ping_status
        return self._call("PingUnit", body)

    def ps4000aSigGenArbitraryMinMaxValues(self, handle, mn, mx, lo, hi):
        def body():
            mn._obj.value, mx._obj.value = -32768, 32767
            lo._obj.value, hi._obj.value = 1, 16384
        return self._call("SigGenArbitraryMinMaxValues", body)

    def ps4000aGetAnalogueOffset(self, handle, rng, coupling, mx, mn):
        def body():
            mx._obj.value, mn._obj.value = 2.5, -2.5
        return self._call("GetAnalogueOffset", body)

    def ps4000aGetValues(self, handle, start, got, ratio, mode, seg, overflow):
        if self.getvalues_s and threading.current_thread().name.startswith("ps4000a"):
            time.sleep(self.getvalues_s)      # a big block crossing USB 2.0
        return super().ps4000aGetValues(handle, start, got, ratio, mode, seg,
                                        overflow)


@pytest.fixture
def owned(tmp_path, monkeypatch):
    """A controller on the real PicoScope4824A code over OwnedDriver, opened
    through open() as the panel opens it."""
    made = []

    def make(**kw):
        drv = OwnedDriver(**kw)
        monkeypatch.setattr(ps, "load_library", lambda *a, **k: drv)
        c = ScopeController(simulate=False, recordings_dir=str(tmp_path / "rec"),
                            presets_dir=str(tmp_path / "presets"))
        assert c.open()["ok"]
        made.append(c)
        return c, drv

    yield make
    for c in made:
        c.shutdown()


# --------------------------------------------------------------------------
# m12 — the corner indicator
# --------------------------------------------------------------------------

def test_indicator_after_reconfigure(ctrl):
    """The last sweep's "Trig'd" stood for the whole auto timeout (5 s here)
    after the level moved out of the signal's reach."""
    assert ctrl.start_sweep(mode="auto", auto_ms=5000, level=0.0)["ok"]
    assert wait_for(lambda: ctrl.sweep.state()["indicator"] == "trig'd", timeout=3.0)
    ctrl.set_sweep(level=3.0)                      # the sine peaks at 1.5 V
    seen = sample(lambda: ctrl.sweep.state()["indicator"], 1.0, step=0.02)
    assert seen[0] == "armed", seen[:5]
    assert set(seen) == {"armed"}, sorted(set(seen))


def test_free_run_to_auto_does_not_say_free_run(ctrl):
    assert ctrl.start_sweep(mode="none")["ok"]
    assert wait_for(lambda: ctrl.sweep.state()["sweeps"] >= 2)
    assert ctrl.sweep.state()["indicator"] == "free-run"
    ctrl.set_sweep(mode="auto", auto_ms=5000, level=3.0)
    seen = sample(lambda: ctrl.sweep.state()["indicator"], 0.5, step=0.02)
    assert set(seen) == {"armed"}, sorted(set(seen))


@pytest.mark.parametrize("change", ["range", "coupling"])
def test_indicator_after_a_channel_change(ctrl, change):
    """A channel change re-arms the scope as a sweep setting does, but the
    last sweep's Trig'd stood until the 5 s auto timer fired (after the
    range change, beside a warning that the trigger could never fire)."""
    # A on the generator: a 1 Vpp sine on 1.5 V DC, level 1.5 V.
    assert ctrl.set_siggen(wave="SINE", frequency=1000, amplitude=1.0,
                           offset=1.5)["ok"]
    assert ctrl.start_sweep(mode="auto", auto_ms=5000, level=1.5,
                            time_per_div=1e-3)["ok"]
    assert wait_for(lambda: ctrl.sweep.state()["indicator"] == "trig'd", timeout=3.0)
    if change == "range":                 # ±1 V: 1.5 V is out of the window
        assert ctrl.set_channel("A", range="R_1V")["ok"]
    else:                                 # AC takes the 1.5 V away
        assert ctrl.set_channel("A", range="R_5V", coupling="AC")["ok"]
    seen = sample(lambda: ctrl.sweep.state()["indicator"], 1.0, step=0.02)
    assert set(seen) == {"armed"}, sorted(set(seen))


def test_a_steady_trigger_reads_trigd_again_after_a_channel_change(ctrl):
    """Armed lasts until the first sweep on the new inputs, no longer."""
    assert ctrl.start_sweep(mode="auto", auto_ms=5000, level=0.0)["ok"]
    assert wait_for(lambda: ctrl.sweep.state()["indicator"] == "trig'd", timeout=3.0)
    assert ctrl.set_channel("B", enabled=True, range="R_2V")["ok"]
    assert wait_for(lambda: ctrl.sweep.state()["indicator"] == "trig'd"
                    and ctrl.sweep.latest().plan.channels == ("A", "B"),
                    timeout=1.0)


def test_no_wait_with_steady_trigger(owned):
    """Every capture triggers at once, but each takes 0.4 s to cross USB.
    Wait was timed from the last sweep, transfer and all, so a steady
    trigger blinked Wait."""
    c, drv = owned(getvalues_s=0.4, ready_after=0.003)
    assert c.start_sweep(mode="normal", level=0.5)["ok"]
    seen = sample(lambda: c.sweep.state()["indicator"], 3.0)
    assert c.sweep.state()["sweeps"] >= 4
    assert "wait" not in seen, seen
    assert "trig'd" in seen


def test_auto_mode_says_wait_when_the_auto_timer_is_overdue(owned):
    """A capture that has not come back long after the auto timer should
    have fired is waiting on something: auto mode never said so."""
    c, drv = owned(ready_after=None)               # never ready
    assert c.start_sweep(mode="auto")["ok"]        # 200 ms auto timer
    assert c.sweep.state()["indicator"] == "armed"
    assert wait_for(lambda: c.sweep.state()["indicator"] == "wait", timeout=2.0)


def test_auto_mode_firing_on_its_timer_never_says_wait(ctrl):
    assert ctrl.start_sweep(mode="auto", level=3.0)["ok"]
    seen = sample(lambda: ctrl.sweep.state()["indicator"], 2.0)
    assert "wait" not in seen and "auto" in seen, sorted(set(seen))


def test_normal_mode_without_a_trigger_still_says_wait(ctrl):
    assert ctrl.start_sweep(mode="normal", level=3.0)["ok"]
    assert wait_for(lambda: ctrl.sweep.state()["indicator"] == "wait", timeout=1.0)


def test_the_device_reports_ready_before_the_transfer(monkeypatch):
    scope, driver = make_scope(monkeypatch, ready_after=0.0)
    seen = []
    scope.capture_block(n_samples=1000, sample_rate_hz=1e6,
                        on_ready=lambda: seen.append(list(driver.calls)))
    assert seen and "RunBlock" in seen[0] and "GetValues" not in seen[0]
    assert "GetValues" in driver.calls


def test_the_simulator_reports_ready_too():
    sim = SimScope()
    sim.open()
    seen = []
    sim.capture_block(n_samples=1000, sample_rate_hz=1e6,
                      on_ready=lambda: seen.append(1))
    assert seen == [1]


# --------------------------------------------------------------------------
# m13 — a scope stopped during its error backoff
# --------------------------------------------------------------------------

def test_stop_during_error_shows_stopped(ctrl):
    assert ctrl.start_sweep(mode="auto")["ok"]
    assert wait_for(lambda: ctrl.sweep.state()["sweeps"] >= 1)
    assert ctrl.set_channel("A", enabled=False)["ok"]
    assert wait_for(lambda: ctrl.sweep.state()["phase"] == "error")
    assert ctrl.stop_sweep()["ok"]
    assert ctrl.set_channel("A", enabled=True)["ok"]
    for st in (ctrl.sweep.state(), ctrl.status()["sweep"]):
        assert st["phase"] == "stopped" and st["indicator"] == "stop", st
        assert st["error"] is None
        assert st["last_error"] == "no channels are enabled"
    # The next run starts clean.
    assert ctrl.start_sweep()["ok"]
    st = ctrl.sweep.state()
    assert st["error"] is None and st["last_error"] is None


# --------------------------------------------------------------------------
# m14 / n1 — the plan readout and its warnings while stopped
# --------------------------------------------------------------------------

def test_plan_preview_when_stopped(ctrl):
    """After a run at 1 ms/div on A, setting 100 ns/div on A-E still read
    '2001 samples at 200 kS/s, channels [A]' until the next Run."""
    assert ctrl.start_sweep(mode="none")["ok"]
    assert wait_for(lambda: ctrl.sweep.state()["sweeps"] >= 1)
    assert ctrl.stop_sweep()["ok"]
    ctrl.set_sweep(time_per_div=1e-7)
    for ch in "BCDE":
        assert ctrl.set_channel(ch, enabled=True)["ok"]
    st = ctrl.sweep.state()
    plan = st["plan"]
    assert plan["channels"] == list("ABCDE")
    assert plan["rate_hz"] == 40e6 and plan["n_samples"] == 41
    assert any("tops out at 40 MS/s" in w for w in st["warnings"]), st["warnings"]

    assert ctrl.start_sweep()["ok"]
    assert wait_for(lambda: ctrl.sweep.latest() is not None
                    and ctrl.sweep.latest().plan.channels == tuple("ABCDE"))
    assert ctrl.sweep.latest().plan.to_dict() == plan
    assert ctrl.sweep.state()["plan"] == plan


def test_plan_readout_before_the_first_run(ctrl):
    plan = ctrl.sweep.state()["plan"]
    assert plan is not None
    assert plan["n_samples"] == 2001 and plan["rate_hz"] == pytest.approx(200e3)


def test_samples_warning_while_stopped_follows_the_settings(ctrl):
    ctrl.set_sweep(time_per_div=1e-3, samples=10)
    warnings = ctrl.sweep.state()["warnings"]
    assert any("samples is set to 10" in w for w in warnings), warnings
    ctrl.set_sweep(samples=2000)
    assert ctrl.sweep.state()["warnings"] == []


def test_samples_warning_reads_naturally(ctrl):
    """n1: 'only 11 samples per sweep (samples is set to 10)' — 'only' more
    than was asked for. The count includes a sample at each edge."""
    assert ctrl.start_sweep(mode="none", time_per_div=1e-3, samples=10)["ok"]
    assert wait_for(lambda: ctrl.sweep.state()["sweeps"] >= 1)
    st = ctrl.sweep.state()
    assert st["plan"]["n_samples"] == 11
    (w,) = st["warnings"]
    assert w.startswith("samples is set to 10, so each sweep is just 11 "
                        "samples"), w
    assert "only" not in w


@pytest.mark.parametrize("samples, n", [(45, 41), (49, 41), (30, 29)])
def test_samples_warning_blames_the_step_when_it_cut_the_count(ctrl, samples, n):
    """At 100 ns/div the counts on offer near these are 29, 41 and 81: 45
    asked for gets 41, and raising it to 49 would not change that."""
    st = ctrl.set_sweep(time_per_div=1e-7, samples=samples)["sweep"]
    assert st["plan"]["n_samples"] == n
    (w,) = st["warnings"]
    assert "samples is set to" not in w, w
    assert w == (f"only {n} samples per sweep — timebases step in 12.5 ns, "
                 f"and this is the nearest count to the {samples} asked for")


def test_a_timebase_the_driver_refuses_is_stepped_past(ctrl, monkeypatch):
    """The plan is worked out by arithmetic, but on the sweep thread the
    driver still has the last word: a timebase it refuses (here 0, 80 MS/s)
    is stepped past as find_timebase does, rather than failing every retry."""
    real = SimScope.get_timebase

    def refusing(self, timebase, n_samples=1000, segment=0):
        if timebase == 0:
            raise PicoError(0x0E, "ps4000aGetTimebase2", "timebase=0 (refused)")
        return real(self, timebase, n_samples, segment)

    monkeypatch.setattr(SimScope, "get_timebase", refusing)
    assert ctrl.start_sweep(mode="none", time_per_div=1e-7, samples=2000)["ok"]
    assert wait_for(lambda: ctrl.sweep.state()["sweeps"] >= 3), ctrl.sweep.state()
    st = ctrl.sweep.state()
    assert st["phase"] == "armed" and st["error"] is None, st
    assert st["plan"]["rate_hz"] == 40e6 and st["plan"]["n_samples"] == 41


# --------------------------------------------------------------------------
# the arithmetic timebase agrees with the timebase search
# --------------------------------------------------------------------------

def _sim_with(n_channels):
    s = SimScope()
    s.open()
    for i, ch in enumerate(Channel):
        s.set_channel(ch, i < n_channels)
    return s


RATES = sorted({*np.logspace(-1.7, 9.5, 120).tolist(), 80e6, 40e6, 26.7e6,
                1e9 / 12.5, 1e9 / 25, 1e9 / 37.5, 1e9 / 37.4, 1e9 / 37.6,
                1e6, 1e5, 33_333.0, 0.0186, 0.0187, 0.01})


@pytest.mark.parametrize("n_channels", [1, 4, 5, 8])
def test_timebase_arithmetic_matches_the_search(n_channels):
    sim = _sim_with(n_channels)
    for rate in RATES:
        try:
            want = sim.find_timebase(rate)
        except PicoError as exc:
            with pytest.raises(PicoError) as got:
                ps.timebase_for_rate(rate, n_channels)
            assert got.value.status == exc.status, rate
            continue
        assert ps.timebase_for_rate(rate, n_channels) == want, rate


def test_timebase_arithmetic_matches_the_device_search(monkeypatch):
    """The same, on the real PicoScope4824A code path (channel A only: the
    stand-in driver does not refuse fast timebases for 5-8 channels)."""
    scope, _ = make_scope(monkeypatch, ready_after=None)
    for rate in RATES:
        try:
            want = scope.find_timebase(rate)
        except PicoError:
            with pytest.raises(PicoError):
                ps.timebase_for_rate(rate, 1)
            continue
        assert ps.timebase_for_rate(rate, 1) == want, rate


def test_timebase_arithmetic_refuses_a_rate_that_is_not_positive():
    for rate in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError):
            ps.timebase_for_rate(rate, 1)


# --------------------------------------------------------------------------
# no driver calls from HTTP threads while a loop owns the device
# --------------------------------------------------------------------------

#: A request for every read-only command, and for the changes that are
#: allowed while an acquisition runs (they go to its thread, or are refused).
GET_ARGS = {
    "channel-range-for": {"volts": 1.0},
    "timebase": {"rate": 1e5},
    "daq-plan": {"bits": 12, "rate": 1e5, "files": 1, "name": "x",
                 "trigger": "auto", "source": "A", "level": 0.1},
    "daq-preview": {"since": -1, "max_points": 200, "kind": "asd"},
    "sweep-trace": {"since": -1, "max_points": 200},
    "file-waveform": {"paths": "nothing.h5"},
    "file-spectrum": {"paths": "nothing.h5"},
}
#: list enumerates the USB bus (EnumerateUnits) rather than talking to the
#: open unit, which it cannot see anyway; it is left out here.
SKIP = {"list"}
POSTS = [
    ("open", {}),
    ("sweep-set", {"level": 0.25}),
    ("channel-set", {"channel": "B", "enabled": False, "range": "R_2V",
                     "coupling": "DC", "offset": 0}),
    ("siggen-off", {}),
    ("flash", {"count": 1}),
    ("preset-save", {"name": "own"}),
]


def _hammer(client, rounds=3):
    gets = [c for c in registry.COMMANDS if not c.mutates and c.name not in SKIP]
    answers = {}

    def one_client():
        for _ in range(rounds):
            for cmd in gets:
                r = client.get(cmd.route, params=GET_ARGS.get(cmd.name, {}))
                answers[cmd.name] = r.json()
            for name, body in POSTS:
                answers[name] = client.post(f"/api/{name}", json=body).json()

    threads = [threading.Thread(target=one_client) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30.0)
    return answers


@pytest.mark.parametrize("kind", ["sweep", "daq"])
def test_while_a_loop_runs_only_its_thread_calls_the_driver(owned, kind):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from picoscope_4824a import webapp

    c, drv = owned(ready_after=0.003)
    if kind == "sweep":
        assert c.start_sweep(mode="normal", level=0.5)["ok"]
        loop, owner, what = c.sweep, "ps4000a-sweep", "the scope's sweeps"
    else:
        assert c.start_daq(bits=10, rate=1e5, files=0, name="own",
                           preview=False)["ok"]
        loop, owner, what = c.daq, "ps4000a-daq", "the DAQ run"
    assert wait_for(lambda: owner in [t for t, _ in drv.log], timeout=3.0)

    with TestClient(webapp.create_app(c, manage_lifecycle=False),
                    raise_server_exceptions=False) as client:
        start = len(drv.log)
        answers = _hammer(client)
        end = len(drv.log)
    assert loop.running, "the loop stopped under the requests"
    window = drv.log[start:end]
    strangers = sorted({(t, call) for t, call in window if t != owner})
    assert strangers == [], strangers
    assert any(t == owner for t, _ in window)          # it kept working

    # The answers are still the answers.
    assert answers["status"]["ok"] and answers["status"]["identity"]["serial"]
    assert answers["info"]["info"]["batch_and_serial"] == "FAKE/4"
    assert answers["timebase"]["ok"] and answers["timebase"]["timebase"] == 799
    assert answers["daq-plan"]["projection"]["plan"]["actual_rate_hz"] == 1e5
    assert answers["siggen-info"]["siggen"]["arbitrary"]["buffer_max"] == 16384
    assert answers["ping"]["ok"] and answers["ping"]["pinged"] is False
    # Asked alone: under the hammer it may have found the lock taken.
    assert c.ping() == {"ok": True, "alive": True, "open": True, "pinged": False,
                        "busy": f"the device is in use by {what}"}
    assert not [t for t, call in drv.log[end:] if call == "PingUnit"]


def test_identity_is_read_once_at_open(owned):
    c, drv = owned()
    at_open = len(drv.calls("GetUnitInfo"))
    assert at_open == len(ps.PicoInfo)
    for _ in range(5):
        assert c.status()["identity"]["serial"] == "FAKE/4"
        assert c.info()["ok"]
    assert len(drv.calls("GetUnitInfo")) == at_open
    # Another open may be another unit: read again.
    assert c.close()["ok"] and c.open()["ok"]
    assert len(drv.calls("GetUnitInfo")) == 2 * at_open


def test_idle_commands_still_ask_the_driver(owned):
    """With nothing running, ping pings and the plans are the driver's."""
    c, drv = owned()
    assert c.ping() == {"ok": True, "alive": True, "open": True}
    assert drv.calls("PingUnit")
    before = len(drv.calls("GetTimebase2"))
    assert c.describe_timebase(rate=1e5)["ok"]
    assert c.plan_daq(bits=12, rate=1e5, files=1)["ok"]
    assert len(drv.calls("GetTimebase2")) > before


# --------------------------------------------------------------------------
# ping while an acquisition owns the device, and while a command holds it
# --------------------------------------------------------------------------

@pytest.mark.parametrize("answers", [True, False])
def test_ping_asks_the_unit_on_the_thread_of_a_failing_sweep(owned, answers):
    """A sweep failing on its settings (no channels) is not polling the unit,
    and ping said alive: null although the unit was fine. In its error phase
    it is between captures, so it pings the unit on its own thread."""
    c, drv = owned(ready_after=0.003)
    assert c.start_sweep(mode="auto")["ok"]
    assert c.set_channel("A", enabled=False)["ok"]
    assert wait_for(lambda: c.sweep.state()["phase"] == "error")
    drv.ping_status = ps.PICO_OK if answers else 0x3        # PICO_NOT_FOUND
    start = len(drv.log)
    assert c.ping() == {"ok": True, "alive": answers, "open": True,
                        "pinged": True,
                        "busy": "the device is in use by the scope's sweeps"}
    assert [t for t, call in drv.log[start:] if call == "PingUnit"] == ["ps4000a-sweep"]
    assert c.sweep.running


def test_ping_asks_the_unit_on_the_thread_of_a_failing_daq_run(owned):
    c, drv = owned(ready_after=0.003)
    drv.isready_errors = [0x3] * 100_000        # every capture fails: unplugged?
    assert c.start_daq(bits=10, rate=1e5, files=0, name="own", preview=False)["ok"]
    assert wait_for(lambda: c.daq.state()["phase"] == "error")
    start = len(drv.log)
    out = c.ping()
    assert out["alive"] is True and out["pinged"] is True, out
    assert [t for t, call in drv.log[start:] if call == "PingUnit"] == ["ps4000a-daq"]


def test_ping_answers_in_time_when_the_unit_is_slow_to_answer_the_loop(owned):
    """The CLI gives ping 0.6 s. Once a failing sweep's thread had taken the
    ping off its queue, ping waited up to another second for the unit, and
    the CLI then took the live server for none and opened the unit itself."""
    c, drv = owned(ready_after=0.003)
    assert c.start_sweep(mode="auto")["ok"]
    assert c.set_channel("A", enabled=False)["ok"]
    assert wait_for(lambda: c.sweep.state()["phase"] == "error")
    drv.ping_s = 0.8                            # an unplugged unit, timing out
    t0 = time.perf_counter()
    out = c.ping()
    took = time.perf_counter() - t0
    assert took < 0.5, took
    assert out == {"ok": True, "alive": None, "open": True, "pinged": False,
                   "busy": "the device is in use by the scope's sweeps"}, out
    # Asked on the sweep's own thread, never beside it.
    assert set(drv.calls("PingUnit")) == {"ps4000a-sweep"}
    drv.ping_s = 0.0
    assert c.sweep.running


def test_ping_and_plans_do_not_wait_behind_a_stop(owned):
    """A DAQ stop joins its thread under the controller lock, for seconds
    with a large block in transfer. ping waited behind it, and the CLI,
    which gives ping 0.6 s, then took the live server for none and opened
    the unit itself. timebase and daq-plan (the dashboard's) waited too."""
    c, drv = owned(ready_after=0.003)
    assert c.start_daq(bits=10, rate=1e5, files=0, name="own", preview=False)["ok"]
    drv.wedge_s = 2.0                           # the next transfer takes 2 s
    assert drv.wedged.wait(3.0)
    stopper = threading.Thread(target=c.stop_daq)
    stopper.start()
    assert wait_for(lambda: not c.daq.running, timeout=1.0)
    time.sleep(0.05)                            # the stop now holds the lock
    start = len(drv.log)
    took = {}
    for name, fn in (("ping", c.ping),
                     ("timebase", lambda: c.describe_timebase(rate=1e5)),
                     ("daq-plan", lambda: c.plan_daq(bits=12, rate=1e5, files=1))):
        t0 = time.perf_counter()
        out = fn()
        took[name] = time.perf_counter() - t0
        assert took[name] < 0.5, took
        assert out["ok"], (name, out)
        if name == "ping":
            assert out["alive"] is None and out["open"] is True, out
            assert out["pinged"] is False and out["busy"], out
        elif name == "timebase":
            assert out["timebase"] == 799, out
        else:
            assert out["projection"]["plan"]["actual_rate_hz"] == 1e5, out
    assert stopper.is_alive(), "the stop ended before the answers were timed"
    # Worked out, not asked of the driver beside the DAQ thread's transfer.
    assert [(t, call) for t, call in drv.log[start:] if t != "ps4000a-daq"] == []
    stopper.join(5.0)
    assert c.ping() == {"ok": True, "alive": True, "open": True}


def test_ping_behind_an_open_says_what_it_waits_on(owned):
    """An open holds the lock too, for seconds on a real unit; ping's answer
    named only a stop or a close."""
    c, drv = owned()
    assert c.close()["ok"]
    drv.open_s = 1.0
    start = len(drv.log)
    opener = threading.Thread(target=c.open)
    opener.start()
    assert wait_for(lambda: (opener.name, "OpenUnit") in drv.log[start:])
    t0 = time.perf_counter()
    out = c.ping()
    assert time.perf_counter() - t0 < 0.5
    assert out == {"ok": True, "alive": False, "open": False, "pinged": False,
                   "busy": "another command is in progress (opening, stopping "
                           "or closing the unit can take seconds)"}, out
    opener.join(5.0)
    assert c.ping() == {"ok": True, "alive": True, "open": True}
