"""The *hardware* block-capture path, driven by a stand-in for ps4000a.dll.

The simulator has its own capture_block, so the sweep tests never touch the
code that actually runs on the rig. This does: :class:`PicoScope4824A` is built
with a fake driver that implements just the block-mode calls and becomes
"ready" when told to, so the polling loop, the wall-clock timeout, the
cancellation path and the triggered/auto classification are all exercised
exactly as they run against the real DLL — with no scope and no DLL needed.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a import ps4000a as ps                       # noqa: E402
from picoscope_4824a.ps4000a import Channel, PicoError, Range    # noqa: E402
from picoscope_4824a.ps4000a import ThresholdDirection as D      # noqa: E402
from picoscope_4824a.scope import CaptureCancelled, PicoScope4824A  # noqa: E402
from picoscope_4824a.sweep import SweepSession                    # noqa: E402

N = 1000                   # samples per capture
RATE = 1e6                 # -> timebase 79, 1000 ns: 1 ms of collection
PRE = 400


class FakeDriver:
    """Just enough of ps4000a.dll for :meth:`PicoScope4824A.capture_block`.

    A block becomes ready *ready_after* seconds after RunBlock (never, if
    None), and GetValues writes a known value into every registered buffer.
    *fail* maps a call name to a status it returns once; *armed* follows the
    device: RunBlock arms it, Stop disarms it.
    """

    def __init__(self, ready_after):
        self.ready_after = ready_after
        self.t_run = None
        self.pre = None
        self.buffers = []
        self.calls = []
        self.fail = {}
        self.armed = False

    def _note(self, name):
        self.calls.append(name)
        return ps.PICO_OK

    def ps4000aGetTimebase2(self, handle, timebase, n, interval, max_samples, seg):
        interval._obj.value = ps.timebase_to_interval_ns(timebase.value)
        max_samples._obj.value = 1 << 20
        return self._note("GetTimebase2")

    def ps4000aSetDataBuffer(self, handle, channel, ptr, n, seg, mode):
        self.buffers.append((ptr, n.value))
        return self._note("SetDataBuffer")

    def ps4000aSetSimpleTrigger(self, *args):
        return self._note("SetSimpleTrigger")

    def ps4000aSetChannel(self, *args):
        return self._note("SetChannel")

    def ps4000aRunBlock(self, handle, pre, post, timebase, indisposed, seg, cb, param):
        self.t_run = time.perf_counter()
        self.pre = pre.value
        interval_s = ps.timebase_to_interval_ns(timebase.value) * 1e-9
        indisposed._obj.value = int(round((pre.value + post.value) * interval_s * 1000))
        self.armed = True
        return self._note("RunBlock")

    def ps4000aIsReady(self, handle, ready):
        if "IsReady" in self.fail:
            return self.fail.pop("IsReady")
        due = (self.ready_after is not None
               and time.perf_counter() - self.t_run >= self.ready_after)
        ready._obj.value = 1 if due else 0
        return ps.PICO_OK

    def ps4000aGetValues(self, handle, start, got, ratio, mode, seg, overflow):
        if "GetValues" in self.fail:
            return self.fail.pop("GetValues")
        for ptr, n in self.buffers:
            for i in range(n):
                ptr[i] = 1000
        overflow._obj.value = 0
        return self._note("GetValues")

    def ps4000aStop(self, handle):
        self.armed = False
        return self._note("Stop")


def make_scope(monkeypatch, ready_after):
    driver = FakeDriver(ready_after)
    monkeypatch.setattr(ps, "load_library", lambda *a, **k: driver)
    scope = PicoScope4824A()
    scope._open = True                    # as if ps4000aOpenUnit had succeeded
    return scope, driver


def wait_for(predicate, timeout=3.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if predicate():
            return True
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


def arm(scope, auto_ms):
    scope.set_simple_trigger(True, Channel.A, 0.5, D.RISING, 0, auto_ms)


def capture(scope, **kw):
    kw.setdefault("timeout_s", 5.0)
    return scope.capture_block(n_samples=N, sample_rate_hz=RATE,
                               pre_trigger_samples=PRE, **kw)


def test_normal_mode_capture_is_triggered_at_the_pre_trigger_index(monkeypatch):
    scope, driver = make_scope(monkeypatch, ready_after=0.05)
    arm(scope, auto_ms=0)
    cap = capture(scope)
    assert driver.pre == PRE
    assert cap.trigger_index == PRE
    assert cap.triggered is True
    assert cap.n_samples == N
    assert cap.volts["A"][0] == pytest.approx(1000 * 5.0 / ps.MAX_ADC)
    assert cap.wait_s == pytest.approx(0.05 - 0.001, abs=0.02)
    assert driver.calls[-2:] == ["GetValues", "Stop"]


def test_a_capture_back_before_the_auto_timeout_was_triggered(monkeypatch):
    scope, _ = make_scope(monkeypatch, ready_after=0.001 + 0.05)
    arm(scope, auto_ms=300)
    assert capture(scope).triggered is True


def test_a_capture_back_at_the_auto_timeout_was_not(monkeypatch):
    scope, _ = make_scope(monkeypatch, ready_after=0.001 + 0.2)
    arm(scope, auto_ms=150)
    cap = capture(scope)
    assert cap.triggered is False
    assert cap.wait_s >= 0.15


def test_trigger_off_means_no_trigger_facts(monkeypatch):
    scope, _ = make_scope(monkeypatch, ready_after=0.01)
    scope.set_simple_trigger(False)
    cap = capture(scope)
    assert cap.trigger_index is None and cap.triggered is None


def test_the_timeout_is_a_wall_clock_deadline(monkeypatch):
    """The old loop added 1 ms per ~14 ms Event.wait, so this would have run
    for several seconds before giving up."""
    scope, driver = make_scope(monkeypatch, ready_after=None)
    arm(scope, auto_ms=0)
    t = time.perf_counter()
    with pytest.raises(PicoError):
        capture(scope, timeout_s=0.3)
    assert time.perf_counter() - t < 0.6
    assert driver.calls[-1] == "Stop"
    assert "GetValues" not in driver.calls


def test_cancelling_stops_the_driver_and_reads_nothing(monkeypatch):
    scope, driver = make_scope(monkeypatch, ready_after=None)
    arm(scope, auto_ms=0)
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()
    t = time.perf_counter()
    with pytest.raises(CaptureCancelled):
        capture(scope, timeout_s=None, cancel=cancel)
    assert time.perf_counter() - t < 0.4
    assert driver.calls[-1] == "Stop"
    assert "GetValues" not in driver.calls


def test_pre_trigger_must_leave_a_post_trigger_sample(monkeypatch):
    scope, _ = make_scope(monkeypatch, ready_after=0.01)
    with pytest.raises(ValueError):
        scope.capture_block(n_samples=N, sample_rate_hz=RATE, pre_trigger_samples=N)


@pytest.mark.parametrize("failing", ["IsReady", "GetValues"])
def test_a_driver_error_still_stops_the_block(monkeypatch, failing):
    """A block left armed after an error is still armed when the loop re-arms
    on top of it after its pause — or for good, if the operator stops then."""
    scope, driver = make_scope(monkeypatch, ready_after=0.01)
    driver.fail[failing] = 0x43
    arm(scope, auto_ms=0)
    with pytest.raises(PicoError):
        capture(scope)
    assert driver.calls[-1] == "Stop"
    assert not driver.armed


def test_a_block_is_read_with_the_range_and_trigger_it_was_armed_with(monkeypatch):
    """Changed while the block waits, the range and trigger must not be the
    ones the samples are converted and judged by."""
    scope, driver = make_scope(monkeypatch, ready_after=0.2)
    arm(scope, auto_ms=0)
    out = {}
    t = threading.Thread(target=lambda: out.update(cap=capture(scope)))
    t.start()
    time.sleep(0.05)
    scope.set_channel(Channel.A, True, voltage_range=Range.R_2V)
    scope.set_simple_trigger(False)
    t.join(2.0)
    cap = out["cap"]
    assert cap.volts["A"][0] == pytest.approx(1000 * 5.0 / ps.MAX_ADC)
    assert cap.ranges == {"A": 5.0}
    assert cap.triggered is True and cap.trigger_index == PRE


# --------------------------------------------------------------------------
# timebases on the device path
# --------------------------------------------------------------------------

def test_slow_timebase_survives_the_float32_interval(monkeypatch):
    """n2: GetTimebase2 hands the interval back as a float32. At 10 s/div with
    15 samples every candidate rounded to just below the ideal 6.67 s, all
    eight were refused, and the sweep went to error with
    PICO_INVALID_TIMEBASE."""
    scope, _ = make_scope(monkeypatch, ready_after=None)
    tb, interval_ns = scope.find_timebase(15 / 100.0, 15)
    assert tb == 533_333_333
    assert interval_ns == ps.timebase_to_interval_ns(tb)      # exact, not float32

    sweeps = SweepSession(scope)
    sweeps.start(mode="normal", level=0.5, time_per_div=10.0, samples=15)
    try:
        wait_for(lambda: sweeps.state()["plan"] is not None
                 or sweeps.state()["error"])
        st = sweeps.state()
        assert st["error"] is None and st["phase"] == "armed"
        assert st["plan"]["timebase"] == 533_333_333
    finally:
        assert sweeps.stop()


def test_find_timebase_still_never_goes_faster_than_asked(monkeypatch):
    scope, _ = make_scope(monkeypatch, ready_after=None)
    for rate in (1e6, 3e5, 7.7e4, 1.0, 0.15):
        tb, interval_ns = scope.find_timebase(rate)
        assert 1e9 / interval_ns <= rate * (1 + 1e-12)
        assert 1e9 / ps.timebase_to_interval_ns(tb - 1) > rate


@pytest.mark.parametrize("enabled, interval_ns", [(1, 12.5), (8, 25.0)])
def test_device_plan_takes_the_nearer_timebase(monkeypatch, enabled, interval_ns):
    """m15 on the driver path: 100 µs/div at 65,536 samples is 80,000 at
    80 MS/s with 1-4 channels, not 40,000 at 40 MS/s; with 5-8 the ceiling
    keeps it at 40 MS/s."""
    scope, _ = make_scope(monkeypatch, ready_after=None)
    for ch in list(Channel)[:enabled]:
        scope.set_channel(ch, True)
    sweeps = SweepSession(scope)
    sweeps.configure(time_per_div=1e-4, samples=65536)
    plan = sweeps._plan_for(sweeps.config, 1)
    assert plan.interval_ns == interval_ns
    assert plan.n_samples - 1 == round(1e-3 / (interval_ns * 1e-9))


def test_a_rate_past_the_slowest_timebase_is_refused_not_wrapped(monkeypatch):
    """n2 follow-up: judging candidates on the exact interval let 0.01 Hz pass
    as timebase 7,999,999,999. The driver takes a uint32, so ctypes wrapped
    that to 3,705,032,703: the block ran at 46.3 s a sample while the plan,
    and a DAQ file's fsamp, said 100 s."""
    scope, driver = make_scope(monkeypatch, ready_after=0.0)
    seen = []
    real = driver.ps4000aGetTimebase2

    def get_timebase2(handle, timebase, *rest):
        seen.append(timebase.value)
        return real(handle, timebase, *rest)

    driver.ps4000aGetTimebase2 = get_timebase2
    with pytest.raises(PicoError, match="slowest"):
        scope.find_timebase(0.01, 4)
    with pytest.raises(PicoError, match="slowest"):
        scope.capture_block(n_samples=4, sample_rate_hz=0.01, timeout_s=5.0)
    assert "RunBlock" not in driver.calls
    assert seen == []                     # nothing wrapped reached the driver

    # The slowest timebase itself still works, and is what the driver sees.
    slowest_ns = ps.timebase_to_interval_ns(ps.TIMEBASE_MAX)
    tb, interval_ns = scope.find_timebase(1e9 / slowest_ns, 4)
    assert tb == ps.TIMEBASE_MAX and interval_ns == slowest_ns
    assert seen == [ps.TIMEBASE_MAX]
