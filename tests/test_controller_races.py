"""Two clients at once: the controller's serialisation and its teardown.

The page, the dashboard's scope card, the CLI and an agent can all drive one
controller at the same time, so every command can land in the middle of
another. These tests make each such overlap happen on purpose, against the
*real* :class:`PicoScope4824A` code path with a stand-in for ps4000a.dll that
models the device behind it: its ranges, whether a block is armed, which
thread is inside which call, and whether the handle has been closed. No DLL is
loaded and no unit is opened.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a import controller as controller_mod      # noqa: E402
from picoscope_4824a import ps4000a as ps                    # noqa: E402
from picoscope_4824a import registry, usphere_h5              # noqa: E402
from picoscope_4824a.controller import ScopeController        # noqa: E402
from picoscope_4824a.ps4000a import Range                     # noqa: E402

h5py = pytest.importorskip("h5py")

PICO_INVALID_HANDLE = 0x0C
PICO_BUSY = 0x27


class FakeDriver:
    """Enough of ps4000a.dll for the block paths, with a model of the device."""

    def __init__(self, ready_after=0.003):
        self.ready_after = ready_after        # s after RunBlock; None = never
        self.setchannel_s = 0.0               # how long SetChannel takes
        self.setchannel_entered = threading.Event()
        self.closeunit_s = 0.0
        self.wedge_s = 0.0                    # the next loop GetValues takes this long
        self.wedged = threading.Event()       # set while it does
        self.isready_errors = []              # statuses IsReady returns first
        self.lock = threading.Lock()
        self.ranges = {}                      # device side: channel -> Range value
        self.armed = False                    # RunBlock arms, Stop disarms
        self.handle_open = True
        self.t_run = None
        self.buffers = []
        self.inflight = {}                    # thread name -> call it is inside
        self.overlaps = []                    # (thread, call, other thread, other call)
        self.log = []                         # (thread, call), in order
        self.triggers = []                    # (threshold counts, source's device range)
        self.blocks = []                      # device ranges at RunBlock and at ready

    def _call(self, name, body=None):
        me = threading.current_thread().name
        with self.lock:
            for other, call in self.inflight.items():
                if other != me:
                    self.overlaps.append((me, name, other, call))
            self.inflight[me] = name
            self.log.append((me, name))
        try:
            if not self.handle_open:
                return PICO_INVALID_HANDLE
            out = body() if body is not None else None
            return ps.PICO_OK if out is None else out
        finally:
            with self.lock:
                self.inflight.pop(me, None)

    def calls(self, name):
        return [t for t, c in self.log if c == name]

    # --- the calls ---------------------------------------------------------

    def ps4000aSetChannel(self, handle, channel, enabled, coupling, rng, offset):
        def body():
            self.setchannel_entered.set()
            time.sleep(self.setchannel_s)
            self.ranges[channel.value] = rng.value
        return self._call("SetChannel", body)

    def ps4000aGetTimebase2(self, handle, timebase, n, interval, max_samples, seg):
        def body():
            interval._obj.value = ps.timebase_to_interval_ns(timebase.value)
            max_samples._obj.value = 1 << 24
        return self._call("GetTimebase2", body)

    def ps4000aSetDataBuffer(self, handle, channel, ptr, n, seg, mode):
        def body():
            self.buffers.append((ptr, n.value))
        return self._call("SetDataBuffer", body)

    def ps4000aSetSimpleTrigger(self, handle, enable, source, threshold, direction,
                                delay, auto_ms):
        def body():
            self.triggers.append((threshold.value, self.ranges.get(source.value)))
        return self._call("SetSimpleTrigger", body)

    def ps4000aRunBlock(self, handle, pre, post, timebase, indisposed, seg, cb, param):
        def body():
            self.armed = True
            self.t_run = time.perf_counter()
            self.blocks.append({"at_run": dict(self.ranges)})
            interval_s = ps.timebase_to_interval_ns(timebase.value) * 1e-9
            indisposed._obj.value = int(round((pre.value + post.value)
                                              * interval_s * 1000))
        return self._call("RunBlock", body)

    def ps4000aIsReady(self, handle, ready):
        def body():
            if self.isready_errors:
                return self.isready_errors.pop(0)
            due = (self.ready_after is not None
                   and time.perf_counter() - self.t_run >= self.ready_after)
            if due:
                self.blocks[-1].setdefault("at_ready", dict(self.ranges))
            ready._obj.value = 1 if due else 0
        return self._call("IsReady", body)

    def ps4000aGetValues(self, handle, start, got, ratio, mode, seg, overflow):
        def body():
            if self.wedge_s and threading.current_thread().name.startswith("ps4000a"):
                wedge, self.wedge_s = self.wedge_s, 0.0
                self.wedged.set()
                time.sleep(wedge)                 # a transfer that takes its time
                self.wedged.clear()
            bufs, self.buffers = self.buffers, []
            for ptr, n in bufs:
                np.ctypeslib.as_array(ptr, shape=(n,))[:] = 1000
            overflow._obj.value = 0
        return self._call("GetValues", body)

    def ps4000aStop(self, handle):
        def body():
            self.armed = False
        return self._call("Stop", body)

    def ps4000aCloseUnit(self, handle):
        def body():
            time.sleep(self.closeunit_s)
            self.handle_open = False
        return self._call("CloseUnit", body)

    def ps4000aRunStreaming(self, *args):
        return self._call("RunStreaming")

    def ps4000aGetStreamingLatestValues(self, *args):
        return self._call("GetStreamingLatestValues", lambda: PICO_BUSY)

    def ps4000aFlashLed(self, *args):
        return self._call("FlashLed")

    def ps4000aSetSigGenBuiltIn(self, *args):
        return self._call("SetSigGenBuiltIn")


def thread_alive(loop):
    """The loop's thread is alive, stopping or not."""
    thread = loop._thread
    return thread is not None and thread.is_alive()


def wait_for(predicate, timeout=3.0, step=0.002):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if predicate():
            return True
        time.sleep(step)
    return False


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """Build controllers on a FakeDriver; stop whatever they leave running."""
    made = []

    def make(**kw):
        drv = FakeDriver(**kw)
        monkeypatch.setattr(ps, "load_library", lambda *a, **k: drv)
        ctrl = ScopeController(simulate=False, recordings_dir=str(tmp_path),
                               presets_dir=str(tmp_path / "presets"))
        ctrl.scope._open = True           # as if ps4000aOpenUnit had succeeded
        for ch, cfg in ctrl.scope.channels.items():
            drv.ranges[int(ch)] = int(cfg.voltage_range)
        made.append(ctrl)
        return ctrl, drv

    yield make
    for ctrl in made:
        for loop in (ctrl.sweep, ctrl.daq):
            loop.stop(timeout_s=3.0)
        ctrl.session.stop()


def short_stops(ctrl, monkeypatch, seconds=0.2):
    """Make a plain stop() give up after *seconds* rather than 5 s."""
    for loop in (ctrl.sweep, ctrl.daq):
        real = loop.stop
        monkeypatch.setattr(
            loop, "stop",
            lambda timeout_s=seconds, reason="stopped", real=real:
                real(timeout_s=timeout_s, reason=reason))


def threshold_for(volts, rng):
    return ps.volts_to_adc(volts, rng)


# --------------------------------------------------------------------------
# m1 — a device change in flight while an acquisition starts
# --------------------------------------------------------------------------

def test_set_channel_racing_start_daq_records_the_range_it_digitised_on(rig):
    """start_daq lands while SetChannel is still on its way to the device.

    Without the lock the run's plan read the old range, so every file said
    ±5 V while the unit digitised on ±2 V.
    """
    for trial in range(3):
        ctrl, drv = rig(ready_after=0.1)
        drv.setchannel_s = 0.03
        changed = {}
        t = threading.Thread(target=lambda: changed.update(
            r=ctrl.set_channel("A", True, "R_2V")))
        t.start()
        assert drv.setchannel_entered.wait(2.0)
        started = ctrl.start_daq(bits=12, rate=1e5, files=1, name=f"race{trial}",
                                 preview=False)
        t.join(3.0)
        assert started["ok"], started
        assert wait_for(lambda: not thread_alive(ctrl.daq), timeout=5.0)
        assert changed["r"]["ok"], changed

        path = ctrl.daq.latest().path
        recorded = usphere_h5.read_module(
            path, usphere_h5.PICOSCOPE_MODULE)["channel_ranges_volts"][0]
        block = drv.blocks[-1]
        assert Range(block["at_run"][0]).volts == recorded
        assert Range(block["at_ready"][0]).volts == recorded == 2.0


def test_set_channel_racing_start_sweep_arms_on_the_final_range(rig):
    """A normal-mode sweep that armed with the old range stayed armed at the
    wrong threshold: nothing re-arms it."""
    for _ in range(3):
        ctrl, drv = rig(ready_after=None)
        drv.setchannel_s = 0.03
        changed = {}
        t = threading.Thread(target=lambda: changed.update(
            r=ctrl.set_channel("A", True, "R_2V")))
        t.start()
        assert drv.setchannel_entered.wait(2.0)
        assert ctrl.start_sweep(mode="normal", source="A", level=0.5)["ok"]
        t.join(3.0)
        assert changed["r"]["ok"], changed
        assert wait_for(lambda: drv.armed)
        time.sleep(0.05)                      # any re-arm would have happened
        threshold, device_range = drv.triggers[-1]
        assert device_range == int(Range.R_2V)
        assert threshold == threshold_for(0.5, Range.R_2V)
        assert ctrl.stop_sweep()["ok"]


class LockSpy:
    """Stands in for the controller's RLock and notes every thread that takes it."""

    def __init__(self, lock):
        self._lock = lock
        self.holders = set()

    def acquire(self, *args, **kwargs):
        got = self._lock.acquire(*args, **kwargs)
        if got:
            self.holders.add(threading.current_thread().name)
        return got

    def release(self):
        self._lock.release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()


def test_device_changes_cannot_deadlock_a_running_scope(rig):
    """_on_device queues changes for the sweep thread under the controller
    lock, and load_preset's apply runs there. That is safe only because no
    loop thread ever takes the lock: check both halves, with several clients
    hammering a free-running scope."""
    ctrl, drv = rig(ready_after=0.002)
    spy = ctrl._lock = LockSpy(ctrl._lock)
    assert ctrl.save_preset("soak")["ok"]
    assert ctrl.start_sweep(mode="none")["ok"]
    worst, failures = [0.0], []

    def hammer(fn):
        end = time.perf_counter() + 1.0
        while time.perf_counter() < end:
            t = time.perf_counter()
            r = fn()
            worst[0] = max(worst[0], time.perf_counter() - t)
            if not r["ok"]:
                failures.append(r)

    clients = [
        lambda: ctrl.set_channel("A", True, "R_2V"),
        lambda: ctrl.flash_led(1),
        lambda: ctrl.set_siggen(),
        lambda: ctrl.load_preset("soak"),
        lambda: ctrl.set_sweep(level=0.1),
    ]
    threads = [threading.Thread(target=hammer, args=(fn,)) for fn in clients]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10.0)
    assert not any(t.is_alive() for t in threads), "a client is stuck"
    assert failures == []
    assert worst[0] < 2.0
    assert not [n for n in spy.holders if n.startswith("ps4000a")]
    assert ctrl.stop_sweep()["ok"]
    assert drv.overlaps == []


# --------------------------------------------------------------------------
# m3 — device changes in the middle of a one-shot block capture
# --------------------------------------------------------------------------

def test_no_device_change_mid_capture(rig, tmp_path):
    ctrl, drv = rig(ready_after=0.3)
    path = str(tmp_path / "shot.h5")
    out = {}
    t = threading.Thread(target=lambda: out.update(r=ctrl.capture_block(
        samples=1000, rate=1e6, timeout=5, save=path)))
    t.start()
    assert wait_for(lambda: drv.armed)
    time.sleep(0.1)
    changed = ctrl.set_channel("A", True, "R_2V")
    trigger = ctrl.set_trigger(enabled=False)
    t.join(3.0)

    assert changed["ok"] is False and "block capture" in changed["error"]
    assert trigger["ok"] is False and "block capture" in trigger["error"]
    assert drv.ranges[0] == int(Range.R_5V)
    cap = out["r"]["capture"]
    assert cap["volts"]["A"][0] == pytest.approx(1000 * 5.0 / ps.MAX_ADC, rel=1e-4)
    with h5py.File(path, "r") as f:
        assert f["A"].attrs["range_volts"] == 5.0


# --------------------------------------------------------------------------
# m7 — a start that lands while close() is closing
# --------------------------------------------------------------------------

def test_start_during_close_cannot_leave_an_orphan_loop(rig):
    for _ in range(5):
        ctrl, drv = rig(ready_after=None)
        drv.closeunit_s = 0.05
        assert ctrl.start_sweep(mode="normal")["ok"]
        assert wait_for(lambda: drv.armed)
        late = {}

        def start_once_closing():
            wait_for(ctrl.sweep._stopping.is_set, timeout=3.0, step=0.0005)
            late["r"] = ctrl.start_sweep(mode="normal")

        t = threading.Thread(target=start_once_closing)
        t.start()
        time.sleep(0.01)
        assert ctrl.close()["ok"]
        t.join(3.0)
        assert late["r"]["ok"] is False and "not open" in late["r"]["error"]
        assert not thread_alive(ctrl.sweep)

        # Re-opened: nothing may start sweeping by itself.
        blocks = len(drv.blocks)
        drv.handle_open = True
        ctrl.scope._open = True
        time.sleep(0.1)
        assert not ctrl.sweep.running
        assert len(drv.blocks) == blocks
        assert ctrl.close()["ok"]


# --------------------------------------------------------------------------
# m5 — a stop that times out while a transfer is still in the driver
# --------------------------------------------------------------------------

def test_an_unclean_stop_keeps_the_device_busy(rig, monkeypatch):
    ctrl, drv = rig(ready_after=0.002)
    short_stops(ctrl, monkeypatch)
    monkeypatch.setattr(controller_mod, "SETTLE_MARGIN_S", 0.3, raising=False)
    assert ctrl.start_sweep(mode="none")["ok"]
    drv.wedge_s = 1.5
    assert drv.wedged.wait(2.0)

    stopped = ctrl.stop_sweep()
    assert stopped["ok"] is False
    assert stopped["clean"] is False and stopped["stopped"] is False
    assert "finishing" in stopped["error"]

    for refused in (ctrl.start_stream(),
                    ctrl.start_daq(bits=12, rate=1e5, files=1, preview=False),
                    ctrl.capture_block(samples=1000),
                    ctrl.start_sweep(),
                    ctrl.set_trigger(enabled=False)):
        assert refused["ok"] is False and "finishing" in refused["error"], refused

    # close() waits a while for the transfer, then refuses rather than
    # closing the unit under it.
    closed = ctrl.close()
    assert closed["ok"] is False and "finishing" in closed["error"]
    assert ctrl.scope.is_open and not drv.calls("CloseUnit")

    assert wait_for(lambda: not thread_alive(ctrl.sweep), timeout=3.0)
    assert ctrl.close()["ok"]
    assert drv.calls("CloseUnit")
    assert drv.overlaps == []


def test_close_waits_for_a_transfer_rather_than_closing_under_it(rig, monkeypatch):
    ctrl, drv = rig(ready_after=0.002)
    short_stops(ctrl, monkeypatch)
    assert ctrl.start_sweep(mode="none")["ok"]
    drv.wedge_s = 0.8
    assert drv.wedged.wait(2.0)
    assert ctrl.close()["ok"]
    assert not thread_alive(ctrl.sweep)
    assert drv.calls("CloseUnit")
    assert drv.overlaps == []


def test_shutdown_never_closes_the_unit_under_a_transfer(rig, monkeypatch):
    ctrl, drv = rig(ready_after=0.002)
    short_stops(ctrl, monkeypatch)
    monkeypatch.setattr(controller_mod, "SETTLE_MARGIN_S", 0.3, raising=False)
    assert ctrl.start_sweep(mode="none")["ok"]
    drv.wedge_s = 1.2
    assert drv.wedged.wait(2.0)
    ctrl.shutdown()                            # never raises
    assert not drv.calls("CloseUnit")
    assert drv.overlaps == []

    assert wait_for(lambda: not thread_alive(ctrl.sweep), timeout=3.0)
    ctrl.shutdown()
    assert drv.calls("CloseUnit")
    assert not ctrl.scope.is_open


# --------------------------------------------------------------------------
# m6 — close() and shutdown() during a one-shot block capture
# --------------------------------------------------------------------------

@pytest.mark.parametrize("teardown", ["close", "shutdown"])
def test_teardown_cancels_and_waits_for_a_block_capture(rig, teardown):
    ctrl, drv = rig(ready_after=None)                 # a trigger that never comes
    out = {}

    def shoot():
        out["r"] = ctrl.capture_block(samples=1000, rate=1e6, timeout=5)
        out["t"] = time.perf_counter()

    t = threading.Thread(target=shoot, name="http-capture")
    t.start()
    assert wait_for(lambda: drv.armed)
    time.sleep(0.2)
    t_teardown = time.perf_counter()
    getattr(ctrl, teardown)()
    t.join(3.0)

    assert out["r"]["ok"] is False and "cancelled" in out["r"]["error"]
    assert out["t"] - t_teardown < 0.5
    closing = drv.log.index(("MainThread", "CloseUnit"))
    assert all(thread != "http-capture" for thread, _ in drv.log[closing:])
    assert drv.overlaps == []
    assert not drv.armed


@pytest.mark.parametrize("samples", ["abc", "nan", None, [1, 2]])
def test_a_malformed_capture_leaves_no_capture_running(rig, samples):
    """A value that cannot be cast. The web layer refuses one itself now, but
    the controller is also called in-process (the panel, --local), so it must
    still cope: if its complaint came after the capture was marked as
    running, every change and start was refused from then on, and neither
    close() nor shutdown() would close the unit."""
    if samples is not None:                     # (the web layer drops a None)
        web = pytest.importorskip("picoscope_4824a.webapp")
        with pytest.raises(web.BadParam, match="samples"):
            web._coerce(registry.by_name("capture"), {"samples": samples})
    ctrl, drv = rig()
    shot = ctrl.capture_block(samples=samples)
    assert shot["ok"] is False
    assert ctrl.set_channel("A", True, "R_2V")["ok"]
    assert ctrl.capture_block(samples=1000, rate=1e6, timeout=2)["ok"]
    assert ctrl.close()["ok"]
    assert not ctrl.scope.is_open and drv.calls("CloseUnit")


# --------------------------------------------------------------------------
# changes queued on a scope that is stuck in the driver
# --------------------------------------------------------------------------

def test_changes_queued_on_a_stalled_scope_do_not_hold_up_stop(rig, monkeypatch):
    """Each change waits up to 10 s for the sweep thread. Waited for under the
    controller lock, they queued one behind another, and Stop behind them all.
    Waited for outside it, Stop answers at once — and still nothing can start
    while a change is on its way to the device."""
    ctrl, drv = rig(ready_after=0.002)
    short_stops(ctrl, monkeypatch)
    assert ctrl.start_sweep(mode="none")["ok"]
    drv.wedge_s = 1.5
    assert drv.wedged.wait(2.0)
    results = {}
    changes = []
    for rng in ("R_2V", "R_1V"):
        t = threading.Thread(target=lambda rng=rng: results.update(
            {rng: ctrl.set_channel("A", True, rng)}))
        t.start()
        changes.append(t)
        assert wait_for(lambda: ctrl.sweep._calls)
        time.sleep(0.05)

    t0 = time.perf_counter()
    stopped = ctrl.stop_sweep()
    assert time.perf_counter() - t0 < 0.6
    assert stopped["ok"] is False and "finishing" in stopped["error"]
    refused = ctrl.start_daq(bits=12, rate=1e5, files=1, preview=False)
    assert refused["ok"] is False and "finishing" in refused["error"]

    # The transfer ends; the thread applies both changes, in order, and exits.
    for t in changes:
        t.join(5.0)
    assert results["R_2V"]["ok"] and results["R_1V"]["ok"], results
    assert wait_for(lambda: not thread_alive(ctrl.sweep))
    assert drv.ranges[0] == int(Range.R_1V)
    assert drv.overlaps == []


# --------------------------------------------------------------------------
# shutdown() when a teardown step itself fails
# --------------------------------------------------------------------------

def test_shutdown_does_not_take_a_failed_stop_for_a_finished_one(rig):
    """A stop that raised has not shown the thread left the driver, so shutdown
    asks the thread; it closes the unit only once nothing is running."""
    ctrl, drv = rig(ready_after=0.002)
    assert ctrl.start_sweep(mode="none")["ok"]
    assert wait_for(lambda: drv.calls("GetValues"))

    def broken(loop, reason):
        raise RuntimeError("stop failed")

    ctrl._settle = broken
    try:
        ctrl.shutdown()                         # never raises
        assert not drv.calls("CloseUnit")
        assert thread_alive(ctrl.sweep)
        assert ctrl.stop_sweep()["ok"]
        ctrl.shutdown()                         # still failing, but nothing runs
        assert drv.calls("CloseUnit")
    finally:
        del ctrl._settle
    assert drv.overlaps == []


# --------------------------------------------------------------------------
# m8 — a driver error in a sweep, then a stop during its pause
# --------------------------------------------------------------------------

def test_a_driver_error_mid_sweep_leaves_the_device_idle(rig):
    ctrl, drv = rig(ready_after=None)
    assert ctrl.start_sweep(mode="normal")["ok"]
    assert wait_for(lambda: drv.armed)
    drv.isready_errors.append(0x43)
    assert wait_for(lambda: ctrl.sweep.state()["phase"] == "error")
    assert ctrl.stop_sweep()["ok"]                   # during the 0.5 s pause
    assert not drv.armed
