"""Loose ends from the controller lanes: the generator's state, shutdown with
the generator on, and a stream stop that times out.

* status() reports the generator as this process last set it, including a
  change whose caller had already been told it timed out (m25: it can still
  apply, and the generator then turns on after "failed").
* shutdown() turns the generator off once it has ended a block capture or a
  DAQ run, or when a siggen-off was refused (even on a generator this process
  never set): the panel's own siggen-off just before it is refused while
  either holds the device. Otherwise it leaves the generator as the caller
  set it.
* StreamSession.stop() used to forget a thread that had not exited, so every
  other start then went ahead beside a thread still inside the driver.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from picoscope_4824a import ps4000a as ps                    # noqa: E402
from picoscope_4824a.controller import ScopeController       # noqa: E402
from test_controller_races import rig, wait_for              # noqa: E402,F401

PICO_BUSY = 0x27


@pytest.fixture
def sim(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


def record_siggen(drv, hold_s=0.0):
    """Log every SetSigGenBuiltIn's peak-to-peak (µV) in the driver's log,
    taking *hold_s* inside the call."""
    def call(handle, offset, pk_to_pk, *rest):
        time.sleep(hold_s)
        drv.log.append((threading.current_thread().name, f"SigGen {pk_to_pk.value}"))
        return ps.PICO_OK
    drv.ps4000aSetSigGenBuiltIn = call


def siggen_log(drv):
    return [c for _, c in drv.log if c.startswith("SigGen") or c == "CloseUnit"]


def test_status_reports_the_generator(sim):
    assert sim.status()["siggen"] == {"on": None}, "not set by this process yet"
    assert sim.set_siggen(wave="SQUARE", frequency=500.0, amplitude=1.0)["ok"]
    gen = sim.status()["siggen"]
    assert gen["on"] is True
    assert (gen["wave"], gen["frequency_hz"], gen["amplitude_vpp"]) == ("SQUARE", 500.0, 1.0)
    assert sim.siggen_off()["ok"]
    assert sim.status()["siggen"] == {"on": False}


def test_a_change_its_caller_gave_up_on_is_reported_once_it_lands(rig, monkeypatch):
    ctrl, drv = rig()
    drv.ps4000aGetUnitInfo = lambda *a: ps.PICO_OK         # for status()
    record_siggen(drv, hold_s=1.3)
    real = ctrl.sweep.result_of
    monkeypatch.setattr(ctrl.sweep, "result_of",
                        lambda call, timeout_s=10.0: real(call, timeout_s=0.1))
    assert ctrl.start_sweep(mode="none", time_per_div=1e-4)["ok"]
    out = ctrl.set_siggen(frequency=100.0, amplitude=1.0)
    assert out["ok"] is False and "outcome unknown" in out["error"], out
    assert wait_for(lambda: "SigGen 1000000" in siggen_log(drv), timeout=3.0)
    time.sleep(0.05)
    assert ctrl.status()["siggen"]["on"] is True, "it applied after all"


def test_shutdown_switches_the_generator_off_after_cancelling_a_capture(rig):
    ctrl, drv = rig(ready_after=None)                      # never ready
    record_siggen(drv)
    assert ctrl.set_siggen(frequency=100.0, amplitude=1.0)["ok"]
    shot = threading.Thread(target=ctrl.capture_block,
                            kwargs={"samples": 1000, "rate": 1e6, "timeout": 30.0})
    shot.start()
    assert wait_for(lambda: ctrl._capturing)
    refused = ctrl.siggen_off()                            # what the panel does first
    assert refused["ok"] is False and "block capture" in refused["error"]
    ctrl.shutdown()
    shot.join(timeout=5.0)
    assert siggen_log(drv) == ["SigGen 1000000", "SigGen 0", "CloseUnit"]


def test_shutdown_switches_the_generator_off_after_stopping_a_daq_run(rig):
    ctrl, drv = rig(ready_after=None)
    record_siggen(drv)
    assert ctrl.set_siggen(frequency=100.0, amplitude=1.0)["ok"]
    assert ctrl.start_daq(bits=10, rate=1e5, files=1, name="gen")["ok"]
    refused = ctrl.siggen_off()
    assert refused["ok"] is False and "DAQ run" in refused["error"]
    ctrl.shutdown()
    assert siggen_log(drv) == ["SigGen 1000000", "SigGen 0", "CloseUnit"]


def test_shutdown_leaves_a_generator_it_never_set_alone(rig):
    ctrl, drv = rig()
    record_siggen(drv)
    ctrl.shutdown()
    assert siggen_log(drv) == ["CloseUnit"]


def test_shutdown_leaves_a_generator_on_when_it_ended_nothing(rig):
    # With nothing running and no off asked for, the generator is the
    # caller's: `pico siggen` with no server runs it and then shuts down.
    ctrl, drv = rig()
    record_siggen(drv)
    assert ctrl.set_siggen(frequency=100.0, amplitude=1.0)["ok"]
    ctrl.shutdown()
    assert siggen_log(drv) == ["SigGen 1000000", "CloseUnit"]


def test_shutdown_finishes_a_refused_siggen_off_after_the_capture_ended(rig):
    # The capture ends on its own between the refused off and shutdown.
    ctrl, drv = rig(ready_after=0.3)
    record_siggen(drv)
    assert ctrl.set_siggen(frequency=100.0, amplitude=1.0)["ok"]
    shot = threading.Thread(target=ctrl.capture_block,
                            kwargs={"samples": 1000, "rate": 1e6, "timeout": 5.0})
    shot.start()
    assert wait_for(lambda: ctrl._capturing)
    assert ctrl.siggen_off()["ok"] is False
    shot.join(timeout=5.0)
    assert not ctrl._capturing
    ctrl.shutdown()
    assert siggen_log(drv) == ["SigGen 1000000", "SigGen 0", "CloseUnit"]


def test_shutdown_finishes_a_refused_siggen_off_on_a_generator_it_never_set(rig):
    # An earlier process left the generator on, so this one has it as "on"
    # None; the panel's refused off must still be finished.
    ctrl, drv = rig(ready_after=None)
    record_siggen(drv)
    assert ctrl.start_daq(bits=10, rate=1e5, files=1, name="gen")["ok"]
    refused = ctrl.siggen_off()
    assert refused["ok"] is False and "DAQ run" in refused["error"]
    ctrl.shutdown()
    assert siggen_log(drv) == ["SigGen 0", "CloseUnit"]


def test_an_off_that_landed_is_not_sent_again(rig, sim, monkeypatch):
    ctrl, drv = rig()
    record_siggen(drv)
    assert ctrl.siggen_off()["ok"]
    ctrl.shutdown()
    assert siggen_log(drv) == ["SigGen 0", "CloseUnit"]
    # Nor after a reopen, when the generator reads "on" None again.
    assert sim.siggen_off()["ok"]
    assert sim.close()["ok"] and sim.open()["ok"]
    offs = []
    monkeypatch.setattr(sim.scope, "signal_generator_off", lambda: offs.append(1))
    sim.shutdown()
    assert offs == []


def test_pico_siggen_without_a_server_leaves_the_generator_running(monkeypatch):
    from picoscope_4824a import cli, registry
    from picoscope_4824a.sim import SimScope
    at_close = []
    real_close = SimScope.close

    def close(self):
        at_close.append(self._siggen["on"])
        real_close(self)
    monkeypatch.setattr(SimScope, "close", close)
    out = cli._call_local(registry.by_name("siggen"),
                          {"frequency": 100.0, "amplitude": 1.0}, None,
                          simulate=True)
    assert out["ok"], out
    assert at_close == [True], "the command's own generator was switched off"


def stream_on_a_slow_driver(ctrl, drv, hold_s):
    """A running stream whose next poll stays inside the driver *hold_s*."""
    hold, inside = threading.Event(), threading.Event()

    def poll(*args):
        if hold.is_set():
            hold.clear()
            inside.set()
            time.sleep(hold_s)
        return PICO_BUSY
    drv.ps4000aGetStreamingLatestValues = poll
    assert ctrl.start_stream(rate=100_000.0)["ok"]
    hold.set()
    assert inside.wait(2.0)


def test_a_stream_that_has_not_stopped_still_holds_the_device(rig):
    ctrl, drv = rig()
    stream_on_a_slow_driver(ctrl, drv, hold_s=1.0)
    assert ctrl.session.stop(timeout_s=0.1) is False
    started = ctrl.start_sweep(mode="none", time_per_div=1e-4)
    assert started["ok"] is False and "stream" in started["error"], started
    shot = ctrl.capture_block(samples=1000, rate=1e6, timeout=1.0)
    assert shot["ok"] is False and "stream" in shot["error"], shot
    # Once the thread has left the driver, the device is free again.
    assert wait_for(lambda: not ctrl.session.active, timeout=3.0)
    assert ctrl.start_sweep(mode="none", time_per_div=1e-4)["ok"]


def test_stream_stop_says_so_when_the_thread_is_still_inside_the_driver(rig, monkeypatch):
    ctrl, drv = rig()
    stream_on_a_slow_driver(ctrl, drv, hold_s=1.0)
    real = ctrl.session.stop
    monkeypatch.setattr(ctrl.session, "stop",
                        lambda timeout_s=0.1: real(timeout_s=timeout_s))
    out = ctrl.stop_stream()
    assert out["ok"] is False and out["stopped"] is False, out
    assert wait_for(lambda: ctrl.stop_stream()["stopped"] is True, timeout=3.0)
