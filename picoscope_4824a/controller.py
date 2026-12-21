"""The controller — the one command surface, shared by the CLI, the web app and the UI.

Every capability the instrument has is a method here, and every method:

* takes plain JSON-able arguments (strings, numbers, bools) rather than enums
  or driver handles, so a CLI flag or an HTTP form field maps onto it directly;
* returns a plain JSON-able ``dict``; and
* **never raises**. Failures come back as ``{"ok": false, "error": ...}`` with a
  machine-readable ``error_type``.

That last point is what makes the instrument safe to drive unattended. A human
at a GUI can read a traceback and decide what to do; an agent driving the CLI
needs a *result*, every time, in a shape it can branch on. The house style in
the DG822 repo is "never raise: print and return a sentinel"; this is the same
instinct, but the sentinel carries the reason.

:mod:`picoscope_4824a.registry` names each of these methods and describes its
parameters, so the CLI and the HTTP routes are generated rather than written
twice.

The controller owns the whole stack for one scope::

    ScopeController
      ├── PicoScope4824A   the device
      ├── StreamSession    roll mode: the streaming thread
      ├── SweepSession     scope mode: the triggered-sweep thread
      ├── DaqSession       DAQ mode: fixed-length files, usphere schema
      └── StreamRecorder   the disk writer

The device does one acquisition at a time, so the two threads are mutually
exclusive, and so is a one-shot block capture. While sweeps run, every other
change to the device goes through :meth:`ScopeController._on_device`, which
hands it to the sweep thread to apply between captures.

and it is what a mounted web app holds, so a single process owns the exclusive
USB handle while the CLI, the browser and the DAQ panel all talk to it.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import math
import os
import threading
import time
from dataclasses import asdict
from datetime import datetime
from typing import Any, Callable, Optional

import numpy as np

from . import ps4000a as ps
from .ps4000a import (Channel, Coupling, PicoError, RatioMode, Range,
                      ThresholdDirection, WaveType)
from .recorder import (MIN_FREE_BYTES, StreamRecorder, default_recordings_dir,
                       free_bytes, project_disk_usage)
from .scope import (CaptureCancelled, PicoScope4824A, TriggerConfig,
                    check_trigger_args, enumerate_units)
from . import library
from .daq import DaqSession
from .loop import AcquisitionLoop
from .streaming import StreamConfig, StreamSession
from .sweep import SweepSession, trace_encoding


#: How long close() and shutdown() wait, on top of a block's own USB transfer
#: time, for a thread that a timed-out stop left inside the driver.
SETTLE_MARGIN_S = 5.0

#: How long ping, timebase and daq-plan wait for the controller lock before
#: answering without the driver. A stop holds the lock while it joins its
#: thread (seconds, for a large DAQ block), and the CLI takes a server that
#: has not answered ping within 0.6 s for no server at all.
BRIEF_LOCK_S = 0.1

#: How long ping waits for an acquisition in its error phase to ping the
#: unit on its own thread, all told: with BRIEF_LOCK_S, inside the CLI's 0.6 s.
PING_ON_LOOP_S = 0.3


def _presets_dir() -> str:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(here, "presets")


def command(fn: Callable) -> Callable:
    """Wrap a controller method so it always returns a result dict.

    Success passes the method's dict through with ``ok: true`` added; any
    exception becomes ``ok: false`` plus the error type and message. A
    :class:`~picoscope_4824a.ps4000a.PicoError` also carries its numeric status
    and the driver function that produced it, so a caller can branch on the
    exact condition rather than parsing prose.
    """
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs) -> dict:
        try:
            out = fn(self, *args, **kwargs)
            if not isinstance(out, dict):
                out = {"result": out}
            out.setdefault("ok", True)
            return out
        except PicoError as exc:
            return {"ok": False, "error": str(exc), "error_type": "PicoError",
                    "status": exc.status, "status_name": exc.name,
                    "function": exc.function, "command": fn.__name__}
        except (ValueError, TypeError, KeyError) as exc:
            return {"ok": False, "error": str(exc),
                    "error_type": type(exc).__name__, "command": fn.__name__}
        except Exception as exc:
            return {"ok": False, "error": str(exc),
                    "error_type": type(exc).__name__, "command": fn.__name__}
    return wrapper


class ScopeController:
    """Everything you can do to one PicoScope 4824A."""

    def __init__(self, recordings_dir: Optional[str] = None,
                 presets_dir: Optional[str] = None,
                 simulate: bool = False) -> None:
        # The simulator duck-types the device, so nothing below this line
        # knows or cares which one it is holding.
        if simulate:
            from .sim import SimScope
            self.scope = SimScope()
        else:
            self.scope = PicoScope4824A()
        self.simulated = bool(simulate)
        self.session = StreamSession(self.scope)
        self.recordings_dir = recordings_dir or default_recordings_dir()
        self.presets_dir = presets_dir or _presets_dir()
        self.recorder = StreamRecorder(self.scope, self.session,
                                       directory=self.recordings_dir)
        self.sweep = SweepSession(self.scope)
        self.daq = DaqSession(self.scope, self.recordings_dir)
        self._lock = threading.RLock()
        self._capturing = False            # a one-shot block capture is running
        self._capture_cancel = threading.Event()
        self._capture_bound_s = 0.0        # its worst-case transfer time
        self._save_lock = threading.Lock()  # sweep-save: one writer at a time
        self._preset_lock = threading.Lock()  # a preset file: one reader or writer
        # The one-shot capture's trigger, as trigger-set and presets leave it.
        # The device's own trigger is whatever was armed last, a sweep's or a
        # DAQ run's included, so capture re-sends this before every shot.
        self._block_trigger = TriggerConfig()
        # The generator as this process last set it; "on" is None until it
        # has (the unit's own state is not readable).
        self._siggen: dict = {"on": None}
        # A siggen-off asked for since the last set landed (it may have been
        # refused); shutdown finishes it.
        self._siggen_off_asked = False

    def _on_device(self, fn: Callable[[], Any]) -> Any:
        """Apply a device change where it is safe.

        While sweeps run that is the sweep thread, between captures — the device
        object is not thread-safe, and a normal-mode capture may be waiting on a
        trigger that never comes. Otherwise it runs here, directly.

        A DAQ run refuses instead of absorbing the change: its files are a
        dataset, and every one of them is supposed to have been taken with the
        same channels, ranges and rate. Changing that halfway through would
        leave a run whose files quietly disagree.

        Checked and queued (or, with nothing running, applied) under the
        controller lock, so a start cannot read the channels while a change is
        still on its way to the device. A queued change is waited for outside
        the lock: a sweep stalled in the driver would otherwise hold every
        other command, Stop first of all, behind each change in turn. Nothing
        can start meanwhile, because every start refuses while the sweep
        thread is alive and that thread runs the change before it exits.

        *fn* may run on the sweep thread, so it must never take the controller
        lock; and callers must not hold it, or the wait would happen under it.
        """
        with self._lock:
            self._require_open()
            if self.daq.active:
                if not self.daq.running:
                    raise RuntimeError(_FINISHING.format("the DAQ run"))
                raise RuntimeError(
                    "a DAQ run is in progress — stop it first. Every file in a "
                    "run is recorded with the same configuration, so the scope "
                    "cannot be changed while one is running")
            if self._capturing:
                raise RuntimeError("a block capture is running — wait for it "
                                   "or let it time out")
            if self.session.active and not self.session.running:
                raise RuntimeError(_FINISHING.format("the stream"))
            call = self.sweep.submit(fn)
            if call is None:
                return fn()
        return self.sweep.result_of(call)

    def _refuse_if_acquiring(self, what: str) -> None:
        """One acquisition at a time: say which one is in the way."""
        if self.sweep.running:
            raise RuntimeError(f"cannot {what} while the scope is running "
                               "triggered sweeps — stop it first (sweep-stop)")
        if self.session.running:
            raise RuntimeError(f"cannot {what} while streaming — stop the "
                               "stream first (stream-stop)")
        if self.daq.running:
            raise RuntimeError(f"cannot {what} while a DAQ run is in progress "
                               "— stop it first (daq-stop)")
        # Stopped, but a thread is still inside the driver.
        for loop, name in ((self.sweep, "the scope"), (self.daq, "the DAQ run"),
                           (self.session, "the stream")):
            if loop.active:
                raise RuntimeError(f"cannot {what}: " + _FINISHING.format(name))
        if self._capturing:
            raise RuntimeError(f"cannot {what} while a block capture is running")

    def _device_user(self) -> Optional[tuple]:
        """What is calling the driver from its own thread now, if anything:
        (its name, its loop or None).

        While something is, no other thread may call it: the device object is
        not thread-safe. Hold the lock across this and the call it decides,
        or a start can land in between.
        """
        if self._capturing:
            return "a block capture", None
        for loop, name in ((self.sweep, "the scope's sweeps"),
                           (self.daq, "the DAQ run"), (self.session, "the stream")):
            if loop.active:
                return name, loop
        return None

    @contextlib.contextmanager
    def _lock_briefly(self):
        """The lock if it comes within BRIEF_LOCK_S; yields whether it did.

        For answers that can be given without the driver rather than wait
        behind an open, a stop or a close holding the lock for seconds.
        """
        got = self._lock.acquire(timeout=BRIEF_LOCK_S)
        try:
            yield got
        finally:
            if got:
                self._lock.release()

    def _settle(self, loop, reason: str) -> bool:
        """Stop *loop* and wait for its thread to leave the driver. True once it has.

        A stop gives up after 5 s, but one block of 2^24 samples on eight
        channels takes longer than that to cross USB 2.0. So wait as long as
        the plan's transfer could take, plus a margin, before calling it stuck.
        """
        if loop.stop(reason=reason):
            return True
        plan = getattr(loop, "_plan", None)
        bound = _transfer_s(plan.n_samples, len(plan.channels)) if plan else 0.0
        return loop.stop(timeout_s=bound + SETTLE_MARGIN_S, reason=reason)

    def _cancel_capture(self) -> bool:
        """Release a one-shot capture and wait for it to leave the driver.

        True once it has. One already in GetValues finishes its transfer
        first. time.sleep, not Event.wait: a timed wait on Windows rounds up
        to the ~15 ms tick.
        """
        if not self._capturing:
            return True
        self._capture_cancel.set()
        end = time.perf_counter() + self._capture_bound_s + 2.0
        while self._capturing and time.perf_counter() < end:
            time.sleep(0.002)
        return not self._capturing

    # ------------------------------------------------------------------
    # device
    # ------------------------------------------------------------------

    @command
    def list_devices(self) -> dict:
        if self.simulated:
            from .sim import enumerate_units as sim_units
            return {"units": sim_units(), "count": 1, "simulated": True,
                    "driver_path": None}
        units = enumerate_units()
        return {"units": units, "count": len(units),
                "driver_path": ps.library_path()}

    @command
    def open(self, serial: Optional[str] = None) -> dict:
        with self._lock:
            if self.scope.is_open:
                return {"already_open": True, "info": self.scope.info()}
            self.scope.open(serial or None)
            self._siggen = {"on": None}
            self._siggen_off_asked = False
            info = self.scope.info()
            out = {"opened": True, "info": info}
            if self.scope.on_usb2_port:
                out["warning"] = (
                    "This 4824A is a USB 3.0 device on a USB 2.0 port. Sustained "
                    f"streaming is capped near "
                    f"{ps.USB2_AGGREGATE_SAMPLES_PER_SEC / 1e6:.0f} MS/s summed "
                    "over enabled channels (~42 MB/s). Moving it to a USB 3.0 "
                    "port raises that substantially.")
            return out

    @command
    def close(self) -> dict:
        with self._lock:
            busy = []
            if not self._cancel_capture():
                busy.append("a block capture")
            if not self._settle(self.daq, "scope closed"):
                busy.append("the DAQ run")
            if not self._settle(self.sweep, "scope closed"):
                busy.append("the scope")
            if self.recorder.recording:
                self.session.set_sink(None)
                self.recorder.stop()
            if not self.session.stop():
                busy.append("the stream")
            if busy:
                # CloseUnit under a thread still inside the driver is what
                # strands a handle until the unit is re-plugged.
                return {"ok": False, "closed": False, "error_type": "RuntimeError",
                        "error": _FINISHING.format(busy[0])
                                 + " — the unit was left open rather than "
                                   "closed under it", "command": "close"}
            self.scope.close()
            self._siggen = {"on": None}
            self._siggen_off_asked = False
            return {"closed": True}

    @command
    def info(self) -> dict:
        self._require_open()
        return {"info": self.scope.info()}

    @command
    def ping(self) -> dict:
        with self._lock_briefly() as locked:
            if not locked:
                # Rather than make the CLI's 0.6 s probe give up on a live
                # server and open the unit itself, beside it.
                return {"alive": None if self.scope.is_open else False,
                        "open": self.scope.is_open, "pinged": False,
                        "busy": "another command is in progress (opening, "
                                "stopping or closing the unit can take "
                                "seconds)"}
            user = self._device_user()
            if user is None or not self.scope.is_open:
                return {"alive": self.scope.ping(), "open": self.scope.is_open}
            name, loop = user
            # Never from here, beside that acquisition's own driver calls. A
            # sweep or DAQ run in its error phase is between captures, so its
            # thread pings the unit for us at no cost to it.
            call = (loop.submit_while_failing(self.scope.ping)
                    if isinstance(loop, AcquisitionLoop) else None)
        out = {"alive": True, "open": True, "pinged": False,
               "busy": f"the device is in use by {name}"}
        if call is None:
            # Capturing, so it is polling the unit all along, and a unit
            # that stops answering sends it to its error phase.
            return out
        try:
            # No grace once it is running: a unit that slow to answer is in
            # doubt, and the CLI's probe gives up at 0.6 s.
            out["alive"] = bool(loop.result_of(call, timeout_s=PING_ON_LOOP_S,
                                               grace_s=0.0))
            out["pinged"] = True
        except TimeoutError:
            out["alive"] = None
        return out

    @command
    def flash_led(self, count: int = 3) -> dict:
        self._require_open()
        self._on_device(lambda: self.scope.flash_led(int(count)))
        return {"flashed": int(count)}

    @command
    def status(self) -> dict:
        """The whole instrument in one document — what an agent should poll."""
        out: dict[str, Any] = {
            "open": self.scope.is_open,
            "simulated": self.simulated,
            "driver_path": None if self.simulated else ps.library_path(),
            "recordings_dir": self.recordings_dir,
            "free_gb": round(free_bytes(self.recordings_dir) / 1e9, 2),
        }
        if self.scope.is_open:
            out["device"] = self.scope.state()
            try:
                info = self.scope.info()
                out["identity"] = {
                    "variant": info.get("variant_info"),
                    "serial": info.get("batch_and_serial"),
                    "driver": info.get("driver_version"),
                    "usb": info.get("usb_version"),
                    "on_usb2_port": info.get("on_usb2_port"),
                }
            except PicoError:
                pass
        out["stream"] = self.session.state(include_traces=False)
        out["sweep"] = self.sweep.state()
        out["daq"] = self.daq.state()
        out["recorder"] = self.recorder.state()
        # device.trigger is whatever was armed last; capture uses this one.
        out["block_trigger"] = self._block_trigger.to_dict()
        out["siggen"] = dict(self._siggen)
        return out

    # ------------------------------------------------------------------
    # channels
    # ------------------------------------------------------------------

    @command
    def get_channels(self) -> dict:
        self._require_open()
        return {"channels": [c.to_dict() for c in self.scope.channels.values()],
                "enabled": [c.label for c in self.scope.enabled_channels],
                "max_sample_rate_hz": self.scope.max_sample_rate()}

    @command
    def set_channel(self, channel: str, enabled: bool = True,
                    range: str = "R_5V", coupling: str = "DC",
                    offset: float = 0.0) -> dict:
        self._require_open()
        ch = _channel(channel)
        cpl = _coupling(coupling)
        rng = _range(range)
        off = _offset(offset)

        def apply() -> None:
            self._check_offset(off, rng, cpl)
            self.scope.set_channel(ch, enabled=_bool(enabled), coupling=cpl,
                                   voltage_range=rng, analogue_offset=off)

        self._on_device(apply)
        return {"channel": self.scope.channels[ch].to_dict(),
                "enabled_channels": [c.label for c in self.scope.enabled_channels],
                "max_sample_rate_hz": self.scope.max_sample_rate()}

    @command
    def range_for_volts(self, volts: float) -> dict:
        r = Range.from_volts(abs(float(volts)))
        return {"range": r.name, "range_volts": r.volts, "label": r.label}

    # ------------------------------------------------------------------
    # trigger
    # ------------------------------------------------------------------

    @command
    def set_trigger(self, enabled: bool = True, source: str = "A",
                    threshold: float = 0.0, direction: str = "RISING",
                    delay: int = 0, auto_trigger_ms: int = 1000) -> dict:
        # Checked and applied under the lock, so no acquisition can start in
        # between and have its trigger replaced from this thread.
        with self._lock:
            self._require_open()
            if self.daq.running:
                raise RuntimeError(
                    "the DAQ run owns the trigger — stop it, or set its trigger "
                    "with daq-start (trigger, source, level, direction)")
            if self.sweep.running:
                raise RuntimeError(
                    "the running scope owns the trigger — change it with "
                    "sweep-set (source, level, direction, mode), or stop the "
                    "scope first")
            for loop, name in ((self.sweep, "the scope"), (self.daq, "the DAQ run")):
                if loop.active:
                    raise RuntimeError(_FINISHING.format(name))
            if self.session.active and not self.session.running:
                raise RuntimeError(_FINISHING.format("the stream"))
            if self._capturing:
                raise RuntimeError("a block capture is running — wait for it "
                                   "or let it time out")
            trig = TriggerConfig(
                enabled=_bool(enabled), source=_channel(source),
                threshold_volts=_volts("threshold", threshold),
                direction=_direction(direction),
                delay_samples=_whole("delay", delay),
                auto_trigger_ms=_whole("auto_trigger_ms", auto_trigger_ms))
            # Sent now as well, so the device checks the limits (ctypes would
            # wrap them silently) and status shows it; kept for capture.
            self.scope.set_simple_trigger(**_trigger_args(trig))
            self._block_trigger = trig
            return {"trigger": trig.to_dict()}

    def _arm_block_trigger(self) -> None:
        """Send the block trigger, as a sweep's _arm does: on the source's
        range and offset as they are now, the level clamped to its window."""
        trig = self._block_trigger
        lo, hi = self.scope.channels[trig.source].input_window()
        self.scope.set_simple_trigger(**_trigger_args(
            trig, threshold_volts=max(lo, min(hi, trig.threshold_volts))))

    # ------------------------------------------------------------------
    # block capture
    # ------------------------------------------------------------------

    @command
    def describe_timebase(self, rate: float = 1e6) -> dict:
        with self._lock_briefly() as locked:
            self._require_open()
            n = len(self.scope.enabled_channels)
            if locked and self._device_user() is None:
                tb, interval = self.scope.find_timebase(float(rate))
                _, max_samples = self.scope.get_timebase(tb, 1000)
            else:
                # The driver is busy on another thread, or may be about to
                # be: the same answer by arithmetic rather than a call
                # beside that one.
                tb, interval = ps.timebase_for_rate(float(rate), n)
                max_samples = ps.max_block_samples(n)
        return {
            "requested_rate_hz": float(rate),
            "timebase": tb,
            "interval_ns": interval,
            "actual_rate_hz": 1e9 / interval if interval else 0.0,
            "max_samples": max_samples,
            "enabled_channels": n,
            "max_rate_hz": self.scope.max_sample_rate(),
            "note": "80 MS/s with 1-4 channels enabled, 40 MS/s with 5-8.",
        }

    @command
    def capture_block(self, samples: int = 10000, rate: float = 1e6,
                      pre_trigger: int = 0, timeout: float = 10.0,
                      save: Optional[str] = None,
                      max_points: int = 2000) -> dict:
        with self._lock:
            self._require_open()
            self._refuse_if_acquiring("block-capture")
            n = int(samples)
            # Every shot: a stopped sweep or DAQ run leaves its own trigger
            # armed, and a range change since trigger-set moves the counts.
            self._arm_block_trigger()
            trig = self._block_trigger
            # A sweep refuses this; a capture keeps going, as it always has.
            warnings = ([f"trigger source {trig.source.label} is switched off "
                         "— enable it, or trigger on a channel that is on"]
                        if trig.enabled and not self.scope.channels[trig.source].enabled
                        else [])
            # close() and shutdown() release it through this rather than
            # closing the unit under its poll.
            cancel = self._capture_cancel = threading.Event()
            self._capture_bound_s = _transfer_s(n, len(self.scope.enabled_channels))
            # Last, after everything that can raise: only the finally below
            # clears it, and a flag left set refuses every change and start
            # and keeps close() from closing.
            self._capturing = True
        try:
            cap = self.scope.capture_block(
                n_samples=n, sample_rate_hz=float(rate),
                pre_trigger_samples=int(pre_trigger), timeout_s=float(timeout),
                cancel=cancel)
        except CaptureCancelled as exc:
            raise CaptureCancelled("block capture cancelled — the scope is "
                                   "being closed") from exc
        finally:
            self._capturing = False
        out = cap.to_dict(include_data=True, max_points=int(max_points))
        if save:
            out["saved"] = self._save_capture(cap, save)
        return {"capture": out, **({"warnings": warnings} if warnings else {})}

    def _save_capture(self, cap, path: str, ranges: Optional[dict] = None,
                      meta: Optional[dict] = None,
                      ref_index: Optional[int] = None) -> str:
        """Write a block capture to ``.h5`` or ``.csv``, every sample kept.

        Time is measured from *ref_index*: by default the trigger event
        (negative before it), which is what anyone reading a scope shot
        expects, and with no trigger the first sample. A sweep passes the
        sample its screen puts t = 0 at, so a free-run file and the screen
        agree. *ranges* gives the ranges the samples were taken on; without
        it the capture's own are used, and failing those the current ones.

        Written to ``<path>.part`` and renamed, so the name only ever holds a
        whole file.
        """
        path = os.path.abspath(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        ref = cap.trigger_index if ref_index is None else int(ref_index)
        t = (np.arange(cap.n_samples, dtype=np.float64) - (ref or 0)) * (
            cap.interval_ns * 1e-9)
        labels = [c.label for c in cap.channels]
        ranges = ranges or cap.ranges
        # To the millisecond, as a sweep's captured_iso is: cut to the second,
        # a save in the second of its capture read as made before it.
        saved_iso = datetime.now().isoformat(timespec="milliseconds")

        def range_of(ch) -> float:
            if ranges and ch.label in ranges:
                return float(ranges[ch.label])
            return self.scope.channels[ch].voltage_range.volts

        def offset_of(ch) -> float:
            if ch.label in cap.offsets:
                return float(cap.offsets[ch.label])
            return float(self.scope.channels[ch].analogue_offset)

        part = path + ".part"
        try:
            if path.lower().endswith(".csv"):
                # Volts, plus one '# key=value …' line first saying how they
                # were taken, in every file: a line only when something
                # clipped would break readers (pandas) on exactly those files.
                # Read with comment='#' (pandas) or skiprows=2 (numpy); a
                # plain read_csv raises nothing and gives one text column.
                info = dict(meta or {})
                info.setdefault("captured_iso", saved_iso)
                info.update(triggered=cap.triggered, reference_index=ref,
                            interval_ns=cap.interval_ns, saved_iso=saved_iso)
                for ch in cap.channels:
                    info[f"{ch.label}_range_volts"] = range_of(ch)
                    # The columns are input volts; the ADC saw them plus this.
                    info[f"{ch.label}_analogue_offset_volts"] = offset_of(ch)
                    info[f"{ch.label}_overflow"] = bool(cap.overflow.get(ch.label, False))
                # Named for what t = 0 is: an auto-timer or free-run sweep
                # has no trigger event to measure from.
                head = ("time_from_trigger_s" if cap.triggered
                        else "time_s" if ref is None else "time_from_reference_s")
                data = np.column_stack([t] + [cap.volts[l] for l in labels])
                np.savetxt(part, data, delimiter=",", comments="",
                           header="# " + " ".join(f"{k}={_csv_value(v)}"
                                                  for k, v in info.items())
                                  + "\n" + head + ","
                                  + ",".join(f"{l}_volts" for l in labels))
            else:
                import h5py
                with h5py.File(part, "w") as f:
                    f.attrs["instrument"] = "PicoScope 4824A"
                    f.attrs["interval_ns"] = cap.interval_ns
                    f.attrs["n_samples"] = cap.n_samples
                    # A block capture is saved as it is taken; a sweep's meta
                    # says when it was taken.
                    f.attrs["captured_iso"] = saved_iso
                    f.attrs["saved_iso"] = saved_iso
                    f.attrs["max_adc"] = ps.MAX_ADC
                    if cap.trigger_index is not None:
                        f.attrs["trigger_index"] = int(cap.trigger_index)
                    if ref is not None:
                        f.attrs["reference_index"] = int(ref)
                        f.attrs["time_formula"] = ("(index - reference_index)"
                                                   " * interval_ns * 1e-9")
                    if cap.triggered is not None:
                        f.attrs["triggered"] = bool(cap.triggered)
                    for key, value in (meta or {}).items():
                        f.attrs[key] = value
                    for ch in cap.channels:
                        ds = f.create_dataset(ch.label, data=cap.counts[ch.label])
                        ds.attrs["range_volts"] = range_of(ch)
                        # The ADC sees the input plus this, so the counts do.
                        ds.attrs["analogue_offset_volts"] = offset_of(ch)
                        # The driver's over-range bit: counts at the rails are
                        # where the signal was clipped, not where it was.
                        ds.attrs["overflow"] = bool(cap.overflow.get(ch.label, False))
                        ds.attrs["units"] = "adc_counts"
                        ds.attrs["volts_formula"] = ("counts * range_volts / max_adc"
                                                     " - analogue_offset_volts")
            os.replace(part, path)
        except BaseException:
            try:
                os.remove(part)
            except OSError:
                pass
            raise
        return path

    # ------------------------------------------------------------------
    # triggered sweeps (scope mode)
    # ------------------------------------------------------------------

    @command
    def start_sweep(self, mode: Optional[str] = None, source: Optional[str] = None,
                    level: Optional[float] = None, direction: Optional[str] = None,
                    time_per_div: Optional[float] = None,
                    position: Optional[float] = None,
                    samples: Optional[int] = None,
                    auto_ms: Optional[int] = None) -> dict:
        """Run the scope. Settings given here change first; the rest stand."""
        # The open check under the lock: a close() in progress holds it, and
        # the unit only reads as closed once that close() has finished.
        with self._lock:
            self._require_open()
            if self.sweep.running:
                raise RuntimeError("the scope is already running — use sweep-set "
                                   "to change its settings")
            self._refuse_if_acquiring("run the scope")
            state = self.sweep.start(
                mode=mode, source=source, level=level, direction=direction,
                time_per_div=time_per_div, position=position,
                samples=samples, auto_ms=auto_ms)
        return {"sweep": state}

    @command
    def stop_sweep(self) -> dict:
        with self._lock:
            clean = self.sweep.stop()
        return _stopped(clean, "the scope", sweep=self.sweep.state())

    @command
    def set_sweep(self, mode: Optional[str] = None, source: Optional[str] = None,
                  level: Optional[float] = None, direction: Optional[str] = None,
                  time_per_div: Optional[float] = None,
                  position: Optional[float] = None,
                  samples: Optional[int] = None,
                  auto_ms: Optional[int] = None) -> dict:
        """Change settings. A running scope re-arms at once; a stopped one keeps
        them for its next run."""
        return {"sweep": self.sweep.configure(
            mode=mode, source=source, level=level, direction=direction,
            time_per_div=time_per_div, position=position,
            samples=samples, auto_ms=auto_ms)}

    @command
    def run_sweep(self, mode: Optional[str] = None, source: Optional[str] = None,
                  level: Optional[float] = None, direction: Optional[str] = None,
                  time_per_div: Optional[float] = None,
                  position: Optional[float] = None,
                  samples: Optional[int] = None,
                  auto_ms: Optional[int] = None) -> dict:
        """Run the scope with these settings: re-arm it if it is running, start
        it if not. A client choosing between sweep-set and sweep-start from
        what it last saw can be wrong: a single sweep may have landed and
        stopped the scope since, and sweep-set would only store the mode."""
        settings = dict(mode=mode, source=source, level=level,
                        direction=direction, time_per_div=time_per_div,
                        position=position, samples=samples, auto_ms=auto_ms)
        with self._lock:
            self._require_open()
            state = self.sweep.configure_running(**settings)
            if state is None:
                # Stopped, or a single's thread on its way out, which takes
                # milliseconds: let it go (stop() leaves its reason alone).
                # One still inside the driver after that is refused below.
                self.sweep.stop(timeout_s=1.0)
                self._refuse_if_acquiring("run the scope")
                state = self.sweep.start(**settings)
        return {"sweep": state}

    @command
    def sweep_trace(self, since: int = -1, max_points: int = 1000,
                    encoding: str = "float") -> dict:
        return self.sweep.payload(since=_whole("since", since),
                                  max_points=_whole("max_points", max_points),
                                  encoding=trace_encoding(encoding))

    @command
    def save_sweep(self, name: str = "sweep", format: str = "hdf5",
                   sweep_id: int = -1, epoch: Optional[str] = None) -> dict:
        """Save one sweep: the one named by *sweep_id* (and the *epoch* its id
        counts in), or the latest. A running scope has usually moved on from
        the sweep a page shows, so the page names it."""
        sw = self.sweep.held(_whole("sweep_id", sweep_id),
                             None if epoch is None else str(epoch))
        fmt = str(format).lower()
        if fmt not in ("hdf5", "csv"):
            raise ValueError("format must be hdf5 or csv")
        stamp = datetime.fromtimestamp(sw.t_host).strftime("%Y%m%d_%H%M%S")
        # Same pattern as recordings (<name>_<time>); the sweep id keeps two
        # saves within one second apart.
        fname = f"{_safe_name(name, 'sweep name')}_{stamp}_{sw.id}" + (
            ".csv" if fmt == "csv" else ".h5")
        path = os.path.abspath(os.path.join(self.recordings_dir, fname))
        # One save at a time, and a file already there is this same sweep
        # (its capture time and id are in the name), so it is not written
        # again: a double click used to have two writers on one path, and
        # h5py failed one of them ("unable to create file").
        with self._save_lock:
            if not os.path.exists(path):
                self._save_capture(sw.capture, path, ranges=sw.ranges,
                                   meta=sw.meta(), ref_index=sw.trigger_index)
        return {"saved": path, "sweep_id": sw.id, "status": sw.status,
                "n_samples": sw.capture.n_samples,
                "overflow": dict(sw.capture.overflow)}

    # ------------------------------------------------------------------
    # DAQ mode — fixed-length acquisitions as usphere-schema files
    # ------------------------------------------------------------------

    @command
    def start_daq(self, bits: Optional[int] = None, rate: Optional[float] = None,
                  files: Optional[int] = None, name: Optional[str] = None,
                  directory: Optional[str] = None,
                  trigger: Optional[str] = None, source: Optional[str] = None,
                  level: Optional[float] = None, direction: Optional[str] = None,
                  pretrigger: Optional[float] = None,
                  auto_ms: Optional[int] = None,
                  preview: Optional[bool] = None) -> dict:
        """Start a run: *files* acquisitions of 2^*bits* samples at *rate*."""
        with self._lock:
            self._require_open()
            if self.daq.running:
                raise RuntimeError("a DAQ run is already in progress")
            self._refuse_if_acquiring("start a DAQ run")
            state = self.daq.start(
                n_bits=bits, sample_rate=rate, n_files=files, basename=name,
                directory=directory, trigger=trigger, source=source, level=level,
                direction=direction, pretrigger=pretrigger, auto_ms=auto_ms,
                preview=(_bool(preview) if preview is not None else None))
        return {"daq": state}

    @command
    def stop_daq(self) -> dict:
        with self._lock:
            clean = self.daq.stop(reason="stopped")
        return _stopped(clean, "the DAQ run", daq=self.daq.state())

    @command
    def finish_daq(self) -> dict:
        """End the run after the record under way: nothing captured is lost."""
        with self._lock:
            how, clean = self.daq.finish()
        if how == "stopped":
            return _stopped(clean, "the DAQ run", finishing=False, daq=self.daq.state())
        return {"finishing": how == "finishing", "daq": self.daq.state()}

    @command
    def daq_status(self) -> dict:
        return {"daq": self.daq.state()}

    @command
    def plan_daq(self, bits: Optional[int] = None, rate: Optional[float] = None,
                 files: Optional[int] = None, name: Optional[str] = None,
                 directory: Optional[str] = None,
                 trigger: Optional[str] = None, source: Optional[str] = None,
                 level: Optional[float] = None, direction: Optional[str] = None,
                 pretrigger: Optional[float] = None,
                 auto_ms: Optional[int] = None) -> dict:
        """Cost a run before committing to it: rate actually achievable, size, time."""
        # The dashboard asks this while the page's scope may be running: the
        # driver's own answer only when nothing else is calling it, nor
        # holding the lock to (a stop joining its thread holds it for seconds).
        with self._lock_briefly() as locked:
            self._require_open()
            cfg = self.daq.next_config(
                n_bits=bits, sample_rate=rate, n_files=files, basename=name,
                directory=directory, trigger=trigger, source=source, level=level,
                direction=direction, pretrigger=pretrigger, auto_ms=auto_ms)
            exact = locked and self._device_user() is None
            return {"projection": self.daq.project(cfg, exact=exact)}

    @command
    def daq_preview(self, since: int = -1, max_points: int = 1200,
                    kind: str = "asd") -> dict:
        """The last acquisition's waveform and spectrum, plus the run's state."""
        return self.daq.payload(since=_whole("since", since),
                                max_points=_whole("max_points", max_points),
                                kind=str(kind))

    # ------------------------------------------------------------------
    # the recordings library
    # ------------------------------------------------------------------

    @command
    def list_files(self, dir: str = "", limit: int = 500) -> dict:
        return library.list_dir(self.recordings_dir, str(dir or ""), int(limit))

    @command
    def file_waveform(self, paths: Optional[str] = None,
                      channels: Optional[str] = None,
                      max_points: int = 1500,
                      f_low: Optional[float] = None,
                      f_high: Optional[float] = None,
                      order: int = 3) -> dict:
        return library.waveform(self.recordings_dir, paths, channels,
                                int(max_points), _band(f_low, f_high, order))

    @command
    def file_spectrum(self, paths: Optional[str] = None,
                      dir: Optional[str] = None,
                      channels: Optional[str] = None,
                      kind: str = "asd", nperseg_bits: int = 14,
                      average: bool = False, max_points: int = 1500,
                      f_low: Optional[float] = None,
                      f_high: Optional[float] = None,
                      order: int = 3) -> dict:
        return library.spectrum(self.recordings_dir, paths=paths, directory=dir,
                                channels=channels, kind=str(kind),
                                nperseg_bits=int(nperseg_bits),
                                average=_bool(average), max_points=int(max_points),
                                band=_band(f_low, f_high, order))

    # ------------------------------------------------------------------
    # streaming
    # ------------------------------------------------------------------

    @command
    def plan_stream(self, rate: float = 1e6, downsample: int = 1,
                    mode: str = "NONE", duration: float = 0.0) -> dict:
        """Cost a run before committing to it — bus load and disk footprint."""
        n = len(self.scope.enabled_channels) if self.scope.is_open else 1
        cfg = _stream_config(rate, downsample, mode)
        projection = project_disk_usage(cfg, n, float(duration) or None)
        aggregate = cfg.raw_rate_hz * n
        available = free_bytes(self.recordings_dir)

        warnings = []
        if aggregate > ps.USB2_AGGREGATE_SAMPLES_PER_SEC and self.scope.on_usb2_port:
            warnings.append(
                f"{aggregate / 1e6:.1f} MS/s aggregate exceeds the "
                f"~{ps.USB2_AGGREGATE_SAMPLES_PER_SEC / 1e6:.0f} MS/s this USB 2.0 "
                "port sustains; samples will be dropped. Lower the rate, enable "
                "fewer channels, or move the scope to a USB 3.0 port.")
        need = projection.get("total_bytes")
        if need and need + MIN_FREE_BYTES > available:
            warnings.append(
                f"needs {need / 1e9:.1f} GB but only {available / 1e9:.1f} GB is free")
        if not duration and projection["gb_per_day"] > available / 1e9:
            warnings.append(
                f"at {projection['gb_per_day']:.1f} GB/day this fills the "
                f"remaining {available / 1e9:.1f} GB in "
                f"{available / 1e9 / projection['gb_per_day'] * 24:.1f} hours")

        return {"projection": projection, "aggregate_samples_per_sec": aggregate,
                "free_gb": round(available / 1e9, 2), "channels": n,
                "warnings": warnings, "config": cfg.to_dict(n)}

    @command
    def start_stream(self, rate: float = 1e6, downsample: int = 1,
                     mode: str = "NONE", buffer_samples: int = 200000,
                     window: float = 10.0, bin_rate: float = 200.0) -> dict:
        with self._lock:
            self._require_open()
            if self.session.running:
                raise RuntimeError("already streaming")
            self._refuse_if_acquiring("start streaming")
            cfg = _stream_config(rate, downsample, mode)
            cfg.buffer_samples = int(buffer_samples)
            cfg.display_window_s = float(window)
            cfg.display_bin_rate_hz = float(bin_rate)
            orphan = None
            if self.recorder.recording:
                # Its stream ended by itself (it gave up on the driver) and
                # nothing closed the file. Close it now: left open, this
                # stream went into it unmarked, without any channel it lacked.
                self.session.set_sink(None)
                orphan = self.recorder.stop()
            started = self.session.start(cfg)

            warnings = []
            if orphan is not None:
                warnings.append(
                    "the previous stream had ended by itself while recording; "
                    f"its recording was closed ({os.path.basename(str(orphan.get('path') or ''))})")
            n = len(self.scope.enabled_channels)
            aggregate = cfg.raw_rate_hz * n
            if aggregate > ps.USB2_AGGREGATE_SAMPLES_PER_SEC and self.scope.on_usb2_port:
                warnings.append(
                    f"{aggregate / 1e6:.1f} MS/s aggregate is above what this "
                    "USB 2.0 port sustains; expect dropped samples. Watch "
                    "capture_fraction in stream-status.")
            if warnings:
                started["warning"] = "; ".join(warnings)
            out = {"stream": started}
            if orphan is not None:
                out["recording"] = orphan
            return out

    @command
    def stop_stream(self) -> dict:
        with self._lock:
            was_recording = self.recorder.recording
            rec = None
            if was_recording:
                self.session.set_sink(None)
                rec = self.recorder.stop()
            clean = self.session.stop()
            # One that timed out is still inside the driver: not stopped yet.
            out = _stopped(clean, "the stream",
                           stats=self.session.stats.to_dict())
            if rec is not None:
                out["recording"] = rec
            return out

    @command
    def stream_status(self) -> dict:
        return {"stream": self.session.state(include_traces=False)}

    @command
    def stream_traces(self, max_points: int = 1000) -> dict:
        return {"traces": self.session.traces(int(max_points)),
                "channels": [c.label for c in self.session.channels],
                "running": self.session.running,
                "window_s": self.session.config.display_window_s}

    @command
    def measure(self) -> dict:
        return {"measurements": self.session.measurements(),
                "running": self.session.running}

    # ------------------------------------------------------------------
    # recording
    # ------------------------------------------------------------------

    @command
    def start_recording(self, name: str = "stream", duration: float = 0.0,
                        format: str = "hdf5", compression: Optional[str] = None,
                        note: str = "") -> dict:
        with self._lock:
            if not self.session.running:
                raise RuntimeError(
                    "not streaming — start a stream before recording")
            if self.recorder.recording:
                raise RuntimeError("already recording")
            self.recorder.fmt = str(format)
            comp = (compression or "").strip().lower()
            self.recorder.compression = comp if comp and comp != "none" else None
            started = self.recorder.start(name=name,
                                          max_seconds=float(duration or 0.0),
                                          note=note or "")
            self.session.set_sink(self.recorder.submit)
            return {"recording": started}

    @command
    def stop_recording(self) -> dict:
        with self._lock:
            if not self.recorder.recording:
                return {"recording": self.recorder.stats.to_dict(),
                        "was_recording": False}
            self.session.set_sink(None)
            return {"recording": self.recorder.stop(), "was_recording": True}

    @command
    def recording_status(self) -> dict:
        return {"recorder": self.recorder.state()}

    @command
    def list_recordings(self) -> dict:
        directory = self.recordings_dir
        if not os.path.isdir(directory):
            return {"recordings": [], "directory": directory}
        out = []
        for fname in sorted(os.listdir(directory), reverse=True):
            if not fname.lower().endswith((".h5", ".bin", ".csv")):
                continue
            full = os.path.join(directory, fname)
            try:
                stat = os.stat(full)
            except OSError:
                continue
            out.append({
                "name": fname, "path": full,
                "mb": round(stat.st_size / 1e6, 2),
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(
                    timespec="seconds"),
            })
        return {"recordings": out, "directory": directory,
                "free_gb": round(free_bytes(directory) / 1e9, 2)}

    # ------------------------------------------------------------------
    # signal generator
    # ------------------------------------------------------------------

    @command
    def set_siggen(self, wave: str = "SINE", frequency: float = 1000.0,
                   amplitude: float = 2.0, offset: float = 0.0,
                   stop_frequency: Optional[float] = None,
                   increment: float = 0.0, dwell: float = 1.0) -> dict:
        self._require_open()
        wave_type = WaveType[str(wave).upper()]
        state = {"wave": str(wave).upper(), "frequency_hz": float(frequency),
                 "amplitude_vpp": float(amplitude), "offset_v": float(offset),
                 "on": True}

        def apply() -> None:
            self.scope.set_signal_generator(
                wave_type=wave_type,
                frequency_hz=float(frequency), amplitude_vpp=float(amplitude),
                offset_v=float(offset),
                stop_frequency_hz=float(stop_frequency) if stop_frequency else None,
                increment_hz=float(increment), dwell_time_s=float(dwell))
            # Recorded where it lands: a change its caller gave up on can
            # still apply (one already taken off the queue), and status
            # must then say so.
            self._siggen = dict(state)
            self._siggen_off_asked = False

        self._on_device(apply)
        return {"siggen": state}

    @command
    def siggen_off(self) -> dict:
        self._require_open()

        def apply() -> None:
            self.scope.signal_generator_off()
            self._siggen = {"on": False}

        self._siggen_off_asked = True
        self._on_device(apply)
        return {"siggen": {"on": False}}

    @command
    def siggen_info(self) -> dict:
        self._require_open()
        return {"siggen": {
            "max_amplitude_vpp": ps.SIGGEN_MAX_PK_TO_PK_UV / 1e6,
            "max_frequency_hz": ps.SIGGEN_MAX_FREQUENCY_HZ,
            "waves": [w.name for w in WaveType],
            "arbitrary": self.scope.arbitrary_waveform_limits(),
        }}

    # ------------------------------------------------------------------
    # presets
    # ------------------------------------------------------------------

    @command
    def save_preset(self, name: str) -> dict:
        self._require_open()
        os.makedirs(self.presets_dir, exist_ok=True)
        path = os.path.join(self.presets_dir, f"{_safe_name(name)}.json")
        doc = {
            "name": name,
            "saved_iso": datetime.now().isoformat(timespec="seconds"),
            "channels": [c.to_dict() for c in self.scope.channels.values()],
            # The block-capture trigger, not whatever a sweep armed last.
            "trigger": self._block_trigger.to_dict(),
            "stream": self.session.config.to_dict(
                len(self.scope.enabled_channels) or 1),
            "sweep": self.sweep.config.to_dict(),
        }
        # Whole or not at all: written beside the name and swapped in, and
        # never while a load of it reads (two clients, one name: a load
        # read the file half-written and failed on its JSON).
        partial = path + ".part"
        with self._preset_lock:
            with open(partial, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, indent=2)
            try:
                os.replace(partial, path)
            except PermissionError:
                # Windows refuses the swap while any other handle has the
                # file open (another process's load, a backup or indexing
                # tool): write it in place, as before, and leave no .part.
                os.remove(partial)
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(doc, fh, indent=2)
        return {"preset": name, "path": path}

    @command
    def load_preset(self, name: str) -> dict:
        self._require_open()
        path = os.path.join(self.presets_dir, f"{_safe_name(name)}.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"no preset named {name!r}")
        with self._preset_lock, open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        if not isinstance(doc, dict):
            raise ValueError(f"preset {name!r} is not a JSON object")
        # Everything is parsed and checked before anything is applied, so a
        # bad entry anywhere (a hand edit, or limits that have since changed)
        # refuses the preset and leaves the scope as it was.
        channels = [_preset_channel(i, entry)
                    for i, entry in enumerate(doc.get("channels") or [])]
        trig = _preset_trigger(doc.get("trigger"))
        sweep = doc.get("sweep") or {}
        sweep_fields = {k: sweep[k] for k in (
            "mode", "source", "level", "direction", "time_per_div",
            "position", "samples", "auto_ms") if k in sweep}
        # The standing mode, not a one-shot single that happened to be
        # waiting when the preset was saved.
        if "run_mode" in sweep:
            sweep_fields["mode"] = sweep["run_mode"]
        try:
            self.sweep.config.updated(**sweep_fields)
        except ValueError as exc:
            raise ValueError(f"preset sweep settings: {exc}") from None

        def apply() -> None:
            # The offset limits come from the driver, so they are checked
            # here, where device calls run, but still before any change.
            for ch, _, cpl, rng, off in channels:
                try:
                    self._check_offset(off, rng, cpl)
                except ValueError as exc:
                    raise ValueError(f"preset channel {ch.label}: {exc}") from None
            for ch, enabled, cpl, rng, off in channels:
                self.scope.set_channel(ch, enabled=enabled, coupling=cpl,
                                       voltage_range=rng, analogue_offset=off)
            # The block-capture trigger, which capture re-sends. A running
            # scope arms its own every sweep, so the device is left to it.
            if trig:
                self._block_trigger = TriggerConfig(**trig)
                if not self.sweep.running:
                    self._arm_block_trigger()
            # In the same call, so a start cannot land between the channels
            # and trigger and the sweep settings.
            if sweep_fields:
                self.sweep.configure(**sweep_fields)

        self._on_device(apply)
        return {"preset": name, "loaded": True,
                "channels": [c.to_dict() for c in self.scope.channels.values()],
                "sweep": self.sweep.config.to_dict()}

    @command
    def list_presets(self) -> dict:
        if not os.path.isdir(self.presets_dir):
            return {"presets": [], "directory": self.presets_dir}
        names = [os.path.splitext(f)[0]
                 for f in sorted(os.listdir(self.presets_dir))
                 if f.endswith(".json")]
        return {"presets": names, "directory": self.presets_dir}

    # ------------------------------------------------------------------
    # shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Bring everything down cleanly. Registered as the app's shutdown hook.

        This is not optional tidiness. A process that exits while the driver is
        mid-transfer can leave a thread spinning inside ps4000a.dll, surviving
        even ``taskkill /F`` and holding the device until it is physically
        re-plugged. Stop the sweeps and the stream, then close the unit — but
        not under a thread that is still inside the driver.

        Under the lock, so no command can start anything halfway through.
        """
        with self._lock:
            # Something that can refuse siggen-off (see below) is about to end.
            ended = self._capturing or any(
                loop.active for loop in (self.daq, self.sweep, self.session))
            # A step that fails says nothing about whether its thread has
            # left the driver, so then ask the thread itself.
            busy = False
            try:
                busy |= not self._cancel_capture()
            except Exception:
                busy |= self._capturing
            # Before the stream and the close: an acquisition can be parked in
            # the driver waiting for a trigger that never comes, and close()
            # must not land on one.
            for loop in (self.daq, self.sweep):
                try:
                    busy |= not self._settle(loop, "shut down")
                except Exception:
                    busy |= loop.active
            try:
                if self.recorder.recording:
                    self.session.set_sink(None)
                    self.recorder.stop()
            except Exception:
                pass
            try:
                busy |= not self.session.stop()
            except Exception:
                busy |= self.session.active
            if busy:
                logging.getLogger(__name__).warning(
                    "shutdown: an acquisition thread is still inside the "
                    "driver, so the unit was not closed under it")
                return
            # The panel's own siggen-off before this is refused while a block
            # capture or a DAQ run holds the device, and both were only just
            # ended above: switch it off here, now nothing else is using it.
            # Only then, or when an off asked for since the last set has not
            # landed: otherwise a generator left on is the caller's (`pico
            # siggen` with no server, say, exits through here). An unlanded
            # off is finished even when this process never set the generator
            # ("on" None): an earlier process may have left it on.
            on = self._siggen.get("on")
            if self.scope.is_open and ((on and ended)
                                       or (self._siggen_off_asked and on is not False)):
                try:
                    self.scope.signal_generator_off()
                    self._siggen = {"on": False}
                except Exception:
                    logging.getLogger(__name__).warning(
                        "shutdown: the signal generator could not be switched off")
            try:
                self.scope.close()
            except Exception:
                pass

    def _require_open(self) -> None:
        if not self.scope.is_open:
            raise RuntimeError("scope is not open — run 'open' first")

    def _check_offset(self, offset: float, rng: Range, cpl: Coupling) -> None:
        """Refuse an analogue offset this range and coupling cannot apply.

        The limits come from the driver, so call this where device calls run
        (inside :meth:`_on_device`). Zero is always within them, and it is
        what nearly every call sends, so it costs no driver call.
        """
        if offset == 0.0:
            return
        try:
            hi, lo = self.scope.analogue_offset_limits(rng, cpl)
        except PicoError:
            # Only words the refusal; SetChannel is still the final judge.
            return
        # The driver reports float32 limits; a hair of slack leaves an offset
        # set exactly at a limit to the driver's own check.
        slack = 1e-6 * max(abs(hi), abs(lo))
        if not lo - slack <= offset <= hi + slack:
            raise ValueError(f"offset {offset!r} V is outside {lo:g}..{hi:g} V, "
                             f"the analogue offset {rng.label} {cpl.name} allows")


_FINISHING = ("{} is still finishing a transfer — the device is busy until "
              "it ends; try again in a moment")


def _transfer_s(n_samples: int, n_channels: int) -> float:
    """Seconds one block takes to cross USB 2.0, the slowest port it may be on."""
    return int(n_samples) * max(1, int(n_channels)) / ps.USB2_AGGREGATE_SAMPLES_PER_SEC


def _trigger_args(trig: TriggerConfig, **override) -> dict:
    """set_simple_trigger's keyword arguments for *trig*."""
    return {**asdict(trig), **override}


def _stopped(clean: bool, what: str, **state) -> dict:
    """A stop's result. One that timed out left its thread inside the driver,
    so it is not reported as stopped."""
    out = {"stopped": clean, "clean": clean, **state}
    if not clean:
        out.update(ok=False, error_type="RuntimeError",
                   error=f"{what} was told to stop but is still finishing a "
                         "transfer — it ends when the transfer does, and the "
                         "device is busy until then")
    return out


# --------------------------------------------------------------------------
# argument coercion
# --------------------------------------------------------------------------

def _channel(value) -> Channel:
    if isinstance(value, Channel):
        return value
    name = str(value).strip().upper()
    if name not in Channel.__members__:
        raise ValueError(f"unknown channel {value!r}; expected one of "
                         f"{', '.join(Channel.__members__)}")
    return Channel[name]


def _range(value) -> Range:
    if isinstance(value, Range):
        return value
    name = str(value).strip().upper()
    if not name.startswith("R_"):
        name = "R_" + name
    if name not in Range.__members__:
        raise ValueError(f"unknown range {value!r}; expected one of "
                         f"{', '.join(Range.__members__)}")
    return Range[name]


def _coupling(value) -> Coupling:
    name = str(value).strip().upper()
    if name not in Coupling.__members__:
        raise ValueError(f"unknown coupling {value!r}; expected AC or DC")
    return Coupling[name]


def _direction(value) -> ThresholdDirection:
    name = str(value).strip().upper()
    if name not in ThresholdDirection.__members__:
        raise ValueError(f"unknown direction {value!r}; expected one of "
                         "RISING, FALLING, RISING_OR_FALLING, ABOVE, BELOW")
    return ThresholdDirection[name]


def _bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on", "y", "t")


def _number(value) -> float:
    """float(*value*), or NaN for anything that is not a number (bools too)."""
    if isinstance(value, bool):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def _whole(name: str, value) -> int:
    """*value* as an int, or a ValueError that names the parameter."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    number = _number(value)
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    return int(number)


def _volts(name: str, value) -> float:
    """*value* as a finite float, or a ValueError that names the parameter."""
    number = _number(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number of volts, got {value!r}")
    return number


def _offset(value) -> float:
    # A NaN offset used to be stored, and then every status reply carrying it
    # failed to serialise: the page and the dashboard went blind.
    return _volts("offset", value)


def _preset_channel(i: int, entry) -> tuple:
    """One channel entry of a preset, parsed and checked; nothing applied."""
    try:
        if not isinstance(entry, dict):
            raise ValueError("not a JSON object")
        return (_channel(entry["channel"]), _bool(entry["enabled"]),
                _coupling(entry["coupling"]), _range(entry["range"]),
                _offset(entry.get("analogue_offset", 0.0)))
    except KeyError as exc:
        raise ValueError(f"preset channel entry {i + 1}: missing {exc}") from None
    except (TypeError, ValueError) as exc:
        raise ValueError(f"preset channel entry {i + 1}: {exc}") from None


def _preset_trigger(trig) -> Optional[dict]:
    """A preset's block trigger as set_simple_trigger arguments, checked."""
    if not trig:
        return None
    try:
        if not isinstance(trig, dict):
            raise ValueError("not a JSON object")
        out = {
            "enabled": _bool(trig.get("enabled", False)),
            "source": _channel(trig.get("source", "A")),
            "threshold_volts": _volts("threshold_volts",
                                      trig.get("threshold_volts", 0.0)),
            "direction": _direction(trig.get("direction", "RISING")),
            "delay_samples": _whole("delay_samples", trig.get("delay_samples", 0)),
            "auto_trigger_ms": _whole("auto_trigger_ms",
                                      trig.get("auto_trigger_ms", 1000)),
        }
        check_trigger_args(out["threshold_volts"], out["delay_samples"],
                           out["auto_trigger_ms"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"preset trigger: {exc}") from None
    return out


def _stream_config(rate: float, downsample: int, mode: str) -> StreamConfig:
    rate = float(rate)
    if rate <= 0:
        raise ValueError("rate must be positive")
    interval_ns = int(round(1e9 / rate))
    if interval_ns < 1:
        raise ValueError(
            f"{rate:g} Hz needs a sub-nanosecond interval; the streaming "
            "interval is expressed in whole nanoseconds (max 1 GS/s notional, "
            "and this unit tops out far below that)")
    return StreamConfig(sample_interval_ns=interval_ns,
                        downsample_ratio=max(1, int(downsample)),
                        downsample_mode=RatioMode[str(mode).upper()])


def _band(f_low, f_high, order) -> Optional[dict]:
    """The band-pass arguments as one optional dict; None when it is off."""
    if f_low is None and f_high is None:
        return None
    if f_low is None or f_high is None:
        raise ValueError("a band-pass needs both f_low and f_high")
    return {"f_low": float(f_low), "f_high": float(f_high), "order": int(order)}


def _csv_value(value) -> str:
    """One value of a CSV's '# key=value' line: no spaces, lower-case bools."""
    if value is None or isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return repr(float(value))           # numpy 2's repr names the type
    return str(value).replace(" ", "_")


def _safe_name(name: str, what: str = "preset name") -> str:
    keep = "-_. "
    cleaned = "".join(c for c in str(name) if c.isalnum() or c in keep).strip()
    if not cleaned:
        raise ValueError(f"{what} must contain a letter, a digit, '-', '_' or "
                         f"'.', got {name!r}")
    return cleaned
