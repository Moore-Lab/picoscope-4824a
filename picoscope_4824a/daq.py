"""DAQ mode — fixed-length acquisitions written as usphere-DAQ files.

The scope used the way the NI PXIe-6363 is used in `Moore-Lab/usphere-DAQ`:
pick a record length as a power of two, a sample rate and a number of
acquisitions, and each one lands in its own HDF5 file in that project's schema.
The files are interchangeable with the NI ones — the usphere viewer and the
analysis scripts open them without being told which instrument recorded them.

Three differences from the bench-scope view in :mod:`picoscope_4824a.sweep`,
and they are what make this a separate mode rather than a setting:

* **The record length is exact.** 2^n samples at the rate the timebase really
  gives, which is what a spectrum needs: the sample rate is written into every
  file, and a rate that was quietly rounded would move every line in the ASD.
* **No trigger is needed.** The NI DAQ free-runs, and so does this by default,
  back to back. A trigger is available — auto or normal, on any channel —
  because this scope has one and the NI card's usual configuration does not.
* **Nothing is live.** The thread is inside one long capture for most of a run,
  so there is nothing to stream. After each acquisition it reduces what it
  captured to a waveform envelope and a Welch PSD, which is what the page
  draws, and keeps a running PSD average over the run.

Dead time is honest and unavoidable: block mode captures, then transfers, then
this writes and compresses, and only then does the next acquisition arm. The
NI loop has the same gap. :meth:`DaqSession.state` reports it.

The rig's other instruments can ride along in every file. A parent sets
:attr:`DaqSession.extra_modules` to a callable returning
``{module_name: {attr: value}}`` (the panel uses it for the optical chopper);
each module lands beside ``PicoScope`` as ``beads/data/<module_name>``, and
the usphere reader ignores it like any module it does not know::

    daq.extra_modules = lambda: {"Chopper": chopper.snapshot()}
"""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from time import perf_counter
from time import time as unix_time
from typing import Any, Callable, Optional

import numpy as np

from . import ps4000a as ps
from . import spectra, usphere_h5
from .loop import AcquisitionLoop
from .ps4000a import Channel, ThresholdDirection
from .recorder import MIN_FREE_BYTES, free_bytes
from .scope import CaptureCancelled

TRIGGER_MODES = ("off", "auto", "normal")
DIRECTIONS = ("RISING", "FALLING", "RISING_OR_FALLING", "ABOVE", "BELOW")

#: Record length, as a power of two. usphere-DAQ's own spinner stops at 25; a
#: 4824A cannot hold more than that across eight channels either.
BITS_MIN, BITS_MAX = 2, 25
FILES_MAX = 1_000_000

#: Bins kept for the post-acquisition waveform preview. The file holds every
#: sample; this is only what the page draws.
PREVIEW_BINS = 4000

_log = logging.getLogger(__name__)

#: Names a metadata provider may not use. Written over, a file would lose its
#: samples or the record of how they were taken, and every reader keys on them.
RESERVED_MODULES = ("pos_data", usphere_h5.PICOSCOPE_MODULE)

#: Where a provider's error is filed when no call this session has said what
#: its modules are called (it has raised since the first call).
PROVIDER_FALLBACK_MODULE = "MetadataProvider"

#: Caps on one provider value. A runaway value (a whole log, a waveform) would
#: otherwise be copied into every file of the run.
EXTRA_STR_MAX = 4096
EXTRA_LIST_MAX = 4096


def _provider_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:EXTRA_STR_MAX].replace("\x00", "")


def _h5_scalar(value):
    """A provider's scalar as something h5py stores, or None to drop it.

    Anything h5py has no type for would raise inside the file write and cost
    the acquisition, so it is turned into a string here instead."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        # Past int64 h5py makes an object array, which it cannot store.
        return value if -2 ** 63 <= value < 2 ** 63 else str(value)
    if isinstance(value, float):
        return value
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    elif not isinstance(value, str):
        value = str(value)
    # h5py refuses a string with an embedded NUL.
    return value.replace("\x00", "")[:EXTRA_STR_MAX]


def _h5_list(values) -> list:
    """A flat list of one HDF5 type. h5py cannot store a mixed list, so
    numbers with gaps become floats (None -> NaN, keeping positions aligned)
    and anything else becomes strings."""
    items = [_h5_scalar(v) for v in list(values)[:EXTRA_LIST_MAX]]
    if all(isinstance(v, bool) for v in items):
        return items
    if all(isinstance(v, int) and not isinstance(v, bool) for v in items):
        return items
    if all(v is None or isinstance(v, (int, float)) for v in items):
        return [float("nan") if v is None else float(v) for v in items]
    return ["" if v is None else str(v) for v in items]


def _flatten(attrs: dict, prefix: str = "") -> dict:
    """A module's attributes, flat and HDF5-safe: nested dicts as key_subkey,
    None dropped. Always a new dict, so a provider that mutates the snapshot
    it returned cannot rewrite the capture-start values afterwards."""
    out: dict = {}
    for key, value in attrs.items():
        name = f"{prefix}{key}".replace("\x00", "")
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}_"))
            continue
        if not name:
            continue                     # h5py has no attribute without a name
        if isinstance(value, (list, tuple)):
            out[name] = _h5_list(value)
        else:
            value = _h5_scalar(value)
            if value is not None:
                out[name] = value
    return out


def _same(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True                      # NaN to NaN is no change
    return type(a) is type(b) and a == b


def _merge_extra(start: dict, end: dict) -> dict:
    """The at-write values, plus ``<attr>_at_start`` for every attribute that
    moved (or vanished) during the capture, so a change mid-record shows."""
    out = {}
    for name in list(end) + [n for n in start if n not in end]:
        attrs = dict(end.get(name, {}))
        for key, before in start.get(name, {}).items():
            if key in attrs and _same(attrs[key], before):
                continue
            attrs.setdefault(f"{key}_at_start", before)
        if attrs:
            out[name] = attrs
    return out


def _as_channel(value) -> Channel:
    if isinstance(value, Channel):
        return value
    name = str(value).strip().upper()
    if name not in ("A", "B", "C", "D", "E", "F", "G", "H"):
        raise ValueError(f"unknown channel {value!r}; expected A-H")
    return Channel[name]


def _as_direction(value) -> ThresholdDirection:
    if isinstance(value, ThresholdDirection):
        return value
    name = str(value).strip().upper()
    if name == "EITHER":
        name = "RISING_OR_FALLING"
    if name not in DIRECTIONS:
        raise ValueError(f"unknown direction {value!r}; expected one of "
                         f"{', '.join(DIRECTIONS)}")
    return ThresholdDirection[name]


def _safe_name(name: str) -> str:
    cleaned = "".join(c for c in str(name) if c.isalnum() or c in "-_.").strip()
    if not cleaned:
        raise ValueError("the file name needs at least one letter or digit")
    return cleaned


@dataclass
class DaqConfig:
    """One run's settings — the fields usphere-DAQ's acquisition tab has, plus a trigger."""
    n_bits: int = 16                      # samples per file = 2 ** n_bits
    sample_rate: float = 10_000.0         # Hz, requested
    n_files: int = 1                      # 0 = until stopped
    basename: str = "run"
    directory: Optional[str] = None       # None = a new folder per run
    trigger: str = "off"                  # off | auto | normal
    source: Channel = Channel.A
    level: float = 0.0
    direction: ThresholdDirection = ThresholdDirection.RISING
    pretrigger: float = 0.0               # % of the record before the trigger
    auto_ms: int = 1000                   # auto mode's rescue timer
    preview: bool = True                  # reduce each file for the page

    @property
    def n_samples(self) -> int:
        return 2 ** int(self.n_bits)

    @property
    def requested_duration_s(self) -> float:
        return self.n_samples / self.sample_rate if self.sample_rate else 0.0

    def updated(self, **changes: Any) -> "DaqConfig":
        new = replace(self)
        for key, value in changes.items():
            if value is None:
                continue
            if key == "n_bits":
                value = int(value)
                if not BITS_MIN <= value <= BITS_MAX:
                    raise ValueError(f"n_bits must be {BITS_MIN}..{BITS_MAX} "
                                     f"(2^{BITS_MAX} samples is already more than "
                                     f"the scope's memory holds), got {value}")
            elif key == "sample_rate":
                value = float(value)
                if value <= 0:
                    raise ValueError("sample_rate must be above 0 Hz")
            elif key == "n_files":
                value = int(value)
                if not 0 <= value <= FILES_MAX:
                    raise ValueError(f"n_files must be 0..{FILES_MAX} "
                                     f"(0 means until stopped), got {value}")
            elif key == "basename":
                value = _safe_name(value)
            elif key == "directory":
                value = str(value) or None
            elif key == "trigger":
                value = str(value).strip().lower()
                if value not in TRIGGER_MODES:
                    raise ValueError(f"trigger must be one of "
                                     f"{', '.join(TRIGGER_MODES)}, got {value!r}")
            elif key == "source":
                value = _as_channel(value)
            elif key == "direction":
                value = _as_direction(value)
            elif key == "level":
                value = float(value)
            elif key == "pretrigger":
                value = float(value)
                if not 0.0 <= value <= 100.0:
                    raise ValueError(f"pretrigger must be 0..100 %, got {value:g}")
            elif key == "auto_ms":
                value = int(value)
                if not 0 <= value <= 32767:
                    raise ValueError("auto_ms must be 0..32767 (the driver's limit)")
            elif key == "preview":
                value = bool(value)
            else:
                raise TypeError(f"unknown DAQ setting {key!r}")
            setattr(new, key, value)
        return new

    def to_dict(self) -> dict:
        return {
            "n_bits": self.n_bits,
            "n_samples": self.n_samples,
            "sample_rate": self.sample_rate,
            "requested_duration_s": self.requested_duration_s,
            "n_files": self.n_files,
            "basename": self.basename,
            "directory": self.directory,
            "trigger": self.trigger,
            "source": self.source.label,
            "level": self.level,
            "direction": self.direction.name,
            "pretrigger": self.pretrigger,
            "auto_ms": self.auto_ms,
            "preview": self.preview,
        }


@dataclass(frozen=True)
class DaqPlan:
    """What the settings resolve to on this scope, with this channel set."""
    timebase: int
    interval_ns: float
    n_samples: int
    pre_samples: int
    channels: tuple
    ranges: dict
    voltage_min: float
    voltage_max: float
    rails_note: Optional[str]
    #: label -> analogue offset, volts; taken out of the file's counts
    offsets: dict = field(default_factory=dict)

    @property
    def actual_rate_hz(self) -> float:
        return 1e9 / self.interval_ns if self.interval_ns else 0.0

    @property
    def duration_s(self) -> float:
        return self.n_samples * self.interval_ns * 1e-9

    def bytes_per_file(self) -> int:
        """Rough size on disk. The 32-row layout is mostly zeros, which gzip
        removes almost entirely, so what is left is the recorded rows."""
        return int(len(self.channels) * self.n_samples * 2 * 0.95) + 8192

    def to_dict(self) -> dict:
        return {
            "timebase": self.timebase,
            "interval_s": self.interval_ns * 1e-9,
            "actual_rate_hz": self.actual_rate_hz,
            "n_samples": self.n_samples,
            "pre_samples": self.pre_samples,
            "duration_s": self.duration_s,
            "channels": list(self.channels),
            "ranges": dict(self.ranges),
            "offsets": dict(self.offsets),
            "voltage_min": self.voltage_min,
            "voltage_max": self.voltage_max,
            "rails_note": self.rails_note,
            "bytes_per_file": self.bytes_per_file(),
        }


@dataclass
class Acquisition:
    """One finished acquisition, reduced to what a page can draw."""
    index: int
    path: str
    name: str
    t_host: float
    fsamp: float
    n_samples: int
    triggered: Optional[bool]
    mb: float
    channels: list
    #: label -> (min, max) arrays over PREVIEW_BINS bins
    envelope: dict = field(default_factory=dict)
    #: label -> PSD (V^2/Hz) on *freqs*
    psd: dict = field(default_factory=dict)
    freqs: Optional[np.ndarray] = None
    nperseg: int = 0
    measurements: dict = field(default_factory=dict)
    #: the session's acquisition counter, which unlike *index* never restarts:
    #: a reader asking for "newer than the last one I saw" must not miss the
    #: first files of a new run just because the last run had more
    seq: int = 0
    #: the session that numbered *seq*, which starts again in a new process
    epoch: str = ""
    #: label -> True if the driver flagged the channel over its range: the
    #: record is clipped, and the file's rescaled counts no longer show it
    overflow: dict = field(default_factory=dict)
    #: label -> the range (volts) the record was taken on. The page shows the
    #: last record until the next run's first file lands, under that run's plan.
    ranges: dict = field(default_factory=dict)
    #: label -> the analogue offset then, volts: already out of the volts, so
    #: the ADC's window at the input was ±range less it (for the same reason)
    offsets: dict = field(default_factory=dict)

    def to_dict(self, max_points: int = 1200, kind: str = "asd",
                average: Optional[dict] = None, average_n: int = 0) -> dict:
        dt = 1.0 / self.fsamp if self.fsamp else 0.0
        out = {
            "id": self.seq,
            "epoch": self.epoch,
            "index": self.index,
            "file": self.name,
            "path": self.path,
            "t_host": self.t_host,
            "fsamp": self.fsamp,
            "n_samples": self.n_samples,
            "duration_s": self.n_samples * dt,
            "triggered": self.triggered,
            "mb": self.mb,
            "channels": list(self.channels),
            "overflow": dict(self.overflow),
            "ranges": dict(self.ranges),
            "offsets": dict(self.offsets),
            "kind": kind,
            "units": spectra.units(kind),
            "nperseg": self.nperseg,
            "measurements": self.measurements,
            "time": {}, "spectrum": {}, "average": {}, "average_n": average_n,
        }
        for label, (lo, hi) in self.envelope.items():
            lo2, hi2 = spectra.envelope(lo, max_points)[0], spectra.envelope(hi, max_points)[1]
            out["time"][label] = {"min": np.round(lo2, 7).tolist(),
                                  "max": np.round(hi2, 7).tolist()}
        if self.freqs is not None:
            for label, pxx in self.psd.items():
                f, lo, hi = spectra.log_envelope(self.freqs,
                                                 spectra.to_kind(pxx, kind), max_points)
                out["spectrum"][label] = {"f": np.round(f, 4).tolist(),
                                          "min": lo.tolist(), "max": hi.tolist()}
            for label, pxx in (average or {}).items():
                f, lo, hi = spectra.log_envelope(self.freqs,
                                                 spectra.to_kind(pxx, kind), max_points)
                out["average"][label] = {"f": np.round(f, 4).tolist(),
                                         "min": lo.tolist(), "max": hi.tolist()}
        return out


class DaqSession(AcquisitionLoop):
    """Runs a DAQ acquisition series on the shared acquisition thread."""

    thread_name = "ps4000a-daq"

    def __init__(self, scope, recordings_dir: str) -> None:
        super().__init__(scope)
        self.recordings_dir = recordings_dir
        self._config = DaqConfig()
        self._plan: Optional[DaqPlan] = None
        self._directory: Optional[str] = None
        self._files: list = []
        self._index = 0
        self._seq = 0                     # every acquisition this session, all runs
        # A new process counts from 0 again; the epoch tells a client so.
        self._epoch = uuid.uuid4().hex
        self._latest: Optional[Acquisition] = None
        self._psd_sum: dict = {}
        self._psd_n = 0
        self._phase = "idle"              # idle | waiting | acquiring | writing | error
        #: finish(): the run ends once this many files are written (None: no cap)
        self._stop_after: Optional[int] = None
        self._error: Optional[str] = None
        self._started_at: Optional[float] = None
        self._capture_started: Optional[float] = None
        self._bytes = 0
        self._gap_s = 0.0
        #: label -> files in this run where that channel went over range
        self._overflow_files: dict = {}
        #: Optional metadata provider, set by a parent after construction:
        #: returns ``{module_name: {attr: value}}``, written into every file
        #: as ``beads/data/<module_name>``. Called on the acquisition thread
        #: just before each capture and again just before each file is
        #: written; the file carries the at-write values plus
        #: ``<attr>_at_start`` for any that changed during the record.
        #: Its run time adds to the gap between records, so it must return a
        #: cached snapshot and do no I/O. It can never cost an acquisition:
        #: an exception becomes a ``provider_error`` attribute, odd values
        #: are coerced, and the names in RESERVED_MODULES are refused.
        self.extra_modules: Optional[Callable[[], dict]] = None
        self._extra_names: list = []      # the provider's modules, last seen
        self._extra_refused: set = set()  # (name, reason) logged this run

    # --- settings ---------------------------------------------------------

    @property
    def config(self) -> DaqConfig:
        with self._lock:
            return replace(self._config)

    def configure(self, **changes: Any) -> dict:
        with self._lock:
            if self.running:
                raise RuntimeError("a DAQ run is in progress — stop it before "
                                   "changing its settings")
            self._config = self._config.updated(**changes)
            return self.state()

    def latest(self) -> Optional[Acquisition]:
        with self._lock:
            return self._latest

    def next_config(self, **changes: Any) -> DaqConfig:
        """The settings a run started with *changes* would use.

        Every setting carries over from the last run except the folder,
        which is that run's alone: omitted means a new folder per run, as
        documented. Kept, one client's folder became every later client's,
        and runs that never asked for it were mixed into one folder (and
        refused when their root name was already there)."""
        with self._lock:
            return replace(self._config, directory=None).updated(**changes)

    # --- planning ---------------------------------------------------------

    def plan(self, cfg: Optional[DaqConfig] = None, exact: bool = True) -> DaqPlan:
        """Resolve settings against the scope as it is configured now.

        *exact* asks the driver. Without it the same answer comes from
        arithmetic, for callers on a thread that must not call the driver
        while an acquisition owns it."""
        cfg = cfg or self.config
        channels = [c.label for c in self._scope.enabled_channels]
        if not channels:
            raise RuntimeError("no channels are enabled")
        if len(channels) > 8:
            raise RuntimeError("the usphere schema's first eight streams are "
                               "ai0..ai7; this scope has eight inputs")
        n = cfg.n_samples
        if exact:
            timebase, interval_ns = self._scope.find_timebase(cfg.sample_rate, n)
            _, max_samples = self._scope.get_timebase(timebase, n)
        else:
            timebase, interval_ns = ps.timebase_for_rate(cfg.sample_rate,
                                                         len(channels))
            max_samples = ps.max_block_samples(len(channels))
        if max_samples and n > max_samples:
            raise RuntimeError(
                f"2^{cfg.n_bits} = {n:,} samples is more than the scope can hold "
                f"at this rate with {len(channels)} channel(s) on "
                f"({max_samples:,} max). Use fewer bits or fewer channels.")
        ranges = {label: self._scope.channels[Channel[label]].voltage_range.volts
                  for label in channels}
        offsets = {label: self._scope.channels[Channel[label]].analogue_offset
                   for label in channels}
        vmin, vmax, note = usphere_h5.rails_for(ranges, offsets)
        pre = min(n - 1, max(0, int(round(n * cfg.pretrigger / 100.0))))
        return DaqPlan(timebase, interval_ns, n, pre, tuple(channels), ranges,
                       vmin, vmax, note, offsets)

    def project(self, cfg: Optional[DaqConfig] = None, exact: bool = True) -> dict:
        """Cost a run before committing to it: time, size, and what will bite."""
        cfg = cfg or self.config
        out: dict = {"config": cfg.to_dict(), "warnings": []}
        try:
            plan = self.plan(cfg, exact=exact)
        except Exception as exc:
            out["error"] = str(exc)
            return out
        per_file = plan.bytes_per_file()
        files = cfg.n_files
        out["plan"] = plan.to_dict()
        out["bytes_per_file"] = per_file
        out["total_bytes"] = per_file * files if files else None
        out["free_bytes"] = free_bytes(self.recordings_dir)
        out["seconds_per_file"] = plan.duration_s
        out["total_seconds"] = plan.duration_s * files if files else None
        if plan.rails_note:
            out["warnings"].append(plan.rails_note)
        out["warnings"].extend(self._trigger_warnings(cfg))
        rate_error = abs(plan.actual_rate_hz - cfg.sample_rate)
        if rate_error > cfg.sample_rate * 1e-9:
            out["warnings"].append(
                f"the nearest timebase gives {plan.actual_rate_hz:,.4f} S/s, not "
                f"{cfg.sample_rate:,.4f}. Every file records the rate it was "
                f"taken at, so spectra stay correct — but the number is not the "
                f"one you typed.")
        if files and per_file * files + MIN_FREE_BYTES > out["free_bytes"]:
            out["warnings"].append(
                f"this run needs about {per_file * files / 1e9:.1f} GB and only "
                f"{out['free_bytes'] / 1e9:.1f} GB is free")
        if not files:
            per_hour = per_file * (3600.0 / plan.duration_s) if plan.duration_s else 0
            out["bytes_per_hour"] = per_hour
            if per_hour:
                out["warnings"].append(
                    f"running until stopped: about {per_hour / 1e9:.1f} GB/hour, "
                    f"which fills the free space in "
                    f"{out['free_bytes'] / per_hour:.1f} hours")
        return out

    def _trigger_warnings(self, cfg: DaqConfig) -> list:
        """What Scope mode warns of, for a run's trigger. _arm clamps a level
        past the source's window to its edge and arms anyway, so say it here:
        a normal run would otherwise wait for ever, unexplained."""
        if cfg.trigger == "off":
            return []
        try:
            src = self._scope.channels[cfg.source]
        except Exception:
            return []
        if not src.enabled:
            return [f"trigger source {cfg.source.label} is switched off"]
        lo, hi = src.input_window()
        if lo < cfg.level < hi:
            return []
        # ABOVE and BELOW are level conditions: past the far end of the
        # window they hold all the time rather than never.
        if ((cfg.direction is ThresholdDirection.ABOVE and cfg.level <= lo)
                or (cfg.direction is ThresholdDirection.BELOW and cfg.level >= hi)):
            what = f"{cfg.direction.name} is always met, so every record starts at once"
        elif cfg.trigger == "auto":
            what = "the trigger can never fire, so every record waits out the auto timer"
        else:
            what = "the trigger can never fire, so the run waits for ever"
        return [f"level {cfg.level:g} V is at or beyond channel {cfg.source.label}'s "
                f"{lo:g}..{hi:g} V input window — {what}"]

    # --- control ----------------------------------------------------------

    def start(self, **changes: Any) -> dict:
        with self._lock:
            if self.running:
                raise RuntimeError("a DAQ run is already in progress")
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("the previous DAQ thread has not exited yet")
            cfg = self.next_config(**changes)
            self._config = cfg
            plan = self.plan(cfg)            # fail here, not inside the thread
            if free_bytes(self.recordings_dir) < plan.bytes_per_file() + MIN_FREE_BYTES:
                raise RuntimeError("not enough free disk space for even one file")

            self._directory = self._make_directory(cfg)
            self._plan = plan
            self._files = []
            self._index = 0
            self._latest = None
            self._psd_sum = {}
            self._psd_n = 0
            self._error = None
            self._bytes = 0
            self._gap_s = 0.0
            self._overflow_files = {label: 0 for label in plan.channels}
            self._extra_refused = set()
            self._stop_after = None
            self._phase = "waiting" if cfg.trigger == "normal" else "acquiring"
            self._started_at = perf_counter()
            self._capture_started = None
            self._start_thread()
            return self.state()

    def finish(self) -> tuple:
        """End the run after the record under way, so nothing is dropped.

        ``stop`` cancels the capture in progress and loses that record. For a
        run stopped just after the event it was for (a sphere caught, a burst
        done) those are the seconds that matter. The loop checks its file
        target before each capture, so capping it one past the current index
        lets the record being captured, or written, be filed, and the run then
        ends as "finished". Called between two records that is at most one
        more. Waiting for a normal trigger there is no record under way, and
        one may never come, so that is a stop.

        Returns ``(how, clean)``: how is "finishing", "stopped" or "idle";
        clean is False only for a stop that timed out.
        """
        with self._lock:
            if not self.running:
                return "idle", True
            waiting = self._phase == "waiting"
            if not waiting:
                cap = self._index + 1
                self._stop_after = (cap if self._stop_after is None
                                    else min(self._stop_after, cap))
        if waiting:
            return "stopped", self.stop(reason="stopped while waiting for a trigger")
        return "finishing", True

    def _make_directory(self, cfg: DaqConfig) -> str:
        """Where this run's files go: one folder per run unless told otherwise.

        A folder per run is what makes "average the ASD over this run" a
        directory operation, which is how the usphere analysis treats a run.

        Nothing here ever overwrites a file. The stamped name is only good to
        the second, so two runs started in the same second would otherwise
        land in one folder and the second would write over the first run's
        data; a named folder that already holds a run of the same name is
        refused outright.
        """
        if cfg.directory:
            path = cfg.directory
            if not os.path.isabs(path):
                path = os.path.join(self.recordings_dir, path)
            first = os.path.join(path, f"{cfg.basename}_0.h5")
            if os.path.exists(first):
                raise RuntimeError(
                    f"{os.path.basename(path)} already holds {cfg.basename}_0.h5 — "
                    f"choose another folder or root name. Files are never "
                    f"overwritten.")
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base = os.path.join(self.recordings_dir, f"{cfg.basename}_{stamp}")
            path, n = base, 2
            while os.path.isdir(path) and os.listdir(path):
                path, n = f"{base}_{n}", n + 1
        os.makedirs(path, exist_ok=True)
        return path

    # --- state ------------------------------------------------------------

    def state(self) -> dict:
        with self._lock:
            cfg = self._config
            running = self.running
            plan = self._plan
            now = perf_counter()
            capture = None
            if running and self._capture_started is not None and plan is not None:
                elapsed = now - self._capture_started
                expected = plan.duration_s
                capture = {
                    "elapsed_s": elapsed,
                    "expected_s": expected,
                    # Waiting for a trigger has no progress to report: the
                    # record has not started yet.
                    "fraction": (min(1.0, elapsed / expected)
                                 if expected and self._phase == "acquiring" else None),
                }
            return {
                "running": running,
                "phase": self._phase if running else (
                    "error" if self._phase == "error" else "idle"),
                "config": cfg.to_dict(),
                "plan": plan.to_dict() if plan else None,
                "directory": self._directory,
                "files_written": len(self._files),
                "files_target": cfg.n_files,
                "files": list(self._files[-10:]),
                "overflow_files": dict(self._overflow_files),
                "bytes_written": self._bytes,
                "elapsed_s": (now - self._started_at) if self._started_at else 0.0,
                "capture": capture,
                "gap_s": round(self._gap_s, 3),
                "average_n": self._psd_n,
                "last_id": self._latest.seq if self._latest else None,
                "epoch": self._epoch,          # what last_id counts in
                "free_gb": round(free_bytes(self.recordings_dir) / 1e9, 2),
                "error": self._error,
                "stopped_reason": None if running else self._stopped_reason,
                "finishing": bool(running and self._stop_after is not None),
                "warnings": [plan.rails_note] if plan and plan.rails_note else [],
            }

    def payload(self, since: int = -1, max_points: int = 1200,
                kind: str = "asd") -> dict:
        """State, plus the last acquisition's preview if it is newer than *since*."""
        with self._lock:
            latest = self._latest
            newest = self._seq
            average = dict(self._psd_sum)
            n = self._psd_n
            state = self.state()
        since = int(since)
        # A cursor past every id issued here comes from an earlier process
        # (the panel restarted under an open page or dashboard card, which
        # keeps its cursor): treat it as "nothing seen".
        if since > newest:
            since = -1
        preview = None
        if latest is not None and latest.seq > since:
            avg = {k: v / n for k, v in average.items()} if n else {}
            preview = latest.to_dict(max_points=max_points, kind=kind,
                                     average=avg, average_n=n)
        return {"state": state, "preview": preview}

    # --- the run ----------------------------------------------------------

    def _arm(self, cfg: DaqConfig) -> None:
        on = cfg.trigger != "off"
        # At the input: what the ADC sees, less the source's offset.
        lo, hi = self._scope.channels[cfg.source].input_window()
        self._scope.set_simple_trigger(
            enabled=on, source=cfg.source,
            threshold_volts=max(lo, min(hi, cfg.level)),
            direction=cfg.direction, delay_samples=0,
            auto_trigger_ms=cfg.auto_ms if cfg.trigger == "auto" else 0)

    def _on_exit(self) -> None:
        if self._phase != "error":
            self._phase = "idle"
        self._capture_started = None

    def _fail(self, exc: BaseException) -> None:
        with self._lock:
            self._phase = "error"
            self._error = str(exc) or type(exc).__name__

    def _failing(self) -> bool:
        # Left for "waiting" or "acquiring" under the lock before a capture.
        return self._phase == "error"

    def _work(self) -> None:
        for _ in self.iterations():
            with self._lock:
                cfg = replace(self._config)
                plan = self._plan
                index = self._index
                stop_after = self._stop_after
            if ((cfg.n_files and index >= cfg.n_files)
                    or (stop_after is not None and index >= stop_after)):
                with self._lock:
                    how = "done" if stop_after is None else "finished"
                    self._stopped_reason = (
                        f"{how} — {index} file{'s' if index != 1 else ''} written")
                    self._stopping.set()
                return

            if free_bytes(self.recordings_dir) < plan.bytes_per_file() + MIN_FREE_BYTES:
                with self._lock:
                    self._stopped_reason = "stopped: the disk is nearly full"
                    self._error = self._stopped_reason
                    self._phase = "error"
                    self._stopping.set()
                return

            try:
                self._arm(cfg)
            except Exception as exc:
                self._fail(exc)
                self._pause(0.5)
                continue

            # Read once: the provider in force when the record began answers
            # for both ends of it. Called outside the lock, which a provider
            # that reads this session's state would otherwise deadlock on.
            provider = self.extra_modules
            extra_start = self._extra_snapshot(provider) if provider else None

            with self._lock:
                self._phase = "waiting" if cfg.trigger == "normal" else "acquiring"
                self._capture_started = perf_counter()
            t0 = perf_counter()
            try:
                cap = self._scope.capture_block(
                    n_samples=plan.n_samples, timebase=plan.timebase,
                    pre_trigger_samples=plan.pre_samples,
                    timeout_s=None, cancel=self._interrupt)
            except CaptureCancelled:
                with self._lock:
                    self._capture_started = None
                continue
            except Exception as exc:
                self._fail(exc)
                with self._lock:
                    self._capture_started = None
                self._pause(0.5)
                continue
            t_captured = perf_counter()

            with self._lock:
                self._phase = "writing"
            try:
                acq = self._write(cap, cfg, plan, index, provider, extra_start)
            except Exception as exc:
                self._fail(exc)
                self._pause(0.5)
                continue

            with self._lock:
                self._index += 1
                self._seq += 1
                acq.seq = self._seq
                acq.epoch = self._epoch
                self._files.append({"index": acq.index, "name": acq.name,
                                    "mb": acq.mb, "t_host": acq.t_host,
                                    "triggered": acq.triggered,
                                    "overflow": dict(acq.overflow)})
                for label, over in acq.overflow.items():
                    if over:
                        self._overflow_files[label] = self._overflow_files.get(label, 0) + 1
                self._bytes += int(acq.mb * 1e6)
                self._latest = acq
                self._capture_started = None
                self._gap_s = perf_counter() - t_captured
            _ = t0

    # --- writing and reduction -------------------------------------------

    def _extra_snapshot(self, provider) -> dict:
        """One call of the metadata provider as ``{module: flat attrs}``.

        Never raises: a provider that does is filed as ``provider_error`` on
        the modules it last returned, so the file still says something."""
        try:
            raw = provider()
            if not isinstance(raw, dict):
                raise TypeError(f"the metadata provider returned "
                                f"{type(raw).__name__}, not a dict of modules")
            # A copy first: a provider handing back a dict that another
            # thread updates would otherwise fail the walk part-way.
            items = list(raw.items())
        except Exception as exc:
            msg = _provider_error(exc)
            return {n: {"provider_error": msg}
                    for n in (self._extra_names or [PROVIDER_FALLBACK_MODULE])}
        out: dict = {}
        for name, attrs in items:
            try:
                name = str(name)
            except Exception:
                continue                 # a key with no name cannot be filed
            if name in RESERVED_MODULES:
                reason = "is the scope's own dataset"
            elif not name or name in (".", "..") or "/" in name or "\x00" in name:
                reason = "is not a usable HDF5 dataset name"
            else:
                reason = None
            if reason:
                if (name, reason) not in self._extra_refused:
                    self._extra_refused.add((name, reason))
                    _log.warning("DAQ metadata module %r not written: the name "
                                 "%s", name, reason)
                continue
            try:
                if not isinstance(attrs, dict):
                    raise TypeError(f"module {name!r} is a {type(attrs).__name__}, "
                                    f"not a dict of attributes")
                out[name] = _flatten(attrs)
            except Exception as exc:
                out[name] = {"provider_error": _provider_error(exc)}
        self._extra_names = list(out)
        return out

    def _extra_for_file(self, provider, extra_start: Optional[dict]) -> dict:
        """The provider's modules for the file about to be written. Never raises."""
        if provider is None and not extra_start:
            return {}
        try:
            end = self._extra_snapshot(provider) if provider else {}
            return _merge_extra(extra_start or {}, end)
        except Exception as exc:
            _log.warning("DAQ metadata left out of this file: %s",
                         _provider_error(exc))
            return {}

    def _write(self, cap, cfg: DaqConfig, plan: DaqPlan, index: int,
               provider: Optional[Callable[[], dict]] = None,
               extra_start: Optional[dict] = None) -> Acquisition:
        name = f"{cfg.basename}_{index}.h5"
        final = os.path.join(self._directory, name)
        # Write beside the final name and rename: a half-written file must
        # never appear in the viewer's file list, and a reader that opens one
        # mid-write gets an error rather than a truncated spectrum.
        partial = final + ".part"

        counts_by_ai = {}
        for label, counts in cap.counts.items():
            ai = usphere_h5.CHANNEL_TO_AI[label]
            factor = usphere_h5.scale_counts(plan.ranges[label],
                                             plan.voltage_min, plan.voltage_max)
            # usphere's reader is counts × LSB with no offset term, so the
            # offset comes out of each row here: the file reads input volts.
            shift = usphere_h5.offset_counts(plan.offsets.get(label, 0.0),
                                             plan.voltage_min, plan.voltage_max)
            scaled = counts.astype(np.float32) * factor
            if shift:
                scaled -= shift              # in place: 2^25 samples is 128 MB
            np.rint(scaled, out=scaled)
            counts_by_ai[ai] = np.clip(scaled, -32768, 32767).astype(np.int16)

        fsamp = plan.actual_rate_hz
        # Recorded, because the counts cannot show it: rescaled to the file's
        # rails, a channel clipped on ±1 V beside a ±5 V one tops out at 6554.
        over = {c: bool(cap.overflow.get(c, False)) for c in plan.channels}
        module = {
            usphere_h5.PICOSCOPE_MODULE: {
                "instrument": "PicoScope 4824A",
                "interval_ns": cap.interval_ns,
                "timebase": int(plan.timebase),
                "basename": cfg.basename,
                "file_index": int(index),
                "trigger_mode": cfg.trigger,
                "trigger_source": cfg.source.label,
                "trigger_level_volts": float(cfg.level),
                "trigger_direction": cfg.direction.name,
                "pretrigger_samples": int(plan.pre_samples),
                "triggered": (bool(cap.triggered) if cap.triggered is not None
                              else False),
                "channel_labels": [str(x) for x in plan.channels],
                "channel_ranges_volts": [float(plan.ranges[c]) for c in plan.channels],
                # Already taken out of the counts; kept so the ADC's own
                # reading (input + offset) can be recovered.
                "channel_analogue_offset_volts": [float(plan.offsets.get(c, 0.0))
                                                  for c in plan.channels],
                "volts_formula": "counts * (voltage_max - voltage_min) / 65536, "
                                 "input volts: the analogue offset is already "
                                 "subtracted",
                "channel_ai": [usphere_h5.CHANNEL_TO_AI[c] for c in plan.channels],
                "channel_overflow": [over[c] for c in plan.channels],
            }
        }
        extras = self._extra_for_file(provider, extra_start)
        module.update(extras)
        try:
            usphere_h5.write_counts(partial, counts_by_ai, n_samples=plan.n_samples,
                                    fsamp=fsamp, voltage_min=plan.voltage_min,
                                    voltage_max=plan.voltage_max, module_data=module)
        except Exception as exc:
            if not extras:
                raise
            # Something in the metadata h5py would not take: the record is
            # worth more than it, so write again with only the reason.
            msg = f"not written: {_provider_error(exc)}"
            _log.warning("DAQ metadata %s", msg)
            module = {usphere_h5.PICOSCOPE_MODULE: module[usphere_h5.PICOSCOPE_MODULE]}
            module.update({n: {"provider_error": msg} for n in extras})
            usphere_h5.write_counts(partial, counts_by_ai, n_samples=plan.n_samples,
                                    fsamp=fsamp, voltage_min=plan.voltage_min,
                                    voltage_max=plan.voltage_max, module_data=module)
        os.replace(partial, final)

        acq = Acquisition(
            index=index, path=final, name=name, t_host=unix_time(), fsamp=fsamp,
            n_samples=plan.n_samples, triggered=cap.triggered,
            mb=round(os.path.getsize(final) / 1e6, 3),
            channels=list(plan.channels), overflow=over,
            ranges={c: float(plan.ranges[c]) for c in plan.channels},
            offsets={c: float(plan.offsets.get(c, 0.0)) for c in plan.channels})
        if cfg.preview:
            self._reduce(acq, cap)
        return acq

    def _reduce(self, acq: Acquisition, cap) -> None:
        """Turn a capture into what the page draws, and fold it into the average.

        Done here, on the acquisition thread between captures, because it needs
        the samples that are about to be dropped — the file keeps them, but
        reading 2^22 samples back off disk to draw them would be silly.
        """
        bits = min(spectra.DEFAULT_NPERSEG_BITS, max(spectra.NPERSEG_BITS_MIN,
                                                     int(np.log2(acq.n_samples))))
        for label, volts in cap.volts.items():
            v = np.asarray(volts, dtype=np.float64)
            lo, hi = spectra.envelope(v, PREVIEW_BINS)
            acq.envelope[label] = (lo, hi)
            acq.measurements[label] = spectra.summarise(v, acq.fsamp)
            if acq.measurements[label]:
                acq.measurements[label]["overflow"] = bool(acq.overflow.get(label, False))
            f, pxx, nperseg = spectra.welch_psd(v, acq.fsamp, nperseg_bits=bits)
            acq.freqs = f
            acq.nperseg = nperseg
            acq.psd[label] = pxx
        # Every channel folded in, and the file counted, in one step: a poll
        # between two channels' folds divided n+1 files' sum by n.
        with self._lock:
            for label, pxx in acq.psd.items():
                if label in self._psd_sum and self._psd_sum[label].shape == pxx.shape:
                    self._psd_sum[label] = self._psd_sum[label] + pxx
                else:
                    self._psd_sum[label] = pxx.copy()
            self._psd_n += 1
