"""Triggered sweeps — the scope-mode acquisition loop.

An oscilloscope does not stream. It arms, waits for its trigger, captures one
window of time around that instant, draws it, and arms again — so a repetitive
signal holds still on screen, because every sweep starts at the same point in
its cycle. :class:`SweepSession` runs that loop on a dedicated thread over
block-mode captures and keeps the latest sweep for the surfaces to fetch.

The trigger modes are the four a bench scope has:

* ``auto``   — wait for the trigger, but capture anyway if none arrives within
  the auto timeout, so the screen never freezes: a flat or badly levelled
  signal still shows. The default.
* ``normal`` — capture only on a trigger; otherwise keep waiting, indefinitely,
  and keep showing the last triggered sweep. For rare events, and for slow
  signals that auto mode would keep free-running past.
* ``single`` — normal, but stop after the first triggered sweep. A one-shot,
  not a standing choice: once it lands, or the scope stops, the mode is the
  standing one again (``run_mode``), which is what Run goes back to.
* ``none``   — free-run: trigger off, every sweep taken at once.

Facts this is built on, measured on the rig's 4824A through the driver rather
than taken from the manual:

* The trigger event lands exactly at the pre-trigger index of the buffer, so
  aligning sweeps is just ``t = (i - pre) × interval``.
* The auto timer starts only once the pre-trigger buffer has filled, so the
  time a capture spent *armed* is its elapsed time less its collection time.
* The simple trigger has hysteresis, so "was this sweep triggered?" is answered
  from that armed time, never by looking for a crossing in the data — see
  :func:`~picoscope_4824a.scope.classify_trigger`.
* ``autoTrigger_ms`` is an int16 on the ps4000a: 32.767 s at most.

The device does one acquisition at a time, so sweeps and streaming are
mutually exclusive; the controller enforces that. While sweeps run, any other
change to the device — a channel range, the signal generator — is handed to
this thread with ``run_on_loop`` and applied *between* captures. A normal-mode
capture can wait forever, and the device object is not thread-safe, so "between
captures" is the only safe moment there is. The thread itself, and the ordering
those guarantees need, is :class:`~picoscope_4824a.loop.AcquisitionLoop`, which
DAQ runs share.
"""

from __future__ import annotations

import base64
import math
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from time import perf_counter
from time import time as unix_time
from typing import Any, Optional

import numpy as np

from . import ps4000a as ps
from .loop import AcquisitionLoop
from .ps4000a import Channel, PicoError, ThresholdDirection
from .scope import AUTO_TRIGGER_MS_MAX, Capture, CaptureCancelled
# Re-exported: the file viewer reduces traces the same way, for the same
# reason — a glitch one sample wide must survive being drawn a thousand
# pixels wide.
from .spectra import envelope

MODES = ("auto", "normal", "single", "none")
DIRECTIONS = ("RISING", "FALLING", "RISING_OR_FALLING", "ABOVE", "BELOW")

#: Horizontal divisions on the graticule. Fixed, as on a bench scope.
DIVISIONS = 10

#: Accepted time/div range. Below 10 ns/div a sweep is a handful of samples at
#: 80 MS/s; above 10 s/div a block capture is the wrong tool — stream instead.
TIME_PER_DIV_MIN = 10e-9
TIME_PER_DIV_MAX = 10.0

SAMPLES_MIN = 10
SAMPLES_MAX = 1_000_000

#: The driver's auto-trigger timeout is an int16 of milliseconds.
AUTO_MS_MAX = AUTO_TRIGGER_MS_MAX

#: Most bins sweep-trace returns per channel: well above any screen's width
#: (the page asks for at most 4000). Uncapped, one request for every sample of
#: a long sweep built a JSON document of 100+ MB and stalled the whole process
#: for seconds. sweep-save is the way to get every sample.
MAX_TRACE_BINS = 8192

#: How sweep-trace sends each envelope. "float": lists of volts, the default.
#: "int16": base64 of little-endian int16 codes with a per-channel scale and
#: zero, volts = zero + code × scale. That is about a quarter of the bytes
#: (8 channels at 1500 px: ~70 kB, not ~250 kB) and far less JSON to build,
#: for the page's ~8 polls a second on a link the cameras share.
TRACE_ENCODINGS = ("float", "int16")
_CODE_MAX = 32767

#: Recent sweeps held for sweep-save, so the one a client has on screen can
#: still be saved once newer ones land: the page shows a sweep up to ~130 ms
#: old, a dozen sweeps back at 100 sweeps/s, and more over a slow link. A
#: second's worth at MAX_SWEEPS_PER_S, bounded by memory too, but the newest
#: RECENT_MIN always stay: a big sweep comes slowly, so the one on screen is
#: the latest or the one before it.
RECENT_SWEEPS = 100
RECENT_BYTES = 64 * 2 ** 20
RECENT_MIN = 2

#: Automatic auto-timeout floor: short enough that a flat signal still refreshes
#: a few times a second, long enough for a signal that fills the screen to meet
#: its trigger first.
AUTO_MS_FLOOR = 200

#: Slack past a capture's expected time before the corner says Wait: the
#: driver's own RunBlock overhead (30-140 ms on the rig) and some.
WAIT_GRACE_S = 0.3

#: Upper bound on sweeps per second. The display polls at ~8 Hz and has no
#: persistence, so racing the USB link faster only burns CPU.
MAX_SWEEPS_PER_S = 100.0

#: Nominal ADC resolution of the 4824A. The driver scales samples to ±32767,
#: but only 12 bits of that are real, which is what bounds "is this a signal
#: or quantisation noise?".
ADC_BITS = 12


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------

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


def _as_number(key: str, value, what: str = "a number") -> float:
    # bool is an int to Python, but `level: true` is not a setting of 1 V.
    if isinstance(value, bool):
        raise ValueError(f"{key} must be {what}, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key} must be {what}, got {value!r}") from None


def _as_whole(key: str, value) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    number = _as_number(key, value, "a whole number")
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"{key} must be a whole number, got {value!r}")
    return int(number)


@dataclass
class SweepConfig:
    """Trigger and timebase settings — the front panel of the scope."""
    #: What the loop does now: auto, normal, none, or single while a one-shot
    #: is waiting for its sweep.
    mode: str = "auto"
    #: The standing mode, auto / normal / none, which Run uses. Single is a
    #: one-shot on top of it and gives way to it once its sweep lands or the
    #: scope stops, so it is never lost to whoever looks next.
    run_mode: str = "auto"
    source: Channel = Channel.A
    level: float = 0.0
    direction: ThresholdDirection = ThresholdDirection.RISING
    #: Seconds per horizontal division; a sweep spans :data:`DIVISIONS`.
    time_per_div: float = 1e-3
    #: Where the trigger sits across the sweep, in percent: 0 = left edge.
    position: float = 50.0
    #: Target samples per sweep. The plan takes the timebase whose count is
    #: nearest (within about √2 either side), and fewer at fast timebases,
    #: where the sample rate ceiling is what limits them.
    samples: int = 2000
    #: Auto-mode timeout. 0 = automatic (see :meth:`effective_auto_ms`).
    auto_ms: int = 0

    def __post_init__(self) -> None:
        if self.mode != "single":
            self.run_mode = self.mode

    @property
    def sweep_s(self) -> float:
        return self.time_per_div * DIVISIONS

    def effective_auto_ms(self) -> int:
        """The auto timeout actually programmed: explicit, or max(200 ms, one sweep).

        One sweep, because a signal whose period fits on screen should get the
        chance to meet its trigger before auto mode gives up on it.
        """
        if self.auto_ms > 0:
            return min(int(self.auto_ms), AUTO_MS_MAX)
        return int(min(AUTO_MS_MAX, max(AUTO_MS_FLOOR, self.sweep_s * 1000.0)))

    def updated(self, **changes: Any) -> "SweepConfig":
        """A validated copy with *changes* applied. ``None`` values are ignored."""
        new = replace(self)
        for key, value in changes.items():
            if value is None:
                continue
            if key == "mode":
                value = str(value).strip().lower()
                if value not in MODES:
                    raise ValueError(f"unknown mode {value!r}; expected one of "
                                     f"{', '.join(MODES)}")
                if value != "single":
                    new.run_mode = value
            elif key == "source":
                value = _as_channel(value)
            elif key == "direction":
                value = _as_direction(value)
            elif key == "level":
                value = _as_number(key, value)
                if not math.isfinite(value):
                    raise ValueError("level must be a finite number of volts")
            elif key == "time_per_div":
                value = _as_number(key, value)
                # repr, not :g: rounded, 100.0001 % reads "got 100".
                if not TIME_PER_DIV_MIN <= value <= TIME_PER_DIV_MAX:
                    raise ValueError(
                        f"time_per_div must be {TIME_PER_DIV_MIN:g}.."
                        f"{TIME_PER_DIV_MAX:g} s/div, got {value!r} — for "
                        "slower views, stream instead")
            elif key == "position":
                value = _as_number(key, value)
                if not 0.0 <= value <= 100.0:
                    raise ValueError(f"position must be 0..100 %, got {value!r}")
            elif key == "samples":
                value = _as_whole(key, value)
                if not SAMPLES_MIN <= value <= SAMPLES_MAX:
                    raise ValueError(f"samples must be {SAMPLES_MIN}..{SAMPLES_MAX}, "
                                     f"got {value}")
            elif key == "auto_ms":
                value = _as_whole(key, value)
                if not 0 <= value <= AUTO_MS_MAX:
                    raise ValueError(f"auto_ms must be 0..{AUTO_MS_MAX} "
                                     f"(the driver's limit), got {value}")
            else:
                raise TypeError(f"unknown sweep setting {key!r}")
            setattr(new, key, value)
        return new

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "run_mode": self.run_mode,
            "single": self.mode == "single",     # a one-shot is waiting
            "source": self.source.label,
            "level": self.level,
            "direction": self.direction.name,
            "time_per_div": self.time_per_div,
            "divisions": DIVISIONS,
            "sweep_s": self.sweep_s,
            "position": self.position,
            "samples": self.samples,
            "auto_ms": self.auto_ms,
            "auto_ms_effective": self.effective_auto_ms(),
        }


@dataclass(frozen=True)
class SweepPlan:
    """What the settings resolve to on the current channel configuration."""
    timebase: int
    interval_ns: float
    n_samples: int
    pre_samples: int
    channels: tuple
    #: The screen's width. The samples cover it and can run up to one past
    #: each edge, which the page clips.
    sweep_s: float

    def to_dict(self) -> dict:
        interval_s = self.interval_ns * 1e-9
        return {
            "timebase": self.timebase,
            "interval_s": interval_s,
            "rate_hz": 1.0 / interval_s if interval_s else 0.0,
            "n_samples": self.n_samples,
            "pre_samples": self.pre_samples,
            # The page reads this as "… per sweep": the screen, not the
            # fraction of a sample the capture runs past it.
            "capture_s": self.sweep_s,
            "channels": list(self.channels),
        }


def _inputs(scope) -> tuple:
    """Every input's settings, as one value to compare. Python state only."""
    return tuple((c.enabled, c.coupling, c.voltage_range, c.analogue_offset)
                 for c in scope.channels.values())


def _compute_plan(cfg: SweepConfig, channels: tuple, scope=None) -> SweepPlan:
    """What *cfg* resolves to with *channels* enabled.

    Without *scope*, by arithmetic alone: no driver call, so it can be
    answered from any thread while another owns the device. With it, on the
    thread that owns the device, the driver judges each timebase, as
    find_timebase does, and one it refuses is stepped past.
    """
    n_channels = len(channels)
    sweep_s = cfg.sweep_s
    max_rate = ps.max_sample_rate(n_channels)
    rate = min(cfg.samples / sweep_s, max_rate)
    if scope is None:
        timebase, interval_ns = ps.timebase_for_rate(rate, n_channels)
    else:
        timebase, interval_ns = scope.find_timebase(rate, cfg.samples)
    timebase, interval_ns = _nearer_timebase(cfg, timebase, interval_ns,
                                             max_rate, n_channels, scope)
    # Samples sit at t = (i - pre) × dt, so the trigger, sample pre, is at
    # t = 0 on the position marker. Enough samples either side to reach
    # that edge of the screen: rounding to the nearest left up to half a
    # sample of one edge blank (9 px at 100 ns/div on 5-8 channels).
    # The 1e-6 keeps a whole count that float error nudges up from
    # gaining a sample.
    span = sweep_s / (interval_ns * 1e-9)            # in samples
    pos = cfg.position / 100.0
    pre = max(0, math.ceil(span * pos - 1e-6))
    post = max(0, math.ceil(span * (1.0 - pos) - 1e-6))
    n = pre + post + 1
    return SweepPlan(timebase, interval_ns, n, pre, tuple(channels), sweep_s)


def _nearer_timebase(cfg: SweepConfig, timebase: int, interval_ns: float,
                     max_rate: float, n_channels: int, scope=None) -> tuple:
    """The faster neighbour of *timebase*, if its count is nearer the target.

    find_timebase never goes faster than asked, and timebases step in
    12.5 ns: 100 µs/div at 65,536 samples got 40,000 at 40 MS/s although
    80,000 at 80 MS/s fit. Nearer is on a log scale, so where both are
    allowed the count is within √2 of the target. Never past the rate the
    enabled channels allow, SAMPLES_MAX, or what the memory holds (what
    *scope*'s driver says it holds, and allows, when given).
    """
    if timebase <= 0:
        return timebase, interval_ns
    faster_ns = ps.timebase_to_interval_ns(timebase - 1)
    if 1e9 / faster_ns > max_rate * (1.0 + 1e-12):
        return timebase, interval_ns
    sweep_s = cfg.sweep_s
    n_slow = round(sweep_s / (interval_ns * 1e-9))
    n_fast = round(sweep_s / (faster_ns * 1e-9))
    if n_fast > SAMPLES_MAX or n_fast * n_slow >= cfg.samples ** 2:
        return timebase, interval_ns
    # The most samples _compute_plan makes of about n_fast intervals: each
    # edge rounds up, plus the trigger's own sample.
    if scope is None:
        max_samples = ps.max_block_samples(n_channels)
    else:
        try:
            _, max_samples = scope.get_timebase(timebase - 1, n_fast + 3)
        except PicoError:
            return timebase, interval_ns
    if n_fast + 3 > max_samples:
        return timebase, interval_ns
    return timebase - 1, faster_ns


# --------------------------------------------------------------------------
# reduction
# --------------------------------------------------------------------------

def _schmitt_rising_edges(v: np.ndarray, low: float, high: float) -> np.ndarray:
    """Sample indices where *v* switches low -> high through a hysteresis band."""
    state = np.full(v.size, -1, dtype=np.int8)       # -1 = undecided
    state[v >= high] = 1
    state[v <= low] = 0
    idx = np.where(state >= 0, np.arange(v.size), 0)
    np.maximum.accumulate(idx, out=idx)             # forward-fill the last decision
    filled = state[idx]
    decided = state[idx] >= 0
    rising = (filled[1:] == 1) & (filled[:-1] == 0) & decided[:-1]
    return np.nonzero(rising)[0] + 1


def measure(volts: np.ndarray, interval_s: float, range_volts: float) -> dict:
    """What a scope's measurement row shows for one channel of one sweep.

    Frequency uses a Schmitt trigger at mid-level with 10 % hysteresis, and is
    reported only when it can be trusted: the swing has to be well clear of
    quantisation noise (ten 12-bit steps), there must be at least two full
    cycles on screen, and those cycles must be regular. Otherwise ``None`` —
    a blank beats a confident wrong number.
    """
    v = np.asarray(volts, dtype=np.float64)
    if v.size == 0:
        return {}
    vmin, vmax = float(v.min()), float(v.max())
    vpp = vmax - vmin
    out = {
        "min": vmin, "max": vmax, "vpp": vpp,
        "mean": float(v.mean()),
        "rms": float(math.sqrt(float(np.mean(v * v)))),
        "freq_hz": None, "period_s": None,
    }
    lsb = 2.0 * range_volts / (2 ** ADC_BITS)
    if vpp > 10 * lsb and v.size >= 8:
        mid = 0.5 * (vmax + vmin)
        hyst = max(0.1 * vpp, 2 * lsb)
        edges = _schmitt_rising_edges(v, mid - hyst / 2, mid + hyst / 2)
        if edges.size >= 3:
            gaps = np.diff(edges).astype(np.float64)
            # Every cycle, not their spread: noise that re-crosses the band
            # adds a short cycle now and then, and among a hundred cycles a
            # few of those passed a 25 % spread test while pulling the
            # frequency 1-2 % high (12 % on a small signal). One sample of
            # slack for edges that fall between samples.
            med = float(np.median(gaps))
            if np.all(np.abs(gaps - med) <= max(1.0, 0.25 * med)):
                period = (edges[-1] - edges[0]) / (edges.size - 1) * interval_s
                if period > 0:
                    out["period_s"] = float(period)
                    out["freq_hz"] = float(1.0 / period)
    return out


def _rounded(a: np.ndarray) -> list:
    # 0.1 µV is below the smallest range's LSB; the rounding roughly halves
    # the JSON without losing anything a screen could show.
    return np.round(np.asarray(a, dtype=np.float64), 7).tolist()


def trace_encoding(value) -> str:
    """*value* as one of :data:`TRACE_ENCODINGS`, or a ValueError naming it."""
    enc = str(value).strip().lower()
    if enc not in TRACE_ENCODINGS:
        raise ValueError(f"encoding must be one of {', '.join(TRACE_ENCODINGS)}, "
                         f"got {value!r}")
    return enc


def _packed(lo: np.ndarray, hi: np.ndarray, grid: Optional[tuple] = None) -> dict:
    """One channel's envelope as int16 codes (the "int16" trace encoding).

    *grid* is the channel's (range, offset) in volts. A capture's volts are
    counts × range/32767 − offset, so on that grid the codes are the ADC
    counts themselves and decode to the volts the float form sends. Volts
    not on it to within 1 % of a count (float32 rounding is a few % of one
    with a large offset on a small range) are coded over their own extent
    instead: a step of (max − min)/65534, never coarser than one count,
    since input volts span at most the range's full scale.
    """
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    if not lo.size or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        # Nothing to scale by: as floats, which a client also reads.
        return {"min": _rounded(lo), "max": _rounded(hi)}

    def packed(zero, scale, q):
        b64 = [base64.b64encode(c.astype("<i2").tobytes()).decode("ascii") for c in q]
        return {"min": b64[0], "max": b64[1], "zero": zero, "scale": scale}

    rng, offset = grid or (None, 0.0)
    if rng and rng > 0:
        zero, scale = 0.0 - float(offset), float(rng) / _CODE_MAX
        q = [np.rint((a - zero) / scale) for a in (lo, hi)]
        if all(c.min() >= -32768 and c.max() <= 32767
               and np.abs(zero + c * scale - a).max() <= 0.01 * scale
               for c, a in zip(q, (lo, hi))):
            return packed(zero, scale, q)
    bottom = float(min(lo.min(), hi.min()))
    top = float(max(lo.max(), hi.max()))
    zero = (top + bottom) / 2
    scale = (top - bottom) / (2 * _CODE_MAX) or 1.0      # a flat trace: any
    return packed(zero, scale, [np.clip(np.rint((a - zero) / scale), -_CODE_MAX, _CODE_MAX)
                                for a in (lo, hi)])


# --------------------------------------------------------------------------
# one sweep
# --------------------------------------------------------------------------

@dataclass
class Sweep:
    """One published sweep, with the settings and ranges it was taken with."""
    id: int
    capture: Capture
    config: SweepConfig
    plan: SweepPlan
    ranges: dict                      # label -> range volts at capture time
    t_host: float
    #: the session that numbered it: ids are unique only within one
    epoch: str = ""
    #: the settings generation it was taken at: a later change makes it old
    gen: int = 0
    #: the inputs' settings it was taken on (_inputs): so does a change there
    inputs: tuple = ()
    _measured: Optional[dict] = field(default=None, repr=False)
    _measure_lock: threading.Lock = field(default_factory=threading.Lock,
                                          repr=False, compare=False)

    @property
    def status(self) -> str:
        if self.capture.triggered is None:
            return "free-run"
        return "triggered" if self.capture.triggered else "auto"

    @property
    def trigger_index(self) -> int:
        idx = self.capture.trigger_index
        return self.plan.pre_samples if idx is None else idx

    @property
    def nbytes(self) -> int:
        """Memory its samples hold, counts and volts."""
        cap = self.capture
        return sum(a.nbytes for d in (cap.counts, cap.volts) for a in d.values())

    def measurements(self) -> dict:
        """Computed on first request, not per sweep: at 100 sweeps/s nobody reads
        most of them, and a full-resolution pass per channel is the costly part.
        Locked, so viewers polling the same sweep share one pass, not one each."""
        if self._measured is None:
            with self._measure_lock:
                if self._measured is None:
                    dt = self.capture.interval_ns * 1e-9
                    out = {}
                    for label, v in self.capture.volts.items():
                        m = measure(v, dt, self.ranges.get(label, 5.0))
                        if m:
                            # Clipped at the range: the amplitudes are
                            # what was left of the signal, not the signal.
                            m["overflow"] = bool(self.capture.overflow.get(label, False))
                        out[label] = m
                    self._measured = out
        return self._measured

    def meta(self) -> dict:
        """What a saved file records about how this sweep was taken."""
        cfg = self.config
        return {
            "sweep_id": self.id,
            "status": self.status,
            "mode": cfg.mode,
            "trigger_source": cfg.source.label,
            "trigger_level_volts": cfg.level,
            "trigger_direction": cfg.direction.name,
            "time_per_div_s": cfg.time_per_div,
            "position_percent": cfg.position,
            "captured_unix": self.t_host,
            # When it was taken, not when it was saved: a single shot can sit
            # on screen for minutes first.
            "captured_iso": datetime.fromtimestamp(self.t_host).isoformat(
                timespec="milliseconds"),
        }

    def to_dict(self, max_points: int = 1000, encoding: str = "float") -> dict:
        encoding = trace_encoding(encoding)
        cap = self.capture
        dt = cap.interval_ns * 1e-9
        trig = self.trigger_index
        bins = max(2, min(int(max_points), MAX_TRACE_BINS, cap.n_samples))
        traces = {}
        for label, v in cap.volts.items():
            lo, hi = envelope(v, bins)
            if encoding == "int16":
                rng = cap.ranges.get(label) or self.ranges.get(label)
                traces[label] = _packed(lo, hi, (rng, cap.offsets.get(label, 0.0)))
            else:
                traces[label] = {"min": _rounded(lo), "max": _rounded(hi)}
        # Only on request, so the default document is as it always was.
        extra = {"encoding": encoding} if encoding != "float" else {}
        return {
            "id": self.id,
            "epoch": self.epoch,
            "t_host": self.t_host,
            "status": self.status,
            "triggered": cap.triggered,
            "channels": list(cap.volts.keys()),
            "n_samples": cap.n_samples,
            "interval_s": dt,
            "rate_hz": 1.0 / dt if dt else 0.0,
            # Sample times relative to the trigger event. The window a client
            # draws comes from the *current* settings, not these, so a stopped
            # sweep pans and zooms with the controls, as on a digital scope.
            "t_start_s": -trig * dt,
            "t_end_s": (cap.n_samples - 1 - trig) * dt,
            "bins": min(bins, cap.n_samples),
            "samples_per_bin": cap.n_samples / min(bins, cap.n_samples),
            "trigger": {
                "mode": self.config.mode,
                "source": self.config.source.label,
                "level": self.config.level,
                "direction": self.config.direction.name,
                "index": trig,
                "wait_s": cap.wait_s,
            },
            "time_per_div": self.config.time_per_div,
            "position": self.config.position,
            "ranges": dict(self.ranges),
            # label -> analogue offset, volts. The traces are input volts, the
            # offset already taken out: the ADC saw them plus this.
            "offsets": dict(cap.offsets),
            # label -> True if any sample went past the channel's range (the
            # driver's over-range bit): that trace is clipped at the rails.
            "overflow": dict(cap.overflow),
            "traces": traces,
            **extra,
            "measurements": self.measurements(),
        }


# --------------------------------------------------------------------------
# the session
# --------------------------------------------------------------------------

class SweepSession(AcquisitionLoop):
    """Runs triggered sweeps on a dedicated thread.

    ::

        sweeps = SweepSession(scope)
        sweeps.start(mode="normal", source="A", level=0.5, time_per_div=1e-3)
        latest = sweeps.latest()            # a Sweep, or None
        sweeps.configure(level=0.8)         # a waiting capture re-arms
        sweeps.stop()
    """

    thread_name = "ps4000a-sweep"

    def __init__(self, scope) -> None:
        super().__init__(scope)
        self._config = SweepConfig()
        self._gen = 0                       # bumps on every settings change
        self._plan: Optional[SweepPlan] = None
        self._plan_key: Optional[tuple] = None

        self._latest: Optional[Sweep] = None
        self._recent: deque = deque()       # oldest first; ends with _latest
        self._recent_bytes = 0
        self._next_id = 1
        # Ids start at 1 again in every session (every server process), so a
        # client's "newer than" cursor means nothing across one. The epoch
        # names this session: a client that sees it change starts again.
        self._epoch = uuid.uuid4().hex
        self._phase = "stopped"             # stopped | armed | error
        self._armed_at: Optional[float] = None  # this capture's wait began
        self._ready_at: Optional[float] = None  # and ended: the unit is ready
        self._error: Optional[str] = None
        self._count = 0
        self._rate_hz = 0.0
        self._last_sweep_t: Optional[float] = None

    # --- properties -------------------------------------------------------

    @property
    def config(self) -> SweepConfig:
        with self._lock:
            return replace(self._config)

    def latest(self) -> Optional[Sweep]:
        with self._lock:
            return self._latest

    @property
    def epoch(self) -> str:
        return self._epoch

    def held(self, sweep_id: int = -1, epoch: Optional[str] = None) -> Sweep:
        """A sweep still in memory, by id; a negative id means the latest.

        *epoch*, if given, is the session the id was counted in: ids start at
        1 in every server process, so without it a page left open across a
        restart would name some other sweep. Raises if it is not held."""
        sweep_id = int(sweep_id)
        with self._lock:
            newest = self._next_id - 1
            if epoch and epoch != self._epoch:
                which = f"sweep {sweep_id}" if sweep_id >= 0 else "that sweep"
                raise RuntimeError(
                    f"{which} was taken by an earlier server process and is "
                    "gone — the server has restarted since")
            if self._latest is None:
                raise RuntimeError("no sweep to save yet — run the scope first")
            if sweep_id < 0:
                return self._latest
            for sweep in reversed(self._recent):
                if sweep.id == sweep_id:
                    return sweep
            if not 1 <= sweep_id <= newest:
                raise RuntimeError(f"there is no sweep {sweep_id} — this server "
                                   f"has taken sweeps 1 to {newest}")
            oldest = self._recent[0].id
            raise RuntimeError(
                f"sweep {sweep_id} is no longer held (only {oldest} to {newest} "
                "are) — stop the scope and save")

    def _hold(self, sweep: Sweep) -> None:
        """Keep *sweep* among the recent ones, dropping the oldest past the
        bounds. Under self._lock."""
        self._recent.append(sweep)
        self._recent_bytes += sweep.nbytes
        while len(self._recent) > RECENT_MIN and (
                len(self._recent) > RECENT_SWEEPS
                or self._recent_bytes > RECENT_BYTES):
            self._recent_bytes -= self._recent.popleft().nbytes

    # --- control ----------------------------------------------------------

    def configure(self, **changes: Any) -> dict:
        """Change settings. A running loop re-arms with them at once."""
        with self._lock:
            new = self._config.updated(**changes)
            if new != self._config:
                self._config = new
                self._gen += 1
                # The scope re-arms on these, so its wait starts again now. A
                # capture already collected is being read, not waiting.
                self._armed_at = perf_counter()
                if self._ready_at is not None:
                    self._ready_at = self._armed_at
                self._interrupt.set()
            return self.state()

    def configure_running(self, **changes: Any) -> Optional[dict]:
        """:meth:`configure`, but only while the loop runs; None, with nothing
        changed, if it does not. One step under the lock the loop decides a
        single sweep's stop under, so the answer cannot be "running" for a
        scope that is about to stop."""
        with self._lock:
            if not self.running:
                return None
            return self.configure(**changes)

    def _end_single(self) -> None:
        """A one-shot is over — its sweep landed, or the scope stopped: back to
        the standing mode. Under self._lock."""
        if self._config.mode == "single":
            self._config = replace(self._config, mode=self._config.run_mode)
            self._gen += 1

    def start(self, **changes: Any) -> dict:
        """Begin sweeping, optionally changing settings first."""
        with self._lock:
            if self.running:
                raise RuntimeError("the scope is already running — stop it first, "
                                   "or change settings with sweep-set")
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("the previous sweep thread has not exited yet")
            new = self._config.updated(**changes)
            if new != self._config:
                self._config = new
                self._gen += 1
            # Refuse the obvious up front rather than starting a loop that can
            # only report errors.
            self._check_runnable(self._config)

            self._phase = "armed"
            self._armed_at = perf_counter()
            self._ready_at = None
            self._error = None
            self._count = 0
            self._rate_hz = 0.0
            self._last_sweep_t = None
            self._plan_key = None
            self._start_thread()
            return self.state()

    # --- state ------------------------------------------------------------

    def state(self) -> dict:
        with self._lock:
            cfg = self._config
            running = self.running
            waiting_s = 0.0
            if running and self._phase == "armed" and self._armed_at is not None:
                end = self._ready_at if self._ready_at is not None else perf_counter()
                waiting_s = max(0.0, end - self._armed_at)
            plan = self._current_plan(cfg)
            plan = plan.to_dict() if plan is not None else None
            latest = self._latest
            # The average only moves when a sweep lands, so on its own it
            # would keep reporting the last rate while a normal-mode scope sits
            # waiting. Once the gap is clearly longer than the average implies,
            # report the gap instead.
            rate = self._rate_hz
            if running and self._last_sweep_t is not None and rate > 0:
                since = perf_counter() - self._last_sweep_t
                if since > 2.0 / rate:
                    rate = 1.0 / since
            out = {
                "running": running,
                "phase": self._phase if running else "stopped",
                "indicator": self._indicator(running, waiting_s, plan),
                "waiting_s": waiting_s,
                "config": cfg.to_dict(),
                # Bumps on every change to config: of two answers, the one
                # with the higher number has the newer settings, whichever
                # arrived last.
                "config_gen": self._gen,
                "plan": plan,
                "sweeps": self._count,
                "sweep_rate_hz": round(rate, 2),
                "last_id": latest.id if latest else None,
                "epoch": self._epoch,          # what last_id counts in
                "last_status": latest.status if latest else None,
                "last_age_s": (unix_time() - latest.t_host) if latest else None,
                # A stopped scope is not failing: what it was failing on
                # when it stopped is history, kept as last_error.
                "error": self._error if running else None,
                "last_error": None if running else self._error,
                "stopped_reason": None if running else self._stopped_reason,
                "warnings": self._warnings(cfg, plan),
            }
        return out

    def _current_plan(self, cfg: SweepConfig) -> Optional[SweepPlan]:
        """The plan for *cfg* on the channels enabled now. Under self._lock.

        The loop's own while it is current. Otherwise (stopped, before the
        first Run, or a change the loop has not planned for yet) the same
        arithmetic, so the readout describes what a Run would take. No
        driver call: this is answered from the page's 700 ms poll.
        """
        channels = tuple(c.label for c in self._scope.enabled_channels)
        if self._plan is not None and self._plan_key == (self._gen, channels):
            return self._plan
        if not channels:
            return None
        try:
            return _compute_plan(cfg, channels)
        except (ValueError, PicoError):
            return None

    def payload(self, since: int = -1, max_points: int = 1000,
                encoding: str = "float") -> dict:
        """State plus the latest sweep, if it is newer than *since*."""
        with self._lock:
            latest = self._latest
            newest = self._next_id - 1
            state = self.state()
        since = int(since)
        # Past every id this session has issued: the client's cursor is from
        # an earlier one (the server restarted under an open page). Treat it
        # as "nothing seen", or the client waits until the new ids catch up.
        if since > newest:
            since = -1
        sweep = None
        if latest is not None and latest.id > since:
            sweep = latest.to_dict(max_points, encoding)
        return {"state": state, "sweep": sweep}

    def _indicator(self, running: bool, waiting_s: float,
                   plan: Optional[dict]) -> str:
        """The one-word status a bench scope shows in its corner."""
        if not running:
            return "stop"
        if self._phase == "error":
            return "error"
        cfg = self._config
        if cfg.mode == "none":
            return "free-run"
        # waiting_s runs from the arm to the unit's "ready": the pre-trigger
        # fill, the wait for a trigger and the rest of the sweep, never the
        # transfer after it. So a steady trigger takes about one sweep, and
        # Wait means a sweep (at least WAIT_GRACE_S) past that. Auto mode
        # fires on its own, so there it means past the auto timer as well.
        capture_s = plan["capture_s"] if plan else cfg.sweep_s
        limit = capture_s + max(WAIT_GRACE_S, capture_s)
        if cfg.mode == "auto":
            limit += cfg.effective_auto_ms() / 1000.0
        if waiting_s > limit:
            return "wait"
        latest = self._latest
        # A sweep taken on earlier settings says nothing about these ones:
        # the sweep's own, or the inputs' (a range or coupling change on the
        # source can put the level out of reach).
        if (latest is None or self._count == 0 or latest.gen != self._gen
                or latest.inputs != _inputs(self._scope)):
            return "armed"
        return "trig'd" if latest.status == "triggered" else latest.status

    def _warnings(self, cfg: SweepConfig, plan: Optional[dict]) -> list:
        out = []
        try:
            src = self._scope.channels[cfg.source]
        except Exception:
            return out
        if cfg.mode != "none":
            rng = src.voltage_range.volts
            lo, hi = src.input_window()
            where = (f"±{rng:g} V range" if not src.analogue_offset else
                     f"{lo:g}..{hi:g} V window (±{rng:g} V with a "
                     f"{src.analogue_offset:g} V offset)")
            beyond = (f"level {cfg.level:g} V is at or beyond channel "
                      f"{cfg.source.label}'s {where} — ")
            # ABOVE and BELOW are level conditions: past the far end of the
            # range they hold all the time rather than never.
            always = ((cfg.direction is ThresholdDirection.ABOVE
                       and cfg.level <= lo)
                      or (cfg.direction is ThresholdDirection.BELOW
                          and cfg.level >= hi))
            if not src.enabled:
                out.append(f"trigger source {cfg.source.label} is switched off")
            elif always:
                out.append(beyond + f"{cfg.direction.name} is always met, so "
                           "every sweep fires at once (in effect free-run)")
            elif not lo < cfg.level < hi:
                out.append(beyond + "the trigger can never fire")
        if plan is not None and plan["n_samples"] < 50:
            n = plan["n_samples"]
            ceiling = self._scope.max_sample_rate()
            # Blame the rate ceiling only when it is what binds. Otherwise it
            # is the samples setting (10-49 is reachable from the API), or the
            # 12.5 ns timebase step: at 100 ns/div the counts on offer are 40
            # and 80, so 50-56 gets 40.
            if cfg.samples / cfg.sweep_s > ceiling:
                out.append(
                    f"only {n} samples per sweep at this timebase — the sample "
                    f"rate tops out at {ceiling / 1e6:g} MS/s with the channels "
                    "enabled now")
            elif cfg.samples < 50 and n >= cfg.samples:
                # n can be one more than asked for: a sample at each edge.
                # Fewer, and it is the step below that cut it.
                out.append(f"samples is set to {cfg.samples}, so each sweep "
                           f"is just {n} samples — raise it for a finer trace")
            else:
                out.append(f"only {n} samples per sweep — timebases step in "
                           f"12.5 ns, and this is the nearest count to the "
                           f"{cfg.samples} asked for")
        return out

    # --- the loop ---------------------------------------------------------

    def _check_runnable(self, cfg: SweepConfig) -> None:
        enabled = self._scope.enabled_channels
        if not enabled:
            raise RuntimeError("no channels are enabled")
        if cfg.mode != "none" and cfg.source not in enabled:
            raise RuntimeError(
                f"trigger source {cfg.source.label} is switched off — enable it, "
                "or trigger on a channel that is on")

    def _plan_for(self, cfg: SweepConfig, gen: int) -> SweepPlan:
        # Keyed by the generation *cfg* was snapshotted at, not the current
        # one: a change landing in between must not file a plan built from the
        # old settings under the new key.
        channels = tuple(c.label for c in self._scope.enabled_channels)
        key = (gen, channels)
        if self._plan is not None and key == self._plan_key:
            return self._plan
        plan = _compute_plan(cfg, channels)
        # Here, on the thread that owns the device, the driver has the last
        # word: should it refuse what the arithmetic took, plan as
        # find_timebase does, past what it refuses, rather than fail on it
        # every retry.
        try:
            _, max_samples = self._scope.get_timebase(plan.timebase, plan.n_samples)
            refused = bool(max_samples) and plan.n_samples > max_samples
        except PicoError:
            refused = True
        if refused:
            plan = _compute_plan(cfg, channels, scope=self._scope)
        with self._lock:
            self._plan, self._plan_key = plan, key
        return plan

    def _arm(self, cfg: SweepConfig) -> None:
        # Re-programmed every sweep: the threshold is sent in ADC counts, so a
        # range or offset change on the source channel makes the previous one
        # wrong. Clamped to what the ADC can see, -range..+range less the
        # offset, at the input.
        on = cfg.mode != "none"
        lo, hi = self._scope.channels[cfg.source].input_window()
        self._scope.set_simple_trigger(
            enabled=on, source=cfg.source,
            threshold_volts=max(lo, min(hi, cfg.level)),
            direction=cfg.direction, delay_samples=0,
            auto_trigger_ms=cfg.effective_auto_ms() if cfg.mode == "auto" else 0)

    def _fail(self, exc: BaseException) -> None:
        with self._lock:
            self._phase = "error"
            self._error = str(exc) or type(exc).__name__

    def _failing(self) -> bool:
        # Left for "armed" under the lock before a capture.
        return self._phase == "error"

    def _on_stop(self) -> None:
        # A single still waiting is over the moment the scope stops counting
        # as running, not when its thread is gone: a sweep-set in between is
        # answered "stopped", and what it stores is for the next run.
        self._end_single()

    def _on_ready(self) -> None:
        """The unit has collected the block: from here on it is a transfer."""
        with self._lock:
            self._ready_at = perf_counter()

    def _on_exit(self) -> None:
        # Stopped, whatever it was doing. An error it was retrying when it
        # stopped stays as state's last_error, not as the scope's state.
        self._phase = "stopped"
        # A stop, or the single landing, has ended the single already, and one
        # stored since is kept. Only a loop that died on its own leaves one.
        if not self._stopping.is_set():
            self._end_single()

    def _work(self) -> None:
        for _ in self.iterations():
            with self._lock:
                cfg = replace(self._config)
                gen = self._gen
            # Device changes run on this thread, between captures, so these
            # are what the capture below is taken on.
            inputs = _inputs(self._scope)
            try:
                self._check_runnable(cfg)
                plan = self._plan_for(cfg, gen)
                self._arm(cfg)
            except Exception as exc:
                self._fail(exc)
                self._pause(0.5)                  # until the settings change
                continue

            with self._lock:
                self._phase = "armed"
                self._error = None
                # Timed from here to the unit's "ready": see _indicator.
                self._armed_at = perf_counter()
                self._ready_at = None
            t_sweep = perf_counter()
            try:
                cap = self._scope.capture_block(
                    n_samples=plan.n_samples, timebase=plan.timebase,
                    pre_trigger_samples=plan.pre_samples,
                    timeout_s=None, cancel=self._interrupt,
                    on_ready=self._on_ready)
            except CaptureCancelled:
                continue                          # stop, new settings, or a call
            except Exception as exc:
                self._fail(exc)
                self._pause(0.5)
                continue

            ranges = {label: self._scope.channels[Channel[label]].voltage_range.volts
                      for label in cap.volts}
            with self._lock:
                sweep = Sweep(self._next_id, cap, cfg, plan, ranges, unix_time(),
                              epoch=self._epoch, gen=gen, inputs=inputs)
                self._next_id += 1
                self._latest = sweep
                self._hold(sweep)
                self._count += 1
                now = perf_counter()
                if self._last_sweep_t is not None:
                    inst = 1.0 / max(1e-6, now - self._last_sweep_t)
                    self._rate_hz = (inst if self._count <= 2
                                     else 0.8 * self._rate_hz + 0.2 * inst)
                self._last_sweep_t = now
                self._armed_at = self._ready_at = None   # until the next arm
                # Decided here, under the lock, against the settings now: a
                # change that landed during the capture's tail was answered
                # "running", so it gets its sweep rather than a stop. An
                # unchanged generation means unchanged settings.
                single_done = (cfg.mode == "single" and cap.triggered
                               and self._gen == gen)
                if single_done:
                    self._stopped_reason = "single sweep captured"
                    self._stopping.set()
                    self._end_single()
            if single_done:
                return

            # Pace: a scope that sweeps faster than anyone can look only burns
            # CPU and USB. Cut short by any interrupt.
            spare = (1.0 / MAX_SWEEPS_PER_S) - (perf_counter() - t_sweep)
            if spare > 0:
                self._pause(spare)
