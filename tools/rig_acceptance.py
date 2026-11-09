"""Rig acceptance: measure on the bench what the code assumes about the 4824A.

The scope-mode audit (2026-10) was barred from hardware, so several things
the code relies on have only met the simulator or a fake driver. This script
measures them with a loopback: the 4824A's own AWG output, cabled into
channel A.

    preflight  is the AWG really into A? (1 kHz, 1 Vpp; the signal tests
               below are skipped if not)
    timebase   GetTimebase2's float32 interval at slow timebases (n2)
    offset     the analogue offset's sign: DC from the AWG, offset +/-1 V (m4)
    gating     whether ABOVE / BELOW are level conditions, inside and at
               +/-range, against the sweep's own warnings (m22)
    level      trigger level accuracy on four ranges, all five directions
    index      the trigger lands at the pre-trigger index / sweep position
    modes      auto, normal and single timing; cancel latency; re-arm after
               sweep-set
    overflow   which overflow bit a clipped channel raises (M3)
    rate       sweeps per second at 2^16 samples on 1, 4 and 8 channels
    getvalues  block transfer rate: would close() and shutdown() wait long
               enough for the largest DAQ block at that rate? (m5)
    midblock   SetChannel while a block is armed (m3): the controller must
               refuse it; then what the DLL itself does when asked underneath

Run it::

    python tools/rig_acceptance.py                # the simulator: a self-test
    python tools/rig_acceptance.py --real         # the bench; asks you to type YES
    python tools/rig_acceptance.py --real --only offset,gating

The scope is single-owner: close it in the xsphere-daq panel (or PicoScope 7)
first, or the open fails. It prints a table and writes a JSON report (to
recordings/acceptance/ unless --report says otherwise). Exit code 0 if nothing
failed, 1 if a check failed or errored or the run ended with the generator on
or the scope open, 2 if not confirmed or bad usage, 3 if the scope could not
be opened.

Everything goes through ScopeController. The device object (ctrl.scope, never
ctypes) is used only where the command surface hides what is being measured:
raw ADC counts (offset, midblock), the driver's own float32 interval
(timebase), and the mid-block SetChannel probe that the controller refuses by
design.

Safety. The generator stays under --awg-max-vpp (default 2 Vpp; the AWG's own
ceiling is 4) and inside its +/-2 V output window, and every signal fits inside
channel A's range, except in the overflow check, which drives 1 V peak into
+/-500 mV on purpose: far inside what the input withstands. A lower
--awg-max-vpp scales the signals down. However the run ends (a failure,
Ctrl+C), the generator is switched off and the controller shut down on the
way out; a second Ctrl+C is ignored until that is done. The one exception is
a probe thread still stuck inside the driver: then nothing more is sent to
it, and the run says so and fails. The midblock probe runs last: it calls the
DLL in a way the controller never does.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import signal
import sys
import textwrap
import threading
import time
from datetime import datetime
from time import perf_counter

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from picoscope_4824a import ps4000a as ps                        # noqa: E402
# The controller's own settle bound, so the getvalues check tracks it.
from picoscope_4824a.controller import (SETTLE_MARGIN_S,           # noqa: E402
                                        ScopeController, _transfer_s)
from picoscope_4824a.daq import BITS_MAX as DAQ_BITS_MAX         # noqa: E402
from picoscope_4824a.loop import AcquisitionLoop                 # noqa: E402
from picoscope_4824a.ps4000a import (Channel, Coupling, PicoError,  # noqa: E402
                                     Range)
from picoscope_4824a.recorder import default_recordings_dir      # noqa: E402
from picoscope_4824a.sweep import measure                        # noqa: E402

TESTS = ("timebase", "offset", "gating", "level", "index", "modes",
         "overflow", "rate", "getvalues", "midblock")
#: The tests that read the loopback, so preflight runs before them. timebase,
#: rate and getvalues only time the driver and the transfers.
NEEDS_SIGNAL = frozenset(TESTS) - {"timebase", "rate", "getvalues"}

#: controller._settle first calls loop.stop() with its default join, and only
#: then waits the block's transfer bound plus the margin: close() waits both.
FIRST_STOP_S = inspect.signature(AcquisitionLoop.stop).parameters["timeout_s"].default
#: How long a probe thread gets to leave the driver, in midblock and again in
#: cleanup; its capture times out at 5 s.
PROBE_JOIN_S = 10.0

#: The AWG's output window: amplitude and offset together within +/-2 V.
AWG_PEAK_V = 2.0
AWG_CEILING_VPP = ps.SIGGEN_MAX_PK_TO_PK_UV / 1e6
#: A signal "fits" a channel when its peak is within this share of the range.
FIT = 0.9
#: Trigger level tolerance, as a share of the range. Loose on purpose: this
#: is acceptance, not calibration, and the report carries the exact errors.
LEVEL_TOL = 0.01
LABELS = "ABCDEFGH"

PASS, FAIL, INFO, SKIP, ERROR = "PASS", "FAIL", "INFO", "SKIP", "ERROR"

CONFIRM_BANNER = """\
This drives the real PicoScope 4824A.

  * Cable the scope's AWG output into channel A; leave B-H unconnected.
  * Close the scope in the xsphere-daq panel or PicoScope 7 first.
  * The generator goes up to {vpp:g} Vpp (sine, triangle, square, and DC at
    +0.5 V). It is switched off, and the scope closed, when the run ends.
  * The overflow check clips channel A on purpose: up to 1 V peak into its
    +/-500 mV range, far inside what the input withstands.
  * The last test (midblock) calls SetChannel while a block is armed, which
    the controller never does. If the driver hangs there, the run says so
    and leaves the scope open; re-plug its USB. --skip midblock leaves it out.
"""


class StepFailed(RuntimeError):
    """A controller command came back ok: false."""


def check_awg(vpp: float, offset: float, max_vpp: float,
              range_volts: float | None = None, overdrive: bool = False) -> None:
    """Refuse a generator setting outside the limits this script keeps to."""
    if not 0.0 <= vpp <= max_vpp:
        raise ValueError(f"AWG {vpp:g} Vpp is outside 0..{max_vpp:g} Vpp "
                         "(--awg-max-vpp)")
    peak = abs(offset) + vpp / 2.0
    if peak > AWG_PEAK_V:
        raise ValueError(f"AWG peak {peak:g} V is outside the generator's "
                         f"+/-{AWG_PEAK_V:g} V window")
    if range_volts is not None and not overdrive and peak > FIT * range_volts:
        raise ValueError(f"AWG peak {peak:g} V does not fit channel A's "
                         f"+/-{range_volts:g} V range")


def rlabel(name: str) -> str:
    """'R_500MV' -> '+/-500 mV', in ASCII for any console."""
    v = Range[name].volts
    return f"+/-{v * 1000:g} mV" if v < 1 else f"+/-{v:g} V"


def fit_at(v: np.ndarray, i: int, half: int = 200) -> tuple[float, float]:
    """A line through samples i-half..i+half: (value at i, slope per sample).

    +/-20 us at 10 MS/s: wide enough that noise cannot flip the slope's sign
    (+/-20 samples did, on +/-5 V), and well short of the triangle's apexes,
    which sit at least 125 us from every level t_level tries."""
    lo, hi = max(0, i - half), min(len(v), i + half + 1)
    slope, at = np.polyfit(np.arange(lo, hi) - i, v[lo:hi], 1)
    return float(at), float(slope)


def edge_index(v: np.ndarray, i: int, level: float = 0.0, search: int = 50):
    """The rising crossing of *level* nearest sample *i*: its first sample
    at or above the level."""
    lo, hi = max(1, i - search), min(len(v), i + search + 1)
    hits = np.nonzero((v[lo - 1:hi - 1] < level) & (v[lo:hi] >= level))[0] + lo
    return int(hits[np.argmin(np.abs(hits - i))]) if hits.size else None


def _num(x, fmt: str = "{:.3g}") -> str:
    return "-" if x is None else fmt.format(x)


# --------------------------------------------------------------------------
# the bench
# --------------------------------------------------------------------------

class Bench:
    """The controller, the run's settings, and the rows it has measured."""

    def __init__(self, ctrl: ScopeController, args) -> None:
        self.ctrl = ctrl
        self.sim = ctrl.simulated
        self.quick = bool(args.quick)
        self.max_vpp = float(args.awg_max_vpp)
        self.big = bool(args.big)
        self.rows: list[dict] = []
        self.threads: list[threading.Thread] = []

    # --- results ----------------------------------------------------------

    def row(self, test, case, measured, expected, verdict, note="", **data):
        r = {"test": test, "case": case, "measured": measured,
             "expected": expected, "verdict": verdict, "note": note,
             "data": data}
        self.rows.append(r)
        print(f"  {verdict:5} {test:9} {case}: {measured}"
              + (f"  [{note}]" if note and verdict in (FAIL, ERROR) else ""),
              flush=True)
        return r

    def judged(self, ok: bool) -> str:
        return PASS if ok else FAIL

    def timing(self, ok: bool) -> str:
        """The simulator's timing is its own pacing, not the hardware's."""
        return INFO if self.sim else self.judged(ok)

    # --- commands -----------------------------------------------------------

    @staticmethod
    def ok(result: dict, what: str) -> dict:
        if not result.get("ok", False):
            raise StepFailed(f"{what}: {result.get('error')}")
        return result

    def settle(self) -> None:
        if not self.sim:
            time.sleep(0.2)               # the generator and input settle

    def range_a(self) -> float:
        chans = self.ok(self.ctrl.get_channels(), "get_channels")["channels"]
        return float(chans[0]["range_volts"])

    def channels(self, n: int = 1, range_a: str = "R_5V",
                 others: str = "R_5V") -> None:
        """First *n* channels on, DC. The generator goes to 0 V first, so a
        signal sized for the old range never sits on a smaller new one."""
        self.ok(self.ctrl.siggen_off(), "siggen_off")
        for i, label in enumerate(LABELS):
            self.ok(self.ctrl.set_channel(
                label, enabled=i < n, range=range_a if i == 0 else others,
                coupling="DC", offset=0.0),
                f"set_channel {label}")

    def vpp(self, want: float) -> float:
        """*want* Vpp, or less if --awg-max-vpp says so."""
        return min(want, self.max_vpp)

    def awg(self, wave: str, vpp: float = 0.0, offset: float = 0.0,
            freq: float = 1000.0, overdrive: bool = False) -> None:
        check_awg(vpp, offset, self.max_vpp, self.range_a(), overdrive)
        self.ok(self.ctrl.set_siggen(wave=wave, frequency=freq, amplitude=vpp,
                                     offset=offset), "set_siggen")
        self.settle()

    def dc(self, volts: float) -> None:
        # Amplitude 0, the level in the offset: the call siggen-off makes, at 0 V.
        self.awg("DC_VOLTAGE", 0.0, volts, freq=0.0)

    def trigger(self, enabled: bool = True, level: float = 0.0,
                direction: str = "RISING", auto_ms: int = 500) -> None:
        self.ok(self.ctrl.set_trigger(enabled=enabled, source="A",
                                      threshold=level, direction=direction,
                                      delay=0, auto_trigger_ms=auto_ms),
                "set_trigger")

    def block(self, samples: int, rate: float, pre: int = 0,
              timeout: float = 5.0, max_points: int | None = None) -> dict:
        """A block capture through the controller, every sample returned
        (unless *max_points* asks for fewer)."""
        cap = self.ok(self.ctrl.capture_block(
            samples=samples, rate=rate, pre_trigger=pre, timeout=timeout,
            max_points=max_points or samples), "capture_block")["capture"]
        cap["v"] = {k: np.asarray(v, dtype=np.float64)
                    for k, v in cap.get("volts", {}).items()}
        return cap

    def raw(self, samples: int, rate: float, pre: int = 0, timeout: float = 5.0):
        """A capture from the device object: raw counts, whatever the software
        later does with them. Only while nothing else is using the device."""
        if self.ctrl.sweep.active or self.ctrl.daq.active:
            raise RuntimeError("raw capture while an acquisition runs")
        return self.ctrl.scope.capture_block(
            n_samples=samples, sample_rate_hz=rate, pre_trigger_samples=pre,
            timeout_s=timeout)

    def mean_dc(self, samples: int = 5000) -> float:
        """Channel A's mean in volts, trigger off."""
        self.trigger(enabled=False)
        return float(self.block(samples, 1e6, max_points=samples)["v"]["A"].mean())

    def rms_a(self, samples: int = 5000) -> float:
        """Channel A's AC rms in volts, trigger off."""
        self.trigger(enabled=False)
        return float(self.block(samples, 1e6, max_points=samples)["v"]["A"].std())

    # --- sweeps -------------------------------------------------------------

    def sweep_state(self) -> dict:
        # The state only, no sweep, nothing measured: this is polled every
        # 2 ms beside the sweep thread it times. Not sweep_trace with a since
        # past every id, which counts as a cursor from an earlier process.
        return self.ctrl.sweep.state()

    def last_id(self) -> int:
        lid = self.sweep_state().get("last_id")
        return -1 if lid is None else int(lid)

    def wait_sweep(self, since: int, timeout: float, max_points: int = 4096):
        """The first sweep newer than *since*, and when it was seen; (None, t)."""
        end = perf_counter() + timeout
        while perf_counter() < end:
            r = self.ok(self.ctrl.sweep_trace(since=since, max_points=max_points),
                        "sweep_trace")
            if r.get("sweep"):
                return r["sweep"], perf_counter()
            time.sleep(0.002)
        return None, perf_counter()

    def watch(self, seconds: float) -> list:
        """(time, id, status) for each new sweep seen over *seconds*."""
        seen, last = [], self.last_id()
        end = perf_counter() + seconds
        while perf_counter() < end:
            st = self.sweep_state()
            lid = st.get("last_id")
            if lid is not None and lid != last:
                seen.append((perf_counter(), lid, st.get("last_status")))
                last = lid
            time.sleep(0.002)
        return seen

    def start_sweep(self, **kw) -> dict:
        kw.setdefault("source", "A")
        kw.setdefault("position", 50.0)
        kw.setdefault("auto_ms", 0)
        return self.ok(self.ctrl.start_sweep(**kw), "start_sweep")["sweep"]

    def stop_sweep(self) -> dict:
        return self.ok(self.ctrl.stop_sweep(), "stop_sweep")


# --------------------------------------------------------------------------
# the tests
# --------------------------------------------------------------------------

def t_preflight(b: Bench) -> bool:
    want = b.vpp(1.0)
    b.channels(1, "R_1V")
    b.awg("SINE", vpp=want)
    b.trigger(enabled=False)
    v = b.block(10_000, 1e6)["v"]["A"]                  # ten periods
    vpp = float(np.percentile(v, 99.9) - np.percentile(v, 0.1))
    freq = measure(v, 1e-6, 1.0)["freq_hz"]
    ok = (abs(vpp - want) <= 0.2 * want and freq is not None
          and abs(freq - 1000.0) <= 20.0)
    b.row("preflight", f"AWG sine 1 kHz {want:g} Vpp into A, +/-1 V",
          f"{vpp:.3f} Vpp, {_num(freq, '{:.1f}')} Hz", f"{want:.3f} Vpp, 1000 Hz",
          b.judged(ok), "" if ok else "is the AWG output cabled into channel A?",
          vpp=vpp, freq_hz=freq)
    return ok


def t_timebase(b: Bench) -> None:
    """n2: above ~1 s a sample, the driver's float32 interval rounds every
    candidate to just under the ideal. The choice must use exact arithmetic."""
    b.channels(1, "R_5V")
    for rate in (1e6, 1.0, 0.5, 0.15, 0.05):
        case = f"{rate:g} Hz"
        d = b.ctrl.describe_timebase(rate=rate)
        if not d.get("ok"):
            b.row("timebase", case, f"refused: {d.get('error')}",
                  "a timebase no faster than asked", FAIL)
            continue
        tb, chosen = int(d["timebase"]), float(d["interval_ns"])
        ideal = 1e9 / rate
        exact = ps.timebase_to_interval_ns(tb)
        drv, max_samples = b.ctrl.scope.get_timebase(tb, 1000)
        f32 = float(np.float32(exact))
        rounding = ("exact" if drv == exact else "float32 nearest" if drv == f32
                    else "float32 down" if drv < exact else "float32 up")
        no_faster = chosen >= ideal * (1 - 1e-12)
        # And the fastest such: one step faster would be faster than asked.
        tightest = tb == 0 or ps.timebase_to_interval_ns(tb - 1) < ideal * (1 - 1e-12)
        b.row("timebase", case,
              f"tb {tb}: driver {drv:.10g} ns, exact {exact:.10g} ns ({rounding})"
              + ("; driver's value is under the ideal" if drv < ideal else ""),
              "exact interval >= ideal, the tightest such",
              b.judged(no_faster and tightest),
              timebase=tb, ideal_ns=ideal, exact_ns=exact, chosen_ns=chosen,
              driver_ns=drv, driver_below_ideal=drv < ideal, rounding=rounding,
              max_samples=max_samples)


def t_offset(b: Bench) -> None:
    """m4: the documented front end digitises input + offset. Read in raw
    counts, so whatever the software does to convert them is beside the point."""
    rng = Range.R_2V
    b.channels(1, rng.name)
    b.dc(0.5)
    b.trigger(enabled=False)
    got = {}
    try:
        for off in (0.0, 1.0, -1.0):
            b.ok(b.ctrl.set_channel("A", True, rng.name, "DC", off), "set_channel A")
            b.settle()
            cap = b.raw(20_000, 1e6)
            got[off] = (float(cap.counts["A"].mean()) * rng.volts / ps.MAX_ADC,
                        float(cap.volts["A"].mean()))
    finally:
        b.ok(b.ctrl.set_channel("A", True, rng.name, "DC", 0.0), "set_channel A")
    v0 = got[0.0][0]
    b.row("offset", "AWG DC +0.5 V, offset 0, +/-2 V", f"ADC reads {v0:+.4f} V",
          "+0.5 V (the AWG's DC accuracy)", INFO, adc_volts=v0)
    for off in (1.0, -1.0):
        delta = got[off][0] - v0
        if abs(delta - off) <= 0.05:
            verdict, note = PASS, ""
        elif abs(delta + off) <= 0.05:
            verdict, note = FAIL, "opposite sign: the ADC sees input - offset"
        else:
            verdict, note = FAIL, "neither sign: is the offset applied at all?"
        b.row("offset", f"offset {off:+g} V",
              f"ADC moves {delta:+.4f} V", f"{off:+.3f} V (ADC sees input + offset)",
              verdict, note, adc_volts=got[off][0], delta_volts=delta)
    rep = {off: got[off][1] for off in got}
    if all(abs(rep[o] - v0) <= 0.05 for o in (1.0, -1.0)):
        how = "the conversion takes the offset out"
    elif all(abs(rep[o] - got[o][0]) <= 0.005 for o in (1.0, -1.0)):
        how = "the conversion ignores the offset"
    else:
        how = "neither"
    b.row("offset", "software volts at +1 / -1 V",
          f"{rep[1.0]:+.4f} / {rep[-1.0]:+.4f} V for input {v0:+.4f} V: {how}",
          "(informational: m4's conversion)", INFO,
          reported_volts={str(k): v for k, v in rep.items()})


def t_gating(b: Bench) -> None:
    """m22: are ABOVE / BELOW level conditions (fire at once while met) or
    edges? A DC input has no edges, so the two readings disagree on it."""
    rng = Range.R_1V
    auto = 150 if b.quick else 300
    b.channels(1, rng.name)
    b.dc(0.5)
    v0 = b.mean_dc()
    b.row("gating", "AWG DC +0.5 V on +/-1 V", f"reads {v0:+.4f} V", "+0.5 V", INFO,
          dc_volts=v0)
    r = rng.volts
    cases = [("ABOVE", v0 - 0.4), ("ABOVE", v0 + 0.3), ("BELOW", v0 + 0.3),
             ("BELOW", v0 - 0.4), ("ABOVE", -r), ("BELOW", r), ("ABOVE", r),
             ("BELOW", -r)]
    for d, level in cases:
        met = v0 > level if d == "ABOVE" else v0 < level
        _gate_case(b, d, level, auto, expect_fire=met,
                   why=f"DC {v0:+.2f} V {'meets' if met else 'never meets'} it")
    # Edges at the ends of the range never come, whatever the signal.
    vpp = b.vpp(1.6)
    b.awg("SINE", vpp=vpp)
    for d, level in (("RISING", r), ("FALLING", -r), ("RISING_OR_FALLING", r)):
        _gate_case(b, d, level, auto, expect_fire=False,
                   why=f"sine {vpp / 2:g} V peak: no edge there")


def _gate_case(b: Bench, direction: str, level: float, auto: int,
               expect_fire: bool, why: str) -> None:
    b.trigger(True, level, direction, auto_ms=auto)
    reps = 1 if b.quick else 2
    fired = []
    for _ in range(reps):
        cap = b.block(1000, 1e6, pre=500)
        wait = cap.get("wait_s") or 0.0
        fired.append(cap["triggered"] is True and wait < 0.5 * auto / 1000.0)
    warns = b.ok(b.ctrl.set_sweep(mode="auto", source="A", level=level,
                                  direction=direction),
                 "set_sweep")["sweep"]["warnings"]
    says = ("always" if any("always" in w for w in warns)
            else "never" if any("never" in w for w in warns) else "-")
    measured = all(fired) if expect_fire else any(fired)
    ok_unit = all(f == expect_fire for f in fired)
    ok_warn = (says != "always" or all(fired)) and (says != "never" or not any(fired))
    note = []
    if not ok_unit and expect_fire:
        note.append("the unit did not fire: "
                    + ("ABOVE/BELOW act as edges here, not levels"
                       if direction in ("ABOVE", "BELOW") else "unexpected"))
    elif not ok_unit:
        note.append("the unit fired on a condition the input never met")
    if not ok_warn:
        note.append(f"the sweep warns '{says}' but the unit did otherwise")
    b.row("gating", f"{direction} at {level:+.3f} V ({why})",
          f"{'fired at once' if measured else 'auto (no trigger)'}; "
          f"sweep warning: {says}",
          "fires at once" if expect_fire else "auto", b.judged(ok_unit and ok_warn),
          "; ".join(note), direction=direction, level=level, fired=fired,
          warnings=warns)


def t_level(b: Bench) -> None:
    """Where in the data does the trigger point sit? A 1 kHz triangle, a line
    fitted through the samples around the trigger index."""
    reps = 1 if b.quick else 3
    ranges = ("R_500MV", "R_1V", "R_2V", "R_5V")
    dirs = ("RISING", "FALLING", "RISING_OR_FALLING", "ABOVE", "BELOW")
    for rname in ranges:
        rv = Range[rname].volts
        ap = min(b.max_vpp / 2.0, 0.8 * rv)
        tol = LEVEL_TOL * rv
        b.channels(1, rname)
        b.awg("TRIANGLE", vpp=2 * ap)
        for d in dirs:
            errs, gated, bad, per = [], 0, [], {}
            for frac in (-0.5, 0.0, 0.5):
                level = frac * ap
                b.trigger(True, level, d, auto_ms=500)
                per[frac] = []
                for _ in range(reps):
                    cap = b.block(2000, 10e6, pre=1000)
                    if cap["triggered"] is not True:
                        bad.append(f"{level:+.3f} V: auto, no trigger")
                        continue
                    at, slope = fit_at(cap["v"]["A"], int(cap["trigger_index"]))
                    kind = _level_kind(d, at - level, slope, tol)
                    if kind == "crossing":
                        per[frac].append(at - level)
                        errs.append(at - level)
                    elif kind == "met":
                        gated += 1
                    else:
                        bad.append(f"{level:+.3f} V: fired at {at:+.4f} V, "
                                   f"slope {'+' if slope > 0 else '-'}")
            med = {f: (float(np.median(e)) if e else None) for f, e in per.items()}
            measured = "err " + " / ".join(
                _num(None if med[f] is None else med[f] * 1e3, "{:+.2f}")
                for f in (-0.5, 0.0, 0.5)) + " mV"
            if d in ("ABOVE", "BELOW"):
                # One capture cannot tell a gated fire that lands within tol of
                # the level from a crossing, so such fires sit in err: say so.
                measured += (f"; {gated} fired with the level already met "
                             "(any within tolerance count in err)")
            b.row("level", f"{rlabel(rname)} {d} at {-ap / 2:+g} / 0 / {ap / 2:+g} V",
                  measured, f"|err| <= {tol * 1e3:g} mV", b.judged(not bad),
                  "; ".join(bad), range=rname, direction=d, peak_volts=ap,
                  tolerance_volts=tol, median_error_volts=med, errors_volts=errs,
                  fired_with_level_met=gated)


def _level_kind(direction: str, err: float, slope: float, tol: float) -> str:
    """'crossing' (at the level, on the right edge), 'met' (ABOVE/BELOW fired
    while the level already held) or 'bad'."""
    on = abs(err) <= tol
    if direction == "RISING":
        return "crossing" if on and slope > 0 else "bad"
    if direction == "FALLING":
        return "crossing" if on and slope < 0 else "bad"
    if direction == "RISING_OR_FALLING":
        return "crossing" if on else "bad"
    up = direction == "ABOVE"
    if on and (slope > 0 if up else slope < 0):
        return "crossing"
    # A level condition may fire at once on arming, anywhere it holds.
    return "met" if (err > -tol if up else err < tol) else "bad"


def t_index(b: Bench) -> None:
    """The trigger event sits at the pre-trigger index (block) and at the
    sweep's position. A square wave's edge marks the instant in the data."""
    b.channels(1, "R_1V")
    b.awg("SQUARE", vpp=b.vpp(1.6))
    for pre in (200, 1000, 1800):
        b.trigger(True, 0.0, "RISING", auto_ms=500)
        cap = b.block(2000, 1e6, pre=pre)
        ti = cap.get("trigger_index")
        e = edge_index(cap["v"]["A"], int(ti)) if ti is not None else None
        ok = (cap["triggered"] is True and ti == pre
              and e is not None and abs(e - ti) <= 2)
        b.row("index", f"block, pre-trigger {pre} of 2000",
              f"index {ti}, edge at {e}" + ("" if e is None else f" ({e - ti:+d})"),
              f"index {pre}, edge within 2 samples", b.judged(ok),
              trigger_index=ti, edge_index=e, triggered=cap["triggered"])
    for pos in (10.0, 50.0, 90.0):
        before = b.last_id()
        b.start_sweep(mode="normal", level=0.0, direction="RISING",
                      time_per_div=2e-4, position=pos, samples=2000)
        try:
            sw, _ = b.wait_sweep(before, 3.0)
            plan = b.sweep_state().get("plan") or {}
        finally:
            b.stop_sweep()
        if sw is None:
            b.row("index", f"sweep, position {pos:g} %", "no sweep in 3 s",
                  "a triggered sweep", FAIL)
            continue
        ti = int(sw["trigger"]["index"])
        v = np.asarray(sw["traces"]["A"]["min"], dtype=np.float64)
        whole = len(v) == sw["n_samples"]
        e = edge_index(v, ti) if whole else None
        t0_ok = math.isclose(sw["t_start_s"], -ti * sw["interval_s"], rel_tol=1e-9,
                             abs_tol=1e-15)
        ok = (whole and ti == plan.get("pre_samples") and t0_ok
              and e is not None and abs(e - ti) <= 2)
        b.row("index", f"sweep, position {pos:g} %",
              f"index {ti} (plan {plan.get('pre_samples')}), edge at {e}"
              + ("" if e is None else f" ({e - ti:+d})"),
              "index = plan's pre, edge within 2 samples", b.judged(ok),
              "" if whole else "the trace came back binned",
              trigger_index=ti, plan_pre=plan.get("pre_samples"), edge_index=e,
              status=sw["status"])


def t_modes(b: Bench) -> None:
    """auto / normal / single timing, cancel latency, re-arm after sweep-set."""
    b.channels(1, "R_1V")
    b.awg("SINE", vpp=b.vpp(1.6))
    window = 1.0 if b.quick else 3.0
    sweep = dict(time_per_div=1e-4, samples=1000, position=50.0)
    out_of_reach, reachable = 0.95, 0.0          # against a peak of 0.8 V at most

    # auto, never triggering: one sweep per auto timeout
    auto = 200
    before = b.last_id()
    b.start_sweep(mode="auto", level=out_of_reach, direction="RISING",
                  auto_ms=auto, **sweep)
    try:
        b.wait_sweep(before, 2.0, max_points=2)            # the first one in
        seen = b.watch(window)
    finally:
        b.stop_sweep()
    gaps = np.diff([t for t, _, _ in seen]) * 1e3
    statuses = sorted({s for _, _, s in seen})
    med = float(np.median(gaps)) if len(gaps) else None
    ok = (statuses == ["auto"] and med is not None
          and auto * 0.95 <= med <= auto + 250)
    b.row("modes", f"auto, level out of reach, auto {auto} ms",
          f"{len(seen)} sweeps, every {_num(med, '{:.1f}')} ms "
          f"({_num(gaps.min() if len(gaps) else None, '{:.1f}')}.."
          f"{_num(gaps.max() if len(gaps) else None, '{:.1f}')}), status {statuses}",
          f"{auto}..{auto + 250} ms, all 'auto'", b.judged(ok),
          gaps_ms=gaps.tolist(), statuses=statuses)

    # auto, triggering
    before = b.last_id()
    b.start_sweep(mode="auto", level=reachable, direction="RISING", auto_ms=auto,
                  **sweep)
    try:
        b.wait_sweep(before, 2.0, max_points=2)
        st0, t0 = b.sweep_state(), perf_counter()
        seen = b.watch(window)
        st1, t1 = b.sweep_state(), perf_counter()
    finally:
        b.stop_sweep()
    rate = (st1["sweeps"] - st0["sweeps"]) / (t1 - t0)
    statuses = sorted({s for _, _, s in seen})
    b.row("modes", "auto, level 0 on a 1 kHz sine",
          f"{rate:.1f} sweeps/s, status {statuses}", "all 'triggered'",
          b.judged(statuses == ["triggered"]), sweeps_per_s=rate, statuses=statuses)

    # normal: waits; then sweep-set re-arms it; then stop releases it
    b.start_sweep(mode="normal", level=out_of_reach, direction="RISING", **sweep)
    try:
        time.sleep(0.6)
        st = b.sweep_state()
        b.row("modes", "normal, level out of reach, 0.6 s",
              f"{st['sweeps']} sweeps, indicator '{st['indicator']}'",
              "0 sweeps, 'wait'",
              b.judged(st["sweeps"] == 0 and st["indicator"] == "wait"),
              sweeps=st["sweeps"], indicator=st["indicator"])
        before = b.last_id()
        t0 = perf_counter()
        b.ok(b.ctrl.set_sweep(level=reachable), "set_sweep")
        sw, t_seen = b.wait_sweep(before, 2.0, max_points=2)
        lat = (t_seen - t0) * 1e3 if sw else None
        b.row("modes", "normal, sweep-set level 0 while it waits",
              f"first sweep after {lat:.1f} ms, {sw['status']}" if sw
              else "no sweep in 2 s",
              "a triggered sweep within 500 ms",
              b.judged(sw is not None and sw["status"] == "triggered" and lat < 500),
              latency_ms=lat)
        b.ok(b.ctrl.set_sweep(level=out_of_reach), "set_sweep")
        time.sleep(0.3)                              # waiting again
    finally:
        t0 = perf_counter()
        stop = b.ctrl.stop_sweep()
        lat = (perf_counter() - t0) * 1e3
    b.row("modes", "stop while normal waits",
          f"stopped={stop.get('stopped')} clean={stop.get('clean')} in {lat:.1f} ms",
          "stopped, clean, within 500 ms",
          b.judged(bool(stop.get("stopped") and stop.get("clean")) and lat < 500),
          latency_ms=lat, stop=stop)

    # single: one triggered sweep, then it stops itself
    t0 = perf_counter()
    b.start_sweep(mode="single", level=reachable, direction="RISING", **sweep)
    st = b.sweep_state()
    while st["running"] and perf_counter() < t0 + 3.0:
        time.sleep(0.002)
        st = b.sweep_state()
    lat = (perf_counter() - t0) * 1e3
    if st["running"]:
        b.stop_sweep()
    ok = (not st["running"] and st["sweeps"] == 1 and st["last_status"] == "triggered"
          and st["stopped_reason"] == "single sweep captured")
    b.row("modes", "single, level 0",
          f"{st['sweeps']} sweep ({st['last_status']}), stopped after {lat:.1f} ms: "
          f"{st['stopped_reason']}",
          "1 triggered sweep, then stopped", b.judged(ok),
          latency_ms=lat, sweeps=st["sweeps"], stopped_reason=st["stopped_reason"])


def t_overflow(b: Bench) -> None:
    """M3: a channel past its range sets its own bit of GetValues' overflow
    word. Only A is driven, so only bit 0 may be set."""
    vpp = min(b.max_vpp, 2.0)
    if vpp / 2.0 < 0.5 * 1.2:
        b.row("overflow", "1 V peak into +/-500 mV", "skipped",
              "needs --awg-max-vpp >= 1.2", SKIP)
        return
    b.channels(8, "R_500MV", others="R_5V")
    b.awg("SINE", vpp=vpp, overdrive=True)               # on purpose
    b.trigger(enabled=False)
    want = {c: c == "A" for c in LABELS}
    cap = b.block(10_000, 1e6, max_points=1000)
    over = {k: bool(v) for k, v in cap["overflow"].items()}
    peak = float(np.max(np.abs(cap["v"]["A"])))
    b.row("overflow", f"{vpp / 2:g} V peak into A at +/-500 mV, B-H on +/-5 V",
          f"set: {[k for k, v in over.items() if v] or 'none'}; "
          f"A peaks at {peak:.4f} V",
          "set: ['A']", b.judged(over == want), overflow=over, a_peak_volts=peak)

    b.ok(b.ctrl.set_channel("A", True, "R_5V", "DC", 0.0), "set_channel A")
    b.settle()
    cap = b.block(10_000, 1e6, max_points=1000)
    over = {k: bool(v) for k, v in cap["overflow"].items()}
    b.row("overflow", "the same into A at +/-5 V",
          f"set: {[k for k, v in over.items() if v] or 'none'}", "set: none",
          b.judged(not any(over.values())), overflow=over)

    b.ok(b.ctrl.set_channel("A", True, "R_500MV", "DC", 0.0), "set_channel A")
    b.settle()
    before = b.last_id()
    b.start_sweep(mode="none", time_per_div=1e-3, samples=1000)
    try:
        sw, _ = b.wait_sweep(before, 3.0, max_points=100)
    finally:
        b.stop_sweep()
    over = {k: bool(v) for k, v in ((sw or {}).get("overflow") or {}).items()}
    b.row("overflow", "a free-run sweep of the same, sweep-trace payload",
          f"set: {[k for k, v in over.items() if v] or 'none'}", "set: ['A']",
          b.judged(over == want), overflow=over)


def t_rate(b: Bench) -> None:
    """Sweeps per second at 2^16 samples, free-run (no trigger wait)."""
    window = 0.5 if b.quick else 3.0
    for n in (1, 4, 8):
        b.channels(n, "R_5V")
        b.awg("SINE", vpp=min(b.max_vpp, 2.0))
        before = b.last_id()
        b.start_sweep(mode="none", time_per_div=1e-3, samples=2 ** 16)
        try:
            first, _ = b.wait_sweep(before, 5.0, max_points=2)
            st0, t0 = b.sweep_state(), perf_counter()
            time.sleep(window)
            st1, t1 = b.sweep_state(), perf_counter()
        finally:
            b.stop_sweep()
        plan = st1.get("plan") or {}
        rate = (st1["sweeps"] - st0["sweeps"]) / (t1 - t0)
        ns, hz = plan.get("n_samples") or 0, plan.get("rate_hz") or 0.0
        collect = ns / hz if hz else 0.0
        other = (1.0 / rate - collect) * 1e3 if rate else None
        mb_s = rate * ns * n * 2 / 1e6
        b.row("rate", f"2^16 target, {n} channel{'s' if n > 1 else ''}, free-run",
              f"{rate:.1f} sweeps/s of {ns} samples at {hz / 1e6:.4g} MS/s "
              f"({collect * 1e3:.1f} ms collect + "
              f"{_num(other, '{:.1f}')} ms other); "
              f"{mb_s:.1f} MB/s",
              "measured (sweeps cap at 100/s)",
              INFO if first is not None and rate > 0 else FAIL,
              channels=n, sweeps_per_s=rate, n_samples=ns, rate_hz=hz,
              collect_s=collect, mb_per_s=mb_s)


def t_getvalues(b: Bench) -> None:
    """Block transfer rate, and what it means for m5: close() and shutdown()
    wait for a stopped acquisition only so long: the loop's own stop timeout,
    then the controller's bound (its USB 2.0 rate, plus a margin). At the
    measured rate, would they wait long enough for the largest block a DAQ
    run can take?"""
    cases = [(1, 1_000_000, 10e6), (4, 1_000_000, 10e6), (8, 1_000_000, 10e6)]
    if b.big:
        cases.append((8, 2 ** 24, 40e6))       # m5's case: over 5 s on USB 2.0
    largest = 2 ** DAQ_BITS_MAX
    for n, samples, rate in cases:
        b.channels(n, "R_5V")
        b.trigger(enabled=False)
        # What a capture costs regardless of size: the calls, the polling.
        t0 = perf_counter()
        small = b.block(1000, rate, max_points=10)
        fixed = (perf_counter() - t0) - 1000 / small["sample_rate_hz"]
        host = _host_cost(samples, n)
        t0 = perf_counter()
        cap = b.block(samples, rate, timeout=120.0, max_points=1000)
        total = perf_counter() - t0
        collect = cap["n_samples"] / cap["sample_rate_hz"]
        transfer = max(1e-6, total - collect - max(0.0, fixed) - host)
        thr = cap["n_samples"] * n / transfer
        need = largest * n / thr
        waits = FIRST_STOP_S + _transfer_s(largest, n) + SETTLE_MARGIN_S
        ok = need <= waits
        b.row("getvalues", f"{samples:,} x {n} ch at {rate / 1e6:g} MS/s",
              f"{total:.3f} s: {collect:.3f} collect, ~{transfer:.3f} transfer = "
              f"{thr / 1e6:.1f} MS/s; 2^{DAQ_BITS_MAX} x {n} would take {need:.1f} s",
              f"close() waits {waits:.1f} s for that", b.timing(ok),
              "" if ok else "slower than controller._transfer_s assumes: close() and "
                            "shutdown() would give up on the largest DAQ block "
                            "while it is still crossing USB",
              channels=n, samples=cap["n_samples"], total_s=total, collect_s=collect,
              fixed_s=fixed, host_s=host, transfer_s=transfer, samples_per_s=thr,
              assumed_samples_per_s=ps.USB2_AGGREGATE_SAMPLES_PER_SEC,
              largest_block_s=need, close_waits_s=waits, over_5s=transfer > 5.0)


def _host_cost(samples: int, n: int) -> float:
    """The Python side of a capture of this size: copy and convert to volts."""
    buf = np.zeros(samples, dtype=np.int16)
    t0 = perf_counter()
    for _ in range(n):
        ps.adc_to_volts(buf.copy().astype(np.float32), Range.R_5V)
    return perf_counter() - t0


def t_midblock(b: Bench) -> None:
    """m3: a channel change while a block is armed. The controller must refuse
    it; underneath, what does the DLL do with it? A sine, read as RMS, tells
    the two ranges apart whatever the AWG's DC output does."""
    hold = 500 if b.quick else 1000              # the block completes on auto
    out_of_reach = 4.9                           # past 0.8 V on +/-5 V and on +/-1 V
    b.channels(1, "R_5V")
    b.awg("SINE", vpp=b.vpp(1.6))
    rms_in = b.rms_a()
    rms_tol = 0.1 * rms_in                       # scales with the signal

    # The controller's contract.
    b.trigger(True, out_of_reach, "RISING", auto_ms=hold)
    res = {}
    th = threading.Thread(target=lambda: res.update(r=b.ctrl.capture_block(
        samples=2000, rate=1e6, pre_trigger=1000, timeout=5.0, max_points=2000)),
        name="acceptance-capture", daemon=True)
    b.threads.append(th)
    th.start()
    time.sleep(hold / 4000.0)
    r = b.ctrl.set_channel("A", True, "R_1V", "DC", 0.0)
    th.join(PROBE_JOIN_S)
    if th.is_alive():
        # The controller refuses everything until it returns; say so plainly.
        raise RuntimeError("the controller's block capture has not returned in "
                           f"{PROBE_JOIN_S:g} s")
    refused = not r.get("ok") and "block capture" in str(r.get("error", ""))
    cap = (res.get("r") or {}).get("capture") or {}
    rms = float(np.std(cap["volts"]["A"])) if cap.get("volts") else None
    b.row("midblock", "controller: set-channel during a block capture",
          ("refused" if refused else f"ACCEPTED ({r.get('error') or 'ok'})")
          + f"; the capture read {_num(rms, '{:.4f}')} V rms",
          "refused; capture unaffected",
          b.judged(refused and rms is not None and abs(rms - rms_in) <= rms_tol),
          set_channel=r, capture_rms_volts=rms, input_rms_volts=rms_in)

    # What each range digitises the input as, to tell them apart below.
    counts = {}
    b.trigger(enabled=False)
    for rng in (Range.R_5V, Range.R_1V):
        b.ok(b.ctrl.set_channel("A", True, rng.name, "DC", 0.0), "set_channel A")
        b.settle()
        counts[rng] = float(b.raw(2000, 1e6).counts["A"].std())
    b.ok(b.ctrl.set_channel("A", True, "R_5V", "DC", 0.0), "set_channel A")
    b.settle()

    # The DLL, asked underneath the controller.
    b.trigger(True, out_of_reach, "RISING", auto_ms=hold)
    out = {}

    def run():
        try:
            out["cap"] = b.raw(2000, 1e6, pre=1000, timeout=5.0)
        except Exception as exc:                  # what the probe is for
            out["error"] = exc

    said = {}

    def ask():
        t0 = perf_counter()
        try:
            b.ctrl.scope.set_channel(Channel.A, True, coupling=Coupling.DC,
                                     voltage_range=Range.R_1V, analogue_offset=0.0)
            said["answer"] = "accepted"
        except PicoError as exc:
            said["answer"] = f"refused ({exc.name})"
        except Exception as exc:
            said["error"] = exc
        said["ms"] = (perf_counter() - t0) * 1e3

    th = threading.Thread(target=run, name="acceptance-probe", daemon=True)
    b.threads.append(th)
    th.start()
    time.sleep(hold / 4000.0)
    # Asked from a thread too: if the DLL hangs in the call, the run still
    # ends, cleanup sees the thread and leaves the driver alone, and the
    # report is written.
    asker = threading.Thread(target=ask, name="acceptance-setchannel", daemon=True)
    b.threads.append(asker)
    asker.start()
    asker.join(hold / 1000.0 + 5.0)
    if asker.is_alive():
        raise RuntimeError("the DLL's SetChannel during an armed block has not "
                           f"returned in {hold / 1000.0 + 5.0:g} s")
    if "error" in said:
        raise said["error"]
    answer, dt = said["answer"], said["ms"]
    th.join(PROBE_JOIN_S)
    cap = out.get("cap")
    halves = None
    if cap is not None:
        c = cap.counts["A"].astype(np.float64)
        halves = [float(c[:1000].std()), float(c[1000:].std())]

        def nearer(x):
            old, new = counts[Range.R_5V], counts[Range.R_1V]
            return "+/-5 V (old)" if abs(x - old) <= abs(x - new) else "+/-1 V (new)"
        block = (f"block digitised on {nearer(halves[0])} / {nearer(halves[1])} "
                 f"(pre / post), converted as +/-{cap.ranges.get('A'):g} V")
    else:
        err = out.get("error")
        block = (f"block failed: {type(err).__name__}: {err}" if err
                 else "block never returned")
    b.row("midblock", "the DLL: SetChannel(A, +/-1 V) while a block is armed",
          f"{answer} in {dt:.1f} ms; {block}", "(informational: how m3 bites)", INFO,
          answer=answer, call_ms=dt, half_rms_counts=halves,
          rms_counts_by_range={rng.name: v for rng, v in counts.items()})
    if th.is_alive():
        # Wedged in the driver after the SetChannel: send it nothing more.
        # The row above keeps the answer; cleanup leaves the unit alone.
        raise RuntimeError("the probe's block capture has not returned in "
                           f"{PROBE_JOIN_S:g} s")

    # Put it back, and check the unit still captures.
    b.ok(b.ctrl.set_channel("A", True, "R_5V", "DC", 0.0), "set_channel A")
    b.settle()
    after = b.rms_a()
    b.row("midblock", "a clean capture after the probe", f"reads {after:.4f} V rms",
          f"{rms_in:.4f} V rms", b.judged(abs(after - rms_in) <= rms_tol),
          rms_volts=after)


RUNNERS = {"timebase": t_timebase, "offset": t_offset, "gating": t_gating,
           "level": t_level, "index": t_index, "modes": t_modes,
           "overflow": t_overflow, "rate": t_rate, "getvalues": t_getvalues,
           "midblock": t_midblock}


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="rig_acceptance",
        description="Loopback acceptance tests for the PicoScope 4824A "
                    "(its AWG cabled into channel A).")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--sim", action="store_true",
                       help="run against the simulator (the default)")
    where.add_argument("--real", action="store_true",
                       help="run against the real 4824A; asks you to type YES")
    p.add_argument("--serial", default=None,
                   help="the unit to open (default: the first)")
    p.add_argument("--only", default=None, help=f"comma list from: {', '.join(TESTS)}")
    p.add_argument("--skip", default=None, help="comma list of tests to leave out")
    p.add_argument("--awg-max-vpp", type=float, default=2.0,
                   help=f"most the generator may output, Vpp (<= {AWG_CEILING_VPP:g})")
    p.add_argument("--big", action="store_true",
                   help="add a 2^24 x 8 channel GetValues case (~1 GB of RAM)")
    p.add_argument("--quick", action="store_true",
                   help="shorter windows and fewer repeats")
    p.add_argument("--report", default=None, help="where to write the JSON report")
    args = p.parse_args(argv)
    if not 0.0 < args.awg_max_vpp <= AWG_CEILING_VPP:
        p.error(f"--awg-max-vpp must be in (0, {AWG_CEILING_VPP:g}]")

    def names(text):
        out = [t.strip() for t in (text or "").split(",") if t.strip()]
        for t in out:
            if t not in TESTS:
                p.error(f"unknown test {t!r}; expected some of {', '.join(TESTS)}")
        return out

    only, skip = names(args.only), names(args.skip)
    args.tests = [t for t in TESTS if (not only or t in only) and t not in skip]
    return args


def confirm_real(max_vpp: float) -> bool:
    print(CONFIRM_BANNER.format(vpp=max_vpp))
    try:
        answer = input("Type YES to open the scope and drive its generator: ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    return answer.strip() == "YES"


def print_table(rows: list[dict]) -> None:
    widths = {"test": 9, "case": 30, "measured": 46, "expected": 22, "verdict": 7}
    head = "  ".join(k.upper().ljust(w) for k, w in widths.items())
    print("\n" + head + "\n" + "-" * len(head))
    for r in rows:
        cells = {k: textwrap.wrap(str(r[k]), w) or [""] for k, w in widths.items()}
        for i in range(max(len(c) for c in cells.values())):
            print("  ".join((cells[k][i] if i < len(cells[k]) else "").ljust(w)
                            for k, w in widths.items()).rstrip())
        if r["note"] and r["verdict"] in (FAIL, ERROR):
            for line in textwrap.wrap("-> " + r["note"], 110):
                print("    " + line)


def _jsonable(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.bool_):
        return bool(x)
    return repr(x)


def _cleanup(ctrl: ScopeController, bench) -> dict:
    """Generator off and the controller down, whatever state the run left.

    Not on top of a probe thread still inside the driver: the device object
    is not thread-safe, shutdown() cannot see a raw probe, and CloseUnit under
    a live driver call can strand the handle until the unit is re-plugged.
    Then the unit is left alone and the run fails. out["ok"] says whether
    the generator is off and the scope closed."""
    out = {}
    stuck = []
    for th in (bench.threads if bench else []):
        th.join(PROBE_JOIN_S)
        if th.is_alive():
            stuck.append(th.name)
    if stuck:
        out.update(ok=False, stuck_threads=stuck)
        print(f"\n!! {', '.join(stuck)} is still inside the driver, so the "
              "generator was NOT switched off and the scope NOT closed under it."
              "\n!! Unplug the AWG cable, and re-plug the scope's USB once "
              "this process has exited.", flush=True)
        return out
    try:
        if ctrl.sweep.active:
            out["stop_sweep"] = ctrl.stop_sweep()
    except Exception as exc:
        out["stop_sweep"] = {"ok": False, "error": repr(exc)}
    if ctrl.scope.is_open:
        try:
            out["siggen_off"] = ctrl.siggen_off()
        except Exception as exc:
            out["siggen_off"] = {"ok": False, "error": repr(exc)}
        if not out["siggen_off"].get("ok"):
            print("\n!! THE GENERATOR COULD NOT BE SWITCHED OFF: "
                  f"{out['siggen_off'].get('error')}\n!! Unplug the AWG cable.",
                  flush=True)
    try:
        ctrl.shutdown()
        out["shutdown"] = {"ok": True, "closed": not ctrl.scope.is_open}
    except Exception as exc:
        out["shutdown"] = {"ok": False, "closed": not ctrl.scope.is_open,
                           "error": repr(exc)}
    if not out["shutdown"]["closed"]:
        # shutdown() declines to close under a thread still in the driver.
        print("\n!! The scope was left open: an acquisition thread is still "
              "inside the driver. Re-plug its USB before using it again.",
              flush=True)
    out["ok"] = bool(out.get("siggen_off", {"ok": True}).get("ok")
                     and out["shutdown"]["closed"])
    return out


def _run(b: Bench, tests: list) -> None:
    looped = True
    if NEEDS_SIGNAL & set(tests):
        try:
            looped = t_preflight(b)
        except Exception as exc:
            b.row("preflight", "AWG into A", type(exc).__name__, "", ERROR, str(exc))
            looped = False
    for name in tests:
        if name in NEEDS_SIGNAL and not looped:
            b.row(name, "-", "skipped", "", SKIP, "preflight failed")
            continue
        try:
            RUNNERS[name](b)
        except Exception as exc:                   # the next test still runs
            b.row(name, "-", f"{type(exc).__name__}: {exc}", "", ERROR, str(exc))
        finally:
            try:
                if b.ctrl.sweep.active:
                    b.ctrl.stop_sweep()
            except Exception:
                pass


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    args = parse_args(argv)
    real = bool(args.real)
    mode = "real" if real else "sim"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.abspath(args.report or os.path.join(
        default_recordings_dir(), "acceptance", f"rig_acceptance_{mode}_{stamp}.json"))

    if real and not confirm_real(args.awg_max_vpp):
        print("Not confirmed: nothing was opened.")
        return 2

    report = {"tool": "rig_acceptance", "mode": mode,
              "started": datetime.now().isoformat(timespec="seconds"),
              "settings": {"tests": args.tests, "awg_max_vpp": args.awg_max_vpp,
                           "quick": args.quick, "big": args.big,
                           "serial": args.serial},
              "cabling": "the 4824A's AWG output into channel A",
              "rows": [], "aborted": None}
    t_start = perf_counter()
    try:
        ctrl = ScopeController(simulate=not real)
    except Exception as exc:                       # no PicoSDK on this machine
        print(f"cannot load the driver: {exc}")
        return 3
    bench = None
    code = 0
    try:
        opened = ctrl.open(args.serial)
        if not opened.get("ok"):
            print(f"cannot open the scope: {opened.get('error')} -- is the "
                  "xsphere-daq panel or PicoScope 7 holding it?")
            report["aborted"] = f"open failed: {opened.get('error')}"
            code = 3
        else:
            report["identity"] = opened.get("info")
            print(f"{mode}: {(opened.get('info') or {}).get('batch_and_serial')}; "
                  f"tests: {', '.join(args.tests)}\n", flush=True)
            bench = Bench(ctrl, args)
            _run(bench, args.tests)
    except KeyboardInterrupt:
        report["aborted"] = "interrupted (Ctrl+C)"
        print("\ninterrupted: cleaning up (Ctrl+C is ignored until the "
              "generator is off and the scope closed; Ctrl+Break ends it at "
              "once)", flush=True)
    finally:
        # Operators press Ctrl+C twice. A second one must not cut short the
        # generator-off, the close or the report. Ctrl+Break still kills it.
        try:
            held = signal.signal(signal.SIGINT, signal.SIG_IGN)
        except ValueError:                           # not on the main thread
            held = None
        try:
            report["cleanup"] = _cleanup(ctrl, bench)
            rows = bench.rows if bench else []
            report["rows"] = rows
            counts = {v: sum(r["verdict"] == v for r in rows)
                      for v in (PASS, FAIL, ERROR, INFO, SKIP)}
            report["summary"] = counts
            report["finished"] = datetime.now().isoformat(timespec="seconds")
            report["duration_s"] = round(perf_counter() - t_start, 2)
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, default=_jsonable)
            if rows:
                print_table(rows)
            print("\n" + "  ".join(f"{k} {v}" for k, v in counts.items())
                  + f"   ({report['duration_s']} s)\nreport: {report_path}")
            # A generator left on or a scope left open is a failed run too.
            if code == 0 and (counts[FAIL] or counts[ERROR] or report["aborted"]
                              or not report["cleanup"].get("ok")):
                code = 1
        finally:
            if held is not None:
                signal.signal(signal.SIGINT, held)
    return code


if __name__ == "__main__":
    sys.exit(main())
