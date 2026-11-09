"""How big a plotting read's answer is (m32, and the caps B2 left open).

sweep-trace is polled about eight times a second while the scope runs, over a
link the cameras share. As float JSON, 8 channels at 1500 px came to ~250 kB a
reply. The page now asks for encoding=int16: each envelope as base64 int16
codes with a per-channel zero and scale. These pin that it is small, that it
decodes to within half an ADC count of the volts the float form sends, and
that a client which does not ask (the CLI, scripts, an old page) gets exactly
the float document it always did.

file-waveform, file-spectrum and stream-traces get the cap sweep-trace got:
one request can no longer ask for every point of a long file or window.

Against the simulator; no scope needed.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a import registry, spectra, sweep as sweep_mod  # noqa: E402
from picoscope_4824a.controller import ScopeController             # noqa: E402
from picoscope_4824a.ps4000a import Channel                        # noqa: E402
from picoscope_4824a.sim import SimScope                           # noqa: E402
from picoscope_4824a.streaming import RollingTrace                 # noqa: E402
from picoscope_4824a.sweep import (Sweep, SweepConfig, SweepPlan,  # noqa: E402
                                   envelope)

COUNTS = 32767


def wait_for(predicate, timeout=5.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if predicate():
            return True
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


def decode(trace, key):
    """What the page does: zero + code × scale, in doubles."""
    q = np.frombuffer(base64.b64decode(trace[key]), dtype="<i2")
    return trace["zero"] + q.astype(np.float64) * trace["scale"]


def sim_sweep(n_channels=8, n_samples=65536):
    scope = SimScope()
    scope.open()
    for ch in list(Channel)[:n_channels]:
        scope.set_channel(ch, True)
    scope.set_simple_trigger(enabled=False)
    tb, interval = scope.find_timebase(1e7, n_samples)
    cap = scope.capture_block(n_samples=n_samples, timebase=tb,
                              pre_trigger_samples=n_samples // 2, timeout_s=None)
    plan = SweepPlan(tb, interval, n_samples, n_samples // 2, tuple(cap.volts),
                     (n_samples - 1) * interval * 1e-9)
    return Sweep(1, cap, SweepConfig(), plan, dict(cap.ranges), time.time())


def body(doc) -> int:
    # As the server sends it: Starlette's JSONResponse, compact separators.
    return len(json.dumps(doc, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8"))


# --------------------------------------------------------------------------
# the int16 encoding
# --------------------------------------------------------------------------

def test_trace_payload_size():
    """m32: 8 ch × 65536 at the page's 1500 px was ~250 kB of float JSON."""
    sw = sim_sweep(8, 65536)
    packed = sw.to_dict(max_points=1500, encoding="int16")
    floats = sw.to_dict(max_points=1500)
    assert body({"ok": True, "sweep": packed}) < 80_000
    assert body({"ok": True, "sweep": floats}) > 200_000      # what it was
    assert packed["encoding"] == "int16" and packed["bins"] == 1500

    for label, v in sw.capture.volts.items():
        lo, hi = envelope(v, 1500)
        clo, chi = envelope(sw.capture.counts[label], 1500)
        tr = packed["traces"][label]
        count = sw.ranges[label] / COUNTS
        assert tr["scale"] == pytest.approx(count) and tr["zero"] == 0.0
        for key, ref, counts in (("min", lo, clo), ("max", hi, chi)):
            # The codes are the ADC counts themselves...
            codes = np.frombuffer(base64.b64decode(tr[key]), dtype="<i2")
            assert np.array_equal(codes, counts), (label, key)
            # ...so they decode to the volts, to float32's rounding of them,
            got = decode(tr, key)
            assert np.abs(got - ref).max() <= 0.01 * count, (label, key)
            # and to what the float form sends, to its 0.1 µV rounding.
            assert np.abs(got - np.array(floats["traces"][label][key])).max() < 1e-6


def test_volts_off_the_adc_grid_are_coded_over_their_own_extent():
    """Not counts × range/32767 − offset (a test's synthetic capture, or
    float32 rounding of a large offset): within half a step, and a step is
    never coarser than one count when the volts fit the range."""
    rng = np.random.default_rng(3)
    lo = rng.uniform(-4.0, 4.0, 1000)
    hi = lo + rng.uniform(0, 0.5, 1000)
    tr = sweep_mod._packed(lo, hi, (5.0, 0.0))
    assert tr["scale"] != pytest.approx(5.0 / COUNTS)
    for key, ref in (("min", lo), ("max", hi)):
        err = np.abs(decode(tr, key) - ref).max()
        assert err <= tr["scale"] / 2 * (1 + 1e-9)
        assert err <= 5.0 / COUNTS / 2
    # A large offset on the smallest range, in float32 as the drivers convert.
    counts = rng.integers(-32767, 32768, 2000).astype(np.int16)
    v = (counts.astype(np.float32) * np.float32(0.01 / COUNTS)) - np.float32(0.25)
    tr = sweep_mod._packed(v, v, (0.01, 0.25))
    assert np.abs(decode(tr, "min") - v).max() <= 0.01 / COUNTS / 2


def test_the_default_is_the_float_document_unchanged():
    """The CLI, scripts and an old page ask for nothing and must see no change."""
    sw = sim_sweep(2, 4096)
    default = sw.to_dict(max_points=800)
    assert "encoding" not in default
    assert default == sw.to_dict(max_points=800, encoding="float")
    for label, v in sw.capture.volts.items():
        lo, hi = envelope(v, 800)
        tr = default["traces"][label]
        assert set(tr) == {"min", "max"}
        assert tr["min"] == np.round(lo, 7).tolist()
        assert tr["max"] == np.round(hi, 7).tolist()
    # Everything but the traces is the same either way.
    packed = sw.to_dict(max_points=800, encoding="int16")
    assert {k: v for k, v in packed.items() if k not in ("traces", "encoding")} == \
        {k: v for k, v in default.items() if k != "traces"}


def test_a_small_signal_keeps_its_detail_and_a_flat_one_is_exact():
    """The step follows the trace's own extent, not the range's."""
    lo = np.linspace(-1e-4, 1e-4, 500)                 # ±100 µV on any range
    tr = sweep_mod._packed(lo, lo + 2e-6)
    assert tr["scale"] < 1e-8                          # 5 V / 32767 is 150 µV
    assert np.abs(decode(tr, "min") - lo).max() <= tr["scale"] / 2 * (1 + 1e-9)
    flat = np.full(300, 0.125)
    tr = sweep_mod._packed(flat, flat)
    assert np.array_equal(decode(tr, "min"), flat)
    assert np.array_equal(decode(tr, "max"), flat)


def test_a_trace_with_no_scale_goes_as_floats():
    """Nothing finite to scale by: the floats, which the page also reads."""
    bad = np.array([0.0, np.nan, 1.0])
    tr = sweep_mod._packed(bad, bad)
    assert isinstance(tr["min"], list) and "scale" not in tr
    assert sweep_mod._packed(np.zeros(0), np.zeros(0)) == {"min": [], "max": []}


@pytest.fixture
def ctrl(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path / "rec"),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


def test_sweep_trace_takes_the_encoding(ctrl):
    assert ctrl.start_sweep(mode="auto", level=0.0, time_per_div=1e-3)["ok"]
    wait_for(lambda: ctrl.sweep.latest() is not None)
    out = ctrl.sweep_trace(max_points=300, encoding="int16")
    assert out["ok"], out
    tr = out["sweep"]["traces"]["A"]
    assert out["sweep"]["encoding"] == "int16" and isinstance(tr["min"], str)
    assert decode(tr, "max").size == 300
    plain = ctrl.sweep_trace(max_points=300)
    assert isinstance(plain["sweep"]["traces"]["A"]["min"], list)
    # Refused even when there is no new sweep to encode.
    assert ctrl.stop_sweep()["ok"]
    bad = ctrl.sweep_trace(since=ctrl.sweep.latest().id, encoding="int8")
    assert not bad["ok"] and "encoding" in bad["error"]
    assert registry.TRACE_ENCODINGS == sweep_mod.TRACE_ENCODINGS


def test_sweep_trace_encoding_over_http(ctrl):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from picoscope_4824a import webapp

    assert ctrl.start_sweep(mode="auto", level=0.0, time_per_div=1e-3)["ok"]
    wait_for(lambda: ctrl.sweep.latest() is not None)
    with TestClient(webapp.create_app(ctrl, manage_lifecycle=False),
                    raise_server_exceptions=False) as cl:
        r = cl.get("/api/sweep-trace", params={"max_points": 400, "encoding": "int16"})
        assert r.status_code == 200
        sw = r.json()["sweep"]
        assert sw["encoding"] == "int16" and decode(sw["traces"]["A"], "min").size == 400
        r = cl.get("/api/sweep-trace", params={"max_points": 400})
        assert isinstance(r.json()["sweep"]["traces"]["A"]["min"], list)
        r = cl.get("/api/sweep-trace", params={"encoding": "base64"})
        assert r.status_code == 400 and "encoding" in r.json()["error"]


# --------------------------------------------------------------------------
# the caps on the other plotting reads
# --------------------------------------------------------------------------

def test_file_waveform_and_spectrum_are_capped(ctrl):
    from picoscope_4824a import usphere_h5
    n = 40_000
    os.makedirs(ctrl.recordings_dir, exist_ok=True)
    usphere_h5.write(os.path.join(ctrl.recordings_dir, "long.h5"),
                     {"ai0": np.sin(np.arange(n) * 0.01)}, n, 50_000.0)
    cap = spectra.MAX_PLOT_POINTS
    wave = ctrl.file_waveform(paths="long.h5", max_points=10 ** 9)
    assert wave["ok"], wave
    assert len(wave["series"][0]["min"]) == len(wave["series"][0]["max"]) == cap
    assert any(str(cap) in note for note in wave["notes"])
    # 2^15 per segment: 16384 frequencies above DC, more than the cap
    spec = ctrl.file_spectrum(paths="long.h5", nperseg_bits=15, max_points=10 ** 9)
    assert spec["ok"], spec
    assert 0 < len(spec["series"][0]["f"]) <= cap
    # Below the cap nothing changes.
    assert len(ctrl.file_waveform(paths="long.h5", max_points=1500)
               ["series"][0]["max"]) == 1500


def test_stream_traces_are_capped():
    trace = RollingTrace(window_s=10.0, bin_rate_hz=5000.0)        # 50,000 bins
    data = np.arange(trace.n_bins, dtype=np.float32)
    trace.add_bins(data, data + 1, data + 0.5)
    snap = trace.snapshot(max_points=10 ** 9)
    assert len(snap["min"]) == len(snap["max"]) == len(snap["mean"]) == \
        spectra.MAX_PLOT_POINTS
    # The envelope survives: the first bin's min and the last bin's max.
    assert snap["min"][0] == 0.0 and snap["max"][-1] == trace.n_bins
    # Zero used to be a ValueError from array_split.
    assert len(trace.snapshot(max_points=0)["min"]) == 1
