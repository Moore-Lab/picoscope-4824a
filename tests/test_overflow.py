"""Over range, end to end (M3).

A channel driven past its range is clipped at the rails, and the driver says
so: GetValues (and the streaming callback) set one bit per channel. These pin
that the flag gets from there to everything that shows or keeps the data —
the sweep payload and its measurements, saved sweeps, the DAQ preview, the
run's tally, the DAQ file and stream recordings — without changing the
usphere layout. The DAQ file needs it most: its counts are rescaled to rails
shared by every channel, so a clipped channel cannot be told from the counts
afterwards.

The first group runs the hardware code path, PicoScope4824A over a stand-in
for the DLL; the rest run the simulator through the controller, as the panel
does. No scope needed.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a import ps4000a as ps, usphere_h5            # noqa: E402
from picoscope_4824a import recorder as recorder_mod             # noqa: E402
from picoscope_4824a.controller import ScopeController          # noqa: E402
from picoscope_4824a.daq import DaqSession                      # noqa: E402
from picoscope_4824a.ps4000a import Channel, Range               # noqa: E402
from picoscope_4824a.recorder import (StreamRecorder, _RawWriter,  # noqa: E402
                                      _note_overflow)
from picoscope_4824a.scope import PicoScope4824A                 # noqa: E402
from picoscope_4824a.sim import SimScope                         # noqa: E402
from picoscope_4824a.streaming import StreamChunk, StreamConfig  # noqa: E402
from picoscope_4824a.sweep import SweepSession                   # noqa: E402

from test_capture_block import FakeDriver                       # noqa: E402

h5py = pytest.importorskip("h5py")
pytest.importorskip("scipy.signal")

#: The usphere schema's pos_data attributes: exactly these, before and after.
USPHERE_ATTRS = {"schema_version", "Fsamp", "Time", "voltage_min", "voltage_max"}


def wait_for(predicate, timeout=20.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if predicate():
            return True
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


def assert_plain_csv(path, header):
    """A CSV reads the same whether or not anything clipped: one '# …' line of
    how it was taken, the header row, then numbers only, so pandas with
    comment='#' gives float columns. Returns the '# …' line."""
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    assert lines[0].startswith("# ") and "#" not in "".join(lines[1:])
    assert lines[1] == header
    for line in lines[2:]:
        [float(x) for x in line.split(",")]
    pd = pytest.importorskip("pandas")
    df = pd.read_csv(path, comment="#")
    assert list(df.columns) == header.split(",")
    assert all(dt.kind == "f" for dt in df.dtypes), df.dtypes
    assert len(df) == len(lines) - 2
    return lines[0]


# --------------------------------------------------------------------------
# the hardware code path
# --------------------------------------------------------------------------

class ClippingDriver(FakeDriver):
    """The DLL's answer with channel A driven past its range: A's samples sit
    at the rails (a clipped square) and GetValues sets bit 0 of its overflow
    word. B reads a steady 1000 counts and its bit stays clear."""

    def __init__(self, ready_after):
        super().__init__(ready_after)
        self.latest = {}                  # channel -> the buffer in use now

    def ps4000aSetDataBuffer(self, handle, channel, ptr, n, seg, mode):
        self.latest[channel.value] = np.ctypeslib.as_array(ptr, shape=(n.value,))
        return super().ps4000aSetDataBuffer(handle, channel, ptr, n, seg, mode)

    def ps4000aGetValues(self, handle, start, got, ratio, mode, seg, overflow):
        for ch, buf in self.latest.items():
            if ch == int(Channel.A):
                buf[:] = np.where(np.arange(buf.size) // 50 % 2, ps.MAX_ADC, -ps.MAX_ADC)
            else:
                buf[:] = 1000
        overflow._obj.value = 1 << int(Channel.A)
        return self._note("GetValues")


@pytest.fixture
def rig(monkeypatch):
    """A PicoScope4824A on the stand-in: A on ±1 V (clipping), B on ±5 V."""
    driver = ClippingDriver(ready_after=0.01)
    monkeypatch.setattr(ps, "load_library", lambda *a, **k: driver)
    scope = PicoScope4824A()
    scope._open = True                    # as if ps4000aOpenUnit had succeeded
    scope.set_channel(Channel.A, True, voltage_range=Range.R_1V)
    scope.set_channel(Channel.B, True, voltage_range=Range.R_5V)
    scope.set_simple_trigger(False)
    return scope


def test_the_drivers_bit_reaches_the_sweep_and_its_measurements(rig):
    cap = rig.capture_block(n_samples=1000, sample_rate_hz=1e6, timeout_s=5.0)
    assert cap.overflow == {"A": True, "B": False}

    sweeps = SweepSession(rig)
    sweeps.start(mode="none", time_per_div=1e-4, samples=1000)
    try:
        wait_for(lambda: sweeps.latest() is not None, timeout=5.0)
    finally:
        sweeps.stop()
    sw = sweeps.payload()["sweep"]
    assert sw["overflow"] == {"A": True, "B": False}
    m = sw["measurements"]
    assert m["A"]["overflow"] is True and m["B"]["overflow"] is False
    # What the clipped channel's numbers are: what was left of the signal.
    assert m["A"]["vpp"] == pytest.approx(2.0, rel=1e-3)
    json.dumps(sw)                          # every flag a plain bool


def test_a_saved_capture_records_which_channels_clipped(rig, tmp_path):
    cap = rig.capture_block(n_samples=1000, sample_rate_hz=1e6, timeout_s=5.0)
    ctrl = ScopeController(simulate=True, recordings_dir=str(tmp_path))
    path = ctrl._save_capture(cap, str(tmp_path / "clip.h5"))
    with h5py.File(path, "r") as f:
        assert bool(f["A"].attrs["overflow"]) is True
        assert bool(f["B"].attrs["overflow"]) is False
        assert f["A"].attrs["range_volts"] == pytest.approx(1.0)

    # A CSV carries it in the '# …' line every CSV starts with, so the
    # files that clipped read the same as those that did not.
    path = ctrl._save_capture(cap, str(tmp_path / "clip.csv"))
    info = assert_plain_csv(path, "time_s,A_volts,B_volts")
    assert "A_overflow=true" in info.split() and "B_overflow=false" in info.split()
    assert np.loadtxt(path, delimiter=",", skiprows=2).shape == (1000, 3)


def test_a_daq_file_records_it_and_keeps_the_usphere_layout(rig, tmp_path):
    daq = DaqSession(rig, str(tmp_path))
    daq.start(n_bits=10, sample_rate=1e6, n_files=1, basename="clip")
    wait_for(lambda: not daq.active, timeout=10.0)
    st = daq.state()
    assert st["error"] is None, st["error"]
    assert st["overflow_files"] == {"A": 1, "B": 0}
    assert st["files"][-1]["overflow"] == {"A": True, "B": False}

    path = os.path.join(st["directory"], "clip_0.h5")
    module = usphere_h5.read_module(path, usphere_h5.PICOSCOPE_MODULE)
    assert module["channel_labels"] == ["A", "B"]
    assert module["channel_overflow"] == [True, False]
    with h5py.File(path, "r") as f:
        ds = f[usphere_h5.DATASET_PATH]
        assert ds.shape == (32, 1024) and ds.dtype == np.int16
        assert set(ds.attrs.keys()) == USPHERE_ATTRS, "usphere attributes unchanged"
        assert set(f[usphere_h5.GROUP_PATH].keys()) == {"pos_data", "PicoScope"}
        # Why the attribute is needed: on ±5 V rails, A's full scale is 6554.
        assert int(np.abs(ds[0, :]).max()) == 6554

    pv = daq.payload()["preview"]
    assert pv["overflow"] == {"A": True, "B": False}
    assert pv["ranges"] == {"A": 1.0, "B": 5.0}, "the ranges it was taken on"
    assert pv["measurements"]["A"]["overflow"] is True
    assert pv["measurements"]["B"]["overflow"] is False


# --------------------------------------------------------------------------
# the simulator, through the controller
# --------------------------------------------------------------------------

@pytest.fixture
def ctrl(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    assert c.set_channel("A", True, range="R_1V")["ok"]
    assert c.set_channel("B", True, range="R_5V")["ok"]
    yield c
    c.shutdown()


def overdrive(ctrl, vpp=4.0):
    """The generator into A, which carries it in the simulator: 4 Vpp is ±2 V
    on A's ±1 V. B keeps its own tone, well inside ±5 V."""
    assert ctrl.set_siggen(wave="SINE", frequency=1000.0, amplitude=vpp)["ok"]


def one_sweep(ctrl):
    assert ctrl.start_sweep(mode="none", time_per_div=1e-3)["ok"]
    try:
        wait_for(lambda: ctrl.sweep.latest() is not None, timeout=5.0)
    finally:
        assert ctrl.stop_sweep()["ok"]
    return ctrl.sweep_trace()["sweep"]


def test_sweep_save_marks_the_clipped_channel(ctrl):
    overdrive(ctrl)
    sw = one_sweep(ctrl)
    assert sw["overflow"] == {"A": True, "B": False}
    assert sw["measurements"]["A"]["overflow"] is True
    assert sw["measurements"]["A"]["vpp"] == pytest.approx(2.0, rel=0.01)

    saved = ctrl.save_sweep(name="clip")
    assert saved["ok"] and saved["overflow"] == {"A": True, "B": False}
    with h5py.File(saved["saved"], "r") as f:
        assert bool(f["A"].attrs["overflow"]) is True
        assert bool(f["B"].attrs["overflow"]) is False

    # CSV: the reply says so, and so does the file's '# …' line.
    saved = ctrl.save_sweep(name="clip", format="csv")
    assert saved["ok"] and saved["overflow"] == {"A": True, "B": False}
    info = assert_plain_csv(saved["saved"], "time_from_reference_s,A_volts,B_volts")
    assert "A_overflow=true" in info.split() and "B_overflow=false" in info.split()


def test_an_unclipped_sweep_is_not_marked(ctrl):
    overdrive(ctrl, vpp=1.0)                 # ±0.5 V on ±1 V
    sw = one_sweep(ctrl)
    assert sw["overflow"] == {"A": False, "B": False}
    assert sw["measurements"]["A"]["overflow"] is False
    saved = ctrl.save_sweep(name="fine", format="csv")
    info = assert_plain_csv(saved["saved"], "time_from_reference_s,A_volts,B_volts")
    assert "A_overflow=false" in info.split() and "B_overflow=false" in info.split()


def test_a_run_counts_the_files_each_channel_clipped_in(ctrl):
    overdrive(ctrl)
    assert ctrl.start_daq(bits=12, rate=50_000.0, files=2, name="clip")["ok"]
    wait_for(lambda: not ctrl.daq.active)
    st = ctrl.daq_status()["daq"]
    assert st["files_written"] == 2
    assert st["overflow_files"] == {"A": 2, "B": 0}
    pv = ctrl.daq_preview()["preview"]
    assert pv["overflow"] == {"A": True, "B": False}

    # The Files browser lists the record, through JSON.
    listing = ctrl.list_files(dir=os.path.basename(st["directory"]))
    assert listing["ok"]
    for f in listing["files"]:
        assert f["picoscope"]["channel_overflow"] == [True, False]
    json.dumps(listing)

    # A new run starts its own tally.
    overdrive(ctrl, vpp=1.0)
    assert ctrl.start_daq(bits=12, rate=50_000.0, files=1, name="fine")["ok"]
    wait_for(lambda: not ctrl.daq.active)
    st = ctrl.daq_status()["daq"]
    assert st["overflow_files"] == {"A": 0, "B": 0}
    module = usphere_h5.read_module(os.path.join(st["directory"], "fine_0.h5"),
                                    usphere_h5.PICOSCOPE_MODULE)
    assert module["channel_overflow"] == [False, False]


def test_a_shown_acquisition_names_the_range_it_was_taken_on(ctrl):
    """The page keeps drawing the last acquisition until the next run's first
    file lands, beside that run's state: the acquisition must bring its own
    ranges, or the page names the new run's range for the old data."""
    overdrive(ctrl)
    assert ctrl.start_daq(bits=12, rate=50_000.0, files=1, name="clip")["ok"]
    wait_for(lambda: not ctrl.daq.active)
    shown = ctrl.daq_preview()["preview"]            # what the page holds on to
    assert ctrl.set_channel("A", True, range="R_5V")["ok"]
    # Normal trigger at 4.9 V on a ±2 V signal: the new run waits for ever.
    assert ctrl.start_daq(bits=12, rate=50_000.0, files=1, name="wait",
                          trigger="normal", source="A", level=4.9)["ok"]
    try:
        out = ctrl.daq_preview(since=shown["id"])
        assert out["state"]["phase"] == "waiting" and out["preview"] is None
        assert out["state"]["plan"]["ranges"]["A"] == pytest.approx(5.0)
        assert shown["overflow"]["A"] is True
        assert shown["ranges"]["A"] == pytest.approx(1.0)
    finally:
        assert ctrl.stop_daq()["ok"]


def test_the_recorder_reads_every_channels_bit():
    """Bit n is channel n: H is bit 7, and a bit for a channel not recorded
    (C here) counts for nothing."""
    counts = {"A": 0, "B": 0, "H": 0}
    word = (1 << int(Channel.A)) | (1 << int(Channel.C)) | (1 << int(Channel.H))
    assert _note_overflow(counts, word) == ["A", "H"]
    assert _note_overflow(counts, word) == []          # first time only
    assert counts == {"A": 2, "B": 0, "H": 2}


@pytest.mark.parametrize("fmt", ["hdf5", "raw"])
def test_a_recording_that_ends_itself_is_closed_with_its_counts(ctrl, fmt):
    """A run with a duration stops itself. Nothing calls stop() then (the
    controller only stops a recorder that is still recording), so the writer
    thread must close the file: its counts and length go in only then."""
    overdrive(ctrl)
    assert ctrl.start_stream(rate=100_000.0)["ok"]
    try:
        assert ctrl.start_recording(name="auto", format=fmt, duration=0.5)["ok"]
        wait_for(lambda: not ctrl.recording_status()["recorder"]["recording"],
                 timeout=10.0)
        stats = ctrl.recording_status()["recorder"]
    finally:
        ctrl.stop_stream()
    assert stats["stopped_reason"] == "duration reached"
    counts = stats["overflow_chunks"]
    assert counts["A"] > 0 and counts["B"] == 0
    if fmt == "hdf5":
        with h5py.File(stats["path"], "r") as f:
            assert int(f["meta"].attrs["samples_per_channel"]) == stats["samples_per_channel"]
            assert int(f["A"].attrs["overflow_chunks"]) == counts["A"]
            assert bool(f["A"].attrs["overflow"]) is True
    else:
        with open(os.path.splitext(stats["path"])[0] + ".json", encoding="utf-8") as fh:
            meta = json.load(fh)
        assert meta["samples_per_channel"] == stats["samples_per_channel"]
        assert meta["overflow_chunks"] == counts
        assert meta["overflow"] == {"A": True, "B": False}
        n = np.fromfile(stats["path"], dtype="<i2").size
        assert n == 2 * stats["samples_per_channel"], "every sample flushed"


def test_a_raw_sidecar_never_says_zero_before_it_knows(ctrl):
    """Written at the start, the sidecar is all a killed recording leaves. It
    must not claim no clipping: the flag turns true with the first flagged
    batch, and the counts are absent until close() writes them."""
    overdrive(ctrl)
    assert ctrl.start_stream(rate=100_000.0)["ok"]
    try:
        assert ctrl.start_recording(name="live", format="raw")["ok"]
        side = os.path.splitext(ctrl.recording_status()["recorder"]["path"])[0] + ".json"

        def sidecar():
            try:
                with open(side, encoding="utf-8") as fh:
                    return json.load(fh)
            except (OSError, ValueError):     # caught mid-rewrite
                return {}
        wait_for(lambda: sidecar().get("overflow", {}).get("A") is True, timeout=10.0)
        live = sidecar()
        assert live["overflow"] == {"A": True, "B": False}
        assert "overflow_chunks" not in live, "unknown until close, not zero"
        stats = ctrl.stop_recording()["recording"]
    finally:
        ctrl.stop_stream()
    assert sidecar()["overflow_chunks"] == stats["overflow_chunks"]


@pytest.mark.parametrize("fmt", ["hdf5", "raw"])
def test_a_stream_recording_counts_clipped_batches(ctrl, fmt):
    overdrive(ctrl)
    assert ctrl.start_stream(rate=100_000.0)["ok"]
    try:
        assert ctrl.start_recording(name="clip", format=fmt)["ok"]
        wait_for(lambda: ctrl.recording_status()["recorder"]["chunks_written"] >= 5,
                 timeout=10.0)
        stats = ctrl.stop_recording()["recording"]
    finally:
        ctrl.stop_stream()
    counts = stats["overflow_chunks"]
    assert counts["A"] > 0 and counts["B"] == 0
    if fmt == "hdf5":
        with h5py.File(stats["path"], "r") as f:
            assert bool(f["A"].attrs["overflow"]) is True
            assert bool(f["B"].attrs["overflow"]) is False
            assert int(f["A"].attrs["overflow_chunks"]) == counts["A"]
    else:
        with open(os.path.splitext(stats["path"])[0] + ".json", encoding="utf-8") as fh:
            assert json.load(fh)["overflow_chunks"] == counts


# --------------------------------------------------------------------------
# A recorder fed by hand, no stream: what one run leaves to the next, and
# what a crash leaves on disk.

def bare_recorder(tmp_path):
    session = SimpleNamespace(channels=[Channel.A], config=StreamConfig(),
                              actual_interval_ns=1000.0)
    return StreamRecorder(SimScope(), session, directory=str(tmp_path), fmt="raw")


def a_batch(overflow=0):
    return StreamChunk(data={"A": np.zeros(100, np.int16)}, n_samples=100,
                       overflow=overflow)


def test_a_writer_left_behind_by_stop_keeps_out_of_the_next_run(tmp_path, monkeypatch):
    """stop() waits only so long for a hung writer, then a new run may start.
    When the old thread wakes, its failure on the closed file is its own run's:
    it must not land in the new run's stats, nor may it take the new run's
    batches."""
    hold = {"first": threading.Event(), "second": threading.Event()}
    held = {"first": threading.Event(), "second": threading.Event()}
    real = _RawWriter.append

    def append(self, chunk):
        run = os.path.basename(self.path).split("_")[0]
        if not held[run].is_set():                 # each run's first batch hangs
            held[run].set()
            assert hold[run].wait(10)
        return real(self, chunk)
    monkeypatch.setattr(_RawWriter, "append", append)

    rec = bare_recorder(tmp_path)
    rec.start(name="first")
    rec.submit(a_batch(), 0, 0.0)
    assert held["first"].wait(5)
    left_behind = rec._thread
    rec.stop(timeout_s=0.05)                       # gives up on the hung writer

    rec.start(name="second")
    rec.submit(a_batch(), 0, 0.0)                  # its writer takes this and hangs
    assert held["second"].wait(5)
    rec.submit(a_batch(), 1, 0.0)                  # while this one waits its turn
    hold["first"].set()                            # the old writer wakes, on a closed file
    left_behind.join(5)
    assert not left_behind.is_alive()
    hold["second"].set()
    end = time.perf_counter() + 2.0
    while rec.stats.chunks_written < 2 and time.perf_counter() < end:
        time.sleep(0.01)
    stats = rec.stop()
    assert stats["last_error"] is None
    assert stats["stopped_reason"] == "stopped"
    assert stats["chunks_written"] == 2 and stats["chunks_dropped"] == 0


def test_a_raw_sidecar_is_never_left_half_written(tmp_path, monkeypatch):
    """The sidecar is rewritten when a channel first clips. Dying inside that
    rewrite must leave the last whole one, not a truncated file: it holds what
    the .bin's counts need to become volts."""
    w = _RawWriter(str(tmp_path / "r.bin"), ["A"],
                   {"range_volts": {"A": 1.0}, "max_adc": ps.MAX_ADC})
    w.open()
    side = tmp_path / "r.json"
    before = json.loads(side.read_text(encoding="utf-8"))

    def dies_halfway(obj, fh, **kw):
        fh.write('{"range_volts": ')
        raise OSError("killed mid-write")
    monkeypatch.setattr(recorder_mod, "json", SimpleNamespace(dump=dies_halfway))
    w.append(a_batch(overflow=1 << int(Channel.A)))     # A clips: a rewrite
    assert json.loads(side.read_text(encoding="utf-8")) == before

    monkeypatch.undo()
    with open(side, encoding="utf-8"):            # a reader has it open, as close() runs
        w.close(100)
    meta = json.loads(side.read_text(encoding="utf-8"))
    assert meta["overflow"] == {"A": True} and meta["overflow_chunks"] == {"A": 1}
    assert meta["samples_per_channel"] == 100
    assert not (tmp_path / "r.json.tmp").exists()
