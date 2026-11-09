"""m4: the analogue offset is taken back out everywhere after SetChannel.

ps4000aSetChannel documents that the ADC sees the input *plus* the offset.
Volts, trigger levels and files are all input volts, so the offset has to come
out of every conversion and go into every threshold: otherwise each volt is
off by it, a level fires at level - offset, and a saved file cannot be
corrected afterwards. The sign is the documentation's; tools/rig_acceptance.py
measures it on the rig.

The controller tests run the real PicoScope4824A code path on a fake driver
whose front end does exactly that: it digitises input + offset.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from picoscope_4824a import ps4000a as ps                    # noqa: E402
from picoscope_4824a import usphere_h5                       # noqa: E402
from picoscope_4824a.controller import ScopeController       # noqa: E402
from picoscope_4824a.ps4000a import Channel, Range           # noqa: E402
from test_controller_races import FakeDriver, wait_for       # noqa: E402

h5py = pytest.importorskip("h5py")

OFFSET = 0.5


class FrontEnd(FakeDriver):
    """A fake driver that digitises the input plus each channel's offset."""

    def __init__(self, v_in=0.0, **kw):
        super().__init__(**kw)
        self.v_in = v_in
        self.offsets = {}                  # channel -> offset the device holds
        self.chan_buffers = []             # (channel, ptr, n)

    def ps4000aSetChannel(self, handle, channel, enabled, coupling, rng, offset):
        self.offsets[channel.value] = offset.value
        return super().ps4000aSetChannel(handle, channel, enabled, coupling,
                                         rng, offset)

    def ps4000aGetAnalogueOffset(self, handle, rng, coupling, mx, mn):
        mx._obj.value, mn._obj.value = 2.5, -2.5
        return ps.PICO_OK

    def ps4000aSetDataBuffer(self, handle, channel, ptr, n, seg, mode):
        self.chan_buffers.append((channel.value, ptr, n.value))
        return super().ps4000aSetDataBuffer(handle, channel, ptr, n, seg, mode)

    def ps4000aGetValues(self, handle, start, got, ratio, mode, seg, overflow):
        out = super().ps4000aGetValues(handle, start, got, ratio, mode, seg, overflow)
        bufs, self.chan_buffers = self.chan_buffers, []
        for ch, ptr, n in bufs:
            seen = self.v_in + self.offsets.get(ch, 0.0)       # the ADC's input
            counts = round(seen / Range(self.ranges[ch]).volts * ps.MAX_ADC)
            np.ctypeslib.as_array(ptr, shape=(n,))[:] = max(-ps.MAX_ADC,
                                                            min(ps.MAX_ADC, counts))
        return out


@pytest.fixture
def rig(tmp_path, monkeypatch):
    made = []

    def make(v_in=0.0, offset=OFFSET, rng="R_1V"):
        drv = FrontEnd(v_in=v_in)
        monkeypatch.setattr(ps, "load_library", lambda *a, **k: drv)
        ctrl = ScopeController(simulate=False, recordings_dir=str(tmp_path),
                               presets_dir=str(tmp_path / "presets"))
        ctrl.scope._open = True
        for ch, cfg in ctrl.scope.channels.items():
            drv.ranges[int(ch)] = int(cfg.voltage_range)
        assert ctrl.set_channel("A", True, rng, "DC", offset)["ok"]
        made.append(ctrl)
        return ctrl, drv

    yield make
    for ctrl in made:
        for loop in (ctrl.sweep, ctrl.daq):
            loop.stop(timeout_s=3.0)


def one_sweep(ctrl, **settings):
    settings.setdefault("time_per_div", 1e-4)
    # latest() still holds the previous run's sweep after a start, so wait
    # for a newer one: this run's own _arm has run by then.
    before = ctrl.sweep.latest()
    seen = before.id if before is not None else 0
    out = ctrl.start_sweep(**settings)
    assert out["ok"], out
    assert wait_for(lambda: (ctrl.sweep.latest() is not None
                             and ctrl.sweep.latest().id > seen))
    assert ctrl.stop_sweep()["ok"]
    return ctrl.sweep.latest()


def test_a_sweep_reads_input_volts_and_saves_the_offset(rig, tmp_path):
    ctrl, drv = rig(v_in=0.0)
    sw = one_sweep(ctrl, mode="auto", level=0.2, auto_ms=10)
    assert abs(float(sw.capture.volts["A"].mean())) < 0.005, \
        "0 V in reads 0 V, not the offset"
    assert abs(sw.measurements()["A"]["mean"]) < 0.005
    # The level is at the input: the ADC sees it 0.5 V higher.
    assert drv.triggers[-1] == (ps.volts_to_adc(0.7, Range.R_1V), int(Range.R_1V))

    out = ctrl.save_sweep(name="off", format="hdf5")
    assert out["ok"], out
    with h5py.File(out["saved"], "r") as f:
        ds = f["A"]
        assert ds.attrs["analogue_offset_volts"] == OFFSET
        assert "analogue_offset_volts" in ds.attrs["volts_formula"]
        volts = (ds[:].astype(np.float64) * ds.attrs["range_volts"]
                 / f.attrs["max_adc"] - ds.attrs["analogue_offset_volts"])
    assert abs(float(volts.mean())) < 0.005


def test_a_csv_says_its_offset_and_holds_input_volts(rig):
    ctrl, _ = rig(v_in=0.25)
    one_sweep(ctrl, mode="none")
    out = ctrl.save_sweep(name="off", format="csv")
    assert out["ok"], out
    with open(out["saved"], encoding="utf-8") as fh:
        head = fh.readline()
    assert f"A_analogue_offset_volts={OFFSET!r}" in head.split()
    data = np.loadtxt(out["saved"], delimiter=",", skiprows=2)
    assert abs(float(data[:, 1].mean()) - 0.25) < 0.005


def test_a_block_capture_reads_input_volts_and_arms_at_the_input_level(rig):
    ctrl, drv = rig(v_in=-0.3)
    assert ctrl.set_trigger(enabled=True, threshold=0.2, auto_trigger_ms=10)["ok"]
    out = ctrl.capture_block(samples=1000, rate=1e6, timeout=2.0)
    assert out["ok"], out
    assert abs(float(np.mean(out["capture"]["volts"]["A"])) + 0.3) < 0.005
    assert drv.triggers[-1][0] == ps.volts_to_adc(0.7, Range.R_1V)


def test_the_level_is_clamped_to_the_window_the_offset_leaves(rig):
    # On ±1 V with +0.5 V of offset the ADC sees the input from -1.5 to +0.5.
    ctrl, drv = rig()
    one_sweep(ctrl, mode="auto", level=0.9, auto_ms=10)
    assert drv.triggers[-1][0] == ps.MAX_ADC
    one_sweep(ctrl, mode="auto", level=-1.2, auto_ms=10)
    assert drv.triggers[-1][0] == ps.volts_to_adc(-0.7, Range.R_1V)


def test_the_never_fires_warnings_know_the_offset(rig):
    ctrl, _ = rig()

    def warnings(**settings):
        assert ctrl.set_sweep(**settings)["ok"]
        return " ".join(ctrl.sweep.state()["warnings"])

    assert "never fire" in warnings(mode="normal", direction="RISING", level=0.6)
    assert warnings(level=-1.2) == "", "inside -1.5..0.5 V, so it can fire"
    assert "never fire" in warnings(level=-1.6)
    assert "always met" in warnings(direction="ABOVE", level=-1.5)
    assert warnings(direction="ABOVE", level=-1.0) == ""
    assert "always met" in warnings(direction="BELOW", level=0.5)


def test_a_daq_file_reads_input_volts_in_usphere_s_own_reader(rig, tmp_path):
    # -1.2 V is past ±1 V but inside the window: the ADC sees -0.7 V.
    ctrl, drv = rig(v_in=-1.2)
    plan = ctrl.plan_daq(bits=10, rate=1e5, files=1, name="off")
    assert plan["ok"], plan
    assert plan["projection"]["plan"]["voltage_max"] == 1.5
    assert any("analogue offset" in w for w in plan["projection"]["warnings"])

    out = ctrl.start_daq(bits=10, rate=1e5, files=1, name="off",
                         trigger="auto", level=0.2, auto_ms=10)
    assert out["ok"], out
    assert wait_for(lambda: not ctrl.daq.active, timeout=10.0)
    assert ctrl.daq.state()["files_written"] == 1, ctrl.daq.state()
    assert drv.triggers[-1][0] == ps.volts_to_adc(0.7, Range.R_1V)
    path = ctrl.daq.state()["files"][0]["name"]
    path = os.path.join(ctrl.daq.state()["directory"], path)
    volts, _ = usphere_h5.read_channel(path, "ai0")
    assert abs(float(volts.mean()) + 1.2) < 0.005, "input volts, not clipped"
    attrs = usphere_h5.read_attrs(path)
    assert (attrs["voltage_min"], attrs["voltage_max"]) == (-1.5, 1.5)
    mod = usphere_h5.read_module(path, usphere_h5.PICOSCOPE_MODULE)
    assert mod["channel_analogue_offset_volts"] == [OFFSET]
    assert mod["channel_ranges_volts"] == [1.0]
    # The preview says it too: the page draws the last record under the
    # next run's plan, so it cannot take the offset from the plan.
    assert ctrl.daq.latest().to_dict()["offsets"] == {"A": OFFSET}


def test_status_gives_each_channel_the_window_a_page_draws_on(rig):
    ctrl, _ = rig()
    chans = {c["channel"]: c for c in ctrl.get_channels()["channels"]}
    assert chans["A"]["input_window"] == [-1.5, 0.5]
    assert chans["B"]["input_window"] == [-5.0, 5.0]


def test_no_offset_leaves_the_daq_rails_as_they_were():
    assert usphere_h5.rails_for({"A": 1.0, "B": 1.0}, {"A": 0.0, "B": 0.0}) \
        == (-1.0, 1.0, None)
    lo, hi, note = usphere_h5.rails_for({"A": 5.0, "B": 1.0}, {"B": 0.5})
    assert (lo, hi) == (-5.0, 5.0), "B's window fits the ±5 V rails already"
    assert note.startswith("channels are on different ranges")


def test_the_rails_note_gives_each_channel_its_own_loss():
    lo, hi, note = usphere_h5.rails_for({"A": 5.0, "B": 1.0}, {"A": 1.0})
    assert (lo, hi) == (-6.0, 6.0)
    # log2(6/5) for A, log2(6/1) for B: not one figure for both.
    assert "A with about 0.3 bits and B with about 2.6 bits" in note, note
    # Widened by 0.2 %: the rails move, but no channel loses a bit worth naming.
    assert usphere_h5.rails_for({"A": 5.0, "B": 5.0}, {"A": 0.01}) == (-5.01, 5.01, None)


# --------------------------------------------------------------------------
# the simulator's own conversions, and streaming
# --------------------------------------------------------------------------

@pytest.fixture
def sim(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    assert c.set_channel("A", True, "R_1V", "DC", OFFSET)["ok"]
    yield c
    c.shutdown()


def test_the_simulator_reads_input_volts_too(sim):
    # Channel A's own tone: ±0.3 V at 100 Hz, 20 ms = two whole periods.
    out = sim.capture_block(samples=2000, rate=1e5, timeout=2.0)
    assert out["ok"], out
    assert abs(float(np.mean(out["capture"]["volts"]["A"]))) < 0.01


def test_streaming_reads_input_volts_and_records_the_offset(sim):
    assert sim.start_stream(rate=100_000.0)["ok"]
    try:
        assert sim.start_recording(name="off", format="hdf5")["ok"]
        # At least 30 periods of the 100 Hz tone, so a whole-window mean is
        # near 0 V whatever the phase.
        assert wait_for(lambda: (
            sim.recording_status()["recorder"]["chunks_written"] >= 5
            and sim.stream_status()["stream"]["stats"]["elapsed_s"] >= 0.3),
            timeout=10.0)
        window = sim.stream_traces()["traces"]["A"]["mean"]
        chunk = sim.measure()["measurements"]["A"]["mean"]
        stats = sim.stop_recording()["recording"]
    finally:
        sim.stop_stream()
    # One chunk is part of a period, so its mean is only bound by the tone's
    # ±0.3 V; the display window's is the one that must be 0.
    mean = float(np.nanmean(window))
    assert abs(mean) < 0.02, f"stream reads {mean:+.3f} V for a 0 V-mean tone"
    assert abs(chunk) < 0.3, f"latest chunk reads {chunk:+.3f} V"
    with h5py.File(stats["path"], "r") as f:
        ds = f["A"]
        assert ds.attrs["analogue_offset_volts"] == OFFSET
        meta = json.loads(f["meta"].attrs["json"])
        volts = (ds[:].astype(np.float64) * ds.attrs["range_volts"]
                 / ds.attrs["max_adc"] - ds.attrs["analogue_offset_volts"])
    assert meta["analogue_offset_volts"] == {"A": OFFSET}
    assert "analogue_offset_volts" in meta["volts_formula"]
    assert abs(float(volts.mean())) < 0.02, "the file's own formula gives input volts"
