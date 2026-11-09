"""The simulator's front end and trigger, held to what the 4824A does.

Scope mode is rehearsed on the simulator, so where it is kinder than the
hardware it hides bugs: a clipped channel that never raises its overflow bit,
an offset that changes nothing, a trigger threshold that follows a range
change the device never hears about. These pin the hardware's behaviour.

The offset tests read ADC counts, not volts: counts are what the device
delivers whatever the software later does to convert them.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a import ps4000a as ps                         # noqa: E402
from picoscope_4824a.ps4000a import (Channel, Coupling, PicoError,  # noqa: E402
                                     Range, WaveType)
from picoscope_4824a.ps4000a import ThresholdDirection as D       # noqa: E402
from picoscope_4824a.sim import SimScope                         # noqa: E402


@pytest.fixture
def sim():
    s = SimScope()
    s.open()
    yield s
    s.close()


def capture(s, **kw):
    kw.setdefault("n_samples", 2000)
    kw.setdefault("sample_rate_hz", 1e6)
    kw.setdefault("timeout_s", 5.0)
    return s.capture_block(**kw)


def mean_volts_from_counts(cap, label, rng):
    return float(cap.counts[label].astype(np.float64).mean()) * rng.volts / ps.MAX_ADC


# --------------------------------------------------------------------------
# M3: over range sets the channel's overflow bit
# --------------------------------------------------------------------------

def test_a_channel_past_its_range_raises_its_overflow_bit(sim):
    sim.set_channel(Channel.A, True, voltage_range=Range.R_1V)
    sim.set_channel(Channel.B, True, voltage_range=Range.R_5V)
    sim.set_signal_generator(WaveType.SINE, frequency_hz=1000.0, amplitude_vpp=4.0)
    cap = capture(sim)                                  # ±2 V into ±1 V
    assert cap.overflow == {"A": True, "B": False}
    assert cap.counts["A"].max() == ps.MAX_ADC and cap.counts["A"].min() == -ps.MAX_ADC

    sim.set_signal_generator(WaveType.SINE, frequency_hz=1000.0, amplitude_vpp=1.0)
    assert capture(sim).overflow == {"A": False, "B": False}


def test_streaming_reports_the_overflow_word(sim):
    sim.set_channel(Channel.A, True, voltage_range=Range.R_1V)
    sim.set_channel(Channel.B, True, voltage_range=Range.R_5V)
    sim.set_signal_generator(WaveType.SINE, frequency_hz=1000.0, amplitude_vpp=4.0)
    got = []                                  # (samples, overflow word)
    sim.start_streaming(sample_interval_ns=1000, buffer_samples=10_000)
    try:
        deadline = time.perf_counter() + 2.0
        # Two whole periods: a short batch can sit inside the range.
        while sum(n for n, _ in got) < 2000 and time.perf_counter() < deadline:
            sim.poll_streaming(lambda h, n, start, over, *rest: got.append((n, over)))
            time.sleep(0.005)
    finally:
        sim.stop()
    assert sum(n for n, _ in got) >= 2000, "too little streaming data delivered"
    word = 0
    for _, over in got:
        word |= over
    assert word == 1 << int(Channel.A), "bit 0 for A over range, bit 1 clear"


# --------------------------------------------------------------------------
# m2: the threshold is held in counts
# --------------------------------------------------------------------------

def test_a_range_change_moves_the_threshold_as_on_the_device(sim):
    """0.5 V on ±5 V is sent as 3277 counts; on ±1 V those fire at 0.1 V."""
    sim.set_signal_generator(WaveType.SINE, frequency_hz=1000.0, amplitude_vpp=0.8)
    sim.set_channel(Channel.A, True, voltage_range=Range.R_5V)
    sim.set_simple_trigger(True, Channel.A, 0.5, D.RISING, 0, 50)
    assert capture(sim, pre_trigger_samples=1000).triggered is False, \
        "0.5 V is above the ±0.4 V signal on ±5 V"

    sim.set_channel(Channel.A, True, voltage_range=Range.R_1V)
    cap = capture(sim, pre_trigger_samples=1000)
    assert cap.triggered is True
    k = cap.trigger_index
    fired_at = 3277 * 1.0 / ps.MAX_ADC
    assert abs(float(np.mean(cap.volts["A"][k - 1:k + 1])) - fired_at) < 0.02
    assert sim.trigger.threshold_volts == 0.5, "the volts asked for, as the driver"


# --------------------------------------------------------------------------
# m4: offset, AC coupling and the offset limits
# --------------------------------------------------------------------------

def test_the_adc_sees_the_input_plus_the_offset(sim):
    # Channel A's own tone, ±0.3 V at 100 Hz on ±1 V: two whole periods.
    sim.set_channel(Channel.A, True, voltage_range=Range.R_1V, analogue_offset=0.5)
    cap = capture(sim, sample_rate_hz=1e5)
    assert abs(mean_volts_from_counts(cap, "A", Range.R_1V) - 0.5) < 0.01
    assert cap.overflow == {"A": False}

    # Clipped after the offset is added: 0.9 + 0.3 V is past +1 V.
    sim.set_channel(Channel.A, True, voltage_range=Range.R_1V, analogue_offset=0.9)
    cap = capture(sim, sample_rate_hz=1e5)
    assert cap.counts["A"].max() == ps.MAX_ADC
    assert cap.counts["A"].min() > 0.5 * ps.MAX_ADC
    assert cap.overflow == {"A": True}


def test_the_trigger_judges_the_counts_the_offset_included(sim):
    """The device compares its threshold with what the ADC sees: a 0.3 V
    level at the input is 0.8 V at the ADC on a 0.5 V offset, and it fires
    where the input is 0.3 V."""
    sim.set_signal_generator(WaveType.SINE, frequency_hz=1000.0, amplitude_vpp=1.0)
    sim.set_channel(Channel.A, True, voltage_range=Range.R_1V, analogue_offset=0.5)
    sim.set_simple_trigger(True, Channel.A, 0.3, D.RISING, 0, 50)
    cap = capture(sim, pre_trigger_samples=1000)
    assert cap.triggered is True
    k = cap.trigger_index
    at = float(cap.counts["A"][k - 1:k + 1].astype(np.float64).mean()) / ps.MAX_ADC
    assert abs(at - 0.8) < 0.02
    assert abs(float(cap.volts["A"][k - 1:k + 1].mean()) - 0.3) < 0.02


def test_ac_coupling_blocks_the_dc(sim):
    sim.set_signal_generator(WaveType.SINE, frequency_hz=1000.0,
                             amplitude_vpp=1.0, offset_v=0.5)
    sim.set_channel(Channel.A, True, Coupling.DC, Range.R_2V)
    dc = capture(sim)                         # two whole periods
    assert abs(mean_volts_from_counts(dc, "A", Range.R_2V) - 0.5) < 0.01

    sim.set_channel(Channel.A, True, Coupling.AC, Range.R_2V)
    ac = capture(sim)
    assert abs(mean_volts_from_counts(ac, "A", Range.R_2V)) < 0.01
    span = np.ptp(ac.counts["A"].astype(np.float64)) * 2.0 / ps.MAX_ADC
    assert abs(span - 1.0) < 0.05, "the AC part passes unchanged"

    sim.set_signal_generator(WaveType.DC_VOLTAGE, amplitude_vpp=1.0, offset_v=0.5)
    assert abs(mean_volts_from_counts(capture(sim), "A", Range.R_2V)) < 0.01


def test_an_ac_trigger_search_takes_the_dc_once(sim, monkeypatch):
    # The DC is a period's mean; taken at every bisection step it cost a
    # triggered AC sweep ~15x the CPU of a DC one, for the same answer.
    sim.set_signal_generator(WaveType.SINE, frequency_hz=1000.0,
                             amplitude_vpp=1.0, offset_v=0.5)
    sim.set_channel(Channel.A, True, Coupling.AC, Range.R_2V)
    sim.set_simple_trigger(True, Channel.A, 0.1, D.RISING, 0, 100)
    calls = []
    real = sim._input_dc
    monkeypatch.setattr(sim, "_input_dc", lambda ch: calls.append(ch) or real(ch))
    cap = capture(sim, pre_trigger_samples=1000)
    assert len(calls) <= 2, "once for the search, once for the samples"
    assert cap.triggered is True
    at = float(cap.counts["A"][cap.trigger_index]) * 2.0 / ps.MAX_ADC
    assert abs(at - 0.1) < 0.02, "still judged on the AC-coupled signal"


@pytest.mark.parametrize("rng, limit", [
    (Range.R_10MV, 0.25), (Range.R_500MV, 0.25), (Range.R_1V, 2.5),
    (Range.R_5V, 2.5), (Range.R_10V, 25.0), (Range.R_50V, 25.0)])
def test_offset_limits_are_the_datasheets(sim, rng, limit):
    for cpl in Coupling:
        assert sim.analogue_offset_limits(rng, cpl) == (limit, -limit)
    sim.set_channel(Channel.A, True, voltage_range=rng, analogue_offset=limit)
    sim.set_channel(Channel.A, True, voltage_range=rng, analogue_offset=-limit)


def test_an_offset_past_the_limit_is_refused_as_the_driver_refuses_it(sim):
    before = sim.channels[Channel.A]
    with pytest.raises(PicoError) as exc:
        sim.set_channel(Channel.A, True, voltage_range=Range.R_10MV,
                        analogue_offset=10.0)
    assert exc.value.status == 0x50
    assert exc.value.name == "PICO_INVALID_ANALOGUE_OFFSET"
    assert ps.status_name(0x5C) != "PICO_INVALID_ANALOGUE_OFFSET"
    assert sim.channels[Channel.A] == before, "a refused call changes nothing"


# --------------------------------------------------------------------------
# m23: level triggers on generator white noise
# --------------------------------------------------------------------------

@pytest.mark.parametrize("direction, level, fires", [
    (D.ABOVE, -1.5, True), (D.BELOW, 1.5, True),        # every sample meets it
    (D.ABOVE, 0.0, True), (D.BELOW, 0.0, True),          # inside the span
    (D.ABOVE, 1.5, False), (D.BELOW, -1.5, False),       # no sample meets it
    (D.RISING, -1.5, False), (D.FALLING, 1.5, False)])   # no edge crosses it
def test_level_triggers_on_noise(sim, direction, level, fires):
    sim.set_channel(Channel.A, True, voltage_range=Range.R_2V)
    sim.set_signal_generator(WaveType.WHITE_NOISE, frequency_hz=1000.0,
                             amplitude_vpp=2.0)                  # ±1 V
    sim.set_simple_trigger(True, Channel.A, level, direction, 0, 100)
    cap = capture(sim, pre_trigger_samples=1000)
    assert cap.triggered is fires
    if fires:
        assert cap.wait_s < 1e-3


def test_normal_mode_on_noise_past_the_level_fires_at_once(sim):
    sim.set_channel(Channel.A, True, voltage_range=Range.R_2V)
    sim.set_signal_generator(WaveType.WHITE_NOISE, amplitude_vpp=2.0)
    sim.set_simple_trigger(True, Channel.A, -1.5, D.ABOVE, 0, 0)
    t0 = time.perf_counter()
    cap = capture(sim, pre_trigger_samples=1000, timeout_s=2.0)
    assert cap.triggered is True and time.perf_counter() - t0 < 0.5
