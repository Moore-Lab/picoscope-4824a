"""The scope's measurement row, against waveforms whose answers are known.

:func:`~picoscope_4824a.sweep.measure` promises a frequency only when it can
be trusted, and a blank otherwise. These pin both halves: the right number on
clean, partial, offset, square, clipped and small signals, and a blank rather
than a wrong number on noise and on noise that re-crosses the Schmitt band.
Every waveform is quantised to the 4824A's 12-bit steps on ±5 V, as the
driver delivers it.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a.sweep import measure                        # noqa: E402

RANGE_V = 5.0
LSB = 2 * RANGE_V / 4096
DT = 1e-6                       # 1 MS/s
N = 10_000                      # 10 ms on screen


def adc(v):
    """What the driver hands back: 12-bit steps, clipped to the range."""
    return np.clip(np.round(np.asarray(v) / LSB) * LSB, -RANGE_V, RANGE_V)


def t(n=N):
    return np.arange(n) * DT


def m(v):
    return measure(adc(v), DT, RANGE_V)


def test_empty():
    assert measure(np.array([]), DT, RANGE_V) == {}


def test_dc():
    out = m(np.full(N, 1.0))
    assert out["vpp"] == 0.0
    assert out["mean"] == pytest.approx(1.0, abs=LSB)
    assert out["rms"] == pytest.approx(1.0, abs=LSB)
    assert out["freq_hz"] is None and out["period_s"] is None


def test_sine_over_whole_periods():
    out = m(np.sin(2 * np.pi * 1e3 * t()))          # 10 periods
    assert out["freq_hz"] == pytest.approx(1e3, rel=1e-3)
    assert out["period_s"] == pytest.approx(1e-3, rel=1e-3)
    assert out["vpp"] == pytest.approx(2.0, abs=2 * LSB)
    assert out["mean"] == pytest.approx(0.0, abs=LSB)
    assert out["rms"] == pytest.approx(2 ** -0.5, rel=1e-3)


def test_partial_periods():
    # 3.5 periods: the frequency is still right; the mean is the screen's.
    v = adc(np.sin(2 * np.pi * 350 * t()))
    out = measure(v, DT, RANGE_V)
    assert out["freq_hz"] == pytest.approx(350, rel=1e-3)
    assert out["mean"] == pytest.approx(float(v.mean()))
    # Under two full cycles: no frequency at all.
    assert m(np.sin(2 * np.pi * 160 * t()))["freq_hz"] is None


@pytest.mark.parametrize("duty", [0.5, 0.25, 0.05])
def test_square_and_pulse(duty):
    v = np.where((t() * 1e3) % 1.0 < duty, 1.0, -1.0)
    out = m(v)
    assert out["freq_hz"] == pytest.approx(1e3, rel=1e-3)
    assert out["vpp"] == pytest.approx(2.0, abs=2 * LSB)
    assert out["rms"] == pytest.approx(1.0, abs=2 * LSB)
    assert out["mean"] == pytest.approx(2 * duty - 1, abs=2 * LSB)


def test_offset_sine():
    out = m(2.0 + 0.5 * np.sin(2 * np.pi * 1e3 * t()))
    assert out["mean"] == pytest.approx(2.0, abs=LSB)
    assert out["vpp"] == pytest.approx(1.0, abs=2 * LSB)
    assert out["rms"] == pytest.approx((4 + 0.125) ** 0.5, rel=1e-3)
    assert out["freq_hz"] == pytest.approx(1e3, rel=1e-3)


def test_clipped_input():
    # Twice the range: the samples stop at the rails, so Vpp reads the range.
    # The frequency of a clipped signal is still its frequency.
    out = m(2 * RANGE_V * np.sin(2 * np.pi * 1e3 * t()))
    assert out["vpp"] == pytest.approx(2 * RANGE_V)
    assert out["max"] == RANGE_V and out["min"] == -RANGE_V
    assert out["freq_hz"] == pytest.approx(1e3, rel=1e-3)


def test_low_amplitude():
    # Under ten 12-bit steps of swing: quantisation, not a signal.
    assert m(0.004 * np.sin(2 * np.pi * 1e3 * t()))["freq_hz"] is None
    out = m(0.025 * np.sin(2 * np.pi * 1e3 * t()))   # about 20 steps
    assert out["freq_hz"] == pytest.approx(1e3, rel=1e-3)


@pytest.mark.parametrize("sigma", [0.01, 0.05, 0.5])
def test_noise_never_gives_a_frequency(sigma):
    for seed in range(10):
        v = np.random.default_rng(seed).normal(0.0, sigma, N)
        assert m(v)["freq_hz"] is None, seed


def test_noise_near_the_hysteresis_blanks_rather_than_lies():
    """Noise of 5 % of the amplitude re-crosses the 10 % band now and then.
    Among a hundred cycles a few such short cycles passed the old spread test
    and read 1010 or 1020 Hz for a 1 kHz tone."""
    tt = t(100_000)
    reported = 0
    for seed in range(10):
        noise = np.random.default_rng(seed).normal(0.0, 0.05, tt.size)
        f = m(np.sin(2 * np.pi * 1e3 * tt) + noise)["freq_hz"]
        if f is not None:
            reported += 1
            assert f == pytest.approx(1e3, rel=2e-3), seed
    assert reported >= 3                 # a blank on every one would be no use


def test_small_signal_in_lsb_noise_blanks_rather_than_lies():
    # 60 mV peak to peak with one step of noise: the old check once read
    # 1125 Hz for this 1 kHz tone.
    for seed in range(20):
        noise = np.random.default_rng(seed).normal(0.0, LSB, N)
        f = m(0.03 * np.sin(2 * np.pi * 1e3 * t()) + noise)["freq_hz"]
        assert f is None or f == pytest.approx(1e3, rel=5e-3), (seed, f)


@pytest.mark.parametrize("samples_per_period", [2.5, 3.3, 4.7, 7.1, 13.0, 39.9])
def test_a_clean_tone_with_few_samples_per_period(samples_per_period):
    i = np.arange(2000)
    out = measure(adc(np.sin(2 * np.pi * i / samples_per_period + 0.7)), 1.0,
                  RANGE_V)
    assert out["freq_hz"] == pytest.approx(1 / samples_per_period, rel=1e-2)
