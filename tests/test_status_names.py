"""PICO_STATUS names, against Pico's published constants.

The expected values are copied from picosdk-python-wrappers' picosdk/
constants.py (PICO_STATUS) and picosdk-c-sharp-examples' shared/PicoStatus.cs,
which agree on all of them (PICO_DEVICE_MEMORY_OVERFLOW is only in the C#
file). A wrong name sends whoever reads the error after the wrong fault; a
wrong power status turns a valid open into a failure.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from picoscope_4824a import ps4000a as ps                    # noqa: E402
from picoscope_4824a.ps4000a import PicoError                # noqa: E402
from picoscope_4824a.scope import PicoScope4824A             # noqa: E402
from test_capture_block import make_scope                    # noqa: E402

PUBLISHED = {
    0x19: "PICO_STRING_BUFFER_TO_SMALL",
    0x1B: "PICO_AUTO_TRIGGER_TIME_TO_SHORT",
    0x49: "PICO_INVALID_TRIGGER_PROPERTY",
    0x4A: "PICO_INTERFACE_NOT_CONNECTED",
    0x4B: "PICO_RESISTANCE_AND_PROBE_NOT_ALLOWED",
    0x4D: "PICO_SIGGEN_WAVEFORM_SETUP_FAILED",
    0x4E: "PICO_FPGA_FAIL",
    0x4F: "PICO_POWER_MANAGER",
    0x50: "PICO_INVALID_ANALOGUE_OFFSET",
    0x51: "PICO_PLL_LOCK_FAILED",
    0x52: "PICO_ANALOG_BOARD",
    0x5C: "PICO_I2C_NOT_RESPONDING",
    0x5D: "PICO_NO_CAPTURES_AVAILABLE",
    0x5E: "PICO_NOT_USED_IN_THIS_CAPTURE_MODE",
    0x103: "PICO_GET_DATA_ACTIVE",
    0x104: "PICO_IP_NETWORKED",
    0x108: "PICO_SETTINGS_FAILED",
    0x10E: "PICO_INVALID_BANDWIDTH",
    0x11C: "PICO_POWER_SUPPLY_UNDERVOLTAGE",
    0x11D: "PICO_CAPTURING_DATA",
    0x11E: "PICO_USB3_0_DEVICE_NON_USB3_0_PORT",
    0x140: "PICO_RESOURCE_ERROR",
    0x143: "PICO_TIMEOUT",
    0x144: "PICO_DEVICE_NOT_FUNCTIONING",
    0x145: "PICO_INTERNAL_ERROR",
    0x14D: "PICO_PROBE_FAULT",
    0x01000000: "PICO_DEVICE_TIME_STAMP_RESET",
    0x10000000: "PICO_WATCHDOGTIMER",
    0x10000001: "PICO_IPP_NOT_FOUND",
    0x10000004: "PICO_SHADOW_CAL_NOT_AVAILABLE",
    0x10000008: "PICO_DEVICE_MEMORY_OVERFLOW",
}


@pytest.mark.parametrize("code,name", sorted(PUBLISHED.items()))
def test_a_status_has_its_published_name(code, name):
    assert ps.status_name(code) == name


@pytest.mark.parametrize("code", [0x55, 0x101, 0x282, 0x3000, 0x3001, 0x3002, 0x3008])
def test_codes_that_were_misnamed_now_read_as_hex(code):
    # These are other conditions (0x3008 is NO_PROBE_CONNECTED...), or none.
    assert ps.status_name(code) == f"0x{code:08X}"


def test_the_open_handshake_acknowledges_undervoltage_not_capturing_data():
    assert ps.PICO_POWER_SUPPLY_UNDERVOLTAGE == 0x11C
    assert 0x11C in ps.POWER_STATUSES and 0x11D not in ps.POWER_STATUSES


class OpenDriver:
    """ps4000aOpenUnit reporting a power status alongside a valid handle."""

    def __init__(self, status):
        self.status = status
        self.acked = []

    def ps4000aOpenUnit(self, handle, serial):
        handle._obj.value = 1
        return self.status

    def ps4000aChangePowerSource(self, handle, status):
        self.acked.append(status.value)
        return ps.PICO_OK

    def ps4000aMaximumValue(self, handle, mx):
        mx._obj.value = ps.MAX_ADC
        return ps.PICO_OK

    def ps4000aSetChannel(self, *args):
        return ps.PICO_OK

    def ps4000aCloseUnit(self, handle):
        return ps.PICO_OK


def test_an_undervoltage_open_is_acknowledged_and_opens(monkeypatch):
    drv = OpenDriver(0x11C)
    monkeypatch.setattr(ps, "load_library", lambda *a, **k: drv)
    scope = PicoScope4824A()
    scope.open()
    assert scope.is_open and drv.acked == [0x11C]


def test_a_capture_that_runs_out_of_time_says_pico_timeout(monkeypatch):
    scope, _ = make_scope(monkeypatch, ready_after=None)
    with pytest.raises(PicoError) as err:
        scope.capture_block(n_samples=1000, sample_rate_hz=1e6, timeout_s=0.05)
    assert err.value.status == ps.PICO_TIMEOUT == 0x143
    assert err.value.name == "PICO_TIMEOUT"
