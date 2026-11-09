"""DAQ files carrying another instrument's state, on the simulator.

A parent (the panel) sets ``ctrl.daq.extra_modules`` to a callable returning
``{module: {attr: value}}``; each module lands in every file beside
``PicoScope``. What is pinned here is what would quietly spoil a dataset: the
values are the ones in force for that record, a change during the record is
visible, and nothing the provider does can cost an acquisition or touch the
scope's own datasets.

    python -m pytest tests/test_daq_metadata.py -q
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a import usphere_h5                # noqa: E402
from picoscope_4824a.controller import ScopeController   # noqa: E402
from picoscope_4824a.daq import PROVIDER_FALLBACK_MODULE   # noqa: E402

h5py = pytest.importorskip("h5py")
pytest.importorskip("scipy.signal")

CHOPPER = {"instrument": "Thorlabs MC2000B", "frequency_set_hz": 1000.0,
           "locked": True, "ext_ref_source": "DG822 CH2", "ref_out_ai": "ai4"}

#: The PicoScope module's attributes as the DAQ wrote them before providers.
PICOSCOPE_ATTRS = {
    "instrument", "interval_ns", "timebase", "basename", "file_index",
    "trigger_mode", "trigger_source", "trigger_level_volts", "trigger_direction",
    "pretrigger_samples", "triggered", "channel_labels", "channel_ranges_volts",
    "channel_analogue_offset_volts", "volts_formula", "channel_ai",
    "channel_overflow",
}


def wait_for(predicate, timeout=20.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if predicate():
            return True
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


@pytest.fixture
def ctrl(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


def run_files(ctrl, files=3, name="meta"):
    result = ctrl.start_daq(bits=10, rate=50_000.0, files=files, name=name)
    assert result["ok"], result
    wait_for(lambda: not ctrl.daq.running)
    state = ctrl.daq_status()["daq"]
    assert state["files_written"] == files, state
    return [os.path.join(state["directory"], f"{name}_{i}.h5") for i in range(files)]


def tree(path):
    names = []
    with h5py.File(path, "r") as f:
        f.visit(names.append)
    return sorted(names)


def test_every_file_carries_the_module(ctrl):
    ctrl.daq.extra_modules = lambda: {"Chopper": dict(CHOPPER)}
    for path in run_files(ctrl):
        assert usphere_h5.list_modules(path) == ["Chopper", "PicoScope"]
        assert usphere_h5.read_module(path, "Chopper") == CHOPPER
        # the scope's own record is untouched
        pico = usphere_h5.read_module(path, usphere_h5.PICOSCOPE_MODULE)
        assert set(pico) == PICOSCOPE_ATTRS
        assert pico["instrument"] == "PicoScope 4824A"


def test_a_change_during_the_record_is_kept(ctrl, monkeypatch):
    """The provider runs just before the capture and just before the write.
    It hands back the same cached dict each time, mutated in place, as a
    poller's snapshot would be: the start values must still survive."""
    events = []
    snap = {"Chopper": {"frequency_measured_hz": 0.0, "blade": "MC1F10"}}

    def provider():
        snap["Chopper"]["frequency_measured_hz"] += 1.0
        events.append("provider")
        return snap

    real = ctrl.daq._scope.capture_block

    def capture(*args, **kwargs):
        events.append("capture")
        return real(*args, **kwargs)

    monkeypatch.setattr(ctrl.daq._scope, "capture_block", capture)
    ctrl.daq.extra_modules = provider
    paths = run_files(ctrl)
    assert events == ["provider", "capture", "provider"] * len(paths)
    for i, path in enumerate(paths):
        mod = usphere_h5.read_module(path, "Chopper")
        assert mod["frequency_measured_hz"] == 2.0 * i + 2
        assert mod["frequency_measured_hz_at_start"] == 2.0 * i + 1
        assert mod["blade"] == "MC1F10"
        assert "blade_at_start" not in mod, "an unchanged value got an _at_start"


def test_a_raising_provider_costs_no_file(ctrl):
    def provider():
        raise RuntimeError("COM port gone")

    ctrl.daq.extra_modules = provider
    for path in run_files(ctrl):
        mod = usphere_h5.read_module(path, PROVIDER_FALLBACK_MODULE)
        assert mod == {"provider_error": "RuntimeError: COM port gone"}
        assert usphere_h5.check_schema(path)[0]


def test_an_error_is_filed_on_the_module_it_last_returned(ctrl):
    """Good for the first call only: file 0 has the start values and the
    write-time error; later files only the error."""
    calls = []

    def provider():
        calls.append(1)
        if len(calls) > 1:
            raise ValueError("stale snapshot")
        return {"Chopper": dict(CHOPPER)}

    ctrl.daq.extra_modules = provider
    first, *rest = run_files(ctrl)
    mod = usphere_h5.read_module(first, "Chopper")
    assert mod["provider_error"] == "ValueError: stale snapshot"
    assert mod["frequency_set_hz_at_start"] == 1000.0
    assert "frequency_set_hz" not in mod, "a value not known at write was written"
    for path in rest:
        assert usphere_h5.read_module(path, "Chopper") == {
            "provider_error": "ValueError: stale snapshot"}
        assert PROVIDER_FALLBACK_MODULE not in usphere_h5.list_modules(path)


def test_a_provider_returning_no_dict_is_an_error_not_a_crash(ctrl):
    ctrl.daq.extra_modules = lambda: None
    for path in run_files(ctrl, files=1):
        err = usphere_h5.read_module(path, PROVIDER_FALLBACK_MODULE)["provider_error"]
        assert "not a dict" in err


def test_odd_values_are_stored_and_reserved_names_refused(ctrl, caplog):
    def provider():
        return {
            "Chopper": {
                "dropped": None,
                "nested": {"x": 1, "y": {"z": "deep"}, "gone": None},
                "f32": np.float32(1.5),
                "flag": np.bool_(True),
                "arr": np.arange(3),
                "mixed": [1, "two", None],
                "gaps": [1.0, None, 3],
                "bools": (True, False),
                "empty": [],
                "raw": b"abc",
                "big": 2 ** 70,
                "nul": "a\x00b",
                "": 5,
                "phase": complex(1, 2),
            },
            "PicoScope": {"instrument": "an impostor"},
            "pos_data": {"x": 1},
            "a/b": {"x": 1},
            "Bad": 42,
        }

    ctrl.daq.extra_modules = provider
    with caplog.at_level(logging.WARNING, logger="picoscope_4824a.daq"):
        paths = run_files(ctrl, files=2)
    for path in paths:
        assert usphere_h5.list_modules(path) == ["Bad", "Chopper", "PicoScope"]
        assert tree(path) == ["beads", "beads/data", "beads/data/Bad",
                              "beads/data/Chopper", "beads/data/PicoScope",
                              "beads/data/pos_data"]
        mod = usphere_h5.read_module(path, "Chopper")
        gaps = mod.pop("gaps")
        assert gaps[0] == 1.0 and math.isnan(gaps[1]) and gaps[2] == 3.0
        assert mod == {"nested_x": 1, "nested_y_z": "deep", "f32": 1.5,
                       "flag": True, "arr": [0, 1, 2], "mixed": ["1", "two", ""],
                       "bools": [True, False], "empty": [], "raw": "abc",
                       "big": str(2 ** 70), "nul": "ab", "phase": "(1+2j)"}
        assert "not a dict" in usphere_h5.read_module(path, "Bad")["provider_error"]
        assert usphere_h5.read_module(
            path, usphere_h5.PICOSCOPE_MODULE)["instrument"] == "PicoScope 4824A"
        with h5py.File(path, "r") as f:
            assert f[usphere_h5.DATASET_PATH].shape == (32, 1024)
    refused = [r.getMessage() for r in caplog.records if "not written" in r.getMessage()]
    # once per run, not once per file
    assert len(refused) == 3, refused
    assert any("'PicoScope'" in m and "scope's own" in m for m in refused)
    assert any("'a/b'" in m for m in refused)


def test_metadata_h5py_refuses_still_leaves_the_record(ctrl, monkeypatch):
    """The last line of defence: should h5py refuse the metadata anyway,
    the file is written again with only the reason."""
    real = usphere_h5.write_counts

    def picky(*args, module_data=None, **kwargs):
        if "value" in (module_data or {}).get("Chopper", {}):
            raise TypeError("no native HDF5 equivalent")
        return real(*args, module_data=module_data, **kwargs)

    monkeypatch.setattr(usphere_h5, "write_counts", picky)
    ctrl.daq.extra_modules = lambda: {"Chopper": {"value": 1}}
    for path in run_files(ctrl, files=2):
        err = usphere_h5.read_module(path, "Chopper")["provider_error"]
        assert err.startswith("not written: TypeError")
        assert usphere_h5.recorded_channels(path)["ai0"]


@pytest.mark.parametrize("provider", [None, lambda: {}])
def test_without_a_provider_the_layout_is_unchanged(ctrl, provider):
    ctrl.daq.extra_modules = provider
    for path in run_files(ctrl, files=2):
        assert tree(path) == ["beads", "beads/data", "beads/data/PicoScope",
                              "beads/data/pos_data"]
        assert set(usphere_h5.read_module(path, "PicoScope")) == PICOSCOPE_ATTRS
        with h5py.File(path, "r") as f:
            assert set(f[usphere_h5.DATASET_PATH].attrs) == {
                "schema_version", "Fsamp", "Time", "voltage_min", "voltage_max"}
