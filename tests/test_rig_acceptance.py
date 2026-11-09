"""tools/rig_acceptance.py, the bench loopback script, run on the simulator.

The script is for the 4824A on the bench and has never met one here. What can
be pinned without it: it runs end to end on SimScope with no check failing
(the simulator models the documented behaviour the script checks for), it
opens hardware only with --real and a typed YES, its generator stays inside
channel A's range except for the one deliberate overdrive, and the generator
is off and the scope closed however the run ends.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import signal
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a.loop import AcquisitionLoop                 # noqa: E402
from picoscope_4824a.ps4000a import Channel                      # noqa: E402

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "tools", "rig_acceptance.py")


@pytest.fixture
def acc():
    spec = importlib.util.spec_from_file_location("rig_acceptance", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def made(acc, tmp_path, monkeypatch):
    """Every controller the script builds: a simulator, whatever it asked for,
    with each generator call recorded as (Vpp, offset, channel A's range), and
    each range change on A, from the controller or straight to the device, as
    (the live generator's peak, A's new range)."""
    real_cls = acc.ScopeController
    out = []

    def factory(simulate=False, **kw):
        ctrl = real_cls(simulate=True, recordings_dir=str(tmp_path / "rec"),
                        presets_dir=str(tmp_path / "presets"))
        ctrl.asked_simulate = simulate
        ctrl.siggen_calls = []
        ctrl.range_changes = []
        inner = ctrl.set_siggen
        inner_channel = ctrl.scope.set_channel

        def set_siggen(**args):
            rng = ctrl.scope.channels[Channel.A].voltage_range.volts
            ctrl.siggen_calls.append((args["amplitude"], args["offset"], rng))
            return inner(**args)

        def set_channel(channel, *a, **k):
            inner_channel(channel, *a, **k)
            if channel is Channel.A:
                g = ctrl.scope._siggen
                peak = abs(g["offset_v"]) + g["amplitude_vpp"] / 2 if g["on"] else 0.0
                ctrl.range_changes.append(
                    (peak, ctrl.scope.channels[Channel.A].voltage_range.volts))

        ctrl.set_siggen = set_siggen
        ctrl.scope.set_channel = set_channel
        out.append(ctrl)
        return ctrl

    monkeypatch.setattr(acc, "ScopeController", factory)
    yield out
    for ctrl in out:                      # a test that broke cleanup on purpose
        ctrl.scope.close()


def test_the_sim_run_passes_and_leaves_the_generator_off(acc, made, tmp_path):
    report = tmp_path / "report.json"
    assert acc.main(["--quick", "--report", str(report)]) == 0
    doc = json.loads(report.read_text(encoding="utf-8"))
    assert doc["mode"] == "sim"
    bad = [r for r in doc["rows"] if r["verdict"] in ("FAIL", "ERROR", "SKIP")]
    assert not bad, bad
    assert {r["test"] for r in doc["rows"]} == {"preflight", *acc.TESTS}

    (ctrl,) = made
    assert ctrl.asked_simulate is True                # the simulator is the default
    assert not ctrl.scope.is_open
    assert ctrl.scope._siggen["on"] is False
    assert doc["cleanup"]["siggen_off"]["ok"] and doc["cleanup"]["shutdown"]["closed"]

    # Every signal fits channel A's range, bar the overflow check's one: set
    # while A is on +/-500 mV, then A taken back there under it.
    over = [(vpp, off, rng) for vpp, off, rng in ctrl.siggen_calls
            if abs(off) + vpp / 2 > 0.9 * rng]
    assert over == [(2.0, 0.0, 0.5)]
    assert all(vpp <= 2.0 and abs(off) + vpp / 2 <= 2.0
               for vpp, off, _ in ctrl.siggen_calls)
    assert [(p, r) for p, r in ctrl.range_changes if p > 0.9 * r] == [(1.0, 0.5)]


def test_sim_asks_for_no_hardware(acc, made, tmp_path, monkeypatch):
    def no_prompt(prompt=""):
        raise AssertionError("the simulator run asked for a YES")

    monkeypatch.setattr("builtins.input", no_prompt)
    assert acc.main(["--sim", "--only", "timebase",
                     "--report", str(tmp_path / "r.json")]) == 0
    assert made[0].asked_simulate is True


@pytest.mark.parametrize("answer", ["", "yes", "Y", "YES please", EOFError])
def test_real_opens_nothing_without_a_typed_yes(acc, tmp_path, monkeypatch, answer):
    def no_hardware(*a, **k):
        raise AssertionError("built a controller without a YES")

    def typed(prompt=""):
        if answer is EOFError:
            raise EOFError
        return answer

    monkeypatch.setattr(acc, "ScopeController", no_hardware)
    monkeypatch.setattr("builtins.input", typed)
    report = tmp_path / "r.json"
    assert acc.main(["--real", "--report", str(report)]) == 2
    assert not report.exists()


def test_real_with_yes_asks_for_the_hardware(acc, made, tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt="": "YES")
    assert acc.main(["--real", "--only", "timebase",
                     "--report", str(tmp_path / "r.json")]) == 0
    assert made[0].asked_simulate is False


def test_an_interrupted_run_still_turns_the_generator_off(acc, made, tmp_path,
                                                          monkeypatch):
    def interrupted(bench):
        raise KeyboardInterrupt

    monkeypatch.setitem(acc.RUNNERS, "offset", interrupted)
    report = tmp_path / "r.json"
    # preflight leaves the generator on, then the operator presses Ctrl+C
    assert acc.main(["--only", "offset", "--report", str(report)]) == 1
    (ctrl,) = made
    assert ctrl.siggen_calls, "preflight never turned the generator on"
    assert ctrl.scope._siggen["on"] is False
    assert not ctrl.scope.is_open
    doc = json.loads(report.read_text(encoding="utf-8"))
    assert doc["aborted"] and doc["cleanup"]["siggen_off"]["ok"]


def test_the_generator_guard(acc):
    acc.check_awg(2.0, 0.0, 2.0, 5.0)
    acc.check_awg(2.0, 0.0, 2.0, 0.5, overdrive=True)
    for args in ((2.1, 0.0, 2.0),                 # over --awg-max-vpp
                 (2.0, 1.5, 4.0),                 # past the AWG's +/-2 V
                 (1.6, 0.0, 2.0, 0.5)):           # does not fit +/-500 mV
        with pytest.raises(ValueError):
            acc.check_awg(*args)
    with pytest.raises(SystemExit):
        acc.parse_args(["--awg-max-vpp", "5"])    # the AWG's ceiling is 4 Vpp
    with pytest.raises(SystemExit):
        acc.parse_args(["--only", "nonsense"])


def test_a_second_ctrl_c_does_not_cut_cleanup_short(acc, made, tmp_path,
                                                    monkeypatch):
    def interrupted(bench):
        inner = bench.ctrl.siggen_off

        def siggen_off():
            # the operator's second Ctrl+C, delivered the way a real one is
            signal.raise_signal(signal.SIGINT)
            return inner()

        bench.ctrl.siggen_off = siggen_off            # only cleanup calls it now
        raise KeyboardInterrupt                       # the first Ctrl+C

    monkeypatch.setitem(acc.RUNNERS, "offset", interrupted)
    report = tmp_path / "r.json"
    try:
        code = acc.main(["--only", "offset", "--report", str(report)])
    except KeyboardInterrupt:
        pytest.fail("the second Ctrl+C escaped cleanup")
    assert code == 1
    (ctrl,) = made
    assert ctrl.scope._siggen["on"] is False
    assert not ctrl.scope.is_open
    doc = json.loads(report.read_text(encoding="utf-8"))
    assert doc["aborted"] and doc["cleanup"]["ok"]
    assert signal.getsignal(signal.SIGINT) is not signal.SIG_IGN   # put back


@pytest.mark.parametrize("left", ["generator on", "scope open"])
def test_the_exit_code_fails_a_run_cleanup_could_not_finish(acc, made, tmp_path,
                                                            monkeypatch, left):
    timebase = acc.RUNNERS["timebase"]

    def then_break(bench):
        timebase(bench)
        if left == "generator on":
            bench.ctrl.siggen_off = lambda: {"ok": False, "error": "USB gone"}
        else:
            # what shutdown() does with a thread still in the driver
            bench.ctrl.shutdown = lambda: None

    monkeypatch.setitem(acc.RUNNERS, "timebase", then_break)
    report = tmp_path / "r.json"
    assert acc.main(["--only", "timebase", "--report", str(report)]) == 1
    doc = json.loads(report.read_text(encoding="utf-8"))
    assert doc["rows"] and all(r["verdict"] == "PASS" for r in doc["rows"])
    assert doc["cleanup"]["ok"] is False


def test_cleanup_sends_nothing_to_a_driver_a_probe_is_stuck_in(acc, made, tmp_path,
                                                              monkeypatch):
    monkeypatch.setattr(acc, "PROBE_JOIN_S", 0.2, raising=False)
    release = threading.Event()

    def wedged(bench):
        # stands in for the midblock probe stuck inside a DLL call
        th = threading.Thread(target=release.wait, name="acceptance-probe",
                              daemon=True)
        bench.threads.append(th)
        th.start()

    monkeypatch.setitem(acc.RUNNERS, "timebase", wedged)
    report = tmp_path / "r.json"
    try:
        assert acc.main(["--only", "timebase", "--report", str(report)]) == 1
        (ctrl,) = made
        assert ctrl.scope.is_open                   # no CloseUnit under it
        doc = json.loads(report.read_text(encoding="utf-8"))
        assert doc["cleanup"] == {"ok": False, "stuck_threads": ["acceptance-probe"]}
    finally:
        release.set()


@pytest.mark.parametrize("stuck, sent, verdicts", [
    # the controller's capture: it refuses the set-channel itself
    ("acceptance-capture", [], ["ERROR"]),
    # the raw probe: the deliberate mid-block SetChannel, and nothing after it
    ("acceptance-probe", [("acceptance-setchannel", "set_channel")],
     ["PASS", "INFO", "ERROR"]),
])
def test_midblock_sends_nothing_on_top_of_a_wedged_capture(acc, made, tmp_path,
                                                           monkeypatch, stuck,
                                                           sent, verdicts):
    """A midblock capture never comes back from the 'DLL'. Once its join gives
    up, the main thread must not call the device under it (a DLL that
    serialises per handle would hang the run with no cleanup, no report)."""
    monkeypatch.setattr(acc, "PROBE_JOIN_S", 2.0)
    release = threading.Event()
    probe = {}
    under = []                        # device calls from others while it is stuck
    build = acc.ScopeController

    def factory(*a, **kw):
        ctrl = build(*a, **kw)
        for name in ("capture_block", "set_channel", "set_simple_trigger",
                     "set_signal_generator", "signal_generator_off", "close"):
            def wrap(*args, _inner=getattr(ctrl.scope, name), _name=name, **k):
                me = threading.current_thread()
                if me.name == stuck and _name == "capture_block":
                    probe["t"] = me
                    release.wait()                    # wedged inside the driver
                    raise RuntimeError("released")
                p = probe.get("t")
                if p is not None and p.is_alive() and me is not p:
                    under.append((me.name, _name))
                return _inner(*args, **k)
            setattr(ctrl.scope, name, wrap)
        return ctrl

    monkeypatch.setattr(acc, "ScopeController", factory)
    report = tmp_path / "r.json"
    try:
        assert acc.main(["--quick", "--only", "midblock",
                         "--report", str(report)]) == 1
        assert under == sent
        doc = json.loads(report.read_text(encoding="utf-8"))
        assert doc["cleanup"] == {"ok": False, "stuck_threads": [stuck]}
        rows = [r for r in doc["rows"] if r["test"] == "midblock"]
        assert [r["verdict"] for r in rows] == verdicts
        assert "has not returned" in rows[-1]["note"]
        assert made[0].scope.is_open                  # no CloseUnit under it
    finally:
        release.set()
        if "t" in probe:
            probe["t"].join(5.0)


def test_getvalues_counts_every_wait_close_makes(acc, made, tmp_path):
    """The verdict compares the largest DAQ block's transfer with how long
    close() and shutdown() really wait for it: every stop in _settle."""
    report = tmp_path / "r.json"
    acc.main(["--only", "getvalues", "--report", str(report)])
    rows = [r for r in json.loads(report.read_text(encoding="utf-8"))["rows"]
            if r["test"] == "getvalues"]
    assert len(rows) == 3
    (ctrl,) = made
    for row in rows:
        n = row["data"]["channels"]

        class Stuck:
            """A loop whose thread never leaves the driver."""
            _plan = SimpleNamespace(n_samples=2 ** acc.DAQ_BITS_MAX,
                                    channels=list(range(n)))
            waits = []

            def stop(self, *a, **k):
                call = inspect.signature(AcquisitionLoop.stop).bind(self, *a, **k)
                call.apply_defaults()
                self.waits.append(call.arguments["timeout_s"])
                return False

        stuck = Stuck()
        assert ctrl._settle(stuck, "test") is False
        assert row["data"]["close_waits_s"] == pytest.approx(sum(stuck.waits))


@pytest.mark.parametrize("vpp", [2.0, 1.0])
def test_fit_at_reads_the_slope_sign_through_the_noise(acc, vpp):
    """t_level on +/-5 V: a 1 kHz triangle at 10 MS/s, under the simulator's
    noise (0.2 % of full scale). A wrong sign failed the level row."""
    rng = np.random.default_rng(4824)
    slope = vpp / 0.5e-3 / 10e6                   # volts per sample on the ramp
    x = np.arange(2000) - 1000
    wrong = 0
    for _ in range(4000):
        at, s = acc.fit_at(slope * x + rng.normal(0.0, 0.002 * 5.0, x.size), 1000)
        wrong += s <= 0 or abs(at) > acc.LEVEL_TOL * 5.0
    assert wrong == 0


def test_a_lower_awg_cap_scales_the_signals_down(acc, made, tmp_path):
    report = tmp_path / "r.json"
    assert acc.main(["--quick", "--awg-max-vpp", "1.0", "--report", str(report)]) == 0
    doc = json.loads(report.read_text(encoding="utf-8"))
    assert not [r for r in doc["rows"] if r["verdict"] in ("FAIL", "ERROR")]
    # only the overflow check needs more than 1 Vpp, and says so
    assert [r["test"] for r in doc["rows"] if r["verdict"] == "SKIP"] == ["overflow"]
    assert max(vpp for vpp, _, _ in made[0].siggen_calls) <= 1.0


def test_rate_and_getvalues_run_without_the_loopback(acc, made, tmp_path,
                                                     monkeypatch):
    monkeypatch.setattr(acc, "t_preflight", lambda bench: False)   # cable off
    report = tmp_path / "r.json"
    acc.main(["--quick", "--only", "offset,rate", "--report", str(report)])
    rows = json.loads(report.read_text(encoding="utf-8"))["rows"]
    assert {r["test"]: r["verdict"] for r in rows} == {"offset": "SKIP",
                                                       "rate": "INFO"}
