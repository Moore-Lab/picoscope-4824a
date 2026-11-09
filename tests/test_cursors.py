"""Cursors across runs and across server restarts (audit M1, M2).

The page and the dashboard's scope card both poll "anything newer than the id
I last saw". Sweep and acquisition ids start again in every server process,
and an open page or card outlives a restart of the panel, keeping its cursor.
Two controllers made one after the other stand for two server processes.

Against the simulator; no scope needed.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("h5py")
pytest.importorskip("scipy.signal")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient                       # noqa: E402

from picoscope_4824a import webapp                              # noqa: E402
from picoscope_4824a.controller import ScopeController          # noqa: E402


def wait_for(predicate, timeout=10.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if predicate():
            return True
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


@pytest.fixture
def make_ctrl(tmp_path):
    """A fresh controller per call: one server process each."""
    made = []

    def make():
        c = ScopeController(simulate=True,
                            recordings_dir=str(tmp_path / f"rec{len(made)}"),
                            presets_dir=str(tmp_path / "presets"))
        assert c.open()["ok"]
        made.append(c)
        return c

    yield make
    for c in made:
        c.shutdown()


def sweeps_until(ctrl, n):
    """Run auto sweeps until the latest id is at least *n*, then stop."""
    assert ctrl.start_sweep(mode="auto", level=0.0, time_per_div=1e-3)["ok"]
    wait_for(lambda: (ctrl.sweep.latest() is not None
                      and ctrl.sweep.latest().id >= n))
    assert ctrl.stop_sweep()["ok"]
    return ctrl.sweep_trace()


def one_single_sweep(ctrl):
    assert ctrl.start_sweep(mode="single", level=0.0, time_per_div=1e-3)["ok"]
    wait_for(lambda: not ctrl.sweep.running and ctrl.sweep.latest() is not None)
    return ctrl.sweep.latest().id


def daq_run(ctrl, files):
    result = ctrl.start_daq(bits=12, rate=100_000.0, files=files, name="run")
    assert result["ok"], result
    wait_for(lambda: not ctrl.daq.running, timeout=20.0)
    return ctrl.daq_status()["daq"]


# --------------------------------------------------------------------------
# the epoch
# --------------------------------------------------------------------------

def test_each_session_names_itself_and_keeps_the_name(make_ctrl):
    a = make_ctrl()
    st = a.status()
    sweep_epoch, daq_epoch = st["sweep"]["epoch"], st["daq"]["epoch"]
    assert sweep_epoch and daq_epoch
    one_single_sweep(a)
    daq_run(a, files=1)
    # The same in every answer that carries it, for the session's whole life.
    trace = a.sweep_trace()
    assert trace["state"]["epoch"] == trace["sweep"]["epoch"] == sweep_epoch
    pv = a.daq_preview()
    assert pv["state"]["epoch"] == pv["preview"]["epoch"] == daq_epoch
    assert a.status()["sweep"]["epoch"] == sweep_epoch
    # A new process is a new name.
    b = make_ctrl()
    assert b.status()["sweep"]["epoch"] != sweep_epoch
    assert b.status()["daq"]["epoch"] != daq_epoch


# --------------------------------------------------------------------------
# M2: a sweep cursor from before a restart
# --------------------------------------------------------------------------

def test_a_sweep_cursor_from_an_earlier_process_still_gets_the_new_sweep(make_ctrl):
    """The open page kept sweepId from the dead process. The new process
    numbers from 1, so 'newer than' that id hid every sweep until the new ids
    caught up (never, for a Single shot), while the indicator said Trig'd."""
    a = make_ctrl()
    old = sweeps_until(a, 6)
    # .get: on a server without epochs this fails at the sweep, not here
    stale, old_epoch = old["sweep"]["id"], old["state"].get("epoch")
    a.shutdown()

    b = make_ctrl()
    newest = one_single_sweep(b)
    assert newest < stale, "the premise: the new ids have not caught up"
    out = b.sweep_trace(since=stale)
    assert out["sweep"] is not None, "the new process's sweep was hidden"
    assert out["sweep"]["id"] == newest
    assert out["sweep"]["epoch"] == out["state"]["epoch"] != old_epoch
    # A client that is up to date still gets nothing new.
    assert b.sweep_trace(since=newest)["sweep"] is None
    assert b.sweep_trace(since=newest - 1)["sweep"]["id"] == newest


def test_a_stale_sweep_cursor_before_the_new_process_has_a_sweep(make_ctrl):
    a = make_ctrl()
    stale = sweeps_until(a, 3)["sweep"]["id"]
    a.shutdown()
    b = make_ctrl()
    out = b.sweep_trace(since=stale)
    assert out["sweep"] is None and out["state"]["last_id"] is None
    assert out["state"]["epoch"]


def test_the_bench_scripts_state_probe_measures_nothing(make_ctrl):
    """tools/rig_acceptance.py polls the sweep state every 2 ms beside the
    sweep thread it is timing. It used to ask sweep_trace with a since past
    every id for that, which now counts as a cursor from an earlier process:
    each call serialised the latest sweep and measured it."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "tools", "rig_acceptance.py")
    spec = importlib.util.spec_from_file_location("rig_acceptance", path)
    acc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acc)
    c = make_ctrl()
    sweeps_until(c, 3)
    latest = c.sweep.latest()
    latest._measured = None                   # as for a sweep nobody has read
    bench = acc.Bench(c, SimpleNamespace(quick=True, awg_max_vpp=2.0, big=False))
    st = bench.sweep_state()
    assert st["last_id"] == latest.id and st["indicator"] == "stop"
    assert latest._measured is None, "the state probe measured the sweep"


# --------------------------------------------------------------------------
# M1: a preview cursor across runs, and from before a restart
# --------------------------------------------------------------------------

def test_preview_cursor_across_runs(make_ctrl):
    """Poll as the page does, keeping its cursor through three runs: every
    run's files must show, the first of each only once it has landed."""
    c = make_ctrl()
    since, seen = -1, []
    for files in (2, 1, 2):
        assert c.start_daq(bits=12, rate=100_000.0, files=files, name="run")["ok"]
        got = []
        end = time.perf_counter() + 20.0
        while time.perf_counter() < end:
            running = c.daq.running
            pv = c.daq_preview(since=since)["preview"]
            if pv is not None:
                got.append(pv["index"])
                seen.append(pv["id"])
                since = pv["id"]
            if not running and pv is None:
                break
            time.sleep(0.005)
        assert got and got[-1] == files - 1, (files, got)
        if files == 1:
            assert got == [0], "the one-file run after a longer one must show"
    assert seen == sorted(set(seen)), "ids must strictly increase across runs"


def test_a_preview_cursor_from_an_earlier_process_still_gets_the_new_file(make_ctrl):
    """The dashboard's scope card keeps its cursor for ever and is not ours
    to change, so the server has to see that a cursor is from before."""
    a = make_ctrl()
    daq_run(a, files=3)
    seen = a.daq_preview()["preview"]
    assert seen["id"] == 3
    a.shutdown()

    b = make_ctrl()
    # Before the new process has written anything: nothing, and no error.
    assert b.daq_preview(since=seen["id"])["preview"] is None
    daq_run(b, files=1)
    pv = b.daq_preview(since=seen["id"])["preview"]
    assert pv is not None, "the new process's first file was hidden"
    assert pv["index"] == 0 and pv["id"] == 1
    assert pv["epoch"] != seen.get("epoch")
    assert b.daq_preview(since=pv["id"])["preview"] is None


def test_the_dashboards_own_requests_after_a_restart(make_ctrl):
    """The card's exact poll, over HTTP, with the cursor it kept."""
    a = make_ctrl()
    daq_run(a, files=2)
    stale = a.daq_preview()["preview"]["id"]
    a.shutdown()

    b = make_ctrl()
    with TestClient(webapp.create_app(b, manage_lifecycle=False)) as cl:
        r = cl.post("/api/daq-start", json={"preview": True, "rate": 100_000,
                                            "bits": 12, "files": 1,
                                            "name": "dash", "trigger": "off"})
        assert r.status_code == 200 and r.json()["ok"], r.text[:300]
        wait_for(lambda: not b.daq.running, timeout=20.0)
        body = cl.get(f"/api/daq-preview?since={stale}&max_points=400&kind=asd").json()
        assert body["ok"] and body["preview"] is not None
        pv = body["preview"]
        assert pv["file"] == "dash_0.h5"
        for key in ("id", "time", "spectrum", "average", "channels", "measurements"):
            assert key in pv
        assert body["state"]["epoch"] == pv["epoch"]
        st = cl.get("/api/status").json()
        assert st["daq"]["epoch"] == pv["epoch"] and st["sweep"]["epoch"]


def test_a_card_whose_cursor_equals_the_new_newest_id_still_learns_of_the_restart(make_ctrl):
    """The one case the server cannot settle: the card kept id 1, and the new
    process's newest is 1 too, which is also what an up-to-date client of this
    process sends. The card has to tell it from the epoch (the parent's
    dashboard.js patch), so that answer must carry the new one even though it
    carries no preview, and since=-1 must then give the file."""
    a = make_ctrl()
    daq_run(a, files=1)
    seen = a.daq_preview()
    stale, old_epoch = seen["preview"]["id"], seen["state"].get("epoch")
    a.shutdown()

    b = make_ctrl()
    daq_run(b, files=1)
    with TestClient(webapp.create_app(b, manage_lifecycle=False)) as cl:
        q = "max_points=400&kind=asd"
        body = cl.get(f"/api/daq-preview?since={stale}&{q}").json()
        assert body["ok"] and body["state"]["last_id"] == stale
        epoch = body["state"].get("epoch")
        assert epoch and epoch != old_epoch
        again = cl.get(f"/api/daq-preview?since=-1&{q}").json()
        assert again["preview"]["file"] == "run_0.h5"
        assert again["preview"]["epoch"] == epoch
