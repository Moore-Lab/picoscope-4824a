"""Saving the sweep that is on screen, and saving it as it was taken.

While the scope runs, the page shows a sweep up to ~130 ms old and the server
has usually taken several more since: sweep-save names the sweep by id, from
a small ring of recent ones, and refuses one it no longer holds rather than
writing another. Two saves of one sweep (a double click) give one file, not
an h5py error. The file says what the screen said: t = 0 where the screen
puts it, when the sweep was taken, and (in a CSV too) how it was triggered.

Against the simulator; no scope needed.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from datetime import datetime

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

h5py = pytest.importorskip("h5py")

from picoscope_4824a import registry                             # noqa: E402
from picoscope_4824a import sweep as sweep_mod                   # noqa: E402
from picoscope_4824a.controller import ScopeController          # noqa: E402
from picoscope_4824a.scope import Capture                        # noqa: E402
from picoscope_4824a.ps4000a import Channel                      # noqa: E402
from picoscope_4824a.sim import SimScope                         # noqa: E402
from picoscope_4824a.sweep import Sweep, SweepConfig, SweepPlan, SweepSession  # noqa: E402


def wait_for(predicate, timeout=5.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if predicate():
            return True
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


@pytest.fixture
def ctrl(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


def latest_id(ctrl):
    sw = ctrl.sweep.latest()
    return sw.id if sw else 0


def one_stopped_sweep(ctrl, **settings):
    before = latest_id(ctrl)
    assert ctrl.start_sweep(**settings)["ok"]
    try:
        wait_for(lambda: latest_id(ctrl) > before)
    finally:
        assert ctrl.stop_sweep()["ok"]
    return ctrl.sweep_trace()["sweep"]


def csv_head(path):
    """The '# key=value …' line as a dict, and the column names."""
    with open(path, encoding="utf-8") as fh:
        info, names = fh.readline().rstrip("\n"), fh.readline().rstrip("\n")
    assert info.startswith("# "), info
    pairs = dict(tok.split("=", 1) for tok in info[2:].split(" "))
    return pairs, names.split(",")


# --------------------------------------------------------------------------
# M5: the sweep on screen, not the newest
# --------------------------------------------------------------------------

def test_save_sweep_by_id_while_the_scope_runs(ctrl):
    assert ctrl.start_sweep(mode="auto", level=0.0, time_per_div=1e-3)["ok"]
    wait_for(lambda: latest_id(ctrl) >= 3)
    shown = ctrl.sweep_trace()["sweep"]          # what a page would draw
    k = shown["id"]
    wait_for(lambda: latest_id(ctrl) >= k + 5)   # the server moves on
    out = ctrl.save_sweep(name="pick", sweep_id=k, epoch=shown["epoch"])
    assert out["ok"], out
    assert out["sweep_id"] == k and out["saved"].endswith(f"_{k}.h5")
    held = ctrl.sweep.held(k).capture
    with h5py.File(out["saved"], "r") as f:
        assert int(f.attrs["sweep_id"]) == k
        assert np.array_equal(f["A"][...], held.counts["A"])
    # -1 (the default) is still "the latest".
    assert ctrl.save_sweep(name="last")["sweep_id"] > k


def test_a_sweep_no_longer_held_is_refused_not_swapped(ctrl, monkeypatch):
    monkeypatch.setattr(sweep_mod, "RECENT_SWEEPS", 4, raising=False)
    assert ctrl.start_sweep(mode="none", time_per_div=1e-3)["ok"]
    wait_for(lambda: latest_id(ctrl) >= 8)
    out = ctrl.save_sweep(sweep_id=1)
    assert out["ok"] is False
    assert "sweep 1 is no longer held" in out["error"], out
    assert "stop the scope and save" in out["error"], out
    out = ctrl.save_sweep(sweep_id=10 ** 6)
    assert out["ok"] is False and "no sweep 1000000" in out["error"], out
    assert not os.listdir(ctrl.recordings_dir), "nothing written"


def test_a_sweep_from_an_earlier_server_process_is_refused(ctrl):
    shown = one_stopped_sweep(ctrl, mode="none")
    out = ctrl.save_sweep(sweep_id=shown["id"], epoch="an-earlier-process")
    assert out["ok"] is False and "earlier server process" in out["error"], out
    out = ctrl.save_sweep(sweep_id=shown["id"], epoch=shown["epoch"])
    assert out["ok"] and out["sweep_id"] == shown["id"], out


def _fake_sweep(i, n_bytes):
    n = n_bytes // 6                            # int16 counts + float32 volts
    cap = Capture([Channel.A], {"A": np.zeros(n, np.int16)},
                  {"A": np.zeros(n, np.float32)}, 1000.0, n)
    plan = SweepPlan(0, 1000.0, n, 0, ("A",), 1e-3)
    return Sweep(i, cap, SweepConfig(), plan, {"A": 5.0}, 0.0)


def test_the_ring_is_bounded_by_count_and_by_memory():
    sess = SweepSession(SimScope())
    for i in range(1, 300):                     # small: the count binds
        sess._hold(_fake_sweep(i, 6000))
    assert [s.id for s in sess._recent][-1] == 299
    assert len(sess._recent) == sweep_mod.RECENT_SWEEPS
    big = sweep_mod.RECENT_BYTES // 3 + 6       # three of these overflow it
    for i in range(300, 310):
        sess._hold(_fake_sweep(i, big))
    assert len(sess._recent) == 2
    assert sess._recent_bytes == sum(s.nbytes for s in sess._recent)
    huge = sweep_mod.RECENT_BYTES + 6           # each alone is past the bound,
    for i in range(310, 315):                   # but the newest two stay
        sess._hold(_fake_sweep(i, huge))
    assert [s.id for s in sess._recent] == [313, 314]


def test_the_help_states_the_ring_size():
    param = {p.name: p for p in registry.by_name("sweep-save").params}["sweep_id"]
    assert f"last {sweep_mod.RECENT_SWEEPS} sweeps" in param.help


def test_save_by_id_over_http(ctrl):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from picoscope_4824a import webapp
    shown = one_stopped_sweep(ctrl, mode="none")
    with TestClient(webapp.create_app(ctrl, manage_lifecycle=False),
                    raise_server_exceptions=False) as cl:
        # What the page sends.
        r = cl.post("/api/sweep-save", json={"name": "sweep", "sweep_id": shown["id"],
                                             "epoch": shown["epoch"]})
        assert r.status_code == 200 and r.json()["ok"], r.text
        assert r.json()["sweep_id"] == shown["id"]
        # The dashboard and older pages send only a name: the latest.
        r = cl.post("/api/sweep-save", json={"name": "sweep"})
        assert r.json()["ok"] and r.json()["sweep_id"] == shown["id"], r.text


# --------------------------------------------------------------------------
# m26: two saves of one sweep
# --------------------------------------------------------------------------

def test_concurrent_saves_of_one_sweep_both_succeed(ctrl):
    one_stopped_sweep(ctrl, mode="none", time_per_div=1e-3, samples=65536)
    for _ in range(10):
        gate = threading.Barrier(2)
        results = []

        def save():
            gate.wait()
            results.append(ctrl.save_sweep(name="sweep"))

        threads = [threading.Thread(target=save) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert all(r["ok"] for r in results), results
        paths = {r["saved"] for r in results}
        assert len(paths) == 1, paths
        path = paths.pop()
        with h5py.File(path, "r") as f:
            assert f["A"].shape == (ctrl.sweep.latest().capture.n_samples,)
        os.remove(path)                         # so the next round writes again
    assert not [n for n in os.listdir(ctrl.recordings_dir) if n.endswith(".part")]


def test_a_failed_write_leaves_no_file_under_the_name(ctrl, monkeypatch):
    one_stopped_sweep(ctrl, mode="none")

    def half_then_fail(fname, *a, **kw):
        with open(fname, "w") as fh:
            fh.write("time_s,A_volts\n0.0,")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savetxt", half_then_fail)
    out = ctrl.save_sweep(name="t", format="csv")
    assert out["ok"] is False and "disk full" in out["error"], out
    assert os.listdir(ctrl.recordings_dir) == [], "no partial file left"
    monkeypatch.undo()
    # Which is what lets a retry write it, rather than take the stub for done.
    out = ctrl.save_sweep(name="t", format="csv")
    assert out["ok"] and np.loadtxt(out["saved"], delimiter=",", skiprows=2).size


# --------------------------------------------------------------------------
# m27: the file says what the screen said
# --------------------------------------------------------------------------

@pytest.mark.parametrize("position", [50.0, 25.0])
def test_a_free_run_save_puts_t0_where_the_screen_does(ctrl, position):
    shown = one_stopped_sweep(ctrl, mode="none", position=position)
    assert shown["status"] == "free-run" and shown["t_start_s"] < 0

    h5 = ctrl.save_sweep(name="fr")
    with h5py.File(h5["saved"], "r") as f:
        t0 = ((0 - int(f.attrs["reference_index"]))
              * float(f.attrs["interval_ns"]) * 1e-9)
        assert "reference_index" in f.attrs["time_formula"]
    assert t0 == pytest.approx(shown["t_start_s"], abs=1e-12)

    csv = ctrl.save_sweep(name="fr", format="csv")
    info, names = csv_head(csv["saved"])
    assert names[0] == "time_from_reference_s", names
    assert info["status"] == "free-run" and info["triggered"] == "none"
    data = np.loadtxt(csv["saved"], delimiter=",", skiprows=2)
    assert data[0, 0] == pytest.approx(shown["t_start_s"], abs=1e-12)
    assert data[-1, 0] == pytest.approx(shown["t_end_s"], abs=1e-12)


def test_captured_iso_is_when_the_sweep_was_taken(ctrl):
    one_stopped_sweep(ctrl, mode="single", level=0.5)
    sw = ctrl.sweep.latest()
    sw.t_host -= 3600.0                         # taken an hour before the save
    out = ctrl.save_sweep(name="old")
    with h5py.File(out["saved"], "r") as f:
        captured, saved = f.attrs["captured_iso"], f.attrs["saved_iso"]
        assert float(f.attrs["captured_unix"]) == sw.t_host
    assert captured == datetime.fromtimestamp(sw.t_host).isoformat(
        timespec="milliseconds")
    gap = datetime.fromisoformat(saved) - datetime.fromisoformat(captured)
    assert 3590 < gap.total_seconds() < 3700
    info, _ = csv_head(ctrl.save_sweep(name="old", format="csv")["saved"])
    assert info["captured_iso"] == captured


def test_a_quick_save_is_not_dated_before_its_capture(ctrl, monkeypatch):
    # Saved 0.25 s after a capture at half past a second: saved_iso cut to the
    # second read 0.5 s *before* the capture.
    import picoscope_4824a.controller as controller_mod
    one_stopped_sweep(ctrl, mode="single", level=0.5)
    sw = ctrl.sweep.latest()
    sw.t_host = float(int(time.time())) + 0.5

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(sw.t_host + 0.25, tz)

    monkeypatch.setattr(controller_mod, "datetime", Clock)
    with h5py.File(ctrl.save_sweep(name="quick")["saved"], "r") as f:
        captured, saved = f.attrs["captured_iso"], f.attrs["saved_iso"]
    info, _ = csv_head(ctrl.save_sweep(name="quick", format="csv")["saved"])
    assert (info["captured_iso"], info["saved_iso"]) == (captured, saved)
    gap = datetime.fromisoformat(saved) - datetime.fromisoformat(captured)
    assert gap.total_seconds() == pytest.approx(0.25, abs=1e-3), (captured, saved)


def test_a_csv_says_how_its_sweep_was_triggered(ctrl):
    # The level is out of the tone's reach: every sweep comes off the timer.
    shown = one_stopped_sweep(ctrl, mode="auto", level=4.0, auto_ms=50)
    assert shown["status"] == "auto"
    out = ctrl.save_sweep(name="auto", format="csv")
    info, names = csv_head(out["saved"])
    assert names == ["time_from_reference_s", "A_volts"], names
    assert info["status"] == "auto" and info["triggered"] == "false"
    assert info["mode"] == "auto" and info["trigger_source"] == "A"
    assert float(info["trigger_level_volts"]) == 4.0
    assert float(info["A_range_volts"]) == 5.0 and info["A_overflow"] == "false"
    assert int(info["sweep_id"]) == out["sweep_id"]

    # A real trigger, and only then, is time from the trigger.
    one_stopped_sweep(ctrl, mode="single", level=0.5)
    info, names = csv_head(ctrl.save_sweep(name="trig", format="csv")["saved"])
    assert info["status"] == "triggered" and names[0] == "time_from_trigger_s"

    pd = pytest.importorskip("pandas")
    df = pd.read_csv(out["saved"], comment="#")
    assert list(df.columns) == ["time_from_reference_s", "A_volts"]
    assert all(dt.kind == "f" for dt in df.dtypes), df.dtypes
