"""Loose ends found by the acceptance pass, each pinned where it was wrong.

* A DAQ folder given once stuck for every later run from any client, though
  omitting it is documented as "a new folder per run".
* A preview polled while the next file was being reduced divided n+1 files'
  PSD sum by n: the run average read 2x at n = 1.
* status() and siggen-info polled while open() ran found the identity and AWG
  caches empty and read them from the driver, beside open's SetChannel calls.
* A stream that ended by itself left its recording open, and the next stream
  was appended to that file, unmarked, without any channel it added.
* preset-load beside a preset-save of the same name read a half-written file.
* The stream loop paced itself with a 1 ms Event.wait, ~10-15 ms on Windows.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from picoscope_4824a import spectra                           # noqa: E402
from picoscope_4824a.controller import ScopeController        # noqa: E402
from picoscope_4824a.daq import Acquisition, DaqSession       # noqa: E402
from picoscope_4824a.sim import SimScope                      # noqa: E402
from test_status_truth import owned                           # noqa: E402,F401
from test_controller_races import wait_for                    # noqa: E402

pytest.importorskip("h5py")
pytest.importorskip("scipy.signal")


@pytest.fixture
def ctrl(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path / "rec"),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


def run_once(c, **kw):
    kw.setdefault("bits", 10)
    kw.setdefault("rate", 50_000.0)
    kw.setdefault("files", 1)
    out = c.start_daq(**kw)
    assert out["ok"], out
    assert wait_for(lambda: not c.daq.running, timeout=20.0)
    return c.daq_status()["daq"]


# --- the DAQ folder is per run ---------------------------------------------

def test_a_folder_given_once_is_not_used_by_later_runs(ctrl):
    first = run_once(ctrl, name="a", directory="dirX")
    assert os.path.basename(first["directory"]) == "dirX"
    # The page sends no folder when its box is empty; the dashboard never does.
    second = run_once(ctrl, name="b")
    assert os.path.basename(second["directory"]) != "dirX"
    assert os.path.basename(second["directory"]).startswith("b_")
    assert sorted(os.listdir(first["directory"])) == ["a_0.h5"]
    # A root name already in dirX is no reason to refuse a run that never
    # asked for dirX.
    third = run_once(ctrl, name="a")
    assert third["directory"] not in (first["directory"], second["directory"])
    plan = ctrl.plan_daq(bits=10, rate=50_000.0, files=1, name="a")
    assert plan["ok"] and plan["projection"]["config"]["directory"] is None
    # Other settings still carry over between runs.
    assert ctrl.daq.next_config().basename == "a"


def test_the_folder_still_applies_to_its_own_run(ctrl):
    state = run_once(ctrl, name="x", directory="mine", files=2)
    assert os.path.basename(state["directory"]) == "mine"
    assert state["config"]["directory"] == "mine"
    assert sorted(os.listdir(state["directory"])) == ["x_0.h5", "x_1.h5"]


# --- the run average is folded in one step ---------------------------------

def test_a_poll_during_the_next_reduce_sees_a_whole_average(tmp_path, monkeypatch):
    session = DaqSession(SimScope(), str(tmp_path))
    n, fs = 1 << 12, 1e5
    v = np.sin(2 * np.pi * 1000 * np.arange(n) / fs)
    cap = SimpleNamespace(volts={"A": v, "B": v})

    def acquisition(i):
        return Acquisition(index=i, path=str(tmp_path / f"r_{i}.h5"),
                           name=f"r_{i}.h5", t_host=0.0, fsamp=fs, n_samples=n,
                           triggered=None, mb=0.0, channels=["A", "B"])

    first = acquisition(0)
    session._reduce(first, cap)
    first.seq = 1
    session._latest = first

    seen = []
    real = spectra.welch_psd

    def poll_between_channels(*a, **k):
        out = real(*a, **k)
        seen.append(session.payload(since=-1, max_points=200, kind="psd")["preview"])
        return out

    monkeypatch.setattr(spectra, "welch_psd", poll_between_channels)
    session._reduce(acquisition(1), cap)
    assert len(seen) == 2
    for pv in seen:                      # every file is the same sine
        for label in ("A", "B"):
            ratio = max(pv["average"][label]["max"]) / max(pv["spectrum"][label]["max"])
            assert ratio == pytest.approx(1.0, rel=1e-9), (pv["average_n"], label, ratio)
    assert session.state()["average_n"] == 2


# --- open fills the caches before anyone else reads them -------------------

def test_status_polled_while_opening_never_calls_the_driver(owned):
    c, drv = owned()
    assert c.close()["ok"]
    drv.setchannel_s = 0.02              # open's eight SetChannel calls: 160 ms
    stop = threading.Event()
    answers = []

    def poller():
        while not stop.is_set():
            answers.append(c.status().get("identity"))
            answers.append(c.siggen_info())
            time.sleep(0.005)

    start = len(drv.log)
    t = threading.Thread(target=poller, name="http-poller")
    t.start()
    try:
        time.sleep(0.03)
        assert c.open()["ok"]
        time.sleep(0.03)
    finally:
        stop.set()
        t.join(5.0)
    assert [call for th, call in drv.log[start:] if th == "http-poller"] == []
    assert not [o for o in drv.overlaps if "http-poller" in (o[0], o[2])]
    # And it still answered: nothing while closed, the identity once open.
    assert any(a and a.get("serial") == "FAKE/4" for a in answers[::2])
    assert any(a.get("ok") and a["siggen"]["arbitrary"]["buffer_max"] == 16384
               for a in answers[1::2])


# --- a stream that ends itself ends its recording ---------------------------

def test_a_stream_that_ended_itself_does_not_record_into_the_next(ctrl):
    # The recorder now ends itself within ~0.2 s of its stream (see
    # test_acceptance_round2); this pins start-stream's backstop for a start
    # inside that window, so the recorder is kept from noticing.
    ctrl.recorder._stream_ended = lambda: False
    assert ctrl.start_stream(rate=1e5)["ok"]
    rec = ctrl.start_recording(name="orph", format="hdf5")
    assert rec["ok"], rec
    first = rec["recording"]["path"]
    assert wait_for(lambda: ctrl.recorder.state()["chunks_written"] > 0, timeout=5.0)
    real = ctrl.scope.poll_streaming
    ctrl.scope.poll_streaming = lambda cb: 0x3          # the unit stops answering
    assert wait_for(lambda: not ctrl.session.running, timeout=10.0)
    ctrl.scope.poll_streaming = real

    assert ctrl.set_channel("B", enabled=True)["ok"]
    again = ctrl.start_stream(rate=1e5)
    assert again["ok"], again
    assert "recording was closed" in again["stream"]["warning"]
    assert again["recording"]["path"] == first
    assert not ctrl.recorder.recording
    written = ctrl.recorder.state()["chunks_written"]
    time.sleep(0.3)
    assert ctrl.recorder.state()["chunks_written"] == written   # nothing appended
    assert ctrl.stop_stream()["ok"]


# --- presets are read and written whole ------------------------------------

def test_preset_load_beside_a_save_of_the_same_name(ctrl):
    assert ctrl.save_preset(name="p")["ok"]
    stop = threading.Event()

    def saver():
        while not stop.is_set():
            ctrl.save_preset(name="p")

    t = threading.Thread(target=saver)
    t.start()
    failed = []
    try:
        for _ in range(400):
            r = ctrl.load_preset(name="p")
            if not r["ok"]:
                failed.append(r["error"])
    finally:
        stop.set()
        t.join(10.0)
    assert failed == [], failed[:3]
    assert not [f for f in os.listdir(ctrl.presets_dir) if f.endswith(".part")]


# --- the stream loop's pacing -----------------------------------------------

def test_the_stream_loop_polls_near_a_kilohertz(ctrl):
    polls = [0]
    real = ctrl.scope.poll_streaming

    def counted(cb):
        polls[0] += 1
        return real(cb)

    ctrl.scope.poll_streaming = counted
    assert ctrl.start_stream(rate=1e4)["ok"]
    try:
        time.sleep(0.3)
        before, t0 = polls[0], time.perf_counter()
        time.sleep(1.0)
        rate = (polls[0] - before) / (time.perf_counter() - t0)
    finally:
        assert ctrl.stop_stream()["ok"]
    # 1 ms of sleep per turn; a 1 ms Event.wait gave ~70-100 on Windows.
    assert rate > 200, rate


# --- the CLI against a server that lacks a command --------------------------

def test_the_cli_names_a_command_an_older_server_lacks():
    """The new CLI against an older server: sweep-run is a 404 there, and the
    router's bare {"detail": "Not Found"} printed as 'error: failed'."""
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from picoscope_4824a import cli, registry

    class Old(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.dumps({"detail": "Not Found"}).encode()
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Old)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        out = cli._call_server(url, registry.by_name("sweep-run"), {"mode": "auto"})
    finally:
        server.shutdown()
        server.server_close()
    assert out["ok"] is False
    assert out["error_type"] == "HTTPError" and out["command"] == "sweep-run"
    assert "404" in out["error"] and "no 'sweep-run' command" in out["error"]


# --- the DAQ rails note names the offset that widened the rails -------------

def test_the_rails_note_blames_only_the_offset_that_widened_the_rails():
    from picoscope_4824a import usphere_h5
    ranges = {"A": 1.0, "B": 0.5, "C": 2.0, "D": 0.01, "E": 0.1}
    offsets = {"A": 0.2, "C": -0.5, "E": 0.25}
    lo, hi, note = usphere_h5.rails_for(ranges, offsets)
    assert (lo, hi) == (-2.5, 2.5)
    # A's and E's windows fit inside ±2 V: only C's offset widened the rails.
    assert note.startswith("analogue offset on C:"), note
    # B and D lose to the ±2 V rails with every offset at 0 too.
    assert "set that offset to 0 to avoid it" not in note
    assert "with that offset at 0 the rails are ±2 V" in note, note
    # One range for all: the offsets are the whole cost. Each one past ±1 V
    # widens the rails, so both are named.
    _, _, note = usphere_h5.rails_for({"A": 1.0, "B": 1.0, "C": 1.0},
                                      {"A": 0.5, "B": -0.1})
    assert note.startswith("analogue offset on A, B:"), note
    assert note.endswith("set those offsets to 0 to avoid it."), note
