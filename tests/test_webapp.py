"""The HTTP surface: what a request may carry, and that every answer is JSON.

The page, the dashboard's scope card, the CLI and scripts written against
``/describe`` all reach the controller through :func:`webapp._coerce`, and all
branch on ``{ok, error, error_type}``. These pin that a value which cannot be
what its parameter declares is refused there, naming the parameter, before
anything changes; that a typo'd key is refused rather than dropped; and that
the requests the page and the dashboard actually send still go through.

Against the simulator; no scope needed.
"""

from __future__ import annotations

import math
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient                       # noqa: E402

from picoscope_4824a import webapp                              # noqa: E402
from picoscope_4824a.controller import ScopeController          # noqa: E402
from picoscope_4824a.ps4000a import Channel                     # noqa: E402


@pytest.fixture
def ctrl(tmp_path):
    c = ScopeController(simulate=True, recordings_dir=str(tmp_path / "rec"),
                        presets_dir=str(tmp_path / "presets"))
    assert c.open()["ok"]
    yield c
    c.shutdown()


@pytest.fixture
def client(ctrl):
    # Server errors come back as responses, as a browser would see them,
    # rather than being re-raised into the test.
    with TestClient(webapp.create_app(ctrl, manage_lifecycle=False),
                    raise_server_exceptions=False) as cl:
        yield cl


def refused(resp, param):
    """A JSON 400 that names *param*."""
    assert resp.status_code == 400, (resp.status_code, resp.text[:200])
    body = resp.json()                       # a plain-text 500 fails here
    assert body["ok"] is False and body["error_type"]
    assert param in body["error"], body
    return body


# --------------------------------------------------------------------------
# values that cannot be what the parameter declares
# --------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["inf", "-inf", "1e999", "nan"])
def test_a_non_finite_int_is_a_json_400_naming_it(ctrl, client, value):
    """inf on an int parameter used to escape _coerce as an OverflowError: a
    plain-text 500 that no caller can parse."""
    before = ctrl.sweep.config
    refused(client.post("/api/sweep-set", json={"samples": value}), "samples")
    refused(client.get(f"/api/sweep-trace?since={value}"), "since")
    refused(client.get(f"/api/daq-preview?max_points={value}"), "max_points")
    assert ctrl.sweep.config == before


@pytest.mark.parametrize("raw", ['{"samples": Infinity}', '{"samples": 1e999}'])
def test_a_json_infinity_literal_is_refused_too(ctrl, client, raw):
    before = ctrl.sweep.config
    refused(client.post("/api/sweep-set", content=raw.encode(),
                        headers={"Content-Type": "application/json"}), "samples")
    assert ctrl.sweep.config == before


@pytest.mark.parametrize("body, param", [
    ({"samples": 2000.5}, "samples"),       # was truncated to 2000
    ({"auto_ms": 32767.9}, "auto_ms"),      # was truncated to 32767
    ({"level": True}, "level"),             # was 1 V
    ({"level": "0.5V"}, "level"),
    ({"level": [1, 2]}, "level"),
])
def test_wrong_kinds_of_number_are_refused(ctrl, client, body, param):
    before = ctrl.sweep.config
    refused(client.post("/api/sweep-set", json=body), param)
    assert ctrl.sweep.config == before


def test_a_bool_that_is_not_true_or_false_is_refused(ctrl, client):
    """'ture' used to read as false, which switched the channel off."""
    refused(client.post("/api/channel-set",
                        json={"channel": "A", "enabled": "ture"}), "enabled")
    assert ctrl.scope.channels[Channel.A].enabled


def test_numbers_the_old_coercion_accepted_still_go_through(ctrl, client):
    for body, field, want in (({"samples": "1e5"}, "samples", 100000),
                              ({"samples": 4000.0}, "samples", 4000),
                              ({"samples": "2500"}, "samples", 2500),
                              ({"level": "0.25"}, "level", 0.25),
                              ({"level": 1}, "level", 1.0)):
        resp = client.post("/api/sweep-set", json=body)
        assert resp.status_code == 200, resp.text
        assert resp.json()["sweep"]["config"][field] == want


# --------------------------------------------------------------------------
# keys that are not parameters
# --------------------------------------------------------------------------

def test_a_typo_on_sweep_start_refuses_rather_than_free_running(ctrl, client):
    """{"mdoe": "single"} used to start a free-running Auto scope at 0 V."""
    body = refused(client.post("/api/sweep-start",
                               json={"mdoe": "single", "trigger_level": 0.3}),
                   "mdoe")
    assert "'mode'" in body["error"], "suggest the closest name"
    assert body["param"] == "mdoe" and body["error_type"] == "TypeError"
    assert not ctrl.sweep.running


def test_a_typo_on_sweep_set_changes_nothing(ctrl, client):
    level = ctrl.sweep.config.level
    body = refused(client.post("/api/sweep-set", json={"levle": 0.7}), "levle")
    assert "did you mean 'level'" in body["error"]
    assert ctrl.sweep.config.level == level


def test_a_key_with_no_value_is_skipped_known_or_not(client):
    """None means "not given": dropping it is what a known key does too."""
    assert client.post("/api/sweep-set", json={"levle": None}).status_code == 200
    assert client.post("/api/sweep-set", json={"level": ""}).status_code == 200


def test_a_command_with_no_parameters_says_so(client):
    body = refused(client.post("/api/daq-stop", json={"now": True}), "now")
    assert "takes no parameters" in body["error"]


def test_read_only_routes_still_ignore_unknown_query_keys(client):
    """A GET is always safe; a stray query key cannot change anything."""
    resp = client.get("/api/status?bogus=1")
    assert resp.status_code == 200 and resp.json()["ok"]


# --------------------------------------------------------------------------
# every answer is JSON
# --------------------------------------------------------------------------

def test_an_unexpected_server_error_is_still_json(tmp_path):
    ctrl = ScopeController(simulate=True, recordings_dir=str(tmp_path))

    def boom():
        raise RuntimeError("boom")

    ctrl.ping = boom                        # bound by create_app, unwrapped
    with TestClient(webapp.create_app(ctrl, manage_lifecycle=False),
                    raise_server_exceptions=False) as cl:
        resp = cl.get("/api/ping")
    assert resp.status_code == 500
    assert resp.json() == {"ok": False, "error": "boom", "error_type": "RuntimeError"}


def test_a_body_that_is_not_an_object_is_answered_in_the_same_shape(client):
    for raw in ("[1, 2]", "level=0.5"):
        resp = client.post("/api/sweep-set", content=raw.encode(),
                           headers={"Content-Type": "application/json"})
        assert resp.status_code == 422
        body = resp.json()
        assert body["ok"] is False and body["error"] and body["detail"]


def test_a_nan_offset_is_refused_and_status_stays_up(ctrl, client):
    """A NaN offset used to be stored; then channel-set, channels and status
    all answered with a plain-text 500 until someone reset it, and the page's
    and the dashboard's status polls went blind."""
    refused(client.post("/api/channel-set", json={"channel": "A", "offset": "nan"}),
            "offset")
    assert ctrl.scope.channels[Channel.A].analogue_offset == 0.0
    assert client.get("/api/status").status_code == 200
    assert client.get("/api/channels").status_code == 200


def test_one_non_finite_value_cannot_blind_status(ctrl, client):
    """The backstop: a NaN that gets in some other way goes out as null."""
    ctrl.scope.channels[Channel.B].analogue_offset = math.nan
    resp = client.get("/api/status")
    assert resp.status_code == 200, resp.text[:200]
    chans = client.get("/api/channels").json()["channels"]
    assert [c["analogue_offset"] for c in chans if c["channel"] == "B"] == [None]


# --------------------------------------------------------------------------
# the trace a client can ask for
# --------------------------------------------------------------------------

def test_sweep_trace_bins_are_capped(ctrl, client):
    """max_points=10**9 used to return every sample, twice over: 8 channels of
    a 10^6-sample sweep was a 166 MB document and seconds of a stalled
    process. The page asks for at most 4000."""
    MAX_TRACE_BINS = 8192                   # the cap sweep-trace documents
    for ch in "BC":
        assert ctrl.set_channel(ch, True)["ok"]
    assert ctrl.start_sweep(mode="none", samples=100_000, time_per_div=1e-3)["ok"]
    end = time.perf_counter() + 10
    while ctrl.sweep.latest() is None and time.perf_counter() < end:
        time.sleep(0.01)
    ctrl.stop_sweep()
    assert ctrl.sweep.latest().capture.n_samples > MAX_TRACE_BINS
    resp = client.get(f"/api/sweep-trace?max_points={10 ** 9}")
    sweep = resp.json()["sweep"]
    assert sweep["bins"] == MAX_TRACE_BINS
    assert all(len(t["min"]) == MAX_TRACE_BINS for t in sweep["traces"].values())
    assert len(resp.content) < 3e6


# --------------------------------------------------------------------------
# what the page and the dashboard send must keep working
# --------------------------------------------------------------------------

def wait_for(predicate, timeout=20.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if predicate():
            return True
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


def test_every_request_the_page_and_the_dashboard_send_is_accepted(ctrl, client):
    """Unknown keys on a mutating route are an error now, so pin the keys the
    page (static/scope.js) and the xsphere-daq dashboard's scope card send,
    with the kinds of value they send them as."""
    def ok(resp):
        assert resp.status_code == 200, (resp.request.url, resp.text[:300])
        body = resp.json()
        assert body["ok"], body
        return body

    # --- the dashboard's scope card (xsphere_daq/static/dashboard.js)
    ok(client.get("/api/status"))
    for ch in "AB":
        ok(client.post("/api/channel-set", json={
            "channel": ch, "enabled": True, "range": "R_5V", "coupling": "DC",
            "offset": 0}))
    plan = ok(client.get("/api/daq-plan", params={
        "rate": "10000", "bits": "10", "files": "1", "name": "dash",
        "trigger": "auto", "source": "A", "direction": "RISING", "level": "0.1"}))
    pr = plan["projection"]
    for key in ("bytes_per_file", "total_seconds", "total_bytes", "free_bytes",
                "warnings"):
        assert key in pr, key
    for key in ("actual_rate_hz", "channels", "duration_s", "rails_note"):
        assert key in pr["plan"], key
    ok(client.post("/api/daq-start", json={
        "preview": True, "rate": 10000, "bits": 10, "files": 1, "name": "dash",
        "trigger": "off"}))
    wait_for(lambda: not ctrl.daq.active)
    prev = ok(client.get("/api/daq-preview?since=-1&max_points=1200&kind=asd"))
    for key in ("id", "time", "spectrum", "average", "channels", "measurements"):
        assert key in prev["preview"], key
    assert "state" in prev
    ok(client.post("/api/daq-stop", json={}))

    # --- the page (static/scope.js)
    ok(client.post("/api/channel-set", json={
        "channel": "A", "enabled": True, "range": "R_5V", "coupling": "DC"}))
    ok(client.get("/api/daq-plan", params={
        "bits": "10", "rate": "10000", "files": "2", "name": "run",
        "trigger": "off", "source": "A", "direction": "RISING", "level": "0",
        "pretrigger": "0", "directory": "page-run"}))
    ok(client.post("/api/daq-start", json={
        "bits": 10, "rate": 10000, "files": 1, "name": "run", "trigger": "off",
        "source": "A", "direction": "RISING", "level": 0, "pretrigger": 0,
        "directory": "page-run"}))
    wait_for(lambda: not ctrl.daq.active)
    ok(client.get("/api/daq-preview", params={"since": "-1", "max_points": "1200"}))
    ok(client.post("/api/daq-stop", json={}))

    ok(client.post("/api/sweep-start", json={"mode": "auto"}))
    for change in ({"level": 0.1}, {"position": 25}, {"mode": "normal"},
                   {"source": "A"}, {"direction": "FALLING"}, {"auto_ms": 0},
                   {"time_per_div": 0.001}, {"samples": 2000}, {"mode": "auto"}):
        ok(client.post("/api/sweep-set", json=change))
    wait_for(lambda: ctrl.sweep.latest() is not None)
    ok(client.get("/api/sweep-trace", params={"since": "-1", "max_points": "900"}))
    ok(client.post("/api/sweep-set", json={"mode": "single"}))
    ok(client.post("/api/sweep-stop", json={}))
    saved = ok(client.post("/api/sweep-save", json={"name": "sweep"}))
    assert os.path.isfile(saved["saved"])

    ok(client.post("/api/siggen", json={"wave": "SINE", "frequency": 1000,
                                        "amplitude": 1, "offset": 0}))
    ok(client.post("/api/siggen-off", json={}))
    ok(client.post("/api/stream-stop", json={}))

    listing = ok(client.get("/api/files", params={"dir": ""}))
    run = ok(client.get("/api/files", params={"dir": "page-run"}))
    h5 = [f["path"] for f in run.get("files", [])]
    assert h5, (listing, run)
    common = {"paths": h5[0], "channels": "A", "max_points": "1200"}
    ok(client.get("/api/file-waveform", params=common))
    ok(client.get("/api/file-waveform", params={**common, "f_low": "10",
                                                "f_high": "1000", "order": "3"}))
    ok(client.get("/api/file-spectrum", params={**common, "kind": "asd",
                                                "nperseg_bits": "8"}))
    ok(client.get("/api/file-spectrum", params={
        "dir": "page-run", "kind": "asd", "nperseg_bits": "8", "average": "true",
        "max_points": "1200"}))

    ok(client.post("/api/close", json={}))
    ok(client.post("/api/open", json={}))
