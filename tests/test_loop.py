"""The shared acquisition thread, with no device involved.

:class:`~picoscope_4824a.loop.AcquisitionLoop` is what keeps a capture
releasable, lets device changes land between captures, and makes stop
reliable. Both the scope's sweeps and DAQ runs depend on it, so it is tested
on its own here against a stand-in whose "capture" simply waits until it is
interrupted — the behaviour of a trigger that never comes, which is the case
every one of these guarantees exists for.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from picoscope_4824a.loop import AcquisitionLoop          # noqa: E402


class WaitingLoop(AcquisitionLoop):
    """A loop whose capture never finishes on its own."""

    thread_name = "test-loop"

    def __init__(self):
        super().__init__(scope=None)
        self.passes = 0
        self.hook = None                      # called after each drain

    def start(self):
        with self._lock:
            self._start_thread()

    def _drain_calls(self):
        super()._drain_calls()
        if self.hook is not None:
            self.hook()

    def _work(self):
        for _ in self.iterations():
            self.passes += 1
            while not self._interrupt.is_set() and not self._stopping.is_set():
                time.sleep(0.002)


@pytest.fixture
def loop():
    lp = WaitingLoop()
    yield lp
    lp.stop(timeout_s=2.0)


def test_work_queued_during_a_capture_runs_promptly(loop):
    loop.start()
    time.sleep(0.1)
    t = time.perf_counter()
    assert loop.run_on_loop(lambda: "done", timeout_s=2.0) == "done"
    assert time.perf_counter() - t < 0.5


def test_work_queued_at_the_drain_boundary_is_not_lost(loop):
    """The race the guard in iterations() exists for.

    A call that arrives between the drain and the interrupt being cleared
    would have its wakeup cleared with it, and the next capture — which may
    wait for ever — would strand the caller behind it. Injected exactly there
    rather than hoped for: the window is microseconds wide.
    """
    queued = threading.Event()
    result = []

    def inject_once():
        if queued.is_set():
            return
        queued.set()
        # Another thread, so it takes the lock after this drain returns.
        t = threading.Thread(
            target=lambda: result.append(loop.run_on_loop(lambda: 42, timeout_s=2.0)),
            daemon=True)
        t.start()
        time.sleep(0.05)              # let it append and set the interrupt

    loop.hook = inject_once
    loop.start()
    deadline = time.perf_counter() + 3.0
    while not result and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert result == [42], "a call queued at the drain boundary was swallowed"


def test_results_and_errors_come_back_to_the_caller(loop):
    loop.start()
    time.sleep(0.05)
    assert loop.run_on_loop(lambda: 6 * 7, timeout_s=2.0) == 42

    def boom():
        raise ValueError("no")

    with pytest.raises(ValueError, match="no"):
        loop.run_on_loop(boom, timeout_s=2.0)
    assert loop.running, "a failing call must not take the loop down with it"


def test_calls_run_inline_when_the_loop_is_not_running(loop):
    assert not loop.running
    assert loop.run_on_loop(lambda: "inline", timeout_s=0.1) == "inline"


def test_a_call_racing_the_stop_still_runs(loop):
    """Queued as the loop exits: it runs in the teardown rather than timing out,
    because by then the device is idle and the caller is still waiting."""
    loop.start()
    time.sleep(0.05)
    done = []

    def late():
        done.append(loop.run_on_loop(lambda: "late", timeout_s=3.0))

    t = threading.Thread(target=late, daemon=True)
    t.start()
    loop.stop(timeout_s=2.0)
    t.join(timeout=3.0)
    assert done == ["late"]


def test_stop_releases_a_capture_that_would_wait_for_ever(loop):
    loop.start()
    time.sleep(0.1)
    t = time.perf_counter()
    assert loop.stop(timeout_s=2.0) is True
    assert time.perf_counter() - t < 0.5
    assert not loop.running


def test_stop_is_safe_before_starting_and_twice(loop):
    assert loop.stop() is True
    loop.start()
    time.sleep(0.05)
    assert loop.stop(timeout_s=2.0) is True
    assert loop.stop(timeout_s=2.0) is True


def test_a_crash_in_the_body_still_closes_the_loop_down():
    class Exploding(AcquisitionLoop):
        thread_name = "test-boom"

        def _work(self):
            raise RuntimeError("bang")

    lp = Exploding(scope=None)
    # The crash is deliberate, and the loop deliberately re-raises so a real
    # driver fault reaches the log; keep it out of the test report.
    previous, threading.excepthook = threading.excepthook, lambda args: None
    try:
        with lp._lock:
            lp._start_thread()
        lp._thread.join(timeout=2.0)
    finally:
        threading.excepthook = previous
    assert not lp.running
    assert "bang" in (lp._stopped_reason or "")
    # Accepting work after the thread is gone would hang the caller until its
    # timeout; it has to fall back to running inline.
    assert lp.run_on_loop(lambda: "inline", timeout_s=0.5) == "inline"


def test_a_timed_out_call_is_not_applied_later(loop):
    """Told it failed, the caller must be able to rely on that: a change left
    queued would still land whenever the loop got there — a generator turning
    on long after its command came back with an error."""
    loop.start()
    time.sleep(0.05)
    slow = threading.Thread(
        target=lambda: loop.run_on_loop(lambda: time.sleep(0.4), timeout_s=2.0),
        daemon=True)
    slow.start()
    time.sleep(0.05)                          # the loop is now inside it
    marker = []
    with pytest.raises(TimeoutError) as timed_out:
        loop.run_on_loop(lambda: marker.append(1), timeout_s=0.1)
    slow.join(timeout=2.0)
    time.sleep(0.3)
    assert marker == []                       # it did not land after all
    assert "NOT applied" in str(timed_out.value)
    assert loop.running


def wait_until(predicate, timeout=2.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if predicate():
            return True
        time.sleep(0.002)
    return False


class LeavingLoop(AcquisitionLoop):
    """A loop that takes no calls until it leaves, then runs them on its way out."""

    thread_name = "test-loop"

    def __init__(self):
        super().__init__(scope=None)
        self.leave = threading.Event()

    def _work(self):
        while not self.leave.is_set():
            time.sleep(0.002)


def test_a_call_made_while_the_loop_runs_its_last_calls_waits_its_turn():
    """Leaving, the thread runs what is still queued. A call made meanwhile
    must not run in its caller beside them: two threads in the driver at once."""
    lp = LeavingLoop()
    with lp._lock:
        lp._start_thread()
    inside, busy, seen = threading.Event(), [], []

    def first():
        busy.append(1)
        inside.set()
        time.sleep(0.2)
        busy.clear()

    def second():
        seen.append((threading.current_thread().name, bool(busy)))

    waiter = threading.Thread(
        target=lambda: lp.run_on_loop(first, timeout_s=2.0), daemon=True)
    waiter.start()
    assert wait_until(lambda: lp._calls)
    lp.leave.set()
    assert inside.wait(2.0)
    lp.run_on_loop(second, timeout_s=2.0)
    waiter.join(2.0)
    assert seen == [("test-loop", False)]
    lp._thread.join(2.0)
    assert not lp._thread.is_alive()
    assert lp.run_on_loop(lambda: "inline", timeout_s=0.5) == "inline"


def test_a_call_already_running_at_the_timeout_is_given_a_moment(loop):
    """Taken off the queue, it cannot be withdrawn: wait for it a little, and
    if it still has not finished say the outcome is unknown, not "failed"."""
    loop.start()
    time.sleep(0.05)
    assert loop.run_on_loop(lambda: time.sleep(0.3) or "applied",
                            timeout_s=0.1) == "applied"
    with pytest.raises(TimeoutError, match="outcome unknown"):
        loop.run_on_loop(lambda: time.sleep(1.5), timeout_s=0.1)
