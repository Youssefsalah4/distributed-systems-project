"""Spec Sec 6.4: mid-run Dask worker failure, detection, rescheduling, post-failure accuracy."""
import numpy as np
import pytest

from core.fault_tolerance import FaultToleranceController, sleepy_chunk_stats

DATA = np.arange(1, 1201, dtype=float)
CHUNKS = [(c, 0.3) for c in np.array_split(DATA, 24)]


@pytest.fixture
def ctrl():
    c = FaultToleranceController(n_workers=4)
    yield c
    c.close()


def _total(out):
    return sum(v[0] for v in out.results), sum(v[1] for v in out.results)


def test_worker_killed_midrun_is_detected(ctrl):
    """Kill one Dask worker process during a run and detect the failure. Expected: kill and detection events logged, worker count drops 4 -> 3."""
    out = ctrl.run(sleepy_chunk_stats, CHUNKS, kill=True)
    kinds = [e.kind for e in out.recovery_events]
    assert "worker_killed" in kinds and "failure_detected" in kinds
    assert out.killed_worker is not None
    assert (out.workers_before, out.workers_after) == (4, 3)


def test_unfinished_tasks_rescheduled_on_survivors(ctrl):
    """Tasks that were running on the dead worker are re-run elsewhere. Expected: every in-flight task is 'recovered' on a surviving worker; none finishes on the dead worker after the kill."""
    out = ctrl.run(sleepy_chunk_stats, CHUNKS, kill=True)
    assert out.in_flight_at_kill, "kill happened with nothing in flight (test not meaningful)"
    assert out.recovered_on_survivors
    recovered = {e.task_id for e in out.task_timeline if e.status == "recovered"}
    assert recovered == set(out.in_flight_at_kill)
    assert all(e.worker_id != out.killed_worker for e in out.task_timeline if e.status == "recovered")
    assert sum(e.kind == "task_recovered" for e in out.recovery_events) == len(out.in_flight_at_kill)


def test_accuracy_after_failure_no_lost_or_duplicated_work(ctrl):
    """Result after a worker failure equals the no-failure result. Expected: same total and same point count (nothing lost, nothing double-counted)."""
    out = ctrl.run(sleepy_chunk_stats, CHUNKS, kill=True)
    s, n = _total(out)
    assert n == len(DATA)
    assert s == pytest.approx(DATA.sum(), rel=1e-12)
    assert len(out.results) == 24


def test_timeline_has_one_entry_per_task_plus_failed_markers(ctrl):
    """Per-task timeline for the Worker Timeline chart. Expected: 24 completed/recovered bars + one 'failed' marker per in-flight task, with start <= end."""
    out = ctrl.run(sleepy_chunk_stats, CHUNKS, kill=True)
    done = [e for e in out.task_timeline if e.status in ("completed", "recovered")]
    failed = [e for e in out.task_timeline if e.status == "failed"]
    assert len(done) == 24
    assert len(failed) == len(out.in_flight_at_kill)
    assert all(e.start_sec <= e.end_sec for e in out.task_timeline)


def test_baseline_without_kill_is_identical(ctrl):
    """Control run with no failure. Expected: all 4 workers survive, no recovered tasks, correct total."""
    out = ctrl.run(sleepy_chunk_stats, CHUNKS, kill=False)
    assert out.workers_after == 4 and not out.in_flight_at_kill
    assert _total(out)[1] == len(DATA)


def test_single_worker_skips_kill_gracefully():
    """Fault injection requested with only 1 worker. Expected: no crash, kill skipped, run still completes correctly."""
    with FaultToleranceController(n_workers=1) as c:
        out = c.run(sleepy_chunk_stats, [(x, 0.05) for x in np.array_split(DATA, 6)], kill=True)
    assert "kill_skipped" in [e.kind for e in out.recovery_events]
    assert _total(out)[1] == len(DATA)
