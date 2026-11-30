import time

import pytest

from core.schemas import LiveMetrics
from monitoring import DummyMetricsProvider, Monitor, PsutilMetricsProvider, SystemSample


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class FailingProvider:
    def sample(self):
        raise RuntimeError("boom")


class NoCpuProvider:
    def sample(self):
        return SystemSample(cpu_pct=None, ram_mb=123.0)


def test_dummy_provider_is_deterministic_and_in_range():
    a, b = DummyMetricsProvider(seed=5), DummyMetricsProvider(seed=5)
    samples_a = [a.sample() for _ in range(20)]
    assert samples_a == [b.sample() for _ in range(20)]
    assert all(20.0 <= s.cpu_pct <= 95.0 and 200.0 <= s.ram_mb <= 800.0 for s in samples_a)


def test_psutil_provider_reads_real_values():
    sample = PsutilMetricsProvider().sample()
    assert sample.ram_mb is not None and sample.ram_mb > 0
    assert sample.cpu_pct is not None and sample.cpu_pct >= 0


def test_snapshot_before_start_is_all_zero_and_matches_contract():
    snap = Monitor(DummyMetricsProvider()).snapshot()
    assert isinstance(snap, LiveMetrics)
    assert (snap.progress_pct, snap.elapsed_sec, snap.completed_tasks, snap.failed_tasks) == (0.0, 0.0, 0, 0)


def test_counters_progress_and_elapsed_with_fake_clock():
    clock = FakeClock()
    monitor = Monitor(DummyMetricsProvider(), interval_sec=60, clock=clock)
    monitor.start()
    monitor.set_total_tasks(4)
    monitor.set_active_workers(3)
    monitor.task_completed("a", 0.5)
    monitor.task_completed("b", 1.5)
    monitor.task_failed("c", "crash")
    clock.now += 10
    snap = monitor.snapshot()
    monitor.stop()
    assert snap.progress_pct == 50.0
    assert (snap.completed_tasks, snap.failed_tasks, snap.active_workers) == (2, 1, 3)
    assert snap.elapsed_sec == pytest.approx(10.0)
    assert "task c failed: crash" in snap.status_log
    assert monitor.task_times == {"a": 0.5, "b": 1.5}


def test_elapsed_is_frozen_after_stop():
    clock = FakeClock()
    monitor = Monitor(DummyMetricsProvider(), interval_sec=60, clock=clock)
    monitor.start()
    clock.now += 5
    monitor.stop()
    clock.now += 100
    assert monitor.elapsed_sec == pytest.approx(5.0)


def test_progress_is_clamped_and_zero_total_is_safe():
    monitor = Monitor(DummyMetricsProvider())
    monitor.task_completed("x")
    assert monitor.snapshot().progress_pct == 0.0  # total unknown
    monitor.set_total_tasks(1)
    monitor.task_completed("y")
    assert monitor.snapshot().progress_pct == 100.0  # 2 of 1 completed -> clamped


def test_invalid_inputs_are_rejected():
    monitor = Monitor(DummyMetricsProvider())
    with pytest.raises(ValueError):
        monitor.set_total_tasks(-1)
    with pytest.raises(ValueError):
        monitor.set_active_workers(-2)
    with pytest.raises(ValueError):
        monitor.task_completed("x", -0.1)
    with pytest.raises(ValueError):
        Monitor(DummyMetricsProvider(), interval_sec=0)


def test_failing_provider_does_not_crash_and_is_reported():
    monitor = Monitor(FailingProvider(), interval_sec=0.01)
    with monitor:
        time.sleep(0.05)
    snap = monitor.snapshot()
    assert snap.cpu_pct == 0.0 and snap.ram_mb == 0.0
    assert "CPU metric unavailable" in snap.status_log
    assert monitor.resource_summary()["peak_cpu_pct"] is None
    assert monitor.peak_ram_mb is None


def test_partially_available_metrics_keep_the_available_part():
    monitor = Monitor(NoCpuProvider(), interval_sec=0.01)
    with monitor:
        time.sleep(0.03)
    snap = monitor.snapshot()
    assert snap.ram_mb == 123.0 and snap.cpu_pct == 0.0


def test_background_thread_collects_samples_and_stops():
    monitor = Monitor(DummyMetricsProvider(seed=1), interval_sec=0.01)
    monitor.start()
    assert monitor.is_running
    time.sleep(0.15)
    monitor.stop()
    assert not monitor.is_running
    summary = monitor.resource_summary()
    assert summary["samples"] >= 3
    assert 20.0 <= summary["avg_cpu_pct"] <= 95.0
    assert summary["peak_ram_mb"] >= summary["avg_ram_mb"]
    assert monitor.peak_ram_mb == summary["peak_ram_mb"]
    monitor.stop()  # second stop is a no-op


def test_double_start_raises_and_context_manager_stops():
    monitor = Monitor(DummyMetricsProvider(), interval_sec=0.01)
    with monitor:
        with pytest.raises(RuntimeError):
            monitor.start()
    assert not monitor.is_running


def test_worker_count_fn_is_polled_and_its_failures_are_tolerated():
    counts = iter([2, 4])

    def fn():
        try:
            return next(counts)
        except StopIteration:
            raise RuntimeError("no more")

    monitor = Monitor(DummyMetricsProvider(), interval_sec=0.01, worker_count_fn=fn)
    with monitor:
        time.sleep(0.08)
    assert monitor.snapshot().active_workers == 4  # last good value kept after fn started failing


def test_on_update_is_called_and_a_broken_callback_does_not_stop_monitoring():
    seen = []

    def callback(metrics):
        seen.append(metrics)
        raise RuntimeError("listener bug")

    monitor = Monitor(DummyMetricsProvider(), interval_sec=0.01, on_update=callback)
    with monitor:
        time.sleep(0.08)
    assert len(seen) >= 2 and all(isinstance(m, LiveMetrics) for m in seen)


def test_monitoring_overhead_is_measured():
    monitor = Monitor(DummyMetricsProvider(), interval_sec=0.01)
    with monitor:
        time.sleep(0.05)
    summary = monitor.resource_summary()
    assert summary["monitoring_overhead_sec"] >= 0
    assert 0 <= summary["monitoring_overhead_pct"] < 100


def test_reset_clears_state_but_not_while_running():
    monitor = Monitor(DummyMetricsProvider(), interval_sec=0.01)
    monitor.set_total_tasks(5)
    monitor.task_completed("a", 1.0)
    monitor.start()
    with pytest.raises(RuntimeError):
        monitor.reset()
    monitor.stop()
    monitor.reset()
    snap = monitor.snapshot()
    assert snap.completed_tasks == 0 and snap.progress_pct == 0.0 and monitor.task_times == {}
