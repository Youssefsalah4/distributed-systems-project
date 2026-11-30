"""The Monitor: periodic sampling thread + the API other modules talk to.

Who calls what (integration contract):

* M1 (execution engine) *pushes* events: ``set_total_tasks``, ``set_active_workers``,
  ``task_completed``, ``task_failed``, ``log``. Or it passes ``worker_count_fn`` so the
  Monitor *pulls* the worker count itself (e.g. ``lambda: len(client.scheduler_info()["workers"])``).
* M6 (GUI) *reads*: ``snapshot()`` (poll with a timer) or ``on_update`` (callback; it runs
  on the sampling thread, so a Qt GUI must forward it with a signal, not touch widgets).
* The Monitor never raises into the engine because of a bad metric.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Dict, Optional

from core.schemas import LiveMetrics
from monitoring.metrics_collector import MetricsCollector
from monitoring.metrics_provider import MetricsProvider, PsutilMetricsProvider, SystemSample

logger = logging.getLogger(__name__)


class Monitor:
    def __init__(
        self,
        provider: Optional[MetricsProvider] = None,
        interval_sec: float = 0.5,
        worker_count_fn: Optional[Callable[[], int]] = None,
        on_update: Optional[Callable[[LiveMetrics], None]] = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if interval_sec <= 0:
            raise ValueError("interval_sec must be > 0")
        self._provider = provider if provider is not None else PsutilMetricsProvider()
        self._interval = interval_sec
        self._worker_count_fn = worker_count_fn
        self._on_update = on_update
        self._clock = clock
        self._collector = MetricsCollector()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t_start: Optional[float] = None
        self._t_stop: Optional[float] = None

    # ---- lifecycle --------------------------------------------------------
    def start(self) -> None:
        if self.is_running:
            raise RuntimeError("Monitor is already running")
        self._stop_event.clear()
        self._t_start = self._clock()
        self._t_stop = None
        self._thread = threading.Thread(target=self._run, name="m5-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop sampling, take one last sample and freeze the elapsed time. Safe to call twice."""
        thread = self._thread
        if thread is None:
            return
        self._stop_event.set()
        thread.join(timeout=max(2.0, self._interval * 4))
        self._thread = None
        self._sample_once(notify=False)
        self._t_stop = self._clock()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def __enter__(self) -> "Monitor":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()

    def reset(self) -> None:
        """Forget all counters and statistics (not allowed while running)."""
        if self.is_running:
            raise RuntimeError("Cannot reset a running Monitor")
        self._collector.reset()
        self._t_start = None
        self._t_stop = None

    # ---- API for the execution engine (M1) --------------------------------
    def set_total_tasks(self, total: int) -> None:
        self._collector.set_total_tasks(total)

    def set_active_workers(self, count: int) -> None:
        self._collector.set_active_workers(count)

    def task_completed(self, task_id: str, duration_sec: Optional[float] = None) -> None:
        self._collector.task_completed(task_id, duration_sec)

    def task_failed(self, task_id: str, reason: str = "") -> None:
        self._collector.task_failed(task_id, reason)

    def log(self, message: str) -> None:
        self._collector.log(message)

    # ---- API for readers (GUI, exporters) ---------------------------------
    def snapshot(self) -> LiveMetrics:
        view = self._collector.view()
        return LiveMetrics(
            progress_pct=view.progress_pct,
            cpu_pct=view.last_cpu_pct if view.last_cpu_pct is not None else 0.0,
            ram_mb=view.last_ram_mb if view.last_ram_mb is not None else 0.0,
            active_workers=view.active_workers,
            completed_tasks=view.completed_tasks,
            failed_tasks=view.failed_tasks,
            elapsed_sec=self.elapsed_sec,
            status_log=view.status_log,
        )

    @property
    def elapsed_sec(self) -> float:
        if self._t_start is None:
            return 0.0
        end = self._t_stop if self._t_stop is not None else self._clock()
        return max(0.0, end - self._t_start)

    @property
    def task_times(self) -> Dict[str, float]:
        """Per-task execution times reported so far (task_id -> seconds)."""
        return self._collector.task_times()

    @property
    def peak_ram_mb(self) -> Optional[float]:
        """Highest RAM sample seen; M1 can copy it into ``ExperimentResult.peak_ram_mb``."""
        return self._collector.stats()["peak_ram_mb"]

    def resource_summary(self) -> Dict[str, Optional[float]]:
        """Plain dict (avg/peak CPU and RAM, samples, monitoring overhead) for reports.

        Values are ``None`` when nothing could be measured. The PDF exporter accepts
        this dict directly, so ``storage`` never has to import ``monitoring``.
        """
        stats = self._collector.stats()
        elapsed = self.elapsed_sec
        overhead = stats["monitoring_overhead_sec"] or 0.0
        stats["monitoring_overhead_pct"] = 100.0 * overhead / elapsed if elapsed > 0 else None
        return stats

    # ---- internals ----------------------------------------------------------
    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._sample_once(notify=True)
            self._stop_event.wait(self._interval)

    def _sample_once(self, notify: bool) -> None:
        t0 = self._clock()
        try:
            sample = self._provider.sample()
        except Exception:
            logger.warning("Metrics provider failed; sample skipped", exc_info=True)
            sample = SystemSample()
        self._refresh_worker_count()
        self._collector.record_sample(sample, cost_sec=self._clock() - t0)
        if notify and self._on_update is not None:
            try:
                self._on_update(self.snapshot())
            except Exception:  # a broken listener must not kill monitoring
                logger.exception("on_update callback raised")

    def _refresh_worker_count(self) -> None:
        if self._worker_count_fn is None:
            return
        try:
            self._collector.set_active_workers(int(self._worker_count_fn()))
        except Exception:
            logger.warning("worker_count_fn failed; keeping previous value", exc_info=True)
