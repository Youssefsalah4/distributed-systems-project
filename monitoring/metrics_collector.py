"""Thread-safe state for the Monitor: task/worker events and sample statistics.

Everything the engine reports (tasks done/failed, worker count, task durations)
and everything the provider measures ends up here. The collector has no thread
and no clock of its own, which makes it trivial to unit-test.
"""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

from monitoring.metrics_provider import SystemSample

_LOG_LINES_KEPT = 50
_LOG_LINES_SHOWN = 5


@dataclass(frozen=True)
class CollectorView:
    """A consistent copy of the collector's state (taken under the lock)."""

    total_tasks: int
    completed_tasks: int
    failed_tasks: int
    active_workers: int
    last_cpu_pct: Optional[float]
    last_ram_mb: Optional[float]
    status_log: str

    @property
    def progress_pct(self) -> float:
        """Share of tasks completed. Failures are events; a retried task counts once it completes."""
        if self.total_tasks <= 0:
            return 0.0
        return max(0.0, min(100.0, 100.0 * self.completed_tasks / self.total_tasks))


class MetricsCollector:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._total_tasks = 0
            self._completed = 0
            self._failed = 0
            self._active_workers = 0
            self._task_times: Dict[str, float] = {}
            self._log: Deque[str] = deque(maxlen=_LOG_LINES_KEPT)
            self._last_cpu: Optional[float] = None
            self._last_ram: Optional[float] = None
            # Running aggregates instead of a list of samples: constant memory.
            self._cpu_sum = 0.0
            self._cpu_n = 0
            self._cpu_peak: Optional[float] = None
            self._ram_sum = 0.0
            self._ram_n = 0
            self._ram_peak: Optional[float] = None
            self._samples = 0
            self._overhead_sec = 0.0
            self._cpu_ok = True
            self._ram_ok = True

    # ---- events reported by the execution engine -------------------------
    def set_total_tasks(self, total: int) -> None:
        if total < 0:
            raise ValueError("total tasks must be >= 0")
        with self._lock:
            self._total_tasks = int(total)

    def set_active_workers(self, count: int) -> None:
        if count < 0:
            raise ValueError("worker count must be >= 0")
        with self._lock:
            self._active_workers = int(count)

    def task_completed(self, task_id: str, duration_sec: Optional[float] = None) -> None:
        if duration_sec is not None and duration_sec < 0:
            raise ValueError("task duration must be >= 0")
        with self._lock:
            self._completed += 1
            if duration_sec is not None:
                self._task_times[str(task_id)] = float(duration_sec)

    def task_failed(self, task_id: str, reason: str = "") -> None:
        with self._lock:
            self._failed += 1
            self._log.append(f"task {task_id} failed" + (f": {reason}" if reason else ""))

    def log(self, message: str) -> None:
        with self._lock:
            self._log.append(message)

    # ---- samples from the provider ---------------------------------------
    def record_sample(self, sample: SystemSample, cost_sec: float = 0.0) -> None:
        with self._lock:
            self._samples += 1
            self._overhead_sec += max(0.0, cost_sec)
            self._cpu_ok = self._note_availability("CPU", sample.cpu_pct, self._cpu_ok)
            self._ram_ok = self._note_availability("RAM", sample.ram_mb, self._ram_ok)
            if sample.cpu_pct is not None:
                self._last_cpu = sample.cpu_pct
                self._cpu_sum += sample.cpu_pct
                self._cpu_n += 1
                self._cpu_peak = sample.cpu_pct if self._cpu_peak is None else max(self._cpu_peak, sample.cpu_pct)
            if sample.ram_mb is not None:
                self._last_ram = sample.ram_mb
                self._ram_sum += sample.ram_mb
                self._ram_n += 1
                self._ram_peak = sample.ram_mb if self._ram_peak is None else max(self._ram_peak, sample.ram_mb)

    def _note_availability(self, name: str, value: Optional[float], was_ok: bool) -> bool:
        """Log only when availability *changes*, so a broken metric does not flood the log."""
        is_ok = value is not None
        if is_ok != was_ok:
            self._log.append(f"{name} metric {'recovered' if is_ok else 'unavailable'}")
        return is_ok

    # ---- reading ----------------------------------------------------------
    def view(self) -> CollectorView:
        with self._lock:
            return CollectorView(
                total_tasks=self._total_tasks,
                completed_tasks=self._completed,
                failed_tasks=self._failed,
                active_workers=self._active_workers,
                last_cpu_pct=self._last_cpu,
                last_ram_mb=self._last_ram,
                status_log="\n".join(list(self._log)[-_LOG_LINES_SHOWN:]),
            )

    def task_times(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._task_times)

    def stats(self) -> Dict[str, Optional[float]]:
        with self._lock:
            return {
                "avg_cpu_pct": self._cpu_sum / self._cpu_n if self._cpu_n else None,
                "peak_cpu_pct": self._cpu_peak,
                "avg_ram_mb": self._ram_sum / self._ram_n if self._ram_n else None,
                "peak_ram_mb": self._ram_peak,
                "samples": float(self._samples),
                "monitoring_overhead_sec": self._overhead_sec,
            }
