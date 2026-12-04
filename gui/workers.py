"""Background QThread worker for running experiments without freezing the GUI."""
from __future__ import annotations

import threading
import time
from typing import Optional

from PyQt6.QtCore import QThread, pyqtSignal

from core.engine.runner import ExperimentCancelled, UnifiedEngineRunner
from core.schemas import ExperimentConfig, ExperimentResult, LiveMetrics
from monitoring.monitor import Monitor


class ExperimentWorker(QThread):
    """Executes an experiment in a background thread and emits live telemetry."""

    metrics_updated = pyqtSignal(object)   # LiveMetrics
    log_message = pyqtSignal(str)
    finished_result = pyqtSignal(object)   # ExperimentResult
    cancelled = pyqtSignal()
    error_occurred = pyqtSignal(str)

    def __init__(self, config: ExperimentConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop_event = threading.Event()
        self._runner = UnifiedEngineRunner(stop_event=self._stop_event)

    def request_stop(self) -> None:
        self._stop_event.set()
        self._runner.request_stop()
        self.log_message.emit("[INFO] Stop requested by user. Cancelling active tasks...")

    def run(self) -> None:
        monitor = Monitor(
            interval_sec=0.4,
            on_update=lambda m: self.metrics_updated.emit(m),
        )
        dask_client = None
        dask_cluster = None
        start_t = time.perf_counter()

        try:
            self.log_message.emit(
                f"[START] Algorithm={self.config.algorithm} | Mode={self.config.mode} | "
                f"Size={self.config.dataset_size:,} | Workers={self.config.num_workers} | "
                f"Chunk={self.config.chunk_size:,} | Policy={self.config.scheduling_policy} | "
                f"Reps={self.config.repetitions}"
            )
            monitor.start()
            monitor.set_active_workers(
                1 if self.config.mode == "sequential" else self.config.num_workers
            )

            if self.config.mode == "dask":
                from distributed import Client, LocalCluster
                self.log_message.emit("[DASK] Starting LocalCluster...")
                dask_cluster = LocalCluster(
                    n_workers=self.config.num_workers,
                    threads_per_worker=1,
                    processes=True,
                    dashboard_address=None,
                )
                dask_client = Client(dask_cluster)
                self.log_message.emit(f"[DASK] Cluster ready with {self.config.num_workers} workers.")

            def _on_progress(m: LiveMetrics) -> None:
                if m.status_log:
                    self.log_message.emit(f"[PROGRESS] {m.status_log}")
                self.metrics_updated.emit(m)

            result: ExperimentResult = self._runner.run_averaged(
                self.config,
                repetitions=self.config.repetitions,
                dask_client=dask_client,
                progress_callback=_on_progress,
            )

            if self.config.simulate_failure and self.config.mode == "dask":
                self.log_message.emit("[FAULT] Running Dask worker-kill fault tolerance scenario...")
                import numpy as np
                from core.fault_tolerance import FaultToleranceController, sleepy_chunk_stats
                sample_data = np.arange(1, 601, dtype=float)
                chunks = [(c, 0.15) for c in np.array_split(sample_data, 12)]
                with FaultToleranceController(
                    n_workers=max(2, self.config.num_workers),
                    on_event=lambda ev: self.log_message.emit(f"[RECOVERY t={ev.t_sec:.2f}s] {ev.kind}: {ev.detail}"),
                ) as ctrl:
                    ft_out = ctrl.run(sleepy_chunk_stats, chunks, kill=True)
                result.fault_events.extend(
                    f"{ev.kind}: {ev.detail}" for ev in ft_out.recovery_events
                )
                if ft_out.task_timeline:
                    result.task_timeline = ft_out.task_timeline

            elapsed = time.perf_counter() - start_t
            self.log_message.emit(
                f"[DONE] Completed in {elapsed:.3f}s | Avg Run Time={result.total_time_sec:.4f}s | "
                f"Peak RAM={result.peak_ram_mb:.1f} MB"
            )
            self.finished_result.emit(result)

        except ExperimentCancelled:
            self.log_message.emit("[STOPPED] Experiment cancelled cleanly.")
            self.cancelled.emit()
        except Exception as exc:
            self.log_message.emit(f"[ERROR] {type(exc).__name__}: {exc}")
            self.error_occurred.emit(f"{type(exc).__name__}: {exc}")
        finally:
            monitor.stop()
            if dask_client is not None:
                try:
                    dask_client.close()
                except Exception:
                    pass
            if dask_cluster is not None:
                try:
                    dask_cluster.close()
                except Exception:
                    pass
