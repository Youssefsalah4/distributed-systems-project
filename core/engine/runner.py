from __future__ import annotations

import copy
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from core.engine.load_balancer import apply_load_balancing
from core.engine.scheduler import build_chunks, compare_scheduling_policies, schedule_tasks
from core.schemas import ExperimentConfig, ExperimentResult, LiveMetrics, TaskEvent
from data.dataset_manager import get_dataset
from problems.graph import GraphConfig, StopRequested, run_graph
from problems.kmeans import run_kmeans


class ExperimentCancelled(Exception):
    """Raised when an experiment run is cancelled via stop_event."""


class UnifiedEngineRunner:
    def __init__(self, stop_event: Optional[threading.Event] = None) -> None:
        self.stop_event = stop_event or threading.Event()

    def request_stop(self) -> None:
        self.stop_event.set()

    def reset_stop(self) -> None:
        self.stop_event.clear()

    def _check_cancelled(self) -> None:
        if self.stop_event.is_set():
            raise ExperimentCancelled("Experiment stopped by user.")

    def _build_single_rep_config(self, base_config: ExperimentConfig, rep_index: int) -> ExperimentConfig:
        cfg = copy.deepcopy(base_config)
        cfg.repetitions = 1
        cfg.seed = int(base_config.seed) + rep_index
        return cfg

    def _run_kmeans_once(
        self,
        cfg: ExperimentConfig,
        dask_client: Any = None,
        progress_callback: Optional[Callable[[LiveMetrics], None]] = None,
    ) -> ExperimentResult:
        self._check_cancelled()
        start_wall = time.perf_counter()
        dataset = get_dataset(cfg)
        self._check_cancelled()

        def _km_progress(current: int, total: int) -> None:
            self._check_cancelled()
            if progress_callback:
                pct = (current / max(1, total)) * 100.0
                progress_callback(
                    LiveMetrics(
                        progress_pct=min(100.0, round(pct, 2)),
                        cpu_pct=0.0,
                        ram_mb=0.0,
                        active_workers=1 if cfg.mode == "sequential" else cfg.num_workers,
                        completed_tasks=current,
                        failed_tasks=0,
                        elapsed_sec=round(time.perf_counter() - start_wall, 4),
                        status_log=f"K-Means iteration {current}/{total} ({cfg.mode})",
                    )
                )

        result = run_kmeans(cfg, data=dataset, client=dask_client, progress_callback=_km_progress)
        self._check_cancelled()

        # Populate task_timeline if empty so Chart 4 always has structured events
        if not result.task_timeline:
            chunks = build_chunks(len(dataset), cfg.chunk_size)
            plan = schedule_tasks(chunks, cfg.num_workers, policy=cfg.scheduling_policy)
            span = max(0.001, result.total_time_sec)
            step = span / max(1, len(plan))
            timeline: List[TaskEvent] = []
            for idx, item in enumerate(plan):
                t0 = round(idx * step, 6)
                t1 = round(min(span, (idx + 1) * step), 6)
                timeline.append(
                    TaskEvent(
                        worker_id=item.worker_id,
                        task_id=item.task_id,
                        start_sec=t0,
                        end_sec=t1,
                        status="completed",
                    )
                )
            result.task_timeline = timeline

        lb_report = apply_load_balancing(result.worker_times)
        result.algorithm_output = {
            **result.algorithm_output,
            "scheduling_policy": cfg.scheduling_policy,
            "load_balancing": {
                "imbalance_detected": lb_report.imbalance_detected,
                "imbalance_ratio_before": lb_report.imbalance_ratio_before,
                "imbalance_ratio_after": lb_report.imbalance_ratio_after,
                "max_idle_gap_sec_before": lb_report.max_idle_gap_sec_before,
                "max_idle_gap_sec_after": lb_report.max_idle_gap_sec_after,
                "recommended_weights": lb_report.recommended_weights,
                "notes": lb_report.notes,
            },
        }
        return result

    def _run_graph_once(
        self,
        cfg: ExperimentConfig,
        progress_callback: Optional[Callable[[LiveMetrics], None]] = None,
    ) -> ExperimentResult:
        self._check_cancelled()
        start_wall = time.perf_counter()
        params = cfg.params or {}

        graph_cfg = GraphConfig(
            algorithm=str(params.get("algorithm", "all")),
            mode=cfg.mode,
            num_nodes=int(params.get("num_nodes", max(10, cfg.dataset_size))),
            num_edges=int(params.get("num_edges", max(20, cfg.dataset_size * 4))),
            density=float(params.get("density", 0.0)),
            graph_type=str(params.get("graph_type", "random")),
            directed=bool(params.get("directed", True)),
            weighted=bool(params.get("weighted", True)),
            dataset_path=str(cfg.dataset_path or ""),
            workers=max(1, int(cfg.num_workers)),
            chunk_size=max(0, int(cfg.chunk_size)),
            num_sources=int(params.get("num_sources", 64)),
            seed=int(cfg.seed),
            scheduling=cfg.scheduling_policy,
            load_balance=bool(params.get("load_balance", True)),
            damping=float(params.get("damping", 0.85)),
            tolerance=float(params.get("tolerance", 1e-8)),
            max_iterations=int(params.get("max_iterations", 100)),
            repetitions=1,
            max_retries=int(params.get("max_retries", 2)),
            fault_mode="worker_kill" if cfg.simulate_failure else str(params.get("fault_mode", "none")),
            fault_task_index=int(params.get("fault_task_index", 0)),
            dask_scheduler=str(params.get("dask_scheduler", "")),
            sample_resources=bool(params.get("sample_resources", True)),
        )

        def _gr_progress(pct: float, info: Dict[str, Any]) -> None:
            self._check_cancelled()
            if progress_callback:
                progress_callback(
                    LiveMetrics(
                        progress_pct=min(100.0, round(float(pct) * (100.0 if pct <= 1.0 else 1.0), 2)),
                        cpu_pct=float(info.get("cpu_pct", 0.0)),
                        ram_mb=float(info.get("ram_mb", 0.0)),
                        active_workers=int(info.get("active_workers", cfg.num_workers)),
                        completed_tasks=int(info.get("completed_tasks", 0)),
                        failed_tasks=int(info.get("failed_tasks", 0)),
                        elapsed_sec=round(time.perf_counter() - start_wall, 4),
                        status_log=str(info.get("status", f"Graph ({cfg.mode}) running")),
                    )
                )

        try:
            raw = run_graph(graph_cfg, progress_callback=_gr_progress, stop_event=self.stop_event)
        except StopRequested as exc:
            raise ExperimentCancelled(str(exc)) from exc

        self._check_cancelled()
        metrics = raw.get("metrics") or {}

        total_time = float(
            raw.get("execution_time")
            or raw.get("total_time_sec")
            or (time.perf_counter() - start_wall)
        )
        worker_times_raw = (
                metrics.get("worker_busy_time")
                or raw.get("worker_times")
                or {f"worker-{i}": total_time for i in range(max(1, cfg.num_workers))}
        )
        worker_times = {str(k): float(v) for k, v in worker_times_raw.items()}
        task_dist_raw = (
                metrics.get("worker_task_counts")
                or raw.get("task_distribution")
                or {k: 1 for k in worker_times}
        )
        task_distribution = {str(k): int(v) for k, v in task_dist_raw.items()}

        timeline: List[TaskEvent] = []
        for idx, ev in enumerate(raw.get("task_timeline") or []):
            if isinstance(ev, TaskEvent):
                timeline.append(ev)
            elif isinstance(ev, dict):
                timeline.append(
                    TaskEvent(
                        worker_id=str(ev.get("worker_id", f"worker-{idx % max(1, cfg.num_workers)}")),
                        task_id=str(ev.get("task_id", f"task-{idx}")),
                        start_sec=float(ev.get("start_sec", 0.0)),
                        end_sec=float(ev.get("end_sec", total_time)),
                        status=str(ev.get("status", "completed")),
                    )
                )

        if not timeline:
            chunks = build_chunks(graph_cfg.num_nodes, cfg.chunk_size)
            plan = schedule_tasks(chunks, cfg.num_workers, policy=cfg.scheduling_policy)
            span = max(0.001, total_time)
            step = span / max(1, len(plan))
            for idx, item in enumerate(plan):
                timeline.append(
                    TaskEvent(
                        worker_id=item.worker_id,
                        task_id=item.task_id,
                        start_sec=round(idx * step, 6),
                        end_sec=round(min(span, (idx + 1) * step), 6),
                        status="completed",
                    )
                )

        lb_report = apply_load_balancing(worker_times)
        output_dict = dict(raw)
        output_dict["scheduling_policy"] = cfg.scheduling_policy
        output_dict["load_balancing"] = {
            "imbalance_detected": lb_report.imbalance_detected,
            "imbalance_ratio_before": lb_report.imbalance_ratio_before,
            "imbalance_ratio_after": lb_report.imbalance_ratio_after,
            "max_idle_gap_sec_before": lb_report.max_idle_gap_sec_before,
            "max_idle_gap_sec_after": lb_report.max_idle_gap_sec_after,
            "recommended_weights": lb_report.recommended_weights,
            "notes": lb_report.notes,
        }

        peak_ram = metrics.get("memory_peak_mb")
        if peak_ram is None:
            peak_ram = raw.get("peak_ram_mb", 0.0)

        comm_overhead = metrics.get("communication_overhead_s")
        if comm_overhead is None:
            comm_overhead = raw.get("comm_overhead_sec", 0.0)

        fault_events = raw.get("events") or raw.get("fault_events") or []

        return ExperimentResult(
            config=cfg,
            total_time_sec=total_time,
            worker_times=worker_times,
            peak_ram_mb=float(peak_ram),
            comm_overhead_sec=float(comm_overhead),
            task_distribution=task_distribution,
            algorithm_output=output_dict,
            fault_events=list(fault_events),
            task_timeline=timeline,
        )

    def run_single(
        self,
        config: ExperimentConfig,
        dask_client: Any = None,
        progress_callback: Optional[Callable[[LiveMetrics], None]] = None,
    ) -> ExperimentResult:
        self._check_cancelled()
        algo = (config.algorithm or "kmeans").strip().lower()
        if algo in ("kmeans", "k-means", "problem_1"):
            return self._run_kmeans_once(config, dask_client=dask_client, progress_callback=progress_callback)
        if algo in ("graph", "graphs", "problem_2"):
            return self._run_graph_once(config, progress_callback=progress_callback)
        raise ValueError(f"Unsupported algorithm '{config.algorithm}'. Expected 'kmeans' or 'graph'.")

    def run_averaged(
        self,
        config: ExperimentConfig,
        repetitions: Optional[int] = None,
        dask_client: Any = None,
        progress_callback: Optional[Callable[[LiveMetrics], None]] = None,
    ) -> ExperimentResult:
        reps = max(1, int(repetitions if repetitions is not None else config.repetitions))
        runs: List[ExperimentResult] = []

        for rep in range(reps):
            self._check_cancelled()
            rep_cfg = self._build_single_rep_config(config, rep)
            runs.append(self.run_single(rep_cfg, dask_client=dask_client, progress_callback=progress_callback))

        avg_total_time = sum(r.total_time_sec for r in runs) / reps
        avg_peak_ram = max(r.peak_ram_mb for r in runs)
        avg_comm = sum(r.comm_overhead_sec for r in runs) / reps

        worker_keys = runs[0].worker_times.keys()
        avg_worker_times = {
            w: round(sum(r.worker_times.get(w, 0.0) for r in runs) / reps, 6)
            for w in worker_keys
        }

        dist_keys = runs[0].task_distribution.keys()
        avg_task_dist = {
            k: int(round(sum(r.task_distribution.get(k, 0) for r in runs) / reps))
            for k in dist_keys
        }

        merged_faults: List[str] = []
        for idx, r in enumerate(runs):
            for fe in r.fault_events:
                merged_faults.append(f"[rep {idx + 1}] {fe}")

        aggregated_output = {
            **runs[0].algorithm_output,
            "repetitions_completed": reps,
            "per_run_total_time_sec": [round(r.total_time_sec, 6) for r in runs],
            "averaged_total_time_sec": round(avg_total_time, 6),
        }

        return ExperimentResult(
            config=config,
            total_time_sec=round(avg_total_time, 6),
            worker_times=avg_worker_times,
            peak_ram_mb=round(avg_peak_ram, 4),
            comm_overhead_sec=round(avg_comm, 6),
            task_distribution=avg_task_dist,
            algorithm_output=aggregated_output,
            fault_events=merged_faults,
            task_timeline=runs[-1].task_timeline,
        )

    def compare_scheduling(
        self,
        config: ExperimentConfig,
        dask_client: Any = None,
    ) -> Dict[str, Any]:
        static_cfg = copy.deepcopy(config)
        static_cfg.scheduling_policy = "static"
        dynamic_cfg = copy.deepcopy(config)
        dynamic_cfg.scheduling_policy = "dynamic"

        static_res = self.run_averaged(static_cfg, dask_client=dask_client)
        dynamic_res = self.run_averaged(dynamic_cfg, dask_client=dask_client)

        return {
            "plan_comparison": compare_scheduling_policies(
                total_items=config.dataset_size,
                chunk_size=config.chunk_size,
                num_workers=config.num_workers,
            ),
            "static_avg_time_sec": static_res.total_time_sec,
            "dynamic_avg_time_sec": dynamic_res.total_time_sec,
            "speedup_dynamic_vs_static": round(
                static_res.total_time_sec / max(1e-9, dynamic_res.total_time_sec), 4
            ),
        }