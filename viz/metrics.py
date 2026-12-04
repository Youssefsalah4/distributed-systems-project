"""Evaluation metrics engine for Member 7 (Spec Section 7).

Computes 3-repetition averages, Speedup S(n) = T(1)/T(n), Parallel Efficiency
E(n) = S(n)/n, Scalability summaries, Communication Overhead estimates, and
Peak RAM usage from ExperimentResult (or StoredExperiment) objects or CSVs.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from core.schemas import ExperimentResult


@dataclass
class EvaluationSummary:
    label: str
    mode: str
    num_workers: int
    dataset_size: int
    chunk_size: int
    repetitions: int
    avg_time_sec: float
    std_time_sec: float
    speedup: float
    efficiency: float
    efficiency_pct: float
    avg_comm_overhead_sec: float
    comm_overhead_pct: float
    peak_ram_mb: float


def _unwrap_result(item: Any) -> ExperimentResult:
    """Accept either ExperimentResult or M5's StoredExperiment seamlessly."""
    if isinstance(item, ExperimentResult):
        return item
    inner = getattr(item, "result", None)
    if isinstance(inner, ExperimentResult):
        return inner
    raise TypeError(f"Expected ExperimentResult or StoredExperiment, got {type(item).__name__}")


def compute_speedup(t_seq: float, t_parallel: float) -> float:
    """S(n) = T(1) / T(n)."""
    if t_seq <= 0 or t_parallel <= 0:
        return 0.0
    return t_seq / t_parallel


def compute_efficiency(speedup: float, num_workers: int) -> float:
    """E(n) = S(n) / n."""
    if num_workers <= 0:
        return 0.0
    return speedup / float(num_workers)


def estimate_comm_overhead_pct(comm_sec: float, total_sec: float) -> float:
    """Percentage of total execution time spent in communication/coordination."""
    if total_sec <= 0 or comm_sec <= 0:
        return 0.0
    return min(100.0, (comm_sec / total_sec) * 100.0)


def average_runs(
    results: Sequence[Any],
    baseline_seq_time: Optional[float] = None,
    label: str = "",
) -> EvaluationSummary:
    """Aggregate multiple repetitions of an experiment into averaged metrics."""
    if not results:
        raise ValueError("results must contain at least one ExperimentResult")

    unwrapped = [_unwrap_result(r) for r in results]
    n = len(unwrapped)
    times = [float(r.total_time_sec) for r in unwrapped]
    avg_t = sum(times) / n
    var_t = sum((t - avg_t) ** 2 for t in times) / max(1, n - 1) if n > 1 else 0.0
    std_t = math.sqrt(var_t)

    avg_comm = sum(float(r.comm_overhead_sec) for r in unwrapped) / n
    peak_ram = max(float(r.peak_ram_mb) for r in unwrapped)

    cfg = unwrapped[0].config
    workers = 1 if cfg.mode == "sequential" else max(1, int(cfg.num_workers))
    t_base = baseline_seq_time if baseline_seq_time is not None else avg_t
    spd = 1.0 if cfg.mode == "sequential" else compute_speedup(t_base, avg_t)
    eff = 1.0 if cfg.mode == "sequential" else compute_efficiency(spd, workers)

    return EvaluationSummary(
        label=label or f"{cfg.algorithm}:{cfg.mode}",
        mode=cfg.mode,
        num_workers=workers,
        dataset_size=int(cfg.dataset_size),
        chunk_size=int(cfg.chunk_size),
        repetitions=n,
        avg_time_sec=round(avg_t, 6),
        std_time_sec=round(std_t, 6),
        speedup=round(spd, 4),
        efficiency=round(eff, 4),
        efficiency_pct=round(eff * 100.0, 2),
        avg_comm_overhead_sec=round(avg_comm, 6),
        comm_overhead_pct=round(estimate_comm_overhead_pct(avg_comm, avg_t), 2),
        peak_ram_mb=round(peak_ram, 2),
    )


def summarize_results_by_group(
    results: Sequence[Any],
) -> List[EvaluationSummary]:
    """Group ExperimentResult/StoredExperiment items by (algorithm, dataset_size, chunk_size, mode, num_workers)
    and compute averaged metrics against the matching sequential baseline."""
    grouped: Dict[Tuple[str, int, int, str, int], List[ExperimentResult]] = defaultdict(list)
    seq_baselines: Dict[Tuple[str, int], List[float]] = defaultdict(list)

    for raw in results:
        r = _unwrap_result(raw)
        c = r.config
        w = 1 if c.mode == "sequential" else int(c.num_workers)
        grouped[(c.algorithm, int(c.dataset_size), int(c.chunk_size), c.mode, w)].append(r)
        if c.mode == "sequential":
            seq_baselines[(c.algorithm, int(c.dataset_size))].append(float(r.total_time_sec))

    summaries: List[EvaluationSummary] = []
    for (algo, dsize, csize, mode, w), group in sorted(grouped.items()):
        seq_list = seq_baselines.get((algo, dsize))
        t_seq = (sum(seq_list) / len(seq_list)) if seq_list else None
        summaries.append(
            average_runs(group, baseline_seq_time=t_seq, label=f"{algo} ({mode}, w={w})")
        )
    return summaries


def load_kmeans_benchmarks_csv(csv_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load Member 2's problems/kmeans_benchmarks.csv into typed dicts."""
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for raw in csv.DictReader(f):
            rows.append(
                {
                    "experiment": raw["experiment"],
                    "mode": raw["mode"],
                    "dataset_size": int(raw["dataset_size"]),
                    "n_clusters": int(raw["n_clusters"]),
                    "num_workers": int(raw["num_workers"]),
                    "chunk_size": int(raw["chunk_size"]),
                    "time_sec": float(raw["time_sec"]),
                    "comm_overhead_sec": float(raw["comm_overhead_sec"]),
                    "peak_ram_mb": float(raw["peak_ram_mb"]),
                    "iterations": int(raw["iterations"]),
                    "converged": raw["converged"].strip().lower() == "true",
                    "inertia": float(raw["inertia"]),
                }
            )
    return rows


def load_m5_experiments_csv(csv_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load Member 5's exported experiments CSV into typed dicts."""
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for raw in csv.DictReader(f):
            rows.append(
                {
                    "experiment_id": int(raw["Experiment ID"]),
                    "algorithm": raw["Algorithm"],
                    "mode": raw["Execution Mode"],
                    "dataset_size": int(raw["Dataset Size"]),
                    "num_workers": int(raw["Workers"]),
                    "chunk_size": int(raw["Chunk Size"]),
                    "scheduling_policy": raw["Scheduling Policy"],
                    "repetitions": int(raw["Repetitions"]),
                    "simulate_failure": raw["Simulated Failure"].strip().lower() == "true",
                    "total_time_sec": float(raw["Total Time (s)"]),
                    "peak_ram_mb": float(raw["Peak RAM (MB)"]),
                    "comm_overhead_sec": float(raw["Communication Overhead (s)"]),
                }
            )
    return rows
