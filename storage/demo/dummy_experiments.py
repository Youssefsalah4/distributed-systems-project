"""Realistic fake experiments + placeholder charts. Demo/test support only: production code
never imports this module, and it imports nothing from other members' code."""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import List, Optional, Sequence, Union

from core.schemas import ExperimentConfig, ExperimentResult

ALGORITHMS = ("kmeans", "graph", "monte_carlo")
MODES = ("sequential", "multiprocessing", "dask")

_SEC_PER_ITEM = {"kmeans": 4e-5, "graph": 6e-5, "monte_carlo": 1.5e-5}
_PARAMS = {
    "kmeans": {"k": 5, "max_iter": 100},
    "graph": {"graph_algorithm": "pagerank", "edge_density": 0.01},
    "monte_carlo": {"initial_portfolio": 100_000, "horizon_days": 252},
}


def _output(algorithm: str, rng: random.Random) -> dict:
    if algorithm == "kmeans":
        return {"inertia": round(rng.uniform(1e4, 9e4), 2), "iterations": rng.randint(8, 40),
                "centroids": [[round(rng.uniform(-5, 5), 4) for _ in range(2)] for _ in range(5)]}
    if algorithm == "graph":
        return {"nodes": 50_000, "bfs_max_depth": rng.randint(5, 12),
                "top_pagerank": [round(rng.uniform(0.0001, 0.002), 6) for _ in range(5)]}
    return {"mean_return": round(rng.uniform(0.02, 0.09), 5), "loss_probability": round(rng.uniform(0.1, 0.3), 4),
            "var_95": round(rng.uniform(-0.2, -0.05), 5), "worst_case": round(rng.uniform(-0.6, -0.3), 4)}


def make_dummy_result(
    algorithm: str = "kmeans", mode: str = "multiprocessing", dataset_size: int = 100_000,
    num_workers: int = 4, seed: int = 0, simulate_failure: bool = False, chunk_size: int = 1000,
    scheduling_policy: str = "dynamic",
) -> ExperimentResult:
    """Deterministic (same arguments -> same result) ``ExperimentResult`` with plausible numbers."""
    rng = random.Random(f"{algorithm}|{mode}|{dataset_size}|{num_workers}|{seed}")
    workers = 1 if mode == "sequential" else num_workers
    sequential = dataset_size * _SEC_PER_ITEM.get(algorithm, 3e-5)
    speedup = 1.0 if mode == "sequential" else workers * (0.75 if mode == "multiprocessing" else 0.6)
    comm = 0.0 if mode == "sequential" else round(sequential / speedup * (0.04 if mode == "multiprocessing" else 0.12), 4)
    total = round(sequential / speedup + comm, 4)

    prefix = {"sequential": "main", "multiprocessing": "worker-", "dask": "dask-worker-"}[mode]
    names = ["main"] if mode == "sequential" else [f"{prefix}{i}" for i in range(workers)]
    worker_times = {n: round(total * rng.uniform(0.85, 1.0), 4) for n in names}

    tasks = max(1, math.ceil(dataset_size / chunk_size))
    weights = [rng.uniform(0.7, 1.3) if scheduling_policy == "dynamic" else 1.0 for _ in names]
    distribution = {n: int(tasks * w / sum(weights)) for n, w in zip(names, weights)}
    distribution[names[0]] += tasks - sum(distribution.values())

    events: List[str] = []
    if simulate_failure and workers > 1:
        events = [f"{names[-1]} stopped responding at {total * 0.4:.2f}s",
                  f"tasks of {names[-1]} reassigned to {names[0]}"]

    config = ExperimentConfig(
        algorithm=algorithm, mode=mode, dataset_size=dataset_size, params=dict(_PARAMS.get(algorithm, {})),
        num_workers=workers, chunk_size=chunk_size, scheduling_policy=scheduling_policy,
        simulate_failure=simulate_failure, seed=seed)
    return ExperimentResult(
        config=config, total_time_sec=total, worker_times=worker_times,
        peak_ram_mb=round(120 + dataset_size * 0.0006 + workers * 45 + rng.uniform(0, 30), 2),
        comm_overhead_sec=comm, task_distribution=distribution,
        algorithm_output=_output(algorithm, rng), fault_events=events)


def make_dummy_experiments(sizes: Sequence[int] = (10_000, 100_000)) -> List[ExperimentResult]:
    """Every algorithm x mode x size combination (18 results by default); one has a simulated failure."""
    results = [make_dummy_result(a, m, s, simulate_failure=(a == "kmeans" and m == "dask" and s == sizes[-1]))
               for a in ALGORITHMS for m in MODES for s in sizes]
    return results


def make_placeholder_chart(path: Union[str, Path], title: str = "Sample chart",
                           values: Optional[Sequence[float]] = None) -> Path:
    """Write a simple bar-chart PNG (Pillow only) to stand in for charts M7 will provide later."""
    from PIL import Image, ImageDraw

    values = list(values) if values else [3.0, 5.5, 4.2, 6.8]
    width, height, margin = 640, 360, 50
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((margin, 15), f"{title} (placeholder)", fill=(47, 75, 124))
    draw.line((margin, height - margin, width - margin, height - margin), fill="black")
    draw.line((margin, margin, margin, height - margin), fill="black")
    slot = (width - 2 * margin) / len(values)
    top = max(values) or 1.0
    for i, v in enumerate(values):
        x0 = margin + i * slot + slot * 0.15
        y0 = height - margin - (height - 2 * margin) * v / top
        draw.rectangle((x0, y0, x0 + slot * 0.7, height - margin), fill=(47, 75, 124))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    img.save(target)
    return target
