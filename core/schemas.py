from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TaskEvent:
    worker_id: str
    task_id: str
    start_sec: float
    end_sec: float
    status: str = "completed"  # "completed" | "failed" | "recovered"


@dataclass
class ExperimentConfig:
    algorithm: str               # "kmeans" | "graph" | "monte_carlo"
    mode: str                    # "sequential" | "multiprocessing" | "dask"
    dataset_size: int
    dataset_path: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    num_workers: int = 4
    chunk_size: int = 1000
    scheduling_policy: str = "dynamic"  # "static" | "dynamic"
    simulate_failure: bool = False
    repetitions: int = 1
    seed: int = 42


@dataclass
class LiveMetrics:
    progress_pct: float
    cpu_pct: float
    ram_mb: float
    active_workers: int
    completed_tasks: int
    failed_tasks: int
    elapsed_sec: float
    status_log: str = ""


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    total_time_sec: float
    worker_times: Dict[str, float]
    peak_ram_mb: float
    comm_overhead_sec: float
    task_distribution: Dict[str, int]
    algorithm_output: Dict[str, Any]
    fault_events: List[str] = field(default_factory=list)
    task_timeline: List[TaskEvent] = field(default_factory=list)