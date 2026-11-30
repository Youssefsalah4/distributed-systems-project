from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass
class ScheduledTask:
    task_id: str
    worker_id: str
    start_idx: int
    end_idx: int

    @property
    def size(self) -> int:
        return max(0, self.end_idx - self.start_idx)


def build_chunks(total_items: int, chunk_size: int) -> List[Tuple[int, int]]:
    if total_items <= 0:
        return []
    step = max(1, int(chunk_size))
    return [(start, min(start + step, total_items)) for start in range(0, total_items, step)]


def schedule_tasks(
    chunks: Sequence[Tuple[int, int]],
    num_workers: int,
    policy: str = "dynamic",
    worker_speeds: Dict[str, float] | None = None,
) -> List[ScheduledTask]:
    """
    policy="static": round-robin pre-assignment across workers before execution.
    policy="dynamic": assigns each chunk to the worker with the lowest estimated cumulative load.
    """
    workers = [f"worker-{i}" for i in range(max(1, int(num_workers)))]
    normalized_policy = (policy or "dynamic").strip().lower()
    tasks: List[ScheduledTask] = []

    if not chunks:
        return tasks

    if normalized_policy == "static":
        for idx, (start_idx, end_idx) in enumerate(chunks):
            worker_id = workers[idx % len(workers)]
            tasks.append(
                ScheduledTask(
                    task_id=f"task-{idx}",
                    worker_id=worker_id,
                    start_idx=start_idx,
                    end_idx=end_idx,
                )
            )
        return tasks

    # Dynamic policy: greedily assign each chunk to the worker with least projected time
    speeds = worker_speeds or {w: 1.0 for w in workers}
    projected_load = {w: 0.0 for w in workers}

    for idx, (start_idx, end_idx) in enumerate(chunks):
        chunk_len = max(1, end_idx - start_idx)
        chosen_worker = min(
            workers,
            key=lambda w: (projected_load[w], int(w.split("-")[1])),
        )
        speed = max(1e-6, float(speeds.get(chosen_worker, 1.0)))
        projected_load[chosen_worker] += chunk_len / speed
        tasks.append(
            ScheduledTask(
                task_id=f"task-{idx}",
                worker_id=chosen_worker,
                start_idx=start_idx,
                end_idx=end_idx,
            )
        )

    return tasks


def compare_scheduling_policies(
    total_items: int,
    chunk_size: int,
    num_workers: int,
    worker_speeds: Dict[str, float] | None = None,
) -> Dict[str, object]:
    chunks = build_chunks(total_items, chunk_size)
    static_plan = schedule_tasks(chunks, num_workers, policy="static", worker_speeds=worker_speeds)
    dynamic_plan = schedule_tasks(chunks, num_workers, policy="dynamic", worker_speeds=worker_speeds)

    def _summarize(plan: List[ScheduledTask]) -> Dict[str, object]:
        counts: Dict[str, int] = {}
        items_per_worker: Dict[str, int] = {}
        for item in plan:
            counts[item.worker_id] = counts.get(item.worker_id, 0) + 1
            items_per_worker[item.worker_id] = items_per_worker.get(item.worker_id, 0) + item.size
        values = list(items_per_worker.values()) or [0]
        imbalance_ratio = (max(values) / max(1, min(values))) if values else 1.0
        return {
            "num_tasks": len(plan),
            "tasks_per_worker": counts,
            "items_per_worker": items_per_worker,
            "imbalance_ratio": round(imbalance_ratio, 4),
        }

    return {
        "total_items": total_items,
        "chunk_size": chunk_size,
        "num_workers": num_workers,
        "static": _summarize(static_plan),
        "dynamic": _summarize(dynamic_plan),
    }