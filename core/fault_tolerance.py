"""
how M1 / M5 / M6 use it

    from core.fault_tolerance import FaultToleranceController

    ctrl = FaultToleranceController(n_workers=4, on_event=gui_log_callback)
    out = ctrl.run(task_fn, payloads, kill=True, kill_after_fraction=0.3)
    out.results          # ordered results, same as a normal run
    out.recovery_events  # list[RecoveryEvent]  -> Live Monitor "failure/recovery log"
    out.task_timeline    # list[TaskEvent]      -> Chart 4 (Worker Timeline)
    ctrl.close()

`task_fn` must be a module-level (picklable) function taking ONE payload.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence

import psutil
from distributed import Client, LocalCluster, Status, as_completed

try:
    from core.schemas import TaskEvent
except Exception:
    @dataclass
    class TaskEvent:
        worker_id: str
        task_id: str
        start_sec: float
        end_sec: float
        status: str = "completed"


@dataclass
class RecoveryEvent:
    """One line of the live failure/recovery log shown on Screen 2."""
    t_sec: float 
    kind: str
    detail: str


@dataclass
class FaultToleranceResult:
    results: List[Any]
    task_timeline: List[TaskEvent]
    recovery_events: List[RecoveryEvent]
    elapsed_sec: float
    killed_worker: Optional[str] = None
    kill_time_sec: Optional[float] = None
    detection_latency_sec: Optional[float] = None
    in_flight_at_kill: List[str] = field(default_factory=list)
    workers_before: int = 0
    workers_after: int = 0
    recovered_on_survivors: bool = True



def _timed_call(fn: Callable, task_id: str, payload: Any) -> dict:
    from distributed import get_worker
    start = time.time()
    value = fn(payload)
    return {
        "task_id": task_id,
        "value": value,
        "worker": get_worker().address,
        "start": start,
        "end": time.time(),
    }


def sleepy_chunk_stats(payload):
    chunk, delay = payload
    time.sleep(delay)
    return float(chunk.sum()), int(chunk.shape[0])



class FaultToleranceController:
    def __init__(self, n_workers: int = 4, threads_per_worker: int = 1,
                 client: Optional[Client] = None,
                 on_event: Optional[Callable[[RecoveryEvent], None]] = None):
        self.on_event = on_event
        self._own = client is None
        if client is None:
            # processes=True is REQUIRED (a thread "worker" cannot be killed on its own)
            self.cluster = LocalCluster(n_workers=n_workers,
                                        threads_per_worker=threads_per_worker,
                                        processes=True, dashboard_address=None)
            self.client = Client(self.cluster)
        else:
            self.client = client
            self.cluster = getattr(client, "cluster", None)
        self._events: List[RecoveryEvent] = []
        self._lock = threading.Lock()
        self._t0 = time.time()

    def _emit(self, kind: str, detail: str):
        ev = RecoveryEvent(round(time.time() - self._t0, 4), kind, detail)
        with self._lock:
            self._events.append(ev)
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                pass

    def worker_addresses(self) -> List[str]:
        return sorted(self.client.scheduler_info()["workers"].keys())

    def _kill_worker(self, addr: str):
        """Hard-kill the worker PROCESS and make sure it is NOT auto-restarted,
        so the remaining work must be rescheduled on the survivors."""
        nanny = None
        for n in getattr(self.cluster, "workers", {}).values():
            if getattr(n, "worker_address", None) == addr:
                nanny = n
        if nanny is not None:
            pid = nanny.process.process.pid
            try:
                nanny.status = Status.closing_gracefully
            except Exception:
                pass
            psutil.Process(pid).kill()
        else:  # external cluster (crash the worker from the inside)
            try:
                self.client.run(os._exit, 1, workers=[addr])
            except Exception:
                pass

    def _kill_when_ready(self, futures, fraction, timeout, info):
        total = len(futures)
        need = max(1, int(total * fraction))
        deadline = time.time() + timeout
        while time.time() < deadline:
            done = sum(1 for f in futures if f.status == "finished")
            if done >= total:
                self._emit("kill_skipped", "run finished before the kill trigger")
                return
            if done >= need:
                break
            time.sleep(0.02)
        proc = self.client.processing()
        proc = {w: ks for w, ks in proc.items() if w in self.worker_addresses()}
        if not proc:
            return
        victim = max(proc, key=lambda w: len(proc[w]))
        key_to_id = {f.key: tid for f, tid in zip(futures, info["ids"])}
        inflight_keys = list(proc[victim])
        info["in_flight_ids"] = [key_to_id[k] for k in inflight_keys if k in key_to_id]

        info["kill_t"] = time.time() - self._t0
        self._kill_worker(victim)
        info["victim"] = victim
        self._emit("worker_killed",
                   f"killed {victim} with {len(info['in_flight_ids'])} task(s) in flight")

        t_kill = time.time()
        while victim in self.worker_addresses():
            if time.time() - t_kill > 30:
                return
            time.sleep(0.02)
        info["detect_latency"] = time.time() - t_kill
        self._emit("failure_detected",
                   f"scheduler dropped {victim} after {info['detect_latency']:.2f}s; "
                   f"{len(self.worker_addresses())} worker(s) remain")

        inflight_futs = [f for f in futures if f.key in set(inflight_keys)]
        for f in as_completed(inflight_futs):
            r = f.result()
            self._emit("task_recovered", f"{r['task_id']} re-ran on surviving worker {r['worker']}")



    
    def run(self, task_fn: Callable, payloads: Sequence[Any], kill: bool = True,
            kill_after_fraction: float = 0.3, kill_timeout_sec: float = 60.0
            ) -> FaultToleranceResult:
        payloads = list(payloads)
        n = len(payloads)
        ids = [f"task-{i:04d}" for i in range(n)]
        self._events = []
        self._t0 = time.time()
        before = self.worker_addresses()

        futures = self.client.map(_timed_call, [task_fn] * n, ids, payloads, pure=False)

        info = {"ids": ids}
        killer = None
        if kill and len(before) >= 2:
            killer = threading.Thread(target=self._kill_when_ready, daemon=True,
                                      args=(futures, kill_after_fraction, kill_timeout_sec, info))
            killer.start()
        elif kill:
            self._emit("kill_skipped", "need at least 2 workers to demonstrate recovery")

        raw = self.client.gather(futures)
        if killer:
            killer.join(timeout=30)
        elapsed = time.time() - self._t0
        self._emit("run_complete", f"{n} tasks finished in {elapsed:.2f}s")

        victim = info.get("victim")
        kill_t = info.get("kill_t")
        in_flight = set(info.get("in_flight_ids", []))

        timeline: List[TaskEvent] = []
        for r in raw:
            status = "recovered" if r["task_id"] in in_flight else "completed"
            timeline.append(TaskEvent(r["worker"], r["task_id"],
                                      round(r["start"] - self._t0, 4),
                                      round(r["end"] - self._t0, 4), status))
        for tid in in_flight:
            timeline.append(TaskEvent(victim, tid, round(kill_t, 4), round(kill_t, 4), "failed"))
        timeline.sort(key=lambda e: e.start_sec)

        ok = True
        if victim is not None:
            ok = all(not (r["worker"] == victim and (r["end"] - self._t0) > kill_t) for r in raw)

        return FaultToleranceResult(
            results=[r["value"] for r in raw],
            task_timeline=timeline,
            recovery_events=list(self._events),
            elapsed_sec=elapsed,
            killed_worker=victim,
            kill_time_sec=kill_t,
            detection_latency_sec=info.get("detect_latency"),
            in_flight_at_kill=sorted(in_flight),
            workers_before=len(before),
            workers_after=len(self.worker_addresses()),
            recovered_on_survivors=ok,
        )

    def close(self):
        if self._own:
            self.client.close()
            self.cluster.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":  # quick demo (python -m core.fault_tolerance)
    import numpy as np
    data = np.arange(1, 2401, dtype=float)
    chunks = [(c, 0.4) for c in np.array_split(data, 24)]
    with FaultToleranceController(n_workers=4, on_event=lambda e: print(f"[{e.t_sec:6.2f}s] {e.kind}: {e.detail}")) as ctrl:
        out = ctrl.run(sleepy_chunk_stats, chunks, kill=True)
    total = sum(v[0] for v in out.results)
    print("sum =", total, "expected =", data.sum(), "| workers", out.workers_before, "->", out.workers_after)
