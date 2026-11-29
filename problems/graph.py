from __future__ import annotations

import heapq
import logging
import math
import multiprocessing as mp
import os
import pickle
import platform
import statistics
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "DESCRIPTION", "GraphConfig", "CSRGraph", "run_graph", "compare_modes",
    "generate_graph", "load_edge_list", "bfs", "dijkstra", "shortest_path",
    "benchmark_sweep", "export_rows_csv",
]

DESCRIPTION = (
    "Graph Processing: generates (or loads) a large directed/undirected network and "
    "runs BFS, shortest paths (Dijkstra), PageRank and degree centrality. "
    "Source-node searches are split across workers; PageRank iterations are "
    "synchronised after every step."
)

ALGORITHMS = ("bfs", "shortest_path", "pagerank", "degree")
MODES = ("sequential", "multiprocessing", "distributed")
MAX_CHUNKS = 5000


@dataclass
class GraphConfig:
    algorithm: str = "all"
    mode: str = "sequential"
    num_nodes: int = 10_000
    num_edges: int = 50_000
    density: float = 0.0
    graph_type: str = "random"
    directed: bool = True
    weighted: bool = True
    dataset_path: str = ""
    workers: int = 4
    chunk_size: int = 0
    num_sources: int = 64
    seed: int = 42
    scheduling: str = "dynamic"
    load_balance: bool = False
    damping: float = 0.85
    tolerance: float = 1e-8
    max_iterations: int = 100
    repetitions: int = 1
    max_retries: int = 2
    fault_mode: str = "none"
    fault_task_index: int = 0
    dask_scheduler: str = ""
    sample_resources: bool = True

    def validate(self) -> None:
        self.mode = _normalise_mode(self.mode)
        self.algorithm = str(self.algorithm).lower().strip()
        if self.algorithm != "all":
            algos = [a.strip() for a in self.algorithm.split(",") if a.strip()]
            bad = [a for a in algos if a not in ALGORITHMS]
            if bad or not algos:
                raise ValueError(f"Unknown algorithm(s) {bad or self.algorithm!r}; "
                                 f"choose from {ALGORITHMS} or 'all'")
        if self.num_nodes < 2:
            raise ValueError("num_nodes must be at least 2")
        if not self.dataset_path:
            if self.num_edges <= 0 and not (0.0 < self.density <= 1.0):
                raise ValueError("Give num_edges > 0 or a density in (0, 1]")
        if self.graph_type not in ("random", "powerlaw"):
            raise ValueError("graph_type must be 'random' or 'powerlaw'")
        if self.workers < 1:
            raise ValueError("workers must be >= 1")
        if self.chunk_size < 0:
            raise ValueError("chunk_size must be >= 0 (0 = automatic)")
        if self.num_sources < 1:
            raise ValueError("num_sources must be >= 1")
        if self.scheduling not in ("dynamic", "static"):
            raise ValueError("scheduling must be 'dynamic' or 'static'")
        if not (0.0 < self.damping < 1.0):
            raise ValueError("damping must be in (0, 1)")
        if self.tolerance <= 0 or self.max_iterations < 1:
            raise ValueError("tolerance must be > 0 and max_iterations >= 1")
        if self.repetitions < 1:
            raise ValueError("repetitions must be >= 1")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.fault_mode not in ("none", "exception", "crash_worker"):
            raise ValueError("fault_mode must be none | exception | crash_worker")

    def algorithms(self) -> List[str]:
        if self.algorithm == "all":
            return list(ALGORITHMS)
        return [a.strip() for a in self.algorithm.split(",") if a.strip()]


_ALIASES = {
    "num_workers": "workers", "n_workers": "workers",
    "execution_mode": "mode", "random_seed": "seed",
    "nodes": "num_nodes", "edges": "num_edges", "dataset_size": "num_nodes",
    "chunksize": "chunk_size", "n_repetitions": "repetitions",
}


def _normalise_mode(mode: str) -> str:
    m = str(mode).lower().strip().replace("-", "").replace("_", "").replace(" ", "")
    table = {
        "sequential": "sequential", "seq": "sequential", "mode1": "sequential",
        "multiprocessing": "multiprocessing", "multicore": "multiprocessing",
        "mp": "multiprocessing", "mode2": "multiprocessing",
        "distributed": "distributed", "dask": "distributed", "mode3": "distributed",
    }
    if m not in table:
        raise ValueError(f"Unknown mode {mode!r}; choose sequential, multiprocessing or distributed")
    return table[m]


def _coerce_config(config: Any) -> GraphConfig:
    if isinstance(config, GraphConfig):
        cfg = replace(config)
    elif isinstance(config, dict):
        known = {f.name for f in fields(GraphConfig)}
        kwargs = {}
        for k, v in config.items():
            k = _ALIASES.get(k, k)
            if k in known:
                kwargs[k] = v
        cfg = GraphConfig(**kwargs)
    else:
        raise TypeError("config must be a GraphConfig or a dict")
    cfg.validate()
    return cfg


class CSRGraph:
    """Directed weighted graph in compressed-sparse-row form (out- and in-edges)."""

    def __init__(self, n, indptr, indices, weights, in_indptr, in_src, out_deg):
        self.n = int(n)
        self.indptr = indptr
        self.indices = indices
        self.weights = weights
        self.in_indptr = in_indptr
        self.in_src = in_src
        self.out_deg = out_deg
        self._lists = None

    @property
    def m(self) -> int:
        return int(self.indptr[-1])

    @classmethod
    def from_edges(cls, n: int, src, dst, w=None) -> "CSRGraph":
        src = np.asarray(src, dtype=np.int64)
        dst = np.asarray(dst, dtype=np.int64)
        w = np.ones(len(src), dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
        order = np.argsort(src, kind="stable")
        indices = dst[order].astype(np.int32)
        weights = w[order]
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(src, minlength=n), out=indptr[1:])
        order_in = np.argsort(dst, kind="stable")
        in_src = src[order_in].astype(np.int32)
        in_indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(dst, minlength=n), out=in_indptr[1:])
        out_deg = np.bincount(src, minlength=n).astype(np.int64)
        return cls(n, indptr, indices, weights, in_indptr, in_src, out_deg)

    def lists(self):
        """Python-list copies used by the heap-based Dijkstra (faster than numpy scalars)."""
        if self._lists is None:
            self._lists = (self.indptr.tolist(), self.indices.tolist(), self.weights.tolist())
        return self._lists

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_lists"] = None
        return state

    def info(self) -> Dict[str, Any]:
        n, m = self.n, self.m
        in_deg = np.diff(self.in_indptr)
        return {
            "nodes": n, "edges": m,
            "density": m / (n * (n - 1)) if n > 1 else 0.0,
            "avg_degree": m / n,
            "max_out_degree": int(self.out_deg.max()) if n else 0,
            "max_in_degree": int(in_deg.max()) if n else 0,
        }


def generate_graph(num_nodes: int, num_edges: int = 0, density: float = 0.0,
                   graph_type: str = "random", directed: bool = True,
                   weighted: bool = True, seed: int = 42,
                   ensure_connected: bool = True) -> CSRGraph:
    n = int(num_nodes)
    rng = np.random.default_rng(seed)
    max_pairs = n * (n - 1)
    target = int(num_edges) if num_edges > 0 else int(round(density * max_pairs))
    target = max(1, min(target, max_pairs))
    base_target = target if directed else max(1, target // 2)

    ring_keys = np.empty(0, dtype=np.int64)
    if ensure_connected and base_target >= n:
        i = np.arange(n, dtype=np.int64)
        ring_keys = i * n + (i + 1) % n
    need_random = base_target - len(ring_keys)

    rk = np.empty(0, dtype=np.int64)
    for _ in range(100):
        if len(rk) >= need_random:
            break
        k = int((need_random - len(rk)) * 1.15) + 16
        s = rng.integers(0, n, k, dtype=np.int64)
        if graph_type == "powerlaw":
            d = np.minimum((n * rng.random(k) ** 3).astype(np.int64), n - 1)
        else:
            d = rng.integers(0, n, k, dtype=np.int64)
        keep = s != d
        new = s[keep] * n + d[keep]
        rk = np.union1d(rk, np.setdiff1d(new, ring_keys))
    if len(rk) > need_random:
        rk = rng.permutation(rk)[:max(need_random, 0)]

    keys = np.concatenate([ring_keys, rk])
    src, dst = keys // n, keys % n
    w = (rng.integers(1, 11, len(keys)).astype(np.float64) if weighted
         else np.ones(len(keys), dtype=np.float64))
    if not directed:
        src, dst = np.concatenate([src, dst]), np.concatenate([dst, src])
        w = np.concatenate([w, w])
        _, idx = np.unique(src * n + dst, return_index=True)
        src, dst, w = src[idx], dst[idx], w[idx]
    return CSRGraph.from_edges(n, src, dst, w)


def load_edge_list(path: str, directed: bool = True) -> CSRGraph:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Graph dataset not found: {path}")
    s_list, d_list, w_list = [], [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] in "#%":
                continue
            parts = line.replace(",", " ").replace("\t", " ").split()
            if len(parts) < 2:
                continue
            try:
                a, b = float(parts[0]), float(parts[1])
                w = float(parts[2]) if len(parts) > 2 else 1.0
            except ValueError:
                continue
            s_list.append(a)
            d_list.append(b)
            w_list.append(w)
    if not s_list:
        raise ValueError("The edge-list file contains no valid edges")
    src = np.asarray(s_list, dtype=np.int64)
    dst = np.asarray(d_list, dtype=np.int64)
    w = np.asarray(w_list, dtype=np.float64)
    if (w < 0).any():
        raise ValueError("Negative edge weights are not supported (Dijkstra)")
    ids, inverse = np.unique(np.concatenate([src, dst]), return_inverse=True)
    n = len(ids)
    src, dst = inverse[:len(src)], inverse[len(src):]
    keep = src != dst
    src, dst, w = src[keep], dst[keep], w[keep]
    if not directed:
        src, dst = np.concatenate([src, dst]), np.concatenate([dst, src])
        w = np.concatenate([w, w])
    _, idx = np.unique(src * n + dst, return_index=True)
    return CSRGraph.from_edges(n, src[idx], dst[idx], w[idx])


def bfs(graph: CSRGraph, source: int) -> np.ndarray:
    """Hop distance from `source` to every node (-1 = unreachable)."""
    if not (0 <= source < graph.n):
        raise ValueError(f"source {source} out of range")
    indptr, indices = graph.indptr, graph.indices
    dist = np.full(graph.n, -1, dtype=np.int32)
    dist[source] = 0
    frontier = np.array([source], dtype=np.int64)
    depth = 0
    while frontier.size:
        starts = indptr[frontier]
        counts = indptr[frontier + 1] - starts
        total = int(counts.sum())
        if total == 0:
            break
        offsets = np.cumsum(counts) - counts
        idx = np.arange(total, dtype=np.int64) + np.repeat(starts - offsets, counts)
        nbrs = indices[idx]
        nbrs = nbrs[dist[nbrs] < 0]
        if nbrs.size == 0:
            break
        nbrs = np.unique(nbrs)
        depth += 1
        dist[nbrs] = depth
        frontier = nbrs.astype(np.int64)
    return dist


def dijkstra(graph: CSRGraph, source: int, with_parents: bool = False):
    """Weighted shortest-path distances from `source` (inf = unreachable)."""
    if not (0 <= source < graph.n):
        raise ValueError(f"source {source} out of range")
    indptr, indices, weights = graph.lists()
    inf = math.inf
    dist = [inf] * graph.n
    parent = [-1] * graph.n if with_parents else None
    dist[source] = 0.0
    heap = [(0.0, source)]
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        d, u = pop(heap)
        if d > dist[u]:
            continue
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            nd = d + weights[k]
            if nd < dist[v]:
                dist[v] = nd
                if parent is not None:
                    parent[v] = u
                push(heap, (nd, v))
    arr = np.asarray(dist, dtype=np.float64)
    return (arr, parent) if with_parents else arr


def shortest_path(graph: CSRGraph, source: int, target: int) -> Tuple[float, List[int]]:
    """(distance, node list) of the cheapest path source -> target, or (inf, [])."""
    if not (0 <= target < graph.n):
        raise ValueError(f"target {target} out of range")
    dist, parent = dijkstra(graph, source, with_parents=True)
    if not math.isfinite(dist[target]):
        return math.inf, []
    path, node = [], target
    while node != -1:
        path.append(node)
        node = parent[node]
    return float(dist[target]), path[::-1]


def _bfs_task(g: CSRGraph, payload, extra):
    out = []
    for s in payload:
        dist = bfs(g, int(s))
        reach = dist >= 0
        out.append((int(s), int(reach.sum()), int(dist.max()), float(dist[reach].sum())))
    return out


def _sp_task(g: CSRGraph, payload, extra):
    out = []
    for s in payload:
        dist = dijkstra(g, int(s))
        fin = np.isfinite(dist)
        out.append((int(s), int(fin.sum()), float(dist[fin].max()), float(dist[fin].sum())))
    return out


def _pagerank_task(g: CSRGraph, payload, extra):
    """New 'pull' sums for nodes [a, b): sum over in-edges of rank[u]/outdeg[u]."""
    a, b = payload
    e0, e1 = int(g.in_indptr[a]), int(g.in_indptr[b])
    counts = np.diff(g.in_indptr[a:b + 1])
    owner = np.repeat(np.arange(b - a), counts)
    return np.bincount(owner, weights=extra[g.in_src[e0:e1]], minlength=b - a)


def _degree_task(g: CSRGraph, payload, extra):
    a, b = payload
    return np.diff(g.indptr[a:b + 1]), np.diff(g.in_indptr[a:b + 1])


_TASKS: Dict[str, Callable] = {
    "bfs": _bfs_task, "shortest_path": _sp_task,
    "pagerank": _pagerank_task, "degree": _degree_task,
}


_G: Optional[CSRGraph] = None


def _init_worker(graph: CSRGraph) -> None:
    global _G
    _G = graph


def _noop() -> int:
    time.sleep(0.1)
    return os.getpid()


def _maybe_inject_fault(fault: Optional[dict], task_id: int) -> None:
    """Fails exactly once (first attempt of one task); a marker file makes retries succeed."""
    if not fault or fault["mode"] == "none" or task_id != fault["task_id"]:
        return
    try:
        fd = os.open(fault["marker"], os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        return
    if fault["mode"] == "crash_worker" and mp.current_process().name != "MainProcess":
        os._exit(1)
    raise RuntimeError(f"injected fault in task {task_id}")


def _execute(fn_name: str, graph, payload, extra, task_id: int, fault) -> dict:
    if graph is None:
        graph = _G
    t0 = time.perf_counter()
    try:
        _maybe_inject_fault(fault, task_id)
        result = _TASKS[fn_name](graph, payload, extra)
        ok, err = True, None
    except Exception as exc:
        result, ok, err = None, False, f"{type(exc).__name__}: {exc}"
    return {"ok": ok, "result": result, "error": err, "task_id": task_id,
            "elapsed": time.perf_counter() - t0,
            "worker": f"{platform.node()}:{os.getpid()}"}


def _run_unit(fn_name: str, items, extra, fault):
    """A unit = one or more tasks executed back-to-back in one worker process."""
    return [(i, _execute(fn_name, None, p, extra, tid, fault)) for i, tid, p in items]


class StopRequested(Exception):
    pass


class TaskFailure(RuntimeError):
    pass


class ResourceSampler:
    """Background sampling of system CPU % and RAM of this process tree (needs psutil)."""

    def __init__(self, interval: float = 0.25, enabled: bool = True):
        self.interval = interval
        self.enabled = enabled
        try:
            import psutil
            self._ps = psutil if enabled else None
        except ImportError:
            self._ps = None
        self.samples: List[Tuple[float, float]] = []
        self.latest: Dict[str, Optional[float]] = {"cpu": None, "memory_mb": None}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _read(self):
        if self._ps is None:
            return None, None
        cpu = self._ps.cpu_percent(None)
        mem = 0
        try:
            me = self._ps.Process()
            for p in [me] + me.children(recursive=True):
                try:
                    mem += p.memory_info().rss
                except Exception:
                    pass
        except Exception:
            pass
        return cpu, mem / 2 ** 20

    def _loop(self):
        while not self._stop.wait(self.interval):
            cpu, mem = self._read()
            if cpu is not None:
                self.samples.append((cpu, mem))
                self.latest = {"cpu": cpu, "memory_mb": mem}

    def start(self):
        if self._ps is not None:
            self._ps.cpu_percent(None)
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> Dict[str, Optional[float]]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if not self.samples:
            return {"cpu_avg": None, "cpu_peak": None, "memory_avg_mb": None, "memory_peak_mb": None}
        cpu = [s[0] for s in self.samples]
        mem = [s[1] for s in self.samples]
        return {"cpu_avg": round(statistics.fmean(cpu), 2), "cpu_peak": round(max(cpu), 2),
                "memory_avg_mb": round(statistics.fmean(mem), 2),
                "memory_peak_mb": round(max(mem), 2)}


class _RunState:
    """Everything one repetition collects: tasks, failures, events, progress."""

    def __init__(self, cfg: GraphConfig, progress_cb, stop_event):
        self.cfg = cfg
        self.progress_cb = progress_cb
        self.stop_event = stop_event
        self.t0 = time.perf_counter()
        self.run_id = uuid.uuid4().hex[:8]
        self.records: List[dict] = []
        self.events: List[str] = []
        self.failed_tasks = 0
        self.recovered_tasks = 0
        self.worker_failures = 0
        self.crash_accounted = False
        self.expected = 0
        self.task_counter = 0
        self.bytes_sent = 0
        self.serialization_s = 0.0
        self.active_workers = 0
        self.stage = ""
        self.sampler: Optional[ResourceSampler] = None
        self._last_emit = 0.0
        self.fault = None
        if cfg.fault_mode != "none":
            marker = os.path.join(tempfile.gettempdir(), f"graph_fault_{self.run_id}.marker")
            self.fault = {"mode": cfg.fault_mode, "task_id": cfg.fault_task_index, "marker": marker}

    def log(self, msg: str) -> None:
        self.events.append(f"[{time.perf_counter() - self.t0:8.3f}s] {msg}")

    def check_stop(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise StopRequested()

    def add_expected(self, n: int) -> None:
        self.expected += n

    def add_record(self, rec: dict) -> None:
        self.records.append({"task_id": rec["task_id"], "elapsed": rec["elapsed"],
                             "worker": rec["worker"], "stage": self.stage})
        self.emit()

    def emit(self, final: bool = False) -> None:
        if not self.progress_cb:
            return
        now = time.perf_counter()
        if not final and now - self._last_emit < 0.05:
            return
        self._last_emit = now
        done = len(self.records)
        frac = 1.0 if final else (min(0.99, done / self.expected) if self.expected else 0.0)
        latest = self.sampler.latest if self.sampler else {}
        info = {"stage": self.stage, "completed_tasks": done, "failed_tasks": self.failed_tasks,
                "total_tasks": self.expected, "active_workers": self.active_workers,
                "cpu_percent": latest.get("cpu"), "memory_mb": latest.get("memory_mb"),
                "elapsed": now - self.t0}
        try:
            self.progress_cb(frac, info)
        except Exception:
            pass

    def close(self) -> None:
        if self.fault:
            try:
                os.remove(self.fault["marker"])
            except OSError:
                pass


class _Runner:
    """Executes lists of tasks; subclasses decide *where* they run."""
    name = "base"

    def __init__(self, graph: CSRGraph, cfg: GraphConfig):
        self.graph, self.cfg = graph, cfg
        self.workers = 1
        self.state: Optional[_RunState] = None

    def start(self) -> None: ...

    def close(self, abort: bool = False) -> None: ...

    def run_tasks(self, fn_name: str, payloads: list, extra=None) -> list:
        st = self.state
        base = st.task_counter
        st.task_counter += len(payloads)
        st.check_stop()
        if not payloads:
            return []
        self._account_comm(payloads, extra)
        return self._run(fn_name, payloads, extra, base)

    def _account_comm(self, payloads, extra) -> None:
        return None

    def _measure_comm(self, payloads, extra, extra_copies: int) -> None:
        st = self.state
        t0 = time.perf_counter()
        pay_b = len(pickle.dumps(payloads[0], protocol=pickle.HIGHEST_PROTOCOL))
        ext_b = len(pickle.dumps(extra, protocol=pickle.HIGHEST_PROTOCOL)) if extra is not None else 0
        dt = time.perf_counter() - t0
        st.bytes_sent += pay_b * len(payloads) + ext_b * extra_copies
        st.serialization_s += dt * max(1, len(payloads) // 4 + 1)

    def _run(self, fn_name, payloads, extra, base) -> list:
        raise NotImplementedError


class _SequentialRunner(_Runner):
    name = "sequential"

    def _run(self, fn_name, payloads, extra, base):
        st, cfg = self.state, self.cfg
        results = []
        for i, payload in enumerate(payloads):
            tid = base + i
            failed = False
            for attempt in range(cfg.max_retries + 1):
                st.check_stop()
                rec = _execute(fn_name, self.graph, payload, extra, tid, st.fault)
                if rec["ok"]:
                    results.append(rec["result"])
                    st.add_record(rec)
                    if failed:
                        st.recovered_tasks += 1
                        st.log(f"Task {tid} recovered on retry {attempt}")
                    break
                failed = True
                st.failed_tasks += 1
                st.log(f"Task {tid} failed (attempt {attempt + 1}): {rec['error']}")
            else:
                raise TaskFailure(f"Task {tid} failed after {cfg.max_retries + 1} attempts: {rec['error']}")
        return results


class _MultiprocessingRunner(_Runner):
    name = "multiprocessing"

    def start(self):
        self.workers = self.cfg.workers
        self.state.active_workers = self.workers
        self._make_pool()
        for f in [self.pool.submit(_noop) for _ in range(self.workers)]:
            f.result()

    def _make_pool(self):
        self.pool = ProcessPoolExecutor(
            max_workers=self.workers, mp_context=mp.get_context("spawn"),
            initializer=_init_worker, initargs=(self.graph,))

    def _kill_pool(self):
        procs = list((getattr(self.pool, "_processes", None) or {}).values())
        try:
            self.pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass

    def close(self, abort: bool = False):
        if not hasattr(self, "pool"):
            return
        if abort:
            self._kill_pool()
        else:
            self.pool.shutdown(wait=True)

    def _account_comm(self, payloads, extra):
        copies = len(payloads) if self.cfg.scheduling == "dynamic" else self.workers
        self._measure_comm(payloads, extra, copies)

    def _run(self, fn_name, payloads, extra, base):
        st, cfg = self.state, self.cfg
        n = len(payloads)
        results: list = [None] * n
        attempts = [0] * n
        pending = set(range(n))
        failed_once: set = set()
        crashes_here = 0
        try:
            while pending:
                st.check_stop()
                order = sorted(pending)
                if cfg.scheduling == "static":
                    units = [order[j::self.workers] for j in range(self.workers)]
                    units = [u for u in units if u]
                else:
                    units = [[i] for i in order]
                futs, broken = {}, False
                try:
                    for unit in units:
                        items = [(i, base + i, payloads[i]) for i in unit]
                        futs[self.pool.submit(_run_unit, fn_name, items, extra, st.fault)] = unit
                except BrokenProcessPool:
                    broken = True
                for f in as_completed(list(futs)):
                    st.check_stop()
                    unit = futs[f]
                    try:
                        out = f.result()
                    except BrokenProcessPool:
                        broken = True
                        continue
                    except Exception as exc:
                        out = [(i, {"ok": False, "task_id": base + i,
                                    "error": f"{type(exc).__name__}: {exc}"}) for i in unit]
                    for i, rec in out:
                        if rec["ok"]:
                            results[i] = rec["result"]
                            pending.discard(i)
                            st.add_record(rec)
                            if i in failed_once:
                                failed_once.discard(i)
                                st.recovered_tasks += 1
                                st.log(f"Task {base + i} recovered after retry")
                        else:
                            attempts[i] += 1
                            failed_once.add(i)
                            st.failed_tasks += 1
                            st.log(f"Task {base + i} failed (attempt {attempts[i]}): {rec['error']}")
                            if attempts[i] > cfg.max_retries:
                                raise TaskFailure(f"Task {base + i} failed {attempts[i]} times: {rec['error']}")
                if broken:
                    st.worker_failures += 1
                    st.failed_tasks += 1
                    st.crash_accounted = True
                    crashes_here += 1
                    st.log(f"Worker process died unexpectedly (failure #{st.worker_failures}); "
                           f"rebuilding the pool and rescheduling {len(pending)} unfinished task(s)")
                    if st.worker_failures > cfg.max_retries + 1:
                        raise TaskFailure("Too many worker failures; giving up")
                    self._kill_pool()
                    self._make_pool()
        except BaseException:
            self._kill_pool()
            raise
        st.recovered_tasks += crashes_here
        if crashes_here:
            st.log(f"All unfinished tasks were rescheduled and completed after {crashes_here} worker failure(s)")
        return results


class _DaskRunner(_Runner):
    name = "distributed"

    def start(self):
        try:
            from distributed import Client, LocalCluster
        except ImportError as exc:
            raise RuntimeError("Distributed mode needs Dask: pip install \"dask[distributed]\"") from exc
        cfg, st = self.cfg, self.state
        self.cluster = None
        if cfg.dask_scheduler:
            self.client = Client(cfg.dask_scheduler)
        else:
            self.cluster = LocalCluster(n_workers=cfg.workers, threads_per_worker=1, processes=True,
                                        dashboard_address=None, silence_logs=logging.ERROR)
            self.client = Client(self.cluster)
        try:
            import cloudpickle
            cloudpickle.register_pickle_by_value(sys.modules[__name__])
        except Exception:
            pass
        self.client.wait_for_workers(1 if cfg.dask_scheduler else cfg.workers, timeout=120)
        self._workers_seen = set(self.client.scheduler_info()["workers"])
        self.workers = len(self._workers_seen)
        st.active_workers = self.workers
        self.gfut = self.client.scatter([self.graph], broadcast=True, hash=False)[0]
        self._last_poll = 0.0
        st.log(f"Dask cluster ready with {self.workers} worker(s)")

    def close(self, abort: bool = False):
        for obj in (getattr(self, "client", None), getattr(self, "cluster", None)):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass

    def _account_comm(self, payloads, extra):
        self._measure_comm(payloads, extra, self.workers)

    def _poll_workers(self):
        now = time.perf_counter()
        if now - self._last_poll < 0.5:
            return
        self._last_poll = now
        try:
            current = set(self.client.scheduler_info()["workers"])
        except Exception:
            return
        st = self.state
        for lost in sorted(self._workers_seen - current):
            st.log(f"Worker lost: {lost}")
        for new in sorted(current - self._workers_seen):
            st.log(f"Worker joined: {new}")
        self._workers_seen |= current
        st.active_workers = len(current)

    def _run(self, fn_name, payloads, extra, base):
        from distributed import as_completed as dask_as_completed
        st, cfg = self.state, self.cfg
        n = len(payloads)
        results: list = [None] * n
        attempts = [0] * n
        failed_once: set = set()
        extra_f = self.client.scatter([extra], broadcast=True, hash=False)[0] if extra is not None else None
        addrs = sorted(self.client.scheduler_info()["workers"])
        static = cfg.scheduling == "static" and bool(addrs)

        def submit(i):
            kw = {"pure": False, "key": f"{fn_name}-{base + i}-{attempts[i]}-{st.run_id}"}
            if static:
                kw["workers"] = [addrs[i % len(addrs)]]
                kw["allow_other_workers"] = True
            return self.client.submit(_execute, fn_name, self.gfut, payloads[i], extra_f,
                                      base + i, st.fault, **kw)

        owner: Dict[str, int] = {}
        live = []
        try:
            for i in range(n):
                f = submit(i)
                owner[f.key] = i
                live.append(f)
            ac = dask_as_completed(live)
            for f in ac:
                st.check_stop()
                self._poll_workers()
                i = owner.pop(f.key)
                try:
                    rec = f.result()
                except Exception as exc:
                    rec = {"ok": False, "task_id": base + i, "error": f"{type(exc).__name__}: {exc}"}
                if rec["ok"]:
                    results[i] = rec["result"]
                    st.add_record(rec)
                    if i in failed_once:
                        st.recovered_tasks += 1
                        st.log(f"Task {base + i} recovered after retry")
                else:
                    attempts[i] += 1
                    failed_once.add(i)
                    st.failed_tasks += 1
                    st.log(f"Task {base + i} failed (attempt {attempts[i]}): {rec['error']}")
                    if attempts[i] > cfg.max_retries:
                        raise TaskFailure(f"Task {base + i} failed {attempts[i]} times: {rec['error']}")
                    nf = submit(i)
                    owner[nf.key] = i
                    ac.add(nf)
        except BaseException:
            try:
                self.client.cancel(list(live))
            except Exception:
                pass
            raise

        if (st.fault and st.fault["mode"] == "crash_worker" and not st.crash_accounted
                and os.path.exists(st.fault["marker"])):
            st.crash_accounted = True
            st.worker_failures += 1
            st.failed_tasks += 1
            st.recovered_tasks += 1
            st.log("A worker was terminated during the run; Dask detected the loss, "
                   "restarted the worker and rescheduled its unfinished task(s)")
        self._poll_workers()
        return results


def _make_runner(graph: CSRGraph, cfg: GraphConfig) -> _Runner:
    return {"sequential": _SequentialRunner, "multiprocessing": _MultiprocessingRunner,
            "distributed": _DaskRunner}[cfg.mode](graph, cfg)


def _make_node_chunks(g: CSRGraph, cfg: GraphConfig, workers: int, state: _RunState):
    """Contiguous node ranges [a, b). With load_balance each chunk gets ~equal edge work."""
    n = g.n
    size = cfg.chunk_size if cfg.chunk_size > 0 else max(1, math.ceil(n / (max(workers, 1) * 4)))
    k = max(1, math.ceil(n / size))
    if k > MAX_CHUNKS:
        state.log(f"chunk_size={size} would create {k} tasks; capped at {MAX_CHUNKS}")
        k = MAX_CHUNKS
    if cfg.load_balance:
        cost = g.in_indptr + np.arange(n + 1)
        bounds = np.searchsorted(cost, np.linspace(0, cost[-1], k + 1))
    else:
        bounds = np.linspace(0, n, k + 1).astype(np.int64) if cfg.chunk_size <= 0 or k == MAX_CHUNKS\
            else np.append(np.arange(0, n, size), n)
    bounds = np.unique(np.clip(bounds, 0, n))
    bounds[0], bounds[-1] = 0, n
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def _make_source_chunks(sources: np.ndarray, cfg: GraphConfig, workers: int, state: _RunState):
    k = len(sources)
    size = cfg.chunk_size if cfg.chunk_size > 0 else max(1, math.ceil(k / (max(workers, 1) * 4)))
    if math.ceil(k / size) > MAX_CHUNKS:
        size = math.ceil(k / MAX_CHUNKS)
        state.log(f"Source chunk size raised to {size} (cap of {MAX_CHUNKS} tasks)")
    return [[int(s) for s in sources[i:i + size]] for i in range(0, k, size)]


def _summarise_sources(per_source: list, kind: str) -> dict:
    flat = [t for part in per_source for t in part]
    reach = sum(t[1] for t in flat)
    dist_sum = sum(t[3] for t in flat)
    denom = reach - len(flat)
    return {
        "num_sources": len(flat),
        "avg_reachable_nodes": reach / len(flat),
        "max_" + ("depth" if kind == "bfs" else "distance"): max(t[2] for t in flat),
        "avg_" + ("hops" if kind == "bfs" else "path_cost"): (dist_sum / denom) if denom > 0 else 0.0,
        "total_reachable": reach,
        "distance_checksum": dist_sum,
        "first_sources": [{"source": t[0], "reachable": t[1], "max": t[2]} for t in flat[:10]],
    }


def _top(arr: np.ndarray, k: int = 10):
    idx = np.argsort(-arr, kind="stable")[:k]
    return [{"node": int(i), "value": float(arr[i])} for i in idx]


def _run_algorithms(runner: _Runner, g: CSRGraph, cfg: GraphConfig, st: _RunState, raw: dict):
    algos = cfg.algorithms()
    workers = runner.workers
    n = g.n
    rng = np.random.default_rng(cfg.seed + 1)
    sources = np.sort(rng.choice(n, size=min(cfg.num_sources, n), replace=False))
    src_chunks = _make_source_chunks(sources, cfg, workers, st)
    node_chunks = _make_node_chunks(g, cfg, workers, st)

    for a in algos:
        if a in ("bfs", "shortest_path"):
            st.add_expected(len(src_chunks))
        elif a == "pagerank":
            st.add_expected(cfg.max_iterations * len(node_chunks))
        elif a == "degree":
            st.add_expected(len(node_chunks))

    results, phase_times = {}, {}
    for a in algos:
        st.stage = a
        st.log(f"Starting {a} ({runner.name}, {cfg.scheduling} scheduling)")
        t0 = time.perf_counter()
        if a in ("bfs", "shortest_path"):
            parts = runner.run_tasks(a, src_chunks)
            results[a] = _summarise_sources(parts, a)
            results[a]["tasks"] = len(src_chunks)
        elif a == "pagerank":
            results[a] = _drive_pagerank(runner, g, cfg, st, node_chunks, raw)
        else:
            parts = runner.run_tasks("degree", node_chunks)
            out_d = np.concatenate([p[0] for p in parts])
            in_d = np.concatenate([p[1] for p in parts])
            den = max(n - 1, 1)
            raw["out_degree"], raw["in_degree"] = out_d, in_d
            results[a] = {
                "top_nodes_by_in_centrality": [{"node": t["node"], "value": t["value"] / den} for t in _top(in_d.astype(float))],
                "top_nodes_by_out_centrality": [{"node": t["node"], "value": t["value"] / den} for t in _top(out_d.astype(float))],
                "max_in_centrality": float(in_d.max()) / den,
                "max_out_centrality": float(out_d.max()) / den,
                "avg_centrality": float(out_d.mean()) / den,
                "tasks": len(node_chunks),
            }
        phase_times[a] = time.perf_counter() - t0
        st.log(f"Finished {a} in {phase_times[a]:.3f}s")
    return results, phase_times


def _drive_pagerank(runner, g, cfg, st, chunks, raw) -> dict:
    n, d = g.n, cfg.damping
    r = np.full(n, 1.0 / n)
    out = g.out_deg
    dangling_mask = out == 0
    inv = np.zeros(n)
    inv[~dangling_mask] = 1.0 / out[~dangling_mask]
    converged, err, it = False, float("inf"), 0
    for it in range(1, cfg.max_iterations + 1):
        st.check_stop()
        contrib = r * inv
        dangling = float(r[dangling_mask].sum())
        parts = runner.run_tasks("pagerank", chunks, extra=contrib)
        pull = np.concatenate(parts)
        new = (1.0 - d) / n + d * (pull + dangling / n)
        err = float(np.abs(new - r).sum())
        r = new
        if err < cfg.tolerance:
            converged = True
            break
    st.expected -= (cfg.max_iterations - it) * len(chunks)
    raw["pagerank"] = r
    return {"iterations": it, "converged": converged, "final_error": err,
            "rank_sum": float(r.sum()), "top_nodes": _top(r),
            "tasks_per_iteration": len(chunks), "tasks": it * len(chunks)}


def _summarise_state(st: _RunState, wall: float, workers: int, mode: str, sampler_stats: dict) -> dict:
    times = [r["elapsed"] for r in st.records]
    busy: Dict[str, float] = {}
    per_worker_tasks: Dict[str, int] = {}
    for r in st.records:
        busy[r["worker"]] = busy.get(r["worker"], 0.0) + r["elapsed"]
        per_worker_tasks[r["worker"]] = per_worker_tasks.get(r["worker"], 0) + 1
    total_busy = sum(busy.values())
    mean_busy = total_busy / len(busy) if busy else 0.0
    parallel = mode != "sequential"
    overhead = max(0.0, wall - total_busy / max(workers, 1)) if parallel else 0.0
    return {
        "mode": mode,
        "workers": workers,
        "workers_used": len(busy),
        "completed_tasks": len(st.records),
        "failed_tasks": st.failed_tasks,
        "recovered_tasks": st.recovered_tasks,
        "worker_failures": st.worker_failures,
        "task_time_avg": statistics.fmean(times) if times else 0.0,
        "task_time_min": min(times) if times else 0.0,
        "task_time_max": max(times) if times else 0.0,
        "task_times": times,
        "worker_busy_time": busy,
        "worker_task_counts": per_worker_tasks,
        "worker_utilization": {w: (b / wall if wall > 0 else 0.0) for w, b in busy.items()},
        "overall_utilization": (total_busy / (max(workers, 1) * wall)) if wall > 0 else 0.0,
        "load_imbalance_ratio": (max(busy.values()) / mean_busy) if mean_busy > 0 else 1.0,
        "communication_overhead_s": overhead,
        "serialization_estimate_s": st.serialization_s if parallel else 0.0,
        "bytes_sent_estimate": st.bytes_sent if parallel else 0,
        **sampler_stats,
    }


def run_graph(config: Any,
              progress_callback: Optional[Callable[[float, dict], None]] = None,
              stop_event: Optional[Any] = None,
              graph: Optional[CSRGraph] = None,
              keep_raw: bool = False) -> dict:
    cfg = _coerce_config(config)

    t_gen = time.perf_counter()
    if graph is None:
        if cfg.dataset_path:
            graph = load_edge_list(cfg.dataset_path, directed=cfg.directed)
        else:
            graph = generate_graph(cfg.num_nodes, cfg.num_edges, cfg.density, cfg.graph_type,
                                   cfg.directed, cfg.weighted, cfg.seed)
    gen_time = time.perf_counter() - t_gen
    ginfo = graph.info()
    ginfo["generation_time"] = gen_time
    cfg_view = asdict(cfg)
    cfg_view["num_nodes"], cfg_view["num_edges"] = ginfo["nodes"], ginfo["edges"]

    runner = _make_runner(graph, cfg)
    status, error = "completed", None
    times: List[float] = []
    results: dict = {}
    phase_times: dict = {}
    metrics: dict = {}
    events: List[str] = []
    raw: dict = {}
    startup = 0.0
    state: Optional[_RunState] = None
    started = False

    try:
        for rep in range(cfg.repetitions):
            state = _RunState(cfg, progress_callback, stop_event)
            runner.state = state
            sampler = ResourceSampler(enabled=cfg.sample_resources)
            state.sampler = sampler
            if not started:
                t_s = time.perf_counter()
                state.stage = "startup"
                state.log(f"Starting {cfg.mode} runner")
                runner.start()
                started = True
                startup = time.perf_counter() - t_s
            state.t0 = time.perf_counter()
            sampler.start()
            t0 = time.perf_counter()
            rep_raw: dict = {}
            try:
                results, phase_times = _run_algorithms(runner, graph, cfg, state, rep_raw)
                raw = rep_raw
            except StopRequested:
                status = "stopped"
                state.log("Run stopped by the user")
            except TaskFailure as exc:
                status, error = "failed", str(exc)
                state.log(f"Run failed: {exc}")
            wall = time.perf_counter() - t0
            stats = sampler.stop()
            metrics = _summarise_state(state, wall, runner.workers, cfg.mode, stats)
            events = list(state.events)
            if status != "completed":
                times.append(wall)
                break
            times.append(wall)
            state.emit(final=True)
            state.close()
    except StopRequested:
        status = "stopped"
    except Exception as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        if state is not None:
            events = list(state.events) + [f"Run failed: {error}"]
    finally:
        runner.close(abort=(status != "completed"))
        if state is not None:
            state.close()

    exec_time = statistics.fmean(times) if times else 0.0
    out = {
        "problem": "graph", "status": status, "error": error,
        "algorithm": cfg.algorithm, "mode": cfg.mode,
        "config": cfg_view, "graph_info": ginfo,
        "execution_time": exec_time,
        "execution_times": times,
        "execution_time_std": statistics.pstdev(times) if len(times) > 1 else 0.0,
        "startup_time": startup,
        "phase_times": phase_times,
        "results": results,
        "metrics": metrics,
        "events": events,
    }
    if keep_raw:
        out["_raw"] = raw
    return out


def compare_modes(config: Any, modes: Sequence[str] = MODES,
                  progress_callback=None, stop_event=None) -> dict:
    cfg = _coerce_config(config)
    modes = sorted({_normalise_mode(m) for m in modes}, key=lambda m: MODES.index(m))
    if cfg.dataset_path:
        graph = load_edge_list(cfg.dataset_path, directed=cfg.directed)
    else:
        graph = generate_graph(cfg.num_nodes, cfg.num_edges, cfg.density, cfg.graph_type,
                               cfg.directed, cfg.weighted, cfg.seed)
    runs, rows, base = {}, [], None
    for mode in modes:
        res = run_graph(replace(cfg, mode=mode), progress_callback, stop_event, graph=graph)
        runs[mode] = res
        t = res["execution_time"]
        if mode == "sequential" and res["status"] == "completed":
            base = t
        workers = 1 if mode == "sequential" else res["metrics"].get("workers", cfg.workers)
        speedup = (base / t) if (base and t > 0 and res["status"] == "completed") else None
        rows.append({"mode": mode, "status": res["status"], "workers": workers, "time_s": t,
                     "speedup": speedup,
                     "efficiency": (speedup / workers) if speedup is not None else None,
                     "memory_peak_mb": res["metrics"].get("memory_peak_mb"),
                     "communication_overhead_s": res["metrics"].get("communication_overhead_s")})
        if res["status"] == "stopped":
            break
    return {"rows": rows, "runs": runs}


def benchmark_sweep(config: Any,
                    sizes: Optional[Sequence[Tuple[int, int]]] = None,
                    densities: Optional[Sequence[float]] = None,
                    modes: Sequence[str] = MODES,
                    progress_callback=None, stop_event=None) -> dict:
    cfg = _coerce_config(config)
    points = []
    for n, m in (sizes or []):
        points.append(("size", replace(cfg, num_nodes=int(n), num_edges=int(m), density=0.0, dataset_path="")))
    for d in (densities or []):
        if not 0.0 < float(d) <= 1.0:
            raise ValueError("densities must be in (0, 1]")
        points.append(("density", replace(cfg, num_edges=0, density=float(d), dataset_path="")))
    if not points:
        raise ValueError("Give sizes=[(nodes, edges), ...] and/or densities=[...]")
    rows = []
    for kind, c in points:
        if stop_event is not None and stop_event.is_set():
            break
        cmp = compare_modes(c, modes, progress_callback, stop_event)
        for r in cmp["rows"]:
            run = cmp["runs"][r["mode"]]
            gi, m = run["graph_info"], run["metrics"]
            rows.append({"sweep": kind, "nodes": gi["nodes"], "edges": gi["edges"],
                         "density": gi["density"], **r,
                         "bytes_sent": m.get("bytes_sent_estimate"),
                         "load_imbalance": m.get("load_imbalance_ratio")})
    return {"rows": rows}


def export_rows_csv(rows: Sequence[dict], path: str) -> None:
    import csv
    if not rows:
        raise ValueError("No rows to export")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _main() -> None:
    import argparse
    import json
    p = argparse.ArgumentParser(description="Problem 2 - graph processing")
    p.add_argument("--algorithm", default="all")
    p.add_argument("--mode", default="sequential")
    p.add_argument("--nodes", type=int, default=10_000)
    p.add_argument("--edges", type=int, default=50_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=0)
    p.add_argument("--sources", type=int, default=64)
    p.add_argument("--scheduling", default="dynamic")
    p.add_argument("--graph-type", default="random")
    p.add_argument("--load-balance", action="store_true")
    p.add_argument("--fault", default="none")
    p.add_argument("--compare", action="store_true", help="run all three modes and print speedup")
    a = p.parse_args()
    cfg = GraphConfig(algorithm=a.algorithm, mode=a.mode, num_nodes=a.nodes, num_edges=a.edges,
                      workers=a.workers, chunk_size=a.chunk_size, num_sources=a.sources,
                      scheduling=a.scheduling, graph_type=a.graph_type,
                      load_balance=a.load_balance, fault_mode=a.fault)
    if a.compare:
        out = compare_modes(cfg)
        print(f"{'mode':16}{'status':11}{'workers':>8}{'time(s)':>10}{'speedup':>9}{'effic.':>8}")
        for r in out["rows"]:
            sp = f"{r['speedup']:.2f}" if r["speedup"] is not None else "-"
            ef = f"{r['efficiency']:.2f}" if r["efficiency"] is not None else "-"
            print(f"{r['mode']:16}{r['status']:11}{r['workers']:>8}{r['time_s']:>10.3f}{sp:>9}{ef:>8}")
    else:
        res = run_graph(cfg, progress_callback=lambda f, i: None)
        res["metrics"].pop("task_times", None)
        print(json.dumps({k: res[k] for k in ("status", "error", "mode", "execution_time", "startup_time",
                                              "phase_times", "graph_info", "metrics", "events")},
                         indent=2, default=str))


if __name__ == "__main__":
    _main()
