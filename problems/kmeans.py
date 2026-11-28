import os
import time
import psutil
import numpy as np
from multiprocessing import Pool
from typing import Callable, Dict, List, Optional, Tuple

from core.schemas import ExperimentConfig, ExperimentResult
from data.dataset_manager import get_dataset


def _init_centroids(data: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
    """Deterministically pick K unique starting points so all 3 modes start identically."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(data.shape[0], size=n_clusters, replace=False)
    return data[indices].astype(np.float64, copy=True)


def _split_chunks(data: np.ndarray, chunk_size: int) -> List[np.ndarray]:
    """Split dataset into contiguous chunks of size chunk_size."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    return [data[i : i + chunk_size] for i in range(0, data.shape[0], chunk_size)]


def _get_worker_id() -> str:
    """Identify the current worker (Dask worker address if in Dask, else OS process ID)."""
    try:
        from dask.distributed import get_worker
        return get_worker().address
    except Exception:
        return f"worker-{os.getpid()}"


def _process_chunk(
    args: Tuple[np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float, str, float]:
    """
    Core map function executed by a single process, MP worker, or Dask worker.
    Computes cluster assignments, partial coordinate sums, point counts, and partial inertia.
    """
    chunk, centroids = args
    t0 = time.perf_counter()

    # Vectorized squared Euclidean distance: ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x @ c.T
    c32 = centroids.astype(chunk.dtype, copy=False)
    x_sq = np.sum(chunk * chunk, axis=1, keepdims=True)
    c_sq = np.sum(c32 * c32, axis=1)
    dists_sq = x_sq + c_sq - 2.0 * (chunk @ c32.T)
    np.maximum(dists_sq, 0.0, out=dists_sq)

    labels = np.argmin(dists_sq, axis=1)
    min_dists = dists_sq[np.arange(chunk.shape[0]), labels]
    partial_inertia = float(np.sum(min_dists, dtype=np.float64))

    k, d = centroids.shape
    partial_counts = np.bincount(labels, minlength=k).astype(np.int64)
    partial_sums = np.zeros((k, d), dtype=np.float64)
    for cluster_idx in range(k):
        mask = labels == cluster_idx
        if np.any(mask):
            partial_sums[cluster_idx] = np.sum(chunk[mask], axis=0, dtype=np.float64)

    elapsed = time.perf_counter() - t0
    return partial_sums, partial_counts, partial_inertia, _get_worker_id(), elapsed


def _process_chunk_dask(
    chunk: np.ndarray, centroids: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float, str, float]:
    """Dask-friendly wrapper that accepts a scattered chunk future + centroids."""
    return _process_chunk((chunk, centroids))


def _update_centroids(
    old_centroids: np.ndarray,
    total_sums: np.ndarray,
    total_counts: np.ndarray,
) -> np.ndarray:
    """Compute new centroids from aggregated partial sums and counts."""
    new_centroids = old_centroids.copy()
    non_empty = total_counts > 0
    new_centroids[non_empty] = total_sums[non_empty] / total_counts[non_empty, None]
    return new_centroids


def _current_ram_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def run_kmeans_sequential(
    data: np.ndarray,
    n_clusters: int,
    max_iter: int = 100,
    tol: float = 1e-4,
    seed: int = 42,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    """Mode 1: Single-process sequential K-Means."""
    t_start = time.perf_counter()
    peak_ram = _current_ram_mb()
    centroids = _init_centroids(data, n_clusters, seed)

    converged = False
    inertia = 0.0
    iterations = 0
    worker_times: Dict[str, float] = {}
    task_dist: Dict[str, int] = {}

    for it in range(1, max_iter + 1):
        iterations = it
        sums, counts, inertia, wid, elapsed = _process_chunk((data, centroids))
        worker_times[wid] = worker_times.get(wid, 0.0) + elapsed
        task_dist[wid] = task_dist.get(wid, 0) + 1

        new_centroids = _update_centroids(centroids, sums, counts)
        shift = float(np.linalg.norm(new_centroids - centroids))
        centroids = new_centroids
        peak_ram = max(peak_ram, _current_ram_mb())

        if progress_callback:
            progress_callback(it, max_iter)

        if shift <= tol:
            converged = True
            break

    total_time = time.perf_counter() - t_start
    return {
        "centroids": centroids,
        "iterations": iterations,
        "converged": converged,
        "inertia": inertia,
        "total_time_sec": total_time,
        "worker_times": worker_times,
        "task_distribution": task_dist,
        "comm_overhead_sec": 0.0,
        "peak_ram_mb": peak_ram,
    }


def run_kmeans_multiprocessing(
    data: np.ndarray,
    n_clusters: int,
    num_workers: int = 4,
    chunk_size: int = 10_000,
    max_iter: int = 100,
    tol: float = 1e-4,
    seed: int = 42,
    scheduling_policy: str = "dynamic",
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    """Mode 2: Multi-core K-Means using Python multiprocessing."""
    t_start = time.perf_counter()
    peak_ram = _current_ram_mb()
    centroids = _init_centroids(data, n_clusters, seed)
    chunks = _split_chunks(data, chunk_size)

    converged = False
    inertia = 0.0
    iterations = 0
    worker_times: Dict[str, float] = {}
    task_dist: Dict[str, int] = {}
    comm_overhead = 0.0

    with Pool(processes=num_workers) as pool:
        for it in range(1, max_iter + 1):
            iterations = it
            iter_t0 = time.perf_counter()
            tasks = [(chunk, centroids) for chunk in chunks]

            if scheduling_policy == "static":
                mp_chunk = max(1, len(tasks) // num_workers)
                results = pool.map(_process_chunk, tasks, chunksize=mp_chunk)
            else:
                results = list(pool.imap_unordered(_process_chunk, tasks, chunksize=1))

            iter_wall = time.perf_counter() - iter_t0

            total_sums = np.zeros_like(centroids, dtype=np.float64)
            total_counts = np.zeros(n_clusters, dtype=np.int64)
            inertia = 0.0
            iter_worker_times: Dict[str, float] = {}

            for p_sums, p_counts, p_inertia, wid, elapsed in results:
                total_sums += p_sums
                total_counts += p_counts
                inertia += p_inertia
                worker_times[wid] = worker_times.get(wid, 0.0) + elapsed
                iter_worker_times[wid] = iter_worker_times.get(wid, 0.0) + elapsed
                task_dist[wid] = task_dist.get(wid, 0) + 1

            max_compute = max(iter_worker_times.values()) if iter_worker_times else 0.0
            comm_overhead += max(0.0, iter_wall - max_compute)

            new_centroids = _update_centroids(centroids, total_sums, total_counts)
            shift = float(np.linalg.norm(new_centroids - centroids))
            centroids = new_centroids
            peak_ram = max(peak_ram, _current_ram_mb())

            if progress_callback:
                progress_callback(it, max_iter)

            if shift <= tol:
                converged = True
                break

    total_time = time.perf_counter() - t_start
    return {
        "centroids": centroids,
        "iterations": iterations,
        "converged": converged,
        "inertia": inertia,
        "total_time_sec": total_time,
        "worker_times": worker_times,
        "task_distribution": task_dist,
        "comm_overhead_sec": comm_overhead,
        "peak_ram_mb": peak_ram,
    }


def run_kmeans_dask(
    data: np.ndarray,
    n_clusters: int,
    num_workers: int = 4,
    chunk_size: int = 10_000,
    max_iter: int = 100,
    tol: float = 1e-4,
    seed: int = 42,
    client=None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    """Mode 3: Distributed K-Means using Dask Distributed."""
    from dask.distributed import Client, LocalCluster

    t_start = time.perf_counter()
    peak_ram = _current_ram_mb()
    centroids = _init_centroids(data, n_clusters, seed)
    chunks = _split_chunks(data, chunk_size)

    owns_client = client is None
    cluster = None
    if owns_client:
        cluster = LocalCluster(n_workers=num_workers, threads_per_worker=1)
        client = Client(cluster)

    converged = False
    inertia = 0.0
    iterations = 0
    worker_times: Dict[str, float] = {}
    task_dist: Dict[str, int] = {}
    comm_overhead = 0.0

    try:
        # Scatter data chunks once so workers reuse them across iterations
        t_scatter = time.perf_counter()
        scattered_chunks = client.scatter(chunks)
        comm_overhead += time.perf_counter() - t_scatter

        for it in range(1, max_iter + 1):
            iterations = it
            iter_t0 = time.perf_counter()

            futures = [
                client.submit(_process_chunk_dask, chunk_fut, centroids)
                for chunk_fut in scattered_chunks
            ]
            results = client.gather(futures)
            iter_wall = time.perf_counter() - iter_t0

            total_sums = np.zeros_like(centroids, dtype=np.float64)
            total_counts = np.zeros(n_clusters, dtype=np.int64)
            inertia = 0.0
            iter_worker_times: Dict[str, float] = {}

            for p_sums, p_counts, p_inertia, wid, elapsed in results:
                total_sums += p_sums
                total_counts += p_counts
                inertia += p_inertia
                worker_times[wid] = worker_times.get(wid, 0.0) + elapsed
                iter_worker_times[wid] = iter_worker_times.get(wid, 0.0) + elapsed
                task_dist[wid] = task_dist.get(wid, 0) + 1

            max_compute = max(iter_worker_times.values()) if iter_worker_times else 0.0
            comm_overhead += max(0.0, iter_wall - max_compute)

            new_centroids = _update_centroids(centroids, total_sums, total_counts)
            shift = float(np.linalg.norm(new_centroids - centroids))
            centroids = new_centroids
            peak_ram = max(peak_ram, _current_ram_mb())

            if progress_callback:
                progress_callback(it, max_iter)

            if shift <= tol:
                converged = True
                break
    finally:
        if owns_client:
            client.close()
            cluster.close()

    total_time = time.perf_counter() - t_start
    return {
        "centroids": centroids,
        "iterations": iterations,
        "converged": converged,
        "inertia": inertia,
        "total_time_sec": total_time,
        "worker_times": worker_times,
        "task_distribution": task_dist,
        "comm_overhead_sec": comm_overhead,
        "peak_ram_mb": peak_ram,
    }


def run_kmeans(
    config: ExperimentConfig,
    data: Optional[np.ndarray] = None,
    client=None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> ExperimentResult:
    """Unified entry point matching core/schemas.py."""
    if data is None:
        data = get_dataset(config)

    n_clusters = config.params.get("n_clusters", 5)
    max_iter = config.params.get("max_iter", 100)
    tol = config.params.get("tol", 1e-4)

    if config.mode == "sequential":
        out = run_kmeans_sequential(
            data, n_clusters, max_iter, tol, config.seed, progress_callback
        )
    elif config.mode == "multiprocessing":
        out = run_kmeans_multiprocessing(
            data,
            n_clusters,
            config.num_workers,
            config.chunk_size,
            max_iter,
            tol,
            config.seed,
            config.scheduling_policy,
            progress_callback,
        )
    elif config.mode == "dask":
        out = run_kmeans_dask(
            data,
            n_clusters,
            config.num_workers,
            config.chunk_size,
            max_iter,
            tol,
            config.seed,
            client,
            progress_callback,
        )
    else:
        raise ValueError(f"Unsupported mode: {config.mode}")

    return ExperimentResult(
        config=config,
        total_time_sec=out["total_time_sec"],
        worker_times=out["worker_times"],
        peak_ram_mb=out["peak_ram_mb"],
        comm_overhead_sec=out["comm_overhead_sec"],
        task_distribution=out["task_distribution"],
        algorithm_output={
            "centroids": out["centroids"].tolist(),
            "iterations": out["iterations"],
            "converged": out["converged"],
            "inertia": out["inertia"],
        },
    )


if __name__ == "__main__":
    # Quick end-to-end test across all 3 modes on 100,000 points
    test_data = get_dataset(
        ExperimentConfig(
            algorithm="kmeans",
            mode="sequential",
            dataset_size=100_000,
            params={"n_clusters": 5, "n_features": 2},
            seed=42,
        )
    )

    results = {}
    for mode in ["sequential", "multiprocessing", "dask"]:
        cfg = ExperimentConfig(
            algorithm="kmeans",
            mode=mode,
            dataset_size=100_000,
            params={"n_clusters": 5, "max_iter": 100, "tol": 1e-4},
            num_workers=4,
            chunk_size=10_000,
            seed=42,
        )
        res = run_kmeans(cfg, data=test_data)
        results[mode] = res
        out = res.algorithm_output
        print(
            f"[{mode:15s}] time={res.total_time_sec:.3f}s | "
            f"iters={out['iterations']} | inertia={out['inertia']:.2f} | "
            f"comm_overhead={res.comm_overhead_sec:.3f}s"
        )

    # Verify all 3 modes produce identical centroids
    c_seq = np.array(results["sequential"].algorithm_output["centroids"])
    c_mp = np.array(results["multiprocessing"].algorithm_output["centroids"])
    c_dask = np.array(results["dask"].algorithm_output["centroids"])
    print(f"Max diff (Seq vs MP):   {np.max(np.abs(c_seq - c_mp)):.2e}")
    print(f"Max diff (Seq vs Dask): {np.max(np.abs(c_seq - c_dask)):.2e}")