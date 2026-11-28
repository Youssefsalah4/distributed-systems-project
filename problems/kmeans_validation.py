import argparse
import csv
import os
import time
import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.metrics import adjusted_rand_score

from core.schemas import ExperimentConfig
from data.dataset_manager import generate_synthetic_dataset
from problems.kmeans import _init_centroids, run_kmeans


def _predict_labels(data: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    c32 = centroids.astype(data.dtype, copy=False)
    x_sq = np.sum(data * data, axis=1, keepdims=True)
    c_sq = np.sum(c32 * c32, axis=1)
    dists_sq = x_sq + c_sq - 2.0 * (data @ c32.T)
    return np.argmin(dists_sq, axis=1)


def validate_against_sklearn(
    n_samples: int = 50_000, n_clusters: int = 5, seed: int = 42
) -> None:
    """
    Validate manual K-Means (all 3 modes) against scikit-learn using identical
    starting centroids so centroid positions, inertia, and labels can be compared directly.
    """
    print(f"=== Validating Manual K-Means vs scikit-learn ({n_samples:,} pts, K={n_clusters}) ===")
    data = generate_synthetic_dataset(
        n_samples=n_samples, n_features=2, n_centers=n_clusters, seed=seed
    )
    init_c = _init_centroids(data, n_clusters, seed)

    # Reference scikit-learn run with the exact same starting centroids
    t0 = time.perf_counter()
    sk = SklearnKMeans(
        n_clusters=n_clusters,
        init=init_c,
        n_init=1,
        max_iter=100,
        tol=1e-4,
        algorithm="lloyd",
        random_state=seed,
    )
    sk_labels = sk.fit_predict(data.astype(np.float64))
    sk_time = time.perf_counter() - t0
    print(
        f"[sklearn        ] time={sk_time:.3f}s | iters={sk.n_iter_} | inertia={sk.inertia_:.2f}"
    )

    for mode in ["sequential", "multiprocessing", "dask"]:
        cfg = ExperimentConfig(
            algorithm="kmeans",
            mode=mode,
            dataset_size=n_samples,
            params={"n_clusters": n_clusters, "max_iter": 100, "tol": 1e-4},
            num_workers=4,
            chunk_size=10_000,
            seed=seed,
        )
        res = run_kmeans(cfg, data=data)
        out = res.algorithm_output
        manual_c = np.array(out["centroids"])
        manual_labels = _predict_labels(data, manual_c)

        centroid_diff = float(np.max(np.abs(manual_c - sk.cluster_centers_)))
        inertia_rel_err = abs(out["inertia"] - sk.inertia_) / max(sk.inertia_, 1e-9)
        ari = adjusted_rand_score(sk_labels, manual_labels)

        print(
            f"[{mode:15s}] time={res.total_time_sec:.3f}s | iters={out['iterations']} | "
            f"centroid_diff={centroid_diff:.2e} | inertia_err={inertia_rel_err:.2e} | ARI={ari:.6f}"
        )


def run_benchmarks(output_csv: str = "problems/kmeans_benchmarks.csv") -> None:
    """
    Execute all required K-Means experiments:
    1. Dataset scaling: 10,000 | 100,000 | 1,000,000 points across all 3 modes
    2. Varying number of clusters (K = 3, 5, 10)
    3. Varying number of workers (1, 2, 4)
    4. Chunk-size optimization (100, 1,000, 10,000, 50,000)
    """
    rows = []

    def record(exp_group: str, cfg: ExperimentConfig, data: np.ndarray) -> None:
        res = run_kmeans(cfg, data=data)
        out = res.algorithm_output
        row = {
            "experiment": exp_group,
            "mode": cfg.mode,
            "dataset_size": cfg.dataset_size,
            "n_clusters": cfg.params["n_clusters"],
            "num_workers": cfg.num_workers,
            "chunk_size": cfg.chunk_size,
            "time_sec": round(res.total_time_sec, 4),
            "comm_overhead_sec": round(res.comm_overhead_sec, 4),
            "peak_ram_mb": round(res.peak_ram_mb, 2),
            "iterations": out["iterations"],
            "converged": out["converged"],
            "inertia": round(out["inertia"], 2),
        }
        rows.append(row)
        print(
            f"[{exp_group:14s}] {cfg.mode:15s} | N={cfg.dataset_size:>9,} | "
            f"K={cfg.params['n_clusters']:>2} | W={cfg.num_workers} | "
            f"chunk={cfg.chunk_size:>6,} | time={row['time_sec']:.3f}s | iters={row['iterations']}"
        )

    # 1. Dataset Size Scaling (10k, 100k, 1M)
    print("\n--- Experiment 1: Dataset Size Scaling (10k, 100k, 1M) ---")
    for n in [10_000, 100_000, 1_000_000]:
        data = generate_synthetic_dataset(n_samples=n, n_features=2, n_centers=5, seed=42)
        chunk = 2_500 if n == 10_000 else (25_000 if n == 100_000 else 100_000)
        for mode in ["sequential", "multiprocessing", "dask"]:
            cfg = ExperimentConfig(
                algorithm="kmeans",
                mode=mode,
                dataset_size=n,
                params={"n_clusters": 5, "max_iter": 100, "tol": 1e-4},
                num_workers=4,
                chunk_size=chunk,
                seed=42,
            )
            record("size_scaling", cfg, data)

    # 2. Varying Cluster Count K (on 100k points)
    print("\n--- Experiment 2: Varying Cluster Count (K = 3, 5, 10) ---")
    data_100k = generate_synthetic_dataset(n_samples=100_000, n_features=2, n_centers=5, seed=42)
    for k in [3, 5, 10]:
        for mode in ["sequential", "multiprocessing", "dask"]:
            cfg = ExperimentConfig(
                algorithm="kmeans",
                mode=mode,
                dataset_size=100_000,
                params={"n_clusters": k, "max_iter": 100, "tol": 1e-4},
                num_workers=4,
                chunk_size=25_000,
                seed=42,
            )
            record("varying_k", cfg, data_100k)

    # 3. Varying Worker Count (on 100k points)
    print("\n--- Experiment 3: Varying Workers (1, 2, 4) ---")
    for w in [1, 2, 4]:
        for mode in ["multiprocessing", "dask"]:
            cfg = ExperimentConfig(
                algorithm="kmeans",
                mode=mode,
                dataset_size=100_000,
                params={"n_clusters": 5, "max_iter": 100, "tol": 1e-4},
                num_workers=w,
                chunk_size=25_000,
                seed=42,
            )
            record("varying_workers", cfg, data_100k)

    # 4. Chunk-Size Optimization (on 100k points)
    print("\n--- Experiment 4: Chunk-Size Optimization (100, 1k, 10k, 50k) ---")
    for csize in [100, 1_000, 10_000, 50_000]:
        cfg = ExperimentConfig(
            algorithm="kmeans",
            mode="multiprocessing",
            dataset_size=100_000,
            params={"n_clusters": 5, "max_iter": 100, "tol": 1e-4},
            num_workers=4,
            chunk_size=csize,
            seed=42,
        )
        record("chunk_size", cfg, data_100k)

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} benchmark runs to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="K-Means Validation & Benchmarks")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run the full 10k/100k/1M benchmark suite and save CSV",
    )
    args = parser.parse_args()

    validate_against_sklearn()
    if args.benchmark:
        run_benchmarks()