import os
import numpy as np
from typing import Optional
from core.schemas import ExperimentConfig


def generate_synthetic_dataset(
    n_samples: int,
    n_features: int = 2,
    n_centers: int = 5,
    cluster_std: float = 1.5,
    seed: int = 42,
    dtype=np.float32,
) -> np.ndarray:
    """
    Generate synthetic clustered numerical data (Gaussian blobs) in pure NumPy.
    Uses float32 by default to keep memory usage low at 1,000,000+ points.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be greater than 0.")
    if n_features <= 0:
        raise ValueError("n_features must be greater than 0.")
    if n_centers <= 0:
        raise ValueError("n_centers must be greater than 0.")

    rng = np.random.default_rng(seed)

    # Spread cluster centers apart so K-Means has distinct clusters to converge on
    centers = rng.uniform(-50.0, 50.0, size=(n_centers, n_features)).astype(dtype)

    # Assign each point to a center and add Gaussian noise
    cluster_ids = rng.integers(0, n_centers, size=n_samples)
    noise = rng.normal(0.0, cluster_std, size=(n_samples, n_features)).astype(dtype)
    data = centers[cluster_ids] + noise

    return data


def load_csv_dataset(file_path: str, dtype=np.float32) -> np.ndarray:
    """
    Load a numerical CSV dataset, automatically skipping a header row if present.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()

    if not first_line:
        raise ValueError("The uploaded CSV file is empty.")

    # Detect whether the first row is a text header
    skip_header = 0
    try:
        [float(val) for val in first_line.split(",")]
    except ValueError:
        skip_header = 1

    data = np.loadtxt(file_path, delimiter=",", skiprows=skip_header, dtype=dtype)

    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.size == 0 or np.isnan(data).any():
        raise ValueError("CSV contains missing or non-numeric values.")

    return data


def save_csv_dataset(data: np.ndarray, file_path: str) -> None:
    """Save a 2D NumPy array to CSV with auto-generated feature headers."""
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    header = ",".join(f"f{i}" for i in range(data.shape[1]))
    np.savetxt(file_path, data, delimiter=",", header=header, comments="", fmt="%.6f")


def get_dataset(config: ExperimentConfig) -> np.ndarray:
    """
    Entry point used by the Engine/GUI: loads an uploaded CSV if dataset_path
    is set, otherwise generates a synthetic dataset from config parameters.
    """
    if config.dataset_path:
        return load_csv_dataset(config.dataset_path)

    n_features = config.params.get("n_features", 2)
    n_centers = config.params.get("n_clusters", 5)
    cluster_std = config.params.get("cluster_std", 1.5)

    return generate_synthetic_dataset(
        n_samples=config.dataset_size,
        n_features=n_features,
        n_centers=n_centers,
        cluster_std=cluster_std,
        seed=config.seed,
    )


if __name__ == "__main__":
    import time

    # Quick sanity test: 1,000,000 points + CSV round-trip
    t0 = time.perf_counter()
    big_data = generate_synthetic_dataset(n_samples=1_000_000, n_features=2, n_centers=5, seed=42)
    t1 = time.perf_counter()
    print(f"Generated {big_data.shape} ({big_data.nbytes / 1e6:.2f} MB) in {t1 - t0:.3f}s")

    # Test CSV save & reload on a small sample
    sample_path = "data/test_sample.csv"
    save_csv_dataset(big_data[:100], sample_path)
    loaded = load_csv_dataset(sample_path)
    print(f"CSV round-trip OK: shape={loaded.shape}, max_diff={np.max(np.abs(big_data[:100] - loaded)):.2e}")
    os.remove(sample_path)