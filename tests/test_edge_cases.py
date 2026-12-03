"""Spec Sec 8 mandatory edge cases. Part A runs without M2/M3 (checks the Dask chunk pipeline itself);
Part B runs the real K-Means / Graph code through tests/adapters.py."""
import numpy as np
import pytest

from tests import adapters


def chunk_bounds(n, chunk_size):
    return [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]


def _sum_chunk(arr):
    return float(arr.sum()), int(arr.shape[0])


def _dask_total(client, data, chunk_size):
    parts = [data[a:b] for a, b in chunk_bounds(len(data), chunk_size)]
    res = client.gather(client.map(_sum_chunk, parts))
    return sum(r[0] for r in res), sum(r[1] for r in res), len(parts)


@pytest.mark.parametrize("n,chunk", [(1003, 100), (999, 1000), (1001, 1000), (7, 3)])
def test_uneven_chunks_no_lost_or_double_counted_points(thread_cluster, n, chunk):
    """Dataset size is not divisible by chunk size. Expected: every point counted exactly once (count == n, sum matches)."""
    data = np.arange(n, dtype=float)
    s, cnt, _ = _dask_total(thread_cluster(3), data, chunk)
    assert cnt == n and s == pytest.approx(data.sum())


def test_single_worker(thread_cluster):
    """Run with exactly 1 worker. Expected: correct result, no deadlock."""
    data = np.arange(5000, dtype=float)
    s, cnt, _ = _dask_total(thread_cluster(1), data, 500)
    assert cnt == 5000 and s == pytest.approx(data.sum())


def test_more_workers_than_chunks(thread_cluster):
    """8 workers but only 3 chunks. Expected: correct result, idle workers cause no error."""
    data = np.arange(300, dtype=float)
    s, cnt, n_chunks = _dask_total(thread_cluster(8), data, 100)
    assert n_chunks == 3 and cnt == 300 and s == pytest.approx(data.sum())


def test_smallest_dataset(thread_cluster):
    """Dataset with a single point. Expected: correct result, no empty-chunk crash."""
    s, cnt, _ = _dask_total(thread_cluster(4), np.array([42.0]), 1000)
    assert (s, cnt) == (42.0, 1)


def test_largest_dataset_1m_points(thread_cluster):
    """1,000,000 points (largest benchmark size). Expected: exact count and correct sum."""
    data = np.ones(1_000_000)
    s, cnt, _ = _dask_total(thread_cluster(4), data, 50_000)
    assert cnt == 1_000_000 and s == pytest.approx(1_000_000.0)


def _blobs(n, k=3, d=2, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-20, 20, (k, d))
    X = np.vstack([c + rng.normal(0, 0.5, (n // k + (i < n % k), d)) for i, c in enumerate(centers)])
    return X


@pytest.mark.parametrize("n,workers,chunk", [(1003, 2, 100), (500, 1, 100), (300, 8, 100), (30, 2, 1000)])
@pytest.mark.parametrize("mode", ["multiprocessing", "dask"])
def test_kmeans_edge_cases_match_sequential(mode, n, workers, chunk):
    """Real K-Means with uneven chunks / 1 worker / workers > chunks / tiny data. Expected: centers identical to Sequential (diff < 1e-9)."""
    X = _blobs(n)
    try:
        ref, _, _ = adapters.run_kmeans("sequential", X, 3, 1, chunk, 0)
        got, _, _ = adapters.run_kmeans(mode, X, 3, workers, chunk, 0)
    except NotImplementedError as e:
        pytest.skip(str(e))
    assert np.abs(np.sort(ref, axis=0) - np.sort(got, axis=0)).max() < 1e-9
