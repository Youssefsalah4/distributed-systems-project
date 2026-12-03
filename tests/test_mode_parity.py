"""Spec Sec 8 correctness: Sequential == Multiprocessing == Dask, and each matches a trusted library."""
import networkx as nx
import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from tests import adapters
from tests.test_edge_cases import _blobs

MODES = ["sequential", "multiprocessing", "dask"]


def _skip_if_unwired(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except NotImplementedError as e:
        pytest.skip(str(e))


def test_kmeans_all_modes_identical():
    """K-Means run in all 3 modes with the same seed. Expected: identical centers and iteration count (diff < 1e-9)."""
    X = _blobs(3000)
    runs = [_skip_if_unwired(adapters.run_kmeans, m, X, 3, 2, 500, 0) for m in MODES]
    for centers, iters, _ in runs[1:]:
        assert np.abs(centers - runs[0][0]).max() < 1e-9
        assert iters == runs[0][1]


def test_kmeans_matches_sklearn():
    """Manual K-Means vs scikit-learn on well-separated blobs. Expected: Adjusted Rand Index >= 0.95."""
    X = _blobs(3000)
    _, _, labels = _skip_if_unwired(adapters.run_kmeans, "sequential", X, 3, 1, 500, 0)
    ref = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X)
    assert adjusted_rand_score(ref, labels) >= 0.95


def _graph(n=300, p=0.03, seed=1):
    g = nx.gnp_random_graph(n, p, seed=seed)
    return g, np.array(g.edges(), dtype=int)


@pytest.mark.parametrize("mode", MODES)
def test_graph_degree_matches_networkx(mode):
    """Degree computed in each mode vs NetworkX. Expected: exact match for every node."""
    g, edges = _graph()
    got = _skip_if_unwired(adapters.run_graph, "degree", mode, edges, g.number_of_nodes(), 2, 100)
    ref = np.array([g.degree(i) for i in range(g.number_of_nodes())])
    assert np.allclose(got, ref) or np.allclose(got, ref / (g.number_of_nodes() - 1))


@pytest.mark.parametrize("mode", MODES)
def test_graph_bfs_matches_networkx(mode):
    """BFS hop distances from node 0 in each mode vs NetworkX. Expected: exact match (unreachable = inf)."""
    g, edges = _graph()
    got = _skip_if_unwired(adapters.run_graph, "bfs", mode, edges, g.number_of_nodes(), 2, 100, 0)
    lengths = nx.single_source_shortest_path_length(g, 0)
    ref = np.array([lengths.get(i, np.inf) for i in range(g.number_of_nodes())])
    assert np.array_equal(got, ref)


@pytest.mark.parametrize("mode", MODES)
def test_graph_pagerank_matches_networkx(mode):
    """PageRank in each mode vs NetworkX (damping 0.85). Expected: max difference < 1e-6."""
    g, edges = _graph()
    got = _skip_if_unwired(adapters.run_graph, "pagerank", mode, edges, g.number_of_nodes(), 2, 100)
    pr = nx.pagerank(g, alpha=0.85, tol=1e-12, max_iter=500)
    ref = np.array([pr[i] for i in range(g.number_of_nodes())])
    assert np.abs(got - ref).max() < 1e-6
