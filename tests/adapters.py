import numpy as np

from core.schemas import ExperimentConfig
from problems.graph import CSRGraph, GraphConfig, bfs as graph_bfs, run_graph as _run_graph
from problems.kmeans import run_kmeans as _run_kmeans


def run_kmeans(mode, X, k, n_workers=2, chunk_size=1000, seed=0):
    """Return (centers[k, d] as np.ndarray, n_iterations as int, labels[n] as np.ndarray)."""
    data = np.asarray(X, dtype=np.float32)
    cfg = ExperimentConfig(
        algorithm="kmeans",
        mode=mode,
        dataset_size=len(data),
        params={"n_clusters": int(k), "max_iter": 100, "tol": 1e-4},
        num_workers=int(n_workers),
        chunk_size=int(chunk_size),
        seed=int(seed),
    )
    res = _run_kmeans(cfg, data=data)
    centers = np.array(res.algorithm_output["centroids"], dtype=np.float64)
    iters = int(res.algorithm_output["iterations"])

    c32 = centers.astype(data.dtype, copy=False)
    dists_sq = (
        np.sum(data * data, axis=1, keepdims=True)
        + np.sum(c32 * c32, axis=1)
        - 2.0 * (data @ c32.T)
    )
    labels = np.argmin(dists_sq, axis=1)
    return centers, iters, labels


def run_graph(algo, mode, edges, n_nodes, n_workers=2, chunk_size=1000, source=0):
    """Run BFS, PageRank, or Degree Centrality on an undirected edge list."""
    edges = np.asarray(edges, dtype=np.int64)
    if edges.size == 0:
        src = np.array([], dtype=np.int64)
        dst = np.array([], dtype=np.int64)
    else:
        src = np.concatenate([edges[:, 0], edges[:, 1]])
        dst = np.concatenate([edges[:, 1], edges[:, 0]])

    g = CSRGraph.from_edges(int(n_nodes), src, dst)

    if algo == "bfs":
        d = graph_bfs(g, int(source)).astype(np.float64)
        d[d < 0] = np.inf
        return d

    cfg = GraphConfig(
        algorithm=algo,
        mode=mode,
        num_nodes=int(n_nodes),
        workers=int(n_workers),
        chunk_size=int(chunk_size),
        directed=False,
        damping=0.85,
        tolerance=1e-10,
        max_iterations=500,
    )
    out = _run_graph(cfg, graph=g, keep_raw=True)
    raw = out["_raw"]
    if algo == "degree":
        return np.asarray(raw["out_degree"], dtype=np.float64)
    if algo == "pagerank":
        return np.asarray(raw["pagerank"], dtype=np.float64)
    raise ValueError(f"Unsupported graph algorithm: {algo}")