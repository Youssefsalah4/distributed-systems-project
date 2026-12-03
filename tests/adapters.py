"""
THE ONLY FILE YOU HAVE TO EDIT to connect the tests to M2's and M3's real code.

Fill in the two functions below (about 5-10 lines each) by calling the functions that
already exist in problems/kmeans.py and problems/graph.py. Until you do, the
parity tests are reported as SKIPPED (they never fail by accident).

mode is one of: "sequential", "multiprocessing", "dask"
"""
import numpy as np


def run_kmeans(mode, X, k, n_workers=2, chunk_size=1000, seed=0):
    """Return (centers[k, d] as np.ndarray, n_iterations as int, labels[n] as np.ndarray)."""
    
    raise NotImplementedError("wire run_kmeans() to problems/kmeans.py")


def run_graph(algo, mode, edges, n_nodes, n_workers=2, chunk_size=1000, source=0):
    """algo: "bfs" | "pagerank" | "degree".
    edges: np.ndarray [m, 2] of (u, v), undirected unless M3 built it directed.
    Return a 1-D np.ndarray of length n_nodes
      bfs      -> hop distance from `source` (np.inf if unreachable)
      pagerank -> PageRank score per node (damping 0.85)
      degree   -> degree (or degree centrality) per node"""

    raise NotImplementedError("wire run_graph() to problems/graph.py")
