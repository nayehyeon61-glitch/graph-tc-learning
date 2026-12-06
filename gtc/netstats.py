"""Complex-network measures of a core graph, after Newman, Networks: An Introduction (2010); section numbers
are the book's. Plain numpy, for graphs of a few hundred nodes.

A is (n, n) with A[i, j] >= 0 the weight of the edge from j to i (the book's convention, section 6.4, and the
[target, source] of gtc/graph.py): node i reads node j. The rows of a learned core graph sum to 1.
"""

from typing import Dict, List, Sequence

import numpy as np


def pagerank(T: np.ndarray, alpha: float = 0.85) -> np.ndarray:
    """PageRank (7.4) of a walk whose step from i goes to j with probability T[i, j] / sum_j T[i, j];
    a node without a way on jumps anywhere. Sums to 1."""
    n = len(T)
    s = T.sum(1, keepdims=True)
    P = np.where(s > 0, T / np.where(s > 0, s, 1), 1.0 / n)
    x = np.full(n, 1.0 / n)
    for _ in range(200):
        x = alpha * x @ P + (1 - alpha) / n
    return x / x.sum()


def centralities(A: np.ndarray) -> Dict[str, np.ndarray]:
    """read_by: out-strength, how much the others read the node (7.1, weighted degree);
    source: PageRank of the walk from a node to what it reads: the node's share in what every node knows after
            many rounds of message passing;
    sink:   PageRank of the walk along the edges (the usual one): where the information ends up;
    hub, authority: 7.5: a hub is read by good authorities, an authority reads good hubs."""
    U, _, Vt = np.linalg.svd(A)
    return dict(read_by=A.sum(0), source=pagerank(A), sink=pagerank(A.T),
                hub=np.abs(Vt[0]) / np.abs(Vt[0]).sum(), authority=np.abs(U[:, 0]) / np.abs(U[:, 0]).sum())


def reciprocity(A: np.ndarray) -> float:
    """7.10: the fraction of the edges between different nodes that also run the other way."""
    E = (A > 0) & ~np.eye(len(A), dtype=bool)
    return float((E & E.T).sum() / max(E.sum(), 1))


def undirected(A: np.ndarray) -> np.ndarray:
    """(n, n) bool: an edge where either node reads the other, no self-edges."""
    return ((A > 0) | (A.T > 0)) & ~np.eye(len(A), dtype=bool)


def transitivity(A: np.ndarray) -> float:
    """The clustering coefficient of 7.9: 3 x triangles / connected triples, edges taken undirected."""
    U = undirected(A).astype(float)
    k = U.sum(1)
    return float(np.trace(U @ U @ U) / max((k * (k - 1)).sum(), 1))


def hops(A: np.ndarray) -> np.ndarray:
    """(n, n) hops[i, j]: the fewest edges from j to i along the edges (how many rounds of message passing until i
    knows of j); inf if j does not reach i; 0 on the diagonal. Breadth-first search (10.3) as matrix powers."""
    n = len(A)
    E = (A > 0) | np.eye(n, dtype=bool)
    d = np.where(np.eye(n, dtype=bool), 0.0, np.inf)
    R = np.eye(n, dtype=bool)
    for h in range(1, n):
        R2 = (E.astype(np.float32) @ R.astype(np.float32)) > 0
        new = R2 & ~R
        if not new.any():
            break
        d[new] = h
        R = R2
    return d


def path_stats(A: np.ndarray, rounds: Sequence[int] = (1, 2, 4, 8)) -> Dict:
    """Mean shortest path and diameter over the pairs that are connected (8.2), the share of the ordered pairs that
    are, and the share of pairs within r hops (what r rounds of message passing can carry)."""
    d = hops(A)
    off = ~np.eye(len(A), dtype=bool)
    ok = np.isfinite(d) & off
    return dict(mean=float(d[ok].mean()), diameter=int(d[ok].max()), connected=float(ok.sum() / off.sum()),
                within={int(r): float((d[off] <= r).mean()) for r in rounds})


def random_like(A: np.ndarray, seed: int = 0) -> np.ndarray:
    """A random graph with the same number of nodes and the same number of sources for every node (the reference
    for the small-world comparison, 8.2 and 15.1)."""
    rng = np.random.default_rng(seed)
    n = len(A)
    R = np.zeros_like(A, dtype=float)
    for i in range(n):
        k = int((A[i] > 0).sum())
        R[i, rng.choice(n, k, replace=False)] = 1.0 / max(k, 1)
    return R


def modularity(W: np.ndarray, labels: Sequence[int]) -> float:
    """The modularity Q (7.13) of a division of the undirected weighted graph W (symmetric, no self-edges)."""
    k, m2 = W.sum(1), W.sum()
    g = np.asarray(labels)
    same = g[:, None] == g[None, :]
    return float(((W - np.outer(k, k) / m2) * same).sum() / m2)


def assortativity(W: np.ndarray, labels: Sequence[int]) -> float:
    """The assortativity coefficient Q / Q_max (7.13): 1 if every edge stays inside its group, 0 if the edges
    do not care about the groups."""
    k, m2 = W.sum(1), W.sum()
    g = np.asarray(labels)
    same = g[:, None] == g[None, :]
    return float(modularity(W, labels) / (1 - (np.outer(k, k) / m2 * same).sum() / m2))


def communities(W: np.ndarray) -> np.ndarray:
    """Communities by spectral modularity maximization with repeated bisection (11.8, 11.9): split a group along
    the sign of the leading eigenvector of its generalized modularity matrix while that raises Q.
    W symmetric, no self-edges. Labels 0..c-1, ordered by size."""
    n = len(W)
    k, m2 = W.sum(1), W.sum()
    B = W - np.outer(k, k) / m2
    groups: List[np.ndarray] = [np.arange(n)]
    done: List[np.ndarray] = []
    while groups:
        g = groups.pop()
        Bg = B[np.ix_(g, g)]
        Bg = Bg - np.diag(Bg.sum(1))
        val, vec = np.linalg.eigh(Bg)
        s = np.where(vec[:, -1] > 0, 1.0, -1.0)
        if val[-1] < 1e-9 or s @ Bg @ s / (2 * m2) < 1e-9 or abs(s.sum()) == len(g):
            done.append(g)
        else:
            groups += [g[s > 0], g[s < 0]]
    lab = np.zeros(n, dtype=int)
    for c, g in enumerate(sorted(done, key=len, reverse=True)):
        lab[g] = c
    return lab


def symmetric(A: np.ndarray) -> np.ndarray:
    """The undirected weighted graph of A for the community measures: (A + A^T) / 2 without self-edges."""
    W = 0.5 * (A + A.T)
    np.fill_diagonal(W, 0.0)
    return W
