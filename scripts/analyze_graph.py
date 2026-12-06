"""The learned core graph as a complex network (Newman, Networks: An Introduction; gtc/netstats.py).

    python scripts/analyze_graph.py runs/gtc/core.pt

Prints and writes ``network.json`` next to the checkpoint (per core of a cover: ``network_core<k>.json``):
  centrality   the nodes the others read most, the sources and the sinks of information (PageRank both ways), hubs and
               authorities
  paths        mean shortest path, diameter, share of node pairs within r rounds of message passing; the same for
               the physics prior alone and for a random graph with the same number of sources per node, with the
               clustering coefficients: is the learned graph a small world (short paths, high clustering)?
  communities  groups found by modularity maximization, and how they compare with the division by variable and
               the division by level (modularity Q and assortativity of each, also for the physics prior alone)
"""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gtc import netstats as ns  # noqa: E402
from gtc.graph import NODE_NAMES, CoreGraph  # noqa: E402
from gtc.operator import PARTS  # noqa: E402

SURF = ("t2m", "sp", "tisr", "tcwv", "msl", "skt")
VAR_OF = dict(u_adv="u", u_frc="u", v_adv="v", v_frc="v", T_h="t", T_v="t", q_h="q", q_v="q")
BANDS = ((50, 100, "50-100 hPa"), (150, 300, "150-300 hPa"), (400, 600, "400-600 hPa"), (700, 1000, "700-1000 hPa"))


def variable(name: str) -> str:
    """The variable a node belongs to: a state channel's own, a physical term's target; 'surface' for the rest."""
    for p in PARTS:
        if name.startswith(p):
            return VAR_OF[p]
    return "surface" if name in SURF else name[0]


def level(name: str) -> int:
    """Pressure level in hPa, 0 for the surface channels."""
    d = "".join(c for c in name if c.isdigit())
    return 0 if name in SURF else int(d)


def band(name: str) -> str:
    lv = level(name)
    return next((b for lo, hi, b in BANDS if lo <= lv <= hi), "surface")


def codes(values):
    keys = sorted(set(values), key=str)
    return [keys.index(v) for v in values]


def top(x, k=8):
    return [(NODE_NAMES[i], round(float(x[i]), 4)) for i in np.argsort(x)[::-1][:k]]


def analyze(A: np.ndarray, P: np.ndarray) -> dict:
    n = len(A)
    cen = ns.centralities(A)
    prior = np.where(P > 0, 1.0, 0.0) + np.eye(n)
    graphs = dict(learned=A, prior=prior / prior.sum(1, keepdims=True), random=ns.random_like(A))
    paths = {k: dict(ns.path_stats(g), clustering=ns.transitivity(g), reciprocity=ns.reciprocity(g),
                     edges=int(((g > 0) & ~np.eye(n, dtype=bool)).sum())) for k, g in graphs.items()}
    L, C = paths["learned"], paths["random"]
    W = ns.symmetric(A)
    found = ns.communities(W)
    parts = dict(found=found.tolist(), variable=codes([variable(m) for m in NODE_NAMES]),
                 level=codes([level(m) for m in NODE_NAMES]), band=codes([band(m) for m in NODE_NAMES]))
    groups = []
    for c in range(int(found.max()) + 1):
        names = [NODE_NAMES[i] for i in np.nonzero(found == c)[0]]
        tally = lambda f: dict(sorted(((k, sum(f(m) == k for m in names)) for k in set(map(f, names))),  # noqa: E731
                                      key=lambda kv: -kv[1]))
        groups.append(dict(size=len(names), by_variable=tally(variable), by_band=tally(band), nodes=names))
    Wp = ns.symmetric(np.where(P > 0, 1.0, 0.0))
    return dict(
        centrality={k: top(v) for k, v in cen.items()},
        read_by=dict(max=float(cen["read_by"].max()), median=float(np.median(cen["read_by"])),
                     share_of_top_10pct=float(np.sort(cen["read_by"])[::-1][:n // 10].sum() / cen["read_by"].sum()),
                     never_read=[NODE_NAMES[i] for i in np.nonzero((A > 0).sum(0) - (np.diag(A) > 0) == 0)[0]]),
        paths=paths,
        small_world=dict(clustering_ratio=L["clustering"] / C["clustering"], path_ratio=L["mean"] / C["mean"]),
        modularity={k: ns.modularity(W, v) for k, v in parts.items()},
        assortativity={k: ns.assortativity(W, v) for k, v in parts.items() if k != "found"},
        prior_modularity={k: ns.modularity(Wp, v) for k, v in parts.items() if k != "found"},
        prior_assortativity={k: ns.assortativity(Wp, v) for k, v in parts.items() if k != "found"},
        communities=groups)


def report(r: dict):
    print("most read (out-strength):", r["centrality"]["read_by"])
    print("sources of information (PageRank towards what a node reads):", r["centrality"]["source"])
    print("sinks of information (PageRank along the edges):", r["centrality"]["sink"])
    print("hubs:", r["centrality"]["hub"][:5], " authorities:", r["centrality"]["authority"][:5])
    rb = r["read_by"]
    print(f"read-by strength: max {rb['max']:.2f}, median {rb['median']:.2f}, the top 10% of the nodes hold "
          f"{rb['share_of_top_10pct']:.0%}; never read by another node: {rb['never_read']}")
    print("graph      edges  recip  clustering  mean path  diameter  connected  pairs within 1/2/4/8 rounds")
    for k, p in r["paths"].items():
        print(f"  {k:8s} {p['edges']:5d}  {p['reciprocity']:.3f}  {p['clustering']:.3f}       {p['mean']:.2f}       "
              f"{p['diameter']:3d}       {p['connected']:.3f}      "
              + " / ".join(f"{p['within'][q]:.2f}" for q in (1, 2, 4, 8)))
    sw = r["small_world"]
    print(f"small world: clustering {sw['clustering_ratio']:.1f} x and mean path {sw['path_ratio']:.2f} x the random graph's")
    print("modularity Q:", {k: round(v, 3) for k, v in r["modularity"].items()},
          " assortativity:", {k: round(v, 3) for k, v in r["assortativity"].items()})
    print("  the physics prior alone: Q", {k: round(v, 3) for k, v in r["prior_modularity"].items()},
          " assortativity:", {k: round(v, 3) for k, v in r["prior_assortativity"].items()})
    for c, g in enumerate(r["communities"]):
        print(f"  community {c} ({g['size']} nodes): variables {g['by_variable']}; levels {g['by_band']}")


def main(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg, K = ck["cfg"], ck["cfg"].get("cores", 1)
    for k in range(K):
        prefix, tag = ("net.graph.", "") if K == 1 else (f"cores.{k}.net.graph.", f"_core{k}")
        if not any(q.startswith(prefix) for q in ck["state"]):
            print(f"--- core {k}: a conv core (the tendency core's residual CNN), no core graph")
            continue
        g = CoreGraph(cfg["emb"], cfg["topk"], cfg["graph"])
        g.load_state_dict({q[len(prefix):]: v for q, v in ck["state"].items() if q.startswith(prefix)})
        with torch.no_grad():
            A = g.dense().numpy().astype(np.float64)
        if K > 1:
            print(f"--- core {k}")
        r = analyze(A, g.prior.numpy())
        report(r)
        with open(os.path.join(os.path.dirname(path), f"network{tag}.json"), "w") as f:
            json.dump(r, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
