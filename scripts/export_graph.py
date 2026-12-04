"""Export the learned climate core graph of a trained core.

    python scripts/export_graph.py runs/gtc/core.pt

Writes next to the checkpoint:
  graph_edges.csv     every kept edge: source, target, weight, in_prior
  graph_groups.csv    weight summed by (target group, source group), averaged over the target nodes of a group;
                      groups: z q t u v, surface, and the 8 physical-term parts
  graph.png           the full 162 x 162 adjacency and the group matrix (if matplotlib is installed)
and prints the strongest non-self edges and how much of each state variable's input comes from physical terms.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gtc.graph import NODE_NAMES, N_STATE, CoreGraph  # noqa: E402
from gtc.operator import PARTS  # noqa: E402

SURF = ("t2m", "sp", "tisr", "tcwv", "msl", "skt")


def group(name: str) -> str:
    for p in PARTS:
        if name.startswith(p):
            return p
    return "surface" if name in SURF else name[0]


def main(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    g = CoreGraph(cfg["emb"], cfg["topk"], cfg["graph"])
    g.load_state_dict({k[len("net.graph."):]: v for k, v in ck["state"].items() if k.startswith("net.graph.")})
    with torch.no_grad():
        A = g.dense().numpy()  # [target, source]
    P = g.prior.numpy()
    d = os.path.dirname(path)
    tgt, src = np.nonzero(A > 0)
    with open(os.path.join(d, "graph_edges.csv"), "w") as f:
        f.write("source,target,weight,in_prior\n")
        for t, s in zip(tgt, src):
            f.write(f"{NODE_NAMES[s]},{NODE_NAMES[t]},{A[t, s]:.5f},{int(P[t, s])}\n")
    groups = ["z", "q", "t", "u", "v", "surface"] + list(PARTS)
    gi = np.array([groups.index(group(n)) for n in NODE_NAMES])
    G = np.zeros((len(groups), len(groups)))
    for a in range(len(groups)):
        rows = A[gi == a]
        for b in range(len(groups)):
            G[a, b] = rows[:, gi == b].sum(1).mean()
    with open(os.path.join(d, "graph_groups.csv"), "w") as f:
        f.write("target\\source," + ",".join(groups) + "\n")
        for a in range(len(groups)):
            f.write(groups[a] + "," + ",".join(f"{v:.4f}" for v in G[a]) + "\n")
    off = A.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off.ravel())[::-1][:25]
    print(f"beta (weight of the physics prior) = {float(g.beta):.3f}; edges kept {len(tgt)}; "
          f"share of the weight on prior edges {float((A * P).sum() / A.sum()):.3f}")
    print("strongest non-self edges (source -> target: weight, prior?)")
    for k in order:
        t, s = divmod(int(k), A.shape[1])
        print(f"  {NODE_NAMES[s]:>9s} -> {NODE_NAMES[t]:<9s} {A[t, s]:.3f} {'P' if P[t, s] else ''}")
    print("input weight of the state nodes from the physical-term nodes, by variable")
    for v in ["z", "q", "t", "u", "v", "surface"]:
        rows = [i for i in range(N_STATE) if group(NODE_NAMES[i]) == v]
        print(f"  {v:8s} {A[rows][:, N_STATE:].sum(1).mean():.3f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    ax[0].imshow(A, cmap="viridis", interpolation="nearest")
    ax[0].set_title("core graph A[target, source]: 66 state nodes, then 96 term nodes")
    ax[0].axhline(N_STATE - 0.5, color="w", lw=0.5)
    ax[0].axvline(N_STATE - 0.5, color="w", lw=0.5)
    im = ax[1].imshow(G, cmap="magma")
    ax[1].set_xticks(range(len(groups)), groups, rotation=60)
    ax[1].set_yticks(range(len(groups)), groups)
    ax[1].set_title("weight by group (row: target, column: source)")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "graph.png"), dpi=120)


if __name__ == "__main__":
    main(sys.argv[1])
