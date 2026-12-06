"""Export the learned climate core graph of a trained core.

    python scripts/export_graph.py runs/gtc/core.pt

Writes next to the checkpoint:
  graph_edges.csv     every kept edge: source, target, weight, in_prior
  graph_groups.csv    weight summed by (target group, source group), averaged over the target nodes of a group;
                      groups: z q t u v, surface, and the 8 physical-term parts
  graph.png           the full 162 x 162 adjacency and the group matrix (if matplotlib is installed)
and prints the strongest non-self edges and how much of each state variable's input comes from physical terms.

A cover of K cores (train.py --cores K): the same files per core (``graph_edges_core<k>.csv`` ...), and
  cover.csv           per level of the V, channel and lead day: the readout S (weight of every core's world in the
                      predicted world) and the graph between the cores C (row k: what core k goes on from); with
                      the Kalman graph also sigma, the error std the filter expects of the predicted world at that
                      level (increment units), sync, the largest factor by which a day multiplies a difference
                      between the worlds (gtc/corenet.py; below 1 the worlds are held together), and leak, how much
                      of an error the worlds share the cores' unequal growth turns into a difference in a day. Level 0
                      is the detail above total wavenumber 10, the last one the low-resolution world (gtc/vnet.py).
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gtc.corenet import core_network, leak, sync_factors  # noqa: E402
from gtc.graph import NODE_NAMES, N_STATE, CoreGraph  # noqa: E402
from gtc.kalman import NoiseKalman  # noqa: E402
from gtc.operator import PARTS  # noqa: E402

SURF = ("t2m", "sp", "tisr", "tcwv", "msl", "skt")


def group(name: str) -> str:
    for p in PARTS:
        if name.startswith(p):
            return p
    return "surface" if name in SURF else name[0]


def main(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ck["path"] = path
    K = ck["cfg"].get("cores", 1)
    if K == 1:
        return export(ck, "net.graph.", "")
    for k in range(K):
        print(f"--- core {k}")
        export(ck, f"cores.{k}.net.graph.", f"_core{k}")
    kinds = ck["cfg"].get("kinds") or ""
    if kinds:
        print(f"--- kinds of the cores: {kinds}")
    D, J = 10, ck["cfg"].get("vnet", 0) + 1
    if ck["cfg"].get("kalman"):
        top = ck["cfg"].get("topology", "complete")
        flt = NoiseKalman(K, J * N_STATE,
                          reads=None if top == "complete" else core_network(K, top, ck["cfg"].get("shortcuts", 0.0)))
        flt.load_state_dict({k[len("filter."):]: v for k, v in ck["state"].items() if k.startswith("filter.")})
        with torch.no_grad():  # the forecast without the mixed noise; (D, n, K), (D, n, K, K), (D, n), n = J x 66
            _, S, C, var, _ = flt.schedule(D)
            # per day: how the analysis and the growth of the errors multiply a difference between the worlds, and
            # how much of a shared error the unequal growth of the cores turns into a difference
            a = torch.nn.functional.softplus(flt.growth)
            sync, lk = sync_factors(C, a)[..., 0].numpy(), leak(C, a).numpy()  # (D, n)
            S, C, var = S.numpy(), C.numpy(), var.numpy()
    else:
        S = torch.softmax(ck["state"]["readout"], -1).expand(D, -1, -1).numpy()
        C = torch.softmax(ck["state"]["coupling"], -1).expand(D, -1, -1, -1).numpy()
        var = sync = lk = None
    with open(os.path.join(os.path.dirname(path), "cover.csv"), "w") as f:
        f.write("level,channel,day," + ",".join(f"S_core{k}" for k in range(K)) + ","
                + ",".join(f"C_core{k}_from_core{l}" for k in range(K) for l in range(K))
                + (",sigma,sync,leak" if var is not None else "") + "\n")
        for j in range(J):
            for i in range(N_STATE):
                n = j * N_STATE + i
                for d in range(D):
                    f.write(f"{j},{NODE_NAMES[i]},{d + 1}," + ",".join(f"{v:.4f}" for v in S[d, n]) + ","
                            + ",".join(f"{v:.4f}" for v in C[d, n].ravel())
                            + (f",{np.sqrt(var[d, n]):.4f},{sync[d, n]:.4f},{lk[d, n]:.4f}" if var is not None else "") + "\n")
    print("--- cover by variable at days 1 / 5 / 10: readout S (weight of each core's world), own-world share of C"
          + (", expected error std, sync (factor per day on a difference between the worlds; below 1 they are "
             "held together), leak (share of a shared error that unequal growth makes a difference in a day)"
             if var is not None else ""))
    T = [21 >> j for j in range(J + 1)]  # gtc/vnet.py on the 64 x 32 grid: total wavenumbers 21, 10, 5, 2
    for j in range(J):
        if J > 1:
            print(f"- level {j}: " + (f"total wavenumber <= {T[j]}, the low-resolution world" if j == J - 1 else
                                      f"total wavenumbers above {T[j + 1]}" + (f" up to {T[j]}" if j else " (detail)")))
        for v in ["z", "q", "t", "u", "v", "surface"]:
            rows = [j * N_STATE + i for i in range(N_STATE) if group(NODE_NAMES[i]) == v and NODE_NAMES[i] != "tisr"]
            for d in (0, 4, 9):
                print(f"  {v:8s} day {d + 1:2d}  S " + " ".join(f"{x:.3f}" for x in S[d][rows].mean(0))
                      + "   C diag " + " ".join(f"{C[d][rows][:, k, k].mean():.3f}" for k in range(K))
                      + (f"   sigma {np.sqrt(var[d][rows]).mean():.3f}   sync {sync[d][rows].mean():.3f}"
                         f"   leak {lk[d][rows].mean():.3f}" if var is not None else ""))


def export(ck: dict, prefix: str, tag: str):
    cfg = ck["cfg"]
    if not any(k.startswith(prefix) for k in ck["state"]):
        return print("a conv core (the tendency core's residual CNN): no core graph to export")
    g = CoreGraph(cfg["emb"], cfg["topk"], cfg["graph"])
    g.load_state_dict({k[len(prefix):]: v for k, v in ck["state"].items() if k.startswith(prefix)})
    with torch.no_grad():
        A = g.dense().numpy()  # [target, source]
    P = g.prior.numpy()
    d = os.path.dirname(ck["path"])
    tgt, src = np.nonzero(A > 0)
    with open(os.path.join(d, f"graph_edges{tag}.csv"), "w") as f:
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
    with open(os.path.join(d, f"graph_groups{tag}.csv"), "w") as f:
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
    fig.savefig(os.path.join(d, f"graph{tag}.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1])
