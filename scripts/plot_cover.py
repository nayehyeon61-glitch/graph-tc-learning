"""Draw the graph between the worlds of a cover: who reads whose world, and what the fit learned.

    python scripts/plot_cover.py runs/cover/core.pt --names T T1 N K8 G

Writes next to the checkpoint:
  cover_graph.png   one row per level of the V (gtc/vnet.py); columns: before the fit, then the lead days ``--days``.
                    Nodes: the possible worlds, area = their weight s in the predicted world. Arrow l -> k: the
                    share of what core k goes on from that is the world of core l (C[k, l]), in the color of the
                    world it comes from; what a node does not receive it keeps from its own world.
                    Right column: the weights s at every lead day.
  cover_noise.png   (Kalman graph) what the fit learns, the noise model: the correlation of the worlds' errors that
                    the filter carries through the forecast (P^f) and, on the diagonal, each world's error std
                    (units of the daily increment). The weights and the arrows of cover_graph.png follow from it.
All numbers are means over the 65 scored channels; the table behind the figures is cover.csv
(scripts/export_graph.py).
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gtc.corenet import core_network  # noqa: E402
from gtc.graph import NODE_NAMES, N_STATE  # noqa: E402
from gtc.kalman import NoiseKalman  # noqa: E402

# categorical slots in fixed order (validated on a white surface for neighbours in a stack; every node carries
# its name as well), inks and the one-hue ramp of the heatmap
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def schedules(ck: dict, days: int):
    """[(S, C, P^f) before the fit, (S, C, P^f) of the checkpoint]: (D, n, K), (D, n, K, K), (D, n, K, K) or None,
    n = levels x 66."""
    cfg = ck["cfg"]
    K, J = cfg["cores"], cfg.get("vnet", 0) + 1
    if not cfg.get("kalman"):
        zero = torch.zeros(J * N_STATE, K)
        out = []
        for r, c in ((zero, zero[:, :, None].expand(-1, -1, K)), (ck["state"]["readout"], ck["state"]["coupling"])):
            out.append((torch.softmax(r, -1).expand(days, -1, -1).numpy(),
                        torch.softmax(c, -1).expand(days, -1, -1, -1).numpy(), None))
        return out
    top = cfg.get("topology", "complete")
    reads = None if top == "complete" else core_network(K, top, cfg.get("shortcuts", 0.0))
    out = []
    for state in (None, ck["state"]):
        flt = NoiseKalman(K, J * N_STATE, reads=reads)
        if state is not None:
            flt.load_state_dict({k[len("filter."):]: v for k, v in state.items() if k.startswith("filter.")})
        with torch.no_grad():
            Pf, S, C, _, _ = flt.schedule(days)
        out.append((S.numpy(), C.numpy(), Pf.numpy()))
    return out


def by_level(x: np.ndarray, J: int) -> np.ndarray:
    """(D, J x 66, ...) -> (D, J, ...): the mean over the scored channels of every level."""
    scored = [i for i in range(N_STATE) if NODE_NAMES[i] != "tisr"]
    return x.reshape(x.shape[0], J, N_STATE, *x.shape[2:])[:, :, scored].mean(2)


def level_names(J: int) -> list:
    if J == 1:
        return ["the grid"]
    T = [21 >> j for j in range(J + 1)]  # gtc/vnet.py on the 64 x 32 grid: total wavenumbers 21, 10, 5, 2
    return [f"wavenumbers <= {T[j]}\n(the low-resolution world)" if j == J - 1 else
            f"wavenumbers above {T[j + 1]}\n(detail)" if j == 0 else f"wavenumbers {T[j + 1] + 1} to {T[j]}"
            for j in range(J)]


NODE, EDGE = 0.47, 30.0  # node radius = NODE sqrt(s) (axis units); arrow width = EDGE x share (points)


def draw_graph(ax, s, C, names, colors):
    """Nodes on a circle; arrow l -> k of width C[k, l]."""
    from matplotlib.patches import ArrowStyle, Circle, FancyArrowPatch
    K = len(s)
    ang = np.pi / 2 - 2 * np.pi * np.arange(K) / K
    xy = np.stack([np.cos(ang), np.sin(ang)], 1)
    rad = np.maximum(NODE * np.sqrt(s), 0.06)
    pairs = sorted(((C[k, l], k, l) for k in range(K) for l in range(K) if k != l and C[k, l] >= 0.01))
    for c, k, l in pairs:  # the strongest on top
        u = (xy[k] - xy[l]) / np.hypot(*(xy[k] - xy[l]))
        w = EDGE * c
        style = ArrowStyle.Simple(tail_width=w, head_width=1.9 * w + 2.5, head_length=1.3 * w + 3.5)
        ax.add_patch(FancyArrowPatch(xy[l] + u * (rad[l] + 0.02), xy[k] - u * (rad[k] + 0.05),
                                     connectionstyle="arc3,rad=0.17", arrowstyle=style, mutation_scale=1,
                                     facecolor=colors[l], edgecolor="white", linewidth=0.7, zorder=2))
    for k in range(K):
        read = s[k] >= 0.005  # a world outside the predicted world: a hollow node
        ax.add_patch(Circle(xy[k], rad[k], facecolor=colors[k] if read else "white",
                            edgecolor="white" if read else colors[k], linewidth=2 if read else 1.5, zorder=3))
        out = xy[k] * (1 + rad[k] + 0.2)
        ax.text(out[0], out[1], names[k], ha="center", va="center", color=INK, fontsize=10, zorder=4)
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.75, 1.75)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_graph(path, before, after, names, days, J, title):
    import matplotlib.pyplot as plt
    from matplotlib.patches import ArrowStyle, Circle, FancyArrowPatch, Patch
    K, D = len(names), after[0].shape[0]
    colors = SERIES[:K]
    cols = [("before the fit", before, 0)] + [(f"day {d}", after, d - 1) for d in days]
    n = len(cols)
    fig = plt.figure(figsize=(3.0 * n + 4.6, 3.0 * J + 1.9), facecolor="white")
    gs = fig.add_gridspec(J, n + 1, width_ratios=[1] * n + [1.35], left=0.085, right=0.985,
                          top=1 - 1.15 / (3.0 * J + 1.9), bottom=0.95 / (3.0 * J + 1.9), wspace=0.06, hspace=0.12)
    lv, first = level_names(J), None
    for j in range(J):
        for i, (name, (S, C, _), d) in enumerate(cols):
            ax = fig.add_subplot(gs[j, i])
            draw_graph(ax, S[d, j], C[d, j], names, colors)
            first = first or ax
            if j == 0:
                ax.set_title(name, fontsize=11, color=INK, pad=4)
            if i == 0:
                ax.text(-0.02, 0.5, lv[j], transform=ax.transAxes, rotation=90, ha="right", va="center",
                        fontsize=10, color=INK2, linespacing=1.3)
        ax = fig.add_subplot(gs[j, n])
        x, bottom = np.arange(1, D + 1), np.zeros(D)
        for k in range(K):
            ax.bar(x, after[0][:, j, k], 0.74, bottom=bottom, color=colors[k], edgecolor="white", linewidth=1.3)
            bottom = bottom + after[0][:, j, k]
        ax.set_xlim(0.3, D + 0.7)
        ax.set_ylim(0, 1)
        ax.set_xticks(x)
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(colors=INK2, labelsize=9, length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.yaxis.tick_right()
        if j == 0:
            ax.set_title("weight in the predicted world", fontsize=11, color=INK, pad=4)
        if j == J - 1:
            ax.set_xlabel("lead day", fontsize=9.5, color=INK2)
    fig.text(0.012, 1 - 0.3 / fig.get_figheight(), title, fontsize=13, color=INK, ha="left", va="center")
    fig.legend(handles=[Patch(facecolor=colors[k], label=names[k]) for k in range(K)], loc="upper left",
               bbox_to_anchor=(0.008, 1 - 0.48 / fig.get_figheight()), ncol=K, frameon=False, fontsize=10,
               handlelength=1.1, handleheight=1.0, columnspacing=1.6, labelcolor=INK)
    # the key: arrow widths and node areas, at the scale of the panels
    W, H = fig.get_figwidth(), fig.get_figheight()
    pos = first.get_position()
    unit = min(pos.width * W, pos.height * H) / 3.5  # inches per axis unit of a graph panel
    key = fig.add_axes([0.085, 0.1 / H, 0.9, 0.66 / H])
    key.set_xlim(0, 0.9 * W)
    key.set_ylim(0, 0.66)
    key.axis("off")
    key.text(0, 0.33, "arrow l \u2192 k: the share of what world k\ngoes on from that is the world of l",
             fontsize=9, color=INK2, va="center", linespacing=1.3)
    x0 = 3.0
    for c in (0.05, 0.15, 0.3):
        w = EDGE * c
        key.add_patch(FancyArrowPatch((x0, 0.33), (x0 + 0.7, 0.33), mutation_scale=1, facecolor="#8a8a8a",
                                      edgecolor="white", linewidth=0.7, arrowstyle=ArrowStyle.Simple(
                                          tail_width=w, head_width=1.9 * w + 2.5, head_length=1.3 * w + 3.5)))
        key.text(x0 + 0.8, 0.33, f"{c:.2f}", fontsize=9, color=INK2, va="center")
        x0 += 1.3
    x0 += 0.35
    key.text(x0, 0.33, "node area: the world's weight\nin the predicted world", fontsize=9, color=INK2,
             va="center", linespacing=1.3)
    x0 += 2.15
    for v in (0.1, 0.3, 0.6):
        r = NODE * np.sqrt(v) * unit
        key.add_patch(Circle((x0 + r, 0.33), r, facecolor="#8a8a8a", edgecolor="white", linewidth=1))
        key.text(x0 + 2 * r + 0.08, 0.33, f"{v:.1f}", fontsize=9, color=INK2, va="center")
        x0 += 2 * r + 0.5
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_noise(path, before, after, names, days, J, title):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    K = len(names)
    cols = [("before the fit", before, 0)] + [(f"day {d}", after, d - 1) for d in days]
    n = len(cols)

    def corr_std(P):
        sd = np.sqrt(np.einsum("...kk->...k", P))
        return P / (sd[..., :, None] * sd[..., None, :]), sd

    stats = [corr_std(P) for _, _, P in (before, after)]
    off = ~np.eye(K, dtype=bool)
    shown = np.concatenate([stats[0][0][0][..., off].ravel()]
                           + [stats[1][0][d - 1][..., off].ravel() for d in days])
    lo = np.floor(min(shown.min(), 0.9) * 10) / 10
    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    cell = 0.62
    fig = plt.figure(figsize=(cell * K * n + 0.5 * n + 2.0, cell * K * J + 0.45 * J + 1.5), facecolor="white")
    gs = fig.add_gridspec(J, n, left=1.25 / fig.get_figwidth(), right=1 - 1.0 / fig.get_figwidth(),
                          top=1 - 0.95 / fig.get_figheight(), bottom=0.45 / fig.get_figheight(),
                          wspace=0.18, hspace=0.16)
    lv = level_names(J)
    for j in range(J):
        for i, (name, _, d) in enumerate(cols):
            R, sd = (x[d, j] for x in stats[0 if i == 0 else 1])
            ax = fig.add_subplot(gs[j, i])
            im = ax.imshow(np.where(off, R, np.nan), cmap=cmap, vmin=lo, vmax=1.0)
            ax.set_facecolor(NEUTRAL)
            for k in range(K):
                for l in range(K):
                    v = sd[k] if k == l else R[k, l]
                    dark = k != l and (v - lo) / (1 - lo) > 0.45
                    ax.text(l, k, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                            color="white" if dark else (INK2 if k == l else INK))
            ax.set_xticks(np.arange(K) - 0.5, minor=True)
            ax.set_yticks(np.arange(K) - 0.5, minor=True)
            ax.grid(which="minor", color="white", linewidth=2)
            ax.tick_params(which="both", length=0, colors=INK2, labelsize=9)
            ax.set_xticks(range(K), names if j == J - 1 else [])
            ax.set_yticks(range(K), names if i == 0 else [])
            for side in ax.spines.values():
                side.set_visible(False)
            if j == 0:
                ax.set_title(name, fontsize=11, color=INK, pad=5)
            if i == 0:
                ax.text(-1.0 / (cell * K), 0.5, lv[j], transform=ax.transAxes, rotation=90, ha="center",
                        va="center", fontsize=9.5, color=INK2, linespacing=1.3)
    cax = fig.add_axes([1 - 0.78 / fig.get_figwidth(), 0.45 / fig.get_figheight() + 0.25,
                        0.16 / fig.get_figwidth(), 0.4])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, colors=INK2, labelsize=8.5)
    cb.set_label("error correlation", fontsize=9, color=INK2)
    fig.text(0.012, 1 - 0.27 / fig.get_figheight(), title, fontsize=13, color=INK, ha="left", va="center")
    fig.text(0.012, 1 - 0.55 / fig.get_figheight(),
             "off the diagonal: correlation of two worlds' errors; on the diagonal (gray): a world's error std, "
             "in units of the daily increment", fontsize=9, color=INK2, ha="left", va="center")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("core", help="core.pt of a cover (train.py --cores K)")
    p.add_argument("--names", nargs="+", default=None, help="a name for every world (default: its kind and number)")
    p.add_argument("--days", type=int, nargs="+", default=[1, 5, 10])
    p.add_argument("--leads", type=int, default=10)
    a = p.parse_args()
    torch.set_num_threads(1)
    import matplotlib
    matplotlib.use("Agg")
    ck = torch.load(a.core, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    K, J = cfg.get("cores", 1), cfg.get("vnet", 0) + 1
    assert K > 1, "a single core has no graph between worlds"
    assert K <= len(SERIES), f"{K} worlds: more than the {len(SERIES)} colors that can be told apart"
    kinds = [k.strip() for k in cfg["kinds"].split(",")] if cfg.get("kinds") else [cfg.get("net", "graph")] * K
    names = a.names or [f"{kind} {k}" for k, kind in enumerate(kinds)]
    assert len(names) == K, f"{K} worlds, {len(names)} names"
    before, after = ([None if x is None else by_level(x, J) for x in sc] for sc in schedules(ck, a.leads))
    d = os.path.dirname(a.core)
    run = os.path.basename(os.path.abspath(d))
    plot_graph(os.path.join(d, "cover_graph.png"), before, after, names, a.days, J,
               f"The graph between the worlds ({run}): who reads whose world")
    print("wrote", os.path.join(d, "cover_graph.png"))
    if after[2] is not None:
        plot_noise(os.path.join(d, "cover_noise.png"), before, after, names, a.days, J,
                   f"What the fit learns ({run}): the errors of the worlds, carried through the forecast")
        print("wrote", os.path.join(d, "cover_noise.png"))
    for j, lv in enumerate(level_names(J)):  # the numbers of the figure
        for day in a.days:
            S, C = after[0][day - 1, j], after[1][day - 1, j]
            print(f"level {j} ({lv.splitlines()[0]}) day {day:2d}  s " + " ".join(f"{v:.2f}" for v in S)
                  + "   keeps " + " ".join(f"{C[k, k]:.2f}" for k in range(K)))


if __name__ == "__main__":
    main()
