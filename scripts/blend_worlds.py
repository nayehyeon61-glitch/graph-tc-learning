"""Blend cores that were trained on their own: which kinds of possible worlds add information to each other?

    python scripts/blend_worlds.py --data data/era5_5p625 --stats runs/tc_conv/stats.npz --out runs/blend \
        --cores T=runs/tc_conv/core.pt T1=runs/tc_conv_s1/core.pt G=runs/gtc/core.pt \
        --blends T+T1 T+G T+T1+G

Every core runs its own forecasts (free worlds, nothing exchanged) from the initial conditions of the fit year
(2016) and of the test year. The error covariance of the worlds on the fit year, per lead, V level and channel,
gives the Kalman graph's BLUE weights (gtc/blend.py); the blends are scored on the test year like every other arm
(scripts/evaluate.py: nRMSE, ACC, activity, information, amplitude cost) and written to <out>/score.json, the
weights to <out>/weights.npz. ``clim`` may be named in a blend: the climatological world (no information; its weight
only fades the predicted world, so what it gains is amplitude cost, not information).

The forecasts are cached in <out>/fc (normalized, 66 channels); a core is run again only if its file is missing.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gtc import contract  # noqa: E402
from gtc import experiment as E  # noqa: E402
from gtc.blend import blend, blue_weights, error_covariance  # noqa: E402
from gtc.data import EPS, load_constants, load_years, zscore  # noqa: E402
from gtc.model import nets  # noqa: E402
from gtc.scores import forecast_scores, score_line, summarize  # noqa: E402
from gtc.vnet import WorldLevels  # noqa: E402

SCORED = [c for c in range(contract.N_CHANNELS) if c not in (E.OROG, E.TISR)]
GROUPS = ("z", "q", "t", "u", "v")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/era5_5p625")
    p.add_argument("--stats", required=True, help="stats.npz of a training run (all cores: the same training years)")
    p.add_argument("--out", required=True)
    p.add_argument("--cores", nargs="+", required=True, help="name=path/to/core.pt (single cores)")
    p.add_argument("--blends", nargs="+", default=[], help="names joined by + (clim: the climatological world)")
    p.add_argument("--fit-year", type=int, default=2016)
    p.add_argument("--test-year", type=int, default=2017)
    p.add_argument("--leads", type=int, default=10)
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--vnet", type=int, default=2, help="node reductions of the V: one set of weights per level")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--compile", action="store_true", help="torch.compile the layers of the cores (graph cores: faster)")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(os.path.join(a.out, "fc"), exist_ok=True)
    s = np.load(a.stats)
    mean, std, inc, clim = s["mean"], s["std"], s["inc"], s["clim"]
    L, dyn = a.leads, np.array(E.DYN)
    const = load_constants(a.data)
    lat = torch.deg2rad(torch.as_tensor(const["lat"], dtype=torch.float32))
    levels = WorldLevels(torch.sin(lat), torch.cos(lat), a.vnet)
    w = np.cos(np.deg2rad(const["lat"]))
    w = (w / w.mean())[:, None].astype(np.float32)
    wt = torch.from_numpy(w)
    sd = (std + EPS).astype(np.float32)[None, None, :, None, None]
    mn = mean.astype(np.float32)[None, None, :, None, None]

    years = {"fit": a.fit_year, "test": a.test_year}
    raw = {k: load_years(a.data, [y])[y] for k, y in years.items()}
    tez = {k: zscore(x, mean, std) for k, x in raw.items()}
    ics = {k: np.arange(0, len(x) - L, a.ic_stride) for k, x in raw.items()}
    truth = {k: np.stack([tez[k][i + 1:i + 1 + L][:, dyn] for i in ics[k]]) for k in years}  # (N, L, 66, H, W)
    clim_days = {k: np.stack([[min(i + q, len(clim) - 1) for q in range(1, L + 1)] for i in ics[k]]) for k in years}

    def cached(name, split, make):
        path = os.path.join(a.out, "fc", f"{name}_{split}.npy")
        shape = truth[split].shape
        if os.path.exists(path) and np.load(path, mmap_mode="r").shape == shape:
            return np.load(path, mmap_mode="r")
        m = np.lib.format.open_memmap(path + ".tmp", "w+", np.float32, shape)
        make(m)
        m.flush()
        del m
        os.replace(path + ".tmp", path)
        return np.load(path, mmap_mode="r")

    fc = {}
    for spec in a.cores:
        name, path = spec.split("=", 1)
        core = None
        for split in years:
            def run(m, split=split):
                nonlocal core
                if core is None:
                    core = E.load(path, a.data, mean, std, inc)
                    assert core.cfg.cores == 1, f"{name}: a cover; blend single cores"
                    if a.compile:
                        for net in nets(core):
                            for layer in net.layers:
                                layer.compile()
                z, idx = tez[split], ics[split]
                with torch.no_grad():
                    for i in range(0, len(idx), a.batch):
                        j = idx[i:i + a.batch]
                        tis = torch.from_numpy(np.stack([z[q + 1:q + 1 + L, E.TISR] for q in j]))
                        m[i:i + len(j)] = core.rollout(torch.from_numpy(z[j][:, dyn]), torch.tensor(j), L, tis).numpy()
                print(f"  forecasts of {name} on {years[split]}: {len(idx)} ICs", flush=True)
            fc[name, split] = cached(name, split, run)
    for split in years:  # the climatological world
        def run(m, split=split):
            m[:] = ((clim[clim_days[split]] - mean[None, None, :, None, None]) / sd)[:, :, dyn]
        fc["clim", split] = cached("clim", split, run)

    te, n_test = raw["test"], len(ics["test"])
    tr_phys = np.stack([te[i + 1:i + 1 + L] for i in ics["test"]])  # (N, L, 67, H, W)
    cl_phys = clim[clim_days["test"]]

    def score(pred_of):
        """pred_of(i0, i1) -> (n, L, 66, H, W) normalized forecasts of the test ICs i0..i1."""
        per = ([], [], [], [])
        for i in range(0, n_test, a.batch):
            j = ics["test"][i:i + a.batch]
            full = np.repeat(te[j][:, None], L, 1).astype(np.float32)
            full[:, :, dyn] = np.asarray(pred_of(i, i + len(j))) * sd[:, :, dyn] + mn[:, :, dyn]
            for lst, v in zip(per, forecast_scores(full, tr_phys[i:i + len(j)], cl_phys[i:i + len(j)], w)):
                lst.append(v)
        return summarize(*(np.concatenate(v) for v in per), std, SCORED)

    names = contract.CHANNEL_NAMES
    dyn_names = [names[c] for c in dyn]
    res = {"persistence": score(lambda i, j: np.repeat(tez["test"][ics["test"][i:j]][:, None][:, :, dyn], L, 1)),
           "climatology": score(lambda i, j: fc["clim", "test"][i:j])}
    for spec in a.cores:
        name = spec.split("=", 1)[0]
        res[name] = score(lambda i, j, name=name: fc[name, "test"][i:j])
    weights = {}
    for b in a.blends:
        members = b.split("+")
        P = error_covariance([fc[m, "fit"] for m in members], truth["fit"], levels, wt)
        S = blue_weights(P.float())  # (L, J, 66, K)
        weights[b] = S.numpy()
        res[b] = score(lambda i, j, S=S, members=members: blend(
            [torch.from_numpy(np.array(fc[m, "test"][i:j])) for m in members], S, levels).numpy())
        # the error correlation of the worlds on the fit year: how different are their errors?
        d = torch.diagonal(P, dim1=-2, dim2=-1)
        corr = (P / (d[..., :, None] * d[..., None, :]).sqrt().clamp_min(1e-30))
        res[b]["weights_mean"] = S[:, :, [dyn_names.index(names[c]) for c in SCORED]].mean(2).tolist()  # (L, J, K)
        res[b]["error_corr"] = corr[:, :, [dyn_names.index(names[c]) for c in SCORED]].mean(2).tolist()
        res[b]["members"] = members
    ls = [q for q in (0, 2, 4, 6, 9) if q < L]
    print(f"test {a.test_year}, {n_test} ICs; blends fitted on {a.fit_year}; days " + "/".join(str(q + 1) for q in ls))
    for k, e in res.items():
        print(score_line(k, e, names, ls))
    for b in a.blends:
        e = res[b]
        print(f"--- {b}: mean weight of each world (" + ", ".join(e["members"]) + ") by level, days "
              + "/".join(str(q + 1) for q in ls))
        for j in range(a.vnet + 1):
            T = levels.T
            band = ("the grid" if not T else f"wavenumbers above {T[0]}" if j == 0 else
                    f"wavenumbers <= {T[-1]}" if j == a.vnet else f"wavenumbers {T[j] + 1}..{T[j - 1]}")
            print(f"  level {j} ({band}): " + "  ".join(
                f"{m} " + "/".join(f"{e['weights_mean'][q][j][k]:.2f}" for q in ls) for k, m in enumerate(e["members"])))
        if len(e["members"]) == 2:
            print("  error correlation of the two worlds by level: " + "  ".join(
                f"level {j} " + "/".join(f"{e['error_corr'][q][j][0][1]:.2f}" for q in ls) for j in range(a.vnet + 1)))
    with open(os.path.join(a.out, "score.json"), "w") as f:
        json.dump(dict(test_year=a.test_year, fit_year=a.fit_year, ics=n_test, leads=L, channels=names, arms=res), f)
    np.savez(os.path.join(a.out, "weights.npz"), **{k.replace("+", "__"): v for k, v in weights.items()})
    print("wrote", os.path.join(a.out, "score.json"))


if __name__ == "__main__":
    main()
