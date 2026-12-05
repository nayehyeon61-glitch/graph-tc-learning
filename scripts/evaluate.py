"""Score graph tendency cores on the test year, with persistence and climatology, the same way the tendency core was
scored (physical_guide_flowmatching scripts/run_kai_tendency.py ``score``): ICs every 3 days, leads 1..10 days,
latitude-weighted RMSE per channel, nRMSE = mean over the 65 scored channels of RMSE / std, ACC against the daily
climatology of the training years.

    python scripts/evaluate.py --data data/era5_5p625 --stats runs/gtc/stats.npz --cores gtc=runs/gtc/core.pt

A cover of K cores (train.py --cores K) is scored as its predicted world (``name``), as each of its possible
worlds (``name/core<k>``) and as their plain mean (``name/mean``: what the learned readout adds), with ``cover``:
the area-weighted share of the points of the 65 scored channels where the truth lies inside the range of the K
worlds, per lead. With the Kalman graph (--kalman) also ``sigma``: the RMSE the filter expects of the predicted
world per lead and channel (with the V of the worlds: the sum of the levels' variances); the printed ``sigma/rmse``
is its ratio to the actual RMSE (1 = calibrated noise). The forecasts are scored without the mixed noise.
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
from gtc.data import EPS, load_constants, load_years, zscore  # noqa: E402

SCORED = [c for c in range(contract.N_CHANNELS) if c not in (E.OROG, E.TISR)]
SHOW = ("z500", "t850", "t2m", "u850", "q700")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/era5_5p625")
    p.add_argument("--stats", required=True, help="stats.npz of the training run")
    p.add_argument("--cores", nargs="*", default=[], help="name=path/to/core.pt")
    p.add_argument("--test-year", type=int, default=2017)
    p.add_argument("--leads", type=int, default=10)
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", default=None, help="score.json (default: next to the first core)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    s = np.load(a.stats)
    mean, std, inc, clim = s["mean"], s["std"], s["inc"], s["clim"]
    te = load_years(a.data, [a.test_year])[a.test_year]
    L = a.leads
    ics = np.arange(0, len(te) - L, a.ic_stride)
    truth = np.stack([te[i + 1:i + 1 + L] for i in ics])  # (N, L, 67, H, W)
    cl = np.stack([clim[[min(i + k, len(clim) - 1) for k in range(1, L + 1)]] for i in ics])
    lat = load_constants(a.data)["lat"]
    w = np.cos(np.deg2rad(lat))
    w = (w / w.mean())[:, None].astype(np.float32)
    tez = zscore(te, mean, std)
    sd = (std + EPS).astype(np.float32)[None, None, :, None, None]
    mn = mean.astype(np.float32)[None, None, :, None, None]

    def metrics(pred):
        mse = ((pred - truth) ** 2 * w).mean((-2, -1))  # (N, L, 67)
        pa, ta = pred - cl, truth - cl
        acc = (pa * ta * w).sum((-2, -1)) / np.sqrt((pa ** 2 * w).sum((-2, -1)) * (ta ** 2 * w).sum((-2, -1)) + 1e-30)
        rmse = np.sqrt(mse.mean(0))
        return dict(rmse=rmse.tolist(), acc=acc.mean(0).tolist(),
                    nrmse=(rmse[:, SCORED] / std[SCORED]).mean(1).tolist(),
                    acc_mean=acc.mean(0)[:, SCORED].mean(1).tolist())

    res = {"persistence": metrics(np.repeat(te[ics][:, None], L, 1)), "climatology": metrics(cl)}
    dyn = torch.tensor(E.DYN)
    for spec in a.cores:
        name, path = spec.split("=", 1)
        core = E.load(path, a.data, mean, std, inc, a.device)
        K = core.cfg.cores
        out = [[] for _ in range(K + 1 if K > 1 else 1)]  # the predicted world, then the K possible worlds
        with torch.no_grad():
            for i in range(0, len(ics), a.batch):
                j = ics[i:i + a.batch]
                x0 = torch.from_numpy(tez[j]).to(a.device)
                tis = torch.from_numpy(np.stack([tez[k + 1:k + 1 + L, E.TISR] for k in j])).to(a.device)
                doy = torch.tensor(j, device=a.device)
                if K > 1:
                    y, ws, _ = core.rollout(x0[:, dyn], doy, L, tis, worlds=True)
                    ys = [y] + list(ws.unbind(2))
                else:
                    ys = [core.rollout(x0[:, dyn], doy, L, tis)]
                for o, y in zip(out, ys):
                    o.append(x0[:, None].repeat(1, L, 1, 1, 1).index_copy(2, dyn.to(a.device), y).cpu().numpy())
        preds = []  # one world at a time, freeing its batches: 8 worlds of the test year fill half the memory
        while out:
            preds.append((np.concatenate(out.pop(0)) * sd + mn).astype(np.float32))
        res[name] = metrics(preds[0])
        if K > 1:
            for k in range(K):
                res[f"{name}/core{k}"] = metrics(preds[k + 1])
            m, lo, hi = preds[1].copy(), preds[1].copy(), preds[1].copy()  # in place, not a stack of K worlds
            for p in preds[2:]:
                m += p
                np.minimum(lo, p, out=lo)
                np.maximum(hi, p, out=hi)
            res[f"{name}/mean"] = metrics(m / K)
            del m
            inside = ((truth >= lo) & (truth <= hi))[:, :, SCORED]
            res[name]["cover"] = (inside * w).mean((0, 2, 3, 4)).tolist()
            del lo, hi, inside
            if core.cfg.kalman:  # the filter's own expectation of the error of the predicted world
                with torch.no_grad():
                    v = core.cover(L)[3].view(L, -1, len(E.DYN)).sum(1).cpu().numpy()  # (L, 66), increment units
                sig = np.zeros((L, contract.N_CHANNELS))
                sig[:, E.DYN] = np.sqrt(v) * inc[E.DYN] * (std[E.DYN] + EPS)
                res[name]["sigma"] = sig.tolist()
                ratio = sig[:, SCORED] / np.array(res[name]["rmse"])[:, SCORED]
                res[name]["sigma_over_rmse"] = ratio.mean(1).tolist()
    names = contract.CHANNEL_NAMES
    ls = [q for q in (0, 2, 4, 9) if q < L]
    print(f"test {a.test_year}, {len(ics)} ICs; nRMSE (65 ch) / ACC at days " + "/".join(str(q + 1) for q in ls))
    for k, e in res.items():
        r = np.array(e["rmse"])
        print(f"{k:14s} nrmse " + "/".join(f"{e['nrmse'][q]:.3f}" for q in ls)
              + "  acc " + "/".join(f"{e['acc_mean'][q]:.3f}" for q in ls) + "  "
              + " ".join(f"{n}:" + "/".join(f"{r[q, names.index(n)]:.3g}" for q in ls) for n in SHOW)
              + ("  cover " + "/".join(f"{e['cover'][q]:.3f}" for q in ls) if "cover" in e else "")
              + ("  sigma/rmse " + "/".join(f"{e['sigma_over_rmse'][q]:.2f}" for q in ls) if "sigma" in e else ""))
    out = a.out or os.path.join(os.path.dirname(a.cores[0].split("=", 1)[1]) if a.cores else ".", "score.json")
    with open(out, "w") as f:
        json.dump(dict(test_year=a.test_year, ics=int(len(ics)), leads=L, channels=names, arms=res), f)
    print("wrote", out)


if __name__ == "__main__":
    main()
