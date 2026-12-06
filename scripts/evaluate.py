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

Every arm also gets the tendency core's long-lead criterion (gtc/scores.py): ``activity`` (the amplitude of the
forecast's anomaly pattern over the truth's) and ``terms``, the squared error split into bias, information (falls
only when the pattern correlation rises) and amplitude cost (falls when the field fades); printed as the means over
the scored channels in units of the channel's variance.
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
from gtc.scores import forecast_scores  # noqa: E402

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

    def per_ic(pred, tr, c):
        """(n, L, 67) squared error, ACC and activity, (n, L, 67, 3) the terms of every forecast (gtc/scores.py)."""
        return forecast_scores(pred, tr, c, w)

    def summary(mse, acc, act, terms):  # over the initial conditions
        rmse = np.sqrt(mse.mean(0))
        t = terms.mean(0)[:, SCORED] / (std[SCORED] ** 2)[None, :, None]  # in units of the channel's variance
        return dict(rmse=rmse.tolist(), acc=acc.mean(0).tolist(),
                    nrmse=(rmse[:, SCORED] / std[SCORED]).mean(1).tolist(),
                    acc_mean=acc.mean(0)[:, SCORED].mean(1).tolist(),
                    activity=act.mean(0).tolist(), activity_mean=act.mean(0)[:, SCORED].mean(1).tolist(),
                    terms=terms.mean(0).tolist(),  # (L, 67, 3): bias, information, amplitude cost
                    terms_mean=t.mean(1).tolist())  # (L, 3), mean over the scored channels

    def metrics(pred):
        return summary(*per_ic(pred, truth, cl))

    res = {"persistence": metrics(np.repeat(te[ics][:, None], L, 1)), "climatology": metrics(cl)}
    dyn = torch.tensor(E.DYN)
    for spec in a.cores:
        name, path = spec.split("=", 1)
        core = E.load(path, a.data, mean, std, inc, a.device)
        K = core.cfg.cores
        # scored batch by batch: the forecasts of K worlds over the test year do not fit in memory for K = 8
        names = [name] + ([f"{name}/core{k}" for k in range(K)] + [f"{name}/mean"] if K > 1 else [])
        per, cov = {n: ([], [], [], []) for n in names}, []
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
                preds = [(x0[:, None].repeat(1, L, 1, 1, 1).index_copy(2, dyn.to(a.device), y).cpu().numpy() * sd
                          + mn).astype(np.float32) for y in ys]
                tr, c = truth[i:i + a.batch], cl[i:i + a.batch]
                if K > 1:
                    worlds = np.stack(preds[1:])  # (K, n, L, 67, H, W)
                    preds.append(worlds.mean(0))
                    inside = ((tr >= worlds.min(0)) & (tr <= worlds.max(0)))[:, :, SCORED]
                    cov.append((inside * w).mean((2, 3, 4)))  # (n, L)
                for nm, p in zip(names, preds):
                    for lst, v in zip(per[nm], per_ic(p, tr, c)):
                        lst.append(v)
        for nm in names:
            res[nm] = summary(*(np.concatenate(v) for v in per[nm]))
        if K > 1:
            res[name]["cover"] = np.concatenate(cov).mean(0).tolist()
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
              + "  activity " + "/".join(f"{e['activity_mean'][q]:.2f}" for q in ls)
              + "  info " + "/".join(f"{e['terms_mean'][q][1]:.3f}" for q in ls)
              + "  amp " + "/".join(f"{e['terms_mean'][q][2]:.3f}" for q in ls)
              + ("  cover " + "/".join(f"{e['cover'][q]:.3f}" for q in ls) if "cover" in e else "")
              + ("  sigma/rmse " + "/".join(f"{e['sigma_over_rmse'][q]:.2f}" for q in ls) if "sigma" in e else ""))
    out = a.out or os.path.join(os.path.dirname(a.cores[0].split("=", 1)[1]) if a.cores else ".", "score.json")
    with open(out, "w") as f:
        json.dump(dict(test_year=a.test_year, ics=int(len(ics)), leads=L, channels=names, arms=res), f)
    print("wrote", out)


if __name__ == "__main__":
    main()
