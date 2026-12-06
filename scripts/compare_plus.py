"""The Kalman graph + next to the study's own blend and loop of the same worlds (physical_guide_flowmatching
docs/kai_tendency_plusplus_1p5_daily_32y.md): nRMSE, and the paired cells (65 channels x leads) that are better or
worse with 95 % bootstrap intervals over the ICs, as the study counts them.

    python scripts/compare_plus.py runs/kalman_plus_1p5_32y/score.json \
        --study ../physical_guide_flowmatching/runs/kaiplus_1p5_daily_32y/score_pp.json

Both scores are on the same test ICs (2017, every 3rd day). The paired part needs both score_raw files
(<ours>/score_raw.npz and the study's <name>_raw.npz next to its json); without them only the table is printed.
"""

import argparse
import json
import os

import numpy as np

A, B = "core_plus_u64", "core_plus_u64_s1"
STUDY = [("kai", "KAI"), ("kai_ro", "fine-tuned KAI"), (A, "core alone"), (f"blend_{A}+{B}", "blend (KAI + two cores)"),
         (f"blend_{A}+{B}@kai_ro", "++ blend"), (f"loop_{A}+{B}@kai_ro", "++ loop"),
         ("blend_climatology@kai_ro", "fine-tuned KAI damped to clim.")]


def raw_of(path):
    """The per-forecast squared errors next to a score json: <dir>/score_raw.npz or <name>_raw.npz."""
    for p in (os.path.splitext(path)[0] + "_raw.npz", os.path.join(os.path.dirname(path), "score_raw.npz")):
        if os.path.exists(p):
            return np.load(p)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ours")
    p.add_argument("--study", required=True)
    p.add_argument("--days", type=int, nargs="+", default=[1, 3, 5, 7, 10])
    p.add_argument("--base", default=f"blend_{A}+{B}@kai_ro", help="the study's arm the paired cells are against")
    p.add_argument("--boot", type=int, default=500)
    a = p.parse_args()
    ours = json.load(open(a.ours))
    if not os.path.exists(a.study):
        print(f"no {a.study}: the study's score of these worlds is not there; our arms only")
        study = {"arms": {}, "channels": ours["channels"]}
    else:
        study = json.load(open(a.study))
    names = ours["channels"]
    sc = [i for i, n in enumerate(names) if n not in ("orog", "tisr")]
    q = [d - 1 for d in a.days if d <= ours["leads"]]
    f = lambda v: " / ".join(f"{v[i]:.3f}" for i in q)  # noqa: E731
    print("nRMSE (65 channels), days " + " / ".join(str(i + 1) for i in q))
    for k, label in STUDY:
        if k in study["arms"]:
            print(f"  study  {label:32s} {f(study['arms'][k]['nrmse'])}")
    for k, e in ours["arms"].items():
        if "/" not in k:  # the possible worlds of a cover: in score.json, not here
            print(f"  ours   {k:32s} {f(e['nrmse'])}")
    ro, rs = raw_of(a.ours), raw_of(a.study) if os.path.exists(a.study) else None
    if ro is None or rs is None or f"{a.base}__mse" not in rs.files:
        print("(no paired cells: a score_raw file or the study's arm is missing)")
        return
    std = np.load(os.path.join(os.path.dirname(a.ours), "stats.npz"))["std"]
    base = rs[f"{a.base}__mse"]
    rng = np.random.default_rng(0)
    nr = lambda m: (np.sqrt(m.mean(0))[:, sc] / std[sc]).mean(1)  # noqa: E731
    print(f"paired against the study's {a.base}: nRMSE change % (95 % interval) by day; cells better / worse "
          f"of {len(sc) * base.shape[1]}")
    for k in ours["arms"]:
        if "/" in k or f"{k}__mse" not in ro.files:
            continue
        m = ro[f"{k}__mse"]
        if m.shape != base.shape:
            print(f"  {k}: other ICs or leads than the study's ({m.shape} vs {base.shape})")
            continue
        idx = rng.integers(0, len(m), (a.boot, len(m)))
        bn = np.stack([nr(m[i]) / nr(base[i]) - 1 for i in idx])
        bs = np.stack([np.sqrt(m[i].mean(0)) / np.sqrt(base[i].mean(0)) - 1 for i in idx[:300]])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rel = nr(m) / nr(base) - 1
        blo, bhi = np.percentile(bn, [2.5, 97.5], axis=0)
        print(f"  {k:44s} " + "  ".join(f"{100 * rel[i]:+.1f} ({100 * blo[i]:+.1f}, {100 * bhi[i]:+.1f})" for i in q)
              + f"   {int((hi < 0)[:, sc].sum())} / {int((lo > 0)[:, sc].sum())}")


if __name__ == "__main__":
    main()
