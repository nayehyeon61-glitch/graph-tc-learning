"""A against B in the tendency core's terms: the nRMSE gain (%) and what of it is information and what amplitude.

    python scripts/compare_scores.py --stats runs/tc_conv/stats.npz A=runs/a/score.json:arm B=runs/b/score.json:arm ...

Every arm after the first is compared with the first (the reference B). The arm name defaults to the label. The
gain is split exactly into bias, information (the pattern correlation rose) and amplitude cost (the field faded, or
grew less wrong): gtc/scores.py ``gain_by_term``.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gtc.scores import gain_by_term  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stats", required=True)
    p.add_argument("--days", type=int, nargs="+", default=[1, 3, 5, 7, 10])
    p.add_argument("arms", nargs="+", help="label=score.json[:arm]; the first is the reference")
    a = p.parse_args()
    std = np.load(a.stats)["std"]
    arms = []
    for spec in a.arms:
        label, _, rest = spec.partition("=")
        path, _, arm = rest.partition(":")
        s = json.load(open(path))
        sc = np.array([i for i, n in enumerate(s["channels"]) if n not in ("orog", "tisr")])
        e = s["arms"][arm or label]
        arms.append((label, np.array(e["rmse"])[:, sc], np.array(e["terms"])[:, sc], e))
    q = [d - 1 for d in a.days]
    f = lambda v, n=3: " / ".join(f"{x:.{n}f}" for x in v)  # noqa: E731
    g = lambda v: " / ".join(f"{x:+.1f}" for x in v)  # noqa: E731
    print("days " + " / ".join(str(d) for d in a.days))
    for label, r, t, e in arms:
        print(f"{label:22s} nRMSE {f((r / std[sc]).mean(1)[q])} | ACC {f(np.array(e['acc_mean'])[q])} | "
              f"activity {f(np.array(e['activity_mean'])[q], 2)}")
    (lb, rb, tb, _) = arms[0]
    print(f"gain over {lb}, % of its nRMSE: total | information | amplitude | bias")
    for label, r, t, _ in arms[1:]:
        tot, part = gain_by_term(r, t, rb, tb, std[sc])
        print(f"{label:22s} {g(tot[q])} | {g(part[q, 1])} | {g(part[q, 2])} | {g(part[q, 0])}")


if __name__ == "__main__":
    main()
