"""Scores of a forecast against the truth, per forecast: squared error, ACC, and the split of the squared error into
what only information can lower and what a weaker field lowers (the tendency core's criterion for the long leads,
physical_guide_flowmatching docs/kai_tendency.md section 3, scripts/run_kai_tendency.py ``metrics_chunk``)."""

import numpy as np


def forecast_scores(pred: np.ndarray, truth: np.ndarray, clim: np.ndarray, w: np.ndarray):
    """pred, truth, clim (..., H, W); w (H, 1) area weights of mean 1. Returns, over the grid (...):

    mse       the area-weighted squared error
    acc       the anomaly correlation against ``clim``
    activity  a = s_f / s_o: the amplitude of the forecast's anomaly pattern over the truth's (1 = as strong as
              the truth; a forecast that fades towards the climatology has a < 1)
    terms     (..., 3), adding up to mse:  bias^2 + s_o^2 (1 - r^2) + s_o^2 (a - r)^2
              bias          the difference of the two area means
              information   what is left at the best amplitude (a = r): falls only when the pattern correlation r
                            rises
              amplitude     the cost of a field stronger (or weaker) than its information supports
    """
    mse = ((pred - truth) ** 2 * w).mean((-2, -1))
    pa, ta = pred - clim, truth - clim
    acc = (pa * ta * w).sum((-2, -1)) / np.sqrt((pa ** 2 * w).sum((-2, -1)) * (ta ** 2 * w).sum((-2, -1)) + 1e-30)
    mf, mo = (pa * w).mean((-2, -1), dtype=np.float64), (ta * w).mean((-2, -1), dtype=np.float64)
    vf = np.maximum((pa ** 2 * w).mean((-2, -1), dtype=np.float64) - mf ** 2, 0)
    vo = np.maximum((ta ** 2 * w).mean((-2, -1), dtype=np.float64) - mo ** 2, 0)
    cov = (pa * ta * w).mean((-2, -1), dtype=np.float64) - mf * mo
    info = vo - np.where(vf > 1e-30, cov ** 2 / (vf + 1e-30), 0.0)  # s_o^2 (1 - r^2)
    terms = np.stack([(mf - mo) ** 2, info, vf + vo - 2 * cov - info], -1)
    return mse, acc, np.sqrt(vf / (vo + 1e-30)), terms


def forecast_scores_torch(pred, truth, clim, w):
    """``forecast_scores`` for torch tensors (on a GPU), the area sums in float64; returns numpy arrays."""
    import torch
    s = lambda x: (x * w).sum((-2, -1), dtype=torch.float64) / (x.shape[-2] * x.shape[-1])  # noqa: E731  area mean
    pa, ta = pred - clim, truth - clim
    mse = s((pred - truth) ** 2)
    paa, taa, pta = s(pa * pa), s(ta * ta), s(pa * ta)
    acc = pta / torch.sqrt(paa * taa + 1e-30)
    mf, mo = s(pa), s(ta)
    vf, vo = (paa - mf ** 2).clamp_min(0), (taa - mo ** 2).clamp_min(0)
    cov = pta - mf * mo
    info = vo - torch.where(vf > 1e-30, cov ** 2 / (vf + 1e-30), torch.zeros_like(vf))
    terms = torch.stack([(mf - mo) ** 2, info, vf + vo - 2 * cov - info], -1)
    return tuple(x.cpu().numpy() for x in (mse, acc, torch.sqrt(vf / (vo + 1e-30)), terms))


def gain_by_term(rmse_a: np.ndarray, terms_a: np.ndarray, rmse_b: np.ndarray, terms_b: np.ndarray, std: np.ndarray):
    """The gain of A over B in the nRMSE (mean over the channels of RMSE / std), in % of B's, per lead, and its
    split into the contributions of the three terms: (L,), (L, 3). rmse (L, C), terms (L, C, 3) = the mean over the
    forecasts of ``forecast_scores``'s terms, std (C,). + = A better.

    RMSE_A - RMSE_B = (MSE_A - MSE_B) / (RMSE_A + RMSE_B) per channel and the MSE is the sum of the terms, so the
    contributions add up exactly to the gain (physical_guide_flowmatching scripts/eval_kai_breakdown.py)."""
    den = (rmse_b / std).mean(1)
    part = ((terms_b - terms_a) / ((rmse_a + rmse_b) * std)[..., None]).mean(1)
    return 100 * (1 - (rmse_a / std).mean(1) / den), 100 * part / den[:, None]


def summarize(mse: np.ndarray, acc: np.ndarray, act: np.ndarray, terms: np.ndarray, std: np.ndarray, scored) -> dict:
    """The scores of an arm from its per-forecast arrays (N, L, C) and terms (N, L, C, 3): what score.json holds.
    ``scored``: the channels of the nRMSE; ``terms_mean`` is in units of the channel's variance."""
    rmse = np.sqrt(mse.mean(0))
    t = terms.mean(0)[:, scored] / (std[scored] ** 2)[None, :, None]
    return dict(rmse=rmse.tolist(), acc=acc.mean(0).tolist(),
                nrmse=(rmse[:, scored] / std[scored]).mean(1).tolist(),
                acc_mean=acc.mean(0)[:, scored].mean(1).tolist(),
                activity=act.mean(0).tolist(), activity_mean=act.mean(0)[:, scored].mean(1).tolist(),
                terms=terms.mean(0).tolist(),  # (L, C, 3): bias, information, amplitude cost
                terms_mean=t.mean(1).tolist())  # (L, 3), mean over the scored channels


def score_line(name: str, e: dict, channels: list, leads, show=("z500", "t850", "t2m", "u850", "q700")) -> str:
    """One printed line of an arm of score.json at the lead indices ``leads``."""
    r = np.array(e["rmse"])
    f = lambda v, n=3: "/".join(f"{v[q]:.{n}f}" for q in leads)  # noqa: E731
    return (f"{name:14s} nrmse {f(e['nrmse'])}  acc {f(e['acc_mean'])}  "
            + " ".join(f"{n}:" + "/".join(f"{r[q, channels.index(n)]:.3g}" for q in leads) for n in show)
            + f"  activity {f(e['activity_mean'], 2)}  info {f([t[1] for t in e['terms_mean']])}"
            + f"  amp {f([t[2] for t in e['terms_mean']])}")
