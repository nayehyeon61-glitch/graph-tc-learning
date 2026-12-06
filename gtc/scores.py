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


def gain_by_term(rmse_a: np.ndarray, terms_a: np.ndarray, rmse_b: np.ndarray, terms_b: np.ndarray, std: np.ndarray):
    """The gain of A over B in the nRMSE (mean over the channels of RMSE / std), in % of B's, per lead, and its
    split into the contributions of the three terms: (L,), (L, 3). rmse (L, C), terms (L, C, 3) = the mean over the
    forecasts of ``forecast_scores``'s terms, std (C,). + = A better.

    RMSE_A - RMSE_B = (MSE_A - MSE_B) / (RMSE_A + RMSE_B) per channel and the MSE is the sum of the terms, so the
    contributions add up exactly to the gain (physical_guide_flowmatching scripts/eval_kai_breakdown.py)."""
    den = (rmse_b / std).mean(1)
    part = ((terms_b - terms_a) / ((rmse_a + rmse_b) * std)[..., None]).mean(1)
    return 100 * (1 - (rmse_a / std).mean(1) / den), 100 * part / den[:, None]
