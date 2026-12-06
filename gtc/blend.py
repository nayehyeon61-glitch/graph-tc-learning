"""The blend: possible worlds that ran on their own, put together afterwards by the Kalman graph's BLUE.

In the cover (gtc/model.py) the worlds exchange messages every day and the filter's schedule gives the weights.
Here nothing is exchanged (C = identity, the blend of the tendency-core study): every core runs its own forecast,
the error covariance of the worlds is measured on a fit year, per lead, V level and channel, and the predicted world
is the BLUE of the worlds with these weights. No training; it shows what worlds of different kinds know that the
others do not, before a cover is trained on them.
"""

import numpy as np
import torch

from .kalman import NoiseKalman
from .vnet import WorldLevels


def error_covariance(worlds, truth, levels: WorldLevels, w: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """(L, J, C, K, K): the area-weighted covariance of the errors of K worlds, per lead, V level and channel.
    worlds: K arrays (N, L, C, H, W) (numpy, may be memory maps); truth the same shape; w (H, 1) of mean 1."""
    N, L, C, H, W = truth.shape
    K, J = len(worlds), len(levels.T) + 1
    P = torch.zeros(L, J, C, K, K, dtype=torch.float64)
    for i in range(0, N, chunk):
        tr = torch.from_numpy(np.array(truth[i:i + chunk]))
        b = levels.bands(torch.stack([torch.from_numpy(np.array(f[i:i + chunk])) - tr for f in worlds]))
        P += torch.einsum("kaljchw,qaljchw->ljckq", b * w, b).double()  # b (K, n, L, J, C, H, W)
    return P / (N * H * W)


def blue_weights(P: torch.Tensor, ridge: float = 0.05) -> torch.Tensor:
    """(..., K): the Kalman graph's weights (ridged, non-negative, sum 1) for the error covariance P (..., K, K);
    a channel without error (a forcing) gets equal weights."""
    K = P.shape[-1]
    dead = torch.diagonal(P, dim1=-2, dim2=-1).sum(-1) <= 0
    P = torch.where(dead[..., None, None], torch.eye(K, dtype=P.dtype), P)
    f = NoiseKalman(K, 1, ridge=ridge)
    return f.weights(P)


def blend(worlds, S: torch.Tensor, levels: WorldLevels) -> torch.Tensor:
    """(n, L, C, H, W): sum over the levels j and the worlds k of S[l, j, c, k] x level j of world k.
    worlds: K tensors (n, L, C, H, W); S (L, J, C, K)."""
    b = levels.bands(torch.stack(list(worlds)))  # (K, n, L, J, C, H, W)
    return torch.einsum("ljck,knljchw->nlchw", S.to(b.dtype), b)
