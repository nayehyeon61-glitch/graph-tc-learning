"""The Kalman graph of the noise: the error covariance of the K possible worlds, carried through the forecast, and
the messages the cores exchange because of it.

Notation of Asch, Bocquet and Nodet, Data Assimilation (2016), sections 3.2.5 (BLUE) and 3.4 (Kalman filter). For
one channel the filter's state is the error vector of the K worlds, e = (w^1 - x^t, ..., w^K - x^t), with covariance
P (K x K) in units of the channel's daily increment variance. All cores start from the same analysis, so
P_0 = p0 1 1^T. Every day:

    forecast   P^f = A P^a A^T + Q      A = diag(a_k): growth of core k's own error over a day
                                        Q = exp(N) + floor I, N symmetric: the model noise of the cores, correlated
                                        between them. The matrix logarithm N treats every core the same way; a
                                        Cholesky factor of Q does not (its first core is special), and with it Adam
                                        tilted the weights of two worlds with the same errors to 0.85 / 0.15 within
                                        six steps before coming back.
    BLUE       s = (P^f + r I)^-1 1, negative weights set to zero, normalized to sum 1
               y = sum_k s_k w^k        the predicted world;  v = s^T P^f s its error variance
               r = ridge x mean variance of the worlds: while the worlds' errors are nearly the same (the start of
               the training, cores of the same kind) the exact BLUE divides by the difference of two nearly equal
               numbers and would pick a side for no reason; the ridge keeps it at the mean world until the
               difference is real
    analysis   x^k = w^k + g_k (y - w^k)        every core assimilates the other worlds: the innovation y - w^k is
                                                the message core k receives over the core graph, g_k its gain
               P^a = C P^f C^T,  C = (I - G) + G 1 s^T    (g = 0: the cores keep their own worlds, the blend;
                                                           g = 1: all go on from the predicted world, the loop)
               With a network between the cores (``reads``, gtc/corenet.py) core k assimilates only the worlds it
               reads: row k of 1 s^T becomes the BLUE weights over those worlds. The predicted world y is read
               from all cores in any case.

After the initial time no observation exists, so the only data a core can assimilate during a forecast are the other
worlds. The noise itself is assimilated in training: p0, a and N are fitted by the Gaussian likelihood of the worlds'
errors against the truth (``innovation_nll``), i.e. the filter learns how large and how correlated the cores' errors
are at every lead, and the weights s follow from that. The weights enter the forecast without gradient, so the
forecast error trains the cores and the gains g, and the likelihood trains the noise.

Noise mixed into the worlds (``spread``): after the analysis, a noise of variance r = spread x mean variance of the
worlds, independent between the cores, can be added to what every core goes on from. It is in the filter exactly:

    P^a <- P^a + r I

which is what the ridge of the BLUE assumes without doing it (a ridge r I on P is the covariance of an independent
noise in every world). The ridge keeps the weights from picking a side; the noise does it by really spreading the
worlds, and the cores learn to go on from spread worlds. Which noise is mixed in is the cover's choice
(gtc/vnet.py: a random low-resolution world at the bottom of the V).

P does not depend on the state: one schedule of weights per channel and lead for all forecasts. Making Q follow the
innovations of the days before the initial time (the book's adaptive scheme, section 3.5.2) is the next step.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoiseKalman(nn.Module):
    def __init__(self, cores: int, channels: int, p0: float = 0.01, q0: float = 1.0, rho: float = 0.9,
                 floor: float = 1e-3, ridge: float = 0.05, spread: torch.Tensor = None,
                 reads: torch.Tensor = None):
        super().__init__()
        self.K, self.floor, self.ridge = cores, floor, ridge
        inv_softplus = lambda v: math.log(math.expm1(v))  # noqa: E731
        self.p0 = nn.Parameter(torch.full((channels,), inv_softplus(p0)))
        self.growth = nn.Parameter(torch.full((channels, cores), inv_softplus(1.0)))
        lam, U = torch.linalg.eigh(q0 * (rho * torch.ones(cores, cores) + (1 - rho) * torch.eye(cores)))
        self.noise = nn.Parameter(((U * lam.log()) @ U.T).expand(channels, cores, cores).clone())  # log Q
        self.gain = nn.Parameter(torch.zeros(channels, cores))
        # (channels,): variance of the noise mixed into the worlds, relative to their mean error variance
        self.register_buffer("spread", torch.zeros(channels) if spread is None else spread.float(), persistent=False)
        # (K, K) bool: core k reads the world of core l (gtc/corenet.py); None: every core reads every core
        self.register_buffer("reads", reads, persistent=False)

    def weights(self, P: torch.Tensor) -> torch.Tensor:
        """The (ridged, non-negative) BLUE weights s (..., K) of the worlds with error covariance P (..., K, K)."""
        r = self.ridge * torch.diagonal(P, dim1=-2, dim2=-1).mean(-1)[..., None, None]
        z = torch.linalg.solve(P + r * torch.eye(self.K, device=P.device), torch.ones_like(P[..., :1]))[..., 0]
        z = z.clamp_min(0.0)
        return z / z.sum(-1, keepdim=True)

    def local_weights(self, P: torch.Tensor) -> torch.Tensor:
        """(..., K, K): row k = the same BLUE weights over the worlds core k reads only, zero for the others."""
        m = self.reads.to(P.dtype)
        eye = torch.eye(self.K, device=P.device)
        Pk = P[..., None, :, :] * (m[:, :, None] * m[:, None, :]) + torch.diag_embed(1 - m)  # unread worlds cut off
        r = self.ridge * torch.diagonal(P, dim1=-2, dim2=-1).mean(-1)[..., None, None, None]
        z = torch.linalg.solve(Pk + r * eye, m[..., None])[..., 0].clamp_min(0.0) * m
        return z / z.sum(-1, keepdim=True)

    def schedule(self, steps: int, noise: bool = False):
        """(P^f (steps, C, K, K), s (steps, C, K), coupling C of the worlds (steps, C, K, K), v (steps, C),
        r (steps, C)): r[d] is the variance of the noise mixed into the worlds after the analysis of day d + 1
        (zero unless ``noise``: a forecast without the noise does not count it)."""
        eye = torch.eye(self.K, device=self.p0.device)
        a, g = F.softplus(self.growth), torch.sigmoid(self.gain)[:, :, None]
        Q = torch.linalg.matrix_exp(0.5 * (self.noise + self.noise.mT)) + self.floor * eye
        P = F.softplus(self.p0)[:, None, None] * torch.ones_like(eye)
        Pf, S, Cw, V, R = [], [], [], [], []
        for _ in range(steps):
            P = a[:, :, None] * P * a[:, None, :] + Q
            s = self.weights(P)
            Pf.append(P)
            S.append(s)
            V.append(torch.einsum("ck,ckl,cl->c", s, P, s))
            W = s[:, None, :] if self.reads is None else self.local_weights(P)  # what every core assimilates
            Cw.append((1 - g) * eye + g * W.detach())  # what moves the worlds
            C = (1 - g) * eye + g * W
            P = C @ P @ C.mT
            R.append(self.spread * noise * torch.diagonal(P, dim1=-2, dim2=-1).mean(-1))
            P = P + R[-1][:, None, None] * eye
        return torch.stack(Pf), torch.stack(S), torch.stack(Cw), torch.stack(V), torch.stack(R)


def innovation_nll(Pf: torch.Tensor, err: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Gaussian negative log-likelihood, per world, of the worlds' errors under N(0, P^f).

    Pf (D, C, K, K); err (B, D, K, C, H, W) = (world - truth) in the filter's units; w area weights (H, 1) with
    mean 1. The errors are data here (no gradient to the cores): only the noise model learns from this term."""
    B, D, K, C, H, W = err.shape
    E = torch.einsum("bdkchw,bdlchw->dckl", err * w, err).detach() / (B * H * W)
    chol = torch.linalg.cholesky(Pf)
    logdet = 2 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    trace = torch.diagonal(torch.cholesky_solve(E, chol), dim1=-2, dim2=-1).sum(-1)
    return 0.5 * (logdet + trace).mean() / K
