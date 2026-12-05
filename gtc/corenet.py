"""The network between the cores: who reads whose world, and what that structure does to the cover.

Newman, Networks: An Introduction (2010), sections 6.13 (graph Laplacian, algebraic connectivity), 15.1 (the
small-world model), 18.2-18.4 (dynamics on networks, master stability condition, synchronization).

With K cores the analysis step of the Kalman graph (gtc/kalman.py) is a coupling on a network of the cores:

    x^k = w^k + g_k (sum_l W[k, l] w^l - w^k)        W[k, .]: the BLUE weights of the worlds core k reads, sum 1

    x = (I - G L) w,   L = I - W                     L is the Laplacian of the weighted network of the cores

the "spring-like" coupling of section 18.2.2. A difference between the worlds along an eigenvector of L with
eigenvalue lam is multiplied by (1 - g lam) in the analysis and by the cores' error growth a in the forecast, so per
day by a (1 - g lam). That is the master stability condition of sections 18.3.1 and 18.4 for the cover: the worlds
stay together (synchronized: a cover of bounded width, set by the noise) if

    |a (1 - g lam_r)| < 1  for every eigenvalue lam_r > 0 of L,   i.e.   (1 - 1/a) / g < lam_r < (1 + 1/a) / g

and drift apart along every mode outside that range. The structure of the network enters only through the
eigenvalues of L, the dynamics only through a and g. All cores reading all (``complete``) has lam = 1 for every
difference: all worlds are held equally. On a sparse network the smallest eigenvalue lam_2 (the algebraic
connectivity) is small: neighbours stay close while cores far apart on the network drift apart, a graded family of
worlds; a few shortcuts (``smallworld``) raise lam_2 again. The predicted world is always read from all the cores.

The learned filter has its own growth a_k for every core. Then ``sync_factors`` takes the day's error map on the
differences themselves, and ``leak`` measures how much of what the worlds share the unequal growth turns into a
difference every day.
"""

import torch


def core_network(K: int, kind: str = "complete", shortcuts: float = 0.0, seed: int = 0) -> torch.Tensor:
    """(K, K) bool, [k, l]: core k reads the world of core l (always its own).

    complete    every core reads every core (the mean field; the cover of gtc/kalman.py so far)
    ring        the two nearest neighbours on a circle: the regular lattice of the small-world model
    smallworld  the ring plus shortcuts: every other pair joined with probability ``shortcuts`` (section 15.1,
                the variant that adds shortcuts and removes nothing)
    star        core 0 reads all and all read core 0: a hub world and its satellites"""
    eye = torch.eye(K, dtype=torch.bool)
    if kind == "complete":
        return torch.ones(K, K, dtype=torch.bool)
    if kind == "star":
        M = eye.clone()
        M[0], M[:, 0] = True, True
        return M
    if kind in ("ring", "smallworld"):
        M = eye | torch.roll(eye, 1, 1) | torch.roll(eye, -1, 1)
        if kind == "smallworld":
            extra = torch.rand(K, K, generator=torch.Generator().manual_seed(seed)) < shortcuts
            M = M | torch.triu(extra, 1) | torch.triu(extra, 1).T
        return M
    raise ValueError(kind)


def difference_basis(K: int, dtype=None, device=None) -> torch.Tensor:
    """(K, K - 1): an orthonormal basis of the differences between the worlds (the vectors whose entries sum to 0)."""
    X = torch.eye(K, dtype=dtype, device=device) - 1.0 / K
    return torch.linalg.qr(X[:, :K - 1])[0]


def sync_factors(C: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """(..., K - 1): the factors by which one day (forecast, then analysis) multiplies a difference between the
    worlds, largest first: the magnitudes of the eigenvalues of the day's error map C diag(a) taken on the
    differences, U^T C diag(a) U with U = difference_basis(K). C (..., K, K) the coupling, a (..., K) the growth.
    Below 1 the analysis pulls the worlds together faster than the forecast drives them apart.

    With the same growth in every core the shared error (all worlds equal) is an eigenvector of C diag(a) (the rows
    of C sum to 1), and these are its other eigenvalues, the master stability factors a (1 - g lam). With unequal
    growth the eigenvalues of C diag(a) no longer split into shared and difference modes (identity coupling,
    a = (2, 0.5): eigenvalues 2 and 0.5, while a difference is multiplied by 1.25), and a shared error also turns
    into a difference every day: see ``leak``."""
    U = difference_basis(C.shape[-1], C.dtype, C.device)
    M = U.mT @ (C * a[..., None, :]) @ U
    return torch.linalg.eigvals(M).abs().sort(-1, descending=True).values


def leak(C: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """(...): how much of an error that all the worlds share becomes a difference between them in one day: the
    spread (root mean square about the mean) of C diag(a) 1 relative to its mean. 0 when every core has the same
    growth; then a cover is set by the noise and the sync factors alone."""
    e = (C @ a[..., None])[..., 0]
    m = e.mean(-1, keepdim=True)
    return (e - m).pow(2).mean(-1).sqrt() / m[..., 0].abs()
