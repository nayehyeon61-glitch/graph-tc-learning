"""The V of the worlds: the cover of the cores over the resolution of the world, shaped like a Graph V-Net.

The Graph V-Net (Li et al., IEEE Trans. Med. Imaging 42(12), 2023) reduces the nodes of a graph step by step, passes
messages on the graph of every level, expands the nodes again with a skip connection from the encoder at every level,
and supervises every level against the labels averaged to its resolution. Here the nodes carry a possible world and
the graph of a level is the graph between the cores:

    node reduction    the world at lower resolution: its spherical harmonics up to total wavenumber T, with T halved
                      at every step. On the 64 x 32 grid (2048 nodes, about T21): T10 (121 nodes), T5 (36), T2 (9).
                      A world at lower resolution is still a world.
    node expansion    back on the grid: the truncated world is a smooth field
    levels            level j = (the world at resolution j) - (the world at resolution j + 1); the bottom is the
                      low-resolution world itself. The levels add up to the world.
    graph of a level  the cover of the cores of that level: its own readout S and core graph C per channel (with the
                      Kalman graph: its own filter, fitted to the worlds' errors at that resolution, which is the
                      V-Net's supervision per level against the truth at that resolution)
    skip              what a core does not take from the others at a level stays its own detail
    bottom            the low-resolution worlds; the noise is mixed in here (``noise``): what spreads the worlds is
                      itself a random low-resolution world, not noise on the grid points

Why spherical harmonics and not the mean of 2 x 2 grid points: the truncation is an orthogonal projection in the
area-weighted mean square that the forecast is trained and scored with, so the error variances of the levels add up
exactly to the error variance of the world (one filter per level is then exact bookkeeping), and its result is
smooth, which the physical terms need because they take derivatives of what the cores go on from. Block means
expanded bilinearly are smooth but overlap (the levels' variances added up to 66% of the world's in a test); block
means copied to their block are orthogonal but leave steps at the block edges.
"""

import numpy as np
import torch
import torch.nn as nn


def cell_area(sin_lat: np.ndarray, cos_lat: np.ndarray) -> np.ndarray:
    """(H,) the area of every latitude row's cells: sin(upper edge) - sin(lower edge), the edges halfway to the next
    row and at most the pole. On a grid without the poles (5.625 deg: rows at +-87.1875) this is cos(lat) x a
    constant, the weights of the scores; a grid with the pole rows (1.5 deg, 121 rows) gets a small positive weight
    there instead of cos(90 deg) = 0, which the projections divide by."""
    lat = np.arctan2(sin_lat, cos_lat)
    half = 0.5 * np.median(np.abs(np.diff(lat)))
    return np.sin(np.minimum(lat + half, np.pi / 2)) - np.sin(np.maximum(lat - half, -np.pi / 2))


class WorldLevels(nn.Module):
    """The levels of the V on a latitude-longitude grid with latitudes ``sin_lat``, ``cos_lat`` (H,)."""

    def __init__(self, sin_lat: torch.Tensor, cos_lat: torch.Tensor, levels: int):
        super().__init__()
        mu, c = sin_lat.double().numpy(), cos_lat.double().numpy()
        H = len(mu)
        wgt = cell_area(mu, c)
        wgt = wgt / wgt.sum()
        # 32 latitudes: 10, 5, 2;  121 latitudes (1.5 deg with the poles): 40, 20, 10
        self.T = [((2 * H - 1) // 3) >> j for j in range(1, levels + 1)]
        for j, T in enumerate(self.T):
            # zonal wavenumber m: the harmonics of total wavenumber <= T span cos^m(lat) x polynomials of degree
            # <= T - m in sin(lat); P[m] projects a latitude profile on them, orthogonally under the area weights
            P = np.zeros((T + 1, H, H))
            for m in range(T + 1):
                q = np.linalg.qr(np.sqrt(wgt)[:, None] * c[:, None] ** m * np.polynomial.legendre.legvander(mu, T - m))[0]
                P[m] = (q / np.sqrt(wgt)[:, None]) @ (q * np.sqrt(wgt)[:, None]).T
            self.register_buffer(f"proj{j}", torch.as_tensor(P, dtype=torch.float32), persistent=False)
        self.register_buffer("area", torch.as_tensor(wgt / wgt.mean(), dtype=torch.float32)[:, None], persistent=False)

    def lowpass(self, x: torch.Tensor, j: int) -> torch.Tensor:
        """The world x (..., H, W) at the resolution of reduction j + 1 (total wavenumber <= T[j]), on the grid."""
        P = getattr(self, f"proj{j}")
        X = torch.fft.rfft(x, dim=-1)[..., :P.shape[0]]  # (..., H, T + 1): zonal wavenumbers 0..T
        X = torch.einsum("mij,...jm->...im", P.to(X.dtype), X)
        return torch.fft.irfft(X, n=x.shape[-1], dim=-1)

    def bands(self, x: torch.Tensor) -> torch.Tensor:
        """(..., C, H, W) -> (..., levels + 1, C, H, W): the levels of the V, the grid's detail first, the
        low-resolution world last. They add up to x and are orthogonal in the area-weighted mean square."""
        lo = [x] + [self.lowpass(x, j) for j in range(len(self.T))]
        return torch.stack([a - b for a, b in zip(lo, lo[1:])] + [lo[-1]], -4)

    def noise(self, shape, device=None) -> torch.Tensor:
        """A random low-resolution world (..., H, W): every harmonic of the bottom level with the same variance,
        area-mean variance 1. Without levels: white noise on the grid points."""
        z = torch.randn(*shape, device=device)
        if not self.T:
            return z
        T, (H, W) = self.T[-1], shape[-2:]
        return self.lowpass(z / self.area.sqrt(), len(self.T) - 1) * (H * W / (T + 1) ** 2) ** 0.5
