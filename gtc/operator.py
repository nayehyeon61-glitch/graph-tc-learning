"""The physical-term cores: G(x), the discrete primitive-equation operator's own tendency of u, v, T, q on the 12
levels in two parts each (8 x 12 = 96 terms), at a normalized daily state.

Same operator as the tendency core (physical_guide_flowmatching, pgcfm/dyncore.py ``OperatorFeatures`` with
``split``): computed without gradient, divided by its ERA5 RMS per term, clamped at +-5, zero below ground. Each of
the 96 terms becomes one node of the core graph (gtc/graph.py).
"""

from typing import Optional

import numpy as np
import torch

from . import contract
from .physics import grid as pgrid
from .physics import primitive

PARTS = primitive.TENDENCY_PARTS  # u_adv u_frc v_adv v_frc T_h T_v q_h q_v
N_TERMS = len(PARTS) * contract.N_LEVELS  # 96
DYN = contract.DYNAMIC_CHANNELS
OROG = contract.CHANNEL_INDEX["orog"]


class PhysicalTerms:
    """x (B, 66, H, W) normalized dynamic channels -> G (B, 96, H, W), term-major: PARTS[k] at level l is
    channel k * 12 + l. ``mean``, ``std`` (67,) of the normalization; ``orog`` (H, W) surface geopotential [m2 s-2];
    ``lat``, ``lon`` in degrees."""

    def __init__(self, mean, std, orog, lat, lon, clamp: float = 5.0):
        self.mean = torch.as_tensor(np.asarray(mean), dtype=torch.float64).view(-1, 1, 1)
        self.std = torch.as_tensor(np.asarray(std) + contract.KAI_STD_EPS, dtype=torch.float64).view(-1, 1, 1)
        self.orog = torch.as_tensor(np.asarray(orog), dtype=torch.float64)
        self.grid = pgrid.SphereGrid(list(lat), list(lon))
        self.H = len(lat)
        # a grid with the pole rows (1.5 deg, 121 x 240): the operator is not defined at the poles (1 / cos(lat)),
        # G is zero there (pgcfm/dyncore.py OperatorFeatures, the tendency core +)
        self.poles = len(self.grid.lat_rows) != self.H
        self.clamp = clamp
        self.scale = torch.ones(N_TERMS, 1, 1, dtype=torch.float64)

    def raw(self, x: torch.Tensor):
        """(G in SI units per second (B, 96, H, W) float64, above-ground mask (B, 96, H, W))."""
        B = x.shape[0]
        full = x.new_empty(B, contract.N_CHANNELS, *x.shape[-2:], dtype=torch.float64)
        full[:, DYN] = x.double()
        full = full * self.std + self.mean
        full[:, OROG] = self.orog
        F = pgrid.fields_from_state(full)
        P = pgrid.strong_parts(F, self.grid)
        m = pgrid.above_ground_mask(F["sp"], self.grid)  # (B, 12, H, W)
        return self._full(torch.cat([P[k] for k in PARTS], 1)), self._full(m.repeat(1, len(PARTS), 1, 1))

    def _full(self, t: torch.Tensor) -> torch.Tensor:
        """The rows where the operator is defined -> all rows (zero on the pole rows)."""
        if not self.poles:
            return t
        return t.new_zeros(*t.shape[:-2], self.H, t.shape[-1]).index_copy(-2, self.grid.lat_rows, t)

    def fit_scale(self, states: torch.Tensor, chunk: int = 16) -> torch.Tensor:
        """Area-weighted RMS of every term over the valid points of ``states`` (N, 66, H, W). With the pole rows:
        equatorward of 85 deg (the rows next to the poles carry the 1 / cos(lat) amplification of the operator,
        up to 38 x at 88.5 deg; their values are kept, clamped, as in the tendency core +)."""
        w = torch.cos(self.grid.lat).view(1, 1, -1, 1)
        if self.poles:
            w = w * (self.grid.lat.abs() <= np.deg2rad(85.0) + 1e-12).view(1, 1, -1, 1)
        sq = torch.zeros(N_TERMS, dtype=torch.float64)
        n = torch.zeros(N_TERMS, dtype=torch.float64)
        with torch.no_grad():
            for i in range(0, states.shape[0], chunk):
                g, m = self.raw(states[i:i + chunk])
                sq += (g ** 2 * m * w).sum((0, 2, 3))
                n += (m * w).sum((0, 2, 3))
        self.scale = torch.sqrt(sq / n.clamp_min(1e-12)).clamp_min(1e-30).view(-1, 1, 1)
        return self.scale

    def to(self, device):
        for k in ("mean", "std", "orog", "scale"):
            setattr(self, k, getattr(self, k).to(device))
        g = self.grid
        g.lat, g.lon, g.p, g.lat_rows = g.lat.to(device), g.lon.to(device), g.p.to(device), g.lat_rows.to(device)
        if g.polar_filter is not None:
            g.polar_filter = g.polar_filter.to(device)
        return self

    def __call__(self, x: torch.Tensor, scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.no_grad():
            g, m = self.raw(x.detach())
            s = self.scale if scale is None else scale
            g = (g / s).clamp(-self.clamp, self.clamp) * m
        return g.to(x.dtype)
