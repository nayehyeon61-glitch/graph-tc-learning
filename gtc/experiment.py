"""What training and scoring share: the normalized years, the statistics, the static fields, the core."""

import os
from typing import Dict, List

import numpy as np
import torch

from . import contract
from .data import DYN, OROG, load_constants, load_years, stats, zscore
from .model import CoverTendencyCore, GraphCoreConfig, GraphTendencyCore
from .operator import PhysicalTerms

TISR = contract.CHANNEL_INDEX["tisr"]
SCORED_DYN = [i for i, c in enumerate(DYN) if c != TISR]  # the 65 scored channels among the 66 dynamic ones


def load_stats(data: str, out: str, train_years: List[int]):
    """mean, std, inc, clim of the training years, cached in <out>/stats.npz with the data directory and the years
    they come from. A cache from other data, other years or without that record is computed again, so a reused
    output directory never trains or scores with the statistics of another split."""
    p = os.path.join(out, "stats.npz")
    src, years = os.path.realpath(data), sorted(int(y) for y in train_years)
    if os.path.exists(p):
        s = np.load(p)
        if "data" in s.files and "years" in s.files and str(s["data"]) == src and s["years"].tolist() == years:
            return s["mean"], s["std"], s["inc"], s["clim"]
        print(f"{p} is not from {src} {years}: computing the statistics again", flush=True)
    mean, std, inc, clim = stats(load_years(data, years))
    os.makedirs(out, exist_ok=True)
    np.savez(p, mean=mean, std=std, inc=inc, clim=clim, data=np.array(src), years=np.array(years))
    return mean, std, inc, clim


def normalized_years(data: str, years: List[int], mean, std) -> Dict[int, torch.Tensor]:
    return {y: torch.from_numpy(zscore(x, mean, std)) for y, x in load_years(data, years).items()}


def static_fields(const: Dict[str, np.ndarray]) -> torch.Tensor:
    """(4, H, W): orography (z-scored), land-sea mask, sin / cos latitude."""
    o = const["orog"]
    lat = np.deg2rad(const["lat"])[:, None] * np.ones_like(o)
    return torch.from_numpy(np.stack([(o - o.mean()) / o.std(), const["lsm"], np.sin(lat), np.cos(lat)]).astype(np.float32))


def build_core(cfg: GraphCoreConfig, data: str, mean, std, inc, scale_states=None, gscale=None):
    """The core on the data's grid (cfg.cores > 1: the cover of that many cores); the scale of the physical terms
    is fitted on ``scale_states`` (N, 66, H, W) or taken from ``gscale`` (a checkpoint)."""
    const = load_constants(data)
    terms = PhysicalTerms(mean, std, const["orog"], const["lat"], const["lon"])
    if gscale is not None:
        terms.scale = torch.as_tensor(gscale, dtype=torch.float64).view(-1, 1, 1)
    elif scale_states is not None:
        terms.fit_scale(scale_states)
    inc_dyn = torch.as_tensor(inc[DYN], dtype=torch.float32)
    return (CoverTendencyCore if cfg.cores > 1 else GraphTendencyCore)(cfg, terms, inc_dyn, static_fields(const))


def lat_weight(data: str) -> torch.Tensor:
    lat = load_constants(data)["lat"]
    w = np.cos(np.deg2rad(lat))
    return torch.as_tensor(w / w.mean(), dtype=torch.float32)


def save(path: str, core, args: dict, extra: dict = None):
    from dataclasses import asdict
    torch.save(dict(cfg=asdict(core.cfg), state=core.state_dict(), args=args, **(extra or {})), path + ".tmp")
    os.replace(path + ".tmp", path)


def load(path: str, data: str, mean, std, inc, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GraphCoreConfig(**ck["cfg"])
    gscale = next(v for k, v in ck["state"].items() if k.endswith("gscale"))  # the same in every core of a cover
    core = build_core(cfg, data, mean, std, inc, gscale=gscale.view(-1))
    core.load_state_dict(ck["state"])
    core.terms.to(device)
    return core.to(device).eval()


__all__ = ["DYN", "OROG", "TISR", "SCORED_DYN", "load_stats", "normalized_years", "build_core", "lat_weight", "save",
           "load"]
