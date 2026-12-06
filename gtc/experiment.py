"""What training and scoring share: the normalized years, the statistics, the static fields, the core."""

import os
from typing import Dict, List

import numpy as np
import torch

from . import contract
from .data import DYN, OROG, ZYear, load_constants, load_years, stats, zscore
from .model import CoverTendencyCore, GraphCoreConfig, GraphTendencyCore
from .operator import PhysicalTerms

TISR = contract.CHANNEL_INDEX["tisr"]
SCORED_DYN = [i for i, c in enumerate(DYN) if c != TISR]  # the 65 scored channels among the 66 dynamic ones


def read_stats(path: str):
    """mean, std, inc, clim of a stats.npz; a world's cache of the + version keeps only the path of its climatology."""
    s = np.load(path)
    clim = s["clim"] if "clim" in s.files else np.load(str(s["clim_from"]))["clim"]
    return s["mean"], s["std"], s["inc"], clim


def load_stats(data: str, out: str, train_years: List[int], stats_from: str = None):
    """mean, std, inc, clim of the training years, cached in <out>/stats.npz with the data directory and the years
    they come from. A cache from other data, other years or without that record is computed again, so a reused
    output directory never trains or scores with the statistics of another split. ``stats_from``: a stats.npz of
    the same data and training years made elsewhere (the + version: physical_guide_flowmatching's of its 32-year
    run, the same quantities; it saves reading 32 years of the 1.5 deg grid, and the worlds of both studies then
    share one normalization)."""
    p = os.path.join(out, "stats.npz")
    src, years = os.path.realpath(data), sorted(int(y) for y in train_years)
    if os.path.exists(p):
        s = np.load(p)
        if "data" in s.files and "years" in s.files and str(s["data"]) == src and s["years"].tolist() == years:
            return read_stats(p)
        print(f"{p} is not from {src} {years}: computing the statistics again", flush=True)
    if stats_from:
        s = np.load(stats_from)
        mean, std, inc, clim = s["mean"], s["std"], s["inc"], s["clim"]
        print(f"statistics of {stats_from}", flush=True)
    else:
        mean, std, inc, clim = stats(load_years(data, years))
    os.makedirs(out, exist_ok=True)
    # the climatology of the 1.5 deg grid is 2.9 GB: a world's cache then points to the file it came from
    big = {"clim_from": np.array(os.path.realpath(stats_from))} if stats_from else {"clim": clim}
    np.savez(p, mean=mean, std=std, inc=inc, data=np.array(src), years=np.array(years), **big)
    return mean, std, inc, clim


def normalized_years(data: str, years: List[int], mean, std) -> Dict[int, torch.Tensor]:
    """year -> the normalized year: a tensor, or for a year on disk (1.5 deg) a ZYear normalized on access."""
    return {y: ZYear(x, mean, std) if isinstance(x, np.memmap) else torch.from_numpy(zscore(x, mean, std))
            for y, x in load_years(data, years).items()}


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
