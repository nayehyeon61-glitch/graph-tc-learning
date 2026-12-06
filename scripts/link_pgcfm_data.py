"""The data of the + version: physical_guide_flowmatching's 1.5 deg daily means in this repository's layout.

    python scripts/link_pgcfm_data.py --src ../physical_guide_flowmatching/data/era5_1p5_daily --out data/era5_1p5_daily

The study keeps one file of daily means per year, (D, 67, 121, 240) in the KAI channel layout (the same as ours),
in <src>/kaiday/<year>.npy, and the static fields in <src>/era5_data/constants/constants_<deg>deg.nc. Here every
year becomes a link <out>/<year>.npy to the study's file (nothing is copied: 2.9 GB a year) and the constants
<out>/constants.npz (lat, lon, orog as surface geopotential in m2 s-2, lsm). Years that the study has only as
6-hourly files (<src>/kai6h/<year>.nc, not yet cached) are reported; its scripts write the daily file on first use.
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gtc import contract  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="the study's data folder (kaiday, era5_data)")
    p.add_argument("--out", required=True)
    p.add_argument("--years", type=int, nargs="*", default=None, help="default: every year in <src>/kaiday")
    a = p.parse_args()
    src = os.path.abspath(a.src)
    os.makedirs(a.out, exist_ok=True)
    have = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(os.path.join(src, "kaiday", "*.npy"))
                  if os.path.basename(f)[:-4].isdigit())
    years = have if a.years is None else a.years
    missing = [y for y in years if y not in have]
    if missing:
        print(f"no daily file in {src}/kaiday for {missing} (the study writes it when it first reads the year)")
    rows = None
    for y in years:
        if y not in have:
            continue
        f = os.path.join(src, "kaiday", f"{y}.npy")
        x = np.load(f, mmap_mode="r")
        assert x.shape[1] == contract.N_CHANNELS, f"{f}: {x.shape}"
        rows = x.shape[-2]
        link = os.path.join(a.out, f"{y}.npy")
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(f, link)
    print(f"linked {len([y for y in years if y in have])} years ({rows} x {x.shape[-1] if rows else '?'}) into {a.out}")
    import xarray as xr
    for c in sorted(glob.glob(os.path.join(src, "era5_data", "constants", "constants_*deg.nc"))):
        with xr.open_dataset(c) as d:
            if rows is not None and len(d["lat"]) != rows:
                continue
            np.savez(os.path.join(a.out, "constants.npz"), lat=d["lat"].values.astype(np.float64),
                     lon=d["lon"].values.astype(np.float64),
                     # the study's constants keep the orography in metres; the state's orog channel and the
                     # physical terms use the surface geopotential
                     orog=(d["orography"].values * contract.CONST.gravity).astype(np.float32),
                     lsm=d["lsm"].values.astype(np.float32))
            print(f"constants from {c}")
            return
    raise FileNotFoundError(f"no constants_*deg.nc with {rows} latitudes under {src}/era5_data/constants")


if __name__ == "__main__":
    main()
