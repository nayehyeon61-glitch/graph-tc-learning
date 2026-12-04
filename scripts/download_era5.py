"""Download ERA5 5.625 deg daily means from WeatherBench2 (public, no credentials).

    python scripts/download_era5.py --out data/era5_5p625 --years 2012 2013 2014 2015 2016 2017

Writes <out>/<year>.npy (D, 67, 32, 64) float32 (about 200 MB a year) and <out>/constants.npz.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gtc.data import download_constants, download_year, open_wb2  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/era5_5p625")
    p.add_argument("--years", type=int, nargs="+", default=[2012, 2013, 2014, 2015, 2016, 2017])
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ds = open_wb2()
    c = os.path.join(a.out, "constants.npz")
    if not os.path.exists(c):
        download_constants(ds, c)
    for y in a.years:
        path = os.path.join(a.out, f"{y}.npy")
        if os.path.exists(path):
            continue
        t0 = time.time()
        print(f"{y} ...", flush=True)
        download_year(ds, y, path)
        print(f"{y} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
