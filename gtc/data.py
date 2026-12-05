"""ERA5 at 5.625 deg (WeatherBench2 64 x 32, no pole rows) as daily means in the KAI channel layout.

The download follows physical_guide_flowmatching scripts/wb2_to_kai.py (``--daily-mean``), so the numbers are the
ones the tendency core was trained and scored on (docs/kai_tendency.md: train 2012-15, val 2016, test 2017):
  * daily mean of 00/06/12/18 UTC, 67 channels (z, q, t, u, v x 12 levels, t2m, sp, tisr, tcwv, orog, msl, skt)
  * tisr computed (ERA5 convention: 1 h accumulation ending at the valid time); skt := t2m (not in the zarr)
Statistics (mean, std, increment std, daily climatology) come from the training years only.
"""

import os
from typing import Dict, List

import numpy as np

from . import contract

URL = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
       "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr")
UPPER = {"z": "geopotential", "q": "specific_humidity", "t": "temperature",
         "u": "u_component_of_wind", "v": "v_component_of_wind"}
SURF = {"t2m": "2m_temperature", "sp": "surface_pressure", "tcwv": "total_column_water_vapour",
        "msl": "mean_sea_level_pressure"}
SOLAR_CONSTANT = 1361.0
EPS = contract.KAI_STD_EPS
TISR = contract.CHANNEL_INDEX["tisr"]
OROG = contract.CHANNEL_INDEX["orog"]
DYN = contract.DYNAMIC_CHANNELS


# ------------------------------------------------------------------------------------------------ download
def open_wb2():
    import xarray as xr
    return xr.open_zarr(URL, storage_options={"client_kwargs": {"trust_env": True}})


def tisr_1h(times, lat_deg, lon_deg, n_sub=12):
    """ERA5-style TOA incident solar radiation [J m-2]: integral over the hour ending at each time."""
    lat = np.deg2rad(lat_deg)[:, None]
    out = np.zeros((len(times), len(lat_deg), len(lon_deg)), dtype=np.float32)
    for i, t in enumerate(times):
        t = np.datetime64(t, "s")
        doy = (t - t.astype("datetime64[Y]")).astype(float) / 86400.0
        acc = 0.0
        for s in range(n_sub):
            tt = doy - (s + 0.5) / n_sub / 24.0
            decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (tt + 284 - 1) / 365.0)
            utc = (tt % 1.0) * 24.0
            ha = np.deg2rad(15.0 * (utc + lon_deg[None, :] / 15.0 - 12.0))
            cz = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
            acc = acc + SOLAR_CONSTANT * np.clip(cz, 0.0, None) * 3600.0 / n_sub
        out[i] = acc
    return out


def fields_of(ds, sel) -> np.ndarray:
    """(T, 67, H, W) float32: the KAI channels of the times in ``sel``."""
    times, lat, lon = sel.time.values, sel.latitude.values, sel.longitude.values
    f = np.empty((len(times), contract.N_CHANNELS, len(lat), len(lon)), dtype=np.float32)
    for v, name in UPPER.items():
        f[:, contract.level_slice(v)] = sel[name].sel(level=contract.LEVELS_HPA).transpose(
            "time", "level", "latitude", "longitude").values
    for v, name in SURF.items():
        f[:, contract.CHANNEL_INDEX[v]] = sel[name].transpose("time", "latitude", "longitude").values
    f[:, contract.CHANNEL_INDEX["skt"]] = f[:, contract.CHANNEL_INDEX["t2m"]]
    f[:, TISR] = tisr_1h(times, lat, lon)
    f[:, OROG] = ds.geopotential_at_surface.transpose("latitude", "longitude").values
    return f


def download_year(ds, year: int, path: str) -> None:
    """``path`` (.npy): daily means (D, 67, 32, 64) of one year, written month by month."""
    sel = ds.sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
    T = sel.sizes["time"]
    assert T % 4 == 0, year
    out = np.zeros((T // 4, contract.N_CHANNELS, sel.sizes["latitude"], sel.sizes["longitude"]), np.float32)
    for m in range(1, 13):
        sm = sel.isel(time=sel.time.dt.month == m)
        assert (sm.time.dt.hour.values.reshape(-1, 4) == [0, 6, 12, 18]).all(), (year, m)
        f = fields_of(ds, sm)
        if not np.isfinite(f).all():
            raise RuntimeError(f"{year}-{m:02d}: non-finite values")
        i0 = int((sm.time.values[0] - np.datetime64(f"{year}-01-01")) / np.timedelta64(1, "D"))
        out[i0:i0 + len(f) // 4] = f.reshape(-1, 4, *f.shape[1:]).mean(1)
        print(f"  {year}-{m:02d}", flush=True)
    np.save(path + ".tmp.npy", out)
    os.replace(path + ".tmp.npy", path)


def download_constants(ds, path: str) -> None:
    np.savez(path, lat=ds.latitude.values.astype(np.float64), lon=ds.longitude.values.astype(np.float64),
             orog=ds.geopotential_at_surface.transpose("latitude", "longitude").values.astype(np.float32),
             lsm=ds.land_sea_mask.transpose("latitude", "longitude").values.astype(np.float32))


# ------------------------------------------------------------------------------------------------ loading
def load_years(root: str, years: List[int]) -> Dict[int, np.ndarray]:
    return {y: np.load(os.path.join(root, f"{y}.npy")) for y in years}


def load_constants(root: str) -> Dict[str, np.ndarray]:
    return dict(np.load(os.path.join(root, "constants.npz")))


def stats(train: Dict[int, np.ndarray]):
    """mean, std (67,); inc (67,) = RMS of the normalized one-day increment; clim (366, 67, H, W) = daily
    climatology of the training years with 31-day smoothing (as physical_guide_flowmatching run_kai_tendency.py)."""
    allx = np.concatenate([train[y] for y in sorted(train)], 0).astype(np.float64)
    mean, std = allx.mean((0, 2, 3)), allx.std((0, 2, 3))
    inc = np.sqrt(np.mean(np.concatenate(
        [np.mean(np.diff(zscore(train[y], mean, std), axis=0) ** 2, (2, 3)) for y in train], 0), 0))
    inc = np.where(inc > 0, inc, 1.0)
    clim = np.zeros((366,) + allx.shape[1:], dtype=np.float64)
    cnt = np.zeros(366)
    for y in train:
        clim[:len(train[y])] += train[y]
        cnt[:len(train[y])] += 1
    for i in range(366):
        clim[i] = clim[i] / cnt[i] if cnt[i] else clim[i - 1]
    ker = np.ones(31) / 31
    pad = np.concatenate([clim[-15:], clim, clim[:15]], 0)
    clim = np.stack([np.tensordot(ker, pad[i:i + 31], 1) for i in range(366)]).astype(np.float32)
    return mean, std, inc, clim


def zscore(x, mean, std):
    return ((x - mean[None, :, None, None]) / (std[None, :, None, None] + EPS)).astype(np.float32)
