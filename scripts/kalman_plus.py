"""The Kalman graph + : the possible worlds of the 1.5 deg, 32-year tendency core study joined by the Kalman graph.

The worlds are the models that physical_guide_flowmatching trained on 1980-2011 in runs/kaiplus_1p5_daily_32y
(docs/kai_tendency_plusplus_1p5_daily_32y.md there): KAI (7.57 M parameters), the rollout fine-tuned KAI (kai_ro),
the two multi-scale tendency cores with physical terms, memory and MZ loss (core_plus_u64, seed 0 and 1, 2.88 M
each), and the climatological world (clim). They stay frozen; what is fitted here is only the Kalman graph between
them, on the validation year (2016), and everything is scored on the test year (2017, 119 ICs, leads 1-10) with
the study's numbers: nRMSE over 65 channels, ACC, activity, and the split of the error into information and
amplitude cost (gtc/scores.py).

    python scripts/kalman_plus.py --pgcfm ../physical_guide_flowmatching --out runs/kalman_plus_32y --device cuda

Two ways of joining the worlds, one V of resolution levels for both (gtc/vnet.py; at 1.5 deg, 121 rows with the
poles: wavenumbers above 40, 21-40, 11-20 and up to 10 with --vnet 3):

  blend  (--blends)  the worlds run on their own (free worlds); the error covariance of the worlds on the fit year,
                     per lead, level and channel, gives the BLUE weights of the predicted world (gtc/blend.py). The
                     study's own blend fitted one weight per lead and channel by least squares; here a world's
                     weight also depends on the scale, and the climatological world can be one of them.
  cover  (--covers)  the worlds exchange messages every day (gtc/kalman.py): world k goes on from
                     x^k = w^k + g_k (y - w^k), y the BLUE of that day; the filter carries the worlds' error
                     covariance through the forecast. Trained like the frozen-core covers of the 4-year runs
                     (scripts/train.py --init-cores --freeze-cores): the forecast error of the predicted world and of
                     the worlds over rollouts of 2-5 days, whose gradient passes through the frozen worlds to the
                     gains, and the likelihood of the worlds' errors for the noise model. The training years are
                     2012-2015: after the worlds' own years, before the fit and test years. (Fitting the gains to
                     the error of one day only is no choice: with the BLUE as the predicted world, the error of
                     every world after the analysis is smallest at g = 1, all worlds go on from y, the study's loop.)

Outputs in --out: score.json (every world alone, persistence, climatology, the blends, every cover's predicted
world and its possible worlds, the format of scripts/blend_worlds.py, so scripts/compare_scores.py splits the gains),
weights.npz (the blends' weights, the covers' schedules S, C, P^f), cover_<name>.pt (the fitted filters),
cover_log.json (the training logs), score_raw.npz (the error of every forecast) and the printed table.
"""

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gtc.blend import blue_weights  # noqa: E402
from gtc.kalman import NoiseKalman, innovation_nll  # noqa: E402
from gtc.scores import forecast_scores_torch, score_line, summarize  # noqa: E402
from gtc.vnet import WorldLevels  # noqa: E402

WORLDS = ["kai", "kai_ro", "core_plus_u64", "core_plus_u64_s1"]
BLENDS = ["kai+core_plus_u64+core_plus_u64_s1",  # the study's blend of KAI with the two cores
          "kai_ro+core_plus_u64+core_plus_u64_s1",  # its ++ blend
          "kai+kai_ro+core_plus_u64+core_plus_u64_s1",
          "kai+kai_ro+core_plus_u64+core_plus_u64_s1+clim"]
COVERS = ["kai_ro+core_plus_u64+core_plus_u64_s1",  # the ++ loop's worlds, coupled by the Kalman graph
          "kai+kai_ro+core_plus_u64+core_plus_u64_s1"]


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pgcfm", default="../physical_guide_flowmatching", help="the physical_guide_flowmatching checkout")
    p.add_argument("--run", default="runs/kaiplus_1p5_daily_32y", help="its folder of the trained worlds (relative "
                   "to --pgcfm): <world>.pt and stats.npz")
    p.add_argument("--data", default=None, help="its data folder (kai6h, kaiday, era5_data); default: the one the "
                   "worlds were trained on")
    p.add_argument("--out", required=True)
    p.add_argument("--worlds", nargs="+", default=WORLDS, help="checkpoint tags in --run (KAI arms without a core, "
                   "tendency cores core*), or name=path/to/core.pt for a world of this repository (scripts/train.py "
                   "on the same data, scripts/run_tc_plus.sh); clim is always there")
    p.add_argument("--gtc-data", default=None, help="this repository's data folder of those worlds "
                   "(scripts/link_pgcfm_data.py: the study's daily files and constants.npz)")
    p.add_argument("--ref", default="kai", help="the study's checkpoint in --run whose options give the data and "
                   "the training years when no world of the study is used")
    p.add_argument("--blends", nargs="*", default=BLENDS, help="worlds joined by + (clim: the climatological world)")
    p.add_argument("--covers", nargs="*", default=COVERS, help="worlds joined by +, coupled every day")
    p.add_argument("--fit-year", type=int, default=2016)
    p.add_argument("--test-year", type=int, default=2017)
    p.add_argument("--leads", type=int, default=10)
    p.add_argument("--ic-stride", type=int, default=3)
    p.add_argument("--vnet", type=int, default=3, help="node reductions of the V (121 rows: T40, T20, T10)")
    p.add_argument("--ridge", type=float, default=0.05, help="of the BLUE, relative to the worlds' mean variance")
    p.add_argument("--cover-years", type=int, nargs="+", default=[2012, 2013, 2014, 2015],
                   help="the covers' training years: after the worlds' (1980-2011), before the fit and test years "
                        "(those not in the data are left out; none: the fit year)")
    p.add_argument("--cover-iters", type=int, default=600)
    p.add_argument("--cover-batch", type=int, default=1)
    p.add_argument("--cover-lr", type=float, default=0.03)
    p.add_argument("--curriculum", type=int, nargs="+", default=[2, 3, 4, 5], help="cover: rollout days, in turn")
    p.add_argument("--world-loss", type=float, default=0.5, help="cover: weight of the worlds' own rollout errors")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--batch", type=int, default=4, help="ICs per forward pass")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=8)
    return p


def load_pgcfm(path):
    """physical_guide_flowmatching's scripts/run_kai_tendency.py as a module (it puts pgcfm on the path)."""
    spec = importlib.util.spec_from_file_location("pgcfm_run_kai_tendency",
                                                  os.path.join(path, "scripts", "run_kai_tendency.py"))
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    return R


class World:
    """A possible world: one frozen model of the study, on z-scored 67-channel states (B, 67, H, W).

    ``free``: its own forecast of ``L`` days, as the study scores it (run_kai_tendency.py ``score``).
    ``start`` / ``step``: one day at a time from the states the cover gives it; a memory core keeps its memory along
    the states it is given (pgcfm.kai_tend.CoreBase, stateful), as in the study's coupled loops."""

    def __init__(self, name, R, a, stats, lat, dev, gtc_path=None, gtc_data=None):
        mean, std, inc, clim = stats
        self.name, self.dev, self.L = name, dev, a.leads
        self.kind = ("gtc" if gtc_path else "clim" if name == "clim" else "core" if name.startswith("core")
                     else "kai")
        self.mem = 0
        if self.kind == "gtc":  # a world of this repository (scripts/train.py), on its own normalization
            from gtc import experiment as GE
            s = np.load(os.path.join(os.path.dirname(gtc_path), "stats.npz"))
            self.core = GE.load(gtc_path, gtc_data, s["mean"], s["std"], s["inc"], device=dev)
            self.core.requires_grad_(False)
            self.params = sum(p.numel() for p in self.core.parameters())
            # the study's z-score -> this core's: x_o = a x_s + b (the identity when trained with --stats-from)
            sd_s, sd_o = std + R.EPS, s["std"] + R.EPS
            self.za = torch.as_tensor(sd_s / sd_o, dtype=torch.float32, device=dev).view(-1, 1, 1)
            self.zb = torch.as_tensor((mean - s["mean"]) / sd_o, dtype=torch.float32, device=dev).view(-1, 1, 1)
            self.dyn, self.tisr = torch.tensor(R.DYN, device=dev), R.TISR
            return
        if self.kind == "clim":
            sd, mn = (std + R.EPS)[:, None, None], mean[:, None, None]
            self.clim = torch.from_numpy(((clim - mn) / sd).astype(np.float32))
            return
        if self.kind == "kai":
            ck = torch.load(os.path.join(a.out, f"{name}.pt"), map_location="cpu", weights_only=False)
            arm = name.split("_")[0]
            if R.needs_core(arm):
                raise ValueError(f"{name}: a KAI with the core inside is not a world here (arm {arm})")
            self.m = R.build(a, arm, inc, None)
            miss = self.m.load_state_dict(ck["state"], strict=False)
            assert set(miss.missing_keys) <= {"dyn"} and not miss.unexpected_keys, miss
            self.m.eval()
            self.params = ck.get("params")
            return
        self.core = R.build_core(a, mean, std, inc, lat, tag=name)
        self.mem = getattr(self.core, "mem", 0)
        self.hist = getattr(self.core, "hist", False)
        self.dyn = torch.tensor(R.DYN, device=dev)
        self.base = R.CoreBase(self.core, stateful=True)
        self.rollout = R.core_rollout
        self.params = sum(p.numel() for p in self.core.parameters())

    def clim_days(self, doy, k):
        """The climatology of day doy + k (B,), z-scored, on the device."""
        d = torch.clamp(doy.cpu() + k, max=len(self.clim) - 1)
        return self.clim[d].to(self.dev)

    def free(self, x0, doy, tis, hist):
        """(B, L, 67, H, W); hist (B, M, 67, H, W) the days before the IC, oldest first."""
        L = self.L
        if self.kind == "clim":
            return torch.stack([self.clim_days(doy, k) for k in range(1, L + 1)], 1)
        if self.kind == "kai":
            return self.m.rollout(x0, doy, L, tis, prev=hist[:, -1])
        if self.kind == "gtc":
            d, a, b = self.dyn, self.za, self.zb
            t = tis * a[self.tisr] + b[self.tisr]
            y = self.core.rollout((x0 * a + b).index_select(1, d), doy, L, t)
            return x0[:, None].repeat(1, L, 1, 1, 1).index_copy(2, d, (y - b[d]) / a[d])
        prev = hist[:, -self.mem:].index_select(2, self.dyn) if self.mem else hist[:, -1].index_select(1, self.dyn)
        y = self.rollout(self.core, x0[:, self.dyn], doy, L, tis, prev=prev if (self.mem or self.hist) else None)
        return x0[:, None].repeat(1, L, 1, 1, 1).index_copy(2, self.dyn, y)

    def start(self, x0, doy, hist):
        if self.kind == "core" and self.mem:
            self.base.start(hist[:, -self.mem:], doy, x0)

    def step(self, x, doy, tis_next, prev):
        """The next day from x (day doy); tis_next (B, H, W): the forcing of the next day; prev: the state before x."""
        if self.kind == "clim":
            return self.clim_days(doy, 1)
        if self.kind == "kai":
            return self.m(x, doy, tis_next, prev=prev)
        if self.kind == "gtc":
            d, a, b = self.dyn, self.za, self.zb
            # a day of 4 substeps through a frozen world of ours keeps only its state and is recomputed in the
            # backward pass (with the layers' checkpoints inside: the graph core at 1.5 deg, docs/tc_plus_1p5_32y.md)
            from gtc.model import day_step
            y = day_step(self.core, True, (x * a + b).index_select(1, d), doy, tis_next * a[self.tisr] + b[self.tisr])
            return x.index_copy(1, d, (y - b[d]) / a[d])
        return self.base(x, doy, tis_next, prev=prev)


class Year:
    """A year of daily fields on disk, normalized on access; the batches of ICs of a forecast."""

    def __init__(self, R, a, year, stats, L, stride, mem):
        mean, std = stats[0], stats[1]
        self.x = R.load_years(a, [year])[year]
        self.z = R.ZYear(self.x, mean, std)
        self.L, self.M = L, max(1, mem)
        self.ics = np.arange(0, len(self.x) - L, stride)
        self.tisr = R.TISR

    def sample(self, rng, days, dev):
        """One IC at a random day with ``days`` days of truth after it: (x0, doy, hist, truth, tis), batch of 1."""
        j = np.array([int(rng.integers(0, len(self.x) - days))])
        x0 = torch.from_numpy(self.z[j])
        hist = torch.from_numpy(np.stack([self.z[np.maximum(j - k, 0)] for k in range(self.M, 0, -1)], 1))
        truth = torch.from_numpy(self.z[j[0] + 1:j[0] + 1 + days])[None]
        return x0.to(dev), torch.as_tensor(j, device=dev), hist.to(dev), truth.to(dev), truth[:, :, self.tisr].to(dev)

    @staticmethod
    def stack(samples):
        return tuple(torch.cat(t) for t in zip(*samples))

    def batches(self, n, dev):
        for i in range(0, len(self.ics), n):
            j = self.ics[i:i + n]
            x0 = torch.from_numpy(self.z[j]).to(dev)
            hist = torch.from_numpy(np.stack([self.z[np.maximum(j - k, 0)] for k in range(self.M, 0, -1)], 1)).to(dev)
            truth = torch.from_numpy(self.z[(j[:, None] + np.arange(1, self.L + 1)[None]).ravel()]).to(dev)
            truth = truth.view(len(j), self.L, *truth.shape[1:])
            yield i, torch.as_tensor(j, device=dev), x0, hist, truth, truth[:, :, self.tisr]


def main(argv=None):
    a = parser().parse_args(argv)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    pg = os.path.abspath(a.pgcfm)
    # name=path: a world of this repository (scripts/train.py core.pt); a bare name: a checkpoint of the study.
    # Paths of this repository are taken before moving to the study's checkout
    gtc_paths = {w.split("=", 1)[0]: os.path.abspath(w.split("=", 1)[1]) for w in a.worlds if "=" in w}
    world_names = list(dict.fromkeys(w.split("=", 1)[0] for w in a.worlds))
    gtc_data = os.path.abspath(a.gtc_data) if a.gtc_data else None
    os.chdir(pg)  # the checkpoints keep the study's paths relative to its checkout
    R = load_pgcfm(pg)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    names = R.contract.CHANNEL_NAMES
    scored = [c for c in range(R.contract.N_CHANNELS) if c not in (R.OROG, R.TISR)]
    assert not gtc_paths or gtc_data, "--gtc-data: the data folder of this repository's worlds (constants.npz)"
    members = {m for spec in a.blends + a.covers for m in spec.split("+")}
    missing = members - set(world_names) - {"clim"}
    assert not missing, f"blended or coupled but not in --worlds: {sorted(missing)}"

    # the study's options for its own scripts: data and training years from a checkpoint of its run (--ref)
    ref = next((w for w in world_names if w not in gtc_paths), a.ref)
    ck_args = torch.load(os.path.join(a.run, f"{ref}.pt"), map_location="cpu", weights_only=False)["args"]
    data = a.data
    paths = (["--data", f"{data}/kai6h", "--cache", f"{data}/kaiday", "--era5", f"{data}/era5_data"] if data else
             ["--data", ck_args["data"], "--cache", ck_args["cache"], "--era5", ck_args["era5"]])
    kai_args = next((torch.load(os.path.join(a.run, f"{w}.pt"), map_location="cpu", weights_only=False)["args"]
                     for w in world_names if not w.startswith("core") and w not in gtc_paths), ck_args)
    ra = R.parser().parse_args(paths + [
        "--out", a.run, "--train-years", *map(str, ck_args["train_years"]), "--val-year", str(a.fit_year),
        "--test-year", str(a.test_year), "--depths", *map(str, kai_args["depths"]), "--dims",
        *map(str, kai_args["dims"]), "--device", a.device, "--threads", str(a.threads)])
    ra.leads = a.leads
    stats = R.stats(ra)
    mean, std, inc, clim = stats
    te_raw = R.load_years(ra, [a.test_year])[a.test_year]
    lat = R.lat_of(os.path.join(ra.data, f"{a.test_year}.nc"), te_raw.shape[-2], ra.era5)
    latr = torch.as_tensor(np.deg2rad(lat), dtype=torch.float32)
    levels = WorldLevels(torch.sin(latr), torch.cos(latr), a.vnet).to(dev)
    J, C, L = a.vnet + 1, R.contract.N_CHANNELS, a.leads
    w = np.cos(np.deg2rad(lat))
    wt = torch.as_tensor(w / w.mean(), dtype=torch.float32, device=dev)[:, None]
    sd2 = (std + R.EPS) ** 2  # z-scored scores -> physical units
    inc_t = torch.as_tensor(inc, dtype=torch.float32, device=dev).view(-1, 1, 1)  # the filter's units
    print(f"[kalman+] {a.run}: training years {ck_args['train_years'][0]}-{ck_args['train_years'][-1]}, fit "
          f"{a.fit_year}, test {a.test_year}, grid {len(lat)} x {te_raw.shape[-1]}, V levels T{levels.T}, "
          f"device {dev}", flush=True)

    worlds = {}
    for n in world_names + ["clim"]:
        t0 = time.time()
        worlds[n] = World(n, R, ra, stats, lat, dev, gtc_paths.get(n), gtc_data)
        print(f"  world {n}: {worlds[n].kind}"
              + (f", {worlds[n].params:,} parameters" if getattr(worlds[n], "params", None) else "")
              + (f", memory {worlds[n].mem} days" if worlds[n].mem else "") + f" ({time.time() - t0:.0f} s)",
              flush=True)
    mem = max(wd.mem for wd in worlds.values())
    years = {k: Year(R, ra, y, stats, L, a.ic_stride, mem) for k, y in (("fit", a.fit_year), ("test", a.test_year))}
    n_test = len(years["test"].ics)
    clim_w = worlds["clim"]

    per = {}  # arm -> four lists of per-forecast arrays (mse, acc, activity, terms), z-scored units

    def add(arm, pred, truth, cl):
        for q, v in enumerate(forecast_scores_torch(pred, truth, cl, wt)):
            per.setdefault(arm, ([], [], [], []))[q].append(v)

    def summary(arm):
        mse, acc, act, terms = (np.concatenate(v) for v in per[arm])
        return summarize(mse * sd2, acc, act, terms * sd2[:, None], std, scored)

    def clim_of(doy):
        return torch.stack([clim_w.clim_days(doy, k) for k in range(1, L + 1)], 1)

    # ---------------------------------------------------------------- the free worlds and their blends
    res, weights, S_blend = {}, {}, {}
    free_names = world_names + (["clim"] if "clim" in members else [])
    Kf = len(free_names)
    if a.blends:  # the error covariance of the free worlds on the fit year
        t0 = time.time()
        Pfree = torch.zeros(L, J, C, Kf, Kf, dtype=torch.float64, device=dev)
        with torch.no_grad():
            for i, doy, x0, hist, truth, tis in years["fit"].batches(a.batch, dev):
                F = torch.stack([worlds[n].free(x0, doy, tis, hist) for n in free_names])  # (K, B, L, 67, H, W)
                for d in range(L):
                    b = levels.bands((F[:, :, d] - truth[:, d]) / inc_t)  # (K, B, J, 67, H, W)
                    Pfree[d] += torch.einsum("kbjchw,qbjchw->jckq", b * wt, b).double()
                del F
        Pfree /= len(years["fit"].ics) * len(lat) * te_raw.shape[-1]
        print(f"[kalman+] free worlds on {a.fit_year}: {len(years['fit'].ics)} ICs, {time.time() - t0:.0f} s",
              flush=True)
        np.savez(os.path.join(out, "free_error_cov.npz"), P=Pfree.cpu().numpy(), worlds=np.array(free_names),
                 T=np.array(levels.T))
        for spec in a.blends:
            idx = [free_names.index(m) for m in spec.split("+")]
            S_blend[spec] = blue_weights(Pfree[..., idx, :][..., idx].cpu(), a.ridge).float().to(dev)  # (L, J, 67, K)
            weights[f"blend:{spec}"] = S_blend[spec].cpu().numpy()
    t0 = time.time()  # every free world alone and the blends on the test year
    with torch.no_grad():
        for i, doy, x0, hist, truth, tis in years["test"].batches(a.batch, dev):
            cl = clim_of(doy)
            add("persistence", x0[:, None].expand(-1, L, -1, -1, -1), truth, cl)
            add("climatology", cl, truth, cl)
            F = torch.stack([worlds[n].free(x0, doy, tis, hist) for n in free_names])
            for k, n in enumerate(free_names):
                if n != "clim":
                    add(n, F[k], truth, cl)
            for spec, S in S_blend.items():
                idx = [free_names.index(m) for m in spec.split("+")]
                y = torch.stack([torch.einsum("jck,kbjchw->bchw", S[d], levels.bands(F[idx, :, d]))
                                 for d in range(L)], 1)
                add(f"blend:{spec}", y, truth, cl)
            del F
    print(f"[kalman+] free worlds and blends on {a.test_year}: {n_test} ICs, {time.time() - t0:.0f} s", flush=True)

    # ---------------------------------------------------------------- the covers: the worlds coupled every day
    def cover_rollout(ws, filt, x0, doy, hist, tis, days, grad=False):
        """The predicted world (B, days, 67, H, W), the possible worlds (B, days, K, 67, H, W) and P^f of the
        filter (days, J x 67, K, K): gtc/model.py CoverTendencyCore.rollout with frozen worlds of the study."""
        K = len(ws)
        with torch.set_grad_enabled(grad):
            Pf, S, Cw, _, _ = filt.schedule(days)
            S, Cw = S.view(days, J, C, K), Cw.view(days, J, C, K, K)
            for wd in ws:
                wd.start(x0, doy, hist)
            xs, prevs, ys, wk = [x0] * K, [hist[:, -1]] * K, [], []
            for d in range(days):
                w_ = torch.stack([wd.step(x, doy + d, tis[:, d], p) for wd, x, p in zip(ws, xs, prevs)])
                b = levels.bands(w_)  # (K, B, J, 67, H, W)
                ys.append(torch.einsum("jck,kbjchw->bchw", S[d], b))
                wk.append(w_)
                x = torch.einsum("jckl,lbjchw->kbchw", Cw[d], b)
                prevs, xs = xs, list(x.unbind(0))
            return torch.stack(ys, 1), torch.stack(wk).permute(2, 0, 1, 3, 4, 5), Pf

    cover_years = [y for y in a.cover_years if os.path.exists(os.path.join(ra.cache, f"{y}.npy"))
                   or os.path.exists(os.path.join(ra.data, f"{y}.nc"))]
    if a.covers and not cover_years:
        print(f"[kalman+] none of the cover years {a.cover_years} in the data: the covers train on {a.fit_year}")
        cover_years = [a.fit_year]
    cyears = {y: Year(R, ra, y, stats, max(a.curriculum), 1, mem) for y in cover_years} if a.covers else {}
    sc = torch.tensor(scored, device=dev)
    inc_s = inc_t[sc]

    def mse(y, t):  # area-weighted, in units of the daily increment, the 65 scored channels
        return ((((y - t).index_select(-3, sc) / inc_s) ** 2) * wt).mean()

    log, rng = {}, np.random.default_rng(0)
    for spec in a.covers:
        ws = [worlds[m] for m in spec.split("+")]
        K = len(ws)
        def ckpt_nets(wd):
            if wd.kind == "gtc":
                from gtc.model import nets
                return nets(wd.core)
            return [wd.m] if wd.kind == "kai" else [wd.core] if wd.kind == "core" else []

        for wd in ws:  # the gradient passes through the frozen worlds; their activations are recomputed per block
            for net in ckpt_nets(wd):
                net.grad_ckpt = True
        torch.manual_seed(0)
        filt = NoiseKalman(K, J * C, ridge=a.ridge).to(dev)
        opt = torch.optim.Adam(filt.parameters(), lr=a.cover_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.cover_iters)
        log[spec], run, t0 = [], np.zeros(3), time.time()
        print(f"[kalman+] cover {spec}: {a.cover_iters} iterations on {cover_years}, rollouts of {a.curriculum} days",
              flush=True)
        for it in range(1, a.cover_iters + 1):
            days = a.curriculum[min(len(a.curriculum) - 1, (it - 1) * len(a.curriculum) // a.cover_iters)]
            ys_ = rng.choice(cover_years, a.cover_batch)
            x0, doy, hist, truth, tis = Year.stack([cyears[y].sample(rng, days, dev) for y in ys_])
            y, w_, Pf = cover_rollout(ws, filt, x0, doy, hist, tis, days, grad=True)
            e, ew = mse(y, truth), mse(w_, truth[:, :, None])
            err = levels.bands((w_ - truth[:, :, None]).index_select(-3, sc) / inc_s).flatten(3, 4)
            nll = innovation_nll(Pf.view(days, J, C, K, K)[:, :, sc].flatten(1, 2), err, wt)
            loss = e + a.world_loss * ew + nll
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(filt.parameters(), 1.0)
            opt.step()
            sched.step()
            run += [float(e.detach()), float(ew.detach()), float(nll.detach())]
            if it % a.log_every == 0 or it == a.cover_iters:
                g = torch.sigmoid(filt.gain).detach().view(J, C, K)[:, sc].mean((0, 1))
                rec = dict(it=it, days=days, sec=round(time.time() - t0, 1), loss_pred=run[0] / a.log_every,
                           loss_worlds=run[1] / a.log_every, nll=run[2] / a.log_every, gain=g.tolist())
                run[:] = 0
                log[spec].append(rec)
                print(json.dumps(rec), flush=True)
        for wd in ws:
            for net in ckpt_nets(wd):
                net.grad_ckpt = False
        t0 = time.time()
        with torch.no_grad():
            for i, doy, x0, hist, truth, tis in years["test"].batches(a.batch, dev):
                y, w_, _ = cover_rollout(ws, filt, x0, doy, hist, tis, L)
                cl = clim_of(doy)
                add(f"cover:{spec}", y, truth, cl)
                for k, wd in enumerate(ws):
                    add(f"cover:{spec}/{wd.name}", w_[:, :, k], truth, cl)
            Pf, S, Cw, v, _ = filt.schedule(L)
        print(f"[kalman+] cover {spec} on {a.test_year}: {time.time() - t0:.0f} s", flush=True)
        weights[f"cover:{spec}:S"] = S.view(L, J, C, K).cpu().numpy()
        weights[f"cover:{spec}:C"] = Cw.view(L, J, C, K, K).cpu().numpy()
        weights[f"cover:{spec}:Pf"] = Pf.view(L, J, C, K, K).cpu().numpy()
        torch.save(dict(state=filt.state_dict(), worlds=spec.split("+"), vnet=a.vnet, T=levels.T, ridge=a.ridge,
                        log=log[spec], years=cover_years), os.path.join(out, f"cover_{spec.replace('+', '__')}.pt"))

    res = {k: summary(k) for k in per}
    for k in res:
        if k.startswith("blend:"):
            res[k]["members"] = k[6:].split("+")
    ls = [q for q in (0, 2, 4, 6, 9) if q < L]
    print(f"test {a.test_year}, {n_test} ICs; blends and covers fitted on {a.fit_year}; days "
          + "/".join(str(q + 1) for q in ls))
    for k, e in res.items():
        print(score_line(k, e, names, ls))
    for k, S in weights.items():
        if k.startswith("blend:") or k.endswith(":S"):
            mem_ = k.split(":")[1].split("+")
            m = S[:, :, scored].mean(2)  # (L, J, K)
            print(f"--- {k}: mean weight of each world by level (wavenumbers above T{levels.T[0]} first), days "
                  + "/".join(str(q + 1) for q in ls))
            for j in range(J):
                print(f"  level {j}: " + "  ".join(f"{n} " + "/".join(f"{m[q, j, i]:.2f}" for q in ls)
                                                  for i, n in enumerate(mem_)))
    with open(os.path.join(out, "score.json"), "w") as f:
        json.dump(dict(test_year=a.test_year, fit_year=a.fit_year, ics=n_test, leads=L, channels=list(names),
                       run=a.run, levels=levels.T, arms=res), f)
    np.savez(os.path.join(out, "weights.npz"), **{k.replace("+", "__").replace(":", "--"): v
                                                  for k, v in weights.items()})
    with open(os.path.join(out, "cover_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    np.savez(os.path.join(out, "stats.npz"), mean=mean, std=std, inc=inc)
    # the squared error of every forecast (N, L, 67), physical units: paired comparisons over the same ICs, also
    # with the study's own arms (its score_raw.npz has the same layout)
    np.savez_compressed(os.path.join(out, "score_raw.npz"),
                        **{f"{k}__mse": np.concatenate(per[k][0]) * sd2 for k in per})
    print("wrote", os.path.join(out, "score.json"))


if __name__ == "__main__":
    main()
