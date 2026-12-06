"""Train the graph tendency core on ERA5 5.625 deg daily means (4 training years), or in the + version on the 1.5 deg
daily means of physical_guide_flowmatching (32 training years, on a GPU: scripts/run_tc_plus.sh).

The recipe of the tendency core it replaces (physical_guide_flowmatching scripts/run_kai_tendency.py --arm core):
one Heun step a day, rollout curriculum 1 -> 4 days over the iterations, latitude-weighted MSE of the 65 scored
channels in units of the daily increment std, AdamW (lr 4e-4, weight decay 1e-3), cosine schedule, clip 1.0.

    python scripts/train.py --data data/era5_5p625 --out runs/gtc --iters 3000
    python scripts/train.py --out runs/gtc_prior --graph prior        # control: only the physics prior edges
    python scripts/train.py --out runs/gtc_nog --no-gterms            # control: term nodes without input
    python scripts/train.py --out runs/gtc_cover --cores 2            # two cores (possible worlds) and their cover
    python scripts/train.py --out runs/gtc_kalman --cores 2 --kalman  # the cover from the Kalman graph of the noise
    python scripts/train.py --out runs/gtc_vnet --cores 2 --kalman --vnet 3 --noise 0.05  # the V of the worlds

``--cores K`` (gtc.model.CoverTendencyCore): the K cores, their feature matrices and graphs, the readout S and the
graph between the cores C are trained together. The loss is the rollout error of the predicted world plus
``--world-loss`` times the mean rollout error of the K possible worlds, so that every core stays a forecast of
its own. ``--kalman`` (gtc/kalman.py): S and C come from the error covariance of the worlds that a Kalman filter
carries through the forecast; its noise model is fitted by the likelihood of the worlds' errors (added to the loss,
no gradient to the cores). The few parameters of the cover move with their own learning rate ``--cover-lr``.
``--vnet L`` (gtc/vnet.py): the worlds are split into L + 1 levels of resolution, each with its own cover (and its
own filter, fitted to the worlds' errors at that resolution); ``--noise`` mixes a random low-resolution world into
what the cores go on from, at the bottom of the V, while training.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gtc import experiment as E  # noqa: E402
from gtc.kalman import innovation_nll  # noqa: E402
from gtc.model import GraphCoreConfig, nets  # noqa: E402


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/era5_5p625")
    p.add_argument("--out", default="runs/gtc")
    p.add_argument("--train-years", type=int, nargs="+", default=[2012, 2013, 2014, 2015])
    p.add_argument("--val-year", type=int, default=2016)
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--curriculum", type=int, nargs="+", default=[1, 2, 3, 4], help="rollout days, in turn")
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--emb", type=int, default=32)
    p.add_argument("--topk", type=int, default=12)
    p.add_argument("--graph", default="learned", choices=["learned", "prior"])
    p.add_argument("--kernel", type=int, default=5)
    p.add_argument("--no-gterms", action="store_true")
    p.add_argument("--net", default="graph", choices=["graph", "conv"],
                   help="the network of a core: the graph net, or conv = the tendency core's residual CNN")
    p.add_argument("--kinds", default="", help="--cores: the network of every core, comma separated (conv,graph)")
    p.add_argument("--conv-width", type=int, default=48, help="--net conv: hidden channels")
    p.add_argument("--conv-blocks", type=int, default=4, help="--net conv: residual blocks")
    p.add_argument("--init-cores", nargs="+", default=[],
                   help="--cores: start every core from a trained one, in order: core.pt of a single core, or "
                        "core.pt:k for core k of a cover")
    p.add_argument("--freeze-cores", action="store_true",
                   help="--cores: train the cover only (the cores keep the weights of --init-cores)")
    p.add_argument("--cores", type=int, default=1, help="K > 1: K cores (possible worlds) joined by a learned cover")
    p.add_argument("--world-loss", type=float, default=0.5, help="--cores: weight of the cores' own rollout errors")
    p.add_argument("--kalman", action="store_true", help="--cores: readout and coupling from the noise Kalman graph")
    p.add_argument("--cover-lr", type=float, default=1e-2, help="--cores: learning rate of the cover's parameters")
    p.add_argument("--vnet", type=int, default=0, help="--cores: node reductions of the V of the worlds (0: the grid)")
    p.add_argument("--topology", default="complete", choices=["complete", "ring", "smallworld", "star"],
                   help="--kalman: the network between the cores, who assimilates whose world (gtc/corenet.py)")
    p.add_argument("--shortcuts", type=float, default=0.0, help="--topology smallworld: shortcut probability")
    p.add_argument("--noise", type=float, default=0.0,
                   help="--kalman: variance of the low-resolution noise mixed into the worlds at the bottom of the V, "
                        "relative to the worlds' error variance there")
    p.add_argument("--substeps", type=int, default=1,
                   help="Heun steps a day (1.5 deg: 4, the distance per solver step of one step a day at 5.625 deg)")
    p.add_argument("--stats-from", default=None,
                   help="a stats.npz of the same data and training years (the + version: physical_guide_flowmatching's "
                        "32-year run), instead of computing them")
    p.add_argument("--ckpt", action="store_true",
                   help="gradient checkpointing per layer (less memory); with --ckpt-day both (the graph core at "
                        "1.5 deg: a day of 4 substeps keeps 40 GB a sample at width 4 without it)")
    p.add_argument("--ckpt-day", action="store_true",
                   help="gradient checkpointing per core and day instead of per layer (far less memory, the same "
                        "compute; needed for 8 cores on 15 GB)")
    p.add_argument("--compile", action="store_true", help="torch.compile every processor layer (CPU: about 1.6x faster)")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-ics", type=int, default=32, help="initial conditions of the validation year")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="go on from <out>/last.pt")
    return p


def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    mean, std, inc, _ = E.load_stats(a.data, a.out, a.train_years, a.stats_from)
    tr = E.normalized_years(a.data, a.train_years, mean, std)
    va = E.normalized_years(a.data, [a.val_year], mean, std)[a.val_year]
    dyn = torch.tensor(E.DYN)
    cfg = GraphCoreConfig(width=a.width, layers=a.layers, emb=a.emb, topk=a.topk, graph=a.graph, kernel=a.kernel,
                          gterms=not a.no_gterms, cores=a.cores, kalman=a.kalman, vnet=a.vnet, noise=a.noise,
                          topology=a.topology, shortcuts=a.shortcuts, net=a.net, kinds=a.kinds,
                          conv_width=a.conv_width, conv_blocks=a.conv_blocks, substeps=a.substeps)
    # the states the scale of the physical terms is fitted on: 16 a year, at most 128 (32 years of 1.5 deg)
    pick = [(y, d) for y in tr for d in rng.choice(len(tr[y]), max(1, min(16, 128 // len(tr))), replace=False)]
    states = torch.stack([tr[y][d, dyn] for y, d in pick])
    core = E.build_core(cfg, a.data, mean, std, inc, scale_states=states)
    core.terms.to(dev)
    if a.init_cores:  # possible worlds trained on their own, joined here
        assert a.cores > 1 and len(a.init_cores) == a.cores, "--init-cores: one trained core per core of the cover"
        for k, spec in enumerate(a.init_cores):
            path, _, idx = spec.partition(":")
            st = torch.load(path, map_location="cpu", weights_only=False)["state"]
            if idx:  # core idx of a cover
                st = {q[len(f"cores.{idx}."):]: v for q, v in st.items() if q.startswith(f"cores.{idx}.")}
            assert not any(q.startswith("cores.") for q in st), f"{path} is a cover: give {path}:k"
            core.cores[k].load_state_dict(st)
    if a.freeze_cores:
        core.cores.requires_grad_(False)
    core.to(dev)
    core.day_ckpt = a.ckpt_day
    for net in nets(core):
        net.grad_ckpt = a.ckpt  # with --ckpt-day too: each layer again within the recomputed day
        if a.compile:
            for m in net.layers:
                m.compile()  # in place: the state dict keeps its keys
    n_par = sum(p.numel() for p in core.parameters())
    cover = [p for n, p in core.named_parameters() if not n.startswith(("cores.", "net."))]  # S, C or the filter
    rest = [p for n, p in core.named_parameters() if n.startswith(("cores.", "net.")) and p.requires_grad]
    opt = torch.optim.AdamW(([dict(params=rest)] if rest else [])
                            + ([dict(params=cover, lr=a.cover_lr, weight_decay=0.0)] if cover else []),
                            lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
    s_dyn = torch.as_tensor(inc[E.DYN], dtype=torch.float32).view(1, 1, -1, 1, 1).to(dev)
    scd = torch.tensor(E.SCORED_DYN, device=dev)
    wl = E.lat_weight(a.data).view(1, 1, 1, -1, 1).to(dev)
    years = sorted(tr)

    def batch(K, src=None, days=None):
        if src is None:
            ys = rng.choice(years, a.batch)
            ds = [int(rng.integers(0, len(tr[y]) - K)) for y in ys]
            seqs = [tr[y][d:d + K + 1] for y, d in zip(ys, ds)]
        else:
            ds, seqs = days, [src[d:d + K + 1] for d in days]
        s = torch.stack(seqs).to(dev)  # (B, K + 1, 67, H, W)
        return s[:, 0, dyn], s[:, 1:, dyn], s[:, 1:, E.TISR], torch.tensor(ds, device=dev)

    def mse(y, tg):  # y (B, K, 66, H, W) or, the possible worlds, (B, K, cores, 66, H, W)
        if y.dim() == 6:
            tg = tg[:, :, None]
        err = (y - tg).index_select(-3, scd) / s_dyn[:, :, scd]
        return ((err ** 2) * wl).mean()

    def loss_of(K, x, tg, tis, doy, parts=False):
        """The training loss; ``parts``: (error of the predicted world, mean error of the possible worlds)."""
        if a.cores == 1:
            e = mse(core.rollout(x, doy, K, tis), tg)
            return (e, e) if parts else e
        y, w, Pf = core.rollout(x, doy, K, tis, worlds=True)
        e, ew = mse(y, tg), mse(w, tg)
        if parts:
            return e, ew
        loss = e + a.world_loss * ew
        if Pf is not None:  # the noise model learns the size and the correlation of the worlds' errors, per level
            err = (w - tg[:, :, None]).index_select(-3, scd) / s_dyn[:, :, scd]
            err = core.levels.bands(err).flatten(3, 4)  # (B, K days, cores, levels x 65, H, W)
            loss = loss + innovation_nll(Pf.unflatten(1, (a.vnet + 1, -1))[:, :, scd].flatten(1, 2), err, wl[0, 0, 0])
        return loss

    def validate():
        core.eval()
        out = {}
        with torch.no_grad():
            for K in (1, max(a.curriculum)):
                days = np.arange(0, len(va) - K, max(1, (len(va) - K) // a.val_ics))[:a.val_ics]
                tot, tw = 0.0, 0.0
                for i in range(0, len(days), a.batch):
                    x, tg, tis, doy = batch(K, va, days[i:i + a.batch])
                    e, ew = loss_of(K, x, tg, tis, doy, parts=True)
                    tot, tw = tot + float(e) * len(x), tw + float(ew) * len(x)
                out[f"val_K{K}"] = tot / len(days)  # the predicted world
                if a.cores > 1:
                    out[f"val_worlds_K{K}"] = tw / len(days)
        core.train()
        return out

    it0, log, t0 = 0, [], time.time()
    last = os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        core.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        it0, log, t0 = ck["it"], ck["log"], time.time() - ck["sec"]
    print(json.dumps(dict(params=n_par, cfg=__import__("dataclasses").asdict(cfg), resumed_at=it0)),
          flush=True)
    run = 0.0
    for it in range(it0 + 1, a.iters + 1):
        K = a.curriculum[min(len(a.curriculum) - 1, (it - 1) * len(a.curriculum) // a.iters)]
        loss = loss_of(K, *batch(K))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        sched.step()
        run += float(loss.detach())
        if it % a.log_every == 0 or it == a.iters:
            rec = dict(it=it, K=K, loss=run / a.log_every, sec=round(time.time() - t0, 1),
                       beta=[round(float(n.graph.beta.detach()), 3) for n in nets(core) if hasattr(n, "graph")])
            if it % a.val_every == 0 or it == a.iters:
                rec.update(validate())
            run = 0.0
            log.append(rec)
            print(json.dumps(rec), flush=True)
            E.save(last, core, vars(a), dict(opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state,
                                             it=it, log=log, sec=time.time() - t0))
    E.save(os.path.join(a.out, "core.pt"), core, vars(a), dict(log=log, params=n_par, train_seconds=time.time() - t0))
    with open(os.path.join(a.out, "train_log.json"), "w") as f:
        json.dump(log, f)


if __name__ == "__main__":
    main(parser().parse_args())
