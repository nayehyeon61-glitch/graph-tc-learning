import numpy as np
import torch

from gtc import contract
from gtc.graph import INDEX, N_NODES, N_STATE, CoreGraph, prior_edges
from gtc.model import CoreGraphConv, GraphCoreConfig, GraphTendencyCore
from gtc.operator import N_TERMS, PARTS, PhysicalTerms
from gtc.physics import grid as pgrid

H, W = 32, 64
LAT = np.linspace(-87.1875, 87.1875, H)
LON = np.arange(W) * 5.625


def smooth_state(B=2, seed=0):
    """Normalized dynamic state: a few large-scale waves per channel."""
    g = torch.Generator().manual_seed(seed)
    lat = torch.tensor(np.deg2rad(LAT)).view(1, 1, H, 1)
    lon = torch.tensor(np.deg2rad(LON)).view(1, 1, 1, W)
    a = torch.randn(B, 66, 1, 1, generator=g, dtype=torch.float64) * 0.5
    b = torch.randn(B, 66, 1, 1, generator=g, dtype=torch.float64) * 0.5
    return (a * torch.cos(2 * lon) * torch.cos(lat) + b * torch.sin(3 * lat) * torch.sin(lon)).float()


def terms():
    orog = np.zeros((H, W), np.float32)
    return PhysicalTerms(contract.REFERENCE_MEAN, contract.REFERENCE_STD, orog, LAT, LON)


def test_conv_fused_equals_edge_messages_and_has_edge_gradients():
    torch.manual_seed(0)
    gr = CoreGraph(dim=8, topk=5)
    conv = CoreGraphConv(4)
    h = torch.randn(N_NODES, 2, 3, 4)
    ei, ew = gr()
    a = conv(h, ei, ew, fused=True)
    b = conv(h, ei, ew, fused=False)
    assert torch.allclose(a, b, atol=1e-5)
    a.square().sum().backward()
    assert gr.emb.grad is not None and gr.emb.grad.abs().sum() > 0


def test_graph_rows_and_prior_mode():
    gr = CoreGraph(dim=8, topk=6)
    A = gr.dense()
    assert torch.allclose(A.sum(1), torch.ones(N_NODES), atol=1e-5)
    assert int((A > 0).sum(1).max()) <= 6
    P = CoreGraph(dim=8, topk=0, mode="prior").dense()
    allowed = gr.prior + torch.eye(N_NODES)
    assert ((P > 0) & (allowed == 0)).sum() == 0
    names = {(s, t) for s, t in prior_edges()}
    assert ("u_frc500", "u500") in names and ("z500", "u_frc500") in names
    assert INDEX["u_adv50"] == N_STATE  # term nodes follow the 66 state nodes


def test_terms_sum_to_operator_tendency():
    T = terms()
    x = smooth_state()
    g, m = T.raw(x)
    assert g.shape == (2, N_TERMS, H, W) and torch.isfinite(g).all()
    full = torch.zeros(2, contract.N_CHANNELS, H, W, dtype=torch.float64)
    full[:, contract.DYNAMIC_CHANNELS] = x.double()
    full = full * T.std + T.mean
    full[:, contract.CHANNEL_INDEX["orog"]] = 0.0
    R = pgrid.strong_residuals(pgrid.fields_from_state(full), T.grid)
    L = contract.N_LEVELS
    for k, eq in enumerate(("u", "v", "T", "q")):
        tot = g[:, (2 * k) * L:(2 * k + 1) * L] + g[:, (2 * k + 1) * L:(2 * k + 2) * L]
        assert torch.allclose(tot, -R[eq], rtol=1e-6, atol=1e-12 * float(R[eq].abs().max())), eq
    T.fit_scale(x)
    gn = T(x)
    assert gn.abs().max() <= T.clamp and PARTS[0] == "u_adv"


def make_core(**kw):
    T = terms()
    T.fit_scale(smooth_state(4, seed=1))
    lat = torch.tensor(np.deg2rad(LAT), dtype=torch.float32).view(H, 1).expand(H, W)
    static = torch.stack([torch.zeros(H, W), torch.zeros(H, W), torch.sin(lat), torch.cos(lat)])
    return GraphTendencyCore(GraphCoreConfig(width=8, layers=2, emb=8, topk=6, **kw), T,
                             torch.full((66,), 0.3), static)


def test_zero_head_is_persistence_and_rollout_shape():
    core = make_core()
    x = smooth_state()
    tis = torch.randn(2, 3, H, W)
    y = core.rollout(x, torch.tensor([10, 200]), 3, tis)
    assert y.shape == (2, 3, 66, H, W)
    keep = [i for i in range(66) if i != 62]
    assert torch.allclose(y[:, -1, keep], x[:, keep])
    assert torch.allclose(y[:, :, 62], tis)


def test_training_reduces_loss():
    torch.manual_seed(0)
    core = make_core()
    x = smooth_state(2)
    target = x + 0.05 * torch.roll(x, 1, -1)  # a learnable one-day change
    opt = torch.optim.Adam(core.parameters(), 3e-3)
    doy = torch.tensor([5, 6])
    losses = []
    for _ in range(30):
        y = core.rollout(x, doy, 1)[:, 0]
        loss = ((y - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.7 * losses[0]


def make_cover(K=2, **kw):
    from gtc.model import CoverTendencyCore
    T = terms()
    T.fit_scale(smooth_state(4, seed=1))
    lat = torch.tensor(np.deg2rad(LAT), dtype=torch.float32).view(H, 1).expand(H, W)
    static = torch.stack([torch.zeros(H, W), torch.zeros(H, W), torch.sin(lat), torch.cos(lat)])
    return CoverTendencyCore(GraphCoreConfig(width=8, layers=2, emb=8, topk=6, cores=K, **kw), T,
                             torch.full((66,), 0.3), static)


def test_cover_worlds_readout_and_core_graph():
    """The predicted world is the S-weighted sum of the possible worlds; C = identity keeps every core on its own
    trajectory (blend), uniform C makes all cores go on from the mean world (loop)."""
    torch.manual_seed(0)
    cover = make_cover(2)
    for core in cover.cores:  # non-zero heads, so the two worlds differ
        torch.nn.init.normal_(core.net.head.weight, std=0.5)
    x, doy, tis = smooth_state(), torch.tensor([10, 200]), torch.randn(2, 2, H, W)
    with torch.no_grad():
        cover.readout[:, 0] = 1.0
        S = cover.cover(2)[0]
        y, w, _ = cover.rollout(x, doy, 2, tis, worlds=True)
        assert w.shape == (2, 2, 2, 66, H, W) and not torch.allclose(w[:, :, 0], w[:, :, 1])
        assert torch.allclose(y, torch.einsum("dck,bdkchw->bdchw", S, w), atol=1e-5)
        assert torch.allclose(y[:, :, 62], tis)
        # loop: both cores start day 2 from the mean of the two day-1 worlds
        mean1 = w[:, 0].mean(1)
        assert torch.allclose(w[:, 1, 0], cover.cores[0].step(mean1, doy + 1, tis[:, 1]), atol=1e-5)
        # blend: with C = identity each core is its own rollout
        cover.coupling.copy_(torch.eye(2).log().clamp_min(-50.0).expand(66, 2, 2))
        _, w, _ = cover.rollout(x, doy, 2, tis, worlds=True)
        for k in range(2):
            assert torch.allclose(w[:, :, k], cover.cores[k].rollout(x, doy, 2, tis), atol=1e-5)


def test_cover_trains_all_parts_together():
    torch.manual_seed(0)
    cover = make_cover(2)
    x = smooth_state(2)
    target = (x + 0.05 * torch.roll(x, 1, -1))[:, None]
    opt = torch.optim.Adam(cover.parameters(), 3e-3)
    doy, losses = torch.tensor([5, 6]), []
    for _ in range(20):
        y, w, _ = cover.rollout(x, doy, 2, worlds=True)
        loss = ((y[:, :1] - target) ** 2).mean() + ((y[:, 1:] - target) ** 2).mean() \
            + 0.5 * ((w - target[:, :, None]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0]
    for p in (cover.readout, cover.coupling, cover.cores[0].net.graph.emb, cover.cores[1].net.graph.emb):
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_conv_core_starts_as_persistence_and_learns():
    """The tendency core's residual CNN as a core: zero head = persistence, and a few steps lower the error."""
    from gtc.model import ConvTendencyNet
    torch.manual_seed(0)
    T = terms()
    T.fit_scale(smooth_state(4, seed=1))
    lat = torch.tensor(np.deg2rad(LAT), dtype=torch.float32).view(H, 1).expand(H, W)
    static = torch.stack([torch.zeros(H, W), torch.zeros(H, W), torch.sin(lat), torch.cos(lat)])
    core = GraphTendencyCore(GraphCoreConfig(net="conv", conv_width=16, conv_blocks=2), T, torch.full((66,), 0.3), static)
    assert isinstance(core.net, ConvTendencyNet) and not hasattr(core.net, "graph")
    x, doy = smooth_state(2), torch.tensor([5, 6])
    with torch.no_grad():
        y = core.rollout(x, doy, 2)
    assert y.shape == (2, 2, 66, H, W) and torch.allclose(y[:, -1], x)
    target = (x + 0.05 * torch.roll(x, 1, -1))[:, None]
    opt = torch.optim.Adam(core.parameters(), 3e-3)
    losses = []
    for _ in range(15):
        loss = ((core.rollout(x, doy, 1) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.7 * losses[0]


def test_cover_of_two_kinds_of_worlds():
    """A cover may join a conv core and a graph core (cfg.kinds): two kinds of possible worlds under one Kalman
    graph; the state dict keeps both and loads back."""
    from gtc.model import ConvTendencyNet, GraphTendencyNet, core_kinds
    torch.manual_seed(0)
    kw = dict(kinds="conv,graph", conv_width=16, conv_blocks=2, kalman=True, vnet=1)
    cover = make_cover(2, **kw)
    assert core_kinds(cover.cfg) == ["conv", "graph"]
    assert isinstance(cover.cores[0].net, ConvTendencyNet) and isinstance(cover.cores[1].net, GraphTendencyNet)
    for core in cover.cores:
        torch.nn.init.normal_(core.net.head.weight, std=0.3)
    x, doy = smooth_state(2), torch.tensor([5, 6])
    y, w, Pf = cover.rollout(x, doy, 2, worlds=True)
    assert y.shape == (2, 2, 66, H, W) and w.shape == (2, 2, 2, 66, H, W) and Pf.shape[-2:] == (2, 2)
    assert not torch.allclose(w[:, :, 0], w[:, :, 1])
    ((y - x[:, None]) ** 2).mean().backward()
    assert all(c.net.head.weight.grad.abs().sum() > 0 for c in cover.cores)
    twin = make_cover(2, **kw)
    twin.load_state_dict(cover.state_dict())
    with torch.no_grad():
        assert torch.allclose(twin.rollout(x, doy, 2, noise=False), cover.rollout(x, doy, 2, noise=False), atol=1e-6)
    # "conv:nog": that core alone runs without the physical terms; it is the same world as a single core trained so
    nog = make_cover(2, kinds="conv,conv:nog", conv_width=16, conv_blocks=2, kalman=True)
    assert nog.cores[0].cfg.gterms and not nog.cores[1].cfg.gterms and nog.cfg.gterms
    torch.nn.init.normal_(nog.cores[1].net.head.weight, std=0.3)
    single = GraphTendencyCore(GraphCoreConfig(net="conv", gterms=False, conv_width=16, conv_blocks=2), terms(),
                               torch.ones(66) * 0.3, torch.zeros(4, H, W))
    single.load_state_dict(nog.cores[1].state_dict())
    with torch.no_grad():
        assert torch.allclose(single.step(x, doy, None), nog.cores[1].step(x, doy, None), atol=1e-6)


def test_score_terms_add_up_to_the_squared_error():
    """bias^2 + information + amplitude cost = MSE for every forecast; a forecast with the best amplitude (a = r)
    pays no amplitude cost, a stronger one pays s_o^2 (a - r)^2."""
    from gtc.scores import forecast_scores
    rng = np.random.default_rng(0)
    w = np.cos(np.deg2rad(LAT))[:, None]
    w = w / w.mean()
    clim = rng.normal(size=(1, 1, H, W))
    ta = rng.normal(size=(3, 4, H, W))
    noise = rng.normal(size=(3, 4, H, W))
    mse, acc, act, t = forecast_scores(clim + 0.7 * ta + 0.6 * noise + 0.2, clim + ta, clim, w)
    assert np.allclose(t.sum(-1), mse) and (t >= -1e-12).all()
    pa = 0.7 * ta + 0.6 * noise  # scale every forecast's pattern to the amplitude its correlation supports
    pm, tm = (pa * w).mean((-2, -1), keepdims=True), (ta * w).mean((-2, -1), keepdims=True)
    r = ((pa - pm) * (ta - tm) * w).mean((-2, -1)) / np.sqrt(((pa - pm) ** 2 * w).mean((-2, -1))
                                                              * ((ta - tm) ** 2 * w).mean((-2, -1)))
    scaled = clim + tm + (pa - pm) * (r / act)[..., None, None]
    mse2, _, act2, t2 = forecast_scores(scaled, clim + ta, clim, w)
    assert np.allclose(act2, r) and np.allclose(t2[..., 2], 0, atol=1e-10) and np.allclose(t2[..., 1], t[..., 1])
    assert (mse2 < mse).all()
    # the nRMSE gain of the scaled forecast over the first one is all amplitude, and the terms add up to it
    from gtc.scores import gain_by_term
    std = np.array([1.0, 2.0, 0.5, 3.0])
    rm = lambda m: np.sqrt(m.mean(0))[None]  # noqa: E731  one lead, four "channels"
    tot, part = gain_by_term(rm(mse2), t2.mean(0)[None], rm(mse), t.mean(0)[None], std)
    assert np.allclose(part.sum(-1), tot) and np.allclose(part[:, 1], 0, atol=1e-9) and (part[:, 2] > 0).all()


def test_day_checkpointing_gives_the_same_gradients():
    """--ckpt-day recomputes every core's day in the backward pass, and --ckpt with it (the graph core at 1.5 deg)
    every layer within that day again: the same loss and gradients as without either."""
    torch.manual_seed(0)
    cover = make_cover(2, kalman=True, vnet=1, noise=0.1)
    for core in cover.cores:
        torch.nn.init.normal_(core.net.head.weight, std=0.3)
    x, doy = smooth_state(2), torch.tensor([5, 6])
    grads = []
    for ckpt, layer in ((False, False), (True, False), (True, True)):
        cover.day_ckpt = ckpt
        for core in cover.cores:
            core.net.grad_ckpt = layer
        cover.zero_grad()
        torch.manual_seed(1)  # the same mixed noise
        y, w, _ = cover.rollout(x, doy, 3, worlds=True)
        ((y - x[:, None]) ** 2).mean().add(((w - x[:, None, None]) ** 2).mean()).backward()
        grads.append([p.grad.clone() for p in cover.parameters() if p.grad is not None])
    assert len(grads[0]) == len(grads[1]) == len(grads[2]) > 0
    for g0, g1, g2 in zip(*grads):
        assert torch.allclose(g0, g1, rtol=1e-4, atol=1e-6) and torch.allclose(g0, g2, rtol=1e-4, atol=1e-6)


def test_kalman_schedule_is_a_blue():
    from gtc.kalman import NoiseKalman
    f = NoiseKalman(3, 5)
    Pf, S, C, v, _ = f.schedule(4)
    assert Pf.shape == (4, 5, 3, 3) and torch.linalg.eigvalsh(Pf).min() > 0
    assert torch.allclose(S, torch.full_like(S, 1 / 3), atol=1e-5)  # cores with the same noise: the mean world
    assert torch.allclose(C.sum(-1), torch.ones(4, 5, 3), atol=1e-5)
    assert (v[1:] > v[:-1]).all()  # the error of the predicted world grows with the lead
    with torch.no_grad():  # core 0 with less noise of its own gets the larger weight, and the BLUE beats every core
        f.noise.copy_(torch.diag(torch.tensor([0.0, 1.0, 2.0])))  # log Q: independent noise, variances 1, e, e^2
        f.gain.fill_(-20.0)  # blend: the cores keep their own worlds, the analysis leaves P as it is
    Pf, S, C, v, _ = f.schedule(3)
    assert (S[..., 0] > S[..., 1]).all() and (S[..., 1] > S[..., 2]).all() and (S >= 0).all()
    assert (v <= torch.diagonal(Pf, dim1=-2, dim2=-1).min(-1).values + 1e-6).all()
    assert torch.allclose(C, torch.eye(3).expand_as(C), atol=1e-6)
    # nearly the same errors: the exact BLUE would say 0.75 / 0.25, the ridge keeps it near the mean world
    near = torch.tensor([[1.00, 0.99], [0.99, 1.02]])
    s = NoiseKalman(2, 1).weights(near)
    assert 0.5 < float(s[0]) < 0.6 and abs(float(s.sum()) - 1) < 1e-6


def test_kalman_noise_model_does_not_pick_a_side():
    """Two worlds with the same errors keep the same weight while the noise model is fitted (Adam), because the
    cores enter it symmetrically."""
    from gtc.kalman import NoiseKalman
    torch.manual_seed(0)
    E = torch.tensor([0.5, 1.2, 2.0]).view(3, 1, 1, 1) * torch.ones(3, 4, 2, 2) + 1e-3 * torch.eye(2)
    f = NoiseKalman(2, 4)
    opt = torch.optim.Adam(f.parameters(), 1e-2)
    for _ in range(30):
        Pf, S, _, _, _ = f.schedule(3)
        assert torch.allclose(S, torch.full_like(S, 0.5), atol=1e-4)
        chol = torch.linalg.cholesky(Pf)
        nll = (2 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
               + torch.diagonal(torch.cholesky_solve(E, chol), dim1=-2, dim2=-1).sum(-1)).mean()
        opt.zero_grad()
        nll.backward()
        opt.step()
    assert float((Pf.detach() - E).abs().mean()) < float((NoiseKalman(2, 4).schedule(3)[0] - E).abs().mean())


def test_innovation_nll_is_smallest_at_the_error_covariance():
    from gtc.kalman import innovation_nll
    torch.manual_seed(0)
    true = torch.tensor([[1.0, 0.8], [0.8, 1.5]])
    err = (torch.randn(4, 1, 1, 64, 64, 2) @ torch.linalg.cholesky(true).T).permute(0, 1, 5, 2, 3, 4)  # (B,D,K,C,H,W)
    w = torch.ones(64, 1)
    E = torch.einsum("bdkchw,bdlchw->dckl", err, err) / (4 * 64 * 64)
    at = innovation_nll(E, err, w)
    for other in (2.0 * E, 0.5 * E, E * torch.tensor([[1.0, 0.5], [0.5, 1.0]])):
        assert at < innovation_nll(other, err, w)
    assert torch.allclose(E[0, 0], true, atol=0.1)


def test_kalman_cover_who_learns_from_what():
    """The forecast error trains the cores and the gains; the likelihood of the errors trains the noise model."""
    from gtc.kalman import innovation_nll
    torch.manual_seed(0)
    cover = make_cover(2, kalman=True)
    for core in cover.cores:
        torch.nn.init.normal_(core.net.head.weight, std=0.5)
    x, doy = smooth_state(2), torch.tensor([5, 6])
    target = (x + 0.05 * torch.roll(x, 1, -1))[:, None]
    y, w, Pf = cover.rollout(x, doy, 2, worlds=True)
    S = cover.cover(2)[0]
    assert torch.allclose(y, torch.einsum("dck,bdkchw->bdchw", S, w), atol=1e-5) and Pf.shape == (2, 66, 2, 2)
    ((y - target) ** 2).mean().backward(retain_graph=True)
    f = cover.filter
    assert f.gain.grad.abs().sum() > 0 and cover.cores[0].net.graph.emb.grad.abs().sum() > 0
    assert f.noise.grad is None and f.growth.grad is None and f.p0.grad is None
    emb_grad = cover.cores[0].net.graph.emb.grad.clone()
    innovation_nll(Pf, (w - target[:, :, None]) / 0.3, torch.ones(H, 1)).backward()
    assert f.noise.grad.abs().sum() > 0 and f.growth.grad.abs().sum() > 0 and f.p0.grad.abs().sum() > 0
    assert torch.equal(cover.cores[0].net.graph.emb.grad, emb_grad)  # no gradient from the likelihood to the cores


def world_levels(levels):
    from gtc.vnet import WorldLevels
    lat = torch.tensor(np.deg2rad(LAT))
    return WorldLevels(torch.sin(lat), torch.cos(lat), levels)


def test_v_levels_add_up_to_the_world_and_are_orthogonal():
    torch.manual_seed(0)
    lv = world_levels(3)
    assert lv.T == [10, 5, 2]
    x = smooth_state(2)[:, :3] + 0.3 * torch.randn(2, 3, H, W)
    b = lv.bands(x)
    assert b.shape == (2, 4, 3, H, W) and torch.allclose(b.sum(1), x, atol=1e-5)
    assert torch.equal(world_levels(0).bands(x)[:, 0], x)  # no reduction: the grid is the only level
    for j in range(3):  # a reduced world stays as it is when reduced again, also to a finer level
        lo = lv.lowpass(x, j)
        assert torch.allclose(lv.lowpass(lo, j), lo, atol=1e-5) and torch.allclose(lv.lowpass(lo, 0), lo, atol=1e-5)
    # the levels are orthogonal under the area weights: their variances add up to the world's
    var = lambda t: (t ** 2 * lv.area).mean((-2, -1))  # noqa: E731
    assert torch.allclose(var(b).sum(1), var(x), rtol=1e-4)
    assert float((b[:, 0] * b[:, 3] * lv.area).mean().abs()) < 1e-6
    c = torch.full((1, 1, H, W), 2.5)  # a constant world is all in the bottom level
    assert torch.allclose(lv.bands(c)[:, :3], torch.zeros(1, 3, 1, H, W), atol=1e-5)
    lat, lon = torch.tensor(np.deg2rad(LAT)).view(H, 1).float(), torch.tensor(np.deg2rad(LON)).view(1, W).float()
    wave = torch.cos(lat) ** 2 * torch.cos(2 * lon) + torch.sin(lat) * torch.cos(lat) * torch.sin(lon)
    assert float(var(lv.bands(wave[None])[:3]).sum()) < 1e-6 * float(var(wave))  # harmonics of wavenumber 2: bottom


def test_v_cover_with_equal_levels_is_the_cover_on_the_grid():
    torch.manual_seed(0)
    flat, v = make_cover(2), make_cover(2, vnet=2)
    for core in flat.cores:
        torch.nn.init.normal_(core.net.head.weight, std=0.5)
    v.cores.load_state_dict(flat.cores.state_dict())
    x, doy = smooth_state(), torch.tensor([10, 200])
    with torch.no_grad():
        flat.readout[:, 0] = 1.0
        v.readout[:, 0] = 1.0
        assert v.readout.shape == (3 * 66, 2)
        y0, w0, _ = flat.rollout(x, doy, 2, worlds=True)
        y1, w1, _ = v.rollout(x, doy, 2, worlds=True)
        assert torch.allclose(y0, y1, atol=1e-4) and torch.allclose(w0, w1, atol=1e-4)
        # the low-resolution world from core 1 alone, the levels above as before
        v.readout[2 * 66:] = torch.tensor([0.0, 50.0])
        y2 = v.rollout(x, doy, 1)[:, 0]
        low = v.levels.bands(w1[:, 0])[:, :, -1]  # (B, K, 66, H, W): each core's world at the bottom of the V
        S = torch.softmax(flat.readout, -1)[0]
        assert torch.allclose(y2 - y1[:, 0], low[:, 1] - S[0] * low[:, 0] - S[1] * low[:, 1], atol=1e-4)
        assert torch.allclose(v.levels.lowpass(y2, 1), low[:, 1], atol=1e-4)  # the predicted world at T5 is core 1's


def test_noise_is_mixed_into_the_low_resolution_world():
    from gtc.kalman import NoiseKalman
    torch.manual_seed(0)
    lv = world_levels(2)
    z = lv.noise((64, 5, H, W))  # a random low-resolution world: unit variance, all of it at the bottom level
    assert abs(float((z ** 2 * lv.area).mean()) - 1) < 0.05
    zb = (lv.bands(z) ** 2 * lv.area).mean((0, 2, 3, 4))
    assert zb[2] > 0.999 * zb.sum()
    white = (lv.bands(world_levels(0).noise((64, 5, H, W))) ** 2 * lv.area).mean((0, 2, 3, 4))
    assert white[0] > 0.8 * white.sum()  # plain noise on the grid is in the detail
    # the filter counts the mixed noise: P^a + r I at the bottom level, from the second day on
    spread = torch.zeros(2, 4)
    spread[-1] = 0.05
    f = NoiseKalman(2, 8, spread=spread.flatten())
    Pf0, _, _, _, r0 = f.schedule(3)
    Pf1, _, _, _, r1 = f.schedule(3, noise=True)
    assert float(r0.abs().sum()) == 0 and torch.allclose(Pf0[0], Pf1[0]) and torch.allclose(Pf0[:, :4], Pf1[:, :4])
    assert (r1[:, 4:] > 0).all() and float(r1[:, :4].abs().sum()) == 0
    assert (torch.diagonal(Pf1[1:, 4:] - Pf0[1:, 4:], dim1=-2, dim2=-1) > 0).all()
    # the cover: no noise in a forecast (eval), noise after the first day in training, none at the first day
    cover = make_cover(2, kalman=True, vnet=2, noise=0.05)
    x, doy = smooth_state(), torch.tensor([10, 200])
    with torch.no_grad():
        cover.eval()
        a, b = cover.rollout(x, doy, 2), cover.rollout(x, doy, 2)
        assert torch.equal(a, b)
        cover.train()
        c, d = cover.rollout(x, doy, 2), cover.rollout(x, doy, 2)
        assert torch.allclose(a[:, 0], c[:, 0], atol=1e-6) and not torch.allclose(c[:, 1], d[:, 1], atol=1e-6)
        assert torch.equal(cover.rollout(x, doy, 2, noise=False), a)


def test_core_network_reads_and_local_blue():
    from gtc.corenet import core_network
    from gtc.kalman import NoiseKalman
    ring = core_network(6, "ring")
    assert ring.sum(1).tolist() == [3] * 6 and bool((ring == ring.T).all()) and bool(ring.diagonal().all())
    assert bool(core_network(6, "complete").all())
    star = core_network(5, "star")
    assert bool(star[0].all()) and bool(star[:, 0].all()) and int(star[1:, 1:].sum()) == 4
    sw = core_network(12, "smallworld", shortcuts=0.2)
    assert bool((sw | core_network(12, "ring") == sw).all()) and int(sw.sum()) > 36 and bool((sw == sw.T).all())
    # every core reading every core is the Kalman graph without a network
    torch.manual_seed(0)
    f0, f1 = NoiseKalman(3, 4), NoiseKalman(3, 4, reads=core_network(3, "complete"))
    with torch.no_grad():
        f0.noise.add_(0.3 * torch.randn(4, 3, 3))
        f0.gain.add_(torch.randn(4, 3))
    f1.load_state_dict(f0.state_dict())
    for a, b in zip(f0.schedule(4), f1.schedule(4)):
        assert torch.allclose(a, b, atol=1e-4)
    # on the ring a core assimilates only the worlds it reads; the predicted world is still read from all
    f = NoiseKalman(6, 2, reads=ring)
    _, S, C, _, _ = f.schedule(3)
    assert float(C[..., ~ring].abs().max()) == 0 and torch.allclose(C.sum(-1), torch.ones(3, 2, 6), atol=1e-5)
    assert torch.allclose(S, torch.full_like(S, 1 / 6), atol=1e-5)


def test_core_network_master_stability():
    """A difference between the worlds is multiplied per day by a (1 - g lam), lam an eigenvalue of the Laplacian
    of the core network: all-read-all holds the worlds together, on a ring the far cores drift apart, shortcuts
    pull them back."""
    from gtc.corenet import core_network, sync_factors
    from gtc.kalman import NoiseKalman
    K, a, g = 8, 1.3, 0.9

    def run(kind, days=30, **kw):
        f = NoiseKalman(K, 1, reads=core_network(K, kind, **kw)).double()  # what the worlds share grows as a^2d
        with torch.no_grad():
            f.growth.fill_(float(np.log(np.expm1(a))))
            f.gain.fill_(float(np.log(g / (1 - g))))
            Pf, _, C, _, _ = f.schedule(days)
        d = torch.diagonal(Pf[:, 0], dim1=-2, dim2=-1)
        gap = d[:, :, None] + d[:, None, :] - 2 * Pf[:, 0]  # (days, K, K): variance of the difference of two worlds
        return gap, sync_factors(C[-1, 0], torch.full((K,), a, dtype=torch.float64))

    gap, fac = run("complete")
    assert torch.allclose(fac, torch.full_like(fac, a * (1 - g)), atol=1e-3)  # lam = 1 for every difference
    assert float(gap[-1].mean() / gap[-10].mean()) < 1.01  # a cover of bounded width
    gap, ring = run("ring")
    assert float(ring[0]) > 1  # the slowest difference grows: lam_2 of the ring is too small for this a and g
    assert abs(float(gap[-1].mean() / gap[-2].mean()) - float(ring[0]) ** 2) < 0.02  # ... at the rate of its factor
    assert float(gap[-1, 0, 4]) > 2 * float(gap[-1, 0, 1])  # opposite cores further apart than neighbours
    _, sw = run("smallworld", shortcuts=0.3)
    assert float(sw[0]) < float(ring[0])  # shortcuts raise the algebraic connectivity


def test_sync_factors_with_unequal_growth():
    """With the same growth the sync factors are the eigenvalues of C diag(a) besides the shared one; with unequal
    growth they are taken on the differences themselves, and the shared error turning into a difference is the leak."""
    from gtc.corenet import core_network, leak, sync_factors
    from gtc.kalman import NoiseKalman
    f = NoiseKalman(4, 1, reads=core_network(4, "ring")).double()
    with torch.no_grad():
        f.growth.fill_(float(np.log(np.expm1(1.3))))
        C = f.schedule(3)[2][-1, 0]
    a = torch.full((4,), 1.3, dtype=torch.float64)
    lam = torch.linalg.eigvals(C * a).abs().sort(descending=True).values
    assert abs(float(lam[0]) - 1.3) < 1e-9 and torch.allclose(sync_factors(C, a), lam[1:])
    assert float(leak(C, a)) < 1e-12
    I, a = torch.eye(2, dtype=torch.float64), torch.tensor([2.0, 0.5], dtype=torch.float64)
    assert abs(float(sync_factors(I, a)[0]) - 1.25) < 1e-9  # not 0.5, the second eigenvalue of diag(a)
    assert abs(float(leak(I, a)) - 0.6) < 1e-9
    # two cores with gains g and readout s: a difference is multiplied by mean(a) (1 - g0 s1 - g1 s0) for any a
    g, s = (0.7, 0.4), (0.3, 0.7)
    C = torch.tensor([[1 - g[0] * s[1], g[0] * s[1]], [g[1] * s[0], 1 - g[1] * s[0]]], dtype=torch.float64)
    a = torch.tensor([1.4, 0.9], dtype=torch.float64)
    assert abs(float(sync_factors(C, a)[0]) - 1.15 * (1 - g[0] * s[1] - g[1] * s[0])) < 1e-9
    e = C @ a  # a shared error of 1 after a day: the leak is half its difference over its mean
    assert abs(float(leak(C, a)) - float((e[0] - e[1]).abs() / e.sum())) < 1e-12


def test_stats_cache_follows_its_data(tmp_path, monkeypatch):
    """The cached statistics are used again only for the same data directory and training years."""
    import os
    from gtc import experiment as E
    calls = []

    def fake_years(data, years):
        calls.append((data, list(years)))
        return {y: None for y in years}

    monkeypatch.setattr(E, "load_years", fake_years)
    monkeypatch.setattr(E, "stats", lambda tr: tuple(np.full(3, float(sum(tr))) for _ in range(4)))
    out, d1, d2 = str(tmp_path / "run"), str(tmp_path / "d1"), str(tmp_path / "d2")
    os.makedirs(out)
    np.savez(os.path.join(out, "stats.npz"), mean=np.zeros(3), std=np.zeros(3), inc=np.zeros(3), clim=np.zeros(3))
    m = E.load_stats(d1, out, [2013, 2012])[0]  # a cache without its source: computed again
    assert len(calls) == 1 and m[0] == 4025
    assert E.load_stats(d1, out, [2012, 2013])[0][0] == 4025 and len(calls) == 1  # the same source: the cache
    assert E.load_stats(d1, out, [2012])[0][0] == 2012 and len(calls) == 2  # other years
    E.load_stats(d2, out, [2012])
    assert len(calls) == 3  # other data


def test_network_measures_on_small_graphs():
    from gtc import netstats as ns
    cyc = np.roll(np.eye(3), 1, 1)  # 0 reads 1 reads 2 reads 0
    assert ns.reciprocity(cyc) == 0 and np.allclose(ns.pagerank(cyc), 1 / 3)
    assert ns.hops(cyc).tolist() == [[0, 1, 2], [2, 0, 1], [1, 2, 0]] and abs(ns.path_stats(cyc)["mean"] - 1.5) < 1e-9
    tri = np.zeros((4, 4))  # a triangle with a pendant node: 1 triangle, 5 connected triples
    for i, j in ((0, 1), (1, 2), (0, 2), (2, 3)):
        tri[i, j] = tri[j, i] = 1
    assert abs(ns.transitivity(tri) - 0.6) < 1e-9 and ns.reciprocity(tri) == 1
    star = np.zeros((5, 5))  # all read node 0: the one source, read most
    star[1:, 0] = 1
    cen = ns.centralities(star + np.eye(5) * 0.0)
    assert cen["read_by"].argmax() == 0 and cen["source"].argmax() == 0 and cen["sink"].argmin() == 0
    two = np.zeros((8, 8))  # two cliques of four joined by one edge
    two[:4, :4] = two[4:, 4:] = 1
    np.fill_diagonal(two, 0)
    two[3, 4] = two[4, 3] = 1
    lab = ns.communities(two)
    assert len(set(lab[:4])) == 1 and len(set(lab[4:])) == 1 and lab[0] != lab[4]
    assert ns.modularity(two, lab) > 0.4 and ns.assortativity(two, lab) > 0.8
    assert abs(ns.modularity(two, [0] * 8)) < 1e-9 and ns.modularity(two, [0, 1] * 4) < 0


def test_blend_takes_at_every_level_the_world_that_is_better_there():
    """Worlds that ran on their own, blended by the Kalman graph's BLUE per V level (gtc/blend.py): a world with a
    small error in the detail and one with a small error at low resolution give a predicted world better than
    both; the weights sum to 1; one world alone is returned as it is."""
    from gtc.blend import blend, blue_weights, error_covariance
    lv = world_levels(1)
    w = torch.cos(torch.deg2rad(torch.tensor(LAT, dtype=torch.float32)))[:, None]
    w = w / w.mean()
    g = torch.Generator().manual_seed(0)
    N, L, C = 12, 2, 3
    truth = torch.randn(N, L, C, H, W, generator=g)
    b1, b2 = (lv.bands(torch.randn(N, L, C, H, W, generator=g)) for _ in range(2))  # (N, L, 2, C, H, W)
    w1 = truth + 0.2 * b1[:, :, 0] + 1.0 * b1[:, :, 1]
    w2 = truth + 1.0 * b2[:, :, 0] + 0.2 * b2[:, :, 1]
    P = error_covariance([w1.numpy(), w2.numpy()], truth.numpy(), lv, w, chunk=5)
    assert P.shape == (L, 2, C, 2, 2)
    S = blue_weights(P.float())
    assert torch.allclose(S.sum(-1), torch.ones(L, 2, C), atol=1e-5)
    assert (S[:, 0, :, 0] > 0.8).all() and (S[:, 1, :, 1] > 0.8).all()
    mse = lambda a: float(((a - truth) ** 2 * w).mean())  # noqa: E731
    assert mse(blend([w1, w2], S, lv)) < 0.5 * min(mse(w1), mse(w2))
    assert torch.allclose(blend([w1], torch.ones(L, 2, C, 1), lv), w1, atol=1e-4)
    assert torch.allclose(blue_weights(torch.zeros(2, 2)), torch.full((2,), 0.5))  # a channel without error


def test_plot_cover_draws_the_graph_the_cover_uses(tmp_path, monkeypatch):
    """scripts/plot_cover.py: before the fit every world reads every world alike; from a checkpoint it draws the S and
    C the cover runs with (rows of C: what a world goes on from, summing to 1)."""
    import dataclasses
    import importlib.util
    import os
    import sys
    spec = importlib.util.spec_from_file_location(
        "plot_cover", os.path.join(os.path.dirname(__file__), "..", "scripts", "plot_cover.py"))
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    torch.manual_seed(0)
    cover = make_cover(3, kinds="conv,conv:nog,conv", conv_width=8, conv_blocks=1, kalman=True, vnet=1)
    with torch.no_grad():
        for prm in cover.filter.parameters():
            prm.add_(0.5 * torch.randn_like(prm))
    ck = dict(cfg=dataclasses.asdict(cover.cfg), state=cover.state_dict())
    (S0, C0, _), (S, C, Pf) = pc.schedules(ck, 4)
    assert np.allclose(S0, 1 / 3) and np.allclose(C0, 0.5 * np.eye(3) + 0.5 / 3, atol=1e-6)
    with torch.no_grad():
        S_run, C_run, Pf_run, _, _ = cover.cover(4)
    assert np.allclose(S, S_run.numpy(), atol=1e-6) and np.allclose(C, C_run.numpy(), atol=1e-6)
    assert np.allclose(Pf, Pf_run.numpy(), atol=1e-6) and np.allclose(C.sum(-1), 1, atol=1e-5)
    m = pc.by_level(C, 2)
    assert m.shape == (4, 2, 3, 3) and np.allclose(m.sum(-1), 1, atol=1e-5)
    assert len(pc.level_names(2)) == 2 and len(pc.level_names(1)) == 1
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return
    path = str(tmp_path / "core.pt")
    torch.save(ck, path)
    monkeypatch.setattr(sys, "argv", ["plot_cover.py", path, "--names", "A", "B", "C", "--days", "1", "4",
                                      "--leads", "4"])
    pc.main()
    assert os.path.getsize(tmp_path / "cover_graph.png") > 10_000
    assert os.path.getsize(tmp_path / "cover_noise.png") > 10_000


def test_v_levels_on_a_grid_with_the_poles():
    """1.5 deg, 121 rows with the poles (the + version's grid): the projections need the cells' area, not cos(lat),
    which is 0 at the poles; the levels still add up and are orthogonal, and a smooth field stays at the bottom."""
    from gtc.vnet import WorldLevels
    lat_d = np.linspace(-90, 90, 121)
    lat = torch.tensor(np.deg2rad(lat_d))
    lv = WorldLevels(torch.sin(lat), torch.cos(lat), 3)
    assert lv.T == [40, 20, 10] and bool((lv.area > 0).all())
    torch.manual_seed(0)
    x = torch.randn(2, 3, 121, 240)
    b = lv.bands(x)
    assert torch.isfinite(b).all() and torch.allclose(b.sum(1), x, atol=1e-4)
    var = lambda t: (t ** 2 * lv.area).mean((-2, -1))  # noqa: E731
    assert torch.allclose(var(b).sum(1), var(x), rtol=1e-3)
    la, lo = torch.tensor(np.deg2rad(lat_d)).view(-1, 1).float(), torch.tensor(np.deg2rad(np.arange(240) * 1.5)).float()
    smooth = torch.cos(la) ** 3 * torch.cos(3 * lo) * (1 + torch.sin(la))  # total wavenumber 4: the bottom level
    assert float(var(lv.bands(smooth[None])[:3]).sum()) < 1e-8 * float(var(smooth[None]))
    # on the 5.625 deg grid (no poles) the cells' area is cos(lat): the V of the earlier runs is unchanged
    c = torch.cos(torch.tensor(np.deg2rad(LAT))).float()
    assert torch.allclose(world_levels(2).area[:, 0], c / c.mean(), atol=1e-6)



def test_scores_on_torch_are_the_scores_on_numpy():
    from gtc.scores import forecast_scores, forecast_scores_torch
    rng = np.random.default_rng(0)
    t, c = (rng.standard_normal((3, 4, 5, H, W)).astype(np.float32) for _ in range(2))
    p = 0.6 * t + 0.4 * rng.standard_normal(t.shape).astype(np.float32)
    w = np.cos(np.deg2rad(LAT)).astype(np.float32)[:, None]
    w = w / w.mean()
    for x, y in zip(forecast_scores(p, t, c, w), forecast_scores_torch(*(torch.from_numpy(v) for v in (p, t, c, w)))):
        assert np.allclose(x, y, rtol=1e-4, atol=1e-6)


def test_substeps_are_heun_steps_of_a_fraction_of_a_day():
    """The + version's ``substeps``: 1 is the one Heun step a day of every earlier run; n > 1 converges to the
    day's ODE solution (the error of Heun falls with the square of the step)."""
    torch.manual_seed(0)
    core = make_core()
    for p in core.net.parameters():
        p.data += 0.02 * torch.randn_like(p)
    x, doy = smooth_state(), torch.tensor([10, 200])
    with torch.no_grad():
        g = core.terms(x, core.gscale.double().view(-1, 1, 1))
        k1 = core.tendency(x, g, core.context(doy, 2))
        k2 = core.tendency(x + k1, g, core.context(doy + 1, 2))
        y = {}
        for n in (1, 8, 16):
            core.cfg.substeps = n
            y[n] = core.step(x, doy, None)
    assert torch.allclose(y[1], x + 0.5 * (k1 + k2), atol=1e-6)
    assert float((y[1] - x).abs().max()) > 1e-3  # the tendency is not zero
    assert float((y[8] - y[16]).abs().max()) < 0.2 * float((y[1] - y[16]).abs().max())


def test_physical_terms_on_a_grid_with_the_poles():
    """A grid with the pole rows (1.5 deg; here 3 deg): the terms are finite, zero on the pole rows, and the scale
    is fitted equatorward of 85 deg; away from the rows next to the poles the terms are those of the grid without
    the poles."""
    lat = np.linspace(-90, 90, 61)
    lon = np.arange(120) * 3.0
    T = PhysicalTerms(contract.REFERENCE_MEAN, contract.REFERENCE_STD, np.zeros((61, 120), np.float32), lat, lon)
    la = torch.tensor(np.deg2rad(lat)).view(1, 1, -1, 1)
    lo = torch.tensor(np.deg2rad(lon)).view(1, 1, 1, -1)
    g0 = torch.Generator().manual_seed(0)
    a = torch.randn(2, 66, 1, 1, generator=g0, dtype=torch.float64) * 0.5
    x = (a * torch.cos(2 * lo) * torch.cos(la) ** 2 + 0.3 * torch.sin(la)).float()
    g, m = T.raw(x)
    assert g.shape == (2, N_TERMS, 61, 120) and torch.isfinite(g).all()
    assert float(g[:, :, [0, -1]].abs().max()) == 0.0 and float(g[:, :, 1:-1].abs().max()) > 0.0
    T.fit_scale(x)
    gn = T(x)
    assert torch.isfinite(gn).all() and gn.abs().max() <= T.clamp
    inner = PhysicalTerms(contract.REFERENCE_MEAN, contract.REFERENCE_STD, np.zeros((59, 120), np.float32),
                          lat[1:-1], lon)
    assert torch.allclose(g[:, :, 2:-2], inner.raw(x[:, :, 1:-1])[0][:, :, 1:-1], rtol=1e-5, atol=1e-12)


def test_years_on_disk_are_the_years_in_memory(tmp_path, monkeypatch):
    """1.5 deg years stay on disk: the statistics from sums over slabs and the year normalized on access are
    those of the year in memory."""
    from gtc import data as D
    rng = np.random.default_rng(0)
    for y, n in ((2015, 37), (2016, 40)):
        x = rng.normal(size=(n, contract.N_CHANNELS, 6, 12)).astype(np.float32)
        x += np.arange(contract.N_CHANNELS, dtype=np.float32)[None, :, None, None] * 10
        np.save(tmp_path / f"{y}.npy", np.cumsum(x, 0) * 0.1 + x)
    mem = D.load_years(str(tmp_path), [2015, 2016])
    monkeypatch.setattr(D, "LAZY_BYTES", 0)
    disk = D.load_years(str(tmp_path), [2015, 2016])
    assert isinstance(disk[2015], np.memmap) and not isinstance(mem[2015], np.memmap)
    a, b = D.stats(mem), D.stats_stream(disk, step=7)
    for u, v in zip(a, b):
        assert np.allclose(u, v, rtol=1e-5, atol=1e-5)
    mean, std = a[0], a[1]
    z, zy = D.zscore(mem[2016], mean, std), D.ZYear(disk[2016], mean, std)
    assert len(zy) == 40
    assert np.allclose(zy[3].numpy(), z[3], atol=1e-5) and np.allclose(zy[5:9].numpy(), z[5:9], atol=1e-5)
    assert np.allclose(zy[4, [1, 5]].numpy(), z[4, [1, 5]], atol=1e-5)
    # the + version's statistics come from the study's stats.npz; a world's cache keeps only the path of the climatology
    from gtc import experiment as E
    np.savez(tmp_path / "study.npz", mean=a[0], std=a[1], inc=a[2], clim=a[3])
    out = str(tmp_path / "run")
    E.load_stats(str(tmp_path), out, [2016, 2015], str(tmp_path / "study.npz"))
    assert "clim" not in np.load(tmp_path / "run" / "stats.npz").files
    again = E.load_stats(str(tmp_path), out, [2015, 2016])  # the cache
    assert all(np.array_equal(u, v) for u, v in zip(again, a))
    assert np.array_equal(E.read_stats(out + "/stats.npz")[3], a[3])
