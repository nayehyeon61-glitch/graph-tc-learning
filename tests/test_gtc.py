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
