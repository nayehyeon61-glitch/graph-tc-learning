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


def make_cover(K=2):
    from gtc.model import CoverTendencyCore
    T = terms()
    T.fit_scale(smooth_state(4, seed=1))
    lat = torch.tensor(np.deg2rad(LAT), dtype=torch.float32).view(H, 1).expand(H, W)
    static = torch.stack([torch.zeros(H, W), torch.zeros(H, W), torch.sin(lat), torch.cos(lat)])
    return CoverTendencyCore(GraphCoreConfig(width=8, layers=2, emb=8, topk=6, cores=K), T, torch.full((66,), 0.3),
                             static)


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
        S, _ = cover.cover()
        y, w = cover.rollout(x, doy, 2, tis, worlds=True)
        assert w.shape == (2, 2, 2, 66, H, W) and not torch.allclose(w[:, :, 0], w[:, :, 1])
        assert torch.allclose(y, torch.einsum("ck,bdkchw->bdchw", S, w), atol=1e-5)
        assert torch.allclose(y[:, :, 62], tis)
        # loop: both cores start day 2 from the mean of the two day-1 worlds
        mean1 = w[:, 0].mean(1)
        assert torch.allclose(w[:, 1, 0], cover.cores[0].step(mean1, doy + 1, tis[:, 1]), atol=1e-5)
        # blend: with C = identity each core is its own rollout
        cover.coupling.copy_(torch.eye(2).log().clamp_min(-50.0).expand(66, 2, 2))
        _, w = cover.rollout(x, doy, 2, tis, worlds=True)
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
        y, w = cover.rollout(x, doy, 2, worlds=True)
        loss = ((y[:, :1] - target) ** 2).mean() + ((y[:, 1:] - target) ** 2).mean() \
            + 0.5 * ((w - target[:, :, None]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0]
    for p in (cover.readout, cover.coupling, cover.cores[0].net.graph.emb, cover.cores[1].net.graph.emb):
        assert p.grad is not None and p.grad.abs().sum() > 0
