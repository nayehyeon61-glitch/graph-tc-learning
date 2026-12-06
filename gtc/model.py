"""The graph tendency core: dx/dt = f(x) where f is a GNN over the core graph (gtc/graph.py), integrated by one Heun
step per day, as the tendency core of physical_guide_flowmatching (pgcfm/dyncore.py DynCore with one step = one
day, docs/kai_tendency.md).

At every grid point the 162 nodes (66 state channels, 96 physical terms G(x)) carry a hidden vector of ``width``
channels. One processor layer is
    1. core-graph message passing (PyTorch Geometric MessagePassing, ``CoreGraphConv``): node i gathers
       sum_j A_ij W h_j over the learned graph A, at every grid point;
    2. spatial mixing on the sphere: a depthwise k x k convolution of every node's field (longitude periodic,
       latitude reflected; weights shared across nodes) followed by a pointwise MLP.
Both are pre-norm residual blocks, modulated per node by the node's embedding (FiLM from the feature matrix E),
so the shared weights act differently on each core. The head reads the state nodes only: their output, times the
daily increment std of the channel, is the tendency. The head starts at zero (persistence).

A core can also carry the tendency core's own network (``ConvTendencyNet``, kind "conv"): the residual CNN of
pgcfm/dyncore.py, which mixes all channels and physical terms densely. A cover (``CoverTendencyCore``) may hold
both kinds (``cfg.kinds``): possible worlds from two kinds of model, whose errors differ.
"""

import math
from dataclasses import dataclass, replace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch_geometric.nn import MessagePassing

from . import contract
from .graph import N_NODES, N_STATE, CoreGraph
from .corenet import core_network
from .kalman import NoiseKalman
from .operator import N_TERMS, PhysicalTerms
from .vnet import WorldLevels

TISR_DYN = contract.DYNAMIC_CHANNELS.index(contract.CHANNEL_INDEX["tisr"])
N_CTX = 6  # orography, land-sea mask, sin / cos latitude, sin / cos day of year


@dataclass
class GraphCoreConfig:
    width: int = 16          # hidden channels per node and grid point
    layers: int = 4          # processor layers
    emb: int = 32            # columns of the learnable feature matrix E
    topk: int = 12           # sources kept per target node
    graph: str = "learned"   # learned | prior (only the physics prior edges)
    kernel: int = 5          # spatial stencil
    gterms: bool = True      # False: the 96 term nodes get zero input (control without the physical terms)
    cores: int = 1           # K > 1: K cores, each a possible world, joined by a learned cover (CoverTendencyCore)
    kalman: bool = False     # cores > 1: the cover comes from the Kalman graph of the noise (gtc/kalman.py)
    vnet: int = 0            # cores > 1: node reductions of the V of the worlds (gtc/vnet.py); 0: one level, the grid
    noise: float = 0.0       # kalman: variance of the noise mixed into the worlds at the bottom of the V, relative to
    #                          the error variance of the worlds there (training only)
    topology: str = "complete"  # kalman: the network between the cores (gtc/corenet.py): complete | ring |
    #                             smallworld | star
    shortcuts: float = 0.0   # topology smallworld: probability of a shortcut between two cores of the ring
    net: str = "graph"       # the network of a core: graph (GraphTendencyNet) | conv (ConvTendencyNet)
    kinds: str = ""          # cores > 1: the network of every core, comma separated ("conv,graph"); empty: all
    #                          ``net``. "conv:nog", "graph:nog": that core without the physical terms
    conv_width: int = 48     # conv: hidden channels of the residual CNN
    conv_blocks: int = 4     # conv: residual blocks
    substeps: int = 1        # Heun steps a day (the + version on 1.5 deg: 4, the same number of grid cells travelled
    #                          per solver step as one step a day at 5.625 deg, as the tendency core +)


def core_kinds(cfg: GraphCoreConfig) -> list:
    """The network kind of every core of the cover."""
    kinds = [k.strip() for k in cfg.kinds.split(",")] if cfg.kinds else [cfg.net] * cfg.cores
    ok = all(k.removesuffix(":nog") in ("graph", "conv") for k in kinds)
    assert len(kinds) == cfg.cores and ok, f"kinds {cfg.kinds!r}"
    return kinds


class CoreGraphConv(MessagePassing):
    """out_i = sum_j A_ij (W h_j) on the core graph, for every grid point at once.

    h is (N, ..., F): node dimension first, any number of point dimensions (batch, lat, lon), features last. With
    a sparse adjacency (torch.sparse, [target, source]) the fused ``message_and_aggregate`` runs one sparse matmul
    over all points; with an edge_index it materializes one message per edge (same numbers, used by the tests)."""

    def __init__(self, width: int):
        super().__init__(aggr="add", node_dim=0)
        self.lin = nn.Linear(width, width, bias=False)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor,
                fused: bool = True) -> torch.Tensor:
        x = self.lin(h)
        n = x.shape[0]
        if fused:
            adj = torch.sparse_coo_tensor(edge_index.flip(0), edge_weight, (n, n))
            return self.propagate(adj, x=x.reshape(n, -1), edge_weight=None).view_as(x)
        return self.propagate(edge_index, x=x, edge_weight=edge_weight, size=(n, n))

    def message(self, x_j: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        return edge_weight.view(-1, *([1] * (x_j.dim() - 1))) * x_j

    def message_and_aggregate(self, adj_t, x: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        return torch.sparse.mm(adj_t, x)  # the weights are the values of adj_t


def sphere_pad(x: torch.Tensor, p: int) -> torch.Tensor:
    """(..., H, W): longitude periodic, latitude reflected."""
    return F.pad(F.pad(x, (p, p, 0, 0), mode="circular"), (0, 0, p, p), mode="reflect")


class Layer(nn.Module):
    def __init__(self, cfg: GraphCoreConfig):
        super().__init__()
        w = cfg.width
        self.n1, self.n2 = nn.LayerNorm(w, elementwise_affine=False), nn.LayerNorm(w, elementwise_affine=False)
        self.film = nn.Linear(cfg.emb, 4 * w)  # per-node scale and shift of both blocks
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.conv = CoreGraphConv(w)
        self.g_out = nn.Linear(w, w)
        self.k = cfg.kernel
        self.dw = nn.Conv2d(w, w, cfg.kernel, groups=w)
        self.mlp = nn.Sequential(nn.Linear(w, 2 * w), nn.SiLU(), nn.Linear(2 * w, w))

    def forward(self, h, emb, edge_index, edge_weight):
        """h (N, B, H, W, F), emb (N, E)."""
        N, B, H, W, Fw = h.shape
        s1, b1, s2, b2 = self.film(emb).view(N, 1, 1, 1, 4 * Fw).chunk(4, -1)
        u = self.n1(h) * (1 + s1) + b1
        h = h + self.g_out(F.silu(self.conv(u, edge_index, edge_weight)))
        u = self.n2(h) * (1 + s2) + b2
        u = u.permute(0, 1, 4, 2, 3).reshape(N * B, Fw, H, W)
        u = self.dw(sphere_pad(u, self.k // 2)).view(N, B, Fw, H, W).permute(0, 1, 3, 4, 2)
        return h + self.mlp(u)


class GraphTendencyNet(nn.Module):
    """f(x, G(x), context) -> normalized one-day tendency of the 66 state channels (before the increment scale)."""

    def __init__(self, cfg: GraphCoreConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.graph = CoreGraph(cfg.emb, cfg.topk, cfg.graph)
        self.val = nn.Linear(1, w)           # the node's own value at the point
        self.ctx = nn.Linear(N_CTX, w)       # what every node sees at the point
        self.node = nn.Linear(cfg.emb, w)    # node identity from the feature matrix
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.layers))
        self.n_out = nn.LayerNorm(w)
        self.head = nn.Linear(w, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.grad_ckpt = False

    def forward(self, x: torch.Tensor, g: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """x (B, 66, H, W), g (B, 96, H, W), ctx (B, 6, H, W) -> (B, 66, H, W)."""
        if not self.cfg.gterms:
            g = torch.zeros_like(g)
        v = torch.cat([x, g], 1).permute(1, 0, 2, 3)[..., None]  # (N, B, H, W, 1)
        emb = self.graph.emb
        h = self.val(v) + self.ctx(ctx.permute(0, 2, 3, 1))[None] + self.node(emb).view(N_NODES, 1, 1, 1, -1)
        edge_index, edge_weight = self.graph()
        for layer in self.layers:
            if self.grad_ckpt and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(layer, h, emb, edge_index, edge_weight, use_reentrant=False)
            else:
                h = layer(h, emb, edge_index, edge_weight)
        out = self.head(self.n_out(h[:N_STATE]))[..., 0]  # (66, B, H, W)
        return out.permute(1, 0, 2, 3)


class ResBlock(nn.Module):
    """The residual block of the tendency core's trunk (ClimODE's ResidualBlock as pgcfm uses it: GroupNorm in
    place of BatchNorm, no dropout, so training and inference agree): two 3 x 3 convolutions on the sphere."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1, self.n1 = nn.Conv2d(c_in, c_out, 3), nn.GroupNorm(1, c_out)
        self.conv2, self.n2 = nn.Conv2d(c_out, c_out, 3), nn.GroupNorm(1, c_out)
        self.short = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.act = nn.LeakyReLU(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.n1(self.conv1(sphere_pad(x, 1))))
        h = self.act(self.n2(self.conv2(sphere_pad(h, 1))))
        return h + self.short(x)


class ConvTendencyNet(nn.Module):
    """f(x, G(x), context) -> normalized one-day tendency, by the tendency core's residual CNN (pgcfm/dyncore.py
    DynCore, docs/kai_tendency.md 8.1): the state, the physical terms and the context are the input channels of
    ``conv_blocks`` residual blocks of ``conv_width`` channels; a zero-initialized 1 x 1 head (persistence).

    Against the graph net: every output reads every input with its own stencil (no graph, no weights shared
    between the variables), so far more parameters for the same compute, and a stronger one-day step."""

    def __init__(self, cfg: GraphCoreConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.conv_width
        self.layers = nn.ModuleList(ResBlock(N_NODES + N_CTX if i == 0 else w, w) for i in range(cfg.conv_blocks))
        self.head = nn.Conv2d(w, N_STATE, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.grad_ckpt = False

    def forward(self, x: torch.Tensor, g: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """x (B, 66, H, W), g (B, 96, H, W), ctx (B, 6, H, W) -> (B, 66, H, W)."""
        if not self.cfg.gterms:
            g = torch.zeros_like(g)
        h = torch.cat([x, g.to(x.dtype), ctx], 1)
        for layer in self.layers:
            if self.grad_ckpt and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        return self.head(h)


def day_step(core, ckpt: bool, x: torch.Tensor, doy: torch.Tensor, tisr_next: Optional[torch.Tensor]) -> torch.Tensor:
    """One day of a core; with ``ckpt`` (and gradients on) only the state of the day is kept for the backward pass
    and the day is computed again there: the memory of a rollout no longer grows with the activations of every
    core and every day, which a cover of many cores needs."""
    if ckpt and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(core.step, x, doy, tisr_next, use_reentrant=False)
    return core.step(x, doy, tisr_next)


class GraphTendencyCore(nn.Module):
    """x_{d+1} = Heun(f, x_d, 1 day); tisr is a forcing taken from the data; G(x) evaluated once per day."""

    def __init__(self, cfg: GraphCoreConfig, terms: PhysicalTerms, inc_dyn: torch.Tensor, static: torch.Tensor,
                 kind: Optional[str] = None):
        super().__init__()
        kind = kind or cfg.net
        if kind.endswith(":nog"):  # this core of a cover runs without the physical terms
            cfg, kind = replace(cfg, gterms=False), kind.removesuffix(":nog")
        self.cfg, self.terms, self.kind = cfg, terms, kind
        self.net = ConvTendencyNet(cfg) if self.kind == "conv" else GraphTendencyNet(cfg)
        keep = torch.ones(contract.N_DYNAMIC)
        keep[TISR_DYN] = 0
        self.register_buffer("scale", (inc_dyn * keep).view(1, -1, 1, 1).float())
        self.register_buffer("static", static.float())  # (4, H, W): orography, lsm, sin / cos latitude
        self.register_buffer("gscale", terms.scale.clone().float().view(1, -1, 1, 1))
        self.day_ckpt = False  # gradient checkpointing per day (train.py --ckpt-day)

    def context(self, doy: torch.Tensor, B: int) -> torch.Tensor:
        H, W = self.static.shape[-2:]
        s = 2 * math.pi * doy.float() / 365.25
        t = torch.stack([torch.sin(s), torch.cos(s)], 1)[:, :, None, None].expand(B, 2, H, W)
        return torch.cat([self.static.expand(B, -1, -1, -1), t], 1)

    def tendency(self, x, g, ctx):
        return self.net(x, g, ctx) * self.scale

    def step(self, x: torch.Tensor, doy: torch.Tensor, tisr_next: Optional[torch.Tensor]) -> torch.Tensor:
        """One day: ``cfg.substeps`` Heun steps of 1 / substeps day, G(x) evaluated at the start of each."""
        n, B, y = self.cfg.substeps, x.shape[0], x
        for i in range(n):
            g = self.terms(y, self.gscale.double().view(-1, 1, 1)) if self.cfg.gterms else y.new_zeros(
                B, N_TERMS, *y.shape[-2:])
            k1 = self.tendency(y, g, self.context(doy + i / n, B)) / n
            k2 = self.tendency(y + k1, g, self.context(doy + (i + 1) / n, B)) / n
            y = y + 0.5 * (k1 + k2)
        if tisr_next is not None:
            y = torch.cat([y[:, :TISR_DYN], tisr_next[:, None], y[:, TISR_DYN + 1:]], 1)
        return y

    def rollout(self, x0: torch.Tensor, doy0: torch.Tensor, steps: int, tisr: Optional[torch.Tensor] = None):
        """(B, steps, 66, H, W); tisr (B, steps, H, W) = the forcing at the end of each day."""
        x, out = x0, []
        for k in range(steps):
            x = day_step(self, self.day_ckpt, x, doy0 + k, None if tisr is None else tisr[:, k])
            out.append(x)
        return torch.stack(out, 1)


class CoverTendencyCore(nn.Module):
    """K graph tendency cores, each one possible world, and the predicted world put together from them.

    Every core is a complete GraphTendencyCore (all 162 nodes, its own feature matrix, graph and transition
    weights) and carries its own state x^k: the world as this core sees it. One day:

        w^k = core_k.step(x^k)                         the K possible worlds of the next day
        y_c = sum_k S[c, k] w^k_c                      the predicted world, channel c  (S: channel x core)
        x^k_c <- sum_l C[c, k, l] w^l_c                what core k goes on from       (C: channel x core x core)

    C is the graph between the cores: with C = identity every core runs its own trajectory and the worlds meet
    only in y (the blend of the tendency-core paper); with every row of C equal to S all cores go on from the
    predicted world (its loop). All cores start from the same analysis x0.

    Two covers:
      * free (default): S and C are softmax rows of free parameters, the same at every lead, learned with the cores
        from the forecast error; both start uniform (the loop of the K-core mean).
      * ``cfg.kalman``: S and C follow from the error covariance of the worlds that a Kalman filter carries through
        the forecast (gtc/kalman.py): S = the BLUE weights of that day, C = each core's own world plus its gain times
        the innovation (predicted world - own world). They change with the lead.

    ``cfg.vnet`` = L > 0 (gtc/vnet.py): the worlds are split into L + 1 levels of resolution, from the grid's detail
    down to the low-resolution world at the bottom of the V, and every level has its own S and C per channel; S and C
    above are then indexed by level * 66 + channel. With equal S and C at all levels this is the cover on the grid.
    ``cfg.noise`` (Kalman graph, training): a random low-resolution world is mixed into what every core goes on
    from, at the bottom level, with the variance the filter counts for it.
    """

    def __init__(self, cfg: GraphCoreConfig, terms: PhysicalTerms, inc_dyn: torch.Tensor, static: torch.Tensor):
        super().__init__()
        self.cfg, self.terms = cfg, terms
        K, J = cfg.cores, cfg.vnet + 1
        assert cfg.kalman or not cfg.noise, "the mixed noise needs the Kalman graph, which says how large it is"
        assert cfg.kalman or cfg.topology == "complete", "the network between the cores is the Kalman graph's"
        self.cores = nn.ModuleList(GraphTendencyCore(cfg, terms, inc_dyn, static, kind) for kind in core_kinds(cfg))
        self.levels = WorldLevels(static[2, :, 0], static[3, :, 0], cfg.vnet)
        self.day_ckpt = False  # gradient checkpointing per core and day (train.py --ckpt-day)
        if cfg.kalman:
            spread = torch.zeros(J, contract.N_DYNAMIC)
            spread[-1] = cfg.noise
            reads = None if cfg.topology == "complete" else core_network(K, cfg.topology, cfg.shortcuts)
            self.filter = NoiseKalman(K, J * contract.N_DYNAMIC, spread=spread.flatten(), reads=reads)
        else:
            self.readout = nn.Parameter(torch.zeros(J * contract.N_DYNAMIC, K))
            self.coupling = nn.Parameter(torch.zeros(J * contract.N_DYNAMIC, K, K))

    def cover(self, steps: int, noise: bool = False):
        """(S (steps, n, K), C (steps, n, K, K), P^f (steps, n, K, K), v (steps, n), r (steps, n)), n = levels x 66
        (level * 66 + channel): the readout and the coupling of every day (rows sum to 1), and with the Kalman
        graph (else None) the error covariance of the worlds, the error variance of the predicted world it expects
        and the variance of the noise mixed into the worlds after each day (``noise``), in increment units."""
        if self.cfg.kalman:
            Pf, S, C, v, r = self.filter.schedule(steps, noise)
            return S.detach(), C, Pf, v, r.detach()
        S, C = torch.softmax(self.readout, -1), torch.softmax(self.coupling, -1)
        return S.expand(steps, -1, -1), C.expand(steps, -1, -1, -1), None, None, None

    def rollout(self, x0: torch.Tensor, doy0: torch.Tensor, steps: int, tisr: Optional[torch.Tensor] = None,
                worlds: bool = False, noise: Optional[bool] = None):
        """The predicted world (B, steps, 66, H, W); with ``worlds`` also the possible worlds
        (B, steps, K, 66, H, W) and P^f of ``cover``. ``noise``: mix the noise in (default: when training)."""
        K, J, n = len(self.cores), self.cfg.vnet + 1, contract.N_DYNAMIC
        noise = bool(self.cfg.noise) and (self.training if noise is None else noise)
        S, C, Pf, _, r = self.cover(steps, noise)
        xs, out, ws = [x0] * K, [], []
        for d in range(steps):
            t = None if tisr is None else tisr[:, d]
            w = torch.stack([day_step(core, self.day_ckpt, x, doy0 + d, t) for core, x in zip(self.cores, xs)], 1)
            wb = self.levels.bands(w)  # (B, K, J, 66, H, W): the levels of the V
            out.append(torch.einsum("jck,bkjchw->bchw", S[d].view(J, n, K), wb))
            x = torch.einsum("jckl,bljchw->bkchw", C[d].view(J, n, K, K), wb)
            if noise and d + 1 < steps:  # a random low-resolution world, as large as the filter counts it
                std = r[d].view(J, n)[-1].sqrt().view(-1, 1, 1) * self.cores[0].scale[0]
                x = x + self.levels.noise(x.shape, x.device) * std
            xs = x.unbind(1)
            ws.append(w)
        y = torch.stack(out, 1)
        return (y, torch.stack(ws, 1), Pf) if worlds else y


def nets(core) -> list:
    """The GraphTendencyNet of every core (one for a GraphTendencyCore)."""
    return [c.net for c in core.cores] if isinstance(core, CoverTendencyCore) else [core.net]
