"""The core graph: every channel of the state and every physical term of the tendency core is a node.

Nodes (162):
  * 66 state nodes: the dynamic channels of the KAI contract (z, q, t, u, v x 12 levels, t2m, sp, tisr, tcwv, msl,
    skt). Their outputs are the tendencies dx/dt the solver integrates.
  * 96 term nodes: the physical terms G(x) of the tendency core (u_adv, u_frc, v_adv, v_frc, T_h, T_v, q_h, q_v x 12
    levels, gtc/operator.py). Their input value is the operator's tendency, so the graph can route and reweight each
    physical term instead of receiving all 96 as stacked input channels.

Edges are learned. Every node has a learnable embedding (row of the feature matrix E, N x d); the edge weight
from j to i is softmax_j( <W_q e_i, W_k e_j> / sqrt(d) + beta * P_ij ) over the top-k sources of i, where P is the
physics prior below (1 on an edge, 0 elsewhere) and beta a learned scalar. After training, the weights are the
"climate core graph". ``mode="prior"`` keeps only the prior edges (weights still learned): the control without a
learned topology.

Physics prior (source -> target, at every level l):
  * term -> state:  u_adv, u_frc -> u;  v_adv, v_frc -> v;  T_h, T_v -> t;  q_h, q_v -> q
  * state -> term (what the term is computed from): u_adv <- u, v;  u_frc <- v, z;  v_adv <- u, v;  v_frc <- u, z;
    T_h <- u, v, t;  T_v <- t, q, u, v;  q_h <- u, v, q;  q_v <- q, u, v
  * hydrostatic: t, q -> z
  * vertical neighbours (l, l +- 1) of every level variable and every term
  * surface: t2m <-> t1000, skt <-> t2m, sp <-> z1000, msl <-> z1000, msl <-> sp, tcwv <-> q1000/925/850/700,
    tisr -> t2m, skt, t1000
"""

import math
from typing import List, Tuple

import torch
import torch.nn as nn

from . import contract
from .operator import PARTS

LEVELS = contract.LEVELS_HPA
STATE_NAMES: List[str] = [contract.CHANNEL_NAMES[c] for c in contract.DYNAMIC_CHANNELS]
TERM_NAMES: List[str] = [f"{p}{l}" for p in PARTS for l in LEVELS]
NODE_NAMES: List[str] = STATE_NAMES + TERM_NAMES
N_STATE, N_TERM = len(STATE_NAMES), len(TERM_NAMES)
N_NODES = len(NODE_NAMES)  # 162
INDEX = {n: i for i, n in enumerate(NODE_NAMES)}

_TERM_TARGET = {"u_adv": "u", "u_frc": "u", "v_adv": "v", "v_frc": "v", "T_h": "t", "T_v": "t", "q_h": "q", "q_v": "q"}
_TERM_INPUTS = {"u_adv": "uv", "u_frc": "vz", "v_adv": "uv", "v_frc": "uz", "T_h": "uvt", "T_v": "tquv",
                "q_h": "uvq", "q_v": "quv"}


def prior_edges() -> List[Tuple[str, str]]:
    """(source, target) names of the physics prior (module docstring)."""
    e = []
    for i, l in enumerate(LEVELS):
        for p in PARTS:
            e.append((f"{p}{l}", f"{_TERM_TARGET[p]}{l}"))
            e += [(f"{v}{l}", f"{p}{l}") for v in _TERM_INPUTS[p]]
        e += [(f"t{l}", f"z{l}"), (f"q{l}", f"z{l}")]
        if i + 1 < len(LEVELS):
            m = LEVELS[i + 1]
            for v in list(contract.UPPER_AIR_VARS) + list(PARTS):
                e += [(f"{v}{l}", f"{v}{m}"), (f"{v}{m}", f"{v}{l}")]
    pairs = [("t2m", "t1000"), ("skt", "t2m"), ("sp", "z1000"), ("msl", "z1000"), ("msl", "sp")]
    pairs += [("tcwv", f"q{l}") for l in (1000, 925, 850, 700)]
    for a, b in pairs:
        e += [(a, b), (b, a)]
    e += [("tisr", "t2m"), ("tisr", "skt"), ("tisr", "t1000")]
    return e


def prior_matrix() -> torch.Tensor:
    """P (N, N), P[target, source] = 1 on a prior edge."""
    P = torch.zeros(N_NODES, N_NODES)
    for s, t in prior_edges():
        P[INDEX[t], INDEX[s]] = 1.0
    return P


class CoreGraph(nn.Module):
    """The learnable feature matrix E (N x d) and the adjacency it defines (module docstring)."""

    def __init__(self, dim: int = 32, topk: int = 12, mode: str = "learned", beta0: float = 2.0):
        super().__init__()
        if mode not in ("learned", "prior"):
            raise ValueError(mode)
        self.mode, self.topk, self.dim = mode, topk, dim
        self.emb = nn.Parameter(torch.randn(N_NODES, dim) / math.sqrt(dim))
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.beta = nn.Parameter(torch.tensor(float(beta0)))
        self.register_buffer("prior", prior_matrix())
        self.register_buffer("eye", torch.eye(N_NODES))

    def logits(self) -> torch.Tensor:
        """(N, N) edge scores, [target, source]."""
        s = self.wq(self.emb) @ self.wk(self.emb).T / math.sqrt(self.dim) + self.beta * self.prior
        if self.mode == "prior":
            s = s.masked_fill((self.prior + self.eye) == 0, float("-inf"))
        return s

    def dense(self) -> torch.Tensor:
        """(N, N) edge weights after top-k and softmax over the sources of every target (rows sum to 1)."""
        s = self.logits()
        if self.topk and self.topk < N_NODES:
            keep = s.topk(self.topk, dim=1).indices
            mask = torch.zeros_like(s, dtype=torch.bool).scatter_(1, keep, True)
            s = s.masked_fill(~mask, float("-inf"))
        return torch.softmax(s, dim=1)

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """(edge_index (2, E) as [source; target], edge_weight (E,)) of the current graph."""
        A = self.dense()
        tgt, src = torch.nonzero(A > 0, as_tuple=True)
        return torch.stack([src, tgt]), A[tgt, src]
