"""E4 v2 amended models (E4_V2_AMENDMENTS.md §B0). CPU, torch.
F     any-order masked conditional model: context tokens + one token per variable (shared value embedding, a [MASK]
      token for hidden variables, a position embedding), full self-attention, one shared output head. F(x_j | x_S) is
      the head at j with exactly S visible. No parameter is specific to any variable's role: every variable shares the
      embedding table, the vocabulary and the head; only positions differ.
Gate  separate networks (E3's mechanism: regression on utility measured from the frozen F):
      mode 'state' reads (c, visible values, positions); 'ctx' reads c and positions only (values withheld);
      'eq' reads only the equality structure of the visible values (first-appearance class ids), not the values;
      GatePos: learned constants per position and per pair (the position-only baseline).
      Heads: a per-variable score s_var (B, n) and a pair score s_pair (B, n, n) [i, j]."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F_


class Block(nn.Module):
    def __init__(self, D, H):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.att = nn.MultiheadAttention(D, H, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.att(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class Tokens(nn.Module):
    def __init__(self, n, n_vals, CD, D, NCTX=4):
        super().__init__()
        self.n, self.NCTX, self.D, self.n_vals = n, NCTX, D, n_vals
        self.ctx = nn.Linear(CD, NCTX * D)
        self.ctx_pos = nn.Parameter(torch.randn(NCTX, D) * 0.02)
        self.emb = nn.Embedding(n_vals + 1, D)                          # index n_vals = [MASK]
        self.pos = nn.Parameter(torch.randn(n, D) * 0.02)

    def forward(self, c, ids, vis):
        B = len(c)
        tok = self.emb(torch.where(vis, ids, torch.full_like(ids, self.n_vals))) + self.pos
        return torch.cat([self.ctx(c).view(B, self.NCTX, self.D) + self.ctx_pos, tok], 1)


class FullNet(nn.Module):
    def __init__(self, n, V, CD=8, D=64, H=4, L=3):
        super().__init__()
        self.n, self.V = n, V
        self.tok = Tokens(n, V, CD, D)
        self.blocks = nn.ModuleList([Block(D, H) for _ in range(L)])
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, V)

    def forward(self, c, x, vis):
        h = self.tok(c, x, vis)
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln(h[:, -self.n:]))


def canon_classes(x, vis):
    """first-appearance class id of each visible value (position order): which visible variables share a value,
    without the values themselves. Hidden entries get 0 (they are masked anyway)."""
    B, n = x.shape
    cls = torch.zeros(B, n, dtype=torch.long)
    seen_val = torch.full((B, n), -1, dtype=torch.long)                 # value of class k (-1: unused)
    n_cls = torch.zeros(B, dtype=torch.long)
    for i in range(n):
        v = x[:, i]
        match = (seen_val == v[:, None]) & vis[:, i:i + 1]
        has = match.any(1)
        k = torch.where(has, match.float().argmax(1), n_cls)
        new = vis[:, i] & ~has
        seen_val[torch.arange(B)[new], n_cls[new]] = v[new]
        n_cls = n_cls + new.long()
        cls[:, i] = torch.where(vis[:, i], k, torch.zeros_like(k))
    return cls


class Gate(nn.Module):
    def __init__(self, n, V, CD=8, D=48, H=4, L=2, mode="state", dg=32):
        super().__init__()
        assert mode in ("state", "ctx", "eq", "noval")
        self.n, self.V, self.mode = n, V, mode
        self.tok = Tokens(n, (n if mode == "eq" else V), CD, D)
        self.blocks = nn.ModuleList([Block(D, H) for _ in range(L)])
        self.ln = nn.LayerNorm(D)
        self.var = nn.Linear(D, 1)
        self.Wq, self.Wk = nn.Linear(D, dg), nn.Linear(D, dg)
        self.pb = nn.Parameter(torch.zeros(n, n))

    def forward(self, c, x, vis):
        if self.mode == "ctx":
            vis = torch.zeros_like(vis)
        # noval: sees WHICH variables are committed but not their values (value-withholding control)
        ids = canon_classes(x, vis) if self.mode == "eq" else (torch.zeros_like(x) if self.mode == "noval" else x)
        h = self.tok(c, ids, vis)
        for b in self.blocks:
            h = b(h)
        h = self.ln(h[:, -self.n:])
        s_pair = (self.Wk(h) @ self.Wq(h).transpose(1, 2)) / math.sqrt(self.Wq.out_features) + self.pb
        return self.var(h)[..., 0], s_pair


class GatePos(nn.Module):
    def __init__(self, n, **_):
        super().__init__()
        self.n = n
        self.sv = nn.Parameter(torch.zeros(n))
        self.sp = nn.Parameter(torch.zeros(n, n))

    def forward(self, c, x, vis):
        B = len(c)
        return self.sv.expand(B, self.n), self.sp.expand(B, self.n, self.n)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def flops_per_row(m, n_tokens):
    """rough forward multiply-adds per row (attention projections + MLP per token per block; attention scores)."""
    if isinstance(m, GatePos):
        return 0
    D = m.tok.D
    L = len(m.blocks)
    return L * (n_tokens * 12 * D * D + 2 * n_tokens * n_tokens * D)
