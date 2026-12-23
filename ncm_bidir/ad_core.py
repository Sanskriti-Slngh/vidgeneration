"""Adaptive coarse-revision scheduling on a frozen NCM (DESIGN_adaptive.md): state, actions, transitions, value network, policies.

State  = dict as sc_core.draft_feats (prefix states + per-level NCM states / code vectors / statistics, coarse logits, codes, pkv, zhat)
         for the CURRENT coarse codes, teacher-forced through all 8 levels (coarse codes kept, logits recomputed; levels 3-7
         regenerated as the NCM's soft decisions). The initial state is the native draft.
Action = EDIT(level k, cell, j): set the cell to its j-th NCM alternative (top-4 by the current teacher-forced logits, current code
         excluded), then regenerate dependents (one teacher-forced pass); or STOP (exact no-op).
Fine levels are deterministic given their inputs: there is no fine-level revision action (it would be a no-op; tested).
"""
import math
import numpy as np
import torch
import torch.nn as nn

import paths  # noqa: F401
from common import no_amp
import sc_core as C

COARSE = C.COARSE
FINE = (3, 4, 5)
NCAND = 4


@torch.no_grad()
def state_feats(g, tok, pkv, prefix_h, codes, fine_levels=FINE):
    """Teacher-forced pass with the given coarse codes; same outputs (and, for the drawn codes, the same values) as draft_feats."""
    B = codes[0].shape[0]
    out = dict(prefix_h=prefix_h, h={}, vec={}, stats={}, logits={}, codes={}, pkv=pkv)
    zhat = None
    for k in range(g.K):
        h, _ = g.tf(g.level_inputs(tok, k, zhat, B), past=pkv)
        lg = g.heads[k](h).float()
        soft_v = None
        if k in COARSE:
            c = codes[k]
        else:
            c = lg.argmax(-1)
            with no_amp():
                soft_v = lg.float().softmax(-1) @ tok.vq.cb(k)
        with no_amp():
            contrib = tok.vq.embed_level(k, c, soft=soft_v)
        zhat = contrib if zhat is None else zhat + contrib
        if k in COARSE or k in fine_levels:
            p, lp = lg.softmax(-1), lg.log_softmax(-1)
            ent = -(p * lp).sum(-1) / math.log(lg.shape[-1])
            mx = p.max(-1).values
            if k in COARSE:
                pd = p.gather(-1, c[..., None])[..., 0]
                rank = (lg > lg.gather(-1, c[..., None])).sum(-1).float()
                st = torch.stack([ent, mx, pd, torch.log1p(rank) / math.log(lg.shape[-1])], -1)
                vec = tok.vq.cb(k)[c]
                out["logits"][k] = lg
                out["codes"][k] = c
            else:
                st = torch.stack([ent, mx, torch.zeros_like(ent), torch.zeros_like(ent)], -1)
                vec = soft_v
            out["h"][k], out["vec"][k], out["stats"][k] = h.float(), vec.float(), st
    out["zhat"] = zhat
    return out


def codes_of(f):
    return [f["codes"][k] for k in COARSE]


@torch.no_grad()
def candidates(f, tok, eq):
    """Per level: alternative codes (B,L,4), their vectors (B,L,4,d) and features (B,L,4,4):
    [log p(cand), log p(cand) - log p(current), j/3, D(cand, current)/10] (tokenizer-only edit size)."""
    out = {}
    for k in COARSE:
        lg = f["logits"][k]
        cur = f["codes"][k]
        lp = lg.log_softmax(-1)
        m = lg.clone()
        m.scatter_(-1, cur[..., None], -float("inf"))
        cand = m.topk(NCAND, -1).indices
        lpc = lp.gather(-1, cand)
        lpd = lp.gather(-1, cur[..., None])
        j = torch.arange(NCAND, device=lg.device).float().expand_as(lpc) / (NCAND - 1)
        D = eq.D[k][cur[..., None].expand_as(cand), cand]
        feats = torch.stack([lpc, lpc - lpd, j, D / 10], -1)
        out[k] = dict(codes=cand, vec=tok.vq.cb(k)[cand].float(), feats=feats)
    return out


def offsets(lens):
    o, s = [], 0
    for k in COARSE:
        o.append(s); s += lens[k]
    return o, s


def flat_cands(cd, lens):
    """Concatenate the per-level candidate dicts over the 36 coarse cells: codes (B,36,4), vec, feats, level, cell."""
    codes = torch.cat([cd[k]["codes"] for k in COARSE], 1)
    vec = torch.cat([cd[k]["vec"] for k in COARSE], 1)
    feats = torch.cat([cd[k]["feats"] for k in COARSE], 1)
    level = torch.cat([torch.full((lens[k],), k) for k in COARSE])
    cell = torch.cat([torch.arange(lens[k]) for k in COARSE])
    return codes, vec, feats, level, cell


def apply(codes, rows, levels, cells, new):
    """codes: list of (B,L_k); edit rows[i] at (levels[i], cells[i]) -> new[i]. Returns new list (cloned)."""
    out = [c.clone() for c in codes]
    for r, k, c, v in zip(rows, levels, cells, new):
        out[int(k)][int(r), int(c)] = int(v)
    return out


@torch.no_grad()
def step(g, tok, f, edits, fine_levels=FINE):
    """edits: per row (k, cell, code) or None (STOP). Returns the new state (one teacher-forced pass for all rows; rows with STOP
    get exactly their old values back since the pass is deterministic)."""
    rows = [i for i, e in enumerate(edits) if e is not None]
    if not rows:
        return f
    codes = apply(codes_of(f), rows, [edits[i][0] for i in rows], [edits[i][1] for i in rows], [edits[i][2] for i in rows])
    return state_feats(g, tok, f["pkv"], f["prefix_h"], codes, fine_levels)


# ---------------------------------------------------------------------------------------------------------------------------------
class ValueNet(C.Corrector):
    """sc_core.Corrector backbone (blind / cross masks) + a value head per (cell, candidate)."""

    def __init__(self, lens, d_lat=64, W=256, layers=3, heads=4, fine_levels=FINE):
        super().__init__(lens, d_lat=d_lat, W=W, layers=layers, heads=heads, fine_levels=fine_levels)
        del self.det
        del self.rep
        self.cv, self.cs = nn.Linear(d_lat, W), nn.Linear(4, W)
        self.head = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, W), nn.GELU(), nn.Linear(W, 1))

    def hidden(self, f, mode):
        parts = [self.in_h(f["prefix_h"].float()) + self.tok_type[0]]
        for i, k in enumerate(self.levels):
            parts.append(self.in_h(f["h"][k].float()) + self.in_v(f["vec"][k].float()) + self.in_s(f["stats"][k].float()) + self.tok_type[i + 1])
        x = torch.cat(parts, 1) + self.pos
        allow = self.allow_cross if mode == "cross" else self.allow_blind
        for b in self.blocks:
            x = b(x, allow)
        x = self.nf(x)
        return x[:, self.P:self.P + self.nC]                     # (B, 36, W) coarse cells in level order

    def q(self, H, vec, feats):
        """H (B,M,W), vec (B,M,4,d), feats (B,M,4,4) -> predicted reward (B,M,4)."""
        return self.head(H[:, :, None] + self.cv(vec) + self.cs(feats)).squeeze(-1)


def strip(f, fine_levels=FINE):
    """The tensors the value network reads (for caching)."""
    keep = list(COARSE) + list(fine_levels)
    return dict(prefix_h=f["prefix_h"], h={k: f["h"][k] for k in keep}, vec={k: f["vec"][k] for k in keep},
                stats={k: f["stats"][k] for k in keep})


# ---------------------------------------------------------------------------------------------------------------------------------
# policies: each returns per-row edits (k, cell, code) or None
# edited: optional (B,36) bool cpu tensor of cells already edited in this video; every sequential arm edits a cell at most once
def pol_random(f, tok, eq, gen, edited=None):
    cd = candidates(f, tok, eq)
    codes, _, _, level, cell = flat_cands(cd, tok.vq.lens)
    B, n = codes.shape[:2]
    out = []
    for b in range(B):
        free = torch.arange(n) if edited is None else torch.nonzero(~edited[b])[:, 0]
        if len(free) == 0:
            out.append(None); continue
        ci = int(free[torch.randint(0, len(free), (1,), generator=gen)])
        j = int(torch.randint(0, NCAND, (1,), generator=gen))
        out.append((int(level[ci]), int(cell[ci]), int(codes[b, ci, j])))
    return out


def _argmax_cells(f):
    am = torch.cat([f["logits"][k].argmax(-1) for k in COARSE], 1)
    cur = torch.cat([f["codes"][k] for k in COARSE], 1)
    pc = torch.cat([f["stats"][k][..., 2] for k in COARSE], 1)
    return am, cur, pc


def cell_index(lens):
    level = torch.cat([torch.full((lens[k],), k) for k in COARSE])
    cell = torch.cat([torch.arange(lens[k]) for k in COARSE])
    return level, cell


def pol_fixed(f, tok, edited=None):
    """Fixed order (L0, L1 cells 0-7, L2 cells 0-26): the first cell whose argmax differs from the current code -> its argmax."""
    am, cur, _ = _argmax_cells(f)
    level, cell = cell_index(tok.vq.lens)
    out = []
    for b in range(am.shape[0]):
        ok = (am[b] != cur[b]).cpu()
        if edited is not None:
            ok &= ~edited[b]
        idx = torch.nonzero(ok)
        out.append(None if len(idx) == 0 else (int(level[idx[0, 0]]), int(cell[idx[0, 0]]), int(am[b, idx[0, 0]])))
    return out


def pol_conf(f, tok, edited=None):
    am, cur, pc = _argmax_cells(f)
    level, cell = cell_index(tok.vq.lens)
    pc = pc.masked_fill(am == cur, float("inf"))
    if edited is not None:
        pc = pc.masked_fill(edited.to(pc.device), float("inf"))
    i = pc.argmin(1)
    return [None if not torch.isfinite(pc[b, i[b]]) else (int(level[i[b]]), int(cell[i[b]]), int(am[b, i[b]])) for b in range(am.shape[0])]


@torch.no_grad()
def pol_learned(f, tok, eq, net, mode, forced=False, edited=None):
    cd = candidates(f, tok, eq)
    codes, vec, feats, level, cell = flat_cands(cd, tok.vq.lens)
    qv = net.q(net.hidden(f, mode), vec, feats)                  # (B,36,4)
    if edited is not None:
        qv = qv.masked_fill(edited.to(qv.device)[..., None], -float("inf"))
    flat = qv.flatten(1)
    best = flat.argmax(1)
    out = []
    for b in range(flat.shape[0]):
        if not torch.isfinite(flat[b, best[b]]) or (not forced and flat[b, best[b]] <= 0):
            out.append(None); continue
        ci, j = int(best[b]) // NCAND, int(best[b]) % NCAND
        out.append((int(level[ci]), int(cell[ci]), int(codes[b, ci, j])))
    return out
