"""Learned selective self-correction (DESIGN_selfcorr.md): core pieces, shared by training, evaluation and the CPU tests.
The original NCM (gen_ncm_10k) and the tokenizer are frozen and used unchanged; nothing here modifies ncm_mac or revise.py.

  draft_feats      the original NCM decoding (levels 0-2 sampled, 3-7 soft), identical to RevNCM.generate_rev(mode='off'), plus the
                   frozen NCM's hidden states / statistics that the corrector reads
  rerun            regenerate levels 3-7 with the frozen NCM from (corrected) coarse codes (fine codes are residuals of their parents)
  Equiv            response-weighted code distance per coarse level, thresholds tau_k, equivalence masks
  targets_chain    replacement targets and error labels, re-residualized against the parent codes of ideal selective correction
  Corrector        small transformer: detector g (does this code need revision?) and replacer (NCM logits + learned delta)
  sc_loss          L_rep + L_det + L_out, all defined with the SAME equivalence set E(t) of the target
  transitions      c->c, c->i, i->c, i->i under E(t); flagged vs changed vs semantically changed
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import paths  # noqa: F401
from common import no_amp, sample_logits
from revise import RANDOM

COARSE = (0, 1, 2)
FINE_ALL = (3, 4, 5, 6, 7)


# ---------------------------------------------------------------------------------------------------------------------------------
# frozen NCM: draft with features, regeneration of levels 3-7
@torch.no_grad()
def draft_feats(g, tok, z_ctx, temperature=1.0, fine_levels=FINE_ALL):
    """Exactly RevNCM.draft2 + the tail of generate_rev(mode='off') (same random draws, same operation order), keeping what the
    corrector reads: prefix states, per-level last-layer states, code vectors, confidence statistics, coarse logits."""
    B = z_ctx.shape[0]
    hp, pkv = g.tf(g.prefix(z_ctx, g.pos))
    out = dict(prefix_h=hp.float(), h={}, vec={}, stats={}, logits={}, codes={}, pkv=pkv)
    zhat = None
    for k in range(g.K):
        h, _ = g.tf(g.level_inputs(tok, k, zhat, B), past=pkv)
        lg = g.heads[k](h).float()
        c = sample_logits(lg, temperature)
        soft_v = None
        if k not in RANDOM:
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


@torch.no_grad()
def draft_coarse(g, tok, z_ctx, temperature=1.0):
    """Only what E1/E2 need: levels 0-2 drawn (same random draws as draft_feats / generate_rev), their logits, the prefix cache.
    3 level passes + prefix; levels 3-7 are then produced once by rerun from the (edited) coarse codes."""
    B = z_ctx.shape[0]
    _, pkv = g.tf(g.prefix(z_ctx, g.pos))
    zhat, codes, logits = None, [], []
    for k in COARSE:
        h, _ = g.tf(g.level_inputs(tok, k, zhat, B), past=pkv)
        lg = g.heads[k](h).float()
        c = sample_logits(lg, temperature)
        with no_amp():
            contrib = tok.vq.embed_level(k, c)
        zhat = contrib if zhat is None else zhat + contrib
        codes.append(c); logits.append(lg)
    return codes, logits, pkv


@torch.no_grad()
def draft_ll(g, tok, z_ctx, temperature=1.0):
    """Only what E7/E7c need: a full native draft (8 level passes) and its NCM coarse log-likelihood sum log p(drawn), levels 0-2."""
    B = z_ctx.shape[0]
    _, pkv = g.tf(g.prefix(z_ctx, g.pos))
    zhat, ll = None, torch.zeros(B, device=z_ctx.device)
    for k in range(g.K):
        h, _ = g.tf(g.level_inputs(tok, k, zhat, B), past=pkv)
        lg = g.heads[k](h).float()
        c = sample_logits(lg, temperature)
        soft_v = None
        if k not in RANDOM:
            with no_amp():
                soft_v = lg.softmax(-1) @ tok.vq.cb(k)
        else:
            ll = ll + lg.log_softmax(-1).gather(-1, c[..., None])[..., 0].sum(1)
        with no_amp():
            contrib = tok.vq.embed_level(k, c, soft=soft_v)
        zhat = contrib if zhat is None else zhat + contrib
    return zhat, ll


@torch.no_grad()
def rerun(g, tok, coarse_codes, pkv, temperature=1.0):
    """Levels 3..7 with the frozen NCM from the given level 0-2 codes (prefix cached in pkv). With the draft's own codes this
    reproduces the draft exactly (levels 3-7 are soft decisions, deterministic given their inputs)."""
    B = coarse_codes[0].shape[0]
    with no_amp():
        cs = [tok.vq.embed_level(k, coarse_codes[k]) for k in COARSE]
    zhat = sum(cs[1:], cs[0])
    for k in range(3, g.K):
        c, _, _ = g._forward_level(tok, k, zhat, B, pkv, temperature)
        zhat = zhat + c
    return zhat


# ---------------------------------------------------------------------------------------------------------------------------------
# labels and targets
@torch.no_grad()
def response_gram(tok, k):
    """G_k (d x d): the latent response of ONE level-k cell (centre cell) to a code-vector change v is J^T v, so the latent distance
    between two codes at a cell is sqrt((a-b)^T G (a-b)), G = J J^T (embed_level is affine: upsampling + Phi conv)."""
    d, L = tok.vq.d, tok.vq.lens[k]
    dev = tok.vq.cb(k).device
    centre = L // 2
    soft = torch.zeros(d + 1, L, d, device=dev)
    soft[torch.arange(d), centre, torch.arange(d)] = 1.0
    with no_amp():
        r = tok.vq.embed_level(k, soft=soft).flatten(1)
    J = r[:d] - r[d:]
    return J @ J.T


class Equiv:
    """Response-weighted code distance D_k (V x V) per coarse level; tau_k; M_k = D_k <= tau_k (the equivalence relation)."""

    def __init__(self, tok, tau=None):
        self.D, self.tau, self.M = {}, {}, {}
        for k in COARSE:
            G = response_gram(tok, k).double()
            ev, U = torch.linalg.eigh(G)
            Lm = U * ev.clamp_min(0).sqrt()
            Y = tok.vq.cb(k).double() @ Lm
            D = torch.cdist(Y, Y).float()
            D.fill_diagonal_(0.0)   # cdist leaves ~1e-6 on the diagonal; a code is exactly equivalent to itself
            self.D[k] = D
        if tau is not None:
            self.set_tau(tau)

    def set_tau(self, tau):
        self.tau = {k: float(tau[k]) for k in COARSE}
        self.M = {k: self.D[k] <= self.tau[k] for k in COARSE}

    def dist(self, k, a, b):
        return self.D[k][a, b]

    def same(self, k, a, b):
        return self.M[k][a, b]


@torch.no_grad()
def nearest_level(tok, rest, k):
    B, d = rest.shape[0], tok.vq.d
    return tok.vq._nearest(tok.vq.to_level_grid(rest, k).reshape(-1, d), tok.vq.cb(k)).view(B, -1)


@torch.no_grad()
def targets_chain(tok, z_true, drawn, eq, mode="rr", true_codes=None):
    """Error labels e_k and replacement targets t_k for levels 0..2.
    mode 'rr'  : t_k = tokenizer residual code of the true latent given the PARENT codes of ideal selective correction (levels < k:
                 the target where that level is an error, the drawn code where it is not); level 0 = the true code.
    mode 'true': t_k = the true code of the recorded future (ignores the dependency on the parents; for the P1 comparison).
    e_k = D_k(drawn_k, t_k) > tau_k. Returns (targets, errors, parent codes used)."""
    parent = torch.zeros_like(z_true, dtype=torch.float32)
    T, E, U = [], [], []
    for k in COARSE:
        t = nearest_level(tok, z_true.float() - parent, k) if mode == "rr" else true_codes[k]
        e = eq.D[k][drawn[k], t] > eq.tau[k]
        use = torch.where(e, t, drawn[k])
        with no_amp():
            parent = parent + tok.vq.embed_level(k, use)
        T.append(t); E.append(e); U.append(use)
    return T, E, U


@torch.no_grad()
def shift_distances(tok, eq, z_orig, z_shift):
    """For tau: per level, D_k(true code, residual code of the 1-px-shifted future given the ORIGINAL parents) at every cell."""
    codes = tok.vq.encode(z_orig.float())
    parent = torch.zeros_like(z_orig, dtype=torch.float32)
    out = []
    for k in COARSE:
        ts = nearest_level(tok, z_shift.float() - parent, k)
        out.append(eq.D[k][codes[k], ts].flatten())
        with no_amp():
            parent = parent + tok.vq.embed_level(k, codes[k])
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# corrector
class Block(nn.Module):
    def __init__(self, W, H):
        super().__init__()
        self.H = H
        self.n1, self.n2 = nn.LayerNorm(W), nn.LayerNorm(W)
        self.qkv, self.o = nn.Linear(W, 3 * W), nn.Linear(W, W)
        self.mlp = nn.Sequential(nn.Linear(W, 4 * W), nn.GELU(), nn.Linear(4 * W, W))

    def forward(self, x, allow):
        B, N, W = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.H, W // self.H).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        x = x + self.o(a.transpose(1, 2).reshape(B, N, W))
        return x + self.mlp(self.n2(x))


class Corrector(nn.Module):
    """Sequence [P prefix states | C coarse tokens (levels 0-2) | F fine tokens (fine_levels)].
    mode 'cross': C and F attend to P, C, F.   mode 'blind': C attends to P, C only (F present, same FLOPs, unreadable by C).
    P attends to P only in both modes, so there is no indirect path from F to C in blind mode."""

    def __init__(self, lens, vocab=1024, P=320, D_ncm=256, d_lat=64, W=256, layers=3, heads=4, fine_levels=FINE_ALL):
        super().__init__()
        self.lens, self.P, self.fine_levels = list(lens), P, tuple(fine_levels)
        self.levels = list(COARSE) + list(self.fine_levels)
        self.nC = sum(lens[k] for k in COARSE)
        self.nF = sum(lens[k] for k in self.fine_levels)
        N = P + self.nC + self.nF
        self.in_h, self.in_v, self.in_s = nn.Linear(D_ncm, W), nn.Linear(d_lat, W), nn.Linear(4, W)
        self.tok_type = nn.Parameter(torch.zeros(len(self.levels) + 1, W))
        self.pos = nn.Parameter(torch.randn(N, W) * 0.02)
        self.blocks = nn.ModuleList([Block(W, heads) for _ in range(layers)])
        self.nf = nn.LayerNorm(W)
        self.det = nn.Linear(W, 1)
        self.rep = nn.ModuleList([nn.Linear(W, vocab) for _ in COARSE])
        for r in self.rep:  # replacer starts exactly at the NCM's own logits (argmax = A6-like behaviour)
            nn.init.zeros_(r.weight); nn.init.zeros_(r.bias)
        self.register_buffer("allow_cross", self._allow("cross"), persistent=False)
        self.register_buffer("allow_blind", self._allow("blind"), persistent=False)
        self.coff = [P + sum(lens[j] for j in COARSE if j < k) for k in COARSE]

    def _allow(self, mode):
        P, C, Fn = self.P, self.nC, self.nF
        N = P + C + Fn
        a = torch.zeros(N, N, dtype=torch.bool)
        a[:P, :P] = True
        a[P:P + C, :P + C] = True
        if mode == "cross":
            a[P:P + C, P + C:] = True
        a[P + C:, :] = True
        return a

    def forward(self, f, mode):
        parts = [self.in_h(f["prefix_h"]) + self.tok_type[0]]
        for i, k in enumerate(self.levels):
            parts.append(self.in_h(f["h"][k]) + self.in_v(f["vec"][k]) + self.in_s(f["stats"][k]) + self.tok_type[i + 1])
        x = torch.cat(parts, 1) + self.pos
        allow = self.allow_cross if mode == "cross" else self.allow_blind
        for b in self.blocks:
            x = b(x, allow)
        x = self.nf(x)
        det, rep = {}, {}
        for i, k in enumerate(COARSE):
            h = x[:, self.coff[i]:self.coff[i] + self.lens[k]]
            det[k] = self.det(h).squeeze(-1)
            rep[k] = f["logits"][k] + self.rep[i](h)
        return det, rep


# ---------------------------------------------------------------------------------------------------------------------------------
# loss and transitions (one equivalence set, E(t), everywhere)
def level_weights(lens, alpha=0.5):
    w = {k: lens[k] ** (1 - alpha) for k in COARSE}
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def position_terms(det, rep, e, Mt, alpha):
    """Per-position terms for one level. det (B,L) logits, rep (B,L,V) logits, e (B,L) bool error label, Mt (B,L,V) bool = E(t).
    qE = probability the replacer puts on E(t). Outcome if not flagged: correct iff e = 0. If flagged: correct iff the replacement is
    in E(t). L_out = expected error after editing, a right->wrong (e=0, flagged, replacement outside E(t)) weighted by alpha."""
    g = torch.sigmoid(det)
    qE = (rep.float().softmax(-1) * Mt.float()).sum(-1).clamp(1e-8, 1.0)
    ef = e.float()
    out = (1 - g) * ef + g * (1 - qE) * (ef + alpha * (1 - ef))
    bce = F.binary_cross_entropy_with_logits(det, ef, reduction="none")
    return g, qE, ef, out, bce


def sc_loss(det, rep, E, T, eq, w, alpha=2.0):
    """Sum over coarse levels (weights w) of L_rep + L_det + L_out. Returns (loss, per-level log)."""
    tot, log = 0.0, {}
    for k in COARSE:
        Mt = eq.M[k][T[k]]
        g, qE, ef, out, bce = position_terms(det[k], rep[k], E[k], Mt, alpha)
        n_pos, n_neg = ef.sum().clamp(min=1), (1 - ef).sum().clamp(min=1)
        L_rep = (-qE.log() * ef).sum() / n_pos
        L_det = 0.5 * ((bce * ef).sum() / n_pos + (bce * (1 - ef)).sum() / n_neg)
        L_out = out.mean()
        tot = tot + w[k] * (L_rep + L_det + L_out)
        log[k] = dict(rep=L_rep.item(), det=L_det.item(), out=L_out.item(), err_rate=ef.mean().item(), flag_rate=(g > 0.5).float().mean().item())
    return tot, log


@torch.no_grad()
def decide(det, rep, drawn, thr=0.5):
    """Flag where g > thr; replacement = argmax of the replacer; final code = replacement where flagged, else the drawn code."""
    flag = torch.sigmoid(det) > thr
    repl = rep.argmax(-1)
    return flag, torch.where(flag, repl, drawn)


@torch.no_grad()
def transitions(k, drawn, final, t, eq, flag=None):
    """Counts under E(t): cc (correct kept correct), ci (correct -> incorrect), ic (incorrect -> correct), ii; plus flagged, changed
    (code differs from the drawn one) and semantically changed (final outside the drawn code's equivalence class)."""
    before = eq.M[k][drawn, t]
    after = eq.M[k][final, t]
    r = dict(cc=before & after, ci=before & ~after, ic=~before & after, ii=~before & ~after,
             changed=final != drawn, sem_changed=eq.D[k][drawn, final] > eq.tau[k])
    if flag is not None:
        r["flagged"] = flag
    return r


@torch.no_grad()
def select_matched(score, candidates, m):
    """Per row, pick the m (per-row count) highest-score positions among candidates (bool); others False. score (B,L), m (B,).
    If a row has fewer than m candidates, fewer are picked: callers must use a FEASIBLE budget (shared_budget) to match edits."""
    s = torch.where(candidates, score, torch.full_like(score, -float("inf")))
    rank = s.argsort(-1, descending=True).argsort(-1)
    return (rank < m[:, None]) & candidates


@torch.no_grad()
def shared_budget(m, *candidate_sets):
    """Per row: the largest edit count every arm can actually make = min(m, #candidates of each arm). Returns (budget, shortfall)."""
    b = m.clone()
    for c in candidate_sets:
        b = torch.minimum(b, c.sum(-1))
    return b, m - b


def auroc(score, label):
    """Mann-Whitney AUROC with tied scores given average ranks (vectorized). numpy arrays. None if one class is empty."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return None
    u, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    start = np.cumsum(cnt) - cnt                      # 0-based first rank of each tied group
    ranks = (start + (cnt + 1) / 2.0)[inv]            # average 1-based rank
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
