"""HRC model: a joint any-order masked model M over [context | z1 | z2 | v] and a posterior encoder E.

Variables (proposal §2.1, fixed before training):
  c   context latent of frames 0..4 (A_ovr tokenizer, 320 tokens of 64 channels; always visible)
  z1  K1 = 8 coarse concept slots, categorical over C1 = 256 codes
  z2  K2 = 16 fine concept slots, categorical over C2 = 256 codes
  v   the 340 A_ovr code tokens of frames 5..14 (the SAME observation layer as G-FLAT / G-HIER)
No assumption is built in about WHICH information each level holds: the levels differ only in their position in the
factorization (z2's prior and posterior condition on z1, never the reverse), in their size, and in the nested-dropout
roles of the training objective (hrc_loss). Whether a coarse-to-fine hierarchy emerges is measured (hrc_eval), not assumed.

M (HRCGen) subclasses study1's AOGen and constructs AOGen's parameters FIRST, so for a given torch seed its backbone,
code embeddings and code heads are initialized exactly as G-FLAT's. It adds: per-level slot embeddings (C + 1 rows, the
last row is the level's [MASK]), slot positions, level type vectors and per-level heads (D -> C). Sequence length
320 + 8 + 16 + 340 = 684 (G-FLAT: 660).

Inputs of M per row: v ids with a hidden mask (hidden = [MASK], as AOGen), and per level a (B, K, D) slot-input tensor
plus a hidden mask. Slot inputs are built by embed_z from either hard ids or (straight-through) one-hot rows, so a
hidden slot carries no information about its value: it is replaced by the level's [MASK] embedding (tested).
Any visibility pattern over (z1, z2, v) is accepted: this is the interface for the coarse-given-fine conditionals and
bidirectional revision of a later experiment (role V in hrc_loss; disabled, share 0, in the primary run).

E (PostEnc) gives q(z1 | c, v) and q(z2 | c, v, z1): 8 + 16 learned queries cross-attending to the 340 true code
embeddings (with the context entering as a pooled summary added to the queries, the PPL design fix of 2026-12-26);
stage 2's memory additionally holds the embeddings of the drawn z1 (one-hot or straight-through), so z2 is inferred
given z1. E is used in training and for posterior (ORACLE) plans only; sampling uses M alone.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import hrc_common as H  # noqa: F401  (routing; paths)
import models as Mo

K1, K2, C1, C2 = 8, 16, 256, 256
KS, CS = (K1, K2), (C1, C2)
N_CTX = 320
OFF_Z1, OFF_Z2, OFF_V = N_CTX, N_CTX + K1, N_CTX + K1 + K2
SEQ = OFF_V + Mo.N_TOK


class PostEnc(nn.Module):
    def __init__(self, d=160, heads=4, layers=2, d_lat=64):
        super().__init__()
        self.d = d
        self.emb = nn.ModuleList([nn.Embedding(Mo.VOCAB, d) for _ in range(4)])
        self.cpos = nn.Parameter(torch.randn(Mo.N_TOK, d) * 0.02)
        self.ctx_proj = nn.Linear(d_lat, d)
        self.q1 = nn.Parameter(torch.randn(K1, d))
        self.q2 = nn.Parameter(torch.randn(K2, d))
        self.b1 = nn.ModuleList([Mo.XBlock(d, heads) for _ in range(layers)])
        self.b2 = nn.ModuleList([Mo.XBlock(d, heads) for _ in range(layers)])
        self.z1_emb = nn.Linear(C1, d, bias=False)            # one-hot / straight-through rows -> vectors
        self.z1_pos = nn.Parameter(torch.randn(K1, d) * 0.02)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.h1, self.h2 = nn.Linear(d, C1), nn.Linear(d, C2)

    def memory(self, ctx, codes):
        B = codes.shape[0]
        c = ctx.permute(0, 2, 3, 4, 1).reshape(B, N_CTX, -1).float()
        mem = torch.cat([self.emb[g](codes[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]) for g in range(4)], 1) + self.cpos
        return mem, self.ctx_proj(c.mean(1))

    def logits1(self, mem, csum):
        x = self.q1[None] + csum[:, None]
        for b in self.b1:
            x = b(x, mem)
        return self.h1(self.n1(x))

    def logits2(self, mem, csum, z1_rows):
        """z1_rows (B, K1, C1): one-hot rows of the drawn z1 (straight-through rows in training)."""
        m2 = torch.cat([mem, self.z1_emb(z1_rows.to(mem.dtype)) + self.z1_pos], 1)
        x = self.q2[None] + csum[:, None]
        for b in self.b2:
            x = b(x, m2)
        return self.h2(self.n2(x))


class HRCGen(Mo.AOGen):
    def __init__(self, enc_d=160, enc_layers=2, **kw):
        super().__init__(**kw)                                   # AOGen first: G-FLAT's initialization for a given seed
        D = self.ctx_type.shape[0]
        self.D = D
        self.z_emb = nn.ParameterList([nn.Parameter(torch.randn(C + 1, D) * 0.02) for C in CS])   # last row: [MASK]
        self.z_pos = nn.ParameterList([nn.Parameter(torch.randn(K, D) * 0.02) for K in KS])
        self.z_type = nn.Parameter(torch.zeros(2, D))
        self.z_head = nn.ModuleList([nn.Linear(D, C) for C in CS])
        self.post = PostEnc(d=enc_d, layers=enc_layers)

    # ---------------------------------------------------------------------------------------------- slot inputs
    def embed_z(self, lvl, z):
        """z: (B, K) long ids or (B, K, C) one-hot / straight-through rows -> (B, K, D) slot inputs (before masking)."""
        W = self.z_emb[lvl]
        if z.dtype == torch.long:
            return W[z]
        return z.to(W.dtype) @ W[:-1]

    def forward_hrc(self, ctx, v, v_mask, z1_in, z1_hid, z2_in, z2_hid):
        """v (B, 340) ids, v_mask (B, 340) True = hidden; z*_in (B, K, D) from embed_z; z*_hid (B, K) True = hidden.
        -> v logits (B, 340, 1024), z1 logits (B, K1, C1), z2 logits (B, K2, C2)."""
        B = v.shape[0]
        c = ctx.permute(0, 2, 3, 4, 1).reshape(B, N_CTX, -1)
        x_ctx = self.ctx_proj(c) + self.pos(self.ctx_coords) + self.ctx_type
        zs = []
        for lvl, (zin, hid) in enumerate(((z1_in, z1_hid), (z2_in, z2_hid))):
            m = self.z_emb[lvl][-1].to(zin.dtype).expand_as(zin)
            zs.append(torch.where(hid[..., None], m, zin) + self.z_pos[lvl] + self.z_type[lvl])
        inp = torch.where(v_mask, torch.full_like(v, self.MASK), v)
        x_v = torch.cat([self.emb[g](inp[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]) for g in range(4)], 1) + self.group_emb[self.gid] + self.index_emb
        h, _ = self.tf(torch.cat([x_ctx, zs[0].to(x_ctx.dtype), zs[1].to(x_ctx.dtype), x_v], 1))
        hv = h[:, OFF_V:]
        lv = torch.cat([self.heads[g](hv[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]) for g in range(4)], 1)
        return lv, self.z_head[0](h[:, OFF_Z1:OFF_Z2]), self.z_head[1](h[:, OFF_Z2:OFF_V])

    # ---------------------------------------------------------------------------------------------- posterior
    def posterior_logits(self, ctx, codes, z1_rows=None, draw=None):
        """-> (lq1, lq2, z1 ids). z1 for stage 2: given as rows (B, K1, C1), else drawn by draw(lq1) -> ids."""
        mem, csum = self.post.memory(ctx, codes)
        lq1 = self.post.logits1(mem, csum)
        z1 = None
        if z1_rows is None:
            z1 = draw(lq1) if draw is not None else lq1.argmax(-1)
            z1_rows = F.one_hot(z1, C1).to(mem.dtype)
        lq2 = self.post.logits2(mem, csum, z1_rows)
        return lq1, lq2, z1


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def param_report(model):
    enc = n_params(model.post)
    tot = n_params(model)
    return dict(total_M=round(tot / 1e6, 4), generator_M=round((tot - enc) / 1e6, 4), encoder_M=round(enc / 1e6, 4),
                gflat_M=12.635, generator_vs_gflat=round((tot - enc) / 12.635e6 - 1, 4), total_vs_gflat=round(tot / 12.635e6 - 1, 4))
