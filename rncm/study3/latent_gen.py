"""Study 3 Phase 3 generator arms (MECHANISM.md 3.3, revised by review 2). AOGen with N_S = 20 shared tokens S placed
between the context and the 340 code tokens (sequence 320 + 20 + 340 = 680 vs 660: +3%).

  lat    G-LAT. S = l in [1024]^20, a learned discrete latent, NOT decoded. Posterior encoder: 20 learned queries, 2 cross-
         attention blocks over [context latent tokens, true code embeddings], 32-d projection, cosine EMA VQ with its own
         1,024-code codebook (dead-code restart, Study 1's rule), straight-through into the generator's S input.
         Prior p(l | ctx) predicted by the same generator at the S positions (masked CE). Training samples: 25% prior
         (S cosine-masked, R all hidden; loss on masked S), 75% posterior (S = posterior latent, visible; R all hidden in
         half of them, train_masks otherwise; loss on masked R). No scale or position prior on l.
  noise  G-NOISE. S = nu in [1024]^20 iid uniform, independent of the data; trained by min-of-K (K = 4): every example is
         scored with K independent nu draws under the SAME mask, the SAME corrupted input and the SAME targets; the
         lowest-loss draw is back-propagated (IMLE / multiple-choice learning). Masks as `lat` posterior samples.
         Per step it costs K no-grad forwards + 1 forward-backward = (K + 3) / 3 = 2.33 x a G-HIER step (logged as
         compute units; equal-step and equal-compute comparisons are separate, PREREG H3-2).
  naive  G-NOISE-naive (negative control): nu uniform, one draw per example, plain teacher forcing. Should ignore nu.
Mask families for the S-free arms (train_gen3.py):
  mask   G-MASK: train_masks for 88% of samples; 7% H/H/v/c (G0, G1 hidden, G2 visible, G3 cosine-masked: the D1 masked
         pass 2 pattern and its later passes); 5% c/v/v (G0 u G1 cosine-masked, G2 and G3 visible: upward re-inference).
  flat   G-FLAT: any-order masks only (cosine share of all 340 positions).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import s3common as C  # noqa: F401  (ledger routing; paths)
import models as Mo

N_S = 20
V = Mo.VOCAB


# ------------------------------------------------------------------------------------------------------- masks
def gmask_masks(B, device, p_hhvc=0.07, p_up=0.05):
    mask, kind = Mo.train_masks(B, device)
    gid = Mo.GROUP_OF.to(device)[None].expand(B, -1)
    r = torch.rand(B, device=device)
    u = torch.rand(B, device=device)
    score = torch.rand(B, Mo.N_TOK, device=device)
    # H/H/v/c
    in3 = gid == 3
    k3 = Mo.cosine_count(torch.tensor(float(Mo.GROUPS[3]), device=device), u)
    s3 = torch.where(in3, score, torch.full_like(score, 2.0))
    hhvc = (gid <= 1) | (in3 & (s3.argsort(1).argsort(1) < k3[:, None]))
    # c/v/v: cosine share of the 20 coarse positions
    inc = gid <= 1
    kc = Mo.cosine_count(torch.tensor(20.0, device=device), u)
    sc = torch.where(inc, score, torch.full_like(score, 2.0))
    up = inc & (sc.argsort(1).argsort(1) < kc[:, None])
    sel_h = r < p_hhvc
    sel_u = (r >= p_hhvc) & (r < p_hhvc + p_up)
    mask = torch.where(sel_h[:, None], hhvc, torch.where(sel_u[:, None], up, mask))
    kind = torch.where(sel_h, 3, torch.where(sel_u, 4, kind))
    return mask, kind


def flat_masks(B, device):
    u = torch.rand(B, device=device)
    k = Mo.cosine_count(torch.full((B,), float(Mo.N_TOK), device=device), u)
    return torch.rand(B, Mo.N_TOK, device=device).argsort(1).argsort(1) < k[:, None]


def r_masks(B, device, p_all=0.5):
    """realization masks of the S arms: all 340 hidden w.p. p_all, else train_masks."""
    m, _ = Mo.train_masks(B, device)
    allh = torch.rand(B, device=device) < p_all
    return torch.where(allh[:, None], torch.ones_like(m), m)


# ------------------------------------------------------------------------------------------------------- VQ
class LatVQ(nn.Module):
    """cosine EMA codebook for the 20 latent tokens (as models.GroupVQ for one group), dead-code restart.
    Fix 2026-12-26 (CPU toy test, before any GPU run): with the tokenizer's restart rule (threshold 1e-3, a restarted
    code's count reset to 1.0, so ~690 unused steps before a restart) the posterior's features, nearly identical at
    initialization, all mapped to ONE code and the latent carried nothing (toy posterior gain 0.000). Here a new or
    restarted code starts with count CS0 = 0.05 and is restarted once its count falls below 0.01 (~160 unused steps), so
    the codebook keeps tracking the encoder's features as they separate."""
    CS0 = 0.05
    # Second fix (same toy test): with quantization from step 0 the encoder's features stay identical across examples
    # (cos 1.0000) and the generator learns to ignore the latent (posterior collapse). As the tokenizers do (train_tok2
    # vq_warm), the latent is continuous for the first WARM training steps (the encoder learns to carry information),
    # then the codebook is initialized from the encoder's features and quantization starts.
    WARM = 1500           # 20% of the 7,500 steps of a 240k-video run (on the toy data the continuous posterior
                          # separated two futures only after ~150 steps with every row's realization hidden; with the
                          # arm's mask mix, 37.5% of rows, that is ~400 steps)

    def __init__(self, dc=32, n=V, decay=0.99, eps=1e-5, beta=0.25, restart=0.01):
        super().__init__()
        self.n, self.dc, self.decay, self.eps, self.beta, self.restart = n, dc, decay, eps, beta, restart
        self.register_buffer("cb", torch.randn(n, dc))
        self.register_buffer("cs", torch.ones(n))
        self.register_buffer("w", torch.randn(n, dc))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))       # training forwards seen (checkpointed)

    @property
    def on(self):
        return bool(self.initialized)

    @torch.no_grad()
    def _update(self, f, idx):
        f = f.reshape(-1, self.dc).float()
        if not bool(self.initialized):
            src = F.normalize(f[torch.randint(0, len(f), (self.n,), device=f.device)] + 0.05 * torch.randn(self.n, self.dc, device=f.device), dim=-1)
            self.cb.copy_(src); self.w.copy_(src * self.CS0); self.cs.fill_(self.CS0); self.initialized.fill_(True)
            return
        oh = F.one_hot(idx.reshape(-1), self.n).float()
        self.cs.mul_(self.decay).add_(oh.sum(0), alpha=1 - self.decay)
        self.w.mul_(self.decay).add_(oh.T @ f, alpha=1 - self.decay)
        tot = self.cs.sum()
        sm = (self.cs + self.eps) / (tot + self.n * self.eps) * tot
        self.cb.copy_(F.normalize(self.w / sm[:, None], dim=-1))
        dead = self.cs < self.restart
        nd = int(dead.sum())
        if nd:
            src = F.normalize(f[torch.randint(0, len(f), (nd,), device=f.device)] + 0.01 * torch.randn(nd, self.dc, device=f.device), dim=-1)
            self.cb[dead], self.w[dead], self.cs[dead] = src, src * self.CS0, self.CS0

    def forward(self, z):
        z = F.normalize(z.float(), dim=-1)
        if self.training and not bool(self.initialized):
            self.steps += 1
            if int(self.steps) <= self.WARM:                               # continuous warm-up (no quantization)
                return z, z.new_zeros(()), torch.full(z.shape[:-1], -1, dtype=torch.long, device=z.device)
            self._update(z.detach(), None)
        d2 = (z.detach() ** 2).sum(-1, keepdim=True) + (self.cb ** 2).sum(-1) - 2 * z.detach() @ self.cb.T
        idx = d2.argmin(-1)
        if self.training:
            self._update(z.detach(), idx)
        zq = self.cb[idx]
        commit = self.beta * F.mse_loss(z, zq.detach())
        return z + (zq - z).detach(), commit, idx


class PosteriorEnc(nn.Module):
    """posterior latent l = Q(Enc(codes, ctx)): 20 queries cross-attend to the 340 true codes; the context enters as a
    pooled summary added to the queries. (Design fix 2026-12-26, CPU toy test, before any GPU run: with the 320 context
    tokens in the attention memory and near-identical 0.02-scale queries, the attention output was dominated by parts
    common to all examples, the features of different futures had cosine 1.0000 and the latent stayed unused.)"""

    def __init__(self, d=192, heads=4, layers=2, dc=32, d_lat=64):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(V, d) for _ in range(4)])
        self.cpos = nn.Parameter(torch.randn(Mo.N_TOK, d) * 0.02)
        self.ctx_proj = nn.Linear(d_lat, d)
        self.q = nn.Parameter(torch.randn(N_S, d))
        self.blocks = nn.ModuleList([Mo.XBlock(d, heads) for _ in range(layers)])
        self.n = nn.LayerNorm(d)
        self.to_c = nn.Linear(d, dc)
        self.vq = LatVQ(dc)

    def forward(self, ctx, codes):
        B = codes.shape[0]
        c = ctx.permute(0, 2, 3, 4, 1).reshape(B, 320, -1).float()
        mem = torch.cat([self.emb[g](codes[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]) for g in range(4)], 1) + self.cpos
        x = self.q[None] + self.ctx_proj(c.mean(1))[:, None]
        for b in self.blocks:
            x = b(x, mem)
        return self.vq(self.to_c(self.n(x)))          # zq (STE; continuous during warm-up), commit, idx


class AOGenS(Mo.AOGen):
    """AOGen + 20 shared tokens. Construction order: AOGen's parameters first (so for a given torch seed they are
    initialized exactly as G-HIER's), then the S-specific ones."""

    def __init__(self, kind, dc=32, **kw):
        super().__init__(**kw)
        assert kind in ("lat", "noise", "naive")
        self.kind = kind
        D = self.ctx_type.shape[0]
        self.s_pos = nn.Parameter(torch.randn(N_S, D) * 0.02)
        self.s_type = nn.Parameter(torch.zeros(D))
        self.s_mask = nn.Parameter(torch.randn(D) * 0.02)
        if kind == "lat":
            self.post = PosteriorEnc(dc=dc)
            self.from_c = nn.Linear(dc, D)
            self.s_head = nn.Linear(D, V)
        else:
            self.s_emb = nn.Embedding(V, D)

    def s_embed_ids(self, s):
        """(B, 20) ids -> (B, 20, D) S input embeddings (lat: codebook vectors; noise: embedding table)."""
        if self.kind == "lat":
            return self.from_c(self.post.vq.cb[s])
        return self.s_emb(s)

    def forward_s(self, ctx, codes, mask, s_vec, s_hidden):
        """s_vec (B, 20, D) S input embeddings for visible S, s_hidden (B, 20) bool. -> code logits (B, 340, V),
        S logits (B, 20, V) (lat only, else None)."""
        B = codes.shape[0]
        c = ctx.permute(0, 2, 3, 4, 1).reshape(B, 320, -1)
        x_ctx = self.ctx_proj(c) + self.pos(self.ctx_coords) + self.ctx_type
        x_s = torch.where(s_hidden[..., None], self.s_mask.to(s_vec.dtype).expand_as(s_vec), s_vec) + self.s_pos + self.s_type
        inp = torch.where(mask, torch.full_like(codes, self.MASK), codes)
        x_c = torch.cat([self.emb[g](inp[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]) for g in range(4)], 1) + self.group_emb[self.gid] + self.index_emb
        h, _ = self.tf(torch.cat([x_ctx, x_s.to(x_ctx.dtype), x_c], 1))
        hc = h[:, 320 + N_S:]
        lc = torch.cat([self.heads[g](hc[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]) for g in range(4)], 1)
        ls = self.s_head(h[:, 320:320 + N_S]) if self.kind == "lat" else None
        return lc, ls


# ------------------------------------------------------------------------------------------------------- losses
def ce_masked_per_example(lg, tgt, mask):
    """(B,) mean CE over masked positions of each example."""
    ce = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view(tgt.shape)
    m = mask.float()
    return (ce * m).sum(1) / m.sum(1).clamp_min(1)


def step_loss(gen, ctx, codes, K=4, compute=None, prior_share=0.25, prior_grad=True, return_parts=False):
    """one training batch for kind lat / noise / naive. -> loss, stats dict. compute: dict accumulating compute units
    (1 unit = one forward of the batch; a backward = 2 units). prior_share (added 2026-12-27 for PPL-2's G-LAT-40 arm;
    the default 0.25 is the Study 3 value and leaves every existing run's computation unchanged).
    prior_grad (added 2026-12-28 for PPL-3, study3/ppl3/PROTOCOL_PPL3.md; default True = every existing run): False
    stops the gradient of the VISIBLE plan inputs of prior rows at the posterior encoder (their forward value, the STE
    code vector, is unchanged; from_c and the generator still receive the prior CE's gradient). return_parts: also
    return the loss terms (pathway tests)."""
    B, dev = codes.shape[0], codes.device
    mask = r_masks(B, dev)
    inp = Mo.corrupt(codes, mask)
    st = {}
    if gen.kind == "lat":
        zq, commit, idx = gen.post(ctx, codes)
        s_vec = gen.from_c(zq)
        prior = torch.rand(B, device=dev) < prior_share
        u = torch.rand(B, device=dev)
        ks = Mo.cosine_count(torch.tensor(float(N_S), device=dev), u)
        s_hid = (torch.rand(B, N_S, device=dev).argsort(1).argsort(1) < ks[:, None]) & prior[:, None]
        mask = torch.where(prior[:, None], torch.ones_like(mask), mask)
        inp = torch.where(prior[:, None], codes, inp)
        if not prior_grad:                                              # PPL-3: prior rows' visible inputs detached
            s_vec = torch.where(prior[:, None, None], gen.from_c(zq.detach()), s_vec)
        lc, ls = gen.forward_s(ctx, inp, mask, s_vec, s_hid)
        r_sel = mask & ~prior[:, None]
        loss_r = F.cross_entropy(lc[r_sel].float(), codes[r_sel]) if r_sel.any() else lc.sum() * 0
        if not gen.post.vq.on:                                          # warm-up: no discrete latent to predict;
            s_hid = torch.zeros_like(s_hid)                             # the prior is trained once quantization starts
        loss_s = F.cross_entropy(ls[s_hid].float(), idx[s_hid]) if s_hid.any() else ls.sum() * 0
        loss = loss_r + loss_s + commit
        st = dict(loss_r=loss_r.item(), loss_s=loss_s.item(), commit=float(commit), live_latent=int((gen.post.vq.cs > 0.1).sum()))
        if compute is not None:
            compute["units"] = compute.get("units", 0.0) + 3.0
        if return_parts:
            return loss, st, dict(real=loss_r, prior=loss_s, commit=commit)
        return loss, st
    s_hid = torch.zeros(B, N_S, dtype=torch.bool, device=dev)
    if gen.kind == "naive" or K == 1:
        nu = torch.randint(0, V, (B, N_S), device=dev)
        lc, _ = gen.forward_s(ctx, inp, mask, gen.s_embed_ids(nu), s_hid)
        loss = F.cross_entropy(lc[mask].float(), codes[mask])
        if compute is not None:
            compute["units"] = compute.get("units", 0.0) + 3.0
        return loss, dict(loss_r=loss.item())
    # min-of-K: same mask, same corrupted input, same targets for every candidate
    nus = torch.randint(0, V, (K, B, N_S), device=dev)
    with torch.no_grad():
        per = torch.stack([ce_masked_per_example(gen.forward_s(ctx, inp, mask, gen.s_embed_ids(nus[k]), s_hid)[0], codes, mask)
                           for k in range(K)])                       # K, B
    best = per.argmin(0)
    nu = nus[best, torch.arange(B, device=dev)]
    lc, _ = gen.forward_s(ctx, inp, mask, gen.s_embed_ids(nu), s_hid)
    loss = F.cross_entropy(lc[mask].float(), codes[mask])
    if compute is not None:
        compute["units"] = compute.get("units", 0.0) + K + 3.0
    return loss, dict(loss_r=loss.item(), minK_gap=float((per.mean(0) - per.min(0).values).mean()),
                      minK_best_share=torch.bincount(best, minlength=K).float().div(B).tolist())
