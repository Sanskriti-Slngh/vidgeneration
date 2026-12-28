"""PPL-2 models and training losses (PROTOCOL_PPL2.md §2). Existing models (latent_gen.AOGenS, models.AOGen) unchanged.

CatGenS   G-LAT's generator (AOGen + 20 plan slots S between the 320 context and 340 code tokens) with a CATEGORICAL
          posterior instead of the cosine VQ. One class serves the four 2 x 2 arms; the factors are loss options:
            A (encoder-side predictability pressure)  beta > 0
            B (nested dropout of plan slots)           nd = True
          Parameters and their construction order do not depend on (beta, nd): for a given torch seed C0, CA, CB, CAB
          start from identical weights.
DPrior    the Stage I dedicated prior: a separate transformer of the generator's size over [context (320), plan (20)],
          trained only to predict the FROZEN G-LAT posterior's plan codes.

Posterior (revision 2026-12-27, before the protocol and before any outcome; the CPU/GPU smoke record is in
PROTOCOL_PPL2.md §2.6): revision 1 put a free logits head on the encoder. Smoke (C0, seed 40, 500 steps): the posterior
collapsed to ONE code per slot for every video (max prob 0.99, 11 live codes, batch MI 0.000, posterior gain 0.000):
the straight-through gradient through a 1,024-way softmax sharpened every example onto the same codes, the failure
G-LAT's own VQ showed in its toy test. Revision 2 is G-LAT's posterior made stochastic: the same encoder
(latent_gen.PosteriorEnc: 20 queries, cross-attention over the true codes, pooled context; 32-d normalized feature f_j),
the same continuous warm-up (WARM = 1,500 steps: the realizer sees from_c(f_j) directly, no prior loss, as G-LAT) and the
same EMA cosine codebook cb (1,024 x 32; initialized from the features at the end of the warm-up; EMA updates with the
sampled codes; dead-code restarts: latent_gen.LatVQ). After the warm-up the plan code is SAMPLED:
    q_j(k) = 0.99 softmax_k(kappa * cos(f_j, cb_k)) + 0.01 / V,  kappa = exp(log_kappa) learned (init 10)
so argmax q = G-LAT's VQ code, and kappa sets how deterministic the assignment is.

Loss of the categorical arms (step_loss_cat), per batch (B rows, each a prior row w.p. PRIOR_SHARE = 0.40), after warm-up:

  posterior  k_j ~ q_j, y_j = onehot(k_j), straight-through y~_j = y_j + q_j - sg(q_j); code vector e_j = from_c(y~_j @ cb)
  inputs     posterior rows: plan slot j = from_c(y~_j @ cb)                         -> gradient reaches Enc and kappa (ST)
             prior rows:     visible slot j = from_c(cb[k_j]) (hard, no ST)          -> NO gradient reaches Enc
             hidden slot  = s_mask; prior rows: hidden set H = a cosine share of 20 slots in random order;
             posterior rows: no slot hidden, except under B (nested dropout, below)
  L_real     mean CE of the masked code tokens of posterior rows (as G-LAT)          grads: generator, from_c, Enc, kappa
  L_commit   0.25 * mean ||f_j - sg cb[k_j]||^2 (G-LAT's commitment term)            grads: Enc only
  L_prior    mean over prior-row hidden slots of  -sum_k sg(q_j(k)) log p_j(k | c, z_visible)
             = KL(sg q_j || p_j) + const; coefficient 1 in EVERY categorical arm      grads: generator, from_c only
  L_enc      beta * (N_S / N_TOK) * mean_j max(lambda, KLbar_j),
             KLbar_j = mean over prior rows with slot j hidden of KL(q_j || sg p_j); lambda = 1 nat (free bits per slot,
             batch-averaged); beta = 0 in C0, CB                                      grads: Enc and kappa only
             (N_S / N_TOK = 20 / 340 makes beta = 1 the ELBO weighting: a nat of plan rate costs as much as a nat of
             realization code length, both per token of their own sequence.)
  total      L_real + L_commit + L_prior + L_enc
  warm-up    (steps <= 1,500, every arm) plan slot j = from_c(f_j) in every row, no L_prior / L_enc / L_commit (G-LAT)
  B          posterior rows: with prob ND_ROWS = 0.5 the row is truncated: slots m .. 19 hidden (s_mask), with
             m = min(G, 20), G ~ Geometric(ND_P = 0.114) on {1, 2, ...} (E[m] = 7.99); the other posterior rows see all 20.
             Prior rows are unaffected (also during warm-up). No other difference.
Every term is computed in every arm (identical forward / backward cost); beta only scales L_enc.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import s3common as C  # noqa: F401
import models as Mo
import latent_gen as LG
import s3sampler as SS

N_S, V = LG.N_S, LG.V
PRIOR_SHARE = 0.40
FREE_NATS = 1.0
UNIMIX = 0.01
ND_ROWS, ND_P = 0.5, 0.114
POST_SEED, POST_TAG_A = 52_001, 850          # keyed posterior sampling at evaluation (KeyDraw a = 850)
KAPPA0 = 10.0
COMMIT = 0.25


class CatCodebook(LG.LatVQ):
    """latent_gen.LatVQ's codebook state and rules (EMA, dead-code restart, continuous warm-up, init from features); the
    code is sampled from q (module docstring) instead of the argmin. `cs` (EMA usage) gives eval3's live-code count."""

    def features(self, z):
        """-> (normalized f, warm). Training: counts warm-up steps and initializes the codebook at its end (LatVQ)."""
        z = F.normalize(z.float(), dim=-1)
        if self.training and not bool(self.initialized):
            self.steps += 1
            if int(self.steps) <= self.WARM:
                return z, True
            self._update(z.detach(), None)
        return z, False


class CatPosterior(nn.Module):
    """latent_gen.PosteriorEnc's encoder (identical layers) + CatCodebook + a learned inverse temperature."""

    def __init__(self, d=192, heads=4, layers=2, dc=32, d_lat=64):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(V, d) for _ in range(4)])
        self.cpos = nn.Parameter(torch.randn(Mo.N_TOK, d) * 0.02)
        self.ctx_proj = nn.Linear(d_lat, d)
        self.q = nn.Parameter(torch.randn(N_S, d))
        self.blocks = nn.ModuleList([Mo.XBlock(d, heads) for _ in range(layers)])
        self.n = nn.LayerNorm(d)
        self.to_c = nn.Linear(d, dc)
        self.log_kappa = nn.Parameter(torch.tensor(math.log(KAPPA0)))
        self.vq = CatCodebook(dc)

    def raw(self, ctx, codes):
        B = codes.shape[0]
        c = ctx.permute(0, 2, 3, 4, 1).reshape(B, 320, -1).float()
        mem = torch.cat([self.emb[g](codes[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]) for g in range(4)], 1) + self.cpos
        x = self.q[None] + self.ctx_proj(c.mean(1))[:, None]
        for b in self.blocks:
            x = b(x, mem)
        return self.to_c(self.n(x))

    def logits_of(self, f, cb=None):
        cb = self.vq.cb if cb is None else cb
        return self.log_kappa.exp() * (f.float() @ cb.T)

    @staticmethod
    def probs(a):
        return (1 - UNIMIX) * a.softmax(-1) + UNIMIX / V

    def q_of(self, ctx, codes):
        """(eval) posterior distribution q (B, 20, V)."""
        f = F.normalize(self.raw(ctx, codes).float(), dim=-1)
        return self.probs(self.logits_of(f))

    @torch.no_grad()
    def sample_keyed(self, ctx, codes, ids, seed=POST_SEED):
        """evaluation posterior plan: a keyed draw k_j ~ q_j (Gumbel-max on log q, per-row key (seed, id))."""
        q = self.q_of(ctx, codes)
        return SS.KeyDraw(ids, seed, ctx.device).gumbel(q.log(), POST_TAG_A, 0), q

    def forward(self, ctx, codes):
        """eval3 / f2 interface (zq, commit, idx): idx = keyed posterior draw with ids 0..B-1 (callers that need
        row-stable keys use sample_keyed with explicit ids)."""
        ids = torch.arange(codes.shape[0], device=codes.device)
        k, q = self.sample_keyed(ctx, codes, ids)
        return q, q.new_zeros(()), k


class CatGenS(Mo.AOGen):
    """AOGen + 20 plan slots with a categorical posterior. AOGen's parameters are constructed first (as AOGenS)."""

    def __init__(self, d_post=192, dc=32, **kw):
        super().__init__(**kw)
        self.kind = "cat"
        D = self.ctx_type.shape[0]
        self.s_pos = nn.Parameter(torch.randn(N_S, D) * 0.02)
        self.s_type = nn.Parameter(torch.zeros(D))
        self.s_mask = nn.Parameter(torch.randn(D) * 0.02)
        self.post = CatPosterior(d=d_post, dc=dc)
        self.from_c = nn.Linear(dc, D)
        self.s_head = nn.Linear(D, V)

    def s_embed_ids(self, s):
        """plan ids -> slot inputs: from_c(cb[s]) (G-LAT's input map)."""
        return self.from_c(self.post.vq.cb[s])

    def forward_s(self, ctx, codes, mask, s_vec, s_hidden):
        """as latent_gen.AOGenS.forward_s (identical computation)."""
        B = codes.shape[0]
        c = ctx.permute(0, 2, 3, 4, 1).reshape(B, 320, -1)
        x_ctx = self.ctx_proj(c) + self.pos(self.ctx_coords) + self.ctx_type
        x_s = torch.where(s_hidden[..., None], self.s_mask.to(s_vec.dtype).expand_as(s_vec), s_vec) + self.s_pos + self.s_type
        inp = torch.where(mask, torch.full_like(codes, self.MASK), codes)
        x_c = torch.cat([self.emb[g](inp[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]) for g in range(4)], 1) + self.group_emb[self.gid] + self.index_emb
        h, _ = self.tf(torch.cat([x_ctx, x_s.to(x_ctx.dtype), x_c], 1))
        hc = h[:, 320 + N_S:]
        lc = torch.cat([self.heads[g](hc[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]) for g in range(4)], 1)
        return lc, self.s_head(h[:, 320:320 + N_S])


def nd_truncation(B, device):
    """(B,) number of visible leading slots m = min(G, 20), G ~ Geometric(ND_P) on {1, 2, ...}."""
    u = torch.rand(B, device=device).clamp_min(1e-12)
    return (torch.floor(torch.log(u) / math.log(1 - ND_P)) + 1).clamp(1, N_S).long()


def nd_mean():
    return sum((1 - ND_P) ** k for k in range(N_S))           # E[min(G, 20)] = sum_{k<20} P(G > k)


def step_loss_cat(gen, ctx, codes, beta=0.0, nd=False, compute=None, terms=("real", "commit", "prior", "enc"), return_parts=False,
                  prior_grad=False):
    """one training batch of a categorical arm (module docstring). terms: which loss terms enter the returned total (the
    gradient-pathway tests back-propagate one term at a time; training always uses all four).
    prior_grad (added 2026-12-28 for PPL-3, study3/ppl3/PROTOCOL_PPL3.md; default False = every PPL-2 run): True OPENS
    the straight-through path of the visible plan inputs of prior rows: their forward value stays exactly from_c(cb[k])
    (cb[k] + (a - sg a) with a = y~ @ cb, a - sg a == 0), their gradient is the posterior rows' straight-through
    gradient, so L_prior reaches the encoder and kappa as G-LAT's prior CE reaches its VQ encoder. Targets stay sg(q)."""
    B, dev = codes.shape[0], codes.device
    mask = LG.r_masks(B, dev)
    inp = Mo.corrupt(codes, mask)
    f, warm = gen.post.vq.features(gen.post.raw(ctx, codes))          # B, 20, 32 normalized
    prior = torch.rand(B, device=dev) < PRIOR_SHARE
    u = torch.rand(B, device=dev)
    ks = Mo.cosine_count(torch.tensor(float(N_S), device=dev), u)
    s_hid = (torch.rand(B, N_S, device=dev).argsort(1).argsort(1) < ks[:, None]) & prior[:, None]
    if warm:                                                          # G-LAT's warm-up: no discrete latent yet
        s_hid = torch.zeros_like(s_hid)
    hid = s_hid
    if nd:
        trunc = (torch.rand(B, device=dev) < ND_ROWS) & ~prior
        m = nd_truncation(B, dev)
        hid = hid | (trunc[:, None] & (torch.arange(N_S, device=dev)[None] >= m[:, None]))
    zero = f.sum() * 0
    if warm:
        s_vec = gen.from_c(f)
        q = k = None
    else:
        cb = gen.post.vq.cb.clone()       # snapshot: the EMA update below changes the buffer in place before backward
        q = gen.post.probs(gen.post.logits_of(f, cb))                 # B, 20, V
        k = torch.multinomial(q.detach().reshape(-1, V), 1).view(B, N_S)
        y = F.one_hot(k, V).to(q.dtype)
        y_st = y + q - q.detach()
        a_st = y_st @ cb
        vec_st = gen.from_c(a_st)                                     # posterior rows: straight-through
        if prior_grad:                                                # PPL-3: prior rows, same value, ST gradient
            vec_hard = gen.from_c(cb[k] + (a_st - a_st.detach()))
        else:
            vec_hard = gen.from_c(cb[k])                              # prior rows: hard, no path to the encoder
        s_vec = torch.where(prior[:, None, None], vec_hard.to(vec_st.dtype), vec_st)
    mask = torch.where(prior[:, None], torch.ones_like(mask), mask)
    inp = torch.where(prior[:, None], codes, inp)
    lc, ls = gen.forward_s(ctx, inp, mask, s_vec, hid)
    r_sel = mask & ~prior[:, None]
    loss_r = F.cross_entropy(lc[r_sel].float(), codes[r_sel]) if r_sel.any() else lc.sum() * 0
    if warm or not s_hid.any():
        loss_c = COMMIT * F.mse_loss(f, cb[k].detach()) if not warm else zero
        loss_p, loss_e = ls.sum() * 0, zero
        klbar = None
    else:
        loss_c = COMMIT * F.mse_loss(f, cb[k].detach())
        lp = ls.float().log_softmax(-1)
        ce_tok = -(q.detach() * lp).sum(-1)                          # B, 20  (L_prior integrand)
        kl_tok = (q * (q.log() - lp.detach())).sum(-1)               # B, 20  (L_enc integrand: grad to q only)
        loss_p = ce_tok[s_hid].mean()
        n_j = s_hid.sum(0)
        have = n_j > 0
        klbar = (kl_tok * s_hid).sum(0)[have] / n_j[have]
        loss_e = beta * (N_S / Mo.N_TOK) * torch.clamp(klbar, min=FREE_NATS).mean()
    parts = dict(real=loss_r, commit=loss_c, prior=loss_p, enc=loss_e)
    loss = sum(parts[t] for t in terms)
    if gen.training and not warm:
        gen.post.vq._update(f.detach(), k)                            # EMA codebook (LatVQ rule) with the sampled codes
    with torch.no_grad():
        st = dict(loss_r=loss_r.item(), warm=bool(warm), kappa=float(gen.post.log_kappa.exp()), live_latent=int((gen.post.vq.cs > 0.1).sum()),
                  nd_hidden_share=float(((hid & ~s_hid).sum(1).float() / N_S)[~prior].mean()) if (~prior).any() else 0.0)
        if q is not None:
            ent = -(q * q.log()).sum(-1)
            qbar = q.mean(0)
            st.update(mi_batch=float((-(qbar * qbar.log()).sum(-1) - ent.mean(0)).mean()), q_entropy=float(ent.mean()),
                      q_maxp=float(q.max(-1).values.mean()), loss_prior=float(loss_p), loss_commit=float(loss_c), loss_enc=float(loss_e))
            if klbar is not None:
                st.update(rate_nats=float(klbar.mean()), rate_fb_share=float((klbar < FREE_NATS).float().mean()))
    if compute is not None:
        compute["units"] = compute.get("units", 0.0) + 3.0
    if return_parts:
        return loss, st, parts
    return loss, st


# ------------------------------------------------------------------------------------------------ Stage I prior
class DPrior(nn.Module):
    """dedicated prior p(l | context): [context latent tokens (320), plan slots (20)] through a transformer of the
    generator's size (D 320, 8 layers, 8 heads); the plan slots are code embeddings (V + 1 with a mask id)."""
    MASK = V

    def __init__(self, D=320, layers=8, heads=8, d_lat=64):
        super().__init__()
        self.pos = Mo.FourierPos(D)
        self.register_buffer("ctx_coords", Mo.grid_coords(5, 8, 8, t0=-0.5, t_span=0.5), persistent=False)
        self.ctx_proj = nn.Linear(d_lat, D)
        self.ctx_type = nn.Parameter(torch.zeros(D))
        self.s_emb = nn.Embedding(V + 1, D)
        self.s_pos = nn.Parameter(torch.randn(N_S, D) * 0.02)
        self.s_type = nn.Parameter(torch.zeros(D))
        self.tf = Mo.Transformer(D, layers, heads)
        self.head = nn.Linear(D, V)

    def forward(self, ctx, s, s_hidden):
        B = s.shape[0]
        c = ctx.permute(0, 2, 3, 4, 1).reshape(B, 320, -1)
        x_ctx = self.ctx_proj(c) + self.pos(self.ctx_coords) + self.ctx_type
        x_s = self.s_emb(torch.where(s_hidden, torch.full_like(s, self.MASK), s)) + self.s_pos + self.s_type
        h, _ = self.tf(torch.cat([x_ctx, x_s.to(x_ctx.dtype)], 1))
        return self.head(h[:, 320:])


@torch.no_grad()
def glat_targets(glat, ctx, codes):
    """frozen G-LAT posterior plan (VQ argmin), computed in fp32 outside autocast as every G-LAT evaluation does."""
    with torch.autocast("cuda", enabled=False):
        return glat.post(ctx.float(), codes)[2]


def step_loss_dprior(dp, glat, ctx, codes, compute=None):
    B, dev = codes.shape[0], codes.device
    idx = glat_targets(glat, ctx, codes)
    u = torch.rand(B, device=dev)
    ks = Mo.cosine_count(torch.tensor(float(N_S), device=dev), u)
    hid = torch.rand(B, N_S, device=dev).argsort(1).argsort(1) < ks[:, None]
    lg = dp(ctx, idx, hid)
    loss = F.cross_entropy(lg[hid].float(), idx[hid])
    if compute is not None:
        compute["units"] = compute.get("units", 0.0) + 3.0 * 340 / 680     # sequence 340 vs the generator's 680
    return loss, dict(loss_s=loss.item())
