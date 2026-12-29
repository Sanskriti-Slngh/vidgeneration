"""PPL-4 model change (PROTOCOL_PPL4.md §2): G-LAT-40's blocked-path VQ plan latent (PPL-3 LAT40SG) with two factors.

  code selection   argmin  the nearest code (LatVQ, unchanged)
                   sample  a draw k ~ q,  q = (1 - UNIMIX) softmax(KAPPA * cos(f, cb)) + UNIMIX / V
                           (catgen's posterior distribution, with KAPPA FIXED: §2.2); argmax q = the argmin code
  prior target     hard    CE against the selected code id (LatVQ / G-LAT)
                   soft    -sum_k sg(q(k)) log p(k | c, z_vis)  (catgen's target, detached)

Everything else is LAT40SG's, line for line:
- the encoder, the 1,500-step continuous warm-up and codebook initialization;
- the cosine EMA codebook, updated INSIDE the forward pass with the ARGMIN assignment in every cell (LatVQ._update);
- the selected code's vector read AFTER that update (LatVQ timing);
- the commitment 0.25 ||f - sg cb[argmin]||^2;
- the identity straight-through estimator z + sg(cb[k] - z);
- the prior path blocked (prior rows' visible inputs from_c(sg(.)));
- 40% prior rows, masks, data, optimizer and budget.

Training draws (sample cells) use KEYED Gumbel noise (s3sampler.keyed; seed TRAIN_KEY + model seed, row id =
n_fwd * B + row, n_fwd a checkpointed buffer counting quantized training forwards). They never touch the global torch
RNG, so masks, prior-row choices and dead-code restarts draw from the same stream as in the argmin cells. Evaluation
draws use catgen's keys (POST_SEED 52_001, tag 850, row-stable ids) exactly as C0's evaluation.
q is computed from the PRE-update distances that also give the argmin (so argmax q == argmin exactly). The vector of
the selected code is read after the in-forward update, as LatVQ reads cb[idx].
"""
import os, sys
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p4common as Q  # noqa: E402,F401
import latent_gen as LG  # noqa: E402
import catgen as CG  # noqa: E402
import s3sampler as SS  # noqa: E402
import models as Mo  # noqa: E402

N_S, V = LG.N_S, LG.V
UNIMIX = CG.UNIMIX                                  # 0.01, catgen's
KAPPA = 18.6        # FIXED (§2.2): mean of C0's learned kappa at the end of training, s40 19.30 / s41 17.87 (PPL-2 logs);
                    # the identity STE gives kappa no gradient, so it cannot be learned without changing the estimator
TRAIN_KEY = 61_000  # + model seed; distinct from every evaluation seed
TAG_TRAIN = 851
POST_SEED, POST_TAG_A = CG.POST_SEED, CG.POST_TAG_A


class SelVQ(LG.LatVQ):
    """LatVQ + code-selection / target options (module docstring). Installed on an existing LatVQ (install()) so that
    model construction, and therefore initialization, is exactly LAT40SG's."""
    select = "argmin"
    target = "hard"
    kappa = KAPPA
    key_seed = TRAIN_KEY

    def q_from_d2(self, d2):
        # unit vectors: cos = 1 - d2 / 2; softmax(kappa * cos) == softmax(-kappa * d2 / 2)
        return (1 - UNIMIX) * (-0.5 * self.kappa * d2.float()).softmax(-1) + UNIMIX / V

    def forward(self, z, ids=None):
        z = F.normalize(z.float(), dim=-1)
        self.last = None
        if self.training and not bool(self.initialized):
            self.steps += 1
            if int(self.steps) <= self.WARM:                               # continuous warm-up (no quantization)
                return z, z.new_zeros(()), torch.full(z.shape[:-1], -1, dtype=torch.long, device=z.device)
            self._update(z.detach(), None)
        d2 = (z.detach() ** 2).sum(-1, keepdim=True) + (self.cb ** 2).sum(-1) - 2 * z.detach() @ self.cb.T
        idx = d2.argmin(-1)
        need_q = self.select == "sample" or (self.training and self.target == "soft") or not self.training
        q = self.q_from_d2(d2) if need_q else None
        if self.training:
            self._update(z.detach(), idx)                                  # EMA with the ARGMIN codes, every cell
        if self.select == "sample":
            B = z.shape[0]
            if self.training:
                rid = self.n_fwd * B + torch.arange(B, device=z.device)
                k = SS.KeyDraw(rid, self.key_seed, z.device).gumbel(q.log(), TAG_TRAIN, 0)
                self.n_fwd += 1
            else:
                rid = torch.arange(B, device=z.device) if ids is None else ids
                k = SS.KeyDraw(rid, POST_SEED, z.device).gumbel(q.log(), POST_TAG_A, 0)
        else:
            k = idx
        zq = self.cb[k]                                                    # post-update vector (LatVQ timing)
        commit = self.beta * F.mse_loss(z, self.cb[idx].detach())         # argmin commitment (LatVQ)
        self.last = dict(q=None if q is None else q.detach(), idx_nn=idx, k=k)
        return z + (zq - z).detach(), commit, k


def install(gen, select, target, seed):
    """turn gen.post.vq (a LatVQ) into a SelVQ in place. No parameter, no RNG draw; one buffer n_fwd (a counter)."""
    assert select in ("argmin", "sample") and target in ("hard", "soft")
    vq = gen.post.vq
    assert type(vq) is LG.LatVQ or isinstance(vq, SelVQ)
    vq.__class__ = SelVQ
    vq.select, vq.target, vq.kappa, vq.key_seed = select, target, KAPPA, TRAIN_KEY + int(seed)
    if "n_fwd" not in dict(vq.named_buffers()):
        vq.register_buffer("n_fwd", torch.zeros((), dtype=torch.long, device=vq.cb.device))
    gen.p4_cell = (select, target)
    return gen


def step_loss_p4(gen, ctx, codes, compute=None, prior_share=0.40, return_parts=False):
    """LAT40SG's training batch (latent_gen.step_loss, kind lat, prior_grad=False, prior_share 0.40), with the selected
    code from SelVQ and the prior target of the cell. Lines identical to latent_gen.step_loss unless marked [P4]."""
    vq = gen.post.vq
    B, dev = codes.shape[0], codes.device
    mask = LG.r_masks(B, dev)
    inp = Mo.corrupt(codes, mask)
    zq, commit, idx = gen.post(ctx, codes)
    s_vec = gen.from_c(zq)
    prior = torch.rand(B, device=dev) < prior_share
    u = torch.rand(B, device=dev)
    ks = Mo.cosine_count(torch.tensor(float(N_S), device=dev), u)
    s_hid = (torch.rand(B, N_S, device=dev).argsort(1).argsort(1) < ks[:, None]) & prior[:, None]
    mask = torch.where(prior[:, None], torch.ones_like(mask), mask)
    inp = torch.where(prior[:, None], codes, inp)
    s_vec = torch.where(prior[:, None, None], gen.from_c(zq.detach()), s_vec)       # blocked path (PPL-3 LAT40SG)
    lc, ls = gen.forward_s(ctx, inp, mask, s_vec, s_hid)
    r_sel = mask & ~prior[:, None]
    loss_r = F.cross_entropy(lc[r_sel].float(), codes[r_sel]) if r_sel.any() else lc.sum() * 0
    if not vq.on:
        s_hid = torch.zeros_like(s_hid)
    if vq.target == "soft" and vq.on and s_hid.any():                               # [P4] soft target sg(q)
        q = vq.last["q"]
        loss_s = -(q[s_hid] * ls[s_hid].float().log_softmax(-1)).sum(-1).mean()
    else:
        loss_s = F.cross_entropy(ls[s_hid].float(), idx[s_hid]) if s_hid.any() else ls.sum() * 0
    loss = loss_r + loss_s + commit
    st = dict(loss_r=loss_r.item(), loss_s=loss_s.item(), commit=float(commit), live_latent=int((vq.cs > 0.1).sum()))
    if vq.on and vq.last is not None and vq.last["q"] is not None:                  # [P4] posterior statistics
        q = vq.last["q"]
        st.update(q_entropy=float(-(q * q.log()).sum(-1).mean()), q_maxp=float(q.max(-1).values.mean()),
                  sel_eq_argmin=float((vq.last["k"] == vq.last["idx_nn"]).float().mean()))
    if compute is not None:
        compute["units"] = compute.get("units", 0.0) + 3.0
    if return_parts:
        return loss, st, dict(real=loss_r, prior=loss_s, commit=commit)
    return loss, st


@torch.no_grad()
def posterior_plan(gen, ctx, codes, ids):
    """evaluation posterior plan (ORACLE / VALID / ctxuse) of a PPL-4 cell: argmin cells the fp32 argmin (as LAT40SG);
    sample cells a keyed draw with row-stable ids (catgen's keys, as C0)."""
    with torch.autocast("cuda", enabled=False):
        return gen.post.vq(gen.post.to_c(gen.post.n(_enc(gen.post, ctx.float(), codes))), ids=ids)[2]


def _enc(post, ctx, codes):
    """PosteriorEnc.forward up to (not including) to_c / n (its body, unchanged)."""
    B = codes.shape[0]
    c = ctx.permute(0, 2, 3, 4, 1).reshape(B, 320, -1).float()
    mem = torch.cat([post.emb[g](codes[:, Mo.OFFS[g]:Mo.OFFS[g + 1]]) for g in range(4)], 1) + post.cpos
    x = post.q[None] + post.ctx_proj(c.mean(1))[:, None]
    for b in post.blocks:
        x = b(x, mem)
    return x


@torch.no_grad()
def posterior_q(gen, ctx, codes):
    """(eval) q (B, 20, V) at KAPPA and the argmin codes."""
    with torch.autocast("cuda", enabled=False):
        gen.post.vq(gen.post.to_c(gen.post.n(_enc(gen.post, ctx.float(), codes))))
    return gen.post.vq.last["q"], gen.post.vq.last["idx_nn"]
