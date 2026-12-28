"""PPL-2 inference: plan samplers, realization with hidden plan slots, and the hook that routes eval3's existing std /
p3 code (s3sampler.sample -> draw_S) through them (PROTOCOL_PPL2.md §4).

Every plan sampler commits the 20 plan slots in 4 passes of 1 / 3 / 5 / 11 (s3sampler.S_COUNTS) with keyed Gumbel draws
(tags 800, pass index), as the existing G-LAT sampler; it differs only in
  prior   'joint'      the generator's own prior head (G-LAT, G-LAT-40, the categorical arms)
          'dedicated'  the Stage I DPrior (realization by the frozen G-LAT)
  order   'random'     the existing S-keyed order kd.perm(20, a = 7)    (primary for every arm)
          'slot'       slot 0 first, then 1, 2, ... (the nested-dropout order; identical counts and noise tags)
  T       Gumbel temperature (1.0 primary)
(joint, random, 1.0) on G-LAT reproduces s3sampler.draw_S bit for bit (tested). The sampler's inputs are the context
latents (frames 0..4) and the plan tokens it has drawn: no input depends on frames 5..14 (tested end to end).
Realization: C1 (all 340 code positions, R-keyed random order, cosine counts 26 / 74 / 110 / 130, tag 902) = s3sampler.
draw_R's lat branch, with an optional set of HIDDEN plan slots (s_mask) for the prefix conditions."""
import torch

import s3common as C  # noqa: F401
import models as Mo
import s3sampler as SS
import latent_gen as LG

N_S = LG.N_S
_ORIG_DRAW_S = SS.draw_S


def joint_prior(gen):
    def f(ctx, s, hid):
        B, dev = ctx.shape[0], ctx.device
        codes = torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=dev)
        mask = torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=dev)
        return SS._logits(gen, ctx, codes, mask, gen.s_embed_ids(s), hid)[1]
    return f


def dedicated_prior(dp):
    def f(ctx, s, hid):
        with torch.autocast("cuda", dtype=torch.float16):
            return dp(ctx, s, hid).float()
    return f


def slot_order(B, dev):
    return torch.arange(N_S, device=dev)[None].expand(B, -1)


def order_of(kd, order, B, dev):
    if order == "random":
        return kd.perm(N_S, a=7)
    if order == "slot":
        return slot_order(B, dev)
    raise ValueError(order)


def prefix_counts(m):
    """commit counts for a plan of only m slots: S_COUNTS' cumulative schedule (1, 4, 9, 20) clipped at m."""
    out, done = [], 0
    for c in SS.S_COUNTS:
        n = min(done + c, m) - done
        if n > 0:
            out.append(n)
        done += c
    return tuple(out)


@torch.no_grad()
def draw_plan(prior_fn, ctx, ids, s_seed, order="random", T=1.0, m=N_S):
    """-> s (B, 20), hidden (B, 20): the first m slots of the order committed (m = 20: the whole plan)."""
    B, dev = ctx.shape[0], ctx.device
    kd = SS.KeyDraw(ids, s_seed, dev)
    s = torch.zeros(B, N_S, dtype=torch.long, device=dev)
    hid = torch.ones(B, N_S, dtype=torch.bool, device=dev)
    o = order_of(kd, order, B, dev)
    done = 0
    for j, c in enumerate(SS.S_COUNTS if m == N_S else prefix_counts(m)):
        pick = torch.zeros(B, N_S, dtype=torch.bool, device=dev)
        pick.scatter_(1, o[:, done:done + c], True)
        ls = prior_fn(ctx, s, hid)
        s = torch.where(pick, kd.gumbel(ls, 800, j + 1, T=T), s)
        hid = hid & ~pick
        done += c
    return s, hid


@torch.no_grad()
def realize(gen, ctx, ids, r_seed, s, s_hid=None):
    """C1 realization given plan s (B, 20) with optional hidden slots: s3sampler.draw_R(arm 'lat') when s_hid is None."""
    B, dev = ctx.shape[0], ctx.device
    codes = torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=dev)
    mask = torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=dev)
    kd = SS.KeyDraw(ids, r_seed, dev)
    s_hid = torch.zeros(s.shape, dtype=torch.bool, device=dev) if s_hid is None else s_hid
    order = kd.perm(Mo.N_TOK)
    codes, _ = SS._commit_positions(gen, ctx, codes, mask, order, SS.cosine_counts(Mo.N_TOK, 4), kd, 902, gen.s_embed_ids(s), s_hid)
    return codes


def install(prior_fn, order="random", T=1.0):
    """route s3sampler.draw_S(arm 'lat') through draw_plan (eval3.std_stage / p3_stage / pathway call it); other arms
    keep the original sampler."""
    def draw_S(gen, arm, ctx, ids, s_seed):
        if arm != "lat":
            return _ORIG_DRAW_S(gen, arm, ctx, ids, s_seed)
        s, _ = draw_plan(prior_fn, ctx, ids, s_seed, order, T)
        B, dev = ctx.shape[0], ctx.device
        return dict(codes=torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=dev),
                    mask=torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=dev), s=s, passes=4)
    SS.draw_S = draw_S


def uninstall():
    SS.draw_S = _ORIG_DRAW_S


@torch.no_grad()
def posterior_plan(gen, ctx, codes, ids):
    """ORACLE / VALID plan of a future: categorical arms a keyed posterior draw (row key = id), VQ arms the VQ argmin
    (fp32, as F1 / F2)."""
    if getattr(gen, "kind", "") == "cat":
        return gen.post.sample_keyed(ctx, codes, ids)[0]
    with torch.autocast("cuda", enabled=False):
        return gen.post(ctx.float(), codes)[2]
