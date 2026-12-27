"""Study 3 follow-up F1 (exploratory; PROTOCOL_F1.md): G-LAT realization order x commitment schedule, frozen checkpoints.

G-LAT (s3sampler.draw_S / draw_R, arm "lat") draws its 20 learned latent tokens S in 4 passes (1 + 3 + 5 + 11), then
realizes all 340 visual tokens in 4 passes in an R-keyed random order with the cosine counts (26, 74, 110, 130).
This module changes ONLY the realization (draw_R) and keeps everything else of the existing sampler:

  order    random  the existing R-keyed permutation kd.perm(340) (exactly s3sampler.draw_R's `order`)
           c2f     the SAME permutation restricted to each visual group, groups in coarse-to-fine order
                   (G0, G1, G2, G3): positions within a group are committed in the order they have in the random
                   permutation, so condition pairs share their within-group randomness
  schedule cosine  (26, 74, 110, 130) = s3sampler.cosine_counts(340, 4) (existing); in c2f a pass may cross a group
                   boundary (pass 1: G0 + G1 + 6 of G2; pass 2: 58 of G2 + 16 of G3; passes 3, 4: G3)
           group   (4, 16, 64, 256): with c2f each pass realizes exactly one visual group

Unchanged: weights, tokenizer, contexts, S = s3sampler.draw_S (the same S keys and seed, hence the identical sampled
latent per paired example), 4 S passes + 4 realization passes = 8 generator calls, the keyed Gumbel draws (tag 902,
pass index j + 1: the same per-pass noise field in every condition), temperature 1, batch 256, fp16 autocast.

  COND 1 random + cosine  (= the existing G-LAT sampler; reproduced bit-for-bit, tests)
       2 c2f    + cosine
       3 random + group
       4 c2f    + group
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import s3common as C  # noqa: E402,F401
import models as Mo  # noqa: E402
import latent_gen as LG  # noqa: E402
import s3sampler as SS  # noqa: E402

COSINE = SS.cosine_counts(Mo.N_TOK, 4)          # (26, 74, 110, 130)
GROUP = tuple(Mo.GROUPS)                         # (4, 16, 64, 256)
COND = {1: ("random", "cosine"), 2: ("c2f", "cosine"), 3: ("random", "group"), 4: ("c2f", "group")}
TAG_R = 902                                      # s3sampler.draw_R's Gumbel tag for arm lat
assert COSINE == (26, 74, 110, 130) and sum(COSINE) == sum(GROUP) == Mo.N_TOK


def counts_of(sched):
    return COSINE if sched == "cosine" else GROUP


def realization_order(kd, order_kind):
    """(B, 340) commit order. random: kd.perm(340) exactly as s3sampler.draw_R; c2f: that permutation's ranks, groups
    first (a stable sort by (group, rank))."""
    rk = kd.perm(Mo.N_TOK)
    if order_kind == "random":
        return rk
    B, dev = rk.shape[0], rk.device
    rank = torch.empty_like(rk)
    rank.scatter_(1, rk, torch.arange(Mo.N_TOK, device=dev).expand(B, -1))     # rank of each position
    key = Mo.GROUP_OF.to(dev)[None].long() * 1000 + rank
    return key.argsort(1)


@torch.no_grad()
def draw_R_variant(gen, ctx, ids, r_seed, st, order_kind, sched, counter=None):
    """realize a lat draw_S state; returns codes (B, 340). counter: dict, counts generator calls and commits."""
    dev = ctx.device
    codes, mask = st["codes"].clone(), st["mask"].clone()
    kd = SS.KeyDraw(ids, r_seed, dev)
    s_vec = gen.s_embed_ids(st["s"])
    s_hid = torch.zeros(st["s"].shape, dtype=torch.bool, device=dev)
    order = realization_order(kd, order_kind)
    counts = counts_of(sched)
    if counter is not None:
        committed = torch.zeros(codes.shape, dtype=torch.long, device=dev)
        done = 0
        for c in counts:
            committed.scatter_add_(1, order[:, done:done + c], torch.ones_like(order[:, done:done + c]))
            done += c
        counter["commits_exactly_once"] = counter.get("commits_exactly_once", True) and bool((committed == 1).all())
    codes, mask = SS._commit_positions(gen, ctx, codes, mask, order, counts, kd, TAG_R, s_vec, s_hid)
    assert not bool(mask.any()), "a visual token was left uncommitted"
    return codes


def sample_variant(gen, ctx, ids, s_seed, r_seed, r_ids=None, cond=1, counter=None, s_override=None):
    """as s3sampler.sample(gen, "lat", ...) with the realization of condition `cond`. s_override (B, 20) replaces the
    sampled latent (follow-up F1 Phase 3 diagnostic only: posterior ORACLE / shuffled posterior)."""
    o, sch = COND[cond]
    if s_override is None:
        st = SS.draw_S(gen, "lat", ctx, ids, s_seed)
    else:
        B = ctx.shape[0]
        st = dict(codes=torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=ctx.device),
                  mask=torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=ctx.device), s=s_override, passes=0)
    codes = draw_R_variant(gen, ctx, ids if r_ids is None else r_ids, r_seed, st, o, sch, counter)
    return codes, st


class CallCounter:
    """wraps gen.forward_s to count generator calls (one call = one generator pass over the batch)."""

    def __init__(self, gen):
        self.gen, self.n = gen, 0
        self._orig = gen.forward_s

        def wrapped(*a, **k):
            self.n += 1
            return self._orig(*a, **k)
        gen.forward_s = wrapped

    def restore(self):
        self.gen.forward_s = self._orig


# ---------------------------------------------------------------------------------------- training-mask support
def p_cos_count(n, k):
    """P(models.cosine_count(n, u) == k), u ~ U(0, 1): ceil(cos(u pi / 2) n) clamped to [1, n]."""
    n, k = int(n), int(k)
    if not 1 <= k <= n:
        return 0.0
    hi = 1.0 if k == 1 else (2 / math.pi) * math.acos((k - 1) / n)     # cos(u pi/2) n <= k - 1  <=>  u >= ...
    lo = (2 / math.pi) * math.acos(min(1.0, k / n))
    return max(0.0, hi - lo)


def log_hypergeom(v, h):
    """log P(per-group hidden counts v | total hidden h, uniform subset of the 340 positions)."""
    lc = lambda n, k: math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return sum(lc(n, x) for n, x in zip(Mo.GROUPS, v)) - lc(Mo.N_TOK, h)


def train_prob(v):
    """probability that one G-LAT realization-loss example (posterior row: S visible) has per-group hidden counts
    v = (h0, h1, h2, h3), under latent_gen.r_masks (p_all 0.5) + models.train_masks (50% forward / 35% any-order /
    15% single group). Within a group, hidden positions are uniform given the counts in both training and sampling,
    so the count vector characterizes the mask distribution. Returns dict by family."""
    G = Mo.GROUPS
    v = tuple(int(x) for x in v)
    h = sum(v)
    out = dict(all_hidden=0.5 if v == tuple(G) else 0.0)
    fwd = 0.0
    for g in range(4):
        if all(v[j] == 0 for j in range(g)) and all(v[j] == G[j] for j in range(g + 1, 4)):
            fwd += 0.25 * p_cos_count(G[g], v[g])
    out["forward"] = 0.5 * 0.5 * fwd
    out["any_order"] = 0.5 * 0.35 * p_cos_count(Mo.N_TOK, h) * math.exp(log_hypergeom(v, h)) if h >= 1 else 0.0
    sg = 0.0
    for g in range(4):
        if all(v[j] == 0 for j in range(4) if j != g):
            sg += 0.25 * p_cos_count(G[g], v[g])
    out["single_group"] = 0.5 * 0.15 * sg
    out["total"] = sum(out.values())
    return out


def state_vectors(order_kind, sched, n_mc=20000, seed=0):
    """per-group hidden-count vectors of the states seen by realization passes 1..4 (the mask BEFORE each pass).
    c2f states are deterministic; random-order states are sampled (n_mc permutations)."""
    counts = counts_of(sched)
    gid = Mo.GROUP_OF
    states = []
    if order_kind == "c2f":
        done = 0
        for c in counts:
            vis = done
            v = []
            for g, n in enumerate(Mo.GROUPS):
                lo = Mo.OFFS[g]
                v.append(n - max(0, min(n, vis - lo)))
            states.append([tuple(v)])
            done += c
        return states
    g = torch.Generator().manual_seed(seed)
    perms = torch.rand(n_mc, Mo.N_TOK, generator=g).argsort(1)
    done = 0
    for c in counts:
        vis = torch.zeros(n_mc, Mo.N_TOK, dtype=torch.bool)
        if done:
            vis.scatter_(1, perms[:, :done], True)
        hid = ~vis
        v = torch.stack([hid[:, gid == k].sum(1) for k in range(4)], 1)
        states.append([tuple(int(x) for x in row) for row in v])
        done += c
    return states


def support_report(n_train_rows=180_000, n_mc=20000):
    """per condition and realization pass: the training probability of the state's exact count vector (mean over
    sampled states), its family, the expected number of G-LAT realization-loss examples with exactly that count
    vector (240k videos x 75% posterior rows = 180k), and a smoothed version: the probability of a training mask of
    the SAME family whose hidden fraction (of the group for forward, of all 340 for any-order) is within +-0.05 of
    the state's."""
    rep = {}
    for cond, (o, sch) in COND.items():
        sv = state_vectors(o, sch, n_mc=n_mc)
        passes = []
        for j, vs in enumerate(sv):
            probs = [train_prob(v) for v in vs]
            tot = [p["total"] for p in probs]
            fam = {k: float(sum(p[k] for p in probs) / len(probs)) for k in ("all_hidden", "forward", "any_order", "single_group")}
            v0 = vs[0]
            h = sum(v0)
            if o == "random" or j == 0:
                f0 = h / Mo.N_TOK
                near = 0.5 * 0.35 * sum(p_cos_count(Mo.N_TOK, k) for k in range(1, Mo.N_TOK + 1) if abs(k / Mo.N_TOK - f0) <= 0.05)
                near_family = "any_order"
                if j == 0:
                    near += 0.5
                    near_family = "all_hidden + any_order"
            else:
                g = next(k for k in range(4) if v0[k] > 0)
                f0 = v0[g] / Mo.GROUPS[g]
                near = 0.5 * 0.5 * 0.25 * sum(p_cos_count(Mo.GROUPS[g], k) for k in range(1, Mo.GROUPS[g] + 1)
                                              if abs(k / Mo.GROUPS[g] - f0) <= 0.05)
                near_family = f"forward (g = {g})"
            mean_p = float(sum(tot) / len(tot))
            passes.append(dict(pass_=j + 1, example_hidden_counts=list(v0), hidden_total=int(h),
                               p_exact_count_vector=mean_p, expected_train_examples_exact=round(mean_p * n_train_rows, 2),
                               family_share_of_exact=fam, p_same_family_hidden_fraction_within_005=near,
                               expected_train_examples_similar=round(near * n_train_rows, 1), similar_family=near_family,
                               zero_support_share=float(sum(t == 0 for t in tot) / len(tot))))
        rep[f"C{cond} {o}+{sch}"] = passes
    return rep
