"""HRC inference with keyed randomness (study2/csampler.keyed: every draw a function of (seed, row id, pass, tag), so it is
independent of batch composition and of which other conditions ran).

Ancestral sampling, 8 generator passes per sample (G-FLAT: 8 passes of 660 tokens; HRC: 8 passes of 684 tokens):
  z1   2 passes, counts cosine_counts(8, 2)  = (2, 6),  order kd.perm(8, a=11),  Gumbel tag (820, pass)
  z2   2 passes, counts cosine_counts(16, 2) = (5, 11), order kd.perm(16, a=12), Gumbel tag (821, pass), z1 visible
  v    4 passes, counts cosine_counts(340, 4) = (26, 74, 110, 130) (the PPL plan arms' C1 realization), order
       kd.perm(340), Gumbel tag (902, pass), with the plan's visible slots
Plan and realization use separate key seeds (plan: s_seed, realization: r_seed), as every Study 3 / PPL arm.
Posterior (ORACLE) plans: z1 = keyed Gumbel draw from q(z1 | c, v) (tag 850), z2 from q(z2 | c, v, z1) (tag 851).
Revision is not implemented in the primary sampler (disabled; PROTOCOL_HRC.md §1)."""
import contextlib
import torch
import torch.nn.functional as F

import hrc_common as H  # noqa: F401
import models as Mo
import s3sampler as SS
import hrc_model as HM

Z1_COUNTS = SS.cosine_counts(HM.K1, 2)
Z2_COUNTS = SS.cosine_counts(HM.K2, 2)
V_COUNTS = SS.cosine_counts(Mo.N_TOK, 4)
TAG_Z1, TAG_Z2, TAG_V, TAG_Q1, TAG_Q2 = 820, 821, 902, 850, 851
assert Z1_COUNTS == (2, 6) and Z2_COUNTS == (5, 11) and V_COUNTS == (26, 74, 110, 130)


def _ac(dev):
    return torch.autocast("cuda", dtype=torch.float16) if dev.type == "cuda" else contextlib.nullcontext()


class Calls:
    """counts generator / encoder forwards (compute accounting and tests)."""
    def __init__(self):
        self.m = 0
        self.e = 0


CALLS = Calls()


@torch.no_grad()
def logits(model, ctx, v, v_mask, z1, z1_hid, z2, z2_hid):
    """z1, z2 long ids (hidden slots may hold any value)."""
    CALLS.m += 1
    with _ac(ctx.device):
        lv, l1, l2 = model.forward_hrc(ctx, v, v_mask, model.embed_z(0, z1), z1_hid, model.embed_z(1, z2), z2_hid)
    return lv.float(), l1.float(), l2.float()


def empty_plan(B, dev):
    z1 = torch.zeros(B, HM.K1, dtype=torch.long, device=dev)
    z2 = torch.zeros(B, HM.K2, dtype=torch.long, device=dev)
    return z1, torch.ones_like(z1, dtype=torch.bool), z2, torch.ones_like(z2, dtype=torch.bool)


@torch.no_grad()
def prior_plan(model, ctx, ids, s_seed, T=1.0, z1_fixed=None):
    """-> z1 (B, K1), z2 (B, K2) from the model's own prior (4 passes; 2 if z1_fixed is given)."""
    B, dev = ctx.shape[0], ctx.device
    kd = SS.KeyDraw(ids, s_seed, dev)
    v = torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=dev)
    vm = torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=dev)
    z1, h1, z2, h2 = empty_plan(B, dev)
    if z1_fixed is None:
        o1 = kd.perm(HM.K1, a=11)
        done = 0
        for j, c in enumerate(Z1_COUNTS):
            pk = torch.zeros(B, HM.K1, dtype=torch.bool, device=dev); pk.scatter_(1, o1[:, done:done + c], True)
            _, l1, _ = logits(model, ctx, v, vm, z1, h1, z2, h2)
            z1 = torch.where(pk, kd.gumbel(l1, TAG_Z1, j + 1, T=T), z1); h1 = h1 & ~pk; done += c
    else:
        z1, h1 = z1_fixed, torch.zeros_like(h1)
    o2 = kd.perm(HM.K2, a=12)
    done = 0
    for j, c in enumerate(Z2_COUNTS):
        pk = torch.zeros(B, HM.K2, dtype=torch.bool, device=dev); pk.scatter_(1, o2[:, done:done + c], True)
        _, _, l2 = logits(model, ctx, v, vm, z1, h1, z2, h2)
        z2 = torch.where(pk, kd.gumbel(l2, TAG_Z2, j + 1, T=T), z2); h2 = h2 & ~pk; done += c
    return z1, z2


@torch.no_grad()
def posterior_plan(model, ctx, codes, ids, seed):
    """keyed draws from q(z1 | c, v), then q(z2 | c, v, z1); fp32. -> z1, z2, lq1, lq2."""
    B, dev = ctx.shape[0], ctx.device
    kd = SS.KeyDraw(ids, seed, dev)
    CALLS.e += 1
    with torch.autocast("cuda", enabled=False):
        lq1, lq2, z1 = model.posterior_logits(ctx.float(), codes, draw=lambda l: kd.gumbel(l.float(), TAG_Q1, 1))
    z2 = kd.gumbel(lq2.float(), TAG_Q2, 1)
    return z1, z2, lq1.float(), lq2.float()


@torch.no_grad()
def realize(model, ctx, ids, r_seed, z1, z2, z1_hid=None, z2_hid=None, T=1.0, counts=None):
    """v given the plan (hidden slots per z*_hid; None = all visible), 4 passes (counts=None: V_COUNTS; another schedule,
    e.g. cosine_counts(340, 8), only for the evaluation-only passes diagnostic, PROTOCOL_HRC.md §11)."""
    B, dev = ctx.shape[0], ctx.device
    z1_hid = torch.zeros_like(z1, dtype=torch.bool) if z1_hid is None else z1_hid
    z2_hid = torch.zeros_like(z2, dtype=torch.bool) if z2_hid is None else z2_hid
    kd = SS.KeyDraw(ids, r_seed, dev)
    v = torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=dev)
    vm = torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=dev)
    order = kd.perm(Mo.N_TOK)
    done = 0
    for j, c in enumerate(V_COUNTS if counts is None else counts):
        pk = torch.zeros(B, Mo.N_TOK, dtype=torch.bool, device=dev); pk.scatter_(1, order[:, done:done + c], True)
        lv, _, _ = logits(model, ctx, v, vm, z1, z1_hid, z2, z2_hid)
        v = torch.where(pk, kd.gumbel(lv, TAG_V, j + 1, T=T), v); vm = vm & ~pk; done += c
    return v


@torch.no_grad()
def sample(model, ctx, ids, s_seed, r_seed, T=1.0):
    """ancestral: prior plan, then realization. -> v, z1, z2."""
    z1, z2 = prior_plan(model, ctx, ids, s_seed, T=T)
    return realize(model, ctx, ids, r_seed, z1, z2), z1, z2


@torch.no_grad()
def random_codes(ids, seed, K, C, dev, tag=870):
    """keyed uniform codes (randomized-level conditions)."""
    u = SS.keyed(ids, seed, 0, K, tag, (K,), dev)
    return (u * C).long().clamp_(0, C - 1)


@torch.no_grad()
def plan_logprobs(model, ctx, z1, z2, z1_hid, z2_hid):
    """log-probabilities of every slot of both levels under M with the given visibility (v hidden). -> lp1, lp2."""
    B, dev = ctx.shape[0], ctx.device
    v = torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=dev)
    vm = torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=dev)
    _, l1, l2 = logits(model, ctx, v, vm, z1, z1_hid, z2, z2_hid)
    return F.log_softmax(l1, -1), F.log_softmax(l2, -1)
