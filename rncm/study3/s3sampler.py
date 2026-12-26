"""Keyed samplers for Study 3 (MECHANISM.md 3.3-3.4). The shared early variable S and the realization R use SEPARATE keys
(s_seed, r_seed): every random choice of S (order, Gumbel noise, nu) is a function of (s_seed, context id), every choice
of R of (r_seed, context id), so
  nested design   S keys p = 1..16, R keys unique per (p, f): every sample is an independent draw given the context,
                  and samples sharing p share exactly S;
  coupled design  (a, alpha), (a, beta), (b, alpha), (b, beta): only S noise or only R noise changes.
Every arm uses 8 generator passes (fwd2-matched):
  hier / mask  S = G0 u G1 (CSampler.forward(2) on groups 0, 1: 1 + 3 + 5 + 11 tokens), R = G2, G3 (19 + 45 + 75 + 181)
  flat         S = the first 20 positions of an S-keyed random order (1 + 3 + 5 + 11), R = the other 320 in an R-keyed
               order (19 + 45 + 75 + 181): G-HIER's commitment counts without the coarse-first order
  lat          S = l: 4 passes over the 20 latent positions (1 + 3 + 5 + 11), R = all 340 code positions in 4 passes
               (26 + 74 + 110 + 130, the cosine schedule), R-keyed random order
  noise/naive  S = nu (uniform, S-keyed; no pass), R = all 340 positions in 8 passes (cosine schedule)
"""
import math
import torch

import s3common as C  # noqa: F401
import models as Mo
from csampler import CSampler, keyed, TAG_ORDER, TAG_NOISE
import latent_gen as LG

TAG_NU = 6
S_COUNTS = (1, 3, 5, 11)          # cumulative 1, 4, 9, 20: G-HIER's G0 / G1 passes
R_COUNTS_HIER = (19, 45, 75, 181)  # G2 / G3 passes


def cosine_counts(n, s):
    """per-pass commit counts of CSampler's schedule for n tokens in s passes."""
    out, done = [], 0
    for j in range(1, s + 1):
        upto = n if j == s else min(n - (s - j), max(done + 1, int(round(n * (1 - math.cos(math.pi / 2 * j / s))))))
        out.append(upto - done)
        done = upto
    return tuple(out)


class KeyDraw:
    def __init__(self, ids, seed, dev):
        self.ids, self.seed, self.dev = ids, seed, dev

    def gumbel(self, lg, a, b, T=1.0):
        u = keyed(self.ids, self.seed, a, b, TAG_NOISE, tuple(lg.shape[1:]), self.dev).clamp_(1e-20, 1 - 1e-7)
        return (lg.float() / T - torch.log(-torch.log(u))).argmax(-1)

    def perm(self, n, a=0):
        return keyed(self.ids, self.seed, a, 0, TAG_ORDER, (n,), self.dev, kind="perm")

    def nu(self):
        u = keyed(self.ids, self.seed, 0, 0, TAG_NU, (LG.N_S,), self.dev)
        return (u * LG.V).long().clamp_(0, LG.V - 1)


def _logits(gen, ctx, codes, mask, s=None, s_hid=None):
    with torch.autocast("cuda", dtype=torch.float16):
        if s is None:
            return gen(ctx, codes, mask).float(), None
        lc, ls = gen.forward_s(ctx, codes, mask, s, s_hid)
        return lc.float(), (ls.float() if ls is not None else None)


def _commit_positions(gen, ctx, codes, mask, order, counts, kd, tag_a, s_vec=None, s_hid=None, start=0):
    """commit order[:, start + ...] in len(counts) passes (one generator pass each); keyed Gumbel draws."""
    B = codes.shape[0]
    done = start
    for j, c in enumerate(counts):
        pick = torch.zeros(B, Mo.N_TOK, dtype=torch.bool, device=codes.device)
        pick.scatter_(1, order[:, done:done + c], True)
        lc, _ = _logits(gen, ctx, codes, mask, s_vec, s_hid)
        codes = torch.where(pick, kd.gumbel(lc, tag_a, j + 1), codes)
        mask = mask & ~pick
        done += c
    return codes, mask


@torch.no_grad()
def draw_S(gen, arm, ctx, ids, s_seed):
    """-> state dict: codes (B, 340), mask (B, 340), s (B, 20) ids or None. Also the S passes used."""
    B, dev = ctx.shape[0], ctx.device
    codes = torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=dev)
    mask = torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=dev)
    kd = KeyDraw(ids, s_seed, dev)
    if arm in ("hier", "mask"):
        codes, mask = CSampler(gen, ctx, ids, s_seed).forward(2, codes, mask, groups=(0, 1))
        return dict(codes=codes, mask=mask, s=None, passes=4)
    if arm == "flat":
        order = kd.perm(Mo.N_TOK)
        codes, mask = _commit_positions(gen, ctx, codes, mask, order, S_COUNTS, kd, 900)
        return dict(codes=codes, mask=mask, s=None, passes=4, s_pos=order[:, :20])
    if arm == "lat":
        s = torch.zeros(B, LG.N_S, dtype=torch.long, device=dev)
        hid = torch.ones(B, LG.N_S, dtype=torch.bool, device=dev)
        order = kd.perm(LG.N_S, a=7)
        done = 0
        for j, c in enumerate(S_COUNTS):
            pick = torch.zeros(B, LG.N_S, dtype=torch.bool, device=dev)
            pick.scatter_(1, order[:, done:done + c], True)
            _, ls = _logits(gen, ctx, codes, mask, gen.s_embed_ids(s), hid)
            s = torch.where(pick, kd.gumbel(ls, 800, j + 1), s)
            hid = hid & ~pick
            done += c
        return dict(codes=codes, mask=mask, s=s, passes=4)
    if arm in ("noise", "naive"):
        return dict(codes=codes, mask=mask, s=kd.nu(), passes=0)
    raise ValueError(arm)


@torch.no_grad()
def draw_R(gen, arm, ctx, ids, r_seed, st):
    """complete a draw_S state with R keyed by r_seed -> codes (B, 340)."""
    dev = ctx.device
    codes, mask = st["codes"].clone(), st["mask"].clone()
    if arm in ("hier", "mask"):
        codes, _ = CSampler(gen, ctx, ids, r_seed).forward(2, codes, mask, groups=(2, 3))
        return codes
    kd = KeyDraw(ids, r_seed, dev)
    if arm == "flat":
        # remaining positions in an R-keyed order: sort the S positions to the front, then R-keyed ranks
        B = codes.shape[0]
        rk = kd.perm(Mo.N_TOK).float()
        key = torch.where(mask, rk, torch.full_like(rk, -1.0))        # committed (S) first
        order = key.argsort(1)
        codes, _ = _commit_positions(gen, ctx, codes, mask, order, R_COUNTS_HIER, kd, 901, start=20)
        return codes
    s_vec = gen.s_embed_ids(st["s"])
    s_hid = torch.zeros(st["s"].shape, dtype=torch.bool, device=dev)
    order = kd.perm(Mo.N_TOK)
    counts = cosine_counts(Mo.N_TOK, 4 if arm == "lat" else 8)
    codes, _ = _commit_positions(gen, ctx, codes, mask, order, counts, kd, 902, s_vec, s_hid)
    return codes


def sample(gen, arm, ctx, ids, s_seed, r_seed, r_ids=None):
    """ids: per-row key ids of S; r_ids (default ids): per-row key ids of R. Rows that share an S id (and s_seed) share S
    exactly; a row's draws never depend on the other rows of the batch (keyed per row)."""
    st = draw_S(gen, arm, ctx, ids, s_seed)
    return draw_R(gen, arm, ctx, ids if r_ids is None else r_ids, r_seed, st), st


@torch.no_grad()
def first_r_logprobs(gen, arm, ctx, ids, s_seed):
    """log-probabilities of the FIRST realization pass after an S draw (pathway check, G6): (B, n_pos, V) over the
    positions that pass would commit (hier/mask: G2; flat: the 320 R positions; S arms: all 340)."""
    st = draw_S(gen, arm, ctx, ids, s_seed)
    if arm in ("lat", "noise", "naive"):
        lc, _ = _logits(gen, ctx, st["codes"], st["mask"], gen.s_embed_ids(st["s"]), torch.zeros(st["s"].shape, dtype=torch.bool, device=ctx.device))
        return lc.log_softmax(-1)
    lc, _ = _logits(gen, ctx, st["codes"], st["mask"])
    sel = (Mo.GROUP_OF.to(ctx.device) == 2) if arm in ("hier", "mask") else None
    if sel is not None:
        return lc[:, sel].log_softmax(-1)
    return lc.log_softmax(-1)        # flat: KL is averaged over hidden positions by the caller (mask)


def mean_token_kl(lp_a, lp_b):
    return (lp_a.exp() * (lp_a - lp_b)).sum(-1).mean(-1)
