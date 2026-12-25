"""Controlled sampling for Study 2 (prereg/S2.md sections 1, 3.2, 5.1).

Every random choice is a deterministic function of a key (stage seed, context index, group or round, pass, tag), with one
torch.Generator per row, so it does not depend on batch composition, on the arm, or on what other conditions ran:
  - the order inside a group (forward sampler),
  - the Gumbel noise of each pass (draws are Gumbel-max: argmax(logits / T + G)),
  - H9 coarse blocks and fine subsets.
Regenerating level j with the same seed therefore reproduces the draft's level j exactly when its inputs are unchanged.
"""
import math
import torch

import s2common as C  # noqa: F401
import models as Mo

TAG_ORDER, TAG_NOISE, TAG_BLOCK, TAG_FINE, TAG_GROUP = 1, 2, 3, 4, 5


def key(seed, cid, a, b, tag):
    return ((((int(seed) * 1_000_003 + int(cid)) * 1_009 + int(a)) * 1_013 + int(b)) * 17 + tag) % (2 ** 62)


def keyed(ids, seed, a, b, tag, shape, device, kind="rand"):
    """(B, *shape) uniforms (or a permutation if kind == 'perm', shape = (n,)), one generator per row."""
    out = []
    for cid in ids.tolist():
        g = torch.Generator(device=device).manual_seed(key(seed, cid, a, b, tag))
        out.append(torch.randperm(shape[0], generator=g, device=device) if kind == "perm"
                   else torch.rand(shape, generator=g, device=device))
    return torch.stack(out)


class CSampler:
    def __init__(self, gen, ctx, ids, seed, temperature=1.0):
        self.gen, self.ctx, self.ids, self.seed, self.t = gen, ctx, ids, seed, temperature
        self.B, self.dev = ctx.shape[0], ctx.device
        self.passes = 0
        self.gid = Mo.GROUP_OF.to(self.dev)

    @torch.no_grad()
    def logits(self, codes, mask):
        self.passes += 1
        with torch.autocast("cuda", dtype=torch.float16):
            return self.gen(self.ctx, codes, mask).float()

    def gumbel_draw(self, lg, sel, a, b):
        """Draw at positions sel (B, 340) bool from logits lg (B, 340, V); noise keyed (seed, id, a, b) over all 340
        positions (only the selected ones are used)."""
        u = keyed(self.ids, self.seed, a, b, TAG_NOISE, (Mo.N_TOK, Mo.VOCAB), self.dev).clamp_(1e-20, 1 - 1e-7)
        if self.t <= 0:
            d = lg.argmax(-1)
        else:
            d = (lg / self.t - torch.log(-torch.log(u))).argmax(-1)
        return d

    def forward(self, s, codes=None, mask=None, groups=range(4), hide=None):
        """s passes per group, coarse to fine, keyed order and noise. hide (B, 340) bool: positions kept hidden (MASK) in
        every pass and never drawn (the 'masked' prefix condition; B_fine's G0-G2)."""
        if codes is None:
            codes = torch.zeros(self.B, Mo.N_TOK, dtype=torch.long, device=self.dev)
            mask = torch.ones(self.B, Mo.N_TOK, dtype=torch.bool, device=self.dev)
        mask = mask.clone()
        for g in groups:
            n = Mo.GROUPS[g]
            order = keyed(self.ids, self.seed, g, 0, TAG_ORDER, (n,), self.dev, kind="perm")
            done = 0
            for j in range(1, s + 1):
                upto = n if j == s else min(n - (s - j), max(done + 1, int(round(n * (1 - math.cos(math.pi / 2 * j / s))))))
                pick = torch.zeros(self.B, Mo.N_TOK, dtype=torch.bool, device=self.dev)
                pick[:, Mo.OFFS[g]:Mo.OFFS[g + 1]].scatter_(1, order[:, done:upto], True)
                m = mask if hide is None else (mask | hide)
                lg = self.logits(codes, m)
                codes = torch.where(pick, self.gumbel_draw(lg, pick, 100 * s + g, j), codes)
                mask = mask & ~pick
                done = upto
        return codes, mask

    def first_level_probs(self, codes, g, hide=None):
        """log-probabilities of group g under the forward-pattern conditional (groups >= g hidden; `hide` also hidden)."""
        m = (self.gid >= g)[None].expand(self.B, -1)
        if hide is not None:
            m = m | hide
        return self.logits(codes, m)[:, Mo.OFFS[g]:Mo.OFFS[g + 1]].log_softmax(-1)


def regenerate(gen, ctx, ids, seed, prefix_codes, k, levels, base_codes, hide_prefix=False, s=1):
    """Codes with groups <= k taken from prefix_codes, the groups in `levels` regenerated in order (fwd, s passes each,
    the same keyed order / noise as a draft with this seed), every other group taken from base_codes.
    hide_prefix: the prefix is hidden from the generator during regeneration (the 'masked' condition)."""
    gid = Mo.GROUP_OF.to(ctx.device)
    S_ = CSampler(gen, ctx, ids, seed)
    codes = torch.where((gid <= k)[None], prefix_codes, base_codes)
    regen = torch.zeros_like(gid, dtype=torch.bool)
    for j in levels:
        regen |= gid == j
    mask = regen[None].expand(len(ctx), -1).clone()
    hide = (gid <= k)[None].expand(len(ctx), -1) if hide_prefix else None
    codes, _ = S_.forward(s, codes, mask, groups=levels, hide=hide)
    return codes
