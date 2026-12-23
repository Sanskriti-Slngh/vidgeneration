"""RevNCM: the original NCMGenerator (ncm_mac/src/generators.py, unchanged) plus one learned revision pass over levels 0..M.

Revision pass (DESIGN_v2 section 3): tokens of levels 0..M; level k's input is Linear(area_down(Z_k, grid_k)) + level_emb[k] + pos_k + rev_emb.
  full : Z_k = whole draft (levels 0..M); every revise token attends to the prefix and all revise tokens.
  blind: Z_k = draft truncated after level k; level k attends to the prefix and levels 0..k only (block-causal).
Output rule: levels in RANDOM -> most likely code (discrete); other levels -> soft (expected code vector).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import paths  # noqa: F401
from common import no_amp, sample_logits
from generators import NCMGenerator

M = 4                 # revise levels 0..M
RANDOM = (0, 1, 2)    # levels drawn at random in the draft (the rest are soft decisions)


class RevNCM(NCMGenerator):
    def __init__(self, levels, vocab, **kw):
        super().__init__(levels, vocab, **kw)
        self.rev_emb = nn.Parameter(torch.zeros(self.level_emb.shape[1]))
        self.M = M
        self.rlens = self.lens[:M + 1]
        self.R = sum(self.rlens)
        self.roff = [sum(self.rlens[:k]) for k in range(M + 1)]

    # ---- revision pass ---------------------------------------------------------------------------------------------
    def rev_segments(self, mode, with_prefix):
        """Attention segments. Keys are always indexed [prefix (P) | revise tokens (R)]; queries are [prefix | revise] when
        with_prefix (training), else only the revise tokens (generation, prefix keys/values passed as `past`)."""
        P, q0 = self.P, (self.P if with_prefix else 0)
        segs = [(0, P, [(0, P)], None)] if with_prefix else []
        if mode == "full":
            segs.append((q0, q0 + self.R, [(0, P + self.R)], None))
        elif mode == "blind":
            for k in range(M + 1):
                a = q0 + self.roff[k]
                segs.append((a, a + self.rlens[k], [(0, P + self.roff[k] + self.rlens[k])], None))
        else:
            raise ValueError(mode)
        return segs

    def rev_dense_mask(self, mode):
        """(P+R, P+R) boolean mask equivalent to rev_segments(mode, True) (for tests)."""
        N = self.P + self.R
        m = torch.zeros(N, N, dtype=torch.bool)
        for a, b, ranges, _ in self.rev_segments(mode, True):
            for x, y in ranges:
                m[a:b, x:y] = True
        return m

    def rev_inputs(self, tok, contribs, mode):
        """contribs: list of M+1 full-resolution draft contributions (B, d, T, H, W), fp32."""
        xs, cum = [], None
        total = sum(contribs) if mode == "full" else None
        for k in range(M + 1):
            cum = contribs[k] if cum is None else cum + contribs[k]
            z = total if mode == "full" else cum
            with no_amp():
                g = tok.vq.to_level_grid(z, k)
            xs.append(self.in_proj(g) + self.level_emb[k] + self.pos(getattr(self, f"coords_{k}")) + self.rev_emb)
        return torch.cat(xs, 1)

    def rev_logits(self, tok, contribs, mode, z_ctx=None, pkv=None):
        """Revise logits per level 0..M. Training path: z_ctx given (prefix in the sequence). Generation path: pkv given."""
        x = self.rev_inputs(tok, contribs, mode)
        if pkv is None:
            h, _ = self.tf(torch.cat([self.prefix(z_ctx, self.pos), x], 1), segments=self.rev_segments(mode, True))
            h = h[:, self.P:]
        else:
            h, _ = self.tf(x, past=pkv, segments=self.rev_segments(mode, False))
        return [self.heads[k](h[:, a:a + n]).float() for k, (a, n) in enumerate(zip(self.roff, self.rlens))]

    def rev_loss(self, tok, z_ctx, contribs, targets, mode):
        logits = self.rev_logits(tok, contribs, mode, z_ctx=z_ctx)
        tot, wsum, ces, accs = 0.0, 0.0, [], []
        for k, lg in enumerate(logits):
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), targets[k].reshape(-1))
            w = self.rlens[k] ** (1 - self.alpha)
            tot, wsum = tot + w * ce, wsum + w
            ces.append(ce.detach())
            accs.append((lg.argmax(-1) == targets[k]).float().mean().detach())
        return tot / wsum, torch.stack(ces), torch.stack(accs)

    @staticmethod
    def apply_rule(tok, logits):
        """Revised contributions and argmax codes: discrete for RANDOM levels, soft for the others."""
        contribs, codes = [], []
        with no_amp():
            for k, lg in enumerate(logits):
                c = lg.argmax(-1)
                soft = None if k in RANDOM else lg.float().softmax(-1) @ tok.vq.cb(k)
                contribs.append(tok.vq.embed_level(k, c, soft=soft))
                codes.append(c)
        return contribs, codes

    # ---- draft and generation --------------------------------------------------------------------------------------
    def _forward_level(self, tok, k, zhat, B, pkv, temperature, greedy=False, want_amax=False):
        """One forward NCM pass, exactly as NCMGenerator.generate with random_levels=RANDOM (same random draws).
        greedy (audit addendum, A7/A8): a RANDOM level takes the argmax instead of the draw (the draw is still made, so later random
        numbers stay aligned with the other arms)."""
        h, _ = self.tf(self.level_inputs(tok, k, zhat, B), past=pkv)
        logits = self.heads[k](h).float()
        c = sample_logits(logits, temperature)
        if greedy and k in RANDOM:
            c = logits.argmax(-1)
        soft_v = None
        if k not in RANDOM:
            with no_amp():
                soft_v = logits.float().softmax(-1) @ tok.vq.cb(k)
        with no_amp():
            contrib = tok.vq.embed_level(k, c, soft=soft_v)
        dcode = c if k in RANDOM else logits.argmax(-1)
        if want_amax:
            return contrib, c, dcode, logits.argmax(-1)
        return contrib, c, dcode

    @torch.no_grad()
    def draft(self, tok, z_ctx, temperature=1.0, pkv=None):
        """Levels 0..M -> (contribs, decision codes, pkv)."""
        contribs, dcodes, _, pkv = self.draft2(tok, z_ctx, temperature, pkv)
        return contribs, dcodes, pkv

    @torch.no_grad()
    def draft2(self, tok, z_ctx, temperature=1.0, pkv=None, greedy=False):
        """draft() plus the argmax of each level's own forward logits (audit addendum, A6)."""
        B = z_ctx.shape[0]
        if pkv is None:
            _, pkv = self.tf(self.prefix(z_ctx, self.pos))
        zhat, contribs, dcodes, amax = None, [], [], []
        for k in range(M + 1):
            contrib, _, d, a = self._forward_level(tok, k, zhat, B, pkv, temperature, greedy=greedy, want_amax=True)
            zhat = contrib if zhat is None else zhat + contrib
            contribs.append(contrib)
            dcodes.append(d)
            amax.append(a)
        return contribs, dcodes, amax, pkv

    @staticmethod
    def reencode(tok, contribs):
        """Training-free control: re-quantize the draft sum with the tokenizer's own residual quantizer (hard codes)."""
        with no_amp():
            rest = sum(contribs).float()
            out, codes = [], []
            for k in range(len(contribs)):
                idx = tok.vq._nearest(tok.vq.to_level_grid(rest, k).reshape(-1, tok.vq.d), tok.vq.cb(k)).view(rest.shape[0], -1)
                c = tok.vq.embed_level(k, idx)
                rest = rest - c
                out.append(c)
                codes.append(idx)
        return out, codes

    @torch.no_grad()
    def generate_rev(self, tok, z_ctx, mode="off", temperature=1.0):
        """mode: off (plain NCM, 8 passes) | full | blind (9 passes) | reencode.
        Audit addendum: argmax_redecide (A6: the drawn codes of RANDOM levels replaced afterwards by the argmax of the draft's own logits,
        levels 3-4 unchanged, no new information, 8 passes) | greedy (A7/A8: coherent greedy cascade, RANDOM levels decoded by argmax
        while drafting so every later level is generated from the greedy decisions, 8 passes). Returns (zhat, info)."""
        B = z_ctx.shape[0]
        contribs, dcodes, amax, pkv = self.draft2(tok, z_ctx, temperature, greedy=(mode == "greedy"))
        info = dict(draft_codes=dcodes)
        if mode == "argmax_redecide":
            with no_amp():
                contribs = [tok.vq.embed_level(k, amax[k]) if k in RANDOM else c for k, c in enumerate(contribs)]
            info["rev_codes"] = [amax[k] if k in RANDOM else dcodes[k] for k in range(M + 1)]
        elif mode == "greedy":
            pass
        elif mode in ("full", "blind"):
            contribs, rcodes = self.apply_rule(tok, self.rev_logits(tok, contribs, mode, pkv=pkv))
            info["rev_codes"] = rcodes
        elif mode == "reencode":
            contribs, rcodes = self.reencode(tok, contribs)
            info["rev_codes"] = rcodes
        elif mode != "off":
            raise ValueError(mode)
        zhat = sum(contribs[1:], contribs[0])
        for k in range(M + 1, self.K):
            contrib, _, _ = self._forward_level(tok, k, zhat, B, pkv, temperature)
            zhat = zhat + contrib
        return zhat, info


def load_rev(path, tok, dev, init_only=False):
    """Load a RevNCM from a gen.pt. init_only: a plain NCM checkpoint (rev_emb missing, stays zero)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    a = ck["cfg"]
    g = RevNCM(tok.vq.levels, tok.vq.vocab, D=a["D"], n_layer=a["layers"], n_head=a["heads"], alpha=a["alpha"],
               corrupt=not a.get("no_corrupt", False))
    res = g.load_state_dict(ck["state"], strict=False)
    if init_only:
        assert res.missing_keys == ["rev_emb"] and not res.unexpected_keys, res
    else:
        assert not res.missing_keys and not res.unexpected_keys, res
    return g.to(dev), res
