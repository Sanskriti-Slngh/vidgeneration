"""Stage 2 generators over a frozen tokenizer. All share the same transformer backbone and the same
conditioning prefix: continuous (pre-quantization) latents of the 5 context frames, as NCM's
prefix-LM conditioning embeds the prompt with the frozen tokenizer encoder.

NCMGenerator  (attn='block_diagonal', within_ar=False)  -- NCM, ported from models/next_concept.py
  * level 0: learned queries (NCM's query_level0 option), attending to the prefix;
  * level k >= 1: input = Linear(area_resize(zhat^(k-1), grid_k)) + level embedding + 3D position;
  * block-diagonal attention: each level attends to the prefix and to itself only;
  * all levels trained in one pass; loss weights w_k ~ l_k^(1-alpha) on per-level mean CE (Eq. 10);
  * conditioning corruption: per sample rate rho ~ U(0,1); input codes of levels 1..K-2 are replaced by
    uniform random codes with prob rho (level 0 skipped, as in the released LM1B config);
  * inference: one forward pass per level, all codes of a level sampled in parallel.
attn='block_causal'  -- VAR-style variant: level k also attends to all coarser levels' tokens.
within_ar=True       -- diagnostic v1: codes inside a level generated one at a time (causal within the level,
                        previous code embedded). Confounded: position i also loses the coarse sketch of
                        positions > i, which NCM sees. Kept for the record.
masked=True          -- NCM + MaskGIT inside each level: level k's inputs also carry its own codes, a random
                        (cosine-schedule) subset replaced by [MASK]; loss on masked codes. With 1 step per level
                        this is NCM (everything masked); with S steps it refines each level by confidence-based
                        unmasking, so codes of a level are no longer sampled independently.
within_ar=True, two_stream=True -- diagnostic v2 (the clean one): each level has a context stream (the coarse
                        sketch, bidirectional exactly as in NCM) and a causal code stream that attends to the
                        whole context stream. Differs from NCM *only* by seeing earlier codes of its own level.
MaskGIT              -- single-scale masked-token generation (discrete-diffusion analogue of MDLM/DUO).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import FourierPos, Transformer, empty_cache, grid_coords, no_amp, sample_logits

CTX_GRID = (5, 8, 8)


def _no_autocast():
    return no_amp()


def gumbel_like(x):
    """Standard Gumbel noise. Note the parentheses: -log(u).clamp_min(eps) clamps *before* negating -> NaN
    (the bug that made every multi-step decode equal to one pass until 2026-12-19)."""
    e = (-torch.log(torch.rand_like(x).clamp_min(1e-20))).clamp_min(1e-20)
    return -torch.log(e)


class Prefix(nn.Module):
    """Context-frame latents (B, d, 5, 8, 8) -> prefix tokens. Context frames sit at times -5..-1 in
    units where the 10 target frames span [0, 1]."""

    def __init__(self, d_lat, D):
        super().__init__()
        self.proj = nn.Linear(d_lat, D)
        self.type_emb = nn.Parameter(torch.zeros(D))
        self.register_buffer("coords", grid_coords(*CTX_GRID, t0=-0.5, t_span=0.5), persistent=False)

    def forward(self, z_ctx, pos):
        B, d = z_ctx.shape[:2]
        x = z_ctx.permute(0, 2, 3, 4, 1).reshape(B, -1, d)
        return self.proj(x) + pos(self.coords) + self.type_emb


class NCMGenerator(nn.Module):
    def __init__(self, levels, vocab, d_lat=64, D=384, n_layer=8, n_head=6, attn="block_diagonal",
                 within_ar=False, alpha=0.5, corrupt=True, two_stream=False, masked=False):
        super().__init__()
        assert not (masked and (within_ar or attn != "block_diagonal"))
        self.masked = masked
        assert attn in ("block_diagonal", "block_causal")
        assert not (within_ar and attn != "block_diagonal")
        assert not (two_stream and not within_ar)
        self.two_stream = two_stream
        self.levels, self.vocab = [tuple(l) for l in levels], list(vocab)
        self.K, self.lens = len(levels), [math.prod(l) for l in levels]
        self.attn, self.within_ar, self.alpha, self.corrupt = attn, within_ar, alpha, corrupt
        self.P = math.prod(CTX_GRID)
        self.pos = FourierPos(D)
        self.prefix = Prefix(d_lat, D)
        self.in_proj = nn.Linear(d_lat, D)
        self.l0_query = nn.Parameter(torch.randn(self.lens[0], D) * 0.02)
        self.level_emb = nn.Parameter(torch.randn(self.K, D) * 0.02)
        self.tf = Transformer(D, n_layer, n_head)
        self.heads = nn.ModuleList([nn.Linear(D, V) for V in self.vocab])
        if within_ar or masked:  # index V = BOS (AR) or [MASK] (masked)
            self.code_emb = nn.ModuleList([nn.Embedding(V + 1, D) for V in self.vocab])
        if two_stream:
            self.q_type = nn.Parameter(torch.zeros(D))
        for k, l in enumerate(self.levels):
            self.register_buffer(f"coords_{k}", grid_coords(*l), persistent=False)
        # training mask: True = may attend
        seg = torch.cat([torch.full((self.P,), -1)] + [torch.full((n,), k) for k, n in enumerate(self.lens)])
        idx = torch.cat([torch.arange(self.P)] + [torch.arange(n) for n in self.lens])
        qi, kj = seg[:, None], seg[None, :]
        if attn == "block_diagonal":
            allowed = (kj == -1) | ((qi >= 0) & (kj == qi))
        else:
            allowed = (kj == -1) | ((qi >= 0) & (kj >= 0) & (kj <= qi))
        if within_ar:
            allowed &= ~((qi >= 0) & (kj == qi) & (idx[None, :] > idx[:, None]))
        self.register_buffer("train_mask", allowed, persistent=False)  # reference (tests); training uses segments
        # the same pattern as attention segments
        self._seg = [(0, self.P, [(0, self.P)], None)]
        off = self.P
        for k, n in enumerate(self.lens):
            if attn == "block_causal":
                ranges, name = [(0, off + n)], None
            else:
                ranges, name = [(0, self.P), (off, off + n)], None
                if within_ar:
                    name = f"seg_mask_{k}"
                    self.register_buffer(name, torch.cat([torch.ones(n, self.P, dtype=torch.bool),
                                                          torch.ones(n, n, dtype=torch.bool).tril()], 1), persistent=False)
            self._seg.append((off, off + n, ranges, name))
            off += n

        self.out_off = [a for a, _, _, _ in self._seg[1:]]
        if two_stream:
            self._seg, off, self.out_off = [(0, self.P, [(0, self.P)], None)], self.P, []
            for k, n in enumerate(self.lens):
                c0, q0 = off, off + n
                self._seg.append((c0, c0 + n, [(0, self.P), (c0, c0 + n)], None))
                name = f"seg_mask_{k}"
                self.register_buffer(name, torch.cat([torch.ones(n, self.P + n, dtype=torch.bool),
                                                      torch.ones(n, n, dtype=torch.bool).tril()], 1), persistent=False)
                self._seg.append((q0, q0 + n, [(0, self.P), (c0, c0 + n), (q0, q0 + n)], name))
                self.out_off.append(q0)
                off += 2 * n
            self.train_mask = self._mask_from_segments(off)

    def _mask_from_segments(self, N):
        M = torch.zeros(N, N, dtype=torch.bool)
        for a, b, ranges, name in self._seg:
            cols = torch.cat([torch.arange(x, y) for x, y in ranges])
            M[a:b, cols] = True if name is None else getattr(self, name)
        return M

    def segments(self):
        return [(a, b, r, None if m is None else getattr(self, m)) for a, b, r, m in self._seg]

    # ------------------------------------------------------------------------------------------
    def level_inputs(self, tok, k, zhat_prev, B):
        if k == 0:
            x = self.l0_query.expand(B, -1, -1)
        else:
            with _no_autocast():
                g = tok.vq.to_level_grid(zhat_prev, k)
            x = self.in_proj(g)
        return x + self.level_emb[k] + self.pos(getattr(self, f"coords_{k}"))

    def loss(self, tok, z_ctx, codes, mask_ratio=None):
        """mask_ratio (masked model only): fixed fraction of each level's codes hidden, else cosine schedule."""
        B, dev = z_ctx.shape[0], z_ctx.device
        masks = [None] * self.K
        in_codes = list(codes)
        if self.corrupt and self.K > 2:
            rho = torch.rand(B, 1, device=dev)
            for k in range(1, self.K - 1):
                m = torch.rand(B, self.lens[k], device=dev) < rho
                in_codes[k] = torch.where(m, torch.randint_like(codes[k], self.vocab[k]), codes[k])
        with _no_autocast():
            zh = tok.vq.cumulative(in_codes[:-1]) if self.K > 1 else []
        xs = [self.prefix(z_ctx, self.pos)]
        for k in range(self.K):
            x = self.level_inputs(tok, k, zh[k - 1] if k > 0 else None, B)
            if self.masked:
                n = self.lens[k]
                r = torch.cos(math.pi / 2 * torch.rand(B, 1, device=dev)) if mask_ratio is None else torch.full((B, 1), float(mask_ratio), device=dev)
                n_mask = (r * n).ceil().clamp(1, n)
                rank = torch.rand(B, n, device=dev).argsort(1).argsort(1)
                masks[k] = rank < n_mask
                x = x + self.code_emb[k](torch.where(masks[k], torch.full_like(codes[k], self.vocab[k]), codes[k]))
            if self.within_ar:
                prev = torch.cat([torch.full((B, 1), self.vocab[k], device=dev, dtype=torch.long), codes[k][:, :-1]], 1)
                if self.two_stream:
                    xs += [x, x + self.code_emb[k](prev) + self.q_type]
                    continue
                x = x + self.code_emb[k](prev)
            xs.append(x)
        h, _ = self.tf(torch.cat(xs, 1), segments=self.segments())
        tot, wsum, ces, accs = 0.0, 0.0, [], []
        for k, n in enumerate(self.lens):
            off = self.out_off[k]
            lg = self.heads[k](h[:, off:off + n]).float()
            if masks[k] is not None:  # masked model: loss on hidden codes only
                lg_k, y_k = lg[masks[k]], codes[k][masks[k]]
            else:
                lg_k, y_k = lg.reshape(-1, self.vocab[k]), codes[k].reshape(-1)
            ce = F.cross_entropy(lg_k, y_k)
            w = n ** (1 - self.alpha)
            tot, wsum = tot + w * ce, wsum + w
            ces.append(ce.detach())
            accs.append((lg_k.argmax(-1) == y_k).float().mean().detach())
        return tot / wsum, torch.stack(ces), torch.stack(accs)

    # ------------------------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, tok, z_ctx, temperature=1.0, top_k=0, top_p=1.0, oracle=None, oracle_levels=0,
                 soft=False, soft_temp=1.0, soft_from=0, random_levels=None, max_levels=None, steps=1, choice_temp=4.5, blind=False):
        """Returns (codes per level, final zhat). oracle: ground-truth codes; levels < oracle_levels are
        teacher-forced (used for the 'which level hurts' analysis). soft: pass on the expected code vector instead of the
        drawn code, at levels >= soft_from (levels below it are sampled as usual, so outputs still vary). random_levels: list
        of the levels to sample, any subset; all others are soft. blind (masked model only): see _gen_level_masked."""
        assert not blind or self.masked
        B = z_ctx.shape[0]
        _, pkv = self.tf(self.prefix(z_ctx, self.pos))
        ctx_kv, zhat, codes = pkv, None, []
        for k in range(self.K if max_levels is None else max_levels):  # max_levels: stop early, decode partial
            soft_v = None
            if self.within_ar:
                c = self._gen_level_ar(tok, k, zhat, B, pkv, temperature, top_k, top_p,
                                       oracle[k] if k < oracle_levels else None)
            elif self.masked:
                c = oracle[k] if k < oracle_levels else self._gen_level_masked(
                    self.level_inputs(tok, k, zhat, B), k, ctx_kv, steps, temperature, top_k, top_p, choice_temp, blind)
            else:
                h, kv = self.tf(self.level_inputs(tok, k, zhat, B), past=ctx_kv)
                logits = self.heads[k](h).float()
                c = oracle[k] if k < oracle_levels else sample_logits(logits, temperature, top_k, top_p)
                use_soft = k not in random_levels if random_levels is not None else soft and k >= soft_from
                if use_soft and k >= oracle_levels:
                    with _no_autocast():
                        soft_v = (logits.float() / soft_temp).softmax(-1) @ tok.vq.cb(k)
                if self.attn == "block_causal":
                    ctx_kv = kv
            with _no_autocast():
                contrib = tok.vq.embed_level(k, c, soft=soft_v)
            zhat = contrib if zhat is None else zhat + contrib
            codes.append(c)
        return codes, zhat

    def _gen_level_masked(self, base, k, ctx_kv, steps, temperature, top_k, top_p, choice_temp, blind=False):
        """MaskGIT decoding of one level (same schedule and confidence rule as MaskGIT.generate).
        blind=True is a control: confident guesses are kept as usual, but the model is never shown them (its input
        stays all [MASK]), so any gain over one pass comes from the selection rule, not from codes informing codes."""
        B, n, V = base.shape[0], self.lens[k], self.vocab[k]
        S = max(1, min(steps, n))
        cur = torch.full((B, n), V, device=base.device, dtype=torch.long)
        unknown = torch.ones(B, n, dtype=torch.bool, device=base.device)
        for t in range(S):
            h, _ = self.tf(base + self.code_emb[k](torch.full_like(cur, V) if blind else cur), past=ctx_kv)
            lg = self.heads[k](h).float()
            sampled = torch.where(unknown, sample_logits(lg, temperature, top_k, top_p), cur)
            if t == S - 1:
                return sampled
            ratio = (t + 1) / S
            n_unknown = int(unknown[0].sum())
            n_next = max(1, min(n_unknown - 1, int(math.floor(n * math.cos(math.pi / 2 * ratio)))))
            logp = lg.log_softmax(-1).gather(-1, sampled[..., None])[..., 0]
            g = gumbel_like(logp)
            conf = torch.where(unknown, logp + choice_temp * (1 - ratio) * g, torch.full_like(logp, float("inf")))
            cutoff = conf.sort(1).values[:, n_next - 1:n_next]
            unknown = conf <= cutoff
            cur = torch.where(unknown, torch.full_like(sampled, V), sampled)
        return cur

    def _gen_level_ar(self, tok, k, zhat, B, pkv, temperature, top_k, top_p, forced=None):
        base = self.level_inputs(tok, k, zhat, B)
        prev = torch.full((B,), self.vocab[k], device=base.device, dtype=torch.long)
        kv, out = pkv, []
        extra = 0
        if self.two_stream:  # context stream first: the whole coarse sketch, bidirectional
            _, kv = self.tf(base, past=pkv)
            extra = self.q_type
        for i in range(self.lens[k]):
            if i % 32 == 31:
                empty_cache()  # the KV cache grows every step; release the allocator's stale blocks
            h, kv = self.tf(base[:, i:i + 1] + self.code_emb[k](prev)[:, None] + extra, past=kv)
            c = forced[:, i] if forced is not None else sample_logits(self.heads[k](h[:, 0]).float(), temperature, top_k, top_p)
            out.append(c)
            prev = c
        return torch.stack(out, 1)

    def nfe(self, steps=1):
        if self.masked:
            return sum(max(1, min(steps, n)) for n in self.lens)
        return sum(self.lens) + (self.K if self.two_stream else 0) if self.within_ar else self.K


class MaskGIT(nn.Module):
    def __init__(self, grid, vocab, d_lat=64, D=384, n_layer=8, n_head=6):
        super().__init__()
        self.grid, self.V = tuple(grid), vocab if isinstance(vocab, int) else vocab[0]
        self.N, self.P = math.prod(grid), math.prod(CTX_GRID)
        self.pos = FourierPos(D)
        self.prefix = Prefix(d_lat, D)
        self.tok_emb = nn.Embedding(self.V + 1, D)  # index V = [MASK]
        self.tgt_type = nn.Parameter(torch.zeros(D))
        self.tf = Transformer(D, n_layer, n_head)
        self.head = nn.Linear(D, self.V)
        self.register_buffer("coords", grid_coords(*grid), persistent=False)
        seg = torch.cat([torch.full((self.P,), -1), torch.zeros(self.N, dtype=torch.long)])
        self.register_buffer("train_mask", (seg[None, :] == -1) | (seg[:, None] >= 0), persistent=False)
        self._segs = [(0, self.P, [(0, self.P)], None), (self.P, self.P + self.N, [(0, self.P + self.N)], None)]

    def _tgt(self, ids):
        return self.tok_emb(ids) + self.pos(self.coords) + self.tgt_type

    def loss(self, tok, z_ctx, codes, mask_ratio=None):
        c = codes[0]
        B, dev = c.shape[0], c.device
        r = torch.cos(math.pi / 2 * torch.rand(B, 1, device=dev)) if mask_ratio is None else torch.full((B, 1), float(mask_ratio), device=dev)
        n_mask = (r * self.N).ceil().clamp(1, self.N)
        rank = torch.rand(B, self.N, device=dev).argsort(1).argsort(1)
        m = rank < n_mask
        inp = torch.where(m, torch.full_like(c, self.V), c)
        h, _ = self.tf(torch.cat([self.prefix(z_ctx, self.pos), self._tgt(inp)], 1), segments=self._segs)
        lg = self.head(h[:, self.P:]).float()
        ce = F.cross_entropy(lg[m], c[m])
        acc = (lg.argmax(-1)[m] == c[m]).float().mean()
        return ce, ce.detach()[None], acc.detach()[None]

    @torch.no_grad()
    def generate(self, tok, z_ctx, steps=8, temperature=1.0, top_k=0, top_p=1.0, choice_temp=4.5, blind=False, soft=False, **_):
        """soft: the decoder gets, at every position, the expected code vector under the model's probabilities at the step
        that fixed that position (NCM's "soft decisions"). The model itself is still shown the hard codes it kept."""
        B, dev = z_ctx.shape[0], z_ctx.device
        _, pkv = self.tf(self.prefix(z_ctx, self.pos))
        cur = torch.full((B, self.N), self.V, device=dev, dtype=torch.long)
        unknown = torch.ones(B, self.N, dtype=torch.bool, device=dev)
        soft_v = None
        for t in range(steps):
            h, _ = self.tf(self._tgt(torch.full_like(cur, self.V) if blind else cur), past=pkv)  # blind: see NCMGenerator._gen_level_masked
            lg = self.head(h).float()
            sampled = torch.where(unknown, sample_logits(lg, temperature, top_k, top_p), cur)
            if soft:
                with _no_autocast():
                    ev = lg.softmax(-1) @ tok.vq.cb(0)
                    soft_v = ev if soft_v is None else torch.where(unknown[..., None], ev, soft_v)
            logp = lg.log_softmax(-1).gather(-1, sampled[..., None])[..., 0]
            ratio = (t + 1) / steps
            n_unknown = int(unknown[0].sum())
            n_next = 0 if t == steps - 1 else max(1, min(n_unknown - 1, int(math.floor(self.N * math.cos(math.pi / 2 * ratio)))))
            if n_next == 0:
                cur, unknown = sampled, torch.zeros_like(unknown)
                break
            g = gumbel_like(logp)
            conf = torch.where(unknown, logp + choice_temp * (1 - ratio) * g, torch.full_like(logp, float("inf")))
            cutoff = conf.sort(1).values[:, n_next - 1:n_next]
            unknown = conf <= cutoff
            cur = torch.where(unknown, torch.full_like(sampled, self.V), sampled)
        with _no_autocast():
            zhat = tok.vq.cumulative([cur])[-1] if soft_v is None else tok.vq.embed_level(0, soft=soft_v)
        return [cur], zhat

    def nfe(self, steps=8):
        return steps
