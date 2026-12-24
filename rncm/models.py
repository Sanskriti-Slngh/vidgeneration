"""R-NCM study 1 models (ARCHITECTURE.md B3). Every tokenizer codes the 10 future frames with 340 tokens x 10 bits in
four ordered groups of 4 / 16 / 64 / 256, and exposes the same interface:

  encode(x)            (B, 10, 64, 64) -> list of 4 code tensors (B, n_g)
  decode(codes, upto)  codes of groups 0..upto (finer groups dropped) -> frames in [0, 1]
  context(x5)          (B, 5, 64, 64) -> (B, 64, 5, 8, 8) continuous latent, the generator's conditioning
  loss(x)              single-video training loss (stochastic depth / nested dropout inside), stats
  pair_loss(xa, xb)    arms C and D only

Arm A  ResidualTok: ncm_mac's conv encoder/decoder and MultiscaleResidualVQ3D with grids (1,2,2) (1,4,4) (4,4,4)
       (4,8,8) over the (10, 8, 8) latent; stochastic quantizer depth p = 0.5 (ncm_mac's fine_drop).
Arms B, C, D  QueryTok: the same conv encoder/decoder; 340 learned queries in a 2-layer transformer (width 192, 4 heads)
       with block-causal self-attention by group and cross-attention to the 640 encoder features; per-group EMA VQ
       (1,024 codes, factorized 192 -> 32 -> 192); nested dropout p = 0.5 (groups > g replaced by a learned [DROP]);
       decoder: 640 position queries attend to the 340 tokens (2 layers), then the conv decoder.
AOGen  any-order masked generator over the 340 codes, conditioned on the context latent (8 layers, width 320).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ncm_bidir")); import paths  # noqa: F401,E402
from common import FourierPos, Transformer, grid_coords, resize3d  # noqa: E402
from tokenizer import Decoder, Encoder, VideoTokenizer  # noqa: E402

GROUPS = (4, 16, 64, 256)
N_TOK = sum(GROUPS)
OFFS = [sum(GROUPS[:g]) for g in range(4)] + [N_TOK]
GROUP_OF = torch.cat([torch.full((n,), g) for g, n in enumerate(GROUPS)])
A_LEVELS = [(1, 2, 2), (1, 4, 4), (4, 4, 4), (4, 8, 8)]
VOCAB = 1024
RECON_W = 10.0
RESTART = 1e-3   # EMA-count threshold for dead-code restart (E0 fix: without it the Q quantizer collapsed to one code
                 # per group within 50 steps). A code unused for ~400 steps is reset to a random current embedding.


def bce(logits, x):
    return F.binary_cross_entropy_with_logits(logits.float(), x)


# ------------------------------------------------------------------------------------------------------ arm A
class ResidualTok(nn.Module):
    kind = "A"

    def __init__(self):
        super().__init__()
        self.tok = VideoTokenizer(A_LEVELS, vocab=VOCAB, fine_drop=0.5, restart_threshold=RESTART)
        # ncm_mac upsamples every level to the finest level's grid; here the finest level (4,8,8) is coarser than
        # the (10,8,8) latent (340 codes in all), so every level is upsampled to the latent grid instead
        self.tok.vq.full = (10, 8, 8)

    def encode(self, x):
        return self.tok.encode_codes(x)

    @torch.no_grad()
    def decode(self, codes, upto=3):
        return self.tok.decode_latent(self.tok.vq.cumulative(codes[:upto + 1])[-1])

    @torch.no_grad()
    def context(self, x5):
        return self.tok.encode_latent(x5)

    def loss(self, x):
        logits, vq, _ = self.tok(x)
        rec = bce(logits, x)
        return RECON_W * rec + vq, dict(bce=rec.item(), vq=float(vq.detach()))


# ------------------------------------------------------------------------------------------------------ arms B, C, D
class XBlock(nn.Module):
    """pre-LN: (masked) self-attention, cross-attention to memory, MLP."""

    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1, self.n2, self.n3, self.nm = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.so = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.q, self.kv, self.co = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))

    def _heads(self, t):
        B, N, D = t.shape
        return t.view(B, N, self.h, D // self.h).transpose(1, 2)

    def forward(self, x, mem, self_mask=None):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, -1)
        a = F.scaled_dot_product_attention(self._heads(q), self._heads(k), self._heads(v), attn_mask=self_mask)
        x = x + self.so(a.transpose(1, 2).reshape(B, N, D))
        k, v = self.kv(self.nm(mem)).chunk(2, -1)
        a = F.scaled_dot_product_attention(self._heads(self.q(self.n2(x))), self._heads(k), self._heads(v))
        x = x + self.co(a.transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n3(x))


class GroupVQ(nn.Module):
    """One EMA codebook per group (as arm A has one per level). Inputs (B, 340, dc)."""

    def __init__(self, dc=32, V=VOCAB, decay=0.99, eps=1e-5, beta=0.25, restart=RESTART):
        super().__init__()
        self.V, self.dc, self.decay, self.eps, self.beta, self.restart = V, dc, decay, eps, beta, restart
        self.register_buffer("cb", torch.randn(4, V, dc))
        self.register_buffer("cs", torch.ones(4, V))
        self.register_buffer("w", torch.randn(4, V, dc))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

    @staticmethod
    def norm(z):
        """l2-normalized codes (cosine codebook, as in ViT-VQGAN). E0 fix: with unnormalized EMA codes the Q quantizer
        collapsed to one code per group within 50 steps, restarts or not (the embeddings drift in norm and one code ends
        up nearest to all of them). Arm A keeps ncm_mac's validated quantizer."""
        return F.normalize(z.float(), dim=-1)

    def nearest(self, z):
        z = self.norm(z)
        out = []
        for g in range(4):
            f = z[:, OFFS[g]:OFFS[g + 1]].float().reshape(-1, self.dc)
            cb = self.cb[g]
            d2 = f.pow(2).sum(1, keepdim=True) + cb.pow(2).sum(1) - 2 * f @ cb.T
            out.append(d2.argmin(1).view(z.shape[0], -1))
        return torch.cat(out, 1)

    def lookup(self, codes):
        return torch.cat([self.cb[g][codes[:, OFFS[g]:OFFS[g + 1]]] for g in range(4)], 1)

    @torch.no_grad()
    def _update(self, z, idx):
        for g in range(4):
            f = z[:, OFFS[g]:OFFS[g + 1]].float().reshape(-1, self.dc)
            if not bool(self.initialized):
                src = F.normalize(f[torch.randint(0, len(f), (self.V,), device=f.device)] + 0.05 * torch.randn(self.V, self.dc, device=f.device), dim=-1)
                self.cb[g].copy_(src); self.w[g].copy_(src); self.cs[g].fill_(1.0)
                continue
            i = idx[:, OFFS[g]:OFFS[g + 1]].reshape(-1)
            oh = F.one_hot(i, self.V).float()
            self.cs[g].mul_(self.decay).add_(oh.sum(0), alpha=1 - self.decay)
            self.w[g].mul_(self.decay).add_(oh.T @ f, alpha=1 - self.decay)
            n = self.cs[g].sum()
            sm = (self.cs[g] + self.eps) / (n + self.V * self.eps) * n
            self.cb[g].copy_(F.normalize(self.w[g] / sm[:, None], dim=-1))
            dead = self.cs[g] < self.restart     # dead-code restart, the same rule as arm A's quantizer
            nd = int(dead.sum())
            if nd:
                src = F.normalize(f[torch.randint(0, len(f), (nd,), device=f.device)] + 0.01 * torch.randn(nd, self.dc, device=f.device), dim=-1)
                self.cb[g][dead], self.w[g][dead], self.cs[g][dead] = src, src, 1.0
        self.initialized.fill_(True)

    def forward(self, z, update=True):
        """-> straight-through quantized (B, 340, dc), commitment loss, codes (B, 340). Works on l2-normalized z."""
        z = self.norm(z)
        if update and self.training and not bool(self.initialized):
            self._update(z.detach(), None)
        idx = self.nearest(z.detach())
        if update and self.training:
            self._update(z.detach(), idx)
        zq = self.lookup(idx)
        commit = self.beta * F.mse_loss(z, zq.detach())
        return z + (zq - z).detach(), commit, idx


class QueryTok(nn.Module):
    kind = "Q"

    def __init__(self, d=192, heads=4, dc=32, layers=2, d_lat=64):
        super().__init__()
        self.enc, self.dec_conv = Encoder(d_lat), Decoder(d_lat)
        self.pre_norm = nn.GroupNorm(8, d_lat, affine=False)
        self.pos = FourierPos(d)
        self.register_buffer("coords", grid_coords(10, 8, 8), persistent=False)
        self.feat = nn.Linear(d_lat, d)
        self.queries = nn.Parameter(torch.randn(N_TOK, d) * 0.02)
        # positional prior for the queries (E0 fix): group g's queries get the Fourier position of a cell of arm A's
        # level-g grid, through the same FourierPos as the encoder features. Without it every query starts with the
        # same (uniform) cross-attention, receives the mean feature, and training stalls at the mean frame (E0 log).
        # The queries remain free parameters; only their starting point is spatial.
        self.register_buffer("qcoords", torch.cat([grid_coords(*l) for l in A_LEVELS]), persistent=False)
        self.qinit = nn.Linear(d_lat, d)
        self.qt = nn.ModuleList([XBlock(d, heads) for _ in range(layers)])
        self.qn = nn.LayerNorm(d)
        self.to_c = nn.Linear(d, dc)
        self.vq = GroupVQ(dc)
        self.from_c = nn.Linear(dc, d)
        self.tok_pos = nn.Parameter(torch.randn(N_TOK, d) * 0.02)
        self.drop = nn.Parameter(torch.randn(d) * 0.02)
        self.pq = nn.Parameter(torch.randn(640, d) * 0.02)
        self.dt = nn.ModuleList([XBlock(d, heads) for _ in range(layers)])
        self.dn = nn.LayerNorm(d)
        self.to_lat = nn.Linear(d, d_lat)
        # quantizer warm-up (E0 fix): until vq_on is set (train_tok.py, at step min(1000, total / 5)) the decoder gets
        # the continuous normalized embeddings; then the codebook is data-initialized from current embeddings and
        # quantization starts. Quantizing from step 0 collapsed every group to one code (E0 log).
        self.register_buffer("vq_on", torch.zeros((), dtype=torch.bool))
        g = GROUP_OF
        self.register_buffer("causal", g[None, :] <= g[:, None], persistent=False)  # query i may see j if g_j <= g_i
        self.d_lat = d_lat

    # -- encoder side
    def latent(self, x):
        return self.pre_norm(self.enc(x).float())

    def embed(self, x):
        """frames (B, 10, 64, 64) -> pre-quantization embeddings (B, 340, dc)."""
        h = self.latent(x)
        B = h.shape[0]
        mem = self.feat(h.permute(0, 2, 3, 4, 1).reshape(B, 640, -1)) + self.pos(self.coords)
        # content-initialized queries (E0 fix): each query starts from the encoder latent area-pooled onto its cell of
        # arm A's level-g grid, plus its learned embedding and position; cross-attention then refines it. With
        # content-free queries every token started with the same mean feature and the quantizer collapsed to one code
        # per group (E0 log, results/e0_checks.json).
        pooled = torch.cat([resize3d(h.float(), l, "area").flatten(2).transpose(1, 2) for l in A_LEVELS], 1)  # B, 340, 64
        q = self.qinit(pooled.to(mem.dtype)) + (self.queries + self.pos(self.qcoords))[None]
        for blk in self.qt:
            q = blk(q, mem, self.causal)
        return self.to_c(self.qn(q))

    # -- decoder side
    def dec_from_q(self, zq, upto=None):
        """zq (B, 340, dc) quantized; upto: int or (B,) tensor of the last kept group (None = all)."""
        tpos = self.tok_pos + self.pos(self.qcoords)   # the same positional prior on the decoder's token keys
        t = self.from_c(zq) + tpos
        if upto is not None:
            upto = torch.as_tensor(upto, device=t.device).view(-1, 1).expand(t.shape[0], 1)
            dropped = GROUP_OF.to(t.device)[None] > upto  # B, 340
            t = torch.where(dropped[..., None], self.drop + tpos, t)
        B = t.shape[0]
        p = (self.pq + self.pos(self.coords))[None].expand(B, -1, -1)
        for blk in self.dt:
            p = blk(p, t)
        lat = self.to_lat(self.dn(p)).view(B, 10, 8, 8, self.d_lat).permute(0, 4, 1, 2, 3)
        return self.dec_conv(lat)

    @torch.no_grad()
    def encode(self, x):
        c = self.vq.nearest(self.embed(x))
        return [c[:, OFFS[g]:OFFS[g + 1]] for g in range(4)]

    @torch.no_grad()
    def decode(self, codes, upto=3):
        c = torch.cat(list(codes) + [torch.zeros(codes[0].shape[0], GROUPS[g], dtype=torch.long, device=codes[0].device)
                                     for g in range(len(codes), 4)], 1)
        return torch.sigmoid(self.dec_from_q(self.vq.lookup(c), None if upto >= 3 else upto).float())

    @torch.no_grad()
    def context(self, x5):
        return self.latent(x5)

    def quant(self, z, update=True):
        if not bool(self.vq_on):
            return self.vq.norm(z), torch.zeros((), device=z.device), None
        return self.vq(z, update)

    def start_vq(self):
        self.vq.initialized.fill_(False)
        self.vq_on.fill_(True)

    def loss(self, x):
        zq, commit, _ = self.quant(self.embed(x))
        B = x.shape[0]
        upto = None
        if self.training:  # nested dropout: with p = 0.5 keep groups <= g, g uniform in {0, 1, 2}
            drop = torch.rand(B, device=x.device) < 0.5
            g = torch.randint(0, 3, (B,), device=x.device)
            upto = torch.where(drop, g, torch.full_like(g, 3))
        rec = bce(self.dec_from_q(zq, upto), x)
        return RECON_W * rec + commit, dict(bce=rec.item(), vq=commit.item())

    def pair_loss(self, xa, xb):
        """Locatello-style adaptive swap consistency (ARCHITECTURE.md B3, arm C; arm D uses other pairs)."""
        za, zb = self.embed(xa), self.embed(xb)
        qa, ca, _ = self.quant(za)
        qb, cb_, _ = self.quant(zb)
        delta = (za - zb).float().pow(2).sum(-1).detach()                      # B, 340
        thr = 0.5 * (delta.max(1, keepdim=True).values + delta.min(1, keepdim=True).values)
        S = delta > thr                                                        # hard selection, no gradient
        zbar = 0.5 * (za + zb)
        q = lambda z: self.quant(z, update=False)[0]
        ma = q(torch.where(S[..., None], za, zbar))
        mb = q(torch.where(S[..., None], zb, zbar))
        sw = q(torch.where(S[..., None], zb, za))
        l_pair = bce(self.dec_from_q(ma), xa) + bce(self.dec_from_q(mb), xb)
        l_swap = bce(self.dec_from_q(sw), xb)
        loss = RECON_W * (l_pair + l_swap) + ca + cb_
        return loss, dict(l_pair=l_pair.item(), l_swap=l_swap.item(), sel=S.float().sum(1).mean().item())


def make_tokenizer(arm):
    return ResidualTok() if arm == "A" else QueryTok()


# ------------------------------------------------------------------------------------------------------ generator
class AOGen(nn.Module):
    """Any-order masked generator. Input: context latent (B, 64, 5, 8, 8) and codes (B, 340) with a mask (True =
    hidden). Output logits (B, 340, 1024). Bidirectional over 320 context + 340 concept tokens."""

    MASK = VOCAB

    def __init__(self, D=320, layers=8, heads=8, d_lat=64):
        super().__init__()
        self.pos = FourierPos(D)
        self.register_buffer("ctx_coords", grid_coords(5, 8, 8, t0=-0.5, t_span=0.5), persistent=False)
        self.ctx_proj = nn.Linear(d_lat, D)
        self.ctx_type = nn.Parameter(torch.zeros(D))
        self.emb = nn.ModuleList([nn.Embedding(VOCAB + 1, D) for _ in range(4)])
        self.group_emb = nn.Parameter(torch.randn(4, D) * 0.02)
        self.index_emb = nn.Parameter(torch.randn(N_TOK, D) * 0.02)
        self.tf = Transformer(D, layers, heads)
        self.heads = nn.ModuleList([nn.Linear(D, VOCAB) for _ in range(4)])
        self.register_buffer("gid", GROUP_OF.clone(), persistent=False)

    def forward(self, ctx, codes, mask):
        B = codes.shape[0]
        c = ctx.permute(0, 2, 3, 4, 1).reshape(B, 320, -1)
        x_ctx = self.ctx_proj(c) + self.pos(self.ctx_coords) + self.ctx_type
        inp = torch.where(mask, torch.full_like(codes, self.MASK), codes)
        x_c = torch.cat([self.emb[g](inp[:, OFFS[g]:OFFS[g + 1]]) for g in range(4)], 1) + self.group_emb[self.gid] + self.index_emb
        h, _ = self.tf(torch.cat([x_ctx, x_c], 1))
        h = h[:, 320:]
        return torch.cat([self.heads[g](h[:, OFFS[g]:OFFS[g + 1]]) for g in range(4)], 1)


def cosine_count(n, u):
    """MaskGIT schedule: number of masked positions for u ~ U(0, 1), at least 1."""
    n = torch.as_tensor(n, dtype=torch.float32, device=u.device)
    return torch.minimum((torch.cos(u * math.pi / 2) * n).ceil().clamp_min(1), n).long()


def train_masks(B, device, forward_only=False):
    """Training mask per sample (True = hidden): 50% forward pattern, 35% any-order, 15% single group.
    forward_only (arm A0, the NCM-forward control): 100% forward pattern."""
    r = torch.rand(B, device=device) * (0.5 if forward_only else 1.0)
    u = torch.rand(B, device=device)
    g = torch.randint(0, 4, (B,), device=device)
    gid = GROUP_OF.to(device)[None].expand(B, -1)
    score = torch.rand(B, N_TOK, device=device)
    mask = torch.zeros(B, N_TOK, dtype=torch.bool, device=device)
    n_g = torch.tensor(GROUPS, device=device)
    # forward: groups < g visible, group g masked at rate cos, groups > g masked
    in_g = gid == g[:, None]
    k = cosine_count(n_g[g].float(), u)
    s = torch.where(in_g, score, torch.full_like(score, 2.0))
    rank = s.argsort(1).argsort(1)
    fwd = (in_g & (rank < k[:, None])) | (gid > g[:, None])
    # any-order: a cosine share of all 340 positions
    k_all = cosine_count(torch.full((B,), float(N_TOK), device=device), u)
    ao = score.argsort(1).argsort(1) < k_all[:, None]
    # single group: group g at cosine rate, everything else visible
    single = in_g & (rank < k[:, None])
    kind = torch.where(r < 0.5, 0, torch.where(r < 0.85, 1, 2))
    mask = torch.where((kind == 0)[:, None], fwd, torch.where((kind == 1)[:, None], ao, single))
    return mask, kind


def corrupt(codes, mask, p=0.1):
    """10% of visible codes replaced uniformly at random."""
    flip = (~mask) & (torch.rand(codes.shape, device=codes.device) < p)
    return torch.where(flip, torch.randint(0, VOCAB, codes.shape, device=codes.device), codes)


# ------------------------------------------------------------------------------------------------------ samplers
def _sample(logits, temperature=1.0):
    if temperature <= 0:
        return logits.argmax(-1)
    p = torch.softmax(logits.float() / temperature, -1)
    return torch.multinomial(p.view(-1, p.shape[-1]), 1).view(p.shape[:-1])


class Sampler:
    """All samplers count generator passes; every sampler compared in study 1 uses the same number of passes."""

    def __init__(self, gen, ctx, temperature=1.0, gumbel_seed=None):
        """gumbel_seed: if given, every draw is a Gumbel-max draw from a noise table keyed on (seed, pass, row,
        position), so two runs that make the same passes share their randomness (coupled edits, M7)."""
        self.gen, self.ctx, self.t = gen, ctx, temperature
        self.B, self.dev = ctx.shape[0], ctx.device
        self.passes = 0
        self.gid = GROUP_OF.to(self.dev)
        self.gseed = gumbel_seed

    @torch.no_grad()
    def logits(self, codes, mask):
        self.passes += 1
        return self.gen(self.ctx, codes, mask)

    def draw(self, lg):
        if self.gseed is None:
            return _sample(lg, self.t)
        g = torch.Generator(device=self.dev).manual_seed(int(self.gseed) * 1_000_003 + self.passes)
        u = torch.rand(lg.shape, generator=g, device=self.dev, dtype=torch.float32).clamp_(1e-20, 1 - 1e-7)
        return (lg.float() / self.t - torch.log(-torch.log(u))).argmax(-1)

    def resample(self, codes, sel):
        """Hide `sel` (B, 340) and redraw those positions in parallel from one pass."""
        lg = self.logits(codes, sel)
        return torch.where(sel, self.draw(lg), codes)

    def forward(self, s, codes=None, mask=None, groups=range(4)):
        """s passes per group, coarse to fine; inside a group a random order, cosine schedule."""
        if codes is None:
            codes = torch.zeros(self.B, N_TOK, dtype=torch.long, device=self.dev)
            mask = torch.ones(self.B, N_TOK, dtype=torch.bool, device=self.dev)
        for g in groups:
            n = GROUPS[g]
            order = torch.rand(self.B, n, device=self.dev).argsort(1)  # random order inside the group
            done = 0
            for j in range(1, s + 1):
                # cosine schedule, at least one token per pass (so every setting uses exactly s passes per group)
                upto = n if j == s else min(n - (s - j), max(done + 1, int(round(n * (1 - math.cos(math.pi / 2 * j / s))))))
                pick = torch.zeros(self.B, N_TOK, dtype=torch.bool, device=self.dev)
                pick[:, OFFS[g]:OFFS[g + 1]].scatter_(1, order[:, done:upto], True)
                lg = self.logits(codes, mask)
                codes = torch.where(pick, self.draw(lg), codes)
                mask = mask & ~pick
                done = upto
        return codes, mask

    def _rand_block(self, pool, b):
        """(B, 340) bool: b positions drawn uniformly from the positions where pool is True (selection does not look at
        the current values: fact 1 of ARCHITECTURE.md B5)."""
        s = torch.where(pool[None], torch.rand(self.B, N_TOK, device=self.dev), torch.full((self.B, N_TOK), 2.0, device=self.dev))
        idx = s.argsort(1)[:, :b]
        return torch.zeros(self.B, N_TOK, dtype=torch.bool, device=self.dev).scatter_(1, idx, True)

    def _fine_share(self, frac=1 / 8, first=2):
        sel = torch.zeros(self.B, N_TOK, dtype=torch.bool, device=self.dev)
        for g in range(first, 4):
            n = GROUPS[g]
            k = max(1, int(round(n * frac)))
            idx = torch.rand(self.B, n, device=self.dev).argsort(1)[:, :k] + OFFS[g]
            sel.scatter_(1, idx, True)
        return sel

    def f2c(self, codes, rounds, b=2):
        """Each round: a random block of b tokens of G0 u G1 redrawn given everything else (finer tokens included), then a
        random 1/8 of each finer group (G2, G3) redrawn given everything. 2 passes per round."""
        coarse = self.gid <= 1
        for _ in range(rounds):
            codes = self.resample(codes, self._rand_block(coarse, b))
            codes = self.resample(codes, self._fine_share())
        return codes

    def blind(self, codes, rounds, b=2):
        """GAZER's structure without a critic: re-mask G2, G3, redraw a random coarse block given the other coarse tokens
        only, regenerate G2 then G3 forward (1 pass each). 3 passes per round."""
        coarse = self.gid <= 1
        for _ in range(rounds):
            fine = (self.gid >= 2)[None].expand(self.B, -1)
            blk = self._rand_block(coarse, b)
            lg = self.logits(codes, blk | fine)
            codes = torch.where(blk, self.draw(lg), codes)
            codes, _ = self.forward(1, codes, fine.clone(), groups=(2, 3))
        return codes

    def rand(self, codes, rounds, b=2):
        """As f2c, with the block drawn uniformly from all 340 positions. 2 passes per round."""
        allp = torch.ones(N_TOK, dtype=torch.bool, device=self.dev)
        for _ in range(rounds):
            codes = self.resample(codes, self._rand_block(allp, b))
            codes = self.resample(codes, self._fine_share())
        return codes


def run_sampler(gen, ctx, name, temperature=1.0, gumbel_seed=None):
    """Named settings of EXPERIMENT_ROADMAP.md S1b. Returns codes (B, 340) and passes used."""
    S = Sampler(gen, ctx, temperature, gumbel_seed)
    if name in ("fwd1", "fwd2", "fwd4"):
        codes, _ = S.forward(int(name[3:]))
    elif name == "f2c16":
        codes = S.f2c(S.forward(1)[0], 6)
    elif name == "blind16":
        codes = S.blind(S.forward(1)[0], 4)
    elif name == "rand16":
        codes = S.rand(S.forward(1)[0], 6)
    elif name == "fwd2_f2c8":
        codes = S.f2c(S.forward(2)[0], 4)
    elif name.startswith("f2cb1_"):  # block-size check (B5 check 4): b = 1 at matched passes
        codes = S.f2c(S.forward(1)[0], 6, b=1)
    else:
        raise ValueError(name)
    return codes, S.passes


def split_codes(c):
    return [c[:, OFFS[g]:OFFS[g + 1]] for g in range(4)]
