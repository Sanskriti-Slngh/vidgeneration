"""Continuous baselines: a flow-matching Transformer on the tokenizer's latent BEFORE quantization, decoded by the same decoder.

FlowTransformer (conditional latent DiT trained with rectified flow, as in SD3 / Wan-style models, at this project's scale)
  * x_t = t * x1 + (1 - t) * noise, the network predicts x1 - noise; t ~ logit-normal (shifted); mean squared error.
  * Same backbone, width, depth and conditioning prefix (5 context frames) as NCM and MaskGIT. Time enters by adaptive layer norm
    (one shared MLP plus a small per-block table, PixArt style), on the 640 video tokens only, so the prefix is computed once.
  * Context is dropped for 10% of training videos, which allows classifier-free guidance. Weights are averaged (EMA), as is standard.
  * Sampling: Euler or Heun steps from noise to video latent. Every step revises the whole latent.
concept_levels = k > 0: the hybrid. The network also sees NCM's reconstruction from its first k levels (the "concept"), so flow
  matching only has to render what the concept leaves open. Trained on true codes with random corruption (as NCM is); sampling takes
  the k levels from a trained NCM (concept_run), each drawn at random.
"""
import math, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FourierPos, Transformer, grid_coords, no_amp
from generators import CTX_GRID, Prefix


def time_features(t, dim=256):
    w = torch.exp(-math.log(10000.0) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = t.float()[:, None] * 1000 * w
    return torch.cat([a.cos(), a.sin()], -1)


class FlowTransformer(nn.Module):
    wants_latent = True  # train_gen passes the continuous target latent along with the codes

    def __init__(self, grid, d_lat=64, D=256, n_layer=6, n_head=4, concept_levels=0, drop_ctx=0.1, t_shift=1.0):
        super().__init__()
        self.grid, self.d_lat, self.D = tuple(grid), d_lat, D
        self.N, self.P = math.prod(grid), math.prod(CTX_GRID)
        self.concept_levels, self.drop_ctx, self.t_shift = concept_levels, drop_ctx, t_shift
        self.pos, self.prefix = FourierPos(D), Prefix(d_lat, D)
        self.null_ctx = nn.Parameter(torch.zeros(d_lat))
        self.in_proj = nn.Linear(d_lat, D)
        self.tgt_type = nn.Parameter(torch.zeros(D))
        if concept_levels:
            self.concept_proj = nn.Linear(d_lat, D)
        self.tf = Transformer(D, n_layer, n_head)
        self.t_mlp = nn.Sequential(nn.Linear(256, D), nn.SiLU(), nn.Linear(D, D))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(D, 6 * D))
        self.mod_table = nn.Parameter(torch.zeros(n_layer, 6, D))
        self.out_mod = nn.Parameter(torch.zeros(2, D))
        self.out = nn.Linear(D, d_lat)
        for m in (self.mod[1], self.out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.register_buffer("coords", grid_coords(*grid), persistent=False)
        self.register_buffer("mu", torch.zeros(d_lat)); self.register_buffer("sd", torch.ones(d_lat))

    # latent (B, d, T, H, W) <-> normalised tokens (B, N, d)
    def to_tokens(self, z):
        return (z.float().flatten(2).transpose(1, 2) - self.mu) / self.sd

    def to_latent(self, x):
        return (x.float() * self.sd + self.mu).transpose(1, 2).reshape(len(x), self.d_lat, *self.grid)

    @torch.no_grad()
    def set_stats(self, z):
        v = z.float().transpose(0, 1).flatten(1)
        self.mu.copy_(v.mean(1)); self.sd.copy_(v.std(1).clamp_min(1e-3))

    def context(self, z_ctx, drop=None):
        if drop is not None:
            z_ctx = torch.where(drop.view(-1, 1, 1, 1, 1), self.null_ctx.view(1, -1, 1, 1, 1).to(z_ctx.dtype), z_ctx)
        return self.tf(self.prefix(z_ctx, self.pos))[1]

    def velocity(self, x, t, pkv, concept=None):
        """x (B, N, d), t (B,), pkv: cached prefix keys and values per layer."""
        te = self.t_mlp(time_features(t))
        h = self.in_proj(x) + self.pos(self.coords) + self.tgt_type
        if self.concept_levels:
            h = h + self.concept_proj(concept)
        shared = self.mod(te).view(-1, 1, 6, self.D)
        for i, b in enumerate(self.tf.blocks):
            s1, c1, g1, s2, c2, g2 = (shared + self.mod_table[i]).unbind(2)
            a, _ = b.attn(b.ln1(h) * (1 + c1) + s1, past=pkv[i])
            h = h + a * (1 + g1)
            h = h + b.mlp(b.ln2(h) * (1 + c2) + s2) * (1 + g2)
        s, c = (self.out_mod[None] + te[:, None]).unbind(1)
        return self.out(self.tf.ln_f(h) * (1 + c[:, None]) + s[:, None]).float()

    def concept_tokens(self, tok, codes):
        with no_amp():
            return self.to_tokens(tok.vq.cumulative(codes[:self.concept_levels])[-1])

    def shift(self, t):
        """Moves time steps towards the noisy end (t = 0) when t_shift > 1."""
        return t / (t + self.t_shift * (1 - t))

    def loss(self, tok, z_ctx, batch):
        z, codes = batch
        B, dev = len(z), z.device
        x1 = self.to_tokens(z)
        noise, t = torch.randn_like(x1), self.shift(torch.sigmoid(torch.randn(B, device=dev)))
        concept = None
        if self.concept_levels:
            rho = torch.rand(B, 1, device=dev) * (torch.rand(B, 1, device=dev) < 0.5)  # half the videos get clean concepts
            cs = [torch.where(torch.rand(c.shape, device=dev) < rho, torch.randint_like(c, tok.vq.vocab[k]), c) for k, c in enumerate(codes[:self.concept_levels])]
            concept = self.concept_tokens(tok, cs)
        pkv = self.context(z_ctx, torch.rand(B, device=dev) < self.drop_ctx if self.training and self.drop_ctx else None)
        xt = t[:, None, None] * x1 + (1 - t[:, None, None]) * noise
        err = (self.velocity(xt, t, pkv, concept) - (x1 - noise)).pow(2).mean((1, 2))
        return err.mean(), err.mean().detach()[None], err.new_zeros(1)

    @torch.no_grad()
    def generate(self, tok, z_ctx, steps=32, solver="euler", noise_scale=1.0, sample_shift=1.0, cfg=1.0, concept_codes=None, **_):
        """noise_scale < 1 plays the role of a low temperature. cfg > 1 doubles the cost of every step."""
        B, dev = len(z_ctx), z_ctx.device
        pkv = self.context(z_ctx)
        null = self.context(z_ctx, torch.ones(B, dtype=torch.bool, device=dev)) if cfg != 1.0 else None
        concept = None
        if self.concept_levels:
            if concept_codes is None:
                concept_codes, _ = self.concept_model.generate(tok, z_ctx, temperature=1.0, max_levels=self.concept_levels)
            concept = self.concept_tokens(tok, concept_codes)

        def v(x, t):
            tt = torch.full((B,), t, device=dev)
            a = self.velocity(x, tt, pkv, concept)
            return a if null is None else (lambda u: u + cfg * (a - u))(self.velocity(x, tt, null, concept))

        x = torch.randn(B, self.N, self.d_lat, device=dev) * noise_scale
        ts = [i / steps for i in range(steps + 1)]
        ts = [t / (t + sample_shift * (1 - t)) for t in ts]
        for a, b in zip(ts, ts[1:]):
            va = v(x, a)
            if solver == "heun" and b < 1:
                x = x + (b - a) * (va + v(x + (b - a) * va, b)) / 2
            else:
                x = x + (b - a) * va
        return None, self.to_latent(x)

    def nfe(self, steps=32):
        return steps
