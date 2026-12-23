"""Video tokenizer: per-frame conv encoder/decoder with a temporal residual block in latent space,
and a multiscale residual vector quantizer over the 3D latent grid (T, H, W).

The quantizer follows the released NCM code (models/quant.py, MultiscaleResidualVectorQuantizer):
  * one EMA codebook per level (no gradients to codebooks);
  * level k quantizes area-downsampled residual u_k = Down_k(z - zhat^(k-1)) to grid (t_k, h_k, w_k);
  * its codes are linearly upsampled to full resolution, passed through a per-level Phi conv blend
    (1 - r) * h + r * Conv(h) with r = 0.5, and added to zhat;
  * loss per level: beta * MSE(sg[zhat], z) + MSE(zhat, sg[z]), averaged over levels;
  * straight-through z + sg(zhat - z);
  * "fine drop" (nested dropout): with prob p the decoder gets zhat truncated at a random level.
The only change is 1D -> 3D: Down/Up are separable area / linear resizes over (T, H, W), and Phi is a
3x3x3 Conv3d instead of a width-3 Conv1d. A single-level instance is a plain (single-scale) VQ-VAE.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import no_amp, resize3d


def _fp32(fn):
    """Run quantizer math outside autocast: nearest-code distances and EMA sums need fp32."""
    def wrapped(*a, **k):
        with no_amp(), torch.autocast("cpu", enabled=False):
            return fn(*a, **k)
    wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
    return wrapped


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(32, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(32, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


class TemporalBlock(nn.Module):
    """Residual conv over time only, on (B, C, T, H, W)."""

    def __init__(self, c):
        super().__init__()
        self.n = nn.GroupNorm(32, c)
        self.conv = nn.Conv3d(c, c, (3, 1, 1), padding=(1, 0, 0))
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return x + self.conv(F.silu(self.n(x)))


class Encoder(nn.Module):
    def __init__(self, d_lat=64, ch=(32, 64, 128, 256)):
        super().__init__()
        self.cin = nn.Conv2d(1, ch[0], 3, padding=1)
        layers, c = [], ch[0]
        for i, co in enumerate(ch[1:]):  # no ResBlock at full 64x64 resolution (cost)
            layers += ([ResBlock(c, c)] if i > 0 else []) + [nn.Conv2d(c, co, 4, stride=2, padding=1)]
            c = co
        layers += [ResBlock(c, c)]
        self.blocks = nn.Sequential(*layers)
        self.temporal = TemporalBlock(c)
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, d_lat, 1))
        self.c = c

    def forward(self, x):  # (B, T, 64, 64) in [0,1] -> (B, d, T, 8, 8)
        B, T, H, W = x.shape
        h = self.blocks(self.cin(x.reshape(B * T, 1, H, W) * 2 - 1))
        h = self.temporal(h.view(B, T, self.c, *h.shape[-2:]).transpose(1, 2))
        h = self.out(h.transpose(1, 2).reshape(B * T, self.c, *h.shape[-2:]))
        return h.view(B, T, -1, *h.shape[-2:]).transpose(1, 2)


class Decoder(nn.Module):
    def __init__(self, d_lat=64, ch=(256, 128, 64, 32)):
        super().__init__()
        self.cin = nn.Conv2d(d_lat, ch[0], 3, padding=1)
        self.temporal = TemporalBlock(ch[0])
        layers, c = [ResBlock(ch[0], ch[0])], ch[0]
        for i, co in enumerate(ch[1:]):  # no ResBlock at full 64x64 resolution (cost)
            last = i == len(ch) - 2
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, co, 3, padding=1)] + ([] if last else [ResBlock(co, co)])
            c = co
        self.blocks = nn.Sequential(*layers)
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))
        self.c0 = ch[0]

    def forward(self, z):  # (B, d, T, h, w) -> logits (B, T, 64, 64)
        B, d, T, h, w = z.shape
        x = self.cin(z.transpose(1, 2).reshape(B * T, d, h, w))
        x = self.temporal(x.view(B, T, self.c0, h, w).transpose(1, 2))
        x = self.blocks(x.transpose(1, 2).reshape(B * T, self.c0, h, w))
        return self.out(x).view(B, T, *x.shape[-2:])


class Phi(nn.Conv3d):
    def __init__(self, d, ratio=0.5):
        super().__init__(d, d, 3, padding=1)
        self.ratio = ratio

    def forward(self, h):
        return h * (1 - self.ratio) + super().forward(h) * self.ratio


class MultiscaleResidualVQ3D(nn.Module):
    def __init__(self, d, levels, vocab=1024, beta=0.25, decay=0.99, eps=1e-5, phi_ratio=0.5,
                 fine_drop=0.5, min_keep=1, restart_threshold=0.0):
        super().__init__()
        self.d, self.levels = d, [tuple(l) for l in levels]
        self.K, self.full = len(self.levels), self.levels[-1]
        self.lens = [math.prod(l) for l in self.levels]
        self.vocab = [vocab] * self.K if isinstance(vocab, int) else list(vocab)
        self.beta, self.decay, self.eps = beta, decay, eps
        self.fine_drop, self.min_keep, self.restart_threshold = fine_drop, min_keep, restart_threshold
        for k, V in enumerate(self.vocab):
            self.register_buffer(f"cb_{k}", torch.randn(V, d))
            self.register_buffer(f"ema_cs_{k}", torch.ones(V))
            self.register_buffer(f"ema_w_{k}", torch.randn(V, d))
            self.register_buffer(f"hits_{k}", torch.zeros(V))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))
        self.phi = nn.ModuleList([Phi(d, phi_ratio) for _ in range(self.K)])

    def cb(self, k):
        return getattr(self, f"cb_{k}")

    # ---- building blocks -------------------------------------------------------------------
    def down(self, z, k):
        return z if self.levels[k] == self.full else resize3d(z, self.levels[k], "area")

    def up(self, q, k):
        return q if self.levels[k] == self.full else resize3d(q, self.full, "linear")

    @_fp32
    def embed_level(self, k, codes=None, soft=None):
        """codes (B, l_k) or soft code vectors (B, l_k, d) -> full-res contribution (B, d, T, H, W)."""
        v = self.cb(k)[codes] if soft is None else soft
        B = v.shape[0]
        q = v.view(B, *self.levels[k], self.d).permute(0, 4, 1, 2, 3)
        return self.phi[k](self.up(q.contiguous(), k))

    @_fp32
    def to_level_grid(self, zhat, k):
        """Area-resize a full-res cumulative latent to level k's grid, flattened (B, l_k, d)."""
        u = self.down(zhat, k)
        return u.permute(0, 2, 3, 4, 1).reshape(u.shape[0], -1, self.d)

    @staticmethod
    def _nearest(flat, cb):
        d2 = flat.pow(2).sum(1, keepdim=True) + cb.pow(2).sum(1) - 2 * flat @ cb.T
        return d2.argmin(1)

    @torch.no_grad()
    def _ema(self, k, flat, idx):
        V = self.vocab[k]
        cs, w, cb = getattr(self, f"ema_cs_{k}"), getattr(self, f"ema_w_{k}"), self.cb(k)
        onehot = F.one_hot(idx, V).float()
        cs.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
        w.mul_(self.decay).add_(onehot.T @ flat, alpha=1 - self.decay)
        n = cs.sum()
        smoothed = (cs + self.eps) / (n + V * self.eps) * n
        cb.copy_(w / smoothed[:, None])
        if self.restart_threshold > 0:
            dead = cs < self.restart_threshold
            nd = int(dead.sum())
            if nd:
                src = flat[torch.randint(0, flat.shape[0], (nd,), device=flat.device)]
                src = src + 0.01 * torch.randn_like(src)
                cb[dead], w[dead], cs[dead] = src, src, 1.0
        getattr(self, f"hits_{k}").mul_(0.99).add_(onehot.sum(0), alpha=0.01)

    @torch.no_grad()
    def _data_init(self, k, flat):
        V = self.vocab[k]
        src = flat[torch.randint(0, flat.shape[0], (V,), device=flat.device)]
        src = src + 0.05 * torch.randn_like(src)
        self.cb(k).copy_(src)
        getattr(self, f"ema_w_{k}").copy_(src)
        getattr(self, f"ema_cs_{k}").fill_(1.0)

    # ---- training forward ------------------------------------------------------------------
    @_fp32
    def forward(self, z):
        """z (B, d, T, H, W) float32 -> (z_q for the decoder (STE), vq_loss, codes list)."""
        z = z.float()
        z_ng = z.detach()
        rest, zhat = z_ng.clone(), torch.zeros_like(z_ng)
        keep, codes, loss = [], [], 0.0
        init = self.training and not bool(self.initialized)
        for k in range(self.K):
            flat = self.to_level_grid(rest, k).reshape(-1, self.d)
            if init:
                self._data_init(k, flat)
            idx = self._nearest(flat, self.cb(k))
            if self.training:
                self._ema(k, flat, idx)
            idx = idx.view(z.shape[0], -1)
            codes.append(idx)
            contrib = self.embed_level(k, idx)
            zhat = zhat + contrib
            rest = rest - contrib
            keep.append(zhat)
            loss = loss + self.beta * F.mse_loss(zhat.detach(), z) + F.mse_loss(zhat, z_ng)
        if init:
            self.initialized.fill_(True)
        loss = loss / self.K
        if self.training and self.K > 1 and float(torch.rand(())) < self.fine_drop:
            lo, hi = max(self.min_keep - 1, 0), self.K - 2
            if hi >= lo:
                zhat = keep[int(torch.randint(lo, hi + 1, ()))]
        return z + (zhat - z).detach(), loss, codes

    # ---- inference helpers -----------------------------------------------------------------
    @torch.no_grad()
    @_fp32
    def encode(self, z):
        """z -> list of per-level codes (B, l_k)."""
        z = z.float()
        rest, codes = z.clone(), []
        for k in range(self.K):
            idx = self._nearest(self.to_level_grid(rest, k).reshape(-1, self.d), self.cb(k)).view(z.shape[0], -1)
            codes.append(idx)
            rest = rest - self.embed_level(k, idx)
        return codes

    @torch.no_grad()
    @_fp32
    def cumulative(self, codes):
        """codes for levels 0..m-1 -> list of cumulative zhat^(0..m-1) at full res."""
        out, zhat = [], None
        for k, c in enumerate(codes):
            contrib = self.embed_level(k, c)
            zhat = contrib if zhat is None else zhat + contrib
            out.append(zhat)
        return out


class VideoTokenizer(nn.Module):
    def __init__(self, levels, vocab=1024, d_lat=64, **vq_kwargs):
        super().__init__()
        self.enc, self.dec = Encoder(d_lat), Decoder(d_lat)
        self.pre_norm = nn.GroupNorm(8, d_lat, affine=False)
        self.vq = MultiscaleResidualVQ3D(d_lat, levels, vocab=vocab, **vq_kwargs)
        self.d_lat = d_lat

    def encode_latent(self, x):
        """frames (B, T, 64, 64) -> normalized continuous latent (B, d, T, 8, 8), fp32."""
        return self.pre_norm(self.enc(x).float())

    def forward(self, x):
        z = self.encode_latent(x)
        zq, vq_loss, codes = self.vq(z)
        return self.dec(zq), vq_loss, codes

    @torch.no_grad()
    def encode_codes(self, x):
        return self.vq.encode(self.encode_latent(x))

    @torch.no_grad()
    def decode_latent(self, zhat, chunk=64):
        return torch.cat([torch.sigmoid(self.dec(z).float()) for z in zhat.split(chunk)])

    @torch.no_grad()
    def decode_codes(self, codes):
        return self.decode_latent(self.vq.cumulative(codes)[-1])


# Level schedules over the (T, H, W) = (10, 8, 8) latent of a 10-frame, 64x64 clip.
SCHEDULES = {
    # time and space coarsened together (the direct 3D analogue of NCM's 1D length schedule / VAR's 2D)
    "joint": [(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (5, 5, 5), (6, 6, 6), (8, 7, 7), (10, 8, 8)],
    # every level keeps all 10 frames; only space is coarsened (per-frame VAR pyramid)
    "space": [(10, 1, 1), (10, 2, 2), (10, 3, 3), (10, 4, 4), (10, 5, 5), (10, 6, 6), (10, 7, 7), (10, 8, 8)],
    # single-scale VQ-VAE (for MaskGIT / AR baselines)
    "single": [(10, 8, 8)],
}
