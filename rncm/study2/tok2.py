"""Study 2 tokenizer family (prereg/S2.md section 4.1; every difference is listed in study2/ARMS.md).

All arms keep Study 1's interface (models.py): encode(x) -> 4 code tensors (4 / 16 / 64 / 256), decode(codes, upto),
context(x5) -> (B, 64, 5, 8, 8), loss(x), and `kind` ("A" for fixed-grid arms, "Q" for learned-query arms: train_tok2
starts the cosine quantizer after the warm-up for "Q" arms, as Study 1 did).

  A       Study 1 ResidualTok (models.py, unchanged)
  B       Study 1 QueryTok    (models.py, unchanged)
  B_flat  B without the block-causal mask and without nested dropout (340 holistic queries)
  A_att   A + a self-attention transformer over the 640 latent positions before quantization and after dequantization
          (zero-initialized residual), width chosen so the total parameter count matches B within 2%
  A_T     A + learned temporal compression 10 -> 4 latent frames (and 4 -> 10 before the decoder); the finest level's grid
          (4, 8, 8) then equals the quantized latent grid
  A_ovr   override composition on A's fixed grids: level g quantizes the area-pooled *full* latent; the decoder reads a
          1x1x1 fusion of the concatenated level maps; nested dropout with learned per-level [DROP] maps
  B_res   residual composition with learned queries: level-g queries attend the residual memory z - sg[sum_{h<g} d_h];
          the shared decoder transformer turns each level into a latent contribution d_g; the conv decoder reads the sum
"""
import os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import models as Mo  # noqa: E402
from models import A_LEVELS, GROUPS, GROUP_OF, N_TOK, OFFS, RECON_W, RESTART, VOCAB, bce  # noqa: E402
from common import FourierPos, grid_coords, resize3d, _area_matrix, _linear_matrix  # noqa: E402
from tokenizer import MultiscaleResidualVQ3D, TemporalBlock, VideoTokenizer  # noqa: E402

ARMS = ("A", "B", "B_flat", "A_att", "A_T", "A_ovr", "B_res")
PARENT = dict(A="A", B="B", B_flat="B", A_att="A", A_T="A", A_ovr="A", B_res="B")


def nested_upto(B, device):
    """Study 1's nested dropout draw: with p = 0.5 keep groups <= g, g uniform in {0, 1, 2}; else keep all (3)."""
    drop = torch.rand(B, device=device) < 0.5
    g = torch.randint(0, 3, (B,), device=device)
    return torch.where(drop, g, torch.full_like(g, 3))


# ------------------------------------------------------------------------------------------------------------ B_flat
class FlatQueryTok(Mo.QueryTok):
    """B with full self-attention among the 340 queries and no nested dropout. Codebooks stay one per group of 4 / 16 /
    64 / 256 positions (the generator interface is unchanged); the groups are then only a partition, not a hierarchy."""

    def __init__(self):
        super().__init__()
        self.causal.fill_(True)

    def loss(self, x):
        zq, commit, _ = self.quant(self.embed(x))
        rec = bce(self.dec_from_q(zq, None), x)
        return RECON_W * rec + commit, dict(bce=rec.item(), vq=commit.item())


# ------------------------------------------------------------------------------------------------------------ A_att
class SelfBlock(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = (t.view(B, N, self.h, D // self.h).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))


class LatentTF(nn.Module):
    """(B, 64, T, 8, 8) -> same shape; residual, output projection zero-initialized (starts as the identity)."""

    def __init__(self, d, layers=2, heads=4, d_lat=64, T=10):
        super().__init__()
        self.inp, self.pos = nn.Linear(d_lat, d), FourierPos(d)
        self.register_buffer("coords", grid_coords(T, 8, 8), persistent=False)
        self.blocks = nn.ModuleList([SelfBlock(d, heads) for _ in range(layers)])
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, d_lat)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, z):
        B, C, T, H, W = z.shape
        t = z.permute(0, 2, 3, 4, 1).reshape(B, T * H * W, C)
        h = self.inp(t) + self.pos(self.coords)
        for b in self.blocks:
            h = b(h)
        t = t + self.out(self.norm(h)).to(t.dtype)
        return t.view(B, T, H, W, C).permute(0, 4, 1, 2, 3)


A_ATT_WIDTH = 212   # chosen by tests/test_s2.py::test_param_match so that params(A_att) is within 2% of params(B)


class AttResidualTok(Mo.ResidualTok):
    def __init__(self, d=A_ATT_WIDTH):
        super().__init__()
        self.enc_tf, self.dec_tf = LatentTF(d), LatentTF(d)

    def latent_q(self, x):
        return self.enc_tf(self.tok.encode_latent(x))

    @torch.no_grad()
    def encode(self, x):
        return self.tok.vq.encode(self.latent_q(x))

    @torch.no_grad()
    def decode(self, codes, upto=3):
        return self.tok.decode_latent(self.dec_tf(self.tok.vq.cumulative(codes[:upto + 1])[-1]))

    def loss(self, x):
        zq, vq, _ = self.tok.vq(self.latent_q(x))
        rec = bce(self.tok.dec(self.dec_tf(zq)), x)
        return RECON_W * rec + vq, dict(bce=rec.item(), vq=float(vq.detach()))


# ------------------------------------------------------------------------------------------------------------ A_T
class TimeMap(nn.Module):
    """Learned linear map over time (init: area pooling down / linear interpolation up) plus a zero-initialized
    temporal residual conv on the 10-frame side."""

    def __init__(self, tin, tout, c=64):
        super().__init__()
        W = _area_matrix(tin, tout) if tout < tin else _linear_matrix(tin, tout)
        self.W = nn.Parameter(W)                      # (tout, tin)
        self.tb = TemporalBlock(c)
        self.down = tout < tin

    def forward(self, z):                             # (B, C, tin, H, W)
        if self.down:
            z = self.tb(z)
        z = torch.einsum("ot,bcthw->bcohw", self.W.to(z.dtype), z)
        return z if self.down else self.tb(z)


class TemporalResidualTok(nn.Module):
    kind = "A"

    def __init__(self):
        super().__init__()
        self.tok = VideoTokenizer(A_LEVELS, vocab=VOCAB, fine_drop=0.5, restart_threshold=RESTART)  # full = (4, 8, 8)
        self.tdown, self.tup = TimeMap(10, 4), TimeMap(4, 10)

    def latent_q(self, x):
        return self.tdown(self.tok.encode_latent(x).float())

    @torch.no_grad()
    def encode(self, x):
        return self.tok.vq.encode(self.latent_q(x))

    @torch.no_grad()
    def decode(self, codes, upto=3):
        return self.tok.decode_latent(self.tup(self.tok.vq.cumulative(codes[:upto + 1])[-1]))

    @torch.no_grad()
    def context(self, x5):
        return self.tok.encode_latent(x5)

    def loss(self, x):
        zq, vq, _ = self.tok.vq(self.latent_q(x))
        rec = bce(self.tok.dec(self.tup(zq)), x)
        return RECON_W * rec + vq, dict(bce=rec.item(), vq=float(vq.detach()))


# ------------------------------------------------------------------------------------------------------------ A_ovr
class OverrideGridTok(nn.Module):
    """Override composition on A's grids. The codebooks, EMA updates, dead-code restarts, linear upsampling and Phi convs
    are those of A's MultiscaleResidualVQ3D (reused as a container); only what each level quantizes and how the decoder
    combines the levels change."""
    kind = "A"

    def __init__(self, beta=0.25):
        super().__init__()
        self.tok = VideoTokenizer(A_LEVELS, vocab=VOCAB, fine_drop=0.0, restart_threshold=RESTART)
        self.tok.vq.full = (10, 8, 8)
        self.fuse = nn.Conv3d(4 * 64, 64, 1)
        with torch.no_grad():                         # init: the mean of the four level maps
            self.fuse.weight.zero_(); self.fuse.bias.zero_()
            for k in range(4):
                self.fuse.weight[torch.arange(64), k * 64 + torch.arange(64), 0, 0, 0] = 0.25
        self.drop = nn.Parameter(torch.zeros(4, 64))
        self.beta = beta

    def _maps(self, codes=None, soft=None, upto=None):
        """level maps (B, 64, 10, 8, 8) x 4 -> fused decoder input; levels > upto[b] replaced by their [DROP] map."""
        vq = self.tok.vq
        maps = [vq.embed_level(k, codes[k] if soft is None else None, None if soft is None else soft[k]) for k in range(4)]
        B = maps[0].shape[0]
        if upto is not None:
            upto = torch.as_tensor(upto, device=maps[0].device).view(-1).expand(B)
            maps = [torch.where((upto < k).view(B, 1, 1, 1, 1), self.drop[k].view(1, 64, 1, 1, 1).expand_as(m), m)
                    for k, m in enumerate(maps)]
        return self.fuse(torch.cat(maps, 1))

    @torch.no_grad()
    def encode(self, x):
        z = self.tok.encode_latent(x).float()
        vq = self.tok.vq
        return [vq._nearest(vq.to_level_grid(z, k).reshape(-1, 64), vq.cb(k)).view(z.shape[0], -1) for k in range(4)]

    @torch.no_grad()
    def decode(self, codes, upto=3):
        codes = list(codes) + [torch.zeros(codes[0].shape[0], GROUPS[g], dtype=torch.long, device=codes[0].device)
                               for g in range(len(codes), 4)]
        return self.tok.decode_latent(self._maps(codes, upto=None if upto >= 3 else upto))

    @torch.no_grad()
    def context(self, x5):
        return self.tok.encode_latent(x5)

    def loss(self, x):
        vq = self.tok.vq
        with torch.autocast("cuda", enabled=False):
            z = self.tok.encode_latent(x).float()
            z_ng = z.detach()
            init = self.training and not bool(vq.initialized)
            soft, lv = [], 0.0
            for k in range(4):
                flat = vq.to_level_grid(z_ng, k).reshape(-1, 64)
                if init:
                    vq._data_init(k, flat)
                idx = vq._nearest(flat, vq.cb(k))
                if self.training:
                    vq._ema(k, flat, idx)
                q = vq.cb(k)[idx].view(z.shape[0], -1, 64)
                u = vq.to_level_grid(z, k)                         # with gradient to the encoder
                soft.append(u + (q - u).detach())                  # straight-through per level
                lv = lv + self.beta * F.mse_loss(u, q.detach()) + F.mse_loss(vq.embed_level(k, idx.view(z.shape[0], -1)), z_ng)
            if init:
                vq.initialized.fill_(True)
            lv = lv / 4
            upto = nested_upto(z.shape[0], z.device) if self.training else None
            h = self._maps(soft=soft, upto=upto)
        rec = bce(self.tok.dec(h), x)
        return RECON_W * rec + lv, dict(bce=rec.item(), vq=float(lv.detach()))


# ------------------------------------------------------------------------------------------------------------ B_res
class ResidualQueryTok(Mo.QueryTok):
    """Residual composition under learned queries. Reuses every QueryTok parameter. Differences from B (ARMS.md):
    levels are encoded sequentially; level-g queries self-attend within their level only and cross-attend the residual
    memory feat(h - sg[sum_{h<g} d_h]); their content init pools the residual; the decoder transformer runs once per
    level (memory = that level's tokens) and outputs d_g; nested dropout truncates the sum of the d_g."""

    def _mem(self, r):
        B = r.shape[0]
        return self.feat(r.permute(0, 2, 3, 4, 1).reshape(B, 640, -1)) + self.pos(self.coords)

    def _queries(self, r, g):
        mem = self._mem(r)
        pooled = resize3d(r.float(), A_LEVELS[g], "area").flatten(2).transpose(1, 2)
        sl = slice(OFFS[g], OFFS[g + 1])
        q = self.qinit(pooled.to(mem.dtype)) + (self.queries[sl] + self.pos(self.qcoords[sl]))[None]
        for blk in self.qt:
            q = blk(q, mem, None)
        return self.to_c(self.qn(q))

    def _contrib(self, zq_g, g):
        B = zq_g.shape[0]
        sl = slice(OFFS[g], OFFS[g + 1])
        t = self.from_c(zq_g) + (self.tok_pos[sl] + self.pos(self.qcoords[sl]))[None]
        p = (self.pq + self.pos(self.coords))[None].expand(B, -1, -1)
        for blk in self.dt:
            p = blk(p, t)
        return self.to_lat(self.dn(p)).view(B, 10, 8, 8, self.d_lat).permute(0, 4, 1, 2, 3)

    def _quant_g(self, e, g, update, init):
        """per-level version of GroupVQ.forward (same EMA / restart rule, same cosine codebook)."""
        vq = self.vq
        e = vq.norm(e)
        if not bool(self.vq_on):
            return e, torch.zeros((), device=e.device), None
        f = e.detach().float().reshape(-1, vq.dc)
        if update and init:
            src = F.normalize(f[torch.randint(0, len(f), (vq.V,), device=f.device)] + 0.05 * torch.randn(vq.V, vq.dc, device=f.device), dim=-1)
            vq.cb[g].copy_(src); vq.w[g].copy_(src); vq.cs[g].fill_(1.0)
        cb = vq.cb[g]
        idx = (f.pow(2).sum(1, keepdim=True) + cb.pow(2).sum(1) - 2 * f @ cb.T).argmin(1)
        if update and not init:
            with torch.no_grad():
                oh = F.one_hot(idx, vq.V).float()
                vq.cs[g].mul_(vq.decay).add_(oh.sum(0), alpha=1 - vq.decay)
                vq.w[g].mul_(vq.decay).add_(oh.T @ f, alpha=1 - vq.decay)
                n = vq.cs[g].sum()
                sm = (vq.cs[g] + vq.eps) / (n + vq.V * vq.eps) * n
                vq.cb[g].copy_(F.normalize(vq.w[g] / sm[:, None], dim=-1))
                dead = vq.cs[g] < vq.restart
                nd = int(dead.sum())
                if nd:
                    src = F.normalize(f[torch.randint(0, len(f), (nd,), device=f.device)] + 0.01 * torch.randn(nd, vq.dc, device=f.device), dim=-1)
                    vq.cb[g][dead], vq.w[g][dead], vq.cs[g][dead] = src, src, 1.0
        idx = idx.view(e.shape[0], -1)
        zq = vq.cb[g][idx]
        commit = vq.beta * F.mse_loss(e, zq.detach())
        return e + (zq - e).detach(), commit, idx

    def _run(self, x, update):
        h = self.latent(x)
        r = h
        init = update and self.training and bool(self.vq_on) and not bool(self.vq.initialized)
        ds, codes, commit = [], [], 0.0
        for g in range(4):
            zq, c, idx = self._quant_g(self._queries(r, g), g, update and self.training, init)
            d = self._contrib(zq, g)
            ds.append(d); codes.append(idx); commit = commit + c
            r = r - d.detach().float()
        if init:
            self.vq.initialized.fill_(True)
        return ds, codes, commit

    def loss(self, x):
        ds, _, commit = self._run(x, update=True)
        B = x.shape[0]
        upto = nested_upto(B, x.device) if self.training else torch.full((B,), 3, device=x.device)
        lat = sum(torch.where((upto >= g).view(B, 1, 1, 1, 1), d, torch.zeros_like(d)) for g, d in enumerate(ds))
        rec = bce(self.dec_conv(lat), x)
        return RECON_W * rec + commit, dict(bce=rec.item(), vq=float(commit))

    @torch.no_grad()
    def encode(self, x):
        return self._run(x, update=False)[1]

    @torch.no_grad()
    def decode(self, codes, upto=3):
        lat = sum(self._contrib(self.vq.cb[g][codes[g]], g) for g in range(min(upto, len(codes) - 1) + 1))
        return torch.sigmoid(self.dec_conv(lat).float())


# ------------------------------------------------------------------------------------------------------------ factory
def make(arm):
    return dict(A=Mo.ResidualTok, B=Mo.QueryTok, B_flat=FlatQueryTok, A_att=AttResidualTok, A_T=TemporalResidualTok,
                A_ovr=OverrideGridTok, B_res=ResidualQueryTok)[arm]()


def n_params(m):
    return sum(p.numel() for p in m.parameters())
