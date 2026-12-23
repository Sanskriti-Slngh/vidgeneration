"""Joint three-level transformer with per-level noise conditioning and an optional L3-blind attention mask."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import config as C

N_C, N3, N2, N1 = 2, 2, 256, 512
SEG = (N_C, N3, N2, N1)
N_TOK = sum(SEG)


def patchify2(x):   # (B,2,16,32,32) -> (B,256,128)
    B = x.shape[0]
    return x.reshape(B, 2, 8, 2, 4, 8, 4, 8).permute(0, 1, 2, 4, 6, 3, 5, 7).reshape(B, 256, 128)


def unpatchify2(p):
    B = p.shape[0]
    return p.reshape(B, 2, 8, 4, 4, 2, 8, 8).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(B, 2, 16, 32, 32)


def patchify1(x):   # (B,3,16,32,32) -> (B,512,96)
    B = x.shape[0]
    return x.reshape(B, 3, 8, 2, 8, 4, 8, 4).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(B, 512, 96)


def unpatchify1(p):
    B = p.shape[0]
    return p.reshape(B, 8, 8, 8, 3, 2, 4, 4).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, 3, 16, 32, 32)


def sig_feat(s, dim=C.D_SIGMA):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=s.device) / half)
    a = s[..., None] * 1000 * f
    return torch.cat([a.sin(), a.cos()], -1)


def seg_apply(x, mods, fn):
    """x (B,N,d); mods (B,4,k*d): apply fn(x_seg, mod_seg) per level segment, mod broadcast over tokens."""
    outs, i = [], 0
    for l, n in enumerate(SEG):
        outs.append(fn(x[:, i:i + n], mods[:, l:l + 1]))
        i += n
    return torch.cat(outs, 1)


class Block(nn.Module):
    def __init__(s, d, heads, mlp):
        super().__init__()
        s.h = heads
        s.ln1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        s.ln2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        s.qkv = nn.Linear(d, 3 * d)
        s.proj = nn.Linear(d, d)
        s.fc1 = nn.Linear(d, mlp)
        s.fc2 = nn.Linear(mlp, d)
        s.mod = nn.Linear(C.D_SIGMA, 6 * d)
        nn.init.zeros_(s.mod.weight); nn.init.zeros_(s.mod.bias)

    def forward(s, x, emb, mask):
        B, N, d = x.shape
        m = s.mod(emb)                                   # (B,4,6d)
        sh1, sc1, g1, sh2, sc2, g2 = m.chunk(6, -1)
        y = seg_apply(s.ln1(x), torch.cat([sh1, sc1], -1), lambda a, mm: a * (1 + mm[..., d:]) + mm[..., :d])
        q, k, v = s.qkv(y).reshape(B, N, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = s.proj(y.transpose(1, 2).reshape(B, N, d))
        x = x + seg_apply(y, g1, lambda a, mm: a * mm)
        y = seg_apply(s.ln2(x), torch.cat([sh2, sc2], -1), lambda a, mm: a * (1 + mm[..., d:]) + mm[..., :d])
        y = s.fc2(F.gelu(s.fc1(y), approximate="tanh"))
        return x + seg_apply(y, g2, lambda a, mm: a * mm)


class Net(nn.Module):
    def __init__(s, d=C.D_MODEL, layers=C.LAYERS, heads=C.HEADS, mlp=C.MLP):
        super().__init__()
        s.d = d
        s.in_c = nn.Linear(C.DC, d); s.in3 = nn.Linear(C.D3, d)
        s.in2 = nn.Linear(128, d); s.in1 = nn.Linear(96, d)
        P = lambda *shape: nn.Parameter(torch.randn(*shape) * 0.02)
        s.lvl = P(4, d); s.slot = P(2, d); s.pt = P(8, d)
        s.py2 = P(4, d); s.px2 = P(4, d); s.py1 = P(8, d); s.px1 = P(8, d)
        s.semb = nn.Sequential(nn.Linear(C.D_SIGMA, C.D_SIGMA), nn.SiLU(), nn.Linear(C.D_SIGMA, C.D_SIGMA))
        s.blocks = nn.ModuleList([Block(d, heads, mlp) for _ in range(layers)])
        s.lnf = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        s.modf = nn.Linear(C.D_SIGMA, 2 * d)
        s.out3 = nn.Linear(d, C.D3); s.out2 = nn.Linear(d, 128); s.out1 = nn.Linear(d, 96)
        for m in (s.modf, s.out3, s.out2, s.out1):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def pos2(s):
        p = s.slot[:, None, None, None] + s.pt[None, :, None, None] + s.py2[None, None, :, None] + s.px2[None, None, None, :]
        return p.reshape(256, s.d)

    def pos1(s):
        p = s.pt[:, None, None] + s.py1[None, :, None] + s.px1[None, None, :]
        return p.reshape(512, s.d)

    @staticmethod
    def make_mask(blind, dev):
        B = blind.shape[0]
        m = torch.ones(B, 1, N_TOK, N_TOK, dtype=torch.bool, device=dev)
        # condition tokens never read L2/L1 (in either mode), so they cannot relay lower-level information to L3
        m[:, :, :N_C, N_C + N3:] = False
        m[blind, :, N_C:N_C + N3, N_C + N3:] = False
        return m

    def forward(s, cond, x3, x2, x1, s3, s2, s1, blind):
        B = cond.shape[0]
        tc = s.in_c(cond) + s.lvl[0] + s.slot
        t3 = s.in3(x3) + s.lvl[1] + s.slot
        t2 = s.in2(patchify2(x2)) + s.lvl[2] + s.pos2()
        t1 = s.in1(patchify1(x1)) + s.lvl[3] + s.pos1()
        x = torch.cat([tc, t3, t2, t1], 1)
        sig = torch.stack([torch.zeros_like(s3), s3, s2, s1], 1)          # (B,4)
        emb = s.semb(sig_feat(sig))                                         # (B,4,D_SIGMA)
        mask = s.make_mask(blind, x.device)
        for blk in s.blocks:
            x = blk(x, emb, mask)
        mf = s.modf(emb)
        x = seg_apply(s.lnf(x), mf, lambda a, mm: a * (1 + mm[..., s.d:]) + mm[..., :s.d])
        o3 = s.out3(x[:, N_C:N_C + N3])
        o2 = unpatchify2(s.out2(x[:, N_C + N3:N_C + N3 + N2]))
        o1 = unpatchify1(s.out1(x[:, N_C + N3 + N2:]))
        return o3, o2, o1


def n_params(m):
    return sum(p.numel() for p in m.parameters())
