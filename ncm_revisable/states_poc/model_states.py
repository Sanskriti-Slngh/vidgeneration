"""Two-level transformer over condition, concept (L3) and per-frame state (L2) tokens."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import config3 as K
from config3 import C
import model as M   # sig_feat reused

N_C, N3, N2 = 2, 2, 2 * C.T
SEG = (N_C, N3, N2)
N_TOK = sum(SEG)


def seg_apply(x, mods, fn):
    outs, i = [], 0
    for l, n in enumerate(SEG):
        outs.append(fn(x[:, i:i + n], mods[:, l:l + 1]))
        i += n
    return torch.cat(outs, 1)


class Block(nn.Module):
    """Same structure as model.Block (pre-LN, per-level adaLN-zero), with the 3-segment token layout."""
    def __init__(s, d, heads, mlp):
        super().__init__()
        s.h = heads
        s.ln1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        s.ln2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        s.qkv = nn.Linear(d, 3 * d); s.proj = nn.Linear(d, d)
        s.fc1 = nn.Linear(d, mlp); s.fc2 = nn.Linear(mlp, d)
        s.mod = nn.Linear(K.D_SIGMA, 6 * d)
        nn.init.zeros_(s.mod.weight); nn.init.zeros_(s.mod.bias)

    def forward(s, x, emb, mask):
        B, N, d = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = s.mod(emb).chunk(6, -1)
        ada = lambda a, mm: a * (1 + mm[..., d:]) + mm[..., :d]
        y = seg_apply(s.ln1(x), torch.cat([sh1, sc1], -1), ada)
        q, k, v = s.qkv(y).reshape(B, N, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = s.proj(y.transpose(1, 2).reshape(B, N, d))
        x = x + seg_apply(y, g1, lambda a, mm: a * mm)
        y = seg_apply(s.ln2(x), torch.cat([sh2, sc2], -1), ada)
        y = s.fc2(F.gelu(s.fc1(y), approximate="tanh"))
        return x + seg_apply(y, g2, lambda a, mm: a * mm)


class Net(nn.Module):
    def __init__(s, d=K.D_MODEL, layers=K.LAYERS, heads=K.HEADS, mlp=K.MLP):
        super().__init__()
        s.d = d
        s.in_c = nn.Linear(C.DC, d); s.in3 = nn.Linear(C.D3, d); s.in2 = nn.Linear(K.D_STATE, d)
        P = lambda *shape: nn.Parameter(torch.randn(*shape) * 0.02)
        s.lvl = P(3, d); s.slot = P(2, d); s.frame = P(C.T, d)
        s.semb = nn.Sequential(nn.Linear(K.D_SIGMA, K.D_SIGMA), nn.SiLU(), nn.Linear(K.D_SIGMA, K.D_SIGMA))
        s.blocks = nn.ModuleList([Block(d, heads, mlp) for _ in range(layers)])
        s.lnf = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        s.modf = nn.Linear(K.D_SIGMA, 2 * d)
        s.out3 = nn.Linear(d, C.D3); s.out2 = nn.Linear(d, K.D_STATE)
        for m in (s.modf, s.out3, s.out2):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    @staticmethod
    def make_mask(blind, dev):
        B = blind.shape[0]
        m = torch.ones(B, 1, N_TOK, N_TOK, dtype=torch.bool, device=dev)
        m[:, :, :N_C, N_C + N3:] = False                 # condition tokens never read L2
        m[blind, :, N_C:N_C + N3, N_C + N3:] = False     # L3_BLIND: concept tokens cannot read L2
        return m

    def forward(s, cond, x3, x2, s3, s2, blind):
        B = cond.shape[0]
        tc = s.in_c(cond) + s.lvl[0] + s.slot
        t3 = s.in3(x3) + s.lvl[1] + s.slot
        t2 = s.in2(x2) + s.lvl[2] + s.slot[:, None] + s.frame[None]          # (B,2,T,d)
        x = torch.cat([tc, t3, t2.reshape(B, N2, s.d)], 1)
        sig = torch.stack([torch.zeros_like(s3), s3, s2], 1)
        emb = s.semb(M.sig_feat(sig, K.D_SIGMA))
        mask = s.make_mask(blind, x.device)
        for blk in s.blocks:
            x = blk(x, emb, mask)
        mf = s.modf(emb)
        x = seg_apply(s.lnf(x), mf, lambda a, mm: a * (1 + mm[..., s.d:]) + mm[..., :s.d])
        o3 = s.out3(x[:, N_C:N_C + N3])
        o2 = s.out2(x[:, N_C + N3:]).reshape(B, 2, C.T, K.D_STATE)
        return o3, o2


def n_params(m):
    return sum(p.numel() for p in m.parameters())
