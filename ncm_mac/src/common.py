"""Shared pieces: separable 3D area/linear resizing (device-agnostic, matches PyTorch's
adaptive_avg_pool and linear interpolation with align_corners=False), Fourier positions,
and a small pre-LN transformer with qk-norm and KV-cache support."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

# One place for everything that depends on the machine (Apple GPU or NVIDIA GPU).
DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def amp():
    return torch.autocast(DEV.type, dtype=torch.bfloat16)


def no_amp():
    return torch.autocast(DEV.type, enabled=False)


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    elif DEV.type == "mps":
        torch.mps.synchronize()


def empty_cache():
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    elif DEV.type == "mps":
        torch.mps.empty_cache()


def gpu_gb():
    if DEV.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    return torch.mps.driver_allocated_memory() / 1e9 if DEV.type == "mps" else 0.0


def _area_matrix(src: int, dst: int) -> torch.Tensor:
    W = torch.zeros(dst, src)
    for i in range(dst):
        s, e = (i * src) // dst, -((-(i + 1) * src) // dst)
        W[i, s:e] = 1.0 / (e - s)
    return W


def _linear_matrix(src: int, dst: int) -> torch.Tensor:
    W = torch.zeros(dst, src)
    if src == 1:
        W[:, 0] = 1.0
        return W
    scale = src / dst
    for j in range(dst):
        x = max((j + 0.5) * scale - 0.5, 0.0)
        i0 = min(int(math.floor(x)), src - 1)
        i1 = min(i0 + 1, src - 1)
        lam = x - i0
        W[j, i0] += 1.0 - lam
        W[j, i1] += lam
    return W


_cache: dict = {}


def _mat(kind: str, src: int, dst: int, device, dtype) -> torch.Tensor:
    key = (kind, src, dst, str(device), dtype)
    if key not in _cache:
        fn = _area_matrix if kind == "area" else _linear_matrix
        _cache[key] = fn(src, dst).to(device=device, dtype=dtype)
    return _cache[key]


def resize3d(z: torch.Tensor, size, kind: str) -> torch.Tensor:
    """z: (B, C, T, H, W) -> (B, C, *size). kind: 'area' (down) or 'linear' (up)."""
    for axis, dst in zip((2, 3, 4), size):
        src = z.shape[axis]
        if src == dst:
            continue
        M = _mat(kind, src, dst, z.device, z.dtype)
        z = torch.movedim(torch.movedim(z, axis, -1) @ M.T, -1, axis)
    return z


def grid_coords(t: int, h: int, w: int, t0: float = 0.0, t_span: float = 1.0) -> torch.Tensor:
    """Cell-centre coordinates (t*h*w, 3); time mapped to [t0, t0 + t_span], space to [0, 1]."""
    tt = t0 + (torch.arange(t) + 0.5) / t * t_span
    yy = (torch.arange(h) + 0.5) / h
    xx = (torch.arange(w) + 0.5) / w
    g = torch.stack(torch.meshgrid(tt, yy, xx, indexing="ij"), -1)
    return g.reshape(-1, 3)


class FourierPos(nn.Module):
    def __init__(self, d_model: int, n_freq: int = 6):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        self.proj = nn.Linear(3 * 2 * n_freq, d_model)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[..., None] * self.freqs
        return self.proj(torch.cat([x.sin(), x.cos()], -1).flatten(-2))


class Attention(nn.Module):
    def __init__(self, d: int, n_head: int):
        super().__init__()
        self.nh, self.hd = n_head, d // n_head
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.qn = nn.RMSNorm(self.hd)
        self.kn = nn.RMSNorm(self.hd)

    def forward(self, x, mask=None, past=None, segments=None):
        """segments: list of (q_start, q_end, [(kv_start, kv_end), ...], mask or None) covering all queries
        in order. Equivalent to one masked attention over the packed sequence, but only materialises the
        allowed blocks (MPS has no flash attention, so a full (N x N) map per head does not fit in memory)."""
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        if past is not None:
            k = torch.cat([past[0], k], 2)
            v = torch.cat([past[1], v], 2)
        if segments is None:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            outs = []
            for qs, qe, ranges, smask in segments:
                if len(ranges) == 1:
                    kk, vv = k[:, :, ranges[0][0]:ranges[0][1]], v[:, :, ranges[0][0]:ranges[0][1]]
                else:
                    kk = torch.cat([k[:, :, a:b] for a, b in ranges], 2)
                    vv = torch.cat([v[:, :, a:b] for a, b in ranges], 2)
                outs.append(F.scaled_dot_product_attention(q[:, :, qs:qe], kk, vv, attn_mask=smask))
            o = torch.cat(outs, 2)
        return self.proj(o.transpose(1, 2).reshape(B, N, D)), (k, v)


class Block(nn.Module):
    def __init__(self, d: int, n_head: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, n_head)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))

    def forward(self, x, mask=None, past=None, segments=None):
        a, kv = self.attn(self.ln1(x), mask, past, segments)
        x = x + a
        return x + self.mlp(self.ln2(x)), kv


class Transformer(nn.Module):
    def __init__(self, d: int, n_layer: int, n_head: int):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.checkpoint = False  # recompute blocks in backward (memory)
        self.apply(self._init)
        for b in self.blocks:  # GPT-2 style scaled init of residual projections
            nn.init.normal_(b.attn.proj.weight, std=0.02 / math.sqrt(2 * n_layer))
            nn.init.normal_(b.mlp[2].weight, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, mask=None, past=None, segments=None):
        """past: list (per layer) of (k, v) to prepend; returns (normed output, per-layer (k, v))."""
        kvs = []
        for i, b in enumerate(self.blocks):
            if self.checkpoint and self.training and torch.is_grad_enabled():
                x, kv = torch.utils.checkpoint.checkpoint(b, x, mask, None, segments, use_reentrant=False)
            else:
                x, kv = b(x, mask, None if past is None else past[i], segments)
            kvs.append(kv)
        return self.ln_f(x), kvs


def sample_logits(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0):
    """logits (..., V) -> sampled indices (...). temperature 0 = argmax."""
    logits = logits.float()
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k and top_k < logits.shape[-1]:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sl, si = torch.sort(logits, descending=True, dim=-1)
        p = sl.softmax(-1)
        remove = (p.cumsum(-1) - p) > top_p
        sl = sl.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, si, sl)
    probs = logits.softmax(-1)
    shp = probs.shape
    return torch.multinomial(probs.reshape(-1, shp[-1]), 1).view(shp[:-1])
