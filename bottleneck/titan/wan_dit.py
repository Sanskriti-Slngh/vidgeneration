"""Wan 2.1 1.3B transformer for timing. Same arithmetic and weight names as the official code (tests.py checks this),
but: attention goes through PyTorch's memory-efficient kernel, precision is explicit (no autocast), and every part can be timed."""
import time, torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
DIM, FFN, HEADS, LAYERS, HEAD_DIM = 1536, 8960, 12, 30, 128
KERNEL, PROJ, POS, CROSS, FEED, NORM = "attention kernel", "attention projections", "query/key norm and rotary positions", "cross-attention", "feed-forward", "norms, modulation, residual adds"
PARTS = [KERNEL, PROJ, POS, CROSS, FEED, NORM]
BACKEND = {"efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH, "flash": SDPBackend.FLASH_ATTENTION}


class Timeline:
    """mark(label): the time since the previous mark belongs to `label`. On the GPU the marks are events inside the command queue, so the forward pass is never interrupted."""
    def __init__(self, cuda, on=True): self.cuda, self.on, self.ev = cuda, on, []
    def stamp(self):
        if not self.cuda: return time.perf_counter()
        e = torch.cuda.Event(enable_timing=True); e.record(); return e
    def start(self): self.ev = [(None, self.stamp())]
    def __call__(self, label):
        if self.on: self.ev.append((label, self.stamp()))
    def stop(self):
        """-> total ms, {label: ms}"""
        self.ev.append(("end", self.stamp()))
        if self.cuda: torch.cuda.synchronize()
        d = (lambda a, b: a.elapsed_time(b)) if self.cuda else (lambda a, b: (b - a) * 1e3); out = {}
        for (_, a), (l, b) in zip(self.ev, self.ev[1:]): out[l] = out.get(l, 0.0) + d(a, b)
        return d(self.ev[0][1], self.ev[-1][1]), out


class RMSNorm(nn.Module):
    def __init__(self, d): super().__init__(); self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x):
        y = x.float(); return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)).type_as(x) * self.weight.float()


def rope_table(grid, device, dtype=torch.complex64):
    """rotations for every token of a (frames, height, width) grid, split over the head as in the official code"""
    f, h, w = grid; d = HEAD_DIM; p = lambda n, d: torch.polar(torch.ones(n, d // 2, dtype=torch.float64), torch.outer(torch.arange(n), 1.0 / torch.pow(10000, torch.arange(0, d, 2).to(torch.float64) / d)))
    a, b, c = p(f, d - 4 * (d // 6)), p(h, 2 * (d // 6)), p(w, 2 * (d // 6))
    return torch.cat([a.view(f, 1, 1, -1).expand(f, h, w, -1), b.view(1, h, 1, -1).expand(f, h, w, -1), c.view(1, 1, w, -1).expand(f, h, w, -1)], -1).reshape(f * h * w, 1, -1).to(device=device, dtype=dtype)


def rotate(x, table):
    """x: [1, tokens, heads, head_dim]. The official code does this in 64 bits, which Turing gaming cards run at 1/32 speed; 32 bits is the default here."""
    real = torch.float64 if table.dtype == torch.complex128 else torch.float32
    return torch.view_as_real(torch.view_as_complex(x.to(real).unflatten(-1, (-1, 2)).contiguous()) * table).flatten(-2).float()


class Attention(nn.Module):
    def __init__(self):
        super().__init__(); self.q, self.k, self.v, self.o = (nn.Linear(DIM, DIM) for _ in range(4)); self.norm_q, self.norm_k = RMSNorm(DIM), RMSNorm(DIM); self.backend = "efficient"

    def attend(self, q, k, v):
        with sdpa_kernel(BACKEND[self.backend]): return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).flatten(2)

    def forward(self, x, mark, table=None, context=None):
        s = lambda t: t.unflatten(-1, (HEADS, HEAD_DIM)); dt = self.q.weight.dtype
        if context is not None:  # text
            c = context; y = self.o(self.attend(s(self.norm_q(self.q(x))).to(dt), s(self.norm_k(self.k(c))).to(dt), s(self.v(c)))); mark(CROSS); return y
        q, k, v = self.q(x), self.k(x), s(self.v(x)); mark(PROJ)
        q = rotate(s(self.norm_q(q)), table).to(dt); k = rotate(s(self.norm_k(k)), table).to(dt); mark(POS)
        y = self.attend(q, k, v); mark(KERNEL)
        y = self.o(y); mark(PROJ); return y


class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.self_attn, self.cross_attn = Attention(), Attention(); self.norm3 = nn.LayerNorm(DIM, 1e-6); self.ffn = nn.Sequential(nn.Linear(DIM, FFN), nn.GELU(approximate="tanh"), nn.Linear(FFN, DIM)); self.modulation = nn.Parameter(torch.randn(1, 6, DIM) / DIM ** .5)

    def forward(self, x, e, context, table, mark):
        """x stays in 32 bits, as in the official code; only the matrix layers and attention use the weights' precision"""
        dt = self.ffn[0].weight.dtype; ln = lambda x: F.layer_norm(x, (DIM,), eps=1e-6); e = (self.modulation.float() + e).chunk(6, 1)
        h = (ln(x) * (1 + e[1]) + e[0]).to(dt); mark(NORM)
        y = self.self_attn(h, mark, table=table)
        x = x + y.float() * e[2]; h = F.layer_norm(x, (DIM,), self.norm3.weight.float(), self.norm3.bias.float(), 1e-6).to(dt); mark(NORM)
        y = self.cross_attn(h, mark, context=context)
        x = x + y; h = (ln(x) * (1 + e[4]) + e[3]).to(dt); mark(NORM)
        y = self.ffn(h); mark(FEED)
        x = x + y.float() * e[5]; mark(NORM); return x


class Head(nn.Module):
    def __init__(self): super().__init__(); self.head = nn.Linear(DIM, 64); self.modulation = nn.Parameter(torch.randn(1, 2, DIM) / DIM ** .5)
    def forward(self, x, e): e = (self.modulation.float() + e.unsqueeze(1)).chunk(2, 1); return self.head((F.layer_norm(x, (DIM,), eps=1e-6) * (1 + e[1]) + e[0]).to(self.head.weight.dtype))


class Wan(nn.Module):
    def __init__(self, layers=LAYERS):
        super().__init__(); L = nn.Linear
        self.patch_embedding = nn.Conv3d(16, DIM, (1, 2, 2), (1, 2, 2)); self.text_embedding = nn.Sequential(L(4096, DIM), nn.GELU(approximate="tanh"), L(DIM, DIM)); self.time_embedding = nn.Sequential(L(256, DIM), nn.SiLU(), L(DIM, DIM)); self.time_projection = nn.Sequential(nn.SiLU(), L(DIM, DIM * 6))
        self.blocks = nn.ModuleList(Block() for _ in range(layers)); self.head = Head()

    def times(self, t):
        dt = self.time_embedding[0].weight.dtype; p = torch.outer(t.double(), torch.pow(10000, -torch.arange(128, device=t.device).double() / 128)); e = self.time_embedding(torch.cat([p.cos(), p.sin()], 1).to(dt)); return e.float(), self.time_projection(e).float().unflatten(1, (6, DIM))

    def text(self, c): c = F.pad(c, (0, 0, 0, 512 - c.shape[0])).unsqueeze(0); return self.text_embedding(c.to(self.text_embedding[0].weight.dtype))

    def forward(self, z, t, c, table, mark=lambda l: None):
        """z: [16, frames, height, width], one guidance branch"""
        f, h, w = z.shape[1], z.shape[2] // 2, z.shape[3] // 2; x = self.patch_embedding(z.unsqueeze(0).to(self.patch_embedding.weight.dtype)).flatten(2).transpose(1, 2).float(); e, e0 = self.times(t); c = self.text(c); mark("embeddings and output layer")
        for b in self.blocks: x = b(x, e0, c, table, mark)
        x = self.head(x, e)[0].view(f, h, w, 1, 2, 2, 16); x = torch.einsum("fhwpqrc->cfphqwr", x).reshape(16, f, h * 2, w * 2).float(); mark("embeddings and output layer"); return x


def build(device, dtype, layers=LAYERS, weights=None, seed=0):
    """Random weights unless a file is given (speed does not depend on the values). Time and modulation weights stay in 32 bits, as in the official code."""
    with torch.device("meta"): m = Wan(layers)
    m = m.to_empty(device=device); torch.manual_seed(seed)
    if weights:
        from safetensors.torch import load_file
        W = {k.removeprefix("model.diffusion_model."): v for k, v in load_file(weights).items()}; W = {k: v for k, v in W.items() if not (k.startswith("blocks.") and int(k.split(".")[1]) >= layers)}; m.load_state_dict({k: v.float() for k, v in W.items()})
    else:
        with torch.no_grad():
            for n, p in m.named_parameters(): p.zero_() if n.endswith("bias") else p.fill_(1.0) if "norm" in n else p.normal_(0, DIM ** -.5)
    keep = ("time_", "modulation", "norm")
    for n, p in m.named_parameters(): p.requires_grad_(False); p.data = p.data.to(torch.float32 if any(k in n for k in keep) else dtype)
    return m.eval()
