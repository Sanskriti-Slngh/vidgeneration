"""Wan 2.1 1.3B with random weights, an instrumented block, and block-sparse attention with real gathering."""
import time
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx.utils import tree_flatten, tree_map
from wanlib.attention import _linear_dtype
from wanlib.config import WanModelConfig
from wanlib.rope import rope_apply
from wanlib.transformer import WanAttentionBlock
from wanlib.wan_2 import WanModel
from analytic import GRIDS
BF = mx.bfloat16; KB = 120  # key-block size: divides every token count used


def cast(m, scale=1.0):
    """16-bit weights, modulation kept in 32 bit as in the original code."""
    m.update(tree_map(lambda p: p, m.parameters())); flat = [(k, (v * scale if "weight" in k and v.ndim > 1 else v).astype(mx.float32 if "modulation" in k else BF)) for k, v in tree_flatten(m.parameters())]; m.load_weights(flat); mx.eval(m.parameters()); return m


def build(layers=30, scale=1.0):
    c = WanModelConfig(num_layers=0); m = cast(WanModel(c), scale)
    for _ in range(layers):
        m.blocks.append(cast(WanAttentionBlock(c.dim, c.ffn_dim, c.num_heads, c.window_size, c.qk_norm, c.cross_attn_norm, c.eps), scale)); mx.clear_cache()
    return m


def inputs(m, L, B):
    """Everything a block needs, with the once-per-video parts (text keys and values, position table) prepared beforehand, as the original code does."""
    g = GRIDS[L]; x = mx.random.normal((B, L, 1536)); ctx = mx.random.normal((B, 512, 1536)).astype(BF); kw = dict(e=mx.random.normal((B, 1, 6, 1536)) * .1, seq_lens=[L] * B, grid_sizes=[g] * B, freqs=m.freqs, context=ctx, context_lens=None, rope_cos_sin=m.prepare_rope([g] * B), attn_mask=None, cross_kv_cache=m.blocks[0].cross_attn.prepare_kv(ctx)); mx.eval(x, ctx, kw["e"], *kw["rope_cos_sin"], *kw["cross_kv_cache"]); return x, kw


def timed(f, *a, **k):
    t = time.perf_counter(); o = f(*a, **k); mx.eval(o); return time.perf_counter() - t, o


PARTS = ["norm_mod", "qkv", "rope", "attention", "out", "cross", "ffn"]; GROUP = dict(norm_mod="norm, scale, add", rope="position rotation", attention="self-attention proper", qkv="its projections", out="its projections", cross="cross-attention", ffn="feed-forward")


def qkv_rope(a, x, kw, rope=True):
    b, s, _ = x.shape; n, d = a.num_heads, a.head_dim; w = x.astype(BF); q, k, v = a.norm_q(a.q(w)).reshape(b, s, n, d), a.norm_k(a.k(w)).reshape(b, s, n, d), a.v(w).reshape(b, s, n, d); return (q, k, v) if not rope else spin(q, k, v, kw)


def spin(q, k, v, kw):
    r = lambda z: rope_apply(z.astype(mx.float32), kw["grid_sizes"], kw["freqs"], precomputed_cos_sin=kw["rope_cos_sin"]).astype(BF).transpose(0, 2, 1, 3); return r(q), r(k), v.transpose(0, 2, 1, 3)


def instrumented(B_, x, kw):
    """The block's own operations in order, each forced to finish. Returns seconds per part and the output."""
    T = dict.fromkeys(PARTS, 0.0); a = B_.self_attn

    def run(p, f):
        t = time.perf_counter(); o = f(); mx.eval(o); T[p] += time.perf_counter() - t; return o

    def head():
        m = B_.modulation + kw["e"]; e = [m[:, :, i, :] for i in range(6)]; return [B_.norm1(x) * (1 + e[1]) + e[0]] + e
    xm, *e = run("norm_mod", head); q, k, v = run("qkv", lambda: qkv_rope(a, xm, kw, False)); q, k, v = run("rope", lambda: spin(q, k, v, kw)); o = run("attention", lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale))
    y = run("out", lambda: a.o(o.transpose(0, 2, 1, 3).reshape(*x.shape))); x = run("norm_mod", lambda: x + y * e[2]); x = run("cross", lambda: x + B_.cross_attn(B_.norm3(x), kw["context"], None, kv_cache=kw["cross_kv_cache"])); z = run("norm_mod", lambda: B_.norm2(x) * (1 + e[4]) + e[3]); y = run("ffn", lambda: B_.ffn(z)); x = run("norm_mod", lambda: x + y * e[5]); return T, x


def choose(q, k, G, keep):
    """Key blocks with the highest score for each query group (pooled queries times pooled keys, averaged over heads)."""
    B, H, L, D = q.shape; qm = q.reshape(B, H, L // G, G, D).mean(3); km = k.reshape(B, H, L // KB, KB, D).mean(3); s = (qm @ km.transpose(0, 1, 3, 2)).mean((0, 1)); return mx.sort(mx.argpartition(-s, keep - 1, axis=-1)[:, :keep], axis=-1)


def sparse(q, k, v, density, G, idx=None, limit=400e6):
    """Exact attention on the chosen key blocks only. G = tokens per query group. Gathering and selection are part of the work."""
    B, H, L, D = q.shape; nb, ng = L // KB, L // G; keep = max(1, round(density * nb)); idx = choose(q, k, G, keep) if idx is None else idx
    kb, vb = (z.reshape(B, H, nb, KB, D) for z in (k, v)); per = max(1, int(limit // (2 * B * H * keep * KB * D * 2))); out = []
    for i in range(0, ng, per):
        j = idx[i:i + per]; n = j.shape[0]; take = lambda z: z[:, :, j].transpose(0, 2, 1, 3, 4, 5).reshape(B * n, H, keep * KB, D); Q = q[:, :, i * G:(i + n) * G].reshape(B, H, n, G, D).transpose(0, 2, 1, 3, 4).reshape(B * n, H, G, D)
        o = mx.fast.scaled_dot_product_attention(Q, take(k if False else kb), take(vb), scale=D ** -.5).reshape(B, n, H, G, D).transpose(0, 2, 1, 3, 4).reshape(B, H, n * G, D); mx.eval(o); out.append(o)
    return mx.concatenate(out, 2)


def step_inputs(m, L, B):
    f, h, w = GRIDS[L]; ctx = mx.random.normal((B, 512, 1536)).astype(BF); kv = m.prepare_cross_kv(ctx); r = m.prepare_rope([(f, h, w)] * B); z = mx.random.normal((16, f, 2 * h, 2 * w)); mx.eval(ctx, kv, r, z); return z, ctx, kv, r


def forward(m, z, t, ctx, kv, r, L, B):
    return m([z] * B, mx.array([t] * B), ctx, L, cross_kv_caches=kv, rope_cos_sin=r)
