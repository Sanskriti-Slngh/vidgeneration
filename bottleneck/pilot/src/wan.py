"""Wan 2.1 1.3B with its trained weights: loading, one guided model call, a plain first-order sampler, decoding."""
import os, sys, time, json, numpy as np, mlx.core as mx
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(HERE, "..", "exp1")]
from mlx.utils import tree_flatten
from wanlib.config import WanModelConfig
from wanlib.wan_2 import WanModel
from wanlib.transformer import WanAttentionBlock
from wanlib.rope import rope_precompute_cos_sin
from check_text import pt
GRID, SHAPE, STEPS, SHIFT, GUIDE = (5, 30, 52), (16, 5, 60, 104), 12, 8.0, 6.0  # shift 8 and guidance 6: the values Wan's authors recommend for the 1.3B model


def sigmas(n=STEPS, shift=SHIFT):
    s = np.linspace(1, 1 / 1000, n + 1)[:-1]; return np.append(shift * s / (1 + (shift - 1) * s), 0.0)  # as in the official scheduler


class Wan:
    def __init__(self, fuse=True):
        c = WanModelConfig(num_layers=0); m = WanModel(c); m.blocks = [WanAttentionBlock(c.dim, c.ffn_dim, c.num_heads, c.window_size, c.qk_norm, c.cross_attn_norm, c.eps) for _ in range(30)]; W = []
        for k, v in mx.load(os.path.join(HERE, "weights/wan2.1_t2v_1.3B_bf16.safetensors")).items():
            k = k.removeprefix("model.diffusion_model.")
            for a, b in (("ffn.0.", "ffn.fc1."), ("ffn.2.", "ffn.fc2."), ("text_embedding.0", "text_embedding_0"), ("text_embedding.2", "text_embedding_1"), ("time_embedding.0", "time_embedding_0"), ("time_embedding.2", "time_embedding_1"), ("time_projection.1", "time_projection"), ("patch_embedding.", "patch_embedding_proj.")): k = k.replace(a, b)
            if k == "patch_embedding_proj.weight": v = v.reshape(1536, 64)
            W.append((k, v.astype(mx.float32) if "modulation" in k else v))
        have = {k: v.shape for k, v in tree_flatten(m.parameters()) if k not in ("freqs", "_inv_freq")}; assert {k: v.shape for k, v in W} == have, "weights do not fit the model"
        m.load_weights(W, strict=False); mx.eval(m.parameters()); self.m = m; self.calls = 0; self.rope = rope_precompute_cos_sin([GRID] * 2, m.freqs, dtype=mx.float32); mx.eval(self.rope); self.fuse = fuse

    def prompt(self, pos, neg):
        """Text first, negative second; everything that is the same at every step is computed once."""
        ctx = self.m.embed_text([mx.array(pos).astype(mx.bfloat16), mx.array(neg).astype(mx.bfloat16)]); kv = self.m.prepare_cross_kv(ctx); mx.eval(ctx, kv); self.ctx, self.kv = ctx, kv; kw = dict(seq_lens=[7800] * 2, grid_sizes=[GRID] * 2, context_lens=None, attn_mask=None, freqs=self.m.freqs)
        f = [(lambda x, e, c, k, v, co, si, b=b: b(x, e=e, context=c, cross_kv_cache=(k, v), rope_cos_sin=(co, si), **kw)) for b in self.m.blocks]; self.run = [mx.compile(g) for g in f] if self.fuse else f; return self

    def call(self, z, sigma, residual=None, split=False):
        """Guided velocity at noise level sigma. With `residual`, the 30 blocks are not run and their earlier contribution is added instead (what TeaCache does)."""
        m = self.m; p, _ = m._patchify(z); x0 = mx.broadcast_to(p, (2,) + p.shape[1:]).astype(mx.float32); t = mx.array([float(int(sigma * 1000))] * 2); s = t[:, None] * m._inv_freq
        e = m.time_embedding_1(m.time_embedding_act(m.time_embedding_0(mx.concatenate([mx.cos(s), mx.sin(s)], -1)))); e0 = m.time_projection(m.time_projection_act(e)).reshape(2, 1, 6, 1536)
        if residual is None:
            x = x0; self.calls += 1
            if split:  # same arithmetic, the two guidance branches one after the other
                x = mx.concatenate([self._branch(x0[i:i + 1], e0[i:i + 1], i) for i in (0, 1)])
            else:
                for f, (k, v) in zip(self.run, self.kv): x = f(x, e0, self.ctx, k, v, *self.rope)
            residual = x - x0
        else: x = x0 + residual
        c, u = m.unpatchify(m.head(x, e), [GRID] * 2); v = (u.astype(mx.float32) + GUIDE * (c.astype(mx.float32) - u.astype(mx.float32))); mx.eval(v, residual); return v, residual

    def _branch(self, x, e0, i):
        r = rope_precompute_cos_sin([GRID], self.m.freqs, dtype=mx.float32)
        for b, (k, v) in zip(self.m.blocks, self.kv): x = b(x, e=e0, context=self.ctx[i:i + 1], cross_kv_cache=(k[i:i + 1], v[i:i + 1]), rope_cos_sin=r, seq_lens=[7800], grid_sizes=[GRID], context_lens=None, attn_mask=None, freqs=self.m.freqs)
        return x

    def drop(self): self.m = self.run = self.kv = self.ctx = None; mx.clear_cache()


def noise(seed): return mx.array(np.random.default_rng(seed).standard_normal(SHAPE).astype(np.float32))
def rel(a, b): return float(mx.linalg.norm((a - b).reshape(-1)) / mx.linalg.norm(b.reshape(-1)))


class Decoder:
    def __init__(self, dtype=mx.float16):
        from wanlib import vae as V, decode_vae; from mlx.utils import tree_map; decode_vae.BUDGET = 32 * 2 ** 20; self.v = V.WanVAE(16); W = []
        for k, p in mx.load(os.path.join(HERE, "decoder/wan_2.1_vae.safetensors")).items():
            if k.startswith(("encoder", "conv1.")): continue
            W.append((k, p.astype(dtype)))
        have = dict(tree_flatten(self.v.parameters())); fix = []
        for k, p in W:
            h = have[k]
            if p.ndim == 4 and "gamma" not in k: p = p.transpose(0, 2, 3, 1)
            elif p.ndim == 5: p = p.transpose(0, 2, 3, 4, 1)
            assert p.shape == h.shape, (k, p.shape, h.shape); fix.append((k, p))
        assert {k for k, _ in fix} == {k for k in have if k.split(".")[0] in ("conv2", "decoder")}; self.v.load_weights(fix, strict=False); self.v.update(tree_map(lambda p: p.astype(dtype), self.v.parameters())); mx.eval(self.v.parameters())

    def __call__(self, z):
        from wanlib.decode_vae import decode_causal
        o = decode_causal(self.v, z[None])[0]; mx.eval(o); r = np.array(o).transpose(1, 2, 3, 0); mx.clear_cache(); return r  # frames x H x W x 3 in -1..1
