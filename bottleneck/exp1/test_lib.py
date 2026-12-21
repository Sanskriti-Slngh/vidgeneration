"""Correctness before speed. Small sizes."""
import sys, mlx.core as mx, numpy as np
from mlx.utils import tree_flatten
import lib
from lib import *
GRIDS[1200] = (5, 12, 20); mx.random.seed(0); m = build(1); ok = []
def check(n, c, extra=""): ok.append(c); print("PASS" if c else "FAIL", n, extra)
rel = lambda a, b: float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).mean() / mx.abs(b.astype(mx.float32)).mean())
p1 = sum(v.size for _, v in tree_flatten(m.blocks[0].parameters())); rest = sum(v.size for k, v in tree_flatten(m.parameters()) if not k.startswith("blocks") and k not in ("freqs",)); n = 30 * p1 + rest; check("parameters match the published 5.68 GB file of 32-bit weights", abs(4 * n / 1e9 - 5.68) < .02, f"{n / 1e9:.3f} billion = {4 * n / 1e9:.2f} GB")
x, kw = inputs(m, 1200, 2); T, y = instrumented(m.blocks[0], x, kw); y0 = m.blocks[0](x, **kw); check("instrumented block gives the original output", rel(y, y0) < 2e-3, f"{rel(y, y0):.1e}"); check("outputs are finite", bool(mx.isfinite(y0).all()))
q, k, v = qkv_rope(m.blocks[0].self_attn, x, kw); full = mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -.5); noise = rel(mx.fast.scaled_dot_product_attention(q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), scale=128 ** -.5), full)
for G in (120, 240):
    check(f"sparse at 100% equals full, group {G}", rel(sparse(q, k, v, 1.0, G), full) < 3 * noise + 1e-3, f"{rel(sparse(q, k, v, 1.0, G), full):.1e} (16-bit rounding {noise:.1e})")
    idx = choose(q, k, G, 3); mask = np.zeros((1200, 1200), bool)
    for i, r in enumerate(np.array(idx)):
        for j in r: mask[i * G:(i + 1) * G, j * KB:(j + 1) * KB] = True
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -.5, mask=mx.array(mask)); a = sparse(q, k, v, .3, G, idx); check(f"sparse at 30% equals masked full attention, group {G}", rel(a, ref) < 3 * noise + 1e-3, f"{rel(a, ref):.1e}; differs from full by {rel(a, full):.1e}")
z, ctx, kv, r = step_inputs(m, 1200, 2); o = forward(m, z, 500.0, ctx, kv, r, 1200, 2); check("whole model returns the latent shape", len(o) == 2 and o[0].shape == z.shape)
sys.exit(not all(ok))
