"""MEASURED side of experiment 1. One process, one condition at a time, random order. -> raw.json (every single timing is kept)"""
import json, os, random, subprocess, sys, time
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx.utils import tree_flatten, tree_map
import lib
from lib import *
from analytic import GRIDS
H = os.path.dirname(os.path.abspath(__file__)); R = {}; QUICK = "quick" in sys.argv; random.seed(0); mx.random.seed(0)


def load():
    out = subprocess.run(["ps", "-Ao", "%cpu,comm"], capture_output=True, text=True).stdout.splitlines()[1:]; p = sorted(((float(l.split(None, 1)[0]), l.split(None, 1)[1].split("/")[-1]) for l in out), reverse=True); return dict(cpu_total=round(sum(a for a, _ in p), 1), top=[f"{b} {a}" for a, b in p[:4]], swap=subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip(), time=time.strftime("%H:%M:%S"))


def measure(conds, reps, warm=2):
    """conds: name -> function returning seconds (or a dict of seconds). Every condition is warmed up, then all are interleaved in random order."""
    for f in conds.values():
        for _ in range(warm): f()
    T = {k: [] for k in conds}
    for _ in range(reps):
        o = list(conds); random.shuffle(o)
        for k in o: T[k].append(conds[k]())
    return T


def save(k, v):
    R[k] = v; R.setdefault("load_log", []).append([k, load()]); json.dump(R, open(os.path.join(H, "raw_quick.json" if QUICK else "raw.json"), "w")); print(time.strftime("%H:%M:%S"), k, "done", flush=True)


def med(v): return float(np.median(v))


def main():
    save("load_start", load()); m = build(1); b = m.blocks[0]; a = b.self_attn
    x = mx.random.normal((7800, 1536)).astype(BF); w = mx.random.normal((1536, 8960)).astype(BF); u, v = mx.random.normal((60_000_000,)), mx.random.normal((60_000_000,)); mx.eval(x, w, u, v)
    t = measure(dict(matmul=lambda: timed(lambda: x @ w)[0], add=lambda: timed(lambda: u + v)[0], sync=lambda: timed(lambda: mx.ones(1) + 1)[0]), 15); save("calibration", dict(t, tmacs=7800 * 1536 * 8960 / med(t["matmul"]) / 1e12, gbs=3 * 4 * 60e6 / med(t["add"]) / 1e9)); del u, v, x, w; mx.clear_cache()
    for L in ([3600, 7800] if QUICK else [3600, 7800, 14040, 32760]):
        x, kw = inputs(m, L, 1); q, k, v = qkv_rope(a, x, kw); mx.eval(q, k, v); fr = GRIDS[L][1] * GRIDS[L][2]; c = dict(block=lambda: timed(lambda: b(x, **kw))[0], parts=lambda: instrumented(b, x, kw)[0], dense=lambda: timed(lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale))[0])
        for d in (.1, .2, .5):
            for G in (KB, fr): c[f"sparse {d} {'tile' if G == KB else 'frame'}"] = lambda d=d, G=G: timed(lambda: sparse(q, k, v, d, G))[0]
        mx.reset_peak_memory(); save(f"size {L}", measure(c, 3 if QUICK else (9 if L < 14000 else 5), 1 if L > 30000 else 2)); R[f"peak {L}"] = mx.get_peak_memory() / 1e9; del x, kw, q, k, v; mx.clear_cache()
    L = 7800; x, kw = inputs(m, L, 1); x2, kw2 = inputs(m, L, 2); small = build(1, .1); y = b(x, **kw); mx.eval(y); rel = lambda o: float(mx.abs(o.astype(mx.float32) - y).mean() / mx.abs(y - x).mean()); C, E = {"original": lambda: timed(lambda: b(x, **kw))[0], "two guidance branches": lambda: timed(lambda: b(x2, **kw2))[0], "weights 10x smaller": lambda: timed(lambda: small.blocks[0](x, **kw))[0]}, {}
    kv, rp, e, ctx = kw["cross_kv_cache"], kw["rope_cos_sin"], kw["e"], kw["context"]; st = {k: kw[k] for k in ("seq_lens", "grid_sizes", "context_lens", "attn_mask")}
    fused = mx.compile(lambda x, e, ctx, f, kk, kv_, c_, s_: b(x, e=e, context=ctx, freqs=f, cross_kv_cache=(kk, kv_), rope_cos_sin=(c_, s_), **st)); args = (x, e, ctx, kw["freqs"], *kv, *rp); C["compiled"] = lambda: timed(lambda: fused(*args))[0]; E["compiled"] = rel(fused(*args))
    for bits in (8, 4):
        n = build(1); n.blocks[0].load_weights(tree_flatten(b.parameters())); nn.quantize(n.blocks[0], group_size=64, bits=bits); mx.eval(n.parameters()); C[f"{bits}-bit weights"] = lambda n=n: timed(lambda: n.blocks[0](x, **kw))[0]; E[f"{bits}-bit weights"] = rel(n.blocks[0](x, **kw))
    h = build(1); h.blocks[0].load_weights(tree_flatten(b.parameters())); h.blocks[0].modulation = b.modulation.astype(BF); kh = dict(kw, e=e.astype(BF)); xh = x.astype(BF); mx.eval(h.parameters(), kh["e"], xh); C["16-bit stream"] = lambda: timed(lambda: h.blocks[0](xh, **kh))[0]; E["16-bit stream"] = rel(h.blocks[0](xh, **kh))
    save("variants 7800", measure(C, 3 if QUICK else 11)); save("variants error", E); del small, n, h, x2, kw2, y; mx.clear_cache()
    if QUICK: return save("load_end", load())
    from wanlib.text_encoder import T5SelfAttentionBlock
    tb = cast(T5SelfAttentionBlock(4096, 4096, 10240, 64, 32, False)); tx = mx.random.normal((1, 512, 4096)).astype(BF); mk = mx.ones((1, 512)); mx.eval(tx); save("text layer", measure(dict(layer=lambda: timed(lambda: tb(tx, mask=mk, pos_bias=None))[0]), 7)); del tb, tx; mx.clear_cache()
    from wanlib import vae as V
    from wanlib.decode_vae import decode_causal
    va = V.WanVAE(16); va.load_weights([(k, (mx.random.normal(p.shape) * .02 if p.ndim > 2 and "gamma" not in k else p).astype(BF)) for k, p in tree_flatten(va.parameters())]); mx.eval(va.parameters()); D = {}
    for f in (5, 9):
        z = mx.random.normal((1, 16, f, 60, 104)); mx.eval(z); mx.reset_peak_memory(); D[str(f)] = measure(dict(decode=lambda: timed(lambda: decode_causal(va, z))[0]), 3, 1)["decode"]; D[f"peak {f}"] = mx.get_peak_memory() / 1e9; mx.clear_cache()
    save("decoder", D); del m, b, a; mx.clear_cache()
    m = build(30); z, ctx, kv, r = step_inputs(m, 7800, 2)
    def step(z, t): o = forward(m, z, t, ctx, kv, r, 7800, 2); return z + .02 * (o[1] + 5 * (o[0] - o[1]))
    for t in (900., 800.): z1 = step(z, t); mx.eval(z1)
    mx.reset_peak_memory(); s, zz = [], z
    for i in range(12): dt, zz = timed(step, zz, 1000. - 80 * i); s.append(dt)
    save("12 guided steps 7800", s); R["peak model"] = mx.get_peak_memory() / 1e9; z1, c1, k1, r1 = step_inputs(m, 7800, 1); save("one branch 7800", [timed(lambda: forward(m, z1, 500., c1, k1, r1, 7800, 1))[0] for _ in range(5)])
    blocks = list(m.blocks)
    def wrap(b):
        f = mx.compile(lambda x, e, ctx, f, kk, kv_, c_, s_: b(x, e=e, context=ctx, freqs=f, cross_kv_cache=(kk, kv_), rope_cos_sin=(c_, s_), seq_lens=[7800] * 2, grid_sizes=[GRIDS[7800]] * 2, context_lens=None, attn_mask=None)); return lambda x, cross_kv_cache=None, e=None, context=None, freqs=None, rope_cos_sin=None, **_: f(x, e, context, freqs, *cross_kv_cache, *rope_cos_sin)
    fast = [wrap(b) for b in blocks]; ref = forward(m, z, 500., ctx, kv, r, 7800, 2); mx.eval(ref)
    def cstep(z, t):
        m.blocks = fast
        try: return step(z, t)
        finally: m.blocks = blocks
    for t in (900., 800.): mx.eval(cstep(z, t))
    o1, o2 = step(z, 500.), cstep(z, 500.); mx.eval(o1, o2); save("compiled model difference", float(mx.abs(o1 - o2).max())); save("guided step pair 7800", measure(dict(original=lambda: timed(step, z, 500.)[0], compiled=lambda: timed(cstep, z, 500.)[0]), 5, 1))
    runs = []
    for _ in range(3):
        t0 = time.perf_counter(); y = mx.random.normal(z.shape)
        for i in range(4): y = step(y, 1000. - 250 * i); mx.eval(y)
        v = decode_causal(va, y[None]); mx.eval(v); runs.append(time.perf_counter() - t0); del v; mx.clear_cache()
    save("full run 4 steps", runs); del z, ctx, kv, r; mx.clear_cache(); z, ctx, kv, r = step_inputs(m, 14040, 2); save("guided step 14040", [timed(lambda: forward(m, z, 500., ctx, kv, r, 14040, 2))[0] for _ in range(4)][1:]); save("load_end", load())


main()
