"""Exploratory: is the sensitivity to tiny errors caused by 16-bit rounding? Same states, everything in 32-bit arithmetic. -> precision_<clip>.json"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wan import *
from mlx.utils import tree_map
os.chdir(HERE); CLIP = sys.argv[1]; P = dict(cat=5, cottage=2)[CLIP]; D = f"latents/{CLIP}"; w = Wan(fuse=False); m = w.m; up = lambda t: tree_map(lambda p: p.astype(mx.float32), t)
for n in ("patch_embedding_proj", "text_embedding_0", "text_embedding_1", "time_embedding_0", "time_embedding_1", "time_projection", "head"): getattr(m, n).update(up(getattr(m, n).parameters()))
ctx = m.embed_text([mx.array(pt(f"text_rcm/{P}.pt")), mx.array(pt("text_neg/umT5_wan_negative_emb.pt"))]); mx.eval(ctx); w.ctx, w.kv = ctx, [(None, None)] * 30
def wide(b):
    def f(x, e, c, k, v, co, si):
        keep = b.parameters(); b.update(up(keep)); y = b(x, e=e, context=c, cross_kv_cache=None, rope_cos_sin=(co, si), seq_lens=[7800] * 2, grid_sizes=[GRID] * 2, context_lens=None, attn_mask=None, freqs=m.freqs); mx.eval(y); b.update(keep); return y
    return f
w.run = [wide(b) for b in m.blocks]; s = sigmas(); Z = [mx.array(z) for z in np.load(f"{D}/states.npy")]; R = {}; A = noise(1001); T = []; mx.reset_peak_memory()
def finish(z, i):
    for j in range(i + 1, STEPS + 1): t = time.perf_counter(); z = z + float(s[j] - s[j - 1]) * w.call(z, s[j - 1])[0]; mx.eval(z); T.append(time.perf_counter() - t)
    return z
for i in (8, 2):
    n = finish(Z[i], i); R[f"32 vs 16 bit@{i}"] = rel(n, Z[-1]); print(i, "32-bit finish against 16-bit finish", R[f"32 vs 16 bit@{i}"], "step", round(float(np.median(T)), 1), "s", flush=True)
    for p in (1e-5, 1e-3, 1e-2):
        e = A * (p * mx.linalg.norm(Z[i].reshape(-1)) / mx.linalg.norm(A.reshape(-1))); R[f"{p}@{i}"] = rel(finish(Z[i] + e, i), n); print(i, p, R[f"{p}@{i}"], "amplification", R[f"{p}@{i}"] / p, flush=True); json.dump(dict(R, step_s=T, peak_gb=mx.get_peak_memory() / 1e9), open(f"precision_{CLIP}.json", "w"))
