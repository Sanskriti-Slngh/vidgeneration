"""Four clips, 17 skip schedules of 8 calls each, hard 30-minute clock. -> runs.json, latents/<clip>/. Finished parts are read back, not repeated."""
import time; START = time.perf_counter()
import sys, os, json, numpy as np; from itertools import combinations
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); PILOT = os.path.join(H, "../pilot"); FAKE = "--fake" in sys.argv; sys.path.insert(0, os.path.join(PILOT, "src"))
from wan import *
BUDGET, STEPS = 1800.0, 12; OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else H
CLIPS = {f"{n}{s}": (n, p, s) for n, p in (("cat", 5), ("cottage", 2)) for s in (1, 2)}; SCHED = list(combinations(range(7, 13), 4)) + [(6, 8, 10, 12), (5, 8, 10, 12)]
F = f"{OUT}/runs.json"; R = json.load(open(F)) if os.path.exists(F) else dict(error={}, repeat={}, moved={}, checks={}, call_s=[], used_s=0.0, finished=False); BEFORE = R["used_s"]; used = lambda: BEFORE + time.perf_counter() - START
def store(): R["used_s"] = used(); R["peak_gb"] = mx.get_peak_memory() / 1e9; json.dump(R, open(F + ".tmp", "w")); os.replace(F + ".tmp", F)
class OutOfTime(Exception): pass
if FAKE:  # same interface, no model: for testing the bookkeeping
    class Wan:
        def prompt(self, a, b): self.k = float(np.abs(a).mean()) if hasattr(a, "mean") else 1.0
        def call(self, z, s): time.sleep(float(os.environ.get("FAKE_S", 0))); return mx.tanh(z * (0.3 + float(s))) + 0.1, None
name = lambda p: "+".join(map(str, p)); s = sigmas(); w = Wan(); neg = pt(f"{PILOT}/text_neg/umT5_wan_negative_emb.pt"); R["load_s"] = time.perf_counter() - START
def use(clip): w.prompt(pt(f"{PILOT}/text_rcm/{CLIPS[clip][1]}.pt"), neg)


class Tree:
    """Runs of one clip from one starting noise; every step that two schedules share is computed once and kept on disk."""
    def __init__(self, clip, tag, z0): self.d = f"{OUT}/latents/{clip}/{tag}"; os.makedirs(self.d, exist_ok=True); self.z0 = z0; self.mem = {}
    def node(self, p, i):
        """(latent after step i, last velocity) when the steps in p (all <= i) were skipped"""
        if i == 0: return self.z0, None
        if (p, i) in self.mem: return self.mem[p, i]
        if i in p: z, v = self.node(p[:-1], i - 1)
        else:
            z, _ = self.node(p, i - 1); f = f"{self.d}/v_{name(p) or 'none'}_at{i}.npy"
            if os.path.exists(f): v = mx.array(np.load(f))
            else:
                if used() + 1.3 * (max(R["call_s"][-10:]) if R["call_s"] else 9) > BUDGET: raise OutOfTime
                t = time.perf_counter(); v = w.call(z, s[i - 1])[0]; mx.eval(v); R["call_s"].append(time.perf_counter() - t); np.save(f, np.array(v))
        z = z + float(s[i] - s[i - 1]) * v; mx.eval(z); self.mem[p, i] = z, v; return z, v
    def final(self, p=()):
        z = self.node(p, STEPS)[0]; np.save(f"{self.d}/final_{name(p) or 'none'}.npy", np.array(z)); return z


def same(a, f): return bool(np.array_equal(np.array(a), np.load(f))) if os.path.exists(f) and not FAKE else None
def preview(clip, z):
    from PIL import Image; n = "cat_12"; L = np.load(f"{PILOT}/latents/base_{n}.npy"); V = np.load(f"{PILOT}/latents/video16_{n}.npy").astype(np.float32); X, Y = [], []
    for q in (L, np.load(f"{PILOT}/latents/base_cottage_12.npy")): X.append(q.reshape(16, -1).T)
    for v in (V, np.load(f"{PILOT}/latents/video16_cottage_12.npy").astype(np.float32)): Y.append(v[::4].reshape(5, 60, 8, 104, 8, 3).mean((2, 4)).reshape(-1, 3))
    A = lambda q: np.c_[q, np.ones(len(q))]; W = np.linalg.lstsq(A(np.concatenate(X)), np.concatenate(Y), rcond=None)[0]; o = (A(np.array(z).reshape(16, -1).T) @ W).reshape(5, 60, 104, 3); im = ((np.concatenate(list(o[[0, 2, 4]]), 1) + 1) * 127.5).clip(0, 255).astype(np.uint8); Image.fromarray(im).resize((1248, 240), 3).save(f"{OUT}/latents/{clip}/preview.png")


try:
    if not FAKE: mx.reset_peak_memory()
    for c, (n, _, seed) in CLIPS.items():
        use(c); z0 = noise(seed); t = Tree(c, "first", z0)
        if c == "cat1" and not FAKE:  # the normal run of this clip exists already
            Z, V = np.load(f"{PILOT}/latents/cat/states.npy"), np.load(f"{PILOT}/latents/cat/velocities.npy"); assert np.array_equal(Z[0], np.array(z0))
            for i in range(1, 13): t.mem[(), i] = mx.array(Z[i]), mx.array(V[i - 1])
        base = t.final(); preview(c, base); E = R["error"].setdefault(c, {})
        if c == "cottage2": R["checks"]["cottage2 normal"] = same(base, f"{PILOT}/latents/base_cottage_12.npy")
        for p in SCHED:
            z = t.final(p); E[name(p)] = rel(z, base)
            if c == "cat1" and p in ((7, 9, 11, 12), (9, 10, 11, 12), (6, 8, 10, 12)): R["checks"]["cat1 " + name(p)] = same(z, f"{PILOT}/latents/cat/skips_" + "_".join(map(str, p)) + ".npy")
        store(); b = min(E, key=E.get); print(f"{used():5.0f}s {len(R['call_s']):3d} calls {c:9s} best {b} {E[b]:.4f} worst {max(E.values()):.4f} {R['checks']}", flush=True)
    X = {c: {k: e / min(E.values()) - 1 for k, e in E.items()} for c, E in R["error"].items()}; shared = min(map(name, SCHED), key=lambda k: max(x[k] for x in X.values())); best = {c: min(E, key=E.get) for c, E in R["error"].items()}; print("shared", shared, {c: round(X[c][shared], 4) for c in X}, flush=True)
    for c, (n, _, seed) in CLIPS.items():
        use(c); z0 = noise(seed); e = noise(2001); t = Tree(c, "repeat", z0 + e * (1e-5 * mx.linalg.norm(z0.reshape(-1)) / mx.linalg.norm(e.reshape(-1)))); base = t.final(); R["moved"][c] = rel(base, mx.array(np.load(f"{OUT}/latents/{c}/first/final_none.npy"))); Q = R["repeat"].setdefault(c, {})
        for k in dict.fromkeys([best[c], shared, *best.values()]): Q[k] = rel(t.final(tuple(map(int, k.split("+")))), base); store()
        print(f"{used():5.0f}s {len(R['call_s']):3d} calls repeat {c:9s} moved {R['moved'][c]:.4f}", {k: (round(R['error'][c][k], 4), round(v, 4)) for k, v in Q.items()}, flush=True)
    R["finished"] = True
except OutOfTime: print("OUT OF TIME", flush=True)
store(); print(f"END {used():.0f}s {len(R['call_s'])} calls, median {np.median(R['call_s']):.2f}s, peak {R['peak_gb']:.2f} GB, finished {R['finished']}")
