"""Exploratory: how much does a schedule's measured error move when only the starting noise changes by 0.001%? -> wobble_<clip>.json"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wan import *
os.chdir(HERE); CLIP = sys.argv[1]; P, SEED = dict(cat=(5, 1), cottage=(2, 2))[CLIP]; SCHED = [(7, 9, 11, 12), (6, 8, 10, 12), (9, 10, 11, 12), (3, 6, 9, 12)]; C = json.load(open(f"runs_{CLIP}.json"))["cases"]; w = Wan(); w.prompt(pt(f"text_rcm/{P}.pt"), pt("text_neg/umT5_wan_negative_emb.pt")); s = sigmas(); base = mx.array(np.load(f"latents/{CLIP}/normal.npy")); R = {str(p): [C["skips_" + "_".join(map(str, p))]["final"]] for p in SCHED}; R["normal run moved by"] = []; z0 = noise(SEED); mx.reset_peak_memory(); T = []
for seed in (2001, 2002, 2003):
    e = noise(seed); Z = [z0 + e * (1e-5 * mx.linalg.norm(z0.reshape(-1)) / mx.linalg.norm(e.reshape(-1)))]; V = []
    def step(z, v, i): z = z + float(s[i] - s[i - 1]) * v; mx.eval(z); return z
    for i in range(1, STEPS + 1): t = time.perf_counter(); V.append(w.call(Z[-1], s[i - 1])[0]); T.append(time.perf_counter() - t); Z.append(step(Z[-1], V[-1], i))
    R["normal run moved by"].append(rel(Z[-1], base))
    for p in SCHED:
        z, v = Z[min(p) - 1], V[min(p) - 2]
        for i in range(min(p), STEPS + 1):
            if i not in p: v = w.call(z, s[i - 1])[0]
            z = step(z, v, i)
        R[str(p)].append(rel(z, Z[-1]))
    print(seed, {k: round(v[-1], 4) for k, v in R.items()}, flush=True); json.dump(dict(R, step_s=T, peak_gb=mx.get_peak_memory() / 1e9), open(f"wobble_{CLIP}.json", "w"))
