"""Part A1, A2 and B1 -> systematic/speed_wording.txt, speed.json. 'slow' is the definition of ../src/analyze.py: real speed / clip speed between 1 diameter and the mark."""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, "src")); R = os.path.join(ROOT, "results"); META = os.path.join(ROOT, "data", "meta")
from motion import reference
rng = np.random.default_rng(5); L, OUT = [], {}


def say(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)


def load(name):
    m = pd.read_parquet(os.path.join(R, name + ".parquet")); s = np.load(os.path.join(R, name + "_tracks.npz"))["s"]; sp = []
    for (_, r), a in zip(m.iterrows(), s):
        mk = reference(r.scene, r["view"])["mark"]; i1 = np.flatnonzero(a >= 1); i2 = np.flatnonzero(a >= mk); sp.append((mk - 1) / max((i2[0] - i1[0]) / 30, 1 / 60) if len(i1) and len(i2) and mk > 1 else np.nan)
    m["speed"] = sp; m["unit"] = m.scene + " " + m["view"]; m["fall"] = m.scene.str.contains("fall|sand"); return m


def ci(x, unit):
    x, unit = np.asarray(x, float), np.asarray(unit); u = [x[unit == k] for k in pd.unique(unit)]; b = [np.concatenate([u[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(2000)]; return [float(x.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]


def txt(x, unit):
    v = ci(x, unit); return f"{int(np.sum(x))}/{len(x)} = {100 * v[0]:.0f}% [{100 * v[1]:.0f}, {100 * v[2]:.0f}]"


def diff(D, a, b, col):
    m, n = (D[D.model == k].groupby("unit")[col].mean() for k in (a, b)); d = (m - n).dropna().values; s = [rng.choice(d, len(d)).mean() for _ in range(4000)]; return f"{100 * d.mean():+.0f} points [{100 * np.percentile(s, 2.5):.0f}, {100 * np.percentile(s, 97.5):.0f}] over {len(d)} recordings"


M = load("motion"); real = M[M.model.str.startswith("REAL")]; rt = real.groupby(["scene", "view"]).agg(rt=("t_mark", "mean"), rs=("speed", "mean")).reset_index(); base = M[~M.model.str.startswith("REAL")]
A, B, P, K = load("motion_sys_A"), load("motion_sys_B1"), load("motion_prompts"), load("motion_akash")
P["model"] = P.model.map({"Cosmos3-Nano event": "Nano WPM", "Cosmos3-Nano state": "Nano state", "MiniMax H3 state": "H3 timed", "Seedance 2.5 state": "Seedance timed"}); K["model"] = "Nano slow script"
D = pd.concat([A, B, P, K], ignore_index=True)
say("# A1. Cosmos 3 Super, rolling balls, same 12 images"); a = A[A.model.str.startswith("Super")]
for k in ("Super event", "Super state"):
    q = a[a.model == k]; say(k, txt(q.restart, q.unit), "| new seeds only (2, 3):", txt(q[q["sample"] >= 2].restart, q[q["sample"] >= 2].unit))
say("event minus state:", diff(a, "Super event", "Super state", "restart")); say(a.pivot_table(index="scene", columns="model", values="restart").round(2).to_string())
say("\n# A2. Wan 2.2, wording unknown")
for k in ("Wan 2.2 A14B", "Wan 2.2 5B"):
    q = A[A.model == k]; w = q.groupby("unit").restart.mean(); say(k, txt(q.restart, q.unit), "| recordings with 4/4:", int((w == 1).sum()), "0/4:", int((w == 0).sum()), "of", len(w), "| object found at start", round(q.seen0.mean(), 2))
say("\n# B1. Speed"); D, base, real = (x.merge(rt, on=["scene", "view"]) for x in (D, base, real))
for x in (D, base, real):
    x["slow"] = x.rs / x.speed; x["slow2"] = x.slow >= 2; x["late"] = x.t_mark / x.rt
w = real.pivot_table(index=["scene", "view"], columns="model", values="speed").dropna(); w = np.maximum(w["REAL take 1"] / w["REAL take 2"], w["REAL take 2"] / w["REAL take 1"]) >= 2; clean = [s for s in w.index.get_level_values(0).unique() if not w[s].any()]; say("real control: one take at least 2x slower than the other:", int(w.sum()), "of", len(w), "recordings | scenes with none:", clean)
GROUP = [("Cosmos 3 Nano", ["Nano slow script", "Nano WPM", "Nano state"]), ("Cosmos 3 Super", ["Super event", "Super state"]), ("Dreamina Seedance 2.5", ["Seedance timed"]), ("MiniMax H3", ["H3 timed"])]; rec = []
for part, f in (("all 7 scenes", lambda d: d), ("clean-control scenes", lambda d: d[d.scene.isin(clean)]), ("rolling", lambda d: d[~d.fall]), ("falling", lambda d: d[d.fall])):
    say(f"\n## {part}"); b = f(base).dropna(subset=["slow"]); say("12 models, ordinary prompt:", txt(b.slow2, b.unit), "median", round(b.slow.median(), 1))
    for m, ks in GROUP:
        q = f(base[base.model == m]).dropna(subset=["slow"]); line = [f"{m}: ordinary prompt {int(q.slow2.sum())}/{len(q)}" + (f" = {100 * q.slow2.mean():.0f}%, median {q.slow.median():.1f}" if len(q) else "")] if len(q) else [m + ": ordinary prompt not in this set"]
        for k in ks:
            z = f(D[D.model == k]); n = z.slow.isna().mean(); z = z.dropna(subset=["slow"]); line.append(f"   {k:17s} {txt(z.slow2, z.unit) if len(z) else 'none'} median {z.slow.median():.1f}x | clip never reaches the mark {100 * n:.0f}%"); rec.append(dict(part=part, set=k, share=float(z.slow2.mean()), median=float(z.slow.median()), n=len(z)))
        say("\n".join(line))
v = base.dropna(subset=["slow"]); say("\nordinary prompt, by scene, share at least 2x slower:", v.groupby("scene").slow2.mean().round(2).to_dict()); say("by model:", v.groupby("model").slow2.agg(["mean", "size"]).round(2).to_string())
D.to_parquet(os.path.join(HERE, "speed_clips.parquet")); json.dump(rec, open(os.path.join(HERE, "speed.json"), "w"), indent=1); open(os.path.join(HERE, "speed_wording.txt"), "w").write("\n".join(L))
