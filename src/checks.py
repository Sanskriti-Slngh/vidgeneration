"""Checks of the two measurements not yet audited, the registered rule for every failure, and two exploratory follow-ups. -> results/checks.txt, figures/sheets/check_mark.jpg"""
import json, os, sys
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
from prepare import load
from track import align, setup
from motion import reference
R = os.path.join(c.ROOT, "results"); L = []; rng = np.random.default_rng(1)


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); L.append(s)


def ci(x, unit):
    x, unit = np.asarray(x, float), np.asarray(unit); u = [x[unit == k] for k in pd.unique(unit)]; b = [np.concatenate([u[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(3000)]
    return f"{100 * x.mean():.0f}% [{100 * np.percentile(b, 2.5):.0f}, {100 * np.percentile(b, 97.5):.0f}]"


M = pd.read_parquet(os.path.join(R, "motion.parquet")); S = np.load(os.path.join(R, "motion_tracks.npz"))["s"]; G = pd.read_parquet(os.path.join(R, "motion_full.parquet")); M["i"] = range(len(M)); G = G.merge(M[["small", "i"]], on="small")


def speed(r):
    a, mk = S[r.i], reference(r.scene, r["view"])["mark"]; i1, i2 = np.flatnonzero(a >= 1), np.flatnonzero(a >= mk); return (mk - 1) / max((i2[0] - i1[0]) / 30, 1 / 60) if len(i1) and len(i2) and mk > 1 else np.nan


real = M[M.model.str.startswith("REAL")].copy(); real["speed"] = [speed(r) for _, r in real.iterrows()]; w = real.pivot_table(index=["scene", "view"], columns="model", values="speed"); a, b = w["REAL take 1"], w["REAL take 2"]
fl = pd.concat([(b / a) >= 2, (a / b) >= 2]); say("# slow motion, control: real clips flagged as 2x slower than the other take:", int(fl.sum()), "of", len(fl), "->", [i for i, v in fl.items() if v]); sc = [s for s in w.index.get_level_values(0).unique() if not any(v for (q, _), v in fl.items() if q == s)]
say("scenes whose control is clean:", sc)
q = G.dropna(subset=["slow"]); q2 = q[q.scene.isin(sc)]; say("2x slower in those scenes only:", ci(q2.slow >= 2, q2.unit), "median", round(q2.slow.median(), 2), "n", len(q2)); pm = q2.groupby("model").slow.agg([lambda x: round((x >= 2).mean(), 2), "median", "size"]); pm.columns = ["share>=2x", "median", "n"]; say(pm.round(2).to_string()); SLOW = pm["share>=2x"]

k = pd.read_csv(os.path.join(R, "audit_key.csv")).merge(G, left_on="cache", right_on="small", suffixes=("", "_m")); two = {"A30", "A18", "A20", "A52", "A22", "A19"}; say("\n# duplicates: measured against my eye (second matching object in the anonymous sheets)"); x = k[k.scene != "ball-train"]; t = pd.crosstab(x.code.isin(two), x["count"] > 1); say(t.to_string()); say("clips flagged but not seen by eye:", x[(x["count"] > 1) & ~x.code.isin(two)][["code", "scene", "model", "bg_changed"]].round(2).values.tolist())

say("\n# is the object really at the mark when the tracker says so? -> check_mark.jpg"); cells = []
for _, r in q[q.slow >= 2].sample(24, random_state=3).iterrows():
    St, Rf = setup(r.scene, r["view"]), reference(r.scene, r["view"]); f, _ = align(load(r.small), St); j = int(round(r.t_mark * 30)); im = f[min(j, 149)].copy(); p = St["start"] + Rf["u"] * Rf["mark"] * St["diam"]
    cv2.circle(im, tuple(p.astype(int)), int(St["diam"] * .7), (0, 0, 255), 2); cv2.putText(im, f"{r.t_mark:.1f}s  real {r.rt:.1f}s", (8, 345), 0, .9, (255, 255, 255), 2); cells.append(cv2.resize(im, (300, 169), interpolation=cv2.INTER_AREA))
cv2.imwrite(os.path.join(c.ROOT, "figures", "sheets", "check_mark.jpg"), np.vstack([np.hstack(cells[i:i + 6]) for i in range(0, 24, 6)]), [1, 88])

say("\n# exploratory: is the fall possible at all? A dropped object covers D in at most sqrt(2D/g), however it was released downwards. Tennis ball = 6.7 cm.")
F = []
for _, r in pd.concat([real, G])[lambda d: d.scene.isin(["ball-and-block-fall", "ball-in-sand"])].iterrows():
    s, mk = S[int(r.i)], reference(r.scene, r["view"])["mark"]; i2 = np.flatnonzero(s >= mk)
    if not len(i2):
        continue
    i2 = i2[0]; pre = np.flatnonzero(s[:i2 + 1] <= .1); i1 = pre[-1] if len(pre) else 0; D = (mk - max(0, np.nan_to_num(s[i1]))) * .067; F.append(dict(model=r.model, scene=r.scene, view=r["view"], took=(i2 - i1) / 30, limit=np.sqrt(2 * D / 9.81), D=D))
F = pd.DataFrame(F); F["impossible"] = F.took > F.limit + 1.5 / 30; F["ratio"] = F.took / F.limit; F["g_max"] = 2 * F.D / np.maximum(F.took - 1.5 / 30, 1 / 30) ** 2; fr = F.model.str.startswith("REAL"); say("real clips that break the limit:", int(F[fr].impossible.sum()), "of", int(fr.sum()), "| generated:", int(F[~fr].impossible.sum()), "of", int((~fr).sum()), ci(F[~fr].impossible, F[~fr].scene + F[~fr]["view"]), "| time taken / limit, median:", round(F[~fr].ratio.median(), 2), "real", round(F[fr].ratio.median(), 2))
say("strongest gravity compatible with the generated fall (with 1.5 frames of slack), median m/s2:", round(F[~fr].g_max.median(), 2)); say(F[~fr].groupby("model").agg(impossible=("impossible", "mean"), n=("impossible", "size"), g_max=("g_max", "median")).round(2).to_string())

say("\n# exploratory: does a clip continue the motion it was given? (no restart AND arrives AND within 2x of the real speed)"); G["good"] = ~G.restart & ~G.never & (G.slow < 2); g = G[G.roll]; say("rolling scenes, correct continuation:", ci(g.good, g.unit), "| by model", g.groupby("model").good.mean().round(2).to_dict())
g = g.dropna(subset=["blind", "ref"]).copy()
for y in ("blind", "ref"):
    e = []; f = lambda d: np.linalg.lstsq(np.c_[np.ones(len(d)), d.good.astype(float), pd.get_dummies(d[["model", "unit"]], drop_first=True).astype(float).values], d[y].values, rcond=None)[0][1]; us = g.unit.unique()
    for _ in range(300):
        e.append(f(pd.concat([g[g.unit == u].assign(unit=f"{u}{i}") for i, u in enumerate(rng.choice(us, len(us)))])))
    say(f"votes, {y}: win share of correct continuations minus the others:", round(f(g), 3), np.percentile(e, [2.5, 97.5]).round(3).tolist())

say("\n# the registered rule (control <= 5%; at least 25% of clips in at least 9 of 12 models; 3 scenes and all cameras; confirmation at least half of discovery)"); by = lambda d, col: d.groupby("model")[col].mean()
for n, v, ct, sn in (("restart, all 7 scenes", by(G, "restart"), "0/42", 7), ("restart, 4 rolling scenes (chosen afterwards)", by(G[G.roll], "restart"), "0/24", 4), ("2x slower, scenes with a clean control", SLOW, f"0/{2 * len(sc) * 3}", len(sc)), ("second object", by(G[G.scene != "ball-train"].assign(m=lambda d: d["count"] > 1), "m"), "0/36", 6)):
    say(f"{n}: control {ct}; models at 25% or more: {int((v >= .25).sum())} of {len(v)}; scenes {sn}")
open(os.path.join(R, "checks.txt"), "w").write("\n".join(L))
