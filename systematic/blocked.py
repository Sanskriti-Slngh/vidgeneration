"""Part A3 and B2 numbers -> systematic/blocked.txt"""
import os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(9); L = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)
def ci(g, col="e"):
    u = [x[col].values.astype(float) for _, x in g.groupby(["scene", "view"])]; b = [np.concatenate([u[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(2000)]; return f"{int(g[col].sum())}/{len(g)} = {100 * g[col].mean():.0f}% [{100 * np.percentile(b, 2.5):.0f}, {100 * np.percentile(b, 97.5):.0f}]"
rd = lambda k: pd.read_csv(f"{H}/key_{k}.csv").merge(pd.read_csv(f"{H}/labels_{k}.csv"), on="code"); real = lambda d: d.model.str.startswith("REAL")
a = rd("A3"); a["e"] = a.restart == "R"; say("# A3 restarts where no pipe is mentioned or shown:", ci(a[~real(a)]), "| real", int(a[real(a)].e.sum()), "of", int(real(a).sum()))
b = rd("B2"); b["e"] = b.label == "E"; g = b[~real(b)]; say("# B2, 7 new scenes:", ci(g), "| real", int(b[real(b)].e.sum()), "of", int(real(b).sum())); say(g.groupby("scene").e.agg(["sum", "size"]).to_string())
m = g.groupby("model").e.mean(); say("models at 25% or more over the 7 scenes:", int((m >= .25).sum()), "of 12"); x = g[g.scene.isin(["glass-stays-same", "duck-and-dominos"])]; say("tap and duck scenes only, by model:", x.groupby("model").e.agg(["sum", "size"]).to_string()); t = g[g.scene == "glass-stays-same"]; say("tap scene: without a hand", int((t.e & ~t.hand).sum()), "| a hand opens it", int((t.e & t.hand).sum()), "of", len(t))
w = rd("B2w"); w["e"] = w.label == "E"; q = w[~real(w)]; say("\n# wording test | real", int(w[real(w)].e.sum()), "of", int(real(w).sum())); p = q.groupby(["scene", "model"]).e.agg(["sum", "size"]); say((p["sum"].astype(str) + "/" + p["size"].astype(str)).unstack().to_string()); s = q[~((q.scene == "dominos-with-space") & (q.model == "Super event"))]
for k in q.scene.unique(): say("prompt states or implies the right outcome,", k, ci(s[s.scene == k]))
open(f"{H}/blocked.txt", "w").write("\n".join(L))
