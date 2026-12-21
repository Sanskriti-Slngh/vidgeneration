"""Applies the frozen rules. -> validation/results.txt, results.json"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
import catalog as c
from fetch import FAM, IRR
rng = np.random.default_rng(0); L, OUT = [], {}


def say(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)


def ci(x, unit):
    x, unit = np.asarray(x, float), np.asarray(unit); u = [x[unit == k] for k in pd.unique(unit)]; b = [np.concatenate([u[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(4000)]; return [round(float(v), 3) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))]


pct = lambda v: f"{100 * v[0]:.0f}% [{100 * v[1]:.0f}, {100 * v[2]:.0f}]"
k = pd.read_csv(os.path.join(HERE, "labels.csv")).merge(pd.read_csv(os.path.join(HERE, "key.csv")), on="code"); k["R"] = k.label == "R"; k["family"] = k.scene.map(FAM); k["irr"] = k.scene.isin(IRR)
real = k[k.model.str.startswith("REAL")]; pr = k[k.model.str.startswith("Cosmos3-Nano ")]; g = k[~k.model.str.startswith("REAL") & ~k.model.str.startswith("Cosmos3-Nano ")]; I = g[g.irr]
say("# Experiment 1"); say("hidden real controls labelled R:", int(real.R.sum()), "of", len(real)); both = [ci(I.R, I.scene), ci(I.R, I.model)]; OUT["irreversible"] = both; say(f"irreversible scenes: {int(I.R.sum())} of {len(I)} = {pct(both[0])} (interval over scenes), {pct(both[1])} (over models)"); n = I[I.note.isna() | (I.note == "")]
say("without the two re-gripped-only clips:", pct(ci(I.R & (I.note != "re-gripped only"), I.scene)))
say(I.groupby(["family", "scene"]).R.agg(["sum", "size"]).to_string()); fam = I.groupby("family").R.mean(); say("by family:", fam.round(2).to_dict()); say("all labels:", pd.crosstab(g.scene, g.label).to_string())
m = I.groupby("model").R.agg(["sum", "size"]); sc = I[I.R].groupby("model").scene.nunique().reindex(m.index).fillna(0).astype(int); say("by model, scenes with a restart:", sc.sort_values(ascending=False).to_dict()); say("restart is followed by a replay of the stage:", int(I[I.R].replayed.sum()), "of", int(I.R.sum()))
a, b, d, e = real.R.mean() <= .05, both[0][0] >= .20 and both[0][1] > .10, (fam >= .15).sum() >= 3, (sc >= 2).sum() >= 6; OUT["rules1"] = dict(a=bool(a), b=bool(b), c=bool(d), d=bool(e)); v = "GENERAL" if a and b and d and e else "NOT GENERAL" if both[0][0] < .10 or (fam >= .15).sum() <= 1 else "PARTLY GENERAL"; OUT["verdict1"] = v; say("rules (a) control, (b) rate, (c) families, (d) models:", OUT["rules1"], "->", v)
t = g[~g.irr]; say("tool-driven scenes:", t.groupby("scene").label.value_counts().unstack(fill_value=0).to_string())

P = pd.read_csv(os.path.join(HERE, "past_score.csv")).drop_duplicates("small"); x = k.merge(P[["small", "past"]], on="small"); q = x[x.irr]; pos, neg = q[q.R].past.values, q[~q.R].past.values; auc = np.mean([(p > neg).mean() + .5 * (p == neg).mean() for p in pos]); rc = P[P.model == "REAL take 2"]
say("\nautomatic score (looks more like the real past): real take 2, all cameras: max", round(rc[rc.scene.isin(IRR)].past.max(), 2), "| agreement with the labels, area under the curve:", round(auc, 2)); thr = max(.25, rc[rc.scene.isin(IRR)].past.max()); G = P[P.scene.isin(IRR) & ~P.model.str.startswith("REAL") & ~P.model.str.startswith("Cosmos3-Nano ")].copy(); G["hit"] = G.past > thr; say(f"share above every real control ({thr:.2f}), by camera:", G.groupby("view").hit.mean().round(2).to_dict(), "| by scene:", G.groupby("scene").hit.mean().round(2).to_dict()); say("of clips labelled R, above the threshold:", round((pos > thr).mean(), 2), "| of others:", round((neg > thr).mean(), 2))

say("\n# Experiment 2, rolling scenes, automatic measure"); Q = pd.read_parquet(os.path.join(c.ROOT, "results", "motion_prompts.parquet")); B = pd.read_parquet(os.path.join(c.ROOT, "results", "motion.parquet")); V = pd.read_parquet(os.path.join(c.ROOT, "results", "motion_v1.parquet")); roll = ["roll-front-box", "roll-behind-box", "ball-train", "ball-rolls-off"]; B, V = B[B.scene.isin(roll)], V[V.scene.isin(roll)]
ask = ["roll-front-box", "roll-behind-box"]; row = []


def add(model, kind, d, note=""):
    if len(d): r = ci(d.restart, d.scene + d["view"]); row.append(dict(model=model, prompt=kind, restart=int(d.restart.sum()), n=len(d), rate=pct(r), note=note)); OUT[f"{model} | {kind}"] = [r, len(d)]


E, S = Q[Q.model == "Cosmos3-Nano event"], Q[Q.model == "Cosmos3-Nano state"]
add("Cosmos 3 Nano", "event", E[E.scene.isin(ask)], "2 scenes"); add("Cosmos 3 Nano", "state", S[S.scene.isin(ask)], "same 2 scenes"); add("Cosmos 3 Nano", "neutral", E[~E.scene.isin(ask)], "other 2 scenes"); add("Cosmos 3 Nano", "state ", S[~S.scene.isin(ask)], "same other 2 scenes"); add("Cosmos 3 Nano", "state, all", S, "4 scenes")
for nm, bn, st in (("Seedance 2.5", "Dreamina Seedance 2.5", "Seedance 2.5 state"), ("MiniMax H3", "MiniMax H3", "MiniMax H3 state")):
    add(nm, "event (v2)", B[B.model == bn]); add(nm, "event (v1)", V[V.model == bn], "other event wording, centre camera"); add(nm, "mixed", Q[Q.model == st], "event sentence kept" + (", LoRA" if "H3" in nm else ""))
add("Cosmos 3 Nano", "event (v2)", B[B.model == "Cosmos 3 Nano"], "plain text prompt"); say(pd.DataFrame(row).to_string(index=False)); say(Q.pivot_table(index="scene", columns="model", values="restart").round(2).to_string())
d2 = [(lambda e, s: e.restart.mean() - s.restart.mean())(*(pd.concat([z[(z.scene + z["view"]) == u] for u in us]) for z in (E[E.scene.isin(ask)], S[S.scene.isin(ask)]))) for us in (rng.choice((E[E.scene.isin(ask)].scene + E[E.scene.isin(ask)]["view"]).unique(), 6) for _ in range(2000))]
say("Cosmos, event minus state on the same 6 recordings: points", round(100 * (E[E.scene.isin(ask)].restart.mean() - S[S.scene.isin(ask)].restart.mean())), np.percentile(d2, [2.5, 97.5]).round(2).tolist()); say("\nCosmos on the other events, by eye:", pd.crosstab([pr.scene, pr.model], pr.label).to_string())
json.dump(OUT, open(os.path.join(HERE, "results.json"), "w"), indent=1); open(os.path.join(HERE, "results.txt"), "w").write("\n".join(L))
