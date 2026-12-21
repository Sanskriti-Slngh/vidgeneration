"""All numbers of the report -> results/summary.json, results/tables.md. Rules are those of PLAN.md."""
import ast, csv, json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
from track import START
from motion import reference

R = os.path.join(c.ROOT, "results"); rng = np.random.default_rng(0); OUT, L = {}, []
DISC = {"FLUX 3 Max", "Gemini Omni 1.1 Flash", "Cosmos 3 Nano"}  # looked at before planning, centre camera
ORDER = list(json.load(open(os.path.join(c.META, "models.json"))))


def say(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)


def ci(x, unit):
    """Mean with a 95% bootstrap interval over scenario-camera pairs (clips of the same recording are not independent)."""
    x, unit = np.asarray(x, float), np.asarray(unit); u = [x[unit == k] for k in pd.unique(unit)]; b = [np.concatenate([u[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(3000)]
    return [round(float(v), 3) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))]


pct = lambda v: f"{100 * v[0]:.0f}% [{100 * v[1]:.0f}, {100 * v[2]:.0f}]"


def load(name, meta):
    m = pd.read_parquet(os.path.join(R, name + ".parquet")); s = np.load(os.path.join(R, name + "_tracks.npz"))["s"]; sp, rat = [], []
    for (_, r), a in zip(m.iterrows(), s):
        mk = reference(r.scene, r["view"])["mark"]; i1 = np.flatnonzero(a >= 1); i2 = np.flatnonzero(a >= mk); sp.append((mk - 1) / max((i2[0] - i1[0]) / 30, 1 / 60) if len(i1) and len(i2) and mk > 1 else np.nan)
    m["speed"] = sp; q = pd.read_parquet(os.path.join(c.META, meta)); key = "cache" if "cache" in q else "small"; m = m.merge(q[[key, "url"]].rename(columns={key: "small"}), on="small", how="left"); m["unit"] = m.scene + m["view"]
    return m


M = load("motion", "clips.parquet"); V1 = load("motion_v1", "clips_v1.parquet"); real = M[M.model.str.startswith("REAL")]; G = M[~M.model.str.startswith("REAL")].copy()
rt = real.groupby(["scene", "view"]).agg(rt=("t_mark", "mean"), rs=("speed", "mean")).reset_index()
G, V1 = (x.merge(rt, on=["scene", "view"]) for x in (G, V1))
for x in (G, V1):
    x["slow"] = x.rs / x.speed; x["late"] = x.t_mark / x.rt; x["never"] = x.t_mark.isna(); x["restart03"] = (x.back >= .3) | x.vanished_back; x["roll"] = ~x.scene.str.contains("fall|sand")

say("# 1. Restart"); say("real clips flagged:", int(real.restart.sum()), "of", len(real), "| largest real backward move, diameters:", round(real.back.max(), 2))
a = ci(G.restart, G.unit); OUT["restart_all"] = a; say("generated, v2:", pct(a), f"({int(G.restart.sum())} of {len(G)}) | counting moves of 0.3 diameters or more:", pct(ci(G.restart03, G.unit)))
for k, q in (("rolling ball", G[G.roll]), ("falling object", G[~G.roll])):
    OUT["restart_" + k.split()[0]] = ci(q.restart, q.unit); say(k + ":", pct(OUT["restart_" + k.split()[0]]), "| 0.3 diameters:", pct(ci(q.restart03, q.unit)), "n", len(q))
disc = G.model.isin(DISC) & (G["view"] == "center")
for k, q in (("discovery clips", G[disc]), ("confirmation clips", G[~disc]), ("v1, 4 samples, new generations", V1)):
    OUT["restart " + k] = ci(q.restart, q.unit); say(k + ":", pct(OUT["restart " + k]), "n", len(q), "| rolling only", pct(ci(q[q.roll].restart, q[q.roll].unit)))
t = pd.DataFrame({"v2 all": G.groupby("model").restart.mean(), "v2 rolling": G[G.roll].groupby("model").restart.mean(), "v2 falling, 0.3 d": G[~G.roll].groupby("model").restart03.mean(), "v1 rolling": V1[V1.roll].groupby("model").restart.mean(), "v1 n": V1[V1.roll].groupby("model").size()}).loc[ORDER]; say(t.round(2).to_markdown() if False else t.round(2).to_string())
OUT["models_over_25pct_rolling"] = int((t["v2 rolling"] >= .25).sum()); OUT["models_over_25pct_all"] = int((t["v2 all"] >= .25).sum()); say("models at 25% or more:", OUT["models_over_25pct_all"], "all scenes;", OUT["models_over_25pct_rolling"], "rolling scenes")
say(G.pivot_table(index="scene", columns="view", values="restart", aggfunc="mean").round(2).to_string())
w = V1[V1.roll].groupby(["model", "scene"]).restart.agg(["mean", "size"]); say("v1: model-scene pairs with all samples restarting", int((w["mean"] == 1).sum()), "| none", int((w["mean"] == 0).sum()), "| mixed", int(((w["mean"] > 0) & (w["mean"] < 1)).sum()))
t.to_csv(os.path.join(R, "restart_by_model.csv"))

say("\n# 2. Speed and timing (after the object has got 1 diameter ahead, so restarts do not count)")
r12 = real.pivot_table(index=["scene", "view"], columns="model", values="speed"); say("real take 2 / take 1 speed: median", round((r12["REAL take 2"] / r12["REAL take 1"]).median(), 2), "range", (r12["REAL take 2"] / r12["REAL take 1"]).round(2).agg(["min", "max"]).tolist())
q = G.dropna(subset=["slow"]); OUT["slow_median"] = round(float(q.slow.median()), 2); OUT["slow_over2"] = ci(q.slow >= 2, q.unit); say("times slower than reality, median:", OUT["slow_median"], "| at least 2x slower:", pct(OUT["slow_over2"]), "n", len(q), "| at least as fast as reality:", round((q.slow <= 1).mean(), 3))
u = pd.DataFrame({"median x slower": q.groupby("model").slow.median(), "share >= 2x": q.groupby("model").slow.apply(lambda x: (x >= 2).mean()), "never arrives": G.groupby("model").never.mean(), "event time / real": G.groupby("model").late.median()}).loc[ORDER]; say(u.round(2).to_string()); OUT["slow_models_over25"] = int((u["share >= 2x"] >= .25).sum())
say(q.groupby("scene").slow.median().round(2).to_dict()); OUT["never"] = ci(G.never, G.unit); say("never arrives:", pct(OUT["never"])); q1 = V1.dropna(subset=["slow"]); OUT["slow_v1"] = [round(float(q1.slow.median()), 2), ci(q1.slow >= 2, q1.unit)]; say("v1:", OUT["slow_v1"][0], pct(OUT["slow_v1"][1]))
qd, qc = q[q.model.isin(DISC) & (q["view"] == "center")], q[~(q.model.isin(DISC) & (q["view"] == "center"))]; say("discovery / confirmation share >= 2x:", pct(ci(qd.slow >= 2, qd.unit)), pct(ci(qc.slow >= 2, qc.unit)))

say("\n# 3. Permanence and number of objects")
p = G[G.scene.isin(["roll-behind-box", "roll-front-box"])].groupby("scene").agg(never=("never", "mean"), n=("never", "size"), many=("count", lambda x: (x > 1).mean())); say(p.round(2).to_string())
x = G[G.scene != "ball-train"]; OUT["duplicate"] = ci(x["count"] > 1, x.unit); say("a second matching object at some time:", pct(OUT["duplicate"]), "| real:", int((real[real.scene != "ball-train"]["count"] > 1).sum()), "of", int((real.scene != "ball-train").sum())); dm = x.groupby("model")["count"].apply(lambda v: (v > 1).mean()).loc[ORDER]; say(dm.round(2).to_dict())

E = pd.read_csv(os.path.join(R, "audit2_labels.csv")).merge(pd.read_csv(os.path.join(R, "audit2_key.csv")), on="code"); say("\n# 4. Cause and effect, material, hidden ball (every clip labelled by eye, blind to the model)")
for s, k in (("dominos-with-space", "gap crossed"), ("weight-on-paper", "cup crushed (real: always)"), ("weight-on-ceramic", "mug broken (real: never)"), ("solid-ball-peakaboo", "ball not revealed as in reality")):
    q = E[E.scene == s]; OUT[s] = ci(q.label, q["view"] + q.model); say(f"{k}: {int(q.label.sum())} of {len(q)} = {pct(OUT[s])} | by model", q.groupby("model").label.sum().reindex(ORDER).to_dict(), "| by camera", q.groupby("view").label.mean().round(2).to_dict())
say(E[E.note.notna()].groupby(["scene", "note"]).size().to_string()); ab = E[E.scene.str.contains("weight")].pivot_table(index=["model", "view"], columns="scene", values="label"); OUT["paper_crushed_and_mug_intact"] = [int(((ab["weight-on-paper"] == 1) & (ab["weight-on-ceramic"] == 0)).sum()), len(ab)]; say("both right (cup crushed AND mug intact):", OUT["paper_crushed_and_mug_intact"])

O = pd.read_parquet(os.path.join(R, "outcomes.parquet")); say("\n# 5. Identity and scenes where nothing should happen")
d = O[(O.scene == "duck-static")]; dr, dg = d[d.model.str.startswith("REAL")], d[~d.model.str.startswith("REAL")]; say("duck, real extra change", dr.extra.max().round(4), "| generated: extra change over 3x real and over 1% of the frame:", round((dg.extra > max(.01, 3 * dr.extra.max())).mean(), 2), "| overall brightness changed by over 10%:", round(((dg.brightness - 1).abs() > .1).mean(), 2), "| duck size changed by over 25%:", round(((dg.area / dr.area.mean() - 1).abs() > .25).mean(), 2))
say(dg.assign(bad=(dg.extra > .01)).groupby("model").bad.mean().reindex(ORDER).round(2).to_dict())
h = O[(O.scene == "solid-ball-peakaboo") & ~O.model.str.startswith("REAL")]; say("revealed ball, area relative to the real one: median", round(h.ball_area.median(), 2), "| off by over 25%:", round(((h.ball_area.dropna() - 1).abs() > .25).mean(), 2), "| real take 2:", O[(O.scene == "solid-ball-peakaboo") & (O.model == "REAL take 2")].ball_area.round(2).tolist())
p = O[(O.scene == "teapot-rotates") & ~O.model.str.startswith("REAL")]; OUT["teapot_wrong"] = round(float((p.pot_order < .5).mean()), 2); say("teapot: views do not pass in the real order (wrong direction or stuck):", OUT["teapot_wrong"], p.assign(b=p.pot_order < .5).groupby("model").b.sum().reindex(ORDER).to_dict(), "| reaches the real final view (4 s or later):", round((p.pot_real_time >= 4).mean(), 2))

say("\n# 6. What do human raters see?")
v = pd.read_parquet(os.path.join(c.META, "votes.parquet")); v = v[v.bench == "v2"]; H = []
for k in ("blind", "ref"):
    a, b = v[f"weighted_results_video1_{k}"], v[f"weighted_results_video2_{k}"]; s = a / (a + b); H.append(pd.concat([pd.DataFrame(dict(url=v.video1, w=s)), pd.DataFrame(dict(url=v.video2, w=1 - s))]).dropna().groupby("url").w.mean().rename(k))
G = G.merge(pd.concat(H, axis=1), left_on="url", right_index=True, how="left")


def effect(d, col, y):
    """Difference in win share with the failure, removing the average of each model and of each recording; interval by resampling recordings."""
    def f(q):
        X = pd.get_dummies(q[["model", "unit"]], drop_first=True).astype(float).values; X = np.c_[np.ones(len(q)), q[col].astype(float), X]; return np.linalg.lstsq(X, q[y].values, rcond=None)[0][1]
    d = d.dropna(subset=[y]); us = d.unit.unique(); B = [f(pd.concat([d[d.unit == k].assign(unit=f"{k}{i}") for i, k in enumerate(rng.choice(us, len(us)))])) for _ in range(300)]; return [round(float(x), 3) for x in (f(d), *np.percentile(B, [2.5, 97.5]))]


g = G[G.roll].copy(); g["slow2"] = g.slow >= 2
for y in ("blind", "ref"):
    OUT["votes_restart_" + y] = effect(g, "restart", y); say(f"rolling scenes, {y}: win share with a restart minus without: {OUT['votes_restart_' + y]}")
mq = G.groupby("model").agg(q=("blind", "mean"), r=("restart", "mean")); allq = json.load(open(os.path.join(c.META, "models.json")))
vs = pd.concat([pd.DataFrame(dict(m=v.model1, w=v.weighted_results_video1_blind / (v.weighted_results_video1_blind + v.weighted_results_video2_blind))), pd.DataFrame(dict(m=v.model2, w=v.weighted_results_video2_blind / (v.weighted_results_video1_blind + v.weighted_results_video2_blind)))]).dropna().groupby("m").w.mean()
from scipy.stats import spearmanr
rr = t["v2 rolling"]; OUT["quality_vs_restart"] = [round(float(x), 3) for x in spearmanr(vs.reindex(rr.index), rr)]; OUT["quality_vs_slow"] = [round(float(x), 3) for x in spearmanr(vs.reindex(u.index), u["median x slower"])]; say("Spearman, overall realism votes of a model vs its restart rate:", OUT["quality_vs_restart"], "| vs slowness:", OUT["quality_vs_slow"])

say("\n# 7. VideoPhy-2: violated rules written or confirmed by raters (7 older models, text only)")
csv.field_size_limit(10 ** 9); P = pd.read_csv(os.path.join(c.META, "videophy2_test.csv"), engine="python"); P = P[P.model_name.notna()]
lit = lambda x: (ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else [])
KW = {"motion / force": r"gravity|fall|downward|accelerat|veloc|momentum|force|bounce|rebound|float|hover|speed|trajector|inertia|swing|motion", "contact / penetration": r"contact|touch|penetrat|pass through|grip|hold|collid|strike|hit", "shape or material": r"shape|deform|rigid|solid|intact|integrity|bend|break|crack|material",
      "permanence / number": r"disappear|appear|vanish|number of|remain(s)? (present|visible)|duplicat|merge|constant (in )?(number|mass|volume)|conserv", "event / cause": r"before|after|result(s|ing)? (in|from)|cause|sequence|begin|start|must (first|then)|when"}
rows = []
for _, r in P.iterrows():
    for x in set(lit(r.physics_rules_unfollowed) + lit(r.human_violated_rules)):
        rows.append((r.model_name, *[bool(re.search(k, x.lower())) for k in KW.values()]))
K = pd.DataFrame(rows, columns=["model", *KW]); say(len(K), "violated rules in", len(P), "clips; share mentioning each topic:", K[list(KW)].mean().round(2).to_dict()); say((K.groupby("model")[list(KW)].mean().round(2)).to_string())
L2 = {}
for _, r in P.iterrows():
    try:
        meta = ast.literal_eval(r.metadata_rules)
    except Exception:
        continue
    bad, good = set(lit(r.physics_rules_unfollowed)) | set(lit(r.human_violated_rules)), set(lit(r.physics_rules_followed))
    for k, ls in meta.items():
        for l in (ls if isinstance(ls, list) else [ls]):
            if k in bad or k in good:
                L2.setdefault((r.model_name, l), []).append(k in bad)
lt = pd.Series({k: np.mean(x) for k, x in L2.items() if len(x) >= 15}).unstack(); main = [x for x in ("Gravity", "Elasticity", "Friction", "Conservation of Momentum", "Conservation of Mass") if x in lt]; say(lt[main].round(2).to_string())
json.dump(OUT, open(os.path.join(R, "summary.json"), "w"), indent=1); open(os.path.join(R, "tables.txt"), "w").write("\n".join(L)); G.to_parquet(os.path.join(R, "motion_full.parquet")); V1.to_parquet(os.path.join(R, "motion_v1_full.parquet"))
