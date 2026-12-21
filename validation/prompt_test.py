"""Predictions (i) and (ii), and the three prompt types on identical images for Cosmos 3 Nano. -> validation/prompt_test.txt"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(os.path.dirname(HERE), "results"); rng = np.random.default_rng(3); L = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)


Q = pd.read_parquet(os.path.join(R, "motion_prompts.parquet")); A = pd.read_parquet(os.path.join(R, "motion_akash.parquet")); ask = Q.scene.isin(["roll-front-box", "roll-behind-box"])
D = pd.concat([Q[Q.model == "Cosmos3-Nano state"].assign(kind="state"), Q[(Q.model == "Cosmos3-Nano event") & ask].assign(kind="event A"), Q[(Q.model == "Cosmos3-Nano event") & ~ask].assign(kind="neutral"), A.assign(kind="event B")]); D["unit"] = D.scene + " " + D["view"]


def ci(d):
    u = d.unit.unique(); b = [pd.concat([d[d.unit == k] for k in rng.choice(u, len(u))]).restart.mean() for _ in range(2000)]; return f"{int(d.restart.sum())}/{len(d)} = {100 * d.restart.mean():.0f}% [{100 * np.percentile(b, 2.5):.0f}, {100 * np.percentile(b, 97.5):.0f}]"


def diff(a, b):
    m = D[D.kind == a].groupby("unit").restart.mean(); n = D[D.kind == b].groupby("unit").restart.mean(); d = (m - n).dropna().values; s = [rng.choice(d, len(d)).mean() for _ in range(4000)]; return f"{100 * d.mean():+.0f} points [{100 * np.percentile(s, 2.5):.0f}, {100 * np.percentile(s, 97.5):.0f}] over {len(d)} recordings"


say(D.pivot_table(index="scene", columns="kind", values="restart").round(2).to_string()); [say(k, ci(D[D.kind == k])) for k in ("event A", "event B", "state", "neutral")]
say("(i) event B minus state, 12 recordings:", diff("event B", "state")); say("(ii) event B minus neutral, 6 recordings:", diff("event B", "neutral")); say("state minus neutral, same 6 recordings:", diff("state", "neutral"))
x = D[D.scene.isin(["ball-train", "ball-rolls-off"])]; say("on ball-train and ball-rolls-off only:", {k: ci(x[x.kind == k]) for k in ("event B", "state", "neutral")}); say("never reaches the mark:", D.groupby("kind").t_mark.apply(lambda t: round(t.isna().mean(), 2)).to_dict())
open(os.path.join(HERE, "prompt_test.txt"), "w").write("\n".join(L))
