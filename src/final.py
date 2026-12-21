"""Blind check of the conditioning test, its interval, speeds, and the two figures of the report."""
import json, os, sys
import cv2, matplotlib, numpy as np, pandas as pd
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
from prepare import load
from motion import reference
R, F = os.path.join(c.ROOT, "results"), os.path.join(c.ROOT, "figures"); rng = np.random.default_rng(2)
C = pd.read_parquet(os.path.join(R, "motion_cosmos.parquet")); S = np.load(os.path.join(R, "motion_cosmos_tracks.npz"))["s"]; C["mode"] = C.model.str[-3:]; C["unit"] = C.scene + C["view"]
a = pd.read_csv(os.path.join(R, "audit3_labels.csv"), comment="#").merge(pd.read_csv(os.path.join(R, "audit3_key.csv"))[["code", "small"]], on="code").merge(C, on="small", suffixes=("_eye", "")); print("blind check, restart (eye x automatic):", pd.crosstab(a.restart_eye, a.restart).values.tolist()); print("by eye, restart and replay per mode:\n", a.groupby("mode")[["restart_eye", "replay"]].agg(["sum", "size"]).to_string())
real = pd.read_parquet(os.path.join(R, "motion.parquet")); real = real[real.model.str.startswith("REAL")].groupby(["scene", "view"]).t_mark.mean()


def speed(i, r):
    s, mk = S[i], reference(r.scene, r["view"])["mark"]; p, q = np.flatnonzero(s >= 1), np.flatnonzero(s >= mk); return (mk - 1) / max((q[0] - p[0]) / 30, 1 / 60) if len(p) and len(q) else np.nan


G = pd.read_parquet(os.path.join(R, "motion_full.parquet")); rs = G.groupby(["scene", "view"]).rs.first(); C["slow"] = [rs[(r.scene, r["view"])] / speed(i, r) for i, r in C.iterrows()]; ok = C[C.scene != "ball-train"]
print("times slower than reality, median (3 scenes with a clean control):", ok.groupby("model").slow.median().round(2).to_dict(), "| share >= 2x:", ok.dropna(subset=["slow"]).groupby("mode").slow.apply(lambda x: round((x >= 2).mean(), 2)).to_dict())
us = C.unit.unique(); diff = [(lambda q: q[q["mode"] == "i2v"].restart.mean() - q[q["mode"] == "v2v"].restart.mean())(pd.concat([C[C.unit == u] for u in rng.choice(us, len(us))])) for _ in range(2000)]
print("restart, one image minus real video:", round(C[C["mode"] == "i2v"].restart.mean() - C[C["mode"] == "v2v"].restart.mean(), 3), np.percentile(diff, [2.5, 97.5]).round(3).tolist())

INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"; plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK, "figure.dpi": 160})
t = pd.read_csv(os.path.join(R, "restart_by_model.csv"), index_col=0).sort_values("v2 rolling"); fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.3), gridspec_kw=dict(width_ratios=[1.75, 1])); y = np.arange(len(t))
for yy, (_, r) in zip(y, t.iterrows()):
    if r["v1 rolling"] == r["v1 rolling"]:
        ax[0].plot([100 * r["v2 rolling"], 100 * r["v1 rolling"]], [yy, yy], color=GRID, lw=2, zorder=1)
ax[0].scatter(100 * t["v2 rolling"], y, s=52, color=BLUE, zorder=3, label="benchmark v2 (12 clips per model)"); ax[0].scatter(100 * t["v1 rolling"], y, s=52, facecolor="white", edgecolor=BLUE, linewidth=1.8, zorder=3, label="benchmark v1, separate generations (11-16 clips)")
ax[0].axvline(0, color=INK2, lw=1.2, ls=(0, (5, 4))); ax[0].annotate("real recordings: 0 of 24", (0, len(t) - .35), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK2, va="bottom"); ax[0].set_yticks(y, t.index); ax[0].set_xlim(-4, 104); ax[0].set_ylim(-.6, len(t) + .3); ax[0].set_xlabel("clips in which the rolling ball goes back first, %", color=INK2); ax[0].grid(axis="x", color=GRID); ax[0].set_axisbelow(True); ax[0].legend(frameon=False, fontsize=8, loc="lower right"); ax[0].set_title("Most image-to-video models restart the event", loc="left", fontsize=10.5, fontweight="bold")
m = C.groupby(["model"]).restart.agg(["sum", "size"]); lab = ["Cosmos3-nano i2v", "Cosmos3-nano v2v", "Cosmos3-super i2v", "Cosmos3-super v2v"]; x = [0, 1, 2.6, 3.6]; v = [100 * m["sum"][k] / m["size"][k] for k in lab]; ax[1].bar(x, v, width=.82, color=[BLUE, ORANGE] * 2); [ax[1].text(i, h + 1.5, f"{int(m['sum'][k])} of {int(m['size'][k])}", ha="center", fontsize=8.5, color=INK) for i, h, k in zip(x, v, lab)]
ax[1].set_xticks(x, ["one\nimage", "real\nvideo"] * 2); ax[1].set_ylim(0, 72); ax[1].text(.5, 64, "Cosmos 3 Nano", ha="center", fontsize=9, color=INK); ax[1].text(3.1, 64, "Cosmos 3 Super", ha="center", fontsize=9, color=INK); ax[1].set_yticks([]); ax[1].spines["left"].set_visible(False); ax[1].set_title("Real motion as input removes it", loc="left", fontsize=10.5, fontweight="bold"); fig.tight_layout(); fig.savefig(os.path.join(F, "restart_rates.png")); plt.close(fig)

TS = [0, .2, .4, .6, .9, 1.4, 2.2, 3.4]; M = pd.read_parquet(os.path.join(R, "motion_full.parquet")); rows, w = [], 200
pick = [("roll-front-box", "center", "REAL take 1", "real recording")] + [("roll-front-box", "center", k, k) for k in ("Gemini Omni 1.1 Flash", "Grok Imagine Video 1.5", "Dreamina Seedance 2.5")] + [("ball-rolls-off", "left", "REAL take 1", "real recording")] + [("ball-rolls-off", "left", k, k) for k in ("Vidu Q3 Pro", "Pixverse V5.6", "Happy Wan")]
for s, vw, k, lb in pick:
    p = os.path.join(c.ROOT, "data", "cache", s, f"{k.replace(' ', '_')}__{vw}__0.mp4"); f = load(p); row = np.hstack([cv2.resize(f[min(149, int(q * 30))], (w, 112), interpolation=cv2.INTER_AREA) for q in TS]); g = M[(M.small == p)]; tag = "" if lb.startswith("real") else ("  RESTART" if len(g) and bool(g.restart.iloc[0]) else "  no restart")
    cv2.rectangle(row, (0, 94), (8 * len(lb + tag) + 4, 112), (0, 0, 0), -1); cv2.putText(row, lb + tag, (4, 107), 0, .42, (255, 255, 255), 1, cv2.LINE_AA); rows.append(row)
h = np.full((18, w * len(TS), 3), 255, np.uint8); [cv2.putText(h, f"{q:.1f} s", (i * w + 4, 13), 0, .42, (40, 40, 40), 1, cv2.LINE_AA) for i, q in enumerate(TS)]; cv2.imwrite(os.path.join(F, "restart_examples.jpg"), np.vstack([h] + rows[:4] + [np.full((6, w * len(TS), 3), 255, np.uint8)] + rows[4:]), [1, 92])
