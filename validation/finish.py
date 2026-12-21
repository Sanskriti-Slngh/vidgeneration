"""Blind check of the zero-restart result, and the summary figure."""
import json, os, sys
import matplotlib, numpy as np, pandas as pd
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); R = os.path.join(ROOT, "results")
k = pd.read_csv(os.path.join(HERE, "key_neutral.csv")); k["eye"] = k.code.isin("N00 N04 N06 N08 N11 N28".split()); k[["code", "eye"]].to_csv(os.path.join(HERE, "labels_neutral.csv"), index=False)
m = pd.concat([pd.read_parquet(os.path.join(R, f"motion_{x}.parquet")) for x in ("prompts", "akash")]).drop_duplicates("small").set_index("small").restart; k["auto"] = k.small.map(m); print("eye x automatic:", pd.crosstab(k.eye, k.auto).values.tolist(), "| by group, restarts by eye:", k.groupby("model").eye.agg(["sum", "size"]).to_dict("index"))
INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"; plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": GRID, "ytick.color": INK, "xtick.color": INK2, "figure.dpi": 160})


def bars(ax, rows, title, xl):
    y = np.arange(len(rows))[::-1]; v = [100 * a / n for _, a, n in rows]; ax.barh(y, v, height=.62, color=BLUE); ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100]); ax.tick_params(length=0); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True); ax.set_xlabel(xl, color=INK2); ax.set_title(title, loc="left", fontsize=10, fontweight="bold", x=-.42)
    [ax.text(a + 1.5, b, f"{r[1]} of {r[2]}", va="center", color=INK, fontsize=8.5) for a, b, r in zip(v, y, rows)]


f, ax = plt.subplots(1, 2, figsize=(10.2, 3.3)); bars(ax[0], [("rolling balls (earlier)", 72, 144), ("dropped objects", 8, 23), ("tipped dominoes", 6, 23), ("pouring", 1, 24), ("cutting, tearing", 1, 24), ("real recordings", 0, 15)], "It depends on the event (12 models)", "clips that undo visible progress, %")
bars(ax[1], [('"ball emerges from the pipe"', 42, 48), ('"already clear of the pipe"', 24, 48), ('"ball rolls right", nothing\nabout leaving the pipe *', 0, 24)], "It depends on the wording (Cosmos 3 Nano)", "rolling-ball clips that restart, %"); f.text(.995, .01, "* 2 of the 4 scenes; on those two: 79%, 25%, 0%", ha="right", fontsize=7.5, color=INK2); f.tight_layout(rect=(0, .03, 1, 1)); f.savefig(os.path.join(ROOT, "figures", "validation.png"))
