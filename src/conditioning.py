"""Cosmos 3 from one image (i2v) against several seconds of real video (v2v), same scenes, cameras and seeds. -> results/conditioning.csv"""
import concurrent.futures as cf, os, subprocess, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
from prepare import small
SC = ["roll-front-box", "roll-behind-box", "ball-train", "ball-rolls-off"]; HF = "https://huggingface.co/datasets/deepkyu/cosmos3-physicsiq-verified-{m}-prompt-upsampling/resolve/main/"


def rows():
    S = c.scenes()
    for m in ("i2v", "v2v"):
        for size in ("nano", "super"):
            for seed in (0, 1):
                for s in SC:
                    for v in c.VIEWS:
                        yield dict(scene=s, view=v, model=f"Cosmos3-{size} {m}", sample=seed, url=HF.format(m=m) + f"cosmos3-{size}-{m}/run_{seed}/{S[s]['takes'][0][v]:04d}_perspective-{v}_trimmed-{s}.mp4")


if __name__ == "__main__":
    from motion import run
    for m in ("i2v", "v2v"):
        subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", os.path.join(c.META, f"cosmos_{m}_prompts.csv"), HF.format(m=m) + f"cosmos3-nano-{m}/descriptions.csv"], check=True)
    d, bad = c.fetch(pd.DataFrame(rows()), workers=6); print("clips", len(d), "failed", bad[:3]); d = d[[os.path.exists(p) for p in d.path]].copy()
    with cf.ThreadPoolExecutor(4) as ex:
        d["small"] = list(ex.map(small, [r for _, r in d.iterrows()]))
    d.to_parquet(os.path.join(c.META, "clips_cosmos.parquet")); m = run(d, "motion_cosmos"); m.to_csv(os.path.join(c.ROOT, "results", "conditioning.csv"), index=False)
    print(m.groupby("model").agg(restart=("restart", "mean"), n=("restart", "size"), back_median=("back", "median"), never=("t_mark", lambda x: x.isna().mean()), seen0=("seen0", "mean")).round(2).to_string()); print(m.pivot_table(index="scene", columns="model", values="restart").round(2).to_string())
    a, b = (pd.read_csv(os.path.join(c.META, f"cosmos_{k}_prompts.csv")) for k in ("i2v", "v2v")); print("prompt columns", list(a)); k = [x for x in a if "desc" in x.lower() or "prompt" in x.lower()][0]
    print("same prompts for both:", (a[k].values == b[k].values).mean() if len(a) == len(b) else "different length"); i = a[a.apply(lambda r: "roll-front-box" in str(r.values), axis=1)].index[0]; print("i2v:", a[k][i][:900]); print("v2v:", b[k][i][:900])
