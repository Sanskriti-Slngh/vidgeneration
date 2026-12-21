"""Download the generated clips of both experiments (no viewing). -> data/meta/val_clips.parquet, val_prompt_clips.parquet"""
import concurrent.futures as cf, json, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
import catalog as c
from prepare import small
from select_scenes import get
FAM = {"block-domino": "toppling", "dominos-with-space": "toppling", "fill-glass-red-drink": "pouring", "liquid-overfill": "pouring", "cut-orange": "cutting", "cut-paper": "cutting", "potato-in-water": "dropping", "domino-in-juice": "dropping",
       "silk-cover": "lowering", "siphon": "lowering"}
IRR = [s for s, f in FAM.items() if f != "lowering"]; ROLL = ["roll-front-box", "roll-behind-box", "ball-train", "ball-rolls-off"]; HF = "https://huggingface.co/datasets/"
SRC = {"Cosmos3-Nano event": ("GrainSack/WPM-PhysicsIQ/resolve/main/plain/i2v/run_0{r}/", (1, 2, 3, 4)), "Cosmos3-Nano state": ("deepkyu/cosmos3-physicsiq-verified-i2v-prompt-upsampling/resolve/main/cosmos3-nano-i2v/run_{r}/", (0, 1, 2, 3)),
       "Seedance 2.5 state": ("isoquant-labs/physics-iq-verified/resolve/main/i2v/run_0{r}/", (1, 2, 3, 4)), "MiniMax H3 state": ("ssaroya/atom-1-physics-iq-verified-run01/resolve/main/run_0{r}/", (1, 2, 3, 4))}


def ext():
    S = c.scenes()
    for k, (u, runs) in SRC.items():
        for s in ROLL + (IRR if k.startswith("Cosmos") else []):
            for v in (c.VIEWS if s in ROLL else ("center",)):
                for r in (runs if s in ROLL else runs[:2]):
                    yield dict(scene=s, view=v, model=k, sample=r, url=HF + u.format(r=r) + f"{S[s]['takes'][0][v]:04d}_perspective-{v}_trimmed-{s}.mp4")


def finish(d, name):
    d, bad = c.fetch(d, workers=5); d = d[[os.path.exists(p) for p in d.path]].copy()
    with cf.ThreadPoolExecutor(3) as ex:
        d["small"] = list(ex.map(small, [r for _, r in d.iterrows()]))
    d.to_parquet(os.path.join(c.META, name)); print(name, len(d), "failed", len(bad), bad[:2]); print(d.groupby("model").size().to_dict(), flush=True)


if __name__ == "__main__":
    M = list(json.load(open(os.path.join(c.META, "models.json")))); g = c.generated(); finish(pd.concat([c.real(list(FAM)), g[g.scene.isin(FAM) & g.model.isin(M)]], ignore_index=True), "val_clips.parquet"); finish(pd.DataFrame(ext()), "val_prompt_clips.parquet")
    with cf.ThreadPoolExecutor(5) as ex:
        list(ex.map(lambda a: get(*a), [(s, v, t) for s in FAM for v in c.VIEWS for t in (1, 2)]))
    print("real timelines ready")
