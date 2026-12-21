"""Download every clip named in PREREGISTRATION.md (no viewing). -> data/meta/sys_{A,A3,B1,B2}.parquet"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [os.path.join(ROOT, "validation"), os.path.join(ROOT, "src")]
import json
import catalog as c
from fetch import ROLL, finish
HF = "https://huggingface.co/datasets/"; S = c.scenes()
SRC = {"Super event": HF + "akashgokul-nvidia/cosmos3-physicsiq-evidence/resolve/main/superi2v_upsampled_verified_42p68/generations/raw/seed{r}/{f}.mp4", "Super state": HF + "deepkyu/cosmos3-physicsiq-verified-i2v-prompt-upsampling/resolve/main/cosmos3-super-i2v/run_{r}/{f}.mp4",
       "Nano state": HF + "deepkyu/cosmos3-physicsiq-verified-i2v-prompt-upsampling/resolve/main/cosmos3-nano-i2v/run_{r}/{f}.mp4", "Nano slow script": HF + "akashgokul-nvidia/cosmos3-physicsiq-evidence/resolve/main/nano_upsampled_verified_37p25/generations/raw/seed{r}/{f}.mp4",
       "Nano WPM": HF + "GrainSack/WPM-PhysicsIQ/resolve/main/plain/i2v/run_0{r1}/{f}.mp4", "Seedance timed": HF + "isoquant-labs/physics-iq-verified/resolve/main/i2v/run_0{r1}/{f}.mp4", "H3 timed": HF + "ssaroya/atom-1-physics-iq-verified-run01/resolve/main/run_0{r1}/{f}.mp4",
       "Wan 2.2 A14B": HF + "yongyizang/physicsiq-candidates/resolve/main/wan22_a14b/{i}/{f}_c{r:02d}.mp4", "Wan 2.2 5B": HF + "yongyizang/physicsiq-candidates/resolve/main/wan22_5b_candidates/{i}/{f}_c{r:02d}.mp4"}
NULL = ["ball-hits-nothing", "two-balls-pass", "glass-stays-same", "magnet-domino", "weight-protects-duck", "stable-blocks", "duck-and-dominos"]; FREE = ["ball-rolls-on-glass", "rolling-reflection"]
FALL = [("ball-and-block-fall", v) for v in c.VIEWS] + [("ball-in-sand", "center"), ("duck-falls-in-box", "center")]


def rows(models, recs, seeds=range(4)):
    for m in models:
        for s, v in recs:
            i = f"{S[s]['takes'][0][v]:04d}"; f = f"{i}_perspective-{v}_trimmed-{s}"
            for r in seeds:
                yield dict(scene=s, view=v, model=m, sample=r, url=SRC[m].format(r=r, r1=r + 1, i=i, f=f))


if __name__ == "__main__":
    M = list(json.load(open(os.path.join(c.META, "models.json")))); g = c.generated(); g = g[g.model.isin(M)]; R = [(s, v) for s in ROLL for v in c.VIEWS]; k = sys.argv[1]
    if k == "A": finish(pd.DataFrame(rows(["Super event", "Super state", "Wan 2.2 A14B", "Wan 2.2 5B"], R)), "sys_A.parquet")
    if k == "B1": finish(pd.DataFrame(rows(["Nano state", "Super state", "Super event", "Nano slow script", "Nano WPM", "Seedance timed", "H3 timed"], FALL)), "sys_B1.parquet")
    if k == "A3": finish(pd.concat([c.real(FREE), g[g.scene.isin(FREE)]], ignore_index=True), "sys_A3.parquet")
    if k == "B2": finish(pd.concat([c.real(NULL), g[g.scene.isin(NULL)]], ignore_index=True), "sys_B2.parquet")
