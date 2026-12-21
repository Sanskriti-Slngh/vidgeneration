import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
import catalog as c
from fetch import ROLL, finish
from motion import run
U = "https://huggingface.co/datasets/akashgokul-nvidia/cosmos3-physicsiq-evidence/resolve/main/nano_upsampled_verified_37p25/generations/raw/seed{r}/"
if __name__ == "__main__":
    S = c.scenes(); d = pd.DataFrame([dict(scene=s, view=v, model="Cosmos3-Nano event2", sample=r, url=U.format(r=r) + f"{S[s]['takes'][0][v]:04d}_perspective-{v}_trimmed-{s}.mp4") for s in ROLL for v in c.VIEWS for r in range(4)])
    finish(d, "val_akash.parquet"); run(pd.read_parquet(os.path.join(c.META, "val_akash.parquet")), "motion_akash"); print("measured")
