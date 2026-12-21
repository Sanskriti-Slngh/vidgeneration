import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
import catalog as c
from fetch import ROLL
from motion import run
if __name__ == "__main__":
    q = pd.read_parquet(os.path.join(c.META, "val_prompt_clips.parquet")); m = run(q[q.scene.isin(ROLL)], "motion_prompts"); print("measured", len(m))
