import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
from motion import run
if __name__ == "__main__":
    m = run(pd.read_parquet(os.path.join(c.META, "clips_v1.parquet")), "motion_v1"); print(len(m), "clips measured")
