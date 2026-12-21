"""Automatic measures, unchanged code of ../src/motion.py. -> results/motion_sys_{A,B1}.parquet (prints counts only)"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, "src"))
import catalog as c
from motion import run
if __name__ == "__main__":
    for k in sys.argv[1:]:
        m = run(pd.read_parquet(os.path.join(c.META, f"sys_{k}.parquet")), f"motion_sys_{k}"); print(k, "measured", len(m), "| object found at the start:", m.groupby("model").seen0.mean().round(2).to_dict())
