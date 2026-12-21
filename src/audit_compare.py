import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
R = os.path.join(c.ROOT, "results")
a = pd.read_csv(os.path.join(R, "audit_labels.csv"), comment="#").merge(pd.read_csv(os.path.join(R, "audit_key.csv")), on="code"); m = pd.read_parquet(os.path.join(R, "motion.parquet"))
d = a.merge(m, left_on="cache", right_on="small", suffixes=("_eye", "")); t = pd.crosstab(d.restart_eye, d.restart); print(t)
print("agreement", round((d.restart_eye == d.restart).mean(), 3), "| found", round(d[d.restart_eye == 1].restart.mean(), 3), "| false alarms", round(d[d.restart_eye == 0].restart.mean(), 3))
print(d[d.restart_eye != d.restart][["code", "scene", "view", "model", "restart_eye", "back", "vanished_back", "t_mark", "seen0", "seen", "bg_median", "bg_changed"]].round(2).to_string())
