import os, runpy, sys, time
NCM = r"I:\tiyavideoproj\vidgeneration\ncm_mac"; BID = r"I:\tiyavideoproj\vidgeneration\ncm_bidir"
sys.path.insert(0, os.path.join(BID, "shim")); sys.path.insert(0, BID)
os.chdir(NCM)
sys.argv = ["src/probe_eval.py", "--controls", "--n", "512", "--out", os.path.join(BID, "results", "probe_controls_retrained.jsonl")]
t = time.time()
runpy.run_path(os.path.join(NCM, "src", "probe_eval.py"), run_name="__main__")
from util import ledger
print("GPU minutes used so far:", round(ledger("probe_controls", time.time() - t), 2), flush=True)
