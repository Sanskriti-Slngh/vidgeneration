import os, runpy, sys, time, json
NCM = r"I:\tiyavideoproj\vidgeneration\ncm_mac"
BID = r"I:\tiyavideoproj\vidgeneration\ncm_bidir"
sys.path.insert(0, os.path.join(BID, "shim")); sys.path.insert(0, BID)
os.chdir(NCM)
sys.argv = ["src/train_probe.py", "--steps", "4000"]
t = time.time()
runpy.run_path(os.path.join(NCM, "src", "train_probe.py"), run_name="__main__")
sec = time.time() - t
from util import ledger
print("GPU minutes used so far:", round(ledger("train_probe_4000", sec), 2), "| this job sec:", round(sec, 1), flush=True)
