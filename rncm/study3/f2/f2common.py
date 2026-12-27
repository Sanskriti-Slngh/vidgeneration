"""Study 3 follow-up F2 (exploratory, training-free; PROTOCOL_F2.md) shared setup.

Importing this module imports s3common (paths, pools, tokenizer helpers; Study 3's ledger assertion runs there), then
RE-POINTS the GPU ledger to F2's own file: results/s3/f2/gpu_ledger.json, cap 1.0 union GPU-hour (the user's separate
authorization of 2026-12-27; the closed Study 3 ledger, results/s3/gpu_ledger.json at 11.526 h, is never written by F2).
Child processes inherit the F2 ledger through RNCM_LEDGER / RNCM_LEDGER_CAP."""
import os, sys

F2 = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.dirname(F2)
for p in (S3, os.path.join(S3, "followup"), F2):
    if p not in sys.path:
        sys.path.insert(0, p)
import s3common as C  # noqa: E402

RES = os.path.join(C.RES3, "f2")
RUNS = os.path.join(C.RUNS3, "f2")
os.makedirs(RES, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
LEDGER_F2 = os.path.join(RES, "gpu_ledger.json")
CAP_F2 = 1.0
os.environ["RNCM_LEDGER"] = LEDGER_F2
os.environ["RNCM_LEDGER_CAP"] = str(CAP_F2)
os.environ["RNCM_CRASH_LOG"] = os.path.join(RES, "cpu_crash_log.jsonl")
C.ledger.PATH, C.ledger.CAP_H = LEDGER_F2, CAP_F2
assert C.ledger.PATH.endswith(os.path.join("s3", "f2", "gpu_ledger.json")) and C.ledger.CAP_H == 1.0
SEEDS = (40, 41)
GEN_PATH = lambda s: os.path.join(C.RUNS3, f"gen_GLAT_s{s}", "gen.pt")
REF_EVAL = lambda s: os.path.join(C.RUNS3, "eval", f"GLAT_s{s}__dev3t")     # the existing G-LAT evaluation (read-only)
F1 = os.path.join(C.RUNS3, "followup", "f1")                                  # F1 outputs (read-only)


def rdir(name):
    d = os.path.join(RUNS, name)
    os.makedirs(d, exist_ok=True)
    return d
