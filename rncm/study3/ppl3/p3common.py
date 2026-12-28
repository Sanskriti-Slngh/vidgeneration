"""PPL-3 tier (user approval 2026-12-28: conditional tier, hard cap 8 union GPU-hours, profiling, training, evaluation
and retries included; a NEW ledger) shared setup. PROTOCOL_PPL3.md.

PPL-3 reuses PPL-2's training and evaluation code unchanged in their default behavior (train_p2.py, eval_p2.py). Those
modules import study3/ppl2/p2common.py, which points the GPU ledger at the PPL-2 file and asserts it. This module imports
p2common first, then RE-POINTS the ledger, the crash log and p2common's own LEDGER_P2 / CAP_P2 names at this tier's
file results/s3/ppl3/gpu_ledger.json, cap 8.0, so that (a) the PPL-2 ledger (12.773 h, closed) is never written and
(b) the PPL-2 modules' import-time asserts check the PPL-3 routing. Child processes inherit RNCM_LEDGER / _CAP.

redirect_outputs() (called by the wrappers AFTER importing train_p2 / eval_p2, whose arm tables point at the PPL-2
checkpoints) moves every NEW output (checkpoints, evaluation dirs) under runs/s3/ppl3; existing PPL-2 outputs are read
from their own paths and never written."""
import os, sys

P3 = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.dirname(P3)
P2DIR = os.path.join(S3, "ppl2")
for p in (P2DIR, P3):
    if p not in sys.path:
        sys.path.insert(0, p)
import p2common as P  # noqa: E402  (sets the PPL-2 routing; re-pointed below)
C = P.C
RUNS2, RES2 = P.RUNS, P.RES                               # PPL-2 outputs (read-only from this tier)
RES = os.path.join(C.RES3, "ppl3")
RUNS = os.path.join(C.RUNS3, "ppl3")
os.makedirs(RES, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
LEDGER_P3 = os.path.join(RES, "gpu_ledger.json")
CAP_P3 = 8.0
os.environ["RNCM_LEDGER"] = LEDGER_P3
os.environ["RNCM_LEDGER_CAP"] = str(CAP_P3)
os.environ["RNCM_CRASH_LOG"] = os.path.join(RES, "cpu_crash_log.jsonl")
C.ledger.PATH, C.ledger.CAP_H = LEDGER_P3, CAP_P3
P.LEDGER_P2, P.CAP_P2 = LEDGER_P3, CAP_P3                 # PPL-2 modules' asserts now check the PPL-3 routing
assert C.ledger.PATH.endswith(os.path.join("s3", "ppl3", "gpu_ledger.json")) and C.ledger.CAP_H == 8.0
SEEDS = (40, 41)
GEN2 = lambda name: os.path.join(RUNS2, f"gen_{name}", "gen.pt")                       # PPL-2 checkpoints (frozen)
GEN3 = lambda name: os.path.join(RUNS, f"gen_{name}", "gen.pt")                        # PPL-3 trainings
EDIR2 = lambda arm: os.path.join(RUNS2, "eval", arm)                                    # PPL-2 evaluation outputs
EDIR3 = lambda arm: os.path.join(RUNS, "eval", arm)


def redirect_outputs():
    """new outputs of train_p2 / eval_p2 under runs/s3/ppl3 (call after importing them)."""
    P.RUNS, P.RES = RUNS, RES


def rdir(name):
    d = os.path.join(RUNS, name)
    os.makedirs(d, exist_ok=True)
    return d
