"""PPL-2 tier (user approval 2026-12-27: hard cap 15 union GPU-hours, profiling, failed runs, pilots, training,
evaluation and retries included) shared setup.

Importing this module imports s3common (paths, pools, tokenizer helpers), then RE-POINTS the GPU ledger to this tier's
own file: results/s3/ppl2/gpu_ledger.json, cap 15.0. The closed Study 3 ledger (results/s3/gpu_ledger.json, 11.526 h) and
the F2 ledger (results/s3/f2/gpu_ledger.json, 0.597 h) are never written by PPL-2. Child processes inherit the PPL-2
ledger through RNCM_LEDGER / RNCM_LEDGER_CAP; every script of this tier imports this module before anything that opens a
ledger Job, and asserts the routing."""
import os, sys

P2 = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.dirname(P2)
for p in (S3, os.path.join(S3, "followup"), os.path.join(S3, "f2"), P2):
    if p not in sys.path:
        sys.path.insert(0, p)
import s3common as C  # noqa: E402

RES = os.path.join(C.RES3, "ppl2")
RUNS = os.path.join(C.RUNS3, "ppl2")
os.makedirs(RES, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
LEDGER_P2 = os.path.join(RES, "gpu_ledger.json")
CAP_P2 = 15.0
os.environ["RNCM_LEDGER"] = LEDGER_P2
os.environ["RNCM_LEDGER_CAP"] = str(CAP_P2)
os.environ["RNCM_CRASH_LOG"] = os.path.join(RES, "cpu_crash_log.jsonl")
C.ledger.PATH, C.ledger.CAP_H = LEDGER_P2, CAP_P2
assert C.ledger.PATH.endswith(os.path.join("s3", "ppl2", "gpu_ledger.json")) and C.ledger.CAP_H == 15.0
SEEDS = (40, 41)
PILOT_SEED = 39                                       # pilot trainings only (never a main-run seed)
GLAT_GEN = lambda s: os.path.join(C.RUNS3, f"gen_GLAT_s{s}", "gen.pt")                    # frozen (read-only)
GHIER_GEN = {40: C.study2_gen("A_ovr"), 41: os.path.join(C.RUNS3, "gen_GHIER_s41", "gen.pt")}
GFLAT_GEN = lambda s: os.path.join(C.RUNS3, f"gen_GFLAT_s{s}", "gen.pt")
GEN = lambda name: os.path.join(RUNS, f"gen_{name}", "gen.pt")                           # PPL-2 trainings
F2RUNS = os.path.join(C.RUNS3, "f2")
F1 = os.path.join(C.RUNS3, "followup", "f1")


def rdir(name):
    d = os.path.join(RUNS, name)
    os.makedirs(d, exist_ok=True)
    return d
