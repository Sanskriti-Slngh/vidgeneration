"""PPL-4 tier (user approval 2026-12-28 late: the quality-focused 2 x 2 on the blocked-path VQ plan; hard cap 8 union
GPU-hours, profiling, training and evaluation included, target ~6; a NEW ledger). PROTOCOL_PPL4.md.

PPL-4 reuses PPL-2 / PPL-3 training and evaluation code (train_p2.py, eval_p2.py, p3eval.py), unchanged in their default
behavior. Those modules point the GPU ledger at their own tiers' files (p2common -> PPL-2, p3common -> PPL-3, both
CLOSED: 12.773 h and 7.960 h). This module imports them first, then RE-POINTS the ledger, the crash log and both tiers'
LEDGER names at results/s3/ppl4/gpu_ledger.json, cap 8.0, so the closed ledgers are never written. Child processes
inherit RNCM_LEDGER / RNCM_LEDGER_CAP.

redirect_outputs() moves every NEW output under runs/s3/ppl4 (checkpoints, evaluation dirs). PPL-2 / PPL-3 outputs (the
matched cell LAT40SG and every baseline) are read from their own paths and never written.

Thread limits (2026-12-28, shared machine, CPU contention check): every PPL-4 process limits its CPU threads to
THREADS (torch intra-op and inter-op, OMP / MKL / OpenBLAS) unless RNCM_THREADS overrides it. set_threads() is called by
the wrappers before any work."""
import os, sys

THREADS = int(os.environ.get("RNCM_THREADS", "2"))
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k, str(THREADS))

P4 = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.dirname(P4)
for p in (os.path.join(S3, "ppl2"), os.path.join(S3, "ppl3"), P4):
    if p not in sys.path:
        sys.path.insert(0, p)
import p3common as Q3  # noqa: E402  (imports p2common; points at PPL-3, re-pointed below)
P = Q3.P
C = Q3.C
RUNS2, RES2, RUNS3, RES3 = Q3.RUNS2, Q3.RES2, Q3.RUNS, Q3.RES
RES = os.path.join(C.RES3, "ppl4")
RUNS = os.path.join(C.RUNS3, "ppl4")
os.makedirs(RES, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
LEDGER_P4 = os.path.join(RES, "gpu_ledger.json")
CAP_P4 = 10.5  # 2026-12-29: cap raised 8.0 -> 10.5 by the user's written approval (evaluations only; PROTOCOL_PPL4.md §6.4).
os.environ["RNCM_LEDGER"] = LEDGER_P4
os.environ["RNCM_LEDGER_CAP"] = str(CAP_P4)
os.environ["RNCM_CRASH_LOG"] = os.path.join(RES, "cpu_crash_log.jsonl")
C.ledger.PATH, C.ledger.CAP_H = LEDGER_P4, CAP_P4
P.LEDGER_P2, P.CAP_P2 = LEDGER_P4, CAP_P4                 # PPL-2 modules' asserts check the PPL-4 routing
Q3.LEDGER_P3, Q3.CAP_P3 = LEDGER_P4, CAP_P4               # PPL-3 modules' asserts check the PPL-4 routing
assert C.ledger.PATH.endswith(os.path.join("s3", "ppl4", "gpu_ledger.json")) and C.ledger.CAP_H == 10.5
SEEDS = (40, 41)
CELLS = dict(AH=("argmin", "hard"), AS=("argmin", "soft"), SH=("sample", "hard"), SS=("sample", "soft"))
NEW_CELLS = ("AS", "SH", "SS")                            # AH = PPL-3's LAT40SG (reused; PROTOCOL_PPL4.md §2.3)
arm_name = lambda cell, seed: (f"LAT40SG_s{seed}" if cell == "AH" else f"SG{cell}_s{seed}")
GEN4 = lambda name: os.path.join(RUNS, f"gen_{name}", "gen.pt")
EDIR4 = lambda arm: os.path.join(RUNS, "eval", arm)


def set_threads():
    import torch
    torch.set_num_threads(THREADS)
    try:
        torch.set_num_interop_threads(THREADS)
    except RuntimeError:                                   # already set in this process
        pass


def redirect_outputs():
    """new outputs of train_p2 / eval_p2 / p3eval under runs/s3/ppl4 (call after importing them)."""
    P.RUNS, P.RES = RUNS, RES          # (p3common.RUNS is NOT changed: its EDIR3 must keep reading PPL-3 outputs)
