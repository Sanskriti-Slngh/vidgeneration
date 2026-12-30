"""HRC (Hierarchical Revisable Concepts) shared setup. proposal/HIERARCHICAL_REVISABLE_CONCEPTS.md, PROTOCOL_HRC.md.

Importing this module imports study3/s3common (paths, pools, tokenizer helpers; it points the GPU ledger at the CLOSED
Study 3 ledger), then RE-POINTS the ledger, the crash log and the environment at HRC's own ledger:
results/hrc/gpu_ledger.json, cap CAP_H (Phase B: 8.0 union GPU-hours, pending approval). The closed ledgers (Study 3,
F2, PPL-2/3/4, CGC diagnostic, Stage 0) are never written by HRC code.

Compute protection: every GPU job of this package calls require_gpu_approval() before it opens a ledger Job. It refuses
unless runs/hrc/PHASE_B_APPROVED exists (written only after the user's written approval of Phase B). CPU work (tests,
smoke training, scoring, analysis) needs no marker and never initializes CUDA.

Thread limits: THREADS CPU threads (RNCM_THREADS overrides), as PPL-4 (the machine is shared)."""
import os, sys

THREADS = int(os.environ.get("RNCM_THREADS", "2"))
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k, str(THREADS))

HRC = os.path.dirname(os.path.abspath(__file__))
RNCM = os.path.dirname(HRC)
S3 = os.path.join(RNCM, "study3")
for p in (S3, os.path.join(S3, "ppl2"), HRC):
    if p not in sys.path:
        sys.path.insert(0, p)
import s3common as C  # noqa: E402  (Study 3 routing; re-pointed below)

RES = os.path.join(RNCM, "results", "hrc")
RUNS = os.path.join(RNCM, "runs", "hrc")
os.makedirs(RES, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
LEDGER = os.path.join(RES, "gpu_ledger.json")
CAP_H = 8.0
os.environ["RNCM_LEDGER"] = LEDGER
os.environ["RNCM_LEDGER_CAP"] = str(CAP_H)
os.environ["RNCM_CRASH_LOG"] = os.path.join(RES, "cpu_crash_log.jsonl")
C.ledger.PATH, C.ledger.CAP_H = LEDGER, CAP_H
assert C.ledger.PATH.endswith(os.path.join("results", "hrc", "gpu_ledger.json")) and C.ledger.CAP_H == CAP_H
APPROVAL = os.path.join(RUNS, "PHASE_B_APPROVED")
SEEDS = (40, 41)

# frozen baselines (read-only)
GFLAT_GEN = lambda s: os.path.join(C.RUNS3, f"gen_GFLAT_s{s}", "gen.pt")
GHIER_GEN = {40: C.study2_gen("A_ovr"), 41: os.path.join(C.RUNS3, "gen_GHIER_s41", "gen.pt")}
BASE_FWD2 = {("GFLAT", 40): os.path.join(C.RUNS3, "eval", "GFLAT_s40__dev3t"),
             ("GFLAT", 41): os.path.join(C.RUNS3, "eval", "P2_GFLAT_s41__dev3t"),
             ("GHIER", 40): os.path.join(C.RUNS3, "eval", "GHIER_s40"),
             ("GHIER", 41): os.path.join(C.RUNS3, "eval", "GHIER_s41")}
GEN = lambda name: os.path.join(RUNS, f"gen_{name}", "gen.pt")


def edir(arm, *sub):
    d = os.path.join(RUNS, "eval", arm, *sub)
    os.makedirs(d, exist_ok=True)
    return d


def require_gpu_approval(what):
    if not os.path.exists(APPROVAL):
        raise SystemExit(f"refused: {what} needs the GPU and Phase B is not approved ({APPROVAL} missing)")
    assert C.ledger.PATH == LEDGER and C.ledger.CAP_H == CAP_H


def set_threads():
    import torch
    torch.set_num_threads(THREADS)
    try:
        torch.set_num_interop_threads(THREADS)
    except RuntimeError:
        pass
