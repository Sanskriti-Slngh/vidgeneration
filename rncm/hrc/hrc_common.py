"""HRC (Hierarchical Revisable Concepts) shared setup. proposal/HIERARCHICAL_REVISABLE_CONCEPTS.md, PROTOCOL_HRC.md.

Importing this module imports study3/s3common (paths, pools, tokenizer helpers; it points the GPU ledger at the CLOSED
Study 3 ledger), then RE-POINTS the ledger, the crash log and the environment at HRC's own ledger:
results/hrc/gpu_ledger.json, cap CAP_H (Phase B: 8.0 union GPU-hours; raised to 16.0 by the user on 2026-12-30 for
experiments E1 / E2 of PROTOCOL_HRC.md §12, record results/hrc/budget_approval_16h.txt). The closed ledgers (Study 3,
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
CAP_H = 16.0                                   # 8.0 until 2026-12-30; raised by user approval (PROTOCOL_HRC.md §12)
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
# Exploratory continuations (post-hoc amendments; PROTOCOL_HRC.md §11). An analysis / evaluation prefix listed here reads
# the run directories of `run_prefix`; every output of it is labelled with `label`; it requires the approval marker. The
# original prefix's midpoint verdict and files are never modified.
CONTINUATIONS = {
    "HRCv2x": dict(run_prefix="HRCv2", approval=os.path.join(RUNS, "CONTINUATION_HRCv2_APPROVED"), protocol="PROTOCOL_HRC.md §11",
                   label="EXPLORATORY post-hoc continuation (user amendment 2026-12-30) of the HRCv2 runs past their "
                         "preregistered midpoint stop (T2 failed at both seeds; that failure stands). Not a preregistered result."),
}

# PROTOCOL_HRC.md §12 (user approval 2026-12-30): exploratory follow-up experiments, each behind its own marker
EXPERIMENTS = {
    "HRCe2": dict(approval=os.path.join(RUNS, "EXP12_APPROVED"), protocol="PROTOCOL_HRC.md §12 (E2)",
                  label="EXPLORATORY follow-up E2 (user approval 2026-12-30): fresh HRC v2 trained to matched direct "
                        "video-reconstruction exposure (14,118 steps). Not a preregistered Phase B result."),
    "GFLATardm": dict(approval=os.path.join(RUNS, "EXP12_APPROVED"), protocol="PROTOCOL_HRC.md §12 (E1)",
                      label="EXPLORATORY follow-up E1 (user approval 2026-12-30): G-FLAT architecture trained with HRC's "
                            "video-reconstruction objective and mask distribution. Not a preregistered Phase B result."),
}


def require_experiment_approval(arm):
    pre = split_arm(arm)[0]
    e = EXPERIMENTS.get(pre)
    if e is None:
        return None
    if not os.path.exists(e["approval"]):
        raise SystemExit(f"refused: {arm} belongs to {e['protocol']} and {e['approval']} is missing")
    return e


def split_arm(arm):
    """'HRCv2x_s40_at3750' -> ('HRCv2x', '40', '_at3750'); arms without '_s<seed>' -> (arm, None, '')."""
    import re
    m = re.match(r"^(.+?)_s(\d+)(.*)$", arm)
    return (m.group(1), m.group(2), m.group(3)) if m else (arm, None, "")


def continuation_of(arm):
    """the CONTINUATIONS entry of this arm's prefix, or None."""
    return CONTINUATIONS.get(split_arm(arm)[0])


def run_dir(arm):
    """training directory of an arm: gen_<arm> (as before), or the original run's directory for a continuation prefix."""
    pre, seed, _ = split_arm(arm)
    c = CONTINUATIONS.get(pre)
    if c is not None and seed is not None:
        return os.path.join(RUNS, f"gen_{c['run_prefix']}_s{seed}")
    return os.path.join(RUNS, f"gen_{arm}")


def require_continuation_approval(arm):
    c = continuation_of(arm)
    if c is None or not os.path.exists(c["approval"]):
        raise SystemExit(f"refused: {arm} is not an approved exploratory continuation ({c and c['approval']} missing)")
    return c


def require_run_continuation(run_name):
    """training side: the run 'HRCv2_s40' may be continued only if a CONTINUATIONS entry names its prefix and its
    approval marker exists."""
    pre, seed, rest = split_arm(run_name)
    for k, v in CONTINUATIONS.items():
        if v["run_prefix"] == pre and seed is not None and not rest:
            return require_continuation_approval(f"{k}_s{seed}")
    raise SystemExit(f"refused: no approved exploratory continuation covers run {run_name}")


GEN = lambda name: os.path.join(run_dir(name), "gen.pt")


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
