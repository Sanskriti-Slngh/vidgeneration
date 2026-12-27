"""Study 3 evaluation pools (review 2 approval, 2026-12-26). Seeds drawn with `secrets` on 2026-12-26 before any Study 3
training and checked unique: no hit for any of them (plain or digit-grouped) in any tracked or untracked text file of
the repository (git grep + grep -r). Study 1's and Study 2's pools stay in tools/splits.py, unchanged.

  dev3ev    event-annotated contexts: every Phase 3 measurement and decision of the 12 h tier
  mcal3     simulator-only metric calibration (event-readout tolerances, presence threshold, degradation validation);
            never used to compare models
  confirm3  SEALED. Opened only via open_confirm3(stage) with RNCM_OPEN_CONFIRM3 = "<stage>:<decision-record commit>";
            not opened in the 12 h tier.
confirm2 and Study 1's final pool remain sealed by tools/splits.py; this module never touches them.
"""
import json, os, time

SEEDS = dict(dev3ev=7_782_618, mcal3=5_100_594,
             # PROPOSED amendment S3-A (2026-12-26 ~20:15): fresh event contexts for the prospective trajectory-coordination
             # evaluation; drawn with secrets, no hit in the repository (git grep + grep -r, plain and underscored).
             # Not built and not sampled until the user approves S3-A.
             dev3t=6_005_567)
_CONFIRM3 = 3_975_856
LOG3 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "s3", "confirm3_openings.jsonl")


class SealedPool(RuntimeError):
    pass


def seed(name):
    if name in ("confirm3", "confirm2", "final"):
        raise SealedPool(f"{name} is sealed")
    return SEEDS[name]


def open_confirm3(stage):
    token = os.environ.get("RNCM_OPEN_CONFIRM3", "")
    if not token.startswith(f"{stage}:") or len(token) <= len(stage) + 8:
        raise SealedPool(f"confirm3 sealed; set RNCM_OPEN_CONFIRM3='{stage}:<decision-record commit>' to open it")
    os.makedirs(os.path.dirname(LOG3), exist_ok=True)
    with open(LOG3, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(stage=stage, token=token, time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    return _CONFIRM3
