"""Dry run of p2_analyze_s2 on stand-in files: every categorical / LAT40 arm at both seeds -> SMOKE_C0's outputs;
DP -> G-LAT (frozen) items. Output to scratchpad, never to results/."""
import os, sys
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    os.environ.pop("CUDA_VISIBLE_DEVICES")
sys.path.insert(0, r"I:/tiyavideoproj/vidgeneration/rncm/study3/ppl2")
import p2_analyze as A
import p2_analyze_s2 as S
SM = ("C0", "CA", "CB", "CAB", "LAT40")
orig_edir, orig_std = A.EDIR, A.std_paths
def edir(a):
    base = a.rsplit("_s", 1)[0]
    return orig_edir("SMOKE_C0") if base in SM else orig_edir(a)
def std_paths(arm, seed):
    base = arm.split("_")[0]
    if base in SM:
        rest = arm[len(base):]
        if rest == "":
            d = os.path.join(A.EVAL3, "P2_SMOKE_C0__dev3t")
            return os.path.join(d, "fwd2.npz"), os.path.join(d, "fwd2.pt")
        tag = rest[1:]
        sub = {"ORACLE": "ORACLE", "SHUF": "SHUF", "slot": "std_slot", "T07": "std_T0.70"}[tag]
        d = os.path.join(orig_edir("SMOKE_C0"), sub)
        return os.path.join(d, "fwd2.npz"), os.path.join(d, "fwd2.pt")
    if arm == "DP":
        return orig_std("GLAT", seed)
    return orig_std(arm, seed)
A.EDIR, A.std_paths = edir, std_paths
S.E3NAME = lambda a, s: "P2_SMOKE_C0__dev3t" if a in SM else ("GLAT_s%d__dev3t" % s if a == "DP" else f"P2_{a}_s{s}__dev3t")
S.OUT = r"C:/Users/Manish/AppData/Local/Temp/claude/s/691380343623/scratchpad/dry_s2.json"
S.DRY_RUN = "stand-in files (SMOKE_C0 for C*/LAT40; G-LAT for DP)"
S.main()
