"""Compute-matched baselines (PROTOCOL_HRC.md §5): G-FLAT or G-HIER retrained with study3/train_gen3.py UNCHANGED, with the
schedule lengthened to HRC's measured training FLOPs (results/hrc/cost_cpu.json: videos = 240,000 x ratio; the cosine
schedule spans the whole length; same seed, stream, recipe). The original 240k checkpoints stay the matched-DATA
baselines and are never modified. Ledger: HRC's (this module re-points it before train_gen3 opens its Job); GPU jobs
refuse without runs/hrc/PHASE_B_APPROVED. Run only if Phase B approves it (PROTOCOL_HRC.md §5: conditional).
usage: venv python rncm/hrc/hrc_baseline_cm.py --arm flat|hier --seed 40 [--max_wall_h 2.0]"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("flat", "hier"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max_wall_h", type=float, default=0.0)
    a = ap.parse_args()
    H.require_gpu_approval(f"compute-matched baseline {a.arm} s{a.seed}")
    cost = json.load(open(os.path.join(H.RES, "cost_cpu.json")))
    videos = int(cost["compute_matched_baseline_videos"])
    name = f"{'GFLAT' if a.arm == 'flat' else 'GHIER'}CM_s{a.seed}"
    import train_gen3 as TG                       # s3common already imported by hrc_common: the ledger stays HRC's
    assert TG.ledger.PATH == H.LEDGER and TG.ledger.CAP_H == H.CAP_H
    sys.argv = [sys.argv[0], "--arm", a.arm, "--tok", "A_ovr", "--name", name, "--seed", str(a.seed), "--videos", str(videos),
                "--out", os.path.join(H.RUNS, f"gen_{name}"), "--max_wall_h", str(a.max_wall_h)]
    TG.main()


if __name__ == "__main__":
    main()
