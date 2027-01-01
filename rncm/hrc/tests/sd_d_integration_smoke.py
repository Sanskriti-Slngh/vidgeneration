"""Approach D integration smoke (CPU, tiny): the real runner (run + build_phases + launch_subprocess, real ledger total,
read-only) launches the real training / eval / score / analyze scripts for MEAS, RANDB, DENSE, EMPTY at seeds 40 and 41
from the real SDd checkpoints and the real graphs. Only the job arguments are rewritten: cuda -> cpu, 2 training steps,
a handful of contexts. CUDA is hidden from every child; no marker is read or written."""
import json, os, shutil, sys, tempfile
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["RNCM_THREADS"] = "2"
HRC = sys.argv[1]
sys.path.insert(0, HRC)
import hrc_common as H  # noqa: E402
import torch  # noqa: E402
import hrc_sd_d as DD, hrc_sd_d_run as RN  # noqa: E402

tmp = tempfile.mkdtemp(prefix="d_smoke_")
root, res, logs = (os.path.join(tmp, x) for x in ("root", "res", "logs"))
original, launched = [], []
TRAIN_TINY = ["--steps", "2", "--val_steps", "2", "--val_n", "8", "--batch", "4"]
EVAL_TINY = ["--allow_small", "--primary", "1280:1282", "--secondary", "256:258", "--cov_ids", "1280:1281",
             "--struct_ids", "256:257", "--bs", "2"]


def launch(jobs):
    out = []
    for name, argv in jobs:
        original.append((name, list(argv)))
        script, rest = os.path.basename(argv[1]), list(argv[2:])
        if "--device" in rest:
            assert rest[rest.index("--device") + 1] == "cuda", (name, rest)      # the runner launches GPU jobs on cuda
            rest[rest.index("--device") + 1] = "cpu"
        if script == "hrc_sd_d_train.py":
            assert "--init" not in rest and "--graph" not in rest, rest          # real SDd init, real graph_for
            rest += TRAIN_TINY
        elif rest[0] == "gpu":
            rest += EVAL_TINY
        elif rest[0] == "analyze":
            rest += ["--allow_small"]
        out.append((name, [argv[0], argv[1]] + rest))
    launched.extend(n for n, _ in out)
    return RN.launch_subprocess(out, logs)


LIVE = r"I:\tiyavideoproj\vidgeneration\rncm\results\hrc\gpu_ledger.json"          # the live ledger (main checkout)
total = lambda: H.C.ledger._union_h(json.load(open(LIVE))["jobs"])                  # same union as ledger.total()
if len(sys.argv) > 2:                                          # --check_only: re-check a kept run directory
    tmp = sys.argv[2]; root, res, logs = (os.path.join(tmp, x) for x in ("root", "res", "logs"))
    r = json.load(open(os.path.join(root, "runner_status.json")))
else:
    print("live ledger total (read only):", total(), "D limit", DD.D_LIMIT_H, flush=True)
    r = RN.run(RN.build_phases(root, root, res, d3_mark=os.path.join(tmp, "no_SD_D3_APPROVED")), launch, total,
               os.path.join(root, "runner_status.json"))
launched = [n for h in r["history"] if "jobs" in h for n in h["jobs"]]                # launch order, from the runner

arms = [f"{a}_s{s}" for s in DD.SEEDS for a in DD.D1_ARMS]
want = arms + ["eval_s40_MEAS-RANDB-DENSE-EMPTY_rmce", "eval_s41_MEAS-RANDB-DENSE-EMPTY_rmce", "analyze_d1_rmce.json",
               "eval_s40_MEAS-RANDB-DENSE-EMPTY_gen", "eval_s41_MEAS-RANDB-DENSE-EMPTY_gen",
               "score_s40", "score_s41", "analyze_d1.json"]
checks = {}
checks["launch_order_exact"] = launched == want
checks["status"] = r["status"] in ("complete_no_d3", "d1_complete_d3_awaiting_approval")
checks["no_ADAPT_launched"] = not any("ADAPT" in n for n in launched)
checks["all_returncodes_0"] = all(c == 0 for h in r["history"] for c in (h.get("returncodes") or {}).values())
checks["returncodes"] = {n: c for h in r["history"] for n, c in (h.get("returncodes") or {}).items()}
checks["train_pairs_parallel"] = [h["jobs"] for h in r["history"] if h["phase"].startswith("train") and "jobs" in h] == \
    [["MEAS_s40", "RANDB_s40"], ["DENSE_s40", "EMPTY_s40"], ["MEAS_s41", "RANDB_s41"], ["DENSE_s41", "EMPTY_s41"]]
checks["budget_checked_each_gpu_phase"] = [h["phase"] for h in r["history"] if "budget" in h] == \
    ["train_a_s40", "train_b_s40", "train_a_s41", "train_b_s41", "eval_D1_rmce", "eval_D1_gen"]
per_arm = {}
for s in DD.SEEDS:
    for a in DD.D1_ARMS:
        d = os.path.join(root, f"gen_{a}_s{s}")
        c = json.load(open(os.path.join(d, "config.json")))
        done = os.path.exists(os.path.join(d, "DONE.json"))
        per_arm[f"{a}_s{s}"] = ok = dict(
            done=done, graph_ok=c["graph_hash"] == DD.graph_hash(DD.graph_for(a, s)),
            edges=c["graph_edges"], init_ok=os.path.normcase(os.path.abspath(c["init"])) == os.path.normcase(os.path.abspath(DD.SDD_GEN(s))),
            stream_ok=c["data_stream"] == DD.STREAM(s), plan_rows=c["plan_rows_per_batch"], frozen=c["frozen_params"],
            rmce_files=sorted(f for f in os.listdir(os.path.join(root, "eval", f"{a}_s{s}")) if f.startswith("rmce")))
checks["arms_ok"] = all(v["done"] and v["graph_ok"] and v["init_ok"] and v["stream_ok"] for v in per_arm.values())
checks["edges"] = {k: v["edges"] for k, v in per_arm.items()}
checks["d1_rmce_json"] = os.path.exists(os.path.join(res, "d1_rmce.json"))
checks["d1_json"] = os.path.exists(os.path.join(res, "d1.json"))
if checks["d1_rmce_json"]:
    c = json.load(open(os.path.join(res, "d1_rmce.json")))["per_seed"]
    checks["rmce_contrast_both_seeds"] = all("dRM_RANDB_minus_MEAS" in c[str(s)]["contrasts"] for s in DD.SEEDS)
checks["parent_cuda_initialized"] = torch.cuda.is_initialized()
ok = checks["launch_order_exact"] and checks["status"] and checks["no_ADAPT_launched"] and checks["all_returncodes_0"] \
    and checks["train_pairs_parallel"] and checks["budget_checked_each_gpu_phase"] and checks["arms_ok"] \
    and checks["d1_rmce_json"] and checks["d1_json"] and checks.get("rmce_contrast_both_seeds") and not checks["parent_cuda_initialized"]
print(json.dumps(dict(ok=bool(ok), checks=checks, per_arm=per_arm), indent=1), flush=True)
if ok:
    shutil.rmtree(tmp, ignore_errors=True)
else:
    print("kept for inspection:", tmp, flush=True)
sys.exit(0 if ok else 1)
