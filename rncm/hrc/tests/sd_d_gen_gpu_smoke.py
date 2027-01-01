"""Approach D generation + scoring smoke on the REAL GPU path with the REAL detector (user, 2027-01-01: "verify the
actual GPU generation and scoring path using a small real GPU smoke test with the real detector, not stub detections").

GPU part: hrc_sd_d_eval.stage_gpu itself (its require_d_approval, its ledger Job and mid-job cap, HE.decode_detect),
called on the four trained D1 arms of seed 40 (runs/hrc/sd_d/gen_<ARM>_s40) with a handful of primary contexts
(1280..1283), items rmce + gen, into a SEPARATE root (runs/hrc/sd_d_gensmoke); the real evaluation root is not touched.
CPU part: the real script's score and analyze stages on that root (subprocesses; CUDA never initialized there).
Checks: detections are real (not the CPU stub's constant 32.0), finite, right shapes; frames non-constant; xdec used the
common SDd decoder on the same plans; COV shape; scored LEGAL / VREF finite in [0, 1]; analysis runs.
Tiny n: the numbers are a path check, not a result. -> results/hrc/sd_d/gen_gpu_smoke.json
usage (main checkout, after D1 training): venv python rncm/hrc/tests/sd_d_gen_gpu_smoke.py"""
import argparse, json, os, subprocess, sys, time
HRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HRC)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import hrc_sd_d as DD, hrc_sd_d_eval as E  # noqa: E402

SEED = 40
ROOT = os.path.join(H.RUNS, "sd_d_gensmoke")
RES = os.path.join(DD.RES, "gen_gpu_smoke")
EST_H = 0.05


def main():
    assert os.path.normcase(os.path.abspath(ROOT)) != os.path.normcase(os.path.abspath(DD.ROOT))
    assert not E.CPU_STUB_DETECT
    for arm in DD.D1_ARMS:
        assert os.path.exists(os.path.join(DD.ROOT, f"gen_{DD.arm_name(arm, SEED)}", "gen.pt")), f"{arm}_s{SEED} not trained"
    a = argparse.Namespace(device="cuda", arms=",".join(DD.D1_ARMS), items="rmce,gen", seed=SEED, est_h=EST_H,
                           primary=range(1280, 1284), secondary=range(256, 260), cov_ids=range(1280, 1282),
                           struct_ids=range(256, 260), root=ROOT, models=DD.ROOT, common_models=H.RUNS,
                           graph_root=DD.SD1_ROOT, no_graph_check=False, bs=4, test_ledger_h=None)
    t0 = time.time()
    E.stage_gpu(a)                                   # refuses without the markers / over the D limit; ledger Job inside
    gpu_s = round(time.time() - t0, 1)
    out = dict(label="path check (tiny n), not a result", seed=SEED, contexts=list(a.primary), gpu_seconds=gpu_s, arms={})
    ok = True
    for arm in DD.D1_ARMS:
        d = os.path.join(ROOT, "eval", DD.arm_name(arm, SEED))
        g0 = torch.load(os.path.join(d, "gen_k0.pt"), weights_only=False)
        x = torch.load(os.path.join(d, "xdec.pt"), weights_only=False)
        cv = torch.load(os.path.join(d, "cov.pt"), weights_only=False)
        det = g0["det"].float()
        c = dict(det_shape=list(det.shape), det_finite=bool(torch.isfinite(det).all()),
                 det_not_stub=bool((det != 32.0).any()), det_distinct_values=int(det.unique().numel()),
                 frames_shape=list(g0["frames_u8"].shape), frames_std=round(float(g0["frames_u8"].float().std()), 2),
                 xdec_common=x["decoder"] == "common SDd", xdec_same_plans=bool(torch.equal(x["z"], g0["z"])),
                 cov_shape=list(cv["cov_det"].shape), items=sorted(os.listdir(d)))
        c["ok"] = c["det_finite"] and c["det_not_stub"] and c["det_distinct_values"] > 4 and c["frames_std"] > 1 and \
            c["xdec_common"] and c["xdec_same_plans"] and c["cov_shape"][:2] == [len(a.cov_ids), DD.K_COV]
        out["arms"][arm] = c; ok &= c["ok"]
    py, ev = sys.executable, os.path.join(HRC, "hrc_sd_d_eval.py")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    for name, argv in (("score", [py, ev, "score", "--seed", str(SEED), "--root", ROOT]),
                       ("analyze", [py, ev, "analyze", "--root", ROOT, "--models", DD.ROOT, "--res", RES,
                                    "--out_name", "smoke_analysis.json", "--allow_small"])):
        r = subprocess.run(argv, capture_output=True, text=True, env=env)
        out[f"{name}_returncode"] = r.returncode; ok &= r.returncode == 0
        if r.returncode:
            out[f"{name}_stderr_tail"] = r.stderr[-1500:]
    for arm in DD.D1_ARMS:
        d = os.path.join(ROOT, "eval", DD.arm_name(arm, SEED))
        sc = {}
        for item in ("gen_k0", "gen_k1", "gen_k2", "gen_k0_r2", "xdec"):
            p = os.path.join(d, f"{item}_pv.npz")
            if os.path.exists(p):
                v = np.load(p)
                legal, vref = 1 - v["ill"].astype(np.float64), v["vref"].astype(np.float64)
                sc[item] = dict(LEGAL=round(float(legal.mean()), 3), VREF=round(float(vref.mean()), 3),
                                finite=bool(np.isfinite(legal).all() and np.isfinite(vref).all()),
                                in_01=bool(((legal >= 0) & (legal <= 1) & (vref >= 0) & (vref <= 1)).all()))
        out["arms"][arm]["scored"] = sc
        out["arms"][arm]["cov_scored"] = os.path.exists(os.path.join(d, "cov_scored.npz"))
        ok &= len(sc) == 5 and all(s["finite"] and s["in_01"] for s in sc.values()) and out["arms"][arm]["cov_scored"]
    out["ok"] = bool(ok)
    out["ledger_total_after"] = round(H.C.ledger.total(), 4)
    out["d_limit_h"] = DD.D_LIMIT_H
    out["at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(DD.RES, exist_ok=True)
    json.dump(out, open(os.path.join(DD.RES, "gen_gpu_smoke.json"), "w", newline="\n"), indent=1)
    print(json.dumps(out, indent=1), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
