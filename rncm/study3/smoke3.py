"""S3-0 technical checks (GPU, Study 3 ledger), run by the scheduler before any S3-1 / S3-2 job:
  1. resume equivalence of train_tok3 and train_gen3 (all six arms): tests/test_resume3.py
  2. per arm: 100-step training smoke (3,200 videos, frozen A_ovr seed-0 tokenizer), eval3 gen --limit (std + p3: 8
     dev3ev contexts, nested 16 x 8 and coupled items, pathway, masked family) and eval3 score --limit (CPU); output
     shapes checked; step time measured (budget check: the measured times are compared with COMPUTE.md)
  3. readout calibration and gate G7 (readout_cal3.py): G7 must pass, else nothing event-based is computed (stop, report)
  4. analysis smoke on the smoke outputs (s3_analyze.py --smoke)
Writes runs/s3/smoke/SMOKES_PASSED (and results/s3/phase0/smoke3_<part>.json) only if every check passes.
Smoke outputs are technical, never results.
usage: venv python rncm/study3/smoke3.py resume|arms|readout|final  (scheduler: three GPU jobs in parallel, then final on CPU)"""
import json, os, subprocess, sys, time
import torch

S3 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, S3)
import s3common as C  # noqa: E402

PY = sys.executable
SM = os.path.join(C.RUNS3, "smoke")
PART = sys.argv[1] if len(sys.argv) > 1 else "all"
OUT = os.path.join(C.RES3, "phase0", f"smoke3_{PART}.json")          # one file per part (the parts run concurrently)
ARMS = ("hier", "mask", "flat", "lat", "noise", "naive")
os.makedirs(SM, exist_ok=True); os.makedirs(os.path.dirname(OUT), exist_ok=True)
R = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}


def save():
    json.dump(R, open(OUT + ".tmp", "w", encoding="utf-8"), indent=1, default=float); os.replace(OUT + ".tmp", OUT)


def run(name, args, cpu=False, ok_codes=(0,)):
    if R.get(name, {}).get("rc") in ok_codes:
        return R[name]["rc"]
    env = dict(os.environ)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    t = time.time()
    log = os.path.join(SM, name + ".log")
    # CPU steps run under the crash supervisor (native access violations on this VM); GPU steps run directly
    cmd = ([PY, os.path.join(C.RNCM, "tools", "supervise.py"), "500", log] if cpu else [PY, "-u"]) + args
    with open(log + (".out" if cpu else ""), "a", encoding="utf-8") as f:
        rc = subprocess.run(cmd, cwd=C.RNCM, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    R[name] = dict(rc=rc, sec=round(time.time() - t, 1)); save()
    print(name, R[name], flush=True)
    if rc not in ok_codes:
        print(f"SMOKE FAILED at {name} (exit {rc}); see {log}", flush=True)
        sys.exit(1)
    return rc


def check_eval(arm, d):
    import numpy as np
    need = ["fwd2.pt", "fwd2.npz", "nested.pt", "coupled.pt", "pathway.pt", "nested_tracked.npz", "coupled_tracked.npz"]
    need += ["level_ce.pt"] if arm in ("hier", "mask", "flat") else []
    need += ["cov_gen.pt", "cov_masked.pt", "cov_masked_reenc.pt"] if arm in ("hier", "mask") else []
    need += ["cov_masked_up.pt"] if arm == "mask" else []
    miss = [x for x in need if not os.path.exists(os.path.join(d, x))]
    assert not miss, (arm, miss)
    n = torch.load(os.path.join(d, "nested.pt"), weights_only=False)
    assert n["ev_cls"].shape == (8, 128) and n["det"].shape == (8, 128, 10, 2, 2), (arm, n["ev_cls"].shape)
    c = torch.load(os.path.join(d, "coupled.pt"), weights_only=False)
    assert c["ev_cls"].shape == (8, 64)
    tr = np.load(os.path.join(d, "nested_tracked.npz"))["tracked"]
    assert tr.shape == (8, 128, 11, 2, 2), tr.shape
    p = torch.load(os.path.join(d, "pathway.pt"), weights_only=False)
    assert np.isfinite(p["kl_swap"])
    if arm in ("hier", "mask"):                                       # rows sharing an S slot share S exactly
        cs = n["codes_S"].reshape(8, 16, 8, 20)
        assert (cs == cs[:, :, :1]).all(), arm
    return dict(kl_swap=p["kl_swap"], valid_rate_raw=float((n["ev_cls"] >= 0).mean()))


DONE = {part: os.path.join(SM, f"DONE_{part}") for part in ("resume", "arms", "readout")}


def main():
    part = PART
    t0 = time.time()
    if part in ("resume", "all"):
        run("resume3", [os.path.join(S3, "tests", "test_resume3.py")])
        open(DONE["resume"], "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    if part in ("arms", "all"):
        for arm in ARMS:
            g = os.path.join(SM, f"gen_{arm}")
            run(f"train_{arm}", [os.path.join(S3, "train_gen3.py"), "--arm", arm, "--tok", "A_ovr", "--name", f"smoke_{arm}",
                                 "--videos", "3200", "--out", g])
            rows = [json.loads(x) for x in open(os.path.join(g, "log.jsonl")) if '"eval"' not in x]
            st = [r for r in rows if r.get("step") in (1, 100)]
            R[f"train_{arm}"]["sec_per_step"] = (st[-1]["sec"] - st[0]["sec"]) / 99 if len(st) >= 2 else None
            save()
            run(f"evalgen_{arm}", [os.path.join(S3, "eval3.py"), "gen", "--name", f"smoke_{arm}", "--arm", arm, "--tok", "A_ovr",
                                   "--gen", os.path.join(g, "gen.pt"), "--limit", "64"])
            run(f"evalscore_{arm}", [os.path.join(S3, "eval3.py"), "score", "--name", f"smoke_{arm}", "--limit", "64"], cpu=True)
            R[f"check_{arm}"] = check_eval(arm, os.path.join(C.RUNS3, "eval", f"smoke_{arm}_smoke")); save()
        open(DONE["arms"], "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    if part in ("readout", "all"):
        run("readout_cal3", [os.path.join(S3, "readout_cal3.py")])          # exit 5 = G7 failed -> smoke fails
        open(DONE["readout"], "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    if part in ("final", "all"):
        assert all(os.path.exists(v) for v in DONE.values()), "smoke parts missing"
        run("analyze_smoke", [os.path.join(S3, "s3_analyze.py"), "--smoke"], cpu=True)
        R["passed"] = True
        save()
        open(os.path.join(SM, "SMOKES_PASSED"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        print("SMOKES PASSED", flush=True)
    R.setdefault("sec_parts", {})[part] = round(time.time() - t0, 1); save()


if __name__ == "__main__":
    main()
