"""Resume reproducibility check (user requirement before long study-1 jobs, 2026-12-24).

For a short tokenizer run (arm C: single/pair scheduling, quantizer switch-on, dead-code restarts, nested dropout) and a
short generator run (masks + corruption), train once uninterrupted (U) and once interrupted by a hard exit after step
STOP with checkpoints every CK steps, then resumed from the last checkpoint (R). Per-step fingerprints: hash of the
batch (data), hash of every RNG state that drives the step (torch CPU/CUDA + simulator Generator), and for the generator
the mask hash. PASS = data / RNG / mask hashes identical at every step. Losses and final weights are reported (cuDNN /
atomics may make them differ in the last bits; that is floating-point nondeterminism, not a sampling difference).
Writes results/s1/resume_repro.json. usage: venv python rncm/tests/test_resume_repro.py
"""
import json, os, shutil, subprocess, sys
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
ROOT = os.path.join(HERE, "runs", "s1", "repro")
CK, STOP = 20, 30


def run(script, out, extra):
    cmd = [PY, "-u", os.path.join(HERE, script), "--out", out, "--ckpt_every", str(CK), "--fingerprint"] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout[-600:] + r.stderr[-1500:]


def fps(out):
    rows = {}
    for line in open(os.path.join(out, "fingerprint.jsonl")):
        d = json.loads(line); rows[d["step"]] = d   # resumed run: the re-executed steps overwrite the first attempt's
    return rows


def first_attempt(out):
    rows = {}
    for line in open(os.path.join(out, "fingerprint.jsonl")):
        d = json.loads(line)
        if d["step"] in rows:
            break
        rows[d["step"]] = d
    return rows


def compare(name, script, extra, weights):
    u, r = os.path.join(ROOT, name + "_U"), os.path.join(ROOT, name + "_R")
    for d in (u, r):
        shutil.rmtree(d, ignore_errors=True)
    cu, lu = run(script, u, extra)
    c1, l1 = run(script, r, extra + ["--stop_after", str(STOP)])
    c2, l2 = run(script, r, extra)
    res = dict(exit_codes=[cu, c1, c2])
    if cu != 0 or c1 != 3 or c2 != 0:
        res.update(passed=False, logs=[lu, l1, l2]); return res
    fu, fr, f1 = fps(u), fps(r), first_attempt(r)
    keys = [k for k in ("data", "rng", "mask") if k in fu[1]]
    steps = sorted(fu)
    mism = {k: [s for s in steps if fu[s][k] != fr[s][k]] for k in keys}
    # the steps executed twice in R (CK+1..STOP) must also match between R's two attempts
    redo = [s for s in range(CK * (STOP // CK) + 1, STOP + 1)]
    mism_redo = {k: [s for s in redo if f1[s][k] != fr[s][k]] for k in keys}
    dloss = max(abs(fu[s]["loss"] - fr[s]["loss"]) for s in steps)
    wu = torch.load(os.path.join(u, weights), map_location="cpu"); wr = torch.load(os.path.join(r, weights), map_location="cpu")
    dw = max(float((wu[k].float() - wr[k].float()).abs().max()) for k in wu if wu[k].is_floating_point())
    res.update(steps=len(steps), resumed_from=CK * (STOP // CK), interrupted_after=STOP, mismatched_steps=mism,
               mismatched_redo_steps=mism_redo, max_abs_loss_diff=dloss, max_abs_weight_diff=dw,
               passed=all(not v for v in mism.values()) and all(not v for v in mism_redo.values()))
    return res


def main():
    os.makedirs(ROOT, exist_ok=True)
    out = dict(tokenizer_C=compare("tok_C", "train_tok.py", ["--arm", "C", "--budget", "1400"], "tok.pt"),
               generator_B=compare("gen_B", "train_gen.py", ["--arm", "B", "--videos", "1920", "--tok",
                                   os.path.join(HERE, "runs", "e0", "tok_B_overfit8k", "tok.pt")], "gen.pt"))
    out["passed"] = all(v["passed"] for v in out.values() if isinstance(v, dict))
    os.makedirs(os.path.join(HERE, "results", "s1"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "s1", "resume_repro.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
