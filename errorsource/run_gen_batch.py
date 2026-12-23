"""Sequential generation batch: seed 0, then seeds 1 and 2 only if seed 0 passes technical validation (and each later seed must pass to continue).
Per run: 12-minute hard limit (process tree killed). Whole batch: 45-minute hard limit; a run is not started if it could not finish within it.
Technical validation (fixed before the first run): see validate(). Physical flags are findings, not validation.

    python run_gen_batch.py     -> results_gen_fall/seed<k>/ (gen.pt, generated.npy, x0hat_step*.npy, gen.json, frames.png, x0hat.png, run.log), batch.json
"""
import hashlib, json, os, subprocess, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); V = r"I:\tiyavideoproj\vidgeneration"
PY = os.path.join(HERE, "venv", "Scripts", "python.exe")
DIT = V + r"\bottleneck\pilot\weights\wan2.1_t2v_1.3B_bf16.safetensors"; VAE = V + r"\bottleneck\pilot\decoder\wan_2.1_vae.safetensors"
OUT = os.path.join(HERE, "results_gen_fall"); SEEDS = (0, 1, 2); RUN_LIMIT, BATCH_LIMIT = 12 * 60, 45 * 60
VAE_SHA = "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"
EXPECT = dict(size=[832, 480], frames=17, steps=50, shift=8.0, guide=6.0, solver="official FlowUniPCMultistepScheduler")
SAVE_STEPS = (0, 10, 20, 30, 35, 40, 43, 45, 47, 48, 49)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def validate(d, seed, code, seconds, text_sha0):
    c = {}
    c["exit_ok_within_limit"] = code == 0 and seconds <= RUN_LIMIT
    try:
        R = json.load(open(os.path.join(d, "gen.json"))); G = torch.load(os.path.join(d, "gen.pt")); gen = np.load(os.path.join(d, "generated.npy"), mmap_mode="r")
    except Exception as e:
        c["outputs_readable"] = False; return c, str(e)
    S = R["settings"]
    c["settings_unchanged"] = all(S[k] == v for k, v in EXPECT.items()) and R["seed"] == seed and S["precision"].startswith("float32")
    c["vae_hash"] = S["vae_sha256"] == VAE_SHA                       # transformer hash is enforced inside gen_fall.py (it exits otherwise)
    c["text_unchanged"] = {k: sha(os.path.join(HERE, "text", k)) for k in ("fall_prompt.pt", "negative_fp32.pt")} == text_sha0
    c["final_latent_finite"] = bool(R["latent"]["finite"] and torch.isfinite(G["final"]).all())
    c["all_estimates_saved"] = all(k in G["x0hat"] for k in SAVE_STEPS)
    c["video_shape"] = tuple(gen.shape) == (17, 480, 832, 3)
    c["memory_under_cap"] = max(R["peak_gib"].values()) < 20
    return c, None


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    text_sha0 = {k: sha(os.path.join(HERE, "text", k)) for k in ("fall_prompt.pt", "negative_fp32.pt")}
    B = dict(text_sha256=text_sha0, run_limit_s=RUN_LIMIT, batch_limit_s=BATCH_LIMIT, runs=[])
    for seed in SEEDS:
        left = BATCH_LIMIT - (time.time() - t0)
        if left < 60: B["stopped"] = f"batch time left {left:.0f} s before seed {seed}"; break
        d = os.path.join(OUT, f"seed{seed}"); os.makedirs(d, exist_ok=True); ts = time.time()
        cmd = [PY, "-W", "ignore", "gen_fall.py", "--dit", DIT, "--vae", VAE, "--videos", V + r"\data\videos", "--seed", str(seed), "--out", d]
        with open(os.path.join(d, "run.log"), "w") as log:
            p = subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
            try: code = p.wait(timeout=min(RUN_LIMIT, left))
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True); code = "timeout"
        secs = time.time() - ts; checks, err = validate(d, seed, code, secs, text_sha0)
        ok = all(checks.values()) and err is None
        B["runs"].append(dict(seed=seed, exit=code, seconds=round(secs, 1), checks=checks, error=err, passed=ok))
        json.dump(B, open(os.path.join(OUT, "batch.json"), "w"), indent=1)
        print(f"seed {seed}: exit {code}, {secs:.0f} s, technical validation {'PASSED' if ok else 'FAILED'} {checks}", flush=True)
        if not ok: B["stopped"] = f"technical validation failed for seed {seed}; no further runs"; break
    B["total_s"] = round(time.time() - t0, 1); json.dump(B, open(os.path.join(OUT, "batch.json"), "w"), indent=1)
    print(f"batch finished in {B['total_s']:.0f} s; {B.get('stopped', 'all seeds run')}", flush=True)


if __name__ == "__main__":
    main()
