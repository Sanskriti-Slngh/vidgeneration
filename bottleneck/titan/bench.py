"""Where does the time go in Wan 2.1 1.3B as the video gets longer? One guidance branch, single forward passes, no video generated.
python bench.py [--weights wan2.1_t2v_1.3B_bf16.safetensors] [--minutes 25] [--out results]     (--smoke: tiny sizes, any device, to test the program)
Results are saved after every step; running it again continues where it stopped, within the same total time."""
import time; START = time.perf_counter()
import argparse, json, os, statistics as st, subprocess, torch
import wan_dit as M; from vae import build_decoder, decode_timed
A = argparse.ArgumentParser(); A.add_argument("--weights"); A.add_argument("--minutes", type=float, default=25); A.add_argument("--out", default="results"); A.add_argument("--smoke", action="store_true"); A.add_argument("--device", default="cuda"); A = A.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); D = A.device; CUDA = D == "cuda"; DT = torch.float16; os.makedirs(A.out, exist_ok=True); F = os.path.join(A.out, "smoke.json" if A.smoke else "raw.json")
# name, video frames, latent grid after patching (frames, height, width); tokens = product
SIZES = [("480p, 9 frames", 9, (3, 30, 52)), ("480p, 17 frames", 17, (5, 30, 52)), ("480p, 33 frames", 33, (9, 30, 52)), ("448p, 61 frames (VSA)", 61, (16, 28, 52)), ("480p, 81 frames", 81, (21, 30, 52)), ("720p, 49 frames", 49, (13, 45, 80)), ("720p, 81 frames (DSA, Google)", 81, (21, 45, 80))]
FULL, LAST, POS64 = [1, 4], 6, 4; DEC = {"480p": (60, 104), "720p": (90, 160)}
if A.smoke: SIZES = [("tiny a", 5, (2, 6, 8)), ("tiny b", 9, (3, 8, 12)), ("tiny c", 13, (4, 12, 16))]; FULL, LAST, POS64 = [0], 1, 1; DEC = {"480p": (4, 4), "720p": (4, 6)}
R = json.load(open(F)) if os.path.exists(F) else dict(used_s=0, weights=A.weights or "random", block={}, full={}, decoder={}, numeric={}, state=[], skipped=[]); BEFORE = R["used_s"]; used = lambda: BEFORE + time.perf_counter() - START; BUDGET = A.minutes * 60; R["skipped"] = []
if R["weights"] != (A.weights or "random"): raise SystemExit(f"{F} was made with other weights ({R['weights']}); choose another --out")
R["env"] = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if CUDA else D, smoke=A.smoke)
class OutOfTime(Exception): pass
def need(s):
    if used() + s > BUDGET: raise OutOfTime
def gpu():
    if CUDA:
        try: R["state"].append([round(used()), subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used,clocks_throttle_reasons.active", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.strip().split("\n")[0]])
        except Exception: pass
def store(): R["used_s"] = used(); json.dump(R, open(F + ".tmp", "w"), indent=1); os.replace(F + ".tmp", F)
def peak(): return torch.cuda.max_memory_allocated() / 2 ** 30 if CUDA else 0.0
def fresh():
    if CUDA: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
OOM = torch.cuda.OutOfMemoryError


def step(name, f):
    """run one step; running out of memory or time is recorded, not fatal"""
    why = None
    try: f()
    except OOM: why = "out of memory"
    except OutOfTime: why = "out of time"
    if why: R["skipped"].append([name, why]); print(f"  {why}: {name}", flush=True); fresh()  # outside the except block, so the failed tensors are really freed
    gpu(); store()


def block(model, i, key=None, wide=False):
    """one transformer block: whole passes and passes with time marks, alternating"""
    name, frames, g = SIZES[i]; key = key or name; n = g[0] * g[1] * g[2]
    if key in R["block"]: return
    old = [(v["tokens"], v["total_ms"]) for v in R["block"].values()]; guess = max([t / 1e3 * (n / k) ** 2 for k, t in old if k <= n] or [1.0]) if old else 5.0; need(4 * guess); fresh(); base = torch.cuda.memory_allocated() / 2 ** 30 if CUDA else 0
    b = model.blocks[0]; x = torch.randn(1, n, M.DIM, device=D); e = torch.randn(1, 6, M.DIM, device=D) * .1; c = torch.randn(1, 512, M.DIM, device=D, dtype=DT); T = M.rope_table(g, D, torch.complex128 if wide else torch.complex64); tl, off = M.Timeline(CUDA), M.Timeline(CUDA, on=False)
    def once(t): t.start(); b(x, e, c, T, t); return t.stop()
    once(tl); warm = once(tl)[0]; reps = max(3, min(8, int(7500 / warm))); plain, marked, parts = [], [], []
    for _ in range(reps): need(2 * warm / 1e3); plain.append(once(off)[0]); m, p = once(tl); marked.append(m); parts.append(p)
    P = {k: st.median(p[k] for p in parts) for k in M.PARTS}; R["block"][key] = dict(tokens=n, frames=frames, grid=g, total_ms=st.median(plain), plain_ms=plain, marked_ms=marked, parts_ms=P, parts_all=parts, model_gb=base, peak_gb=peak())
    print(f"{used():5.0f}s  {key:42s} {n:6d} tokens  block {st.median(plain):8.1f} ms  attention kernel {P[M.KERNEL] / sum(P.values()):.0%}  feed-forward {P[M.FEED] / sum(P.values()):.0%}  peak {peak():.1f} GiB", flush=True)


def full(model, i, reps, warm=True):
    """the whole transformer: all 30 blocks, embeddings and output layer"""
    name, frames, g = SIZES[i]
    if name in R["full"]: return
    if name not in R["block"]: raise OutOfTime
    guess = R["block"][name]["total_ms"] * len(model.blocks) / 1e3; need((reps + warm) * guess * 1.1); fresh(); z = torch.randn(16, g[0], g[1] * 2, g[2] * 2, device=D); t = torch.tensor([900.0], device=D); T = M.rope_table(g, D); off = M.Timeline(CUDA, on=False); out = []
    for j in range(reps + warm): off.start(); y = model(z, t, TEXT, T); out.append(off.stop()[0])
    R["full"][name] = dict(tokens=g[0] * g[1] * g[2], ms=out[warm:], finite=bool(y.isfinite().all()), peak_gb=peak()); print(f"{used():5.0f}s  whole transformer, {name}: {st.median(out[warm:]) / 1e3:.2f} s, peak {peak():.1f} GiB", flush=True)


def numeric(model):
    """how far is FP16 from 32 bits after one whole forward pass?"""
    if R["numeric"]: return
    i = FULL[0]; g = SIZES[i][2]
    if SIZES[i][0] not in R["block"]: raise OutOfTime
    need(R["block"][SIZES[i][0]]["total_ms"] * 30 / 1e3 * 5 + 20); torch.manual_seed(1); z = torch.randn(16, g[0], g[1] * 2, g[2] * 2, device=D); t = torch.tensor([900.0], device=D); T = M.rope_table(g, D); a = model(z, t, TEXT, T)
    big = M.build(D, torch.float32, len(model.blocks), A.weights); [setattr(x, "backend", BACK) for b in big.blocks for x in (b.self_attn, b.cross_attn)]
    if not A.weights: big.load_state_dict({k: v.float() for k, v in model.state_dict().items()})
    r = big(z, t, TEXT, T); R["numeric"] = dict(fp16_error=float((a - r).norm() / r.norm()), finite=bool(a.isfinite().all()), weights="real" if A.weights else "random"); print(f"{used():5.0f}s  FP16 against 32 bits: {R['numeric']['fp16_error']:.2%}, finite: {R['numeric']['finite']}", flush=True)


def decoder(size, dt):
    """time per latent frame. The first makes 1 video frame, the second has no history yet, from the third on it is steady"""
    key = f"{size} {'FP32' if dt == torch.float32 else 'FP16'}"
    if key in R["decoder"]: return
    need(20); fresh(); v = build_decoder(D, dt); z = torch.randn(1, 16, 5, *DEC[size], device=D, dtype=dt); decode_timed(v, z[:, :, :3], CUDA); need(20); ms = [decode_timed(v, z, CUDA)[1] for _ in range(2)]; R["decoder"][key] = dict(latent=DEC[size], ms=ms, peak_gb=peak()); print(f"{used():5.0f}s  decoder {key}: {ms[-1][-1]:.0f} ms per 4 video frames, peak {peak():.1f} GiB", flush=True)


with torch.inference_mode():
    gpu(); model = M.build(D, DT, 2 if A.smoke else M.LAYERS, A.weights); BACK = "efficient" if CUDA else "math"; [setattr(x, "backend", BACK) for b in model.blocks for x in (b.self_attn, b.cross_attn)]
    TEXT = torch.load(f"{HERE}/text/cat.pt").to(D).float() if A.weights else torch.randn(125, 4096, device=D); R["load_s"] = time.perf_counter() - START
    for i in range(len(SIZES)): step(SIZES[i][0], lambda: block(model, i))
    for i in FULL: step("whole transformer " + SIZES[i][0], lambda: full(model, i, 2))
    step("64-bit positions", lambda: block(model, POS64, SIZES[POS64][0] + ", 64-bit positions", True))
    step("FP16 check", lambda: numeric(model)); fresh()
    step("drift", lambda: block(model, FULL[-1], SIZES[FULL[-1]][0] + ", repeated"))
    hold = model; model = None; hold.to("cpu"); fresh()
    for s in DEC:
        for dt in (torch.float32, torch.float16)[:2 if CUDA else 1]: step(f"decoder {s} {dt}", lambda: decoder(s, dt))
    fresh(); hold.to(D); model = hold; step("whole transformer " + SIZES[LAST][0], lambda: full(model, LAST, 1, warm=False))
R["finished"] = not R["skipped"]; store(); print(f"done in {used() / 60:.1f} min -> {F}. Skipped: {R['skipped'] or 'nothing'}")
