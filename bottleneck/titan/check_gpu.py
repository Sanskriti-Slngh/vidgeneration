"""Is this machine ready? Takes under a minute. -> results/check.json. Exit code 0 only if nothing failed."""
import json, os, platform, subprocess, sys, time
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend as B
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f"{HERE}/results", exist_ok=True); R = dict(checks={}); C = R["checks"]
def say(name, state, text): C[name] = [state, text]; print(f"{state:4s}  {name}: {text}", flush=True)
def smi(q):
    try: return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.strip().split("\n")[0].split(", ")
    except Exception: return None
def end():
    json.dump(R, open(f"{HERE}/results/check.json", "w"), indent=1); bad = [k for k, v in C.items() if v[0] == "FAIL"]; print("\nREADY" if not bad else "\nNOT READY: " + ", ".join(bad)); sys.exit(bool(bad))
def speed(f, n=5):
    f(); f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n

R["python"], R["torch"], R["cuda"], R["os"] = platform.python_version(), torch.__version__, torch.version.cuda, platform.platform()
say("software", "PASS", f"Python {R['python']}, PyTorch {R['torch']}, CUDA {R['cuda']}, {R['os']}")
if not torch.cuda.is_available(): say("GPU visible", "FAIL", "PyTorch sees no GPU. Check nvidia-smi, the driver (525.60 or newer for this build) and that the cu126 build is installed"); end()
p = torch.cuda.get_device_properties(0); R["gpu"], R["capability"], R["vram_gb"] = p.name, [p.major, p.minor], p.total_memory / 2 ** 30; arch = f"sm_{p.major}{p.minor}"
say("GPU", "PASS" if (p.major, p.minor) == (7, 5) else "WARN", f"{p.name}, {arch}, {R['vram_gb']:.1f} GiB" + ("" if (p.major, p.minor) == (7, 5) else " (the plan assumes Turing, sm_75)"))
say("PyTorch built for it", "PASS" if arch in torch.cuda.get_arch_list() else "FAIL", " ".join(torch.cuda.get_arch_list()))
free = torch.cuda.mem_get_info()[0] / 2 ** 30; say("free memory", "PASS" if free > 20 else "WARN" if free > 14 else "FAIL", f"{free:.1f} GiB free; 20 wanted" + ("" if free > 20 else ". Close other programs; the 720p decoder may not fit"))
s = smi("driver_version,temperature.gpu,clocks.sm,clocks.max.sm,power.draw,power.limit,utilization.gpu"); R["smi"] = s
if s:
    say("driver and state", "PASS", f"driver {s[0]}, {s[1]} C, {s[2]} of {s[3]} MHz, {s[4]} of {s[5]} W")
    try: busy = float(s[6]); say("GPU idle", "PASS" if busy < 10 else "WARN", f"{busy:.0f}% in use before the test")
    except ValueError: pass
else: say("driver and state", "WARN", "nvidia-smi not found; clocks and temperature will not be recorded")

try: bf = torch.cuda.is_bf16_supported(including_emulation=False)
except TypeError: bf = torch.cuda.is_bf16_supported()
R["bf16_native"] = bf; say("FP16, not BF16", "PASS", f"native BF16: {bf}. The benchmark uses FP16 either way")
R["tflops"] = {}
for name, dt, n in (("fp16", torch.float16, 8192), ("fp32", torch.float32, 8192), ("fp64", torch.float64, 2048)): a = torch.randn(n, n, device="cuda", dtype=dt); R["tflops"][name] = 2 * n ** 3 / speed(lambda: a @ a, 3) / 1e12; del a
x = torch.empty(2 ** 28, device="cuda"); R["memory_gb_s"] = 2 * x.numel() * 4 / speed(lambda: x.clone()) / 1e9; del x; torch.cuda.empty_cache()
t = R["tflops"]; say("matrix speed", "PASS" if t["fp16"] > 1.3 * t["fp32"] else "WARN", f"FP16 {t['fp16']:.0f}, FP32 {t['fp32']:.1f}, FP64 {t['fp64']:.2f} trillion operations/s; memory {R['memory_gb_s']:.0f} GB/s")

q, k, v = (torch.randn(1, 12, 2048, 128, device="cuda", dtype=torch.float16) for _ in range(3)); ref = (torch.softmax(q.double() @ k.double().transpose(-1, -2) / 128 ** .5, -1) @ v.double())
for name, b in (("flash", B.FLASH_ATTENTION), ("efficient", B.EFFICIENT_ATTENTION), ("math", B.MATH)):
    try:
        import warnings; warnings.simplefilter("ignore")
        with sdpa_kernel(b): e = float((F.scaled_dot_product_attention(q, k, v).double() - ref).norm() / ref.norm())
        R[f"attention_{name}"] = e
    except RuntimeError: R[f"attention_{name}"] = None
say("FlashAttention-2 kernel", "PASS", "not available, as expected on Turing" if R["attention_flash"] is None else "available here; NOT used, so that results match the plan")
e = R["attention_efficient"]; say("memory-efficient attention, FP16", "FAIL" if e is None or not e < .01 else "PASS", "does not run" if e is None else f"runs; error against 64-bit arithmetic {e:.2%}")
if e is not None:
    att = {}
    for n in (8192, 16384, 32768):
        q, k, v = (torch.randn(1, 12, n, 128, device="cuda", dtype=torch.float16) for _ in range(3))
        with sdpa_kernel(B.EFFICIENT_ATTENTION): att[n] = speed(lambda: F.scaled_dot_product_attention(q, k, v), 2)
    R["attention_s"] = att; R["attention_tflops"] = 4 * 32768 ** 2 * 1536 / att[32768] / 1e12; big = att[32768] * (75600 / 32768) ** 2; mem = torch.cuda.max_memory_allocated() / 2 ** 30
    say("attention speed", "PASS", f"{R['attention_tflops']:.0f} trillion operations/s; {att[32768] * 1e3:.0f} ms at 32,768 tokens, so about {big:.2f} s per block at 75,600")
    del q, k, v; torch.cuda.empty_cache(); lin = 8.3e7 * 75600 / (R["tflops"]["fp16"] * 6e11) + .05; one = big + lin; share = [(n / 75600) ** 2 * big + n / 75600 * lin for n in (4680, 7800, 14040, 23296, 32760, 46800, 75600)]
    est = sum(max(8 * s, min(18 * s, 15)) for s in share) + 30 * share[4] + 30 * (6 * share[1] + 3 * share[4]) + 180; full = 30 * one; R["estimate_s"] = [est, full]
    say("expected benchmark time", "PASS" if est < 1500 else "WARN", f"about {est / 60:.0f} min, plus {full / 60:.1f} min for one full 720p pass if time allows. bench.py stops itself at 25 min")
end()
