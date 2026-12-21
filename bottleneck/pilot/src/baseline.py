"""Gate: are the normal 12-step videos reasonable? Compared with 40 steps and with no prompt match. -> latents/base_*.npy, baseline.json"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wan import *
os.chdir(HERE); os.makedirs("latents", exist_ok=True); R = {}; t0 = time.perf_counter(); w = Wan(); R["load_s"] = time.perf_counter() - t0; neg = pt("text_neg/umT5_wan_negative_emb.pt"); mx.reset_peak_memory()
def run(n, seed):
    s = sigmas(n); z = noise(seed); T = []
    for i in range(n): t = time.perf_counter(); z = z + float(s[i + 1] - s[i]) * w.call(z, s[i])[0]; mx.eval(z); T.append(time.perf_counter() - t)
    return z, T
for name, p, seed in (("cat", 5, 1), ("cottage", 2, 2)):
    w.prompt(pt(f"text_rcm/{p}.pt"), neg)
    for n in (12, 40):
        z, T = run(n, seed); np.save(f"latents/base_{name}_{n}.npy", np.array(z)); R[f"{name}_{n}"] = dict(step_s=T, std=float(z.std())); print(name, n, "median step", round(float(np.median(T)), 2), "total", round(sum(T)), "std", round(float(z.std()), 3), "peak GB", round(mx.get_peak_memory() / 1e9, 2), flush=True)
    R[f"{name}_12_vs_40"] = rel(mx.array(np.load(f"latents/base_{name}_12.npy")), z)
R["peak_gb_model"] = mx.get_peak_memory() / 1e9; w.drop(); del w; mx.clear_cache()
for dt, nm in ((mx.float32, "32"), (mx.bfloat16, "16")):
    d = Decoder(dt); mx.reset_peak_memory()
    for name in ("cat", "cottage"):
        for n in ((12, 40) if nm == "32" else (12,)): t = time.perf_counter(); v = d(mx.array(np.load(f"latents/base_{name}_{n}.npy"))); R[f"decode_{nm}_{name}_{n}"] = time.perf_counter() - t; np.save(f"latents/video{nm}_{name}_{n}.npy", v.astype(np.float16 if nm == "16" else np.float32)); print("decode", nm, name, n, round(R[f"decode_{nm}_{name}_{n}"], 1), v.shape, v.min(), v.max(), flush=True)
    R[f"peak_gb_decoder_{nm}"] = mx.get_peak_memory() / 1e9; del d; mx.clear_cache()
for name in ("cat", "cottage"): a, b = (np.load(f"latents/video{k}_{name}_12.npy").astype(np.float64) for k in ("32", "16")); R[f"decoder_16_vs_32_{name}"] = float(np.linalg.norm(a - b) / np.linalg.norm(a))
json.dump(R, open("baseline.json", "w"), indent=1); print({k: v for k, v in R.items() if not isinstance(v, dict)})
from PIL import Image
for name in ("cat", "cottage"): Image.fromarray(np.concatenate([np.concatenate([((np.load(f"latents/video32_{name}_{n}.npy")[f] + 1) * 127.5).clip(0, 255).astype(np.uint8)[::2, ::2] for f in (0, 8, 16)], 1) for n in (12, 40)], 0)).save(f"latents/sheet_{name}.png")
