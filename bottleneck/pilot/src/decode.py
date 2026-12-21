"""Decode every final latent of a clip and compare the video with the normal one. -> video_<clip>.json, latents/<clip>/u8/*.npy for viewing"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wan import *
os.chdir(HERE); CLIP = sys.argv[1]; D = f"latents/{CLIP}"; cases = json.load(open(f"runs_{CLIP}.json"))["cases"]; os.makedirs(f"{D}/u8", exist_ok=True); dec = Decoder(); mx.reset_peak_memory(); T = []; R = {}
g = np.exp(-(np.arange(-5, 6) ** 2) / (2 * 1.5 ** 2)); g = mx.array((g / g.sum()).astype(np.float32))
def blur(x): return mx.conv2d(mx.conv2d(x, g.reshape(1, 11, 1, 1)), g.reshape(1, 1, 11, 1))
def ssim(a, b):
    a, b = ((mx.array(x @ np.array([.299, .587, .114], np.float32))[..., None] + 1) / 2 for x in (a, b)); ma, mb = blur(a), blur(b); va, vb, c = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb; return float((((2 * ma * mb + 1e-4) * (2 * c + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))).mean())
def sharp(v): y = v @ np.array([.299, .587, .114], np.float32); return float((4 * y[:, 1:-1, 1:-1] - y[:, :-2, 1:-1] - y[:, 2:, 1:-1] - y[:, 1:-1, :-2] - y[:, 1:-1, 2:]).std())
n = None
for k in ["normal"] + [k for k in cases if k != "normal"]:
    t = time.perf_counter(); v = dec(mx.array(np.load(f"{D}/{k}.npy"))); T.append(time.perf_counter() - t); n = v if n is None else n; e = v - n; mse = float((e.astype(np.float64) ** 2).mean()) / 4
    R[k] = dict(rel=float(np.linalg.norm(e) / np.linalg.norm(n)), rmse=mse ** .5, psnr=(-10 * np.log10(mse) if mse else None), ssim=ssim(v, n), motion=float(np.linalg.norm(np.diff(e, axis=0)) / np.linalg.norm(np.diff(n, axis=0))), sharpness=sharp(v) / sharp(n), movement=float(np.abs(np.diff(v, axis=0)).mean() / np.abs(np.diff(n, axis=0)).mean())); np.save(f"{D}/u8/{k}.npy", ((v + 1) * 127.5).clip(0, 255).round().astype(np.uint8)); json.dump(dict(cases=R, decode_s=T, peak_gb=mx.get_peak_memory() / 1e9), open(f"video_{CLIP}.json", "w")); print(k, {a: (None if b is None else round(b, 4)) for a, b in R[k].items()}, flush=True)
print("DONE", len(T), "videos, median", round(float(np.median(T)), 1), "s")
