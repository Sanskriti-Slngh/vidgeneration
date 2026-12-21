import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wan import *
from mlx.utils import tree_map
import wanlib.decode_vae as DV
os.chdir(HERE); ref = {n: np.load(f"latents/video32_{n}_12.npy") for n in ("cat", "cottage")}
for dt, budget in ((mx.bfloat16, 128), (mx.float16, 128), (mx.float16, 32), (mx.float32, 32)):
    d = Decoder(dt); d.v.update(tree_map(lambda p: p.astype(dt), d.v.parameters())); mx.eval(d.v.parameters()); DV.BUDGET = budget * 2 ** 20
    for n in ref:
        mx.clear_cache(); mx.reset_peak_memory(); t = time.perf_counter(); v = d(mx.array(np.load(f"latents/base_{n}_12.npy"))); print(dt, budget, n, round(time.perf_counter() - t, 1), "s peak", round(mx.get_peak_memory() / 1e9, 2), "error vs 32-bit", round(float(np.linalg.norm((v - ref[n]).astype(np.float64)) / np.linalg.norm(ref[n].astype(np.float64))), 5), "finite", bool(np.isfinite(v).all()), flush=True)
    del d
