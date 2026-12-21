"""All model runs of one clip. -> latents/<clip>/<case>.npy and runs_<clip>.json. Finished cases are not repeated."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wan import *
import resource, subprocess
os.chdir(HERE); CLIP = sys.argv[1]; P, SEED = dict(cat=(5, 1), cottage=(2, 2))[CLIP]; D = f"latents/{CLIP}"; os.makedirs(D, exist_ok=True); START = time.perf_counter()
SITES = (2, 4, 8, 11); PAIRS = [(3, 4), (4, 8), (6, 7), (8, 11)]; SCHED = [(3, 6, 9, 12), (2, 4, 6, 8), (9, 10, 11, 12), (6, 8, 10, 12), (5, 6, 7, 8), (3, 5, 8, 11), (4, 7, 10, 12), (2, 5, 8, 11), (7, 9, 11, 12), (3, 4, 9, 10)]
w = Wan(); neg = pt("text_neg/umT5_wan_negative_emb.pt"); w.prompt(pt(f"text_rcm/{P}.pt"), neg); s = sigmas(); mx.reset_peak_memory(); LOG = {}; T = []; LOAD = []
swap = lambda: subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()


def call(z, i, **k):
    """model call of step i (1..12)"""
    t = time.perf_counter(); v = w.call(z, s[i - 1], **k); T.append(time.perf_counter() - t); LOAD.append(os.getloadavg()[0]); return v
def go(z, v, i): z = z + float(s[i] - s[i - 1]) * v; mx.eval(z); return z
def finish(z, i, **k):
    """steps i+1..12"""
    for j in range(i + 1, STEPS + 1): z = go(z, call(z, j, **k)[0], j)
    return z
def save(name, z, **info): np.save(f"{D}/{name}.npy", np.array(z)); LOG[name] = dict(info, final=rel(z, Z[-1])); json.dump(dict(cases=LOG, local=LOCAL, calls=len(T), call_s=T, load=LOAD, wall_s=time.perf_counter() - START, peak_gb=mx.get_peak_memory() / 1e9, max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, swap=swap()), open(f"runs_{CLIP}.json", "w")); print(f"{time.perf_counter() - START:6.0f}s {name:28s} in {info.get('put_in', float('nan')):.5f} final {LOG[name]['final']:.5f}", flush=True)


LOCAL = {}; Z = [noise(SEED)]; V = []; res = None; E = {}
for i in range(1, STEPS + 1):  # normal run; on the way, the error each kind of reuse would make at this step
    v, r = call(Z[-1], i); d = float(s[i] - s[i - 1]); z = go(Z[-1], v, i)
    if i > 1:
        E[i] = d * (V[-1] - v); LOCAL[i] = dict(skip=rel(z + E[i], z), velocity_change=rel(V[-1], v), sigma=float(s[i - 1]))
        q = d * (w.call(Z[-1], s[i - 1], residual=res)[0] - v); mx.eval(q); LOCAL[i]["blocks"] = rel(z + q, z)
        if i in SITES: E[-i] = q
    Z.append(z); V.append(v); res = r; mx.eval(E)
np.save(f"{D}/states.npy", np.stack([np.array(z) for z in Z])); np.save(f"{D}/velocities.npy", np.stack([np.array(v) for v in V])); del res, r; save("normal", Z[-1], put_in=0)
save("repeat", finish(Z[0], 0)); save("other_process", mx.array(np.load(f"latents/base_{CLIP}_12.npy"))); save("other_order", finish(Z[0], 0, split=True))
if LOG["repeat"]["final"] > 0 or LOG["other_process"]["final"] > 0: print("CHECK 1 NOT MET: runs are not identical", flush=True)
A, B = noise(1001), noise(1002)


def scramble(e, seed):
    """same size at every spatial and temporal frequency in every channel, random pattern"""
    F = np.fft.fftn(np.array(e), axes=(1, 2, 3)); G = np.fft.fftn(np.random.default_rng(seed).standard_normal(SHAPE), axes=(1, 2, 3)); return mx.array(np.fft.ifftn(np.abs(F) * G / np.abs(G), axes=(1, 2, 3)).real.astype(np.float32))
def inject(name, i, e, size=None):
    if size is not None: e = e * (size * mx.linalg.norm(Z[i].reshape(-1)) / mx.linalg.norm(e.reshape(-1)))
    z = Z[i] + e; mx.eval(z); save(f"{name}@{i}", finish(z, i), step=i, put_in=rel(z, Z[i]))
for i in SITES:
    inject("floor0.001%", i, A, 1e-5)
    for p in (.001, .01, .03, .10): inject(f"random{p:.1%}", i, A, p)
    inject("randomB3.0%", i, B, .03); inject("blocks_natural", i, E[-i]); inject("skip3.0%", i, E[i], .03); inject("blocks3.0%", i, E[-i], .03); inject("scrambled3.0%", i, scramble(E[i], 7), .03)


def schedule(skips):
    """run with the given steps skipped: the last computed velocity is used again"""
    i0 = min(skips); z = Z[i0 - 1]; v = V[i0 - 2]
    for i in range(i0, STEPS + 1):
        if i not in skips: v = call(z, i)[0]
        z = go(z, v, i)
    return z
for i in range(2, STEPS + 1): save(f"skip@{i}", schedule((i,)), step=i, put_in=LOCAL[i]["skip"])
for p in PAIRS + SCHED: save("skips_" + "_".join(map(str, p)), schedule(p), skips=p)
import pyarrow.parquet as pq
f = pq.read_table("text_fastvideo/chunk0.parquet").to_pylist()[P]; neg32 = neg; w.prompt(np.frombuffer(f["text_embedding_bytes"], np.float32).reshape(512, 4096), neg32); save("text_32bit", finish(Z[0], 0))
print("DONE", len(T), "calls; median", round(float(np.median(T)), 2), "s; peak GB", round(mx.get_peak_memory() / 1e9, 2))
