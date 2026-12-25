"""Build and cache the approved Study 2 pools on CPU (prereg/S2.md section 1): dev2, det2, mcal2. Resumable (EvalSet
graphs are cached in chunks). confirm2 and Study 1's final pool are not touched.
usage: CUDA_VISIBLE_DEVICES=-1 venv python rncm/tools/supervise.py 20 LOG rncm/study2/build_pools2.py"""
import time
import s2common as C

for name, fn in (("det2", C.det2), ("dev2", C.dev2), ("mcal2", C.mcal2)):
    t = time.time()
    e = fn()
    extra = f", determined frames {float(e.det.float().mean()):.3f}, fully determined contexts {int(e.det.all((1, 2)).sum())}"
    print(name, e.n, f"{time.time() - t:.1f} s" + extra, flush=True)
