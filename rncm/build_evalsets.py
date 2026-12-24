"""Build and cache the study-1 evaluation sets (CPU). dev: 2,048 in-distribution contexts with M = 64 reference futures
and K = 16 simulator samples (coverage ceiling); dev held-out-pair subset: 512 contexts; metric_cal: 1,024 for the GPU
re-check of the frozen thresholds. The final pool is not touched."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import simcoupled as S, splits  # noqa: E402

SETS = dict(dev=("dev", splits.seed("dev"), 2048, 64, "train", 16),
            dev_heldout=("dev_heldout", splits.seed("dev") + 1, 512, 64, "heldout", 16),
            metric_cal=("metric_cal", splits.seed("metric_cal"), 1024, 0, "train", 0))

if __name__ == "__main__":
    for k in (sys.argv[1:] or SETS):
        t = time.time()
        e = S.EvalSet.cached(*SETS[k])
        print(k, e.n, round(time.time() - t, 1), "s", flush=True)
