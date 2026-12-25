"""Study 2 audit A3 (CPU only, exploratory, study-1 dev pool): do the study-1 generators win by blur or reduced motion?
From saved frames (runs/s1/eval/<arm>_gen/<item>.pt, 2,048 dev contexts): sharpness (mean |Laplacian|), ink mass,
and motion energy (mean |frame difference|), each relative to the simulator truth; plus the IDN failure breakdown.
usage: CUDA_VISIBLE_DEVICES=-1 venv python rncm/study2/audit/a3_blur_motion.py"""
import os, sys, json, pickle, numpy as np, torch
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
ev = pickle.load(open(os.path.join(HERE, "runs", "evalsets", "dev_3142271_2048_64_train_16.pkl"), "rb"))
truth = ev.frames[:, 5:].float()
lap = lambda v: (4 * v[..., 1:-1, 1:-1] - v[..., :-2, 1:-1] - v[..., 2:, 1:-1] - v[..., 1:-1, :-2] - v[..., 1:-1, 2:]).abs().mean((1, 2, 3))
mot = lambda v: (v[:, 1:] - v[:, :-1]).abs().mean((1, 2, 3))
ink = lambda v: v.mean((1, 2, 3))
ref = dict(sharp=lap(truth), motion=mot(truth), ink=ink(truth))
out = {}
for arm in "ABCD":
    d = os.path.join(HERE, "runs", "s1", "eval", f"{arm}_gen")
    for item in ("recon_truth", "fwd1", "fwd2", "gen_budget2"):
        p = os.path.join(d, item + ".pt")
        if not os.path.exists(p): continue
        fr = torch.load(p, weights_only=False)["frames_u8"].float() / 255
        r = {k: float((f(fr) / ref[k]).mean()) for k, f in (("sharp", lap), ("motion", mot), ("ink", ink))}
        q = os.path.join(d, item + ".npz")
        if os.path.exists(q):
            z = np.load(q)
            for k in ("val_idn", "val_idn_swap", "val_idn_lost", "val_ill"):
                if k in z: r[k] = float(np.nanmean(z[k]))
        out[f"{arm}_{item}"] = r
        print(arm, item, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "a3_blur_motion.json"), "w"), indent=1)
