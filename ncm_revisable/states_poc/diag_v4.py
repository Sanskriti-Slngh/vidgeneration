"""Post-failure diagnostic of V4 (does not change any gate or setting): reproduces the identical overfitting run
and measures where the sampling error comes from. Results go to results/diag_v4.json."""
import json, time
import numpy as np
import torch
import config3 as K
from config3 import C
import world
import states as ST, sampler2 as S2
import train_states as TS
from common import ledger, dump, OUT

dev = TS.dev
t = time.time()
sc = world.sample_scenes(K.OVERFIT_N, np.random.default_rng(K.OVERFIT_SEED))
pool = (torch.from_numpy(world.encode_cond(sc)).to(dev), torch.from_numpy(world.encode_concept(sc)).to(dev),
        torch.from_numpy(ST.encode_states(ST.gt_states(sc))).to(dev))
evset = TS.fixed_eval_set(pool, 4096, 99)
net, ema, info = TS.train_loop(pool, K.OVERFIT_STEPS, K.TRAIN_SEED, evset, OUT / "diag_v4_log.jsonl")
net.eval()
cond, z3, z2 = pool
dg = ST.decode_states(z2.cpu().numpy())
full = dg["pres"].all(-1)
R = dict(reproduced_final_loss=TS.eval_loss(net, evset))

# (1) one-step clean-trajectory prediction error given the true concept, per noise level (in px of h)
g = torch.Generator(device=dev).manual_seed(5)
e2 = torch.randn(z2.shape, generator=g, device=dev)
one = {}
for s in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
    x2 = (1 - s) * z2 + s * e2
    with torch.no_grad():
        _, v2 = net(cond, z3, x2, torch.zeros(64, device=dev), torch.full((64,), s, device=dev), torch.zeros(64, dtype=torch.bool, device=dev))
    x0 = (x2 - s * v2).cpu().numpy()
    dh = (x0[..., 2] - z2.cpu().numpy()[..., 2]) * 8
    one[str(s)] = float(np.median(np.sqrt((dh ** 2).mean(-1))[full]))
R["one_step_x0_h_rms_px_median_given_concept"] = one

# (2) sampling with more Euler steps (same model, same noise)
fn = S2.model_fn(net)
noise = S2.make_noise(K.OVERFIT_N, 1, dev)
steps = {}
for nsteps in (10, 40, 160):
    st = S2.State(z3.clone(), noise["e2"].clone(), 0.0, 1.0)
    for s in S2.ramp(1.0, 0.0, nsteps):
        S2.call(fn, cond, st, {1: s}, False, [])
    dp = ST.decode_states(st.x[1].cpu().numpy())
    rms = np.sqrt(((dp["h"] - dg["h"]) ** 2).mean(-1))[full]
    steps[str(nsteps)] = dict(median_rms_px=float(np.median(rms)), p90=float(np.quantile(rms, 0.9)))
    if nsteps == 10:
        err_t = np.abs(dp["h"] - dg["h"])[full].mean(0)
        R["mean_abs_h_err_by_frame_10steps"] = [round(float(x), 2) for x in err_t]
R["sampling_steps_vs_error"] = steps
sec = time.time() - t
R["gpu_seconds"] = sec
dump("diag_v4.json", R); ledger("post-failure V4 diagnostic", sec)
print(json.dumps(R, indent=1))
