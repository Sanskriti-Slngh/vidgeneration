"""V4 overfitting sanity (--overfit), P1 profiling (--profile), main training (--steps N)."""
import json, math, time, sys, argparse, copy
import numpy as np
import torch
import config3 as K
from config3 import C
import world
import states as ST, model_states as MS, sampler2 as S2
from common import setup_gpu, ledger, dump, OUT, TAU

dev = setup_gpu()


def make_pool(n, seed, chunk=50000):
    rng = np.random.default_rng(seed)
    cs, z3s, z2s = [], [], []
    for i in range(0, n, chunk):
        sc = world.sample_scenes(min(chunk, n - i), rng)
        cs.append(world.encode_cond(sc)); z3s.append(world.encode_concept(sc)); z2s.append(ST.encode_states(ST.gt_states(sc)))
    f = lambda a: torch.from_numpy(np.concatenate(a)).to(dev)
    return f(cs), f(z3s), f(z2s)


def sample_sigmas(B, g):
    u = torch.rand(B, generator=g, device=dev)
    edges = torch.tensor(np.cumsum(K.MIX)[:-1], device=dev, dtype=torch.float32)
    kind = torch.bucketize(u, edges, right=True)          # 0..4
    a = torch.rand(B, generator=g, device=dev); b = torch.rand(B, generator=g, device=dev)
    which = torch.rand(B, generator=g, device=dev) < 0.5
    s3 = torch.zeros(B, device=dev); s2 = torch.zeros(B, device=dev)
    s3 = torch.where(kind == 0, 0.0, s3); s2 = torch.where(kind == 0, a, s2)
    s3 = torch.where(kind == 1, a, s3); s2 = torch.where(kind == 1, 0.0, s2)
    s3 = torch.where(kind == 2, a, s3); s2 = torch.where(kind == 2, b, s2)
    s3 = torch.where(kind == 3, a, s3); s2 = torch.where(kind == 3, a, s2)
    s3 = torch.where(kind == 4, torch.where(which, 1.0, a), s3); s2 = torch.where(kind == 4, torch.where(which, a, 1.0), s2)
    return s3, s2


def losses(net, cond, z3, z2, s3, s2, blind, e3, e2):
    x3 = (1 - s3.view(-1, 1, 1)) * z3 + s3.view(-1, 1, 1) * e3
    x2 = (1 - s2.view(-1, 1, 1, 1)) * z2 + s2.view(-1, 1, 1, 1) * e2
    o3, o2 = net(cond, x3, x2, s3, s2, blind)
    m3 = ((o3 - (e3 - z3)) ** 2).flatten(1).mean(1); m2 = ((o2 - (e2 - z2)) ** 2).flatten(1).mean(1)
    w3 = (s3 > 0).float(); w2 = (s2 > 0).float()
    return (m3 * w3).sum() / w3.sum().clamp(min=1), (m2 * w2).sum() / w2.sum().clamp(min=1)


def batch(pool, B, g):
    cond, z3, z2 = pool
    idx = torch.randint(0, cond.shape[0], (B,), generator=g, device=dev)
    s3, s2 = sample_sigmas(B, g)
    blind = torch.rand(B, generator=g, device=dev) < K.P_BLIND
    e3 = torch.randn(z3[idx].shape, generator=g, device=dev); e2 = torch.randn(z2[idx].shape, generator=g, device=dev)
    return cond[idx], z3[idx], z2[idx], s3, s2, blind, e3, e2


def fixed_eval_set(pool, n, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    return [batch(pool, 512, g) for _ in range(max(1, n // 512))]


@torch.no_grad()
def eval_loss(net, evset):
    a = np.zeros(2)
    for bt in evset:
        a += np.array([x.item() for x in losses(net, *bt)])
    return (a / len(evset)).tolist()


def lr_at(step, total):
    if step < K.WARMUP:
        return K.LR * (step + 1) / K.WARMUP
    p = (step - K.WARMUP) / max(1, total - K.WARMUP)
    return K.LR * (K.LR_FLOOR + (1 - K.LR_FLOOR) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def train_loop(pool, steps, seed, evset, log_path, ckpt_dir=None, hard_stop_min=None):
    torch.manual_seed(seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    net = MS.Net().to(dev)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=K.LR, betas=K.BETAS, weight_decay=K.WD)
    v0 = eval_loss(net, evset)
    log = open(log_path, "w"); log.write(json.dumps(dict(step=0, eval=v0)) + "\n"); log.flush()
    t0 = time.time(); status = "completed"; step = 0
    for step in range(1, steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step - 1, steps)
        l3, l2 = losses(net, *batch(pool, K.BATCH, g))
        loss = 0.5 * (l3 + l2)
        if not torch.isfinite(loss):
            status = f"STOP: non-finite loss at step {step}"; break
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), K.CLIP); opt.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(K.EMA).add_(pn.detach(), alpha=1 - K.EMA)
        if step % K.VAL_EVERY == 0 or step == steps:
            rec = dict(step=step, minutes=(time.time() - t0) / 60, eval=eval_loss(net, evset), eval_ema=eval_loss(ema, evset),
                       lr=opt.param_groups[0]["lr"], grad_norm=float(gn), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec)); sys.stdout.flush()
        if ckpt_dir and (step % K.CKPT_EVERY == 0 or step == steps):
            torch.save(dict(step=step, net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict()), ckpt_dir / f"step{step:06d}.pt")
        if hard_stop_min and (time.time() - t0) / 60 > hard_stop_min:
            status = f"hard time stop at step {step}"
            if ckpt_dir:
                torch.save(dict(step=step, net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict()), ckpt_dir / f"step{step:06d}.pt")
            break
    return net, ema, dict(status=status, steps_done=step, minutes=(time.time() - t0) / 60, eval_step0=v0)


def overfit():
    t = time.time()
    sc = world.sample_scenes(K.OVERFIT_N, np.random.default_rng(K.OVERFIT_SEED))
    pool = (torch.from_numpy(world.encode_cond(sc)).to(dev), torch.from_numpy(world.encode_concept(sc)).to(dev),
            torch.from_numpy(ST.encode_states(ST.gt_states(sc))).to(dev))
    evset = fixed_eval_set(pool, 4096, 99)
    net, ema, info = train_loop(pool, K.OVERFIT_STEPS, K.TRAIN_SEED, evset, OUT / "v4_overfit_log.jsonl")
    final = eval_loss(net, evset)
    net.eval(); fn = S2.model_fn(net)       # V4 uses raw weights (pre-declared): tests objective + sampler
    cond, z3, z2 = pool
    noise = S2.make_noise(K.OVERFIT_N, 1, dev)
    st = S2.traj_from_concept(fn, cond, z3, noise, 1, [])
    dg, dp = ST.decode_states(z2.cpu().numpy()), ST.decode_states(st.x[1].cpu().numpy())
    m = dg["pres"]
    rms_slot = [float(np.sqrt(np.mean((dp["h"][b, s] - dg["h"][b, s]) ** 2))) for b in range(K.OVERFIT_N) for s in range(2) if m[b, s].all()]
    # full cascade from the training conditions, 4 noise draws each: nearest training trajectory
    reps = 4
    condR = cond.repeat(reps, 1, 1)
    noiseR = S2.make_noise(K.OVERFIT_N * reps, 2, dev)
    stc = S2.frozen_cascade(fn, condR, noiseR, 1, [])
    dc = ST.decode_states(stc.x[1].cpu().numpy())
    near = []
    for i in range(K.OVERFIT_N * reps):
        best = np.inf
        for j in range(K.OVERFIT_N):
            if not (dc["pres"][i] == dg["pres"][j]).all():
                continue
            pm = dg["pres"][j]
            best = min(best, float(np.sqrt(np.mean((dc["h"][i][pm] - dg["h"][j][pm]) ** 2))))
        near.append(best)
    near = np.array(near)
    R = dict(info=info, loss_step0=info["eval_step0"], loss_final=final,
             loss_ratio=[b / a for a, b in zip(info["eval_step0"], final)],
             concept_given_median_rms_px=float(np.median(rms_slot)),
             cascade_within_0p5px_of_a_training_traj=float((near <= 0.5).mean()),
             cascade_nearest_rms_median=float(np.median(near)))
    R["checks"] = dict(loss_L3=R["loss_ratio"][0] <= 0.05, loss_L2=R["loss_ratio"][1] <= 0.05,
                       concept_given=R["concept_given_median_rms_px"] <= 0.2,
                       cascade_memorised=R["cascade_within_0p5px_of_a_training_traj"] >= 0.9)
    R["pass"] = all(R["checks"].values())
    sec = time.time() - t
    R["gpu_seconds"] = sec
    dump("v4_overfit.json", R); ledger("V4 overfitting sanity", sec)
    print(json.dumps(R, indent=1, default=str))


def profile():
    t = time.time()
    tp = time.time(); pool = make_pool(100_000, 123); pool_s = time.time() - tp
    res = dict(pool_100k_seconds=pool_s)
    g = torch.Generator(device=dev).manual_seed(1)
    net = MS.Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=K.LR)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for it in range(110):
        torch.cuda.synchronize(); a = time.time()
        l3, l2 = losses(net, *batch(pool, K.BATCH, g)); loss = 0.5 * (l3 + l2)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), K.CLIP); opt.step()
        torch.cuda.synchronize()
        if it >= 10: times.append(time.time() - a)
    res["s_per_step"] = float(np.mean(times)); res["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    fn = S2.model_fn(net.eval()); cond, z3, z2 = pool
    noise = S2.make_noise(2000, 1, dev)
    torch.cuda.synchronize(); a = time.time()
    S2.frozen_cascade(fn, cond[:2000], noise, 1, [])
    torch.cuda.synchronize(); res["sampling_16_calls_2000_conditions_s"] = time.time() - a
    res["planned_steps"] = int(K.TRAIN_TARGET_MIN * 60 / (res["s_per_step"] * 1.03))   # 3% allowance for evaluation
    res["n_params"] = MS.n_params(net)
    sec = time.time() - t; res["gpu_seconds"] = sec
    dump("p1_profile.json", res); ledger("P1 profiling", sec)
    print(json.dumps(res, indent=1))


def main(steps):
    t = time.time()
    pool = make_pool(K.POOL, K.POOL_SEED)
    val = make_pool(K.N_VAL, K.VAL_SEED)
    evset = fixed_eval_set(val, 2048, 98)
    ck = OUT / "checkpoints"; ck.mkdir(exist_ok=True)
    net, ema, info = train_loop(pool, steps, K.TRAIN_SEED, evset, OUT / "train_log.jsonl", ck, K.TRAIN_HARD_STOP_MIN)
    info["steps_planned"] = steps; info["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    sec = time.time() - t; info["gpu_seconds"] = sec
    dump("train_summary.json", info); ledger("main training (incl. data pool)", sec)
    print(info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--overfit", action="store_true"); ap.add_argument("--profile", action="store_true")
    ap.add_argument("--steps", type=int, default=0)
    a = ap.parse_args()
    if a.overfit: overfit()
    elif a.profile: profile()
    else:
        assert a.steps > 0; main(a.steps)
