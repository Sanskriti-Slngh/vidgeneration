"""P1 profiling (--profile) and P2 pilot training. Settings from config.py only."""
import json, math, time, sys, argparse, copy
from pathlib import Path
import numpy as np
import torch
import config as C
import world, model

OUT = Path(__file__).parent / "pilot"
dev = torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(C.GPU_CAP_GIB / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def sample_sigmas(B, g):
    u = torch.rand(B, generator=g, device=dev)
    kind = torch.where(u < C.MIX[0], 0, torch.where(u < C.MIX[0] + C.MIX[1], 1, 2))
    ind = torch.rand(B, 3, generator=g, device=dev)
    eq = torch.rand(B, 1, generator=g, device=dev).expand(B, 3)
    act = torch.randint(0, 3, (B,), generator=g, device=dev)
    other = (torch.rand(B, 3, generator=g, device=dev) < 0.5).float()
    st = other.clone()
    st[torch.arange(B, device=dev), act] = torch.rand(B, generator=g, device=dev)
    s = torch.where(kind[:, None] == 0, ind, torch.where(kind[:, None] == 1, eq, st))
    return s     # (B,3): L3, L2, L1


def make_batch(B, rng, g):
    sc = world.sample_scenes(B, rng)
    cond, x3, x2, x1 = world.batch_tensors(sc, dev)
    s = sample_sigmas(B, g)
    blind = torch.rand(B, generator=g, device=dev) < C.P_BLIND
    eps = [torch.randn(x.shape, generator=g, device=dev) for x in (x3, x2, x1)]
    return cond, (x3, x2, x1), eps, s, blind


def losses(net, cond, x0s, eps, s, blind):
    noisy = []
    for l in range(3):
        sh = (-1,) + (1,) * (x0s[l].dim() - 1)
        sl = s[:, l].view(sh)
        noisy.append((1 - sl) * x0s[l] + sl * eps[l])
    with torch.autocast("cuda", dtype=torch.float16):
        out = net(cond, *noisy, s[:, 0], s[:, 1], s[:, 2], blind)
    per = []
    for l in range(3):
        tgt = eps[l] - x0s[l]
        mse = ((out[l].float() - tgt) ** 2).flatten(1).mean(1)
        m = (s[:, l] > 0).float()
        per.append((mse * m).sum() / m.sum().clamp(min=1))
    return per


def lr_at(step, total):
    if step < C.WARMUP:
        return C.LR * (step + 1) / C.WARMUP
    p = (step - C.WARMUP) / max(1, total - C.WARMUP)
    return C.LR * (C.LR_FLOOR + (1 - C.LR_FLOOR) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def make_val():
    rng = np.random.default_rng(C.VAL_SEED)
    g = torch.Generator(device=dev).manual_seed(C.VAL_SEED)
    return [make_batch(128, rng, g) for _ in range(C.N_VAL // 128)]


@torch.no_grad()
def val_loss(net, val):
    net.eval()
    acc = np.zeros(3)
    for cond, x0s, eps, s, blind in val:
        acc += np.array([p.item() for p in losses(net, cond, x0s, eps, s, blind)])
    net.train()
    return (acc / len(val)).tolist()


def profile():
    res = {}
    rng = np.random.default_rng(123)
    g = torch.Generator(device=dev).manual_seed(123)
    # data cost
    t = time.time()
    for _ in range(20):
        sc = world.sample_scenes(64, rng)
    res["cpu_scene_sampling_s_per_batch64"] = (time.time() - t) / 20
    torch.cuda.synchronize(); t = time.time()
    for _ in range(20):
        world.batch_tensors(sc, dev)
    torch.cuda.synchronize()
    res["gpu_render_s_per_batch64"] = (time.time() - t) / 20
    for B in (32, 64, 128):
        for pb in (0.0, C.P_BLIND):
            torch.manual_seed(0)
            net = model.Net().to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=C.LR, betas=C.BETAS, weight_decay=C.WD)
            scaler = torch.amp.GradScaler()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for it in range(60):
                torch.cuda.synchronize(); t = time.time()
                cond, x0s, eps, s, blind = make_batch(B, rng, g)
                blind = torch.rand(B, generator=g, device=dev) < pb
                per = losses(net, cond, x0s, eps, s, blind)
                loss = sum(per) / 3
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), C.CLIP)
                scaler.step(opt); scaler.update()
                torch.cuda.synchronize()
                if it >= 10:
                    times.append(time.time() - t)
                if not torch.isfinite(loss):
                    res["nan"] = True
            res[f"train_B{B}_pblind{pb}"] = dict(s_per_step=float(np.mean(times)), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            print(B, pb, res[f"train_B{B}_pblind{pb}"]); sys.stdout.flush()
    # sampling throughput
    net.eval()
    cond, x0s, eps, s, blind = make_batch(256, rng, g)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for it in range(13):
            if it == 3:
                torch.cuda.synchronize(); t = time.time()
            net(cond, *x0s, s[:, 0], s[:, 1], s[:, 2], blind)
        torch.cuda.synchronize()
    res["sample_call_s_batch256"] = (time.time() - t) / 10
    res["n_params"] = model.n_params(net)
    a = res[f"train_B64_pblind0.0"]["s_per_step"]; b = res[f"train_B64_pblind{C.P_BLIND}"]["s_per_step"]
    res["blind_slowdown"] = b / a - 1
    res["planned_steps"] = int(C.TRAIN_MINUTES * 60 / b)
    res["stop_checks"] = dict(peak_ok=max(v["peak_gib"] for k, v in res.items() if k.startswith("train_")) <= C.GPU_CAP_GIB,
                              no_nan=not res.get("nan", False), blind_slowdown_ok=res["blind_slowdown"] <= 0.05)
    return res


def train(steps):
    OUT.mkdir(exist_ok=True)
    ck = OUT / "checkpoints"; ck.mkdir(exist_ok=True)
    torch.manual_seed(C.TRAIN_SEED)
    rng = np.random.default_rng(C.TRAIN_SEED)
    g = torch.Generator(device=dev).manual_seed(C.TRAIN_SEED)
    net = model.Net().to(dev)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=C.LR, betas=C.BETAS, weight_decay=C.WD)
    scaler = torch.amp.GradScaler()
    val = make_val()
    log = open(OUT / "train_log.jsonl", "w")
    v0 = val_loss(net, val)
    log.write(json.dumps(dict(step=0, val=v0, val_ema=v0)) + "\n"); log.flush()
    print("step 0 val", v0); sys.stdout.flush()
    t0 = time.time()
    run = np.zeros(4); nrun = 0
    status = "completed"
    for step in range(1, steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step - 1, steps)
        cond, x0s, eps, s, blind = make_batch(C.BATCH, rng, g)
        per = losses(net, cond, x0s, eps, s, blind)
        loss = sum(per) / 3
        if not torch.isfinite(loss):
            status = f"STOP: non-finite loss at step {step}"
            break
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), C.CLIP)
        scaler.step(opt); scaler.update()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(C.EMA).add_(pn.detach(), alpha=1 - C.EMA)
        run += np.array([loss.item()] + [p.item() for p in per]); nrun += 1
        if step % C.VAL_EVERY == 0 or step == steps:
            vl = val_loss(net, val); ve = val_loss(ema, val)
            rec = dict(step=step, minutes=(time.time() - t0) / 60, train=(run / nrun).tolist(), val=vl, val_ema=ve,
                       lr=opt.param_groups[0]["lr"], grad_norm=float(gn), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec)); sys.stdout.flush()
            run[:] = 0; nrun = 0
            if any(not math.isfinite(x) for x in vl):
                status = f"STOP: non-finite validation loss at step {step}"
                break
        if step % C.CKPT_EVERY == 0 or step == steps:
            torch.save(dict(step=step, net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                            scaler=scaler.state_dict()), ck / f"step{step:06d}.pt")
        if (time.time() - t0) / 60 > C.TRAIN_HARD_STOP_MIN:
            status = f"hard time stop at step {step}"
            torch.save(dict(step=step, net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                            scaler=scaler.state_dict()), ck / f"step{step:06d}.pt")
            break
    summary = dict(status=status, steps_planned=steps, steps_done=step, minutes=(time.time() - t0) / 60,
                   val_step0=v0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
    (OUT / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--steps", type=int, default=0)
    a = ap.parse_args()
    if a.profile:
        r = profile()
        OUT.mkdir(exist_ok=True)
        (OUT / "p1_profile.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
    else:
        assert a.steps > 0
        train(a.steps)
