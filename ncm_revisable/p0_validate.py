"""P0: unit tests, data statistics and tracker validation on clean and deliberately corrupted video.
Thresholds tau_R set on seed A by a fixed rule; pass/fail decided on seed B. No model is involved."""
import json, math, time, sys, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import config as C
import world, tracker, model

OUT = Path(__file__).parent / "pilot"
OUT.mkdir(exist_ok=True)
dev = torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(C.GPU_CAP_GIB / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
T0 = time.time()
report = dict(unit_tests={}, data={}, tracker={})


# ------------------------------------------------------------------ unit tests
def scalar_sim(h0, tr, e, g, t):
    """Independent event-driven reference simulator (scalar)."""
    if t <= tr:
        return h0
    tf = math.sqrt(2 * h0 / g)
    if t <= tr + tf:
        return h0 - 0.5 * g * (t - tr) ** 2
    s = t - tr - tf
    v = e * g * tf
    while v >= C.V_REST:
        d = 2 * v / g
        if s <= d:
            return v * s - 0.5 * g * s * s
        s -= d; v *= e
    return 0.0


def unit_tests():
    ut = {}
    rng = np.random.default_rng(0)
    # patchify inverse
    a = torch.randn(3, 2, 16, 32, 32); b = torch.randn(3, 3, 16, 32, 32)
    ut["patchify_L2_inverse"] = bool(torch.equal(model.unpatchify2(model.patchify2(a)), a))
    ut["patchify_L1_inverse"] = bool(torch.equal(model.unpatchify1(model.patchify1(b)), b))
    # patch content: token 0 of L1 = frames 0-1, rows 0-3, cols 0-3
    p = model.patchify1(b)
    ut["patchify_L1_content"] = bool(torch.equal(p[0, 0].reshape(3, 2, 4, 4), b[0, :, 0:2, 0:4, 0:4]))
    # simulator vs reference
    err = 0.0; ev_err = 0.0
    for _ in range(300):
        h0 = rng.uniform(*C.H0); tr = rng.uniform(*C.TR); e = rng.choice([0.0, rng.uniform(*C.E_BALL)])
        h, ti, trs = world.simulate(torch.tensor(h0), torch.tensor(tr), torch.tensor(e), C.G)
        ref = np.array([scalar_sim(h0, tr, e, C.G, t) for t in range(C.T)])
        err = max(err, float(np.abs(h.numpy() - ref).max()))
        tf = math.sqrt(2 * h0 / C.G); v = e * C.G * tf; tr_ref = tr + tf
        while v >= C.V_REST:
            tr_ref += 2 * v / C.G; v *= e
        ev_err = max(ev_err, abs(float(ti) - (tr + tf)), abs(float(trs) - tr_ref))
    ut["simulator_max_abs_err_px"] = err
    ut["simulator_event_time_max_err"] = ev_err
    ut["simulator_ok"] = err < 1e-4 and ev_err < 1e-4
    # renderer areas and centroid
    cx = torch.tensor([10.3, 21.7]); cy = torch.tensor([12.6, 15.2])
    cb = world.coverage(cx, cy, torch.tensor([True, False]))
    ut["ball_area"] = float(cb[0].sum()); ut["block_area"] = float(cb[1].sum())
    jj = torch.arange(32).float() + 0.5
    ccx = float((cb[0] * jj[None]).sum() / cb[0].sum()); ccy = float((cb[0] * jj[:, None]).sum() / cb[0].sum())
    ut["ball_centroid_err"] = max(abs(ccx - 10.3), abs(ccy - 12.6))
    ut["renderer_ok"] = abs(ut["ball_area"] - math.pi * 9) / (math.pi * 9) < 0.02 and abs(ut["block_area"] - 36) < 0.01 \
        and ut["ball_centroid_err"] < 0.05
    # concept encoding: generator concepts pass K1-K5
    sc = world.sample_scenes(2000, rng)
    z = world.encode_concept(sc); c = world.encode_cond(sc)
    k = world.k_checks(z, c)
    ut["gt_concepts_pass_K"] = float(k["correct"].mean())
    d = world.decode_concept(z)
    pr = sc["present"]
    ut["decode_roundtrip_max_err"] = float(max(np.abs(d["h0"] - sc["h0"])[pr].max(), np.abs(d["tr"] - sc["tr"])[pr].max(),
                                               np.abs(d["e"] - sc["e"])[pr].max(), np.abs(d["timp"] - sc["timp"])[pr].max(),
                                               np.abs(d["trest"] - sc["trest"])[pr].max(), np.abs(d["x"] - sc["x"])[pr].max()))
    # mask isolation: L3 output bit-identical when L2/L1 (and their sigmas) change under L3_BLIND
    torch.manual_seed(0)
    net = model.Net().float()
    with torch.no_grad():
        for prm in net.parameters():
            prm.add_(torch.randn_like(prm) * 0.05)
    net.eval()
    B = 4
    cond = torch.from_numpy(c[:B]); x3 = torch.randn(B, 2, C.D3)
    args1 = (torch.randn(B, 2, 16, 32, 32), torch.randn(B, 3, 16, 32, 32))
    args2 = (torch.randn(B, 2, 16, 32, 32), torch.randn(B, 3, 16, 32, 32))
    s3 = torch.full((B,), 0.5)
    with torch.no_grad():
        blind = torch.ones(B, dtype=torch.bool)
        o_a = net(cond, x3, *args1, s3, torch.full((B,), 0.0), torch.full((B,), 1.0), blind)[0]
        o_b = net(cond, x3, *args2, s3, torch.full((B,), 0.7), torch.full((B,), 0.2), blind)[0]
        full = torch.zeros(B, dtype=torch.bool)
        f_a = net(cond, x3, *args1, s3, torch.full((B,), 0.0), torch.full((B,), 1.0), full)[0]
        f_b = net(cond, x3, *args2, s3, torch.full((B,), 0.7), torch.full((B,), 0.2), full)[0]
    ut["blind_L3_bit_identical"] = bool(torch.equal(o_a, o_b))
    ut["full_L3_changes"] = float((f_a - f_b).abs().max())
    ut["mask_ok"] = ut["blind_L3_bit_identical"] and ut["full_L3_changes"] > 1e-4
    ut["n_params"] = model.n_params(model.Net())
    return ut


# ------------------------------------------------------------------ data statistics
def data_stats():
    rng = np.random.default_rng(7)
    n = 100000
    a = rng.uniform(*C.H0, n).astype(np.float32); b = rng.uniform(*C.TR, n).astype(np.float32)
    e = rng.uniform(*C.E_BALL, n).astype(np.float32)
    _, _, trb = world.simulate(torch.from_numpy(a), torch.from_numpy(b), torch.from_numpy(e), C.G)
    ok_ball = (trb.numpy() <= C.REST_BY) & (e ** 2 * a >= C.MIN_APEX)
    _, _, trk = world.simulate(torch.from_numpy(a), torch.from_numpy(b), torch.zeros(n), C.G)
    ok_blk = trk.numpy() <= C.REST_BY
    sc = world.sample_scenes(5000, rng)
    p = sc["present"]; ball = (sc["cat"] == 1) & p; blk = (sc["cat"] == 0) & p
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [0, 0.05, 0.5, 0.95, 1])]
    return dict(accept_ball=float(ok_ball.mean()), accept_block=float(ok_blk.mean()),
                two_object_share=float((p.sum(1) == 2).mean()), ball_share=float(ball.sum() / p.sum()),
                ball_h0=q(sc["h0"][ball]), ball_e=q(sc["e"][ball]), ball_tr=q(sc["tr"][ball]),
                ball_first_apex=q((sc["e"] ** 2 * sc["h0"])[ball]), ball_trest=q(sc["trest"][ball]),
                block_h0=q(sc["h0"][blk]), block_trest=q(sc["trest"][blk]), timp=q(sc["timp"][p]))


# ------------------------------------------------------------------ corruptions
KINDS = ["clean", "remove2", "extra", "shape", "colour", "gravity", "teleport", "penetration", "hover",
         "ball_e0", "block_e05", "stationary", "noise", "blur", "blank", "mild_noise", "mild_blur", "mild_colour"]
INTENDED = dict(remove2=("P", "disappearance"), extra=("P|R", "appearance"), shape=("P", "identity"),
                colour=("P", "identity"), gravity=("P", "free_fall"), teleport=("P", "free_fall"),
                penetration=("P", "penetration"), hover=("P", "hover"), ball_e0=("E", "bounce"),
                block_e05=("P", "rebound"), stationary=("E", "fall"), noise=("R", None), blur=("R", None),
                blank=("R", None))


def blur(v, sigma):
    r = int(math.ceil(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=v.device).float() ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    n, c, t, h, w = v.shape
    x = v.permute(0, 2, 1, 3, 4).reshape(-1, 1, h, w)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return x.reshape(n, t, c, h, w).permute(0, 2, 1, 3, 4)


def build(kind, n, rng):
    """Returns video01 (n,3,T,32,32), cond (n,2,8)."""
    pool = world.sample_scenes(n * 4, rng)
    P = pool["present"]
    pick = []
    for i in range(n * 4):
        slots = [s for s in range(2) if P[i, s]]
        if kind == "ball_e0":
            slots = [s for s in slots if pool["cat"][i, s] == 1]
        if kind == "block_e05":
            slots = [s for s in slots if pool["cat"][i, s] == 0]
        if kind == "hover":
            ok = []
            for s in slots:
                h = pool["h"][i, s]; mv = np.nonzero(np.abs(h - h[0]) > 0.4)[0]
                if len(mv) and h[mv[0]] > 2 and mv[0] <= 10:
                    ok.append(s)
            slots = ok
        if slots:
            pick.append((i, slots[rng.integers(len(slots))]))
        if len(pick) == n:
            break
    assert len(pick) == n, kind
    idx = np.array([i for i, _ in pick]); sl = np.array([s for _, s in pick])
    sc = {k: v[idx] for k, v in pool.items()}
    K = 3
    rep = lambda a: np.repeat(np.asarray(a)[..., None], C.T, -1)
    pres = np.zeros((n, K, C.T), bool); pres[:, :2] = rep(sc["present"])
    cat = np.zeros((n, K, C.T), int); cat[:, :2] = rep(sc["cat"])
    col = np.zeros((n, K, C.T), int); col[:, :2] = rep(sc["col"])
    x = np.full((n, K, C.T), 16.0, np.float32); x[:, :2] = rep(sc["x"])
    h = np.zeros((n, K, C.T), np.float32); h[:, :2] = sc["h"]
    for j in range(n):
        s = sl[j]
        used = set(sc["col"][j][sc["present"][j]].tolist()); free = [c for c in range(4) if c not in used]
        k0 = int(rng.integers(5, 11))
        if kind == "remove2":
            k = int(rng.integers(4, 13)); pres[j, s, k:k + 2] = False
        elif kind == "extra":
            pres[j, 2, k0:k0 + 3] = True; cat[j, 2] = 1; col[j, 2] = free[0]; h[j, 2] = C.FLOOR - 3 - C.HALF
        elif kind == "shape":
            cat[j, s, k0:] = 1 - cat[j, s, k0:]
        elif kind == "colour":
            col[j, s, k0:] = free[0]
        elif kind == "gravity":
            g2 = C.G * (0.6 if rng.random() < 0.5 else 1.5)
            h[j, s] = world.simulate(torch.tensor(sc["h0"][j, s]), torch.tensor(sc["tr"][j, s]),
                                     torch.tensor(sc["e"][j, s]), g2)[0].numpy()
        elif kind == "teleport":
            h[j, s, int(rng.integers(3, 13))] += 3
        elif kind == "penetration":
            h[j, s, int(math.ceil(sc["trest"][j, s])) + 1:] = -3
        elif kind == "hover":
            hh = h[j, s].copy(); mv = int(np.nonzero(np.abs(hh - hh[0]) > 0.4)[0][0])
            new = hh.copy(); new[mv + 1:mv + 3] = hh[mv]; new[mv + 3:] = hh[mv + 1:C.T - 2]
            h[j, s] = new
        elif kind in ("ball_e0", "block_e05"):
            e2 = 0.0 if kind == "ball_e0" else 0.5
            h[j, s] = world.simulate(torch.tensor(sc["h0"][j, s]), torch.tensor(sc["tr"][j, s]), torch.tensor(e2), C.G)[0].numpy()
        elif kind == "stationary":
            h[j, s] = sc["h0"][j, s]
    v, _ = world.render(pres, cat, col, x, h, dev)
    g = torch.Generator(device=dev).manual_seed(int(rng.integers(1 << 30)))
    if kind == "noise":
        v = (v + 0.3 * torch.randn(v.shape, generator=g, device=dev)).clamp(0, 1)
    elif kind == "mild_noise":
        v = (v + 0.03 * torch.randn(v.shape, generator=g, device=dev)).clamp(0, 1)
    elif kind == "blur":
        v = blur(v, 2.0)
    elif kind == "mild_blur":
        v = blur(v, 0.5)
    elif kind == "mild_colour":
        f = torch.from_numpy(rng.uniform(0.95, 1.05, (n, 3, 1, 1, 1)).astype(np.float32)).to(dev)
        v = (v * f).clamp(0, 1)
    elif kind == "blank":
        for j in range(n):
            k = int(rng.integers(2, 11)); v[j, :, k:k + 4] = 0.5
    return v, world.encode_cond(sc)


def run_set(seed):
    rng = np.random.default_rng(seed)
    data = {}
    for kind in KINDS:
        n = C.N_TRK_CLEAN if kind == "clean" else C.N_TRK_CORRUPT
        v, cond = build(kind, n, rng)
        trks = []
        for i in range(0, n, 128):
            trks.append(tracker.track_video(v[i:i + 128]))
        trk = {k: np.concatenate([t[k] for t in trks]) for k in trks[0]}
        data[kind] = (trk, cond)
    return data


def tau_rule(data):
    mild = np.concatenate([data[k][0]["resid"].ravel() for k in ("clean", "mild_noise", "mild_blur", "mild_colour")])
    sev = np.concatenate([data[k][0]["resid"].ravel() for k in ("noise", "blur")] +
                         [np.sort(data["blank"][0]["resid"], 1)[:, -4:].ravel()])
    a, b = float(np.quantile(mild, 0.99)), float(np.quantile(sev, 0.01))
    return a, b, (math.sqrt(a * b) if a < b else None)


def evaluate(data, tau):
    out = {}
    for kind, (trk, cond) in data.items():
        res = tracker.judge(trk, cond, tau, dev)
        n = len(res)
        d = dict(n=n, success=sum(r["success"] for r in res), R_fail=sum(not r["R"] for r in res),
                 C_fail=sum(not r["C"] for r in res), P_false=sum(r["P"] is False for r in res),
                 P_undet=sum(r["P"] is None for r in res), E_fail=sum(not r["E"] for r in res))
        if kind in INTENDED:
            lvl, part = INTENDED[kind]
            hit = 0
            for r in res:
                ok = False
                if "R" in lvl and not r["R"]:
                    ok = True
                if "P" in lvl and r["P"] is False and ("P_" + part) in r["fail"]:
                    ok = True
                if lvl == "E" and ("E_" + part) in r["fail"]:
                    ok = True
                hit += ok
            d["intended_detected"] = hit
            d["intended_rate"] = hit / n
            d["any_flag_rate"] = sum(not r["success"] for r in res) / n
        else:
            d["flagged_rate"] = sum(not r["success"] for r in res) / n
        reasons = {}
        for r in res:
            for f in r["fail"]:
                reasons[f] = reasons.get(f, 0) + 1
        d["fail_reasons"] = reasons
        if kind == "clean":
            # accuracy of the fitted concept vs ground truth is computed separately below
            pass
        out[kind] = d
    return out


def clean_accuracy(seed, tau):
    rng = np.random.default_rng(seed + 1)
    sc = world.sample_scenes(500, rng)
    L1, L2 = world.render_scenes(sc, dev)
    trk = tracker.track_video((L1 + 1) / 2)
    cond = world.encode_cond(sc)
    res = tracker.judge(trk, cond, tau, dev)
    errs = dict(h=[], h0=[], tr=[], e=[], timp=[], trest=[], x=[])
    l2c, _ = tracker.l2_concepts(L2, dev)
    errs_l2 = dict(h0=[], tr=[], e=[], timp=[], trest=[], x=[])
    for b in range(500):
        for s in range(2):
            if not sc["present"][b, s]:
                continue
            k = int(sc["col"][b, s])
            errs["h"].append(float(np.sqrt(np.mean((trk["h"][b][:, k] - sc["h"][b, s]) ** 2))))
            o = res[b]["objs"].get(s)
            if o:
                for f in ("h0", "tr", "timp", "trest", "x"):
                    errs[f].append(abs(o[f] - sc[f][b, s]))
                if sc["cat"][b, s] == 1:
                    errs["e"].append(abs(o["e"] - sc["e"][b, s]))
            o2 = l2c[b].get(s)
            if o2:
                for f in ("h0", "tr", "timp", "trest", "x"):
                    errs_l2[f].append(abs(o2[f] - sc[f][b, s]))
                if sc["cat"][b, s] == 1:
                    errs_l2["e"].append(abs(o2["e"] - sc["e"][b, s]))
    q = lambda v: dict(median=float(np.median(v)), p99=float(np.quantile(v, 0.99)), max=float(np.max(v))) if v else None
    # field agreement GT concept vs L2 fit (used by G5-style comparisons)
    zf = tracker.concept_fields(world.encode_concept(sc))
    agree = []
    for b in range(500):
        for s in range(2):
            a = tracker.field_agreement(zf[b][s], l2c[b].get(s))
            agree += list(a.values())
    return dict(video={k: q(v) for k, v in errs.items()}, L2={k: q(v) for k, v in errs_l2.items()},
                gt_vs_L2fit_field_agreement=float(np.mean(agree)))


if __name__ == "__main__":
    report["unit_tests"] = unit_tests()
    print(json.dumps(report["unit_tests"], indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))); sys.stdout.flush()
    report["data"] = data_stats()
    print(json.dumps(report["data"], indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))); sys.stdout.flush()
    A = run_set(C.TRK_SEED_A)
    a, b, tau = tau_rule(A)
    report["tracker"]["tau_rule"] = dict(q99_clean_mild=a, q01_severe=b, tau_R=tau)
    print("tau", a, b, tau); sys.stdout.flush()
    if tau is None:
        report["tracker"]["verdict"] = "FAIL: residual distributions overlap"
    else:
        report["tracker"]["seed_A"] = evaluate(A, tau)
        del A
        Bd = run_set(C.TRK_SEED_B)
        report["tracker"]["seed_B"] = evaluate(Bd, tau)
        sb = report["tracker"]["seed_B"]
        checks = {"clean_all_pass": sb["clean"]["success"] == sb["clean"]["n"]}
        for k in INTENDED:
            checks[f"{k}_detect>=0.95"] = sb[k]["intended_rate"] >= 0.95
        for k in ("mild_noise", "mild_blur", "mild_colour"):
            checks[f"{k}_flag<=0.05"] = sb[k]["flagged_rate"] <= 0.05
        report["tracker"]["clean_accuracy"] = clean_accuracy(C.TRK_SEED_B, tau)
        ca = report["tracker"]["clean_accuracy"]["video"]
        checks["position_rms<=0.25"] = ca["h"]["max"] <= 0.25
        checks["event_times<=0.5"] = ca["timp"]["max"] <= 0.5 and ca["trest"]["max"] <= 0.5
        report["tracker"]["checks"] = checks
        report["tracker"]["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    ut = report["unit_tests"]
    report["unit_verdict"] = "PASS" if (ut["simulator_ok"] and ut["renderer_ok"] and ut["mask_ok"] and
                                        ut["patchify_L2_inverse"] and ut["patchify_L1_inverse"] and ut["patchify_L1_content"]
                                        and ut["gt_concepts_pass_K"] == 1.0 and ut["decode_roundtrip_max_err"] < 1e-4) else "FAIL"
    report["gpu_seconds"] = time.time() - T0
    report["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    (OUT / "p0_validation.json").write_text(json.dumps(report, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps({k: report["tracker"].get(k) for k in ("tau_rule", "checks", "verdict")}, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("unit", report["unit_verdict"], "gpu_s", report["gpu_seconds"], "peak", report["peak_gib"])
