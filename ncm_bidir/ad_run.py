"""Phases 2-4 of DESIGN_adaptive.md. GPU stages: p2 | profile | collect | train | eval ; CPU stages: collect_cpu | eval_cpu.
Every GPU stage: refuses to overwrite, runs under an external timeout -s KILL, writes a heartbeat marker (charged if killed), and
checks the hard total of 28 GPU minutes over all 'diag_util*' and 'adaptive*' ledger entries.
usage: timeout -s KILL <s> python ad_run.py --stage <stage>     (CPU stages with CUDA_VISIBLE_DEVICES=)
"""
import argparse, glob, json, math, os, sys, time, traceback

T_START = time.time()

import numpy as np
import torch
import torch.nn.functional as Fn

import paths
from util import dump, ledger, setup_gpu
import sc_core as C
import sc_data as SD
import ad_core as A
import diag_utility as U
from sc_run import load_frozen, make_eq, make_opt, boot

R, RUNS = paths.RESULTS, os.path.join(paths.HERE, "runs")
TOTAL_MIN = 28.0
CAP = dict(p2=1.0, profile=0.75, profile2=0.75, collect=6.5, train=4.5, eval=3.5)
SD.POOLS["adeval"] = dict(train=False, seed=314_159, n=256, chunk=200_000)
GROUP, BUDGET = 8, 4
N_CHOICES, COLLECT_MIN = (2048, 1536, 1024, 768, 512), 6.0
STEP_CHOICES, TRAIN_SEC = (3000, 2000, 1500, 1000), 240.0     # amendment 2: was 150 s (profile attempt 1: 0.222 s/step pair)
W_ID, W_VAL = 5.0, 0.5
FEAT = os.path.join(RUNS, "adaptive_collect_feats.pt")
RAW = os.path.join(R, "adaptive_collect_raw.npz")
REW = os.path.join(R, "adaptive_rewards.npz")
EVRAW = os.path.join(R, "adaptive_eval_raw.npz")


def marker():
    return os.path.join(R, f"adaptive_running_{int(T_START)}.json")


def spent_min():
    p = os.path.join(R, "gpu_ledger.json")
    rows = json.load(open(p)) if os.path.exists(p) else []
    sec = sum(r["gpu_sec"] for r in rows if r["name"].startswith(("diag_util", "adaptive")))
    for mk in glob.glob(os.path.join(R, "adaptive_running_*.json")) + glob.glob(os.path.join(R, "diag_util_running_*.json")):
        try:
            m = json.load(open(mk)); sec += m["last"] - m["start"] + 30
        except Exception:
            sec += 6.5 * 60
    return sec / 60


def absorb_markers():
    for mk in glob.glob(os.path.join(R, "adaptive_running_*.json")):
        try:
            m = json.load(open(mk)); sec, nm = m["last"] - m["start"] + 30, f"adaptive_{m.get('stage', 'x')}_killed"
        except Exception:
            sec, nm = 6.5 * 60, "adaptive_unreadable_marker"
        ledger(nm, sec); os.remove(mk)


class DL:
    def __init__(self, t, stage):
        self.t, self.stage = t, stage

    def check(self, where):
        json.dump(dict(stage=self.stage, start=T_START, last=time.time(), where=where), open(marker() + ".tmp", "w"))
        os.replace(marker() + ".tmp", marker())
        if time.time() > self.t:
            raise TimeoutError(where)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def ctx_inputs(tok, pool, ii, dev):
    x = SD.render_batch(pool, ii, dev)
    pos, labels = SD.truth(pool, ii)
    return dict(x=x, pos=pos, labels=labels, ctx_pos=torch.from_numpy(pool["pos"][ii, SD.CTX - 1]).float(), fut=x[:, 5:].cpu(),
                ctxf=x[:, 4].cpu(), z_ctx=tok.encode_latent(x[:, :5]), z_true=tok.encode_latent(x[:, 5:]))


@torch.no_grad()
def decode_score(tok, nets, zhat, I, rows=None):
    rows = torch.arange(len(zhat)) if rows is None else rows
    fr = tok.decode_latent(zhat.float()).clamp(0, 1).cpu()
    sc = U.score_rows(nets, fr, I["ctxf"][rows], I["ctx_pos"][rows], I["pos"][rows], I["labels"][rows])
    mse = (fr - I["fut"][rows]).pow(2).mean((1, 2, 3))
    sc["psnr"] = (10 * torch.log10(1 / mse.clamp_min(1e-10))).numpy()
    return sc


# ---------------------------------------------------------------------------------------------------------------------------------
def stage_p2(dev, dl, res):
    tok, g = load_frozen(dev)
    eq = make_eq(tok, {int(k): v for k, v in json.load(open(os.path.join(R, "selfcorr_gates.json")))["tau"].items()})
    nets = U.load_probe()
    SD.POOLS["util"]["n"] = 192
    pool = SD.det_pool("util")
    raw = np.load(U.RAW)
    checks, off, maxd_m, maxd_i, n_rep = {}, 0, 0.0, 0.0, 0
    for s in (0, 8):
        ii = np.arange(s, s + 8)
        G = U.run_group(g, tok, eq, nets, pool, ii, dev)
        f = G["f"]
        st = A.state_feats(g, tok, f["pkv"], f["prefix_h"], G["d"])
        checks.setdefault("state_equals_draft", True)
        checks["state_equals_draft"] &= bool(torch.equal(st["zhat"], f["zhat"]) and all(torch.equal(st["logits"][k], f["logits"][k]) for k in C.COARSE))
        # Phase 1 single edits through the adaptive transition (teacher-forced pass), compared with the recorded Phase 1 numbers
        rows = G["rows"]
        mot, ide = [], []
        for b0 in range(0, len(rows), 128):
            part = G["edits"][b0:b0 + 128]
            ci = torch.tensor([e[0] for e in part], device=dev)
            codes = [G["d"][k][ci].clone() for k in C.COARSE]
            for r, (_, ch) in enumerate(part):
                for k, cell, v in ch:
                    codes[k][r, cell] = v
            pkv = [(a[ci], b[ci]) for a, b in f["pkv"]]
            s2 = A.state_feats(g, tok, pkv, f["prefix_h"][ci], codes)
            z_r = C.rerun(g, tok, codes, pkv)
            checks.setdefault("step_equals_rerun", True)
            checks["step_equals_rerun"] &= bool(torch.equal(s2["zhat"], z_r))
            fr = tok.decode_latent(s2["zhat"].float()).clamp(0, 1).cpu()
            cc = ci.cpu()
            sc = U.score_rows(nets, fr, G["ctxf"][cc], G["ctx_pos"][cc], G["pos"][cc], G["labels"][cc])
            mot.append(sc["motion"]); ide.append(sc["identity"])
        mot, ide = np.concatenate(mot), np.concatenate(ide)
        maxd_m = max(maxd_m, float(np.abs(mot - raw["s_motion"][off:off + len(rows)]).max()))
        maxd_i = max(maxd_i, float(np.abs(ide - raw["s_identity"][off:off + len(rows)]).max()))
        off += len(rows); n_rep += len(rows)
        # path independence on GPU
        cd = A.candidates(st, tok, eq)
        e1 = [(1, 0, int(cd[1]["codes"][b, 0, 0])) for b in range(8)]
        s_a = A.step(g, tok, st, e1)
        cd2 = A.candidates(s_a, tok, eq)
        s_b = A.step(g, tok, s_a, [(2, 3, int(cd2[2]["codes"][b, 3, 1])) for b in range(8)])
        s_c = A.state_feats(g, tok, f["pkv"], f["prefix_h"], A.codes_of(s_b))
        checks.setdefault("path_independent", True)
        checks["path_independent"] &= bool(torch.equal(s_b["zhat"], s_c["zhat"]))
        checks.setdefault("stop_noop", True)
        checks["stop_noop"] &= A.step(g, tok, st, [None] * 8) is st
        dl.check(f"p2 group {s}")
    checks["phase1_reproduced_rows"] = n_rep
    checks["phase1_max_abs_diff_motion"] = maxd_m
    checks["phase1_max_abs_diff_identity"] = maxd_i
    # timing (ms per video, batch 32)
    I = ctx_inputs(tok, pool, np.arange(32), dev)
    net = A.ValueNet(tok.vq.lens).to(dev).eval()
    tm = {}

    def timeit(fn, reps=3):
        fn(); sync(); t = time.time()
        for _ in range(reps):
            fn()
        sync()
        return round(1000 * (time.time() - t) / reps / 32, 3)
    torch.manual_seed(1)
    f = C.draft_feats(g, tok, I["z_ctx"], fine_levels=A.FINE)
    tm["native_draft"] = timeit(lambda: C.draft_ll(g, tok, I["z_ctx"]))
    tm["transition_state_feats"] = timeit(lambda: A.state_feats(g, tok, f["pkv"], f["prefix_h"], A.codes_of(f)))
    tm["rerun_levels3to7"] = timeit(lambda: C.rerun(g, tok, A.codes_of(f), f["pkv"]))
    tm["value_forward_all_actions"] = timeit(lambda: A.pol_learned(f, tok, eq, net, "cross", forced=True))
    tm["decode"] = timeit(lambda: tok.decode_latent(f["zhat"].float()))
    res["checks"], res["ms_per_video"] = checks, tm
    ok = (checks["state_equals_draft"] and checks["step_equals_rerun"] and checks["path_independent"] and checks["stop_noop"]
          and maxd_m <= 1e-4 and maxd_i <= 1e-4)
    res["gate_P2"] = bool(ok)
    if not ok:
        res["status_note"] = "P2 failed"
        raise GateFailed("P2 failed")


class GateFailed(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def collect_group(g, tok, eq, nets, pool, ii, gidx, dev):
    I = ctx_inputs(tok, pool, ii, dev)
    b = len(ii)
    torch.manual_seed(8_000_000 + int(ii[0]))
    f = C.draft_feats(g, tok, I["z_ctx"], fine_levels=A.FINE)
    pre = gidx % 2 == 1
    if pre:
        gen = torch.Generator().manual_seed(8_500_000 + int(ii[0]))
        for _ in range(2):
            f = A.step(g, tok, f, A.pol_random(f, tok, eq, gen))
    base = decode_score(tok, nets, f["zhat"], I)
    off, _ = A.offsets(tok.vq.lens)
    cd = A.candidates(f, tok, eq)
    codes_all, _, feats_all, level, cell = A.flat_cands(cd, tok.vq.lens)
    sel = np.zeros((b, 8), np.int64)
    for c in range(b):
        rng = np.random.default_rng(9_000_000 + int(ii[c]))
        cs = [off[k] + int(x) for k in C.COARSE for x in rng.choice(tok.vq.lens[k], U.POS_PER_LEVEL[k], replace=False)]
        sel[c] = cs
    selt = torch.from_numpy(sel).to(dev)
    cand = codes_all.gather(1, selt[..., None].expand(-1, -1, A.NCAND))            # (b,8,4)
    feats = feats_all.gather(1, selt[..., None, None].expand(-1, -1, A.NCAND, 4))
    cur = A.codes_of(f)
    edits = [(c, i, j) for c in range(b) for i in range(8) for j in range(A.NCAND)]
    M = dict(motion=[], identity=[], psnr=[], traj=[])
    for s in range(0, len(edits), 128):
        part = edits[s:s + 128]
        ci = torch.tensor([e[0] for e in part], device=dev)
        codes = [cur[k][ci].clone() for k in C.COARSE]
        for r, (c, i, j) in enumerate(part):
            gc = int(sel[c, i])
            codes[int(level[gc])][r, int(cell[gc])] = cand[c, i, j]
        z = C.rerun(g, tok, codes, [(a[ci], bb[ci]) for a, bb in f["pkv"]])
        sc = decode_score(tok, nets, z, I, ci.cpu())
        for k_ in M:
            M[k_].append(sc[k_])
    M = {k_: np.concatenate(v).reshape((b, 8, A.NCAND) + np.concatenate(v).shape[1:]) for k_, v in M.items()}
    feat = A.strip(f)
    return dict(feat={k_: (v.half().cpu() if torch.is_tensor(v) else {kk: vv.half().cpu() for kk, vv in v.items()}) for k_, v in feat.items()},
                sel=sel, cand=cand.cpu().numpy(), cfeats=feats.cpu().numpy().astype(np.float32), pre=np.full(b, pre), ctx=ii,
                base=base, M=M)


def stage_profile(dev, dl, res):
    tok, g = load_frozen(dev)
    eq = make_eq(tok, {int(k): v for k, v in json.load(open(os.path.join(R, "selfcorr_gates.json")))["tau"].items()})
    nets = U.load_probe()
    pool = SD.det_pool("train")
    load = time.time() - T_START
    ts, outs = [], []
    for gi in (0, 1):
        sync(); t = time.time()
        outs.append(collect_group(g, tok, eq, nets, pool, np.arange(gi * 8, gi * 8 + 8), gi, dev))
        sync(); ts.append(time.time() - t)
        dl.check(f"profile collect {gi}")
    spg = float(np.mean(ts))
    proj = {n: round((load + spg * n / GROUP) / 60, 2) for n in N_CHOICES}
    nc = next((n for n in N_CHOICES if proj[n] <= COLLECT_MIN), None)
    if nc is None:
        raise GateFailed(f"collection does not fit: {proj}")
    # training step time (both models), on the profile data with placeholder rewards
    feats = cat_feats([o["feat"] for o in outs])
    sel = np.concatenate([o["sel"] for o in outs]); cand = np.concatenate([o["cand"] for o in outs]); cf = np.concatenate([o["cfeats"] for o in outs])
    r = np.random.default_rng(0).normal(size=cand.shape).astype(np.float32)
    D = to_dev(feats, sel, cand, cf, r, dev)
    nets_v = make_values(tok, dev)
    sps = {}
    for name, m in nets_v.items():
        opt, sch = make_opt(m, 100)
        times = []
        for s in range(8):
            sync(); t = time.time()
            train_step(m, name, opt, sch, tok, D, np.random.default_rng(s).choice(16, 16, replace=True))
            sync(); times.append(time.time() - t)
        sps[name] = float(np.mean(times[2:])) * 2      # batch 32 vs 16 measured
    per = sum(sps.values())
    steps = next((s for s in STEP_CHOICES if s * per <= TRAIN_SEC), None)
    if steps is None:
        raise GateFailed(f"training does not fit: {per} s/step pair")
    res["choice"] = dict(n_collect=nc, projected_collect_min=proj, sec_per_group=round(spg, 2), load_sec=round(load, 1),
                         train_sec_per_step=sps, steps=steps, projected_train_min=round(steps * per / 60, 2))


def cat_feats(L):
    out = dict(prefix_h=torch.cat([x["prefix_h"] for x in L]))
    for key in ("h", "vec", "stats"):
        out[key] = {k: torch.cat([x[key][k] for x in L]) for k in L[0][key]}
    return out


def to_dev(feats, sel, cand, cf, r, dev):
    return dict(f={"prefix_h": feats["prefix_h"].to(dev), **{key: {k: v.to(dev) for k, v in feats[key].items()} for key in ("h", "vec", "stats")}},
                sel=torch.from_numpy(sel).to(dev), cand=torch.from_numpy(cand).to(dev), cf=torch.from_numpy(cf).to(dev),
                r=torch.from_numpy(r).to(dev))


def make_values(tok, dev):
    torch.manual_seed(0)
    a = A.ValueNet(tok.vq.lens).to(dev)
    b = A.ValueNet(tok.vq.lens).to(dev)
    b.load_state_dict(a.state_dict())
    return dict(cross=a, blind=b)


def batch_f(D, idx):
    t = torch.as_tensor(idx, device=D["sel"].device)
    f = D["f"]
    return {"prefix_h": f["prefix_h"][t], **{key: {k: v[t] for k, v in f[key].items()} for key in ("h", "vec", "stats")}}, t


def cand_vec(tok, sel, cand):
    lv, _ = A.cell_index(tok.vq.lens)
    lv = lv.to(sel.device)[sel]                                                 # (B,8)
    out = torch.zeros(cand.shape + (tok.vq.d,), device=sel.device)
    for k in C.COARSE:
        m = lv == k
        out[m] = tok.vq.cb(k)[cand[m]].float()
    return out


def predict(m, mode, tok, D, idx):
    f, t = batch_f(D, idx)
    H = m.hidden(f, mode)
    Hs = H.gather(1, D["sel"][t][..., None].expand(-1, -1, H.shape[-1]))
    return m.q(Hs, cand_vec(tok, D["sel"][t], D["cand"][t]), D["cf"][t]), t


def train_step(m, mode, opt, sch, tok, D, idx):
    m.train()
    q, t = predict(m, mode, tok, D, idx)
    loss = Fn.huber_loss(q, D["r"][t], delta=1.0)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step(); sch.step()
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite loss")
    return loss.item()


def load_profile():
    p2 = os.path.join(R, "adaptive_profile2.json")
    prof = json.load(open(p2 if os.path.exists(p2) else os.path.join(R, "adaptive_profile.json")))
    assert prof["status"] == "complete", "profile not complete"
    return prof


def stage_collect(dev, dl, res):
    prof = load_profile()
    n = prof["choice"]["n_collect"]
    tok, g = load_frozen(dev)
    eq = make_eq(tok, {int(k): v for k, v in json.load(open(os.path.join(R, "selfcorr_gates.json")))["tau"].items()})
    nets = U.load_probe()
    pool = SD.det_pool("train")
    outs = []
    res["target_contexts"] = int(n)
    for gi, s in enumerate(range(0, n, GROUP)):
        if time.time() > dl.t - 45:          # amendment 3: keep the completed groups, leave time to save them
            res["truncated_at_deadline"] = True
            break
        outs.append(collect_group(g, tok, eq, nets, pool, np.arange(s, s + GROUP), gi, dev))
        dl.check(f"collect group {gi}")
    n = len(outs) * GROUP
    if n < 512:
        raise GateFailed(f"only {n} contexts collected (< 512)")
    os.makedirs(RUNS, exist_ok=True)
    torch.save(cat_feats([o["feat"] for o in outs]), FEAT)
    cc = lambda key: np.concatenate([o[key] for o in outs])
    np.savez_compressed(RAW, sel=cc("sel"), cand=cc("cand"), cfeats=cc("cfeats"), pre=cc("pre"), ctx=cc("ctx"),
                        ctx_pos=pool["pos"][:n, SD.CTX - 1], true_pos=pool["pos"][:n, SD.CTX:],
                        **{f"b_{k}": np.concatenate([o["base"][k] for o in outs]) for k in ("motion", "identity", "psnr", "traj")},
                        **{f"m_{k}": np.concatenate([o["M"][k] for o in outs]) for k in ("motion", "identity", "psnr", "traj")})
    res["n_contexts"], res["n_edits"] = int(n), int(n * 8 * A.NCAND)
    res["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)


def stage_collect_cpu():
    if os.path.exists(REW):
        print("exists", REW); sys.exit(2)
    z = np.load(RAW)
    t0 = time.time()
    n = len(z["ctx"])
    vb = U.validity(z["b_traj"], z["ctx_pos"])
    mt = z["m_traj"].reshape(-1, 10, 2, 2)
    vm = U.validity(mt, np.repeat(z["ctx_pos"], 8 * A.NCAND, 0)).reshape(n, 8, A.NCAND)
    dm = z["m_motion"] - z["b_motion"][:, None, None]
    did = z["m_identity"] - z["b_identity"][:, None, None]
    dval = vm - vb[:, None, None]
    r = -dm + W_ID * did - W_VAL * dval
    ben = (dm <= U.BEN_DM) & (did >= 0)
    harm = (dm >= U.HARM_DM) | (did <= U.HARM_DID)
    np.savez_compressed(REW, r=r.astype(np.float32), dm=dm, did=did, dval=dval, ben=ben, harm=harm, vb=vb)
    pre = z["pre"]
    s = dict(n_contexts=int(n), validity_sec=round(time.time() - t0, 1),
             reward=dict(mean=round(float(r.mean()), 4), q=[round(float(x), 3) for x in np.percentile(r, [5, 25, 50, 75, 95])]),
             beneficial=round(float(ben.mean()), 4), harmful=round(float(harm.mean()), 4),
             beneficial_draft_states=round(float(ben[~pre].mean()), 4), beneficial_pre_edited_states=round(float(ben[pre].mean()), 4),
             mean_dm=round(float(dm.mean()), 4), mean_did=round(float(did.mean()), 4), mean_dval=round(float(dval.mean()), 4),
             base_motion=round(float(z["b_motion"].mean()), 4), base_validity=round(float(vb.mean()), 4))
    dump(s, "adaptive_collect_cpu.json")
    print(json.dumps(s, indent=1))


def stage_train(dev, dl, res):
    prof = load_profile()
    steps = prof["choice"]["steps"]
    tok, _ = load_frozen(dev)
    feats = torch.load(FEAT)
    z, w = np.load(RAW), np.load(REW)
    n = len(z["ctx"])
    D = to_dev(feats, z["sel"], z["cand"], z["cfeats"], w["r"], dev)
    ngr = n // GROUP
    held = np.arange((ngr - ngr // 8) * GROUP, n)
    trn = np.arange(0, (ngr - ngr // 8) * GROUP)
    models = make_values(tok, dev)
    rng = np.random.default_rng(11)
    log = {k: [] for k in models}
    for name, m in models.items():
        opt, sch = make_opt(m, steps)
        for s in range(1, steps + 1):
            loss = train_step(m, name, opt, sch, tok, D, rng.choice(trn, 32, replace=False))
            if s % 100 == 0 or s == 1:
                log[name].append((s, round(loss, 4)))
                dl.check(f"train {name} {s}")
        torch.save(dict(state=m.state_dict(), steps=steps), os.path.join(RUNS, f"adaptive_value_{name}.pt"))
    # held-out validation (gate V)
    ben, rr = w["ben"][held].reshape(-1), w["r"][held].reshape(-1)
    out = {}
    for name, m in models.items():
        m.eval()
        with torch.no_grad():
            q = torch.cat([predict(m, name, tok, D, held[i:i + 64])[0] for i in range(0, len(held), 64)]).cpu().numpy().reshape(-1)
        out[name] = dict(auroc_beneficial=U.auroc_or_none(q, ben), spearman_reward=U.spearman(q, rr),
                         heldout_huber=round(float(Fn.huber_loss(torch.from_numpy(q), torch.from_numpy(rr)).item()), 4))
    cf = z["cfeats"][held]                                     # (h,8,4,4): logp, logratio, j, D/10
    st = feats["stats"]
    lv, cl = A.cell_index(tok.vq.lens)
    sel = z["sel"][held]
    ent = np.zeros(sel.shape, np.float32); pcur = np.zeros(sel.shape, np.float32)
    for k in C.COARSE:
        S = st[k][torch.from_numpy(held)].float().numpy()
        m_ = lv.numpy()[sel] == k
        ent[m_] = S[np.nonzero(m_)[0], cl.numpy()[sel][m_], 0]
        pcur[m_] = S[np.nonzero(m_)[0], cl.numpy()[sel][m_], 2]
    rep = lambda a: np.repeat(a[..., None], A.NCAND, -1).reshape(-1)
    uni = {"entropy": rep(ent), "one_minus_p_current": rep(1 - pcur), "log_p_cand_over_p_current": cf[..., 1].reshape(-1),
           "p_cand": np.exp(cf[..., 0]).reshape(-1), "neg_rank": -cf[..., 2].reshape(-1), "edit_size": cf[..., 3].reshape(-1)}
    uni_a = {k: U.auroc_or_none(v, ben) for k, v in uni.items()}
    best_uni = max(v for v in uni_a.values() if v is not None)
    passed = {nm: bool(o["auroc_beneficial"] is not None and o["auroc_beneficial"] >= 0.68 and o["auroc_beneficial"] >= best_uni + 0.03) for nm, o in out.items()}
    res["train"] = dict(steps=steps, n_train_contexts=len(trn), n_heldout_contexts=len(held), log=log)
    res["gate_V"] = dict(models=out, univariate_auroc=uni_a, best_univariate=best_uni, passed=passed, ok=any(passed.values()),
                         heldout_beneficial_rate=round(float(ben.mean()), 4))
    if not res["gate_V"]["ok"]:
        raise GateFailed("gate V failed: no value model identifies beneficial edits well enough")


# ---------------------------------------------------------------------------------------------------------------------------------
ARMS = ("A0", "A1", "A2", "A3", "A4", "A5", "A5f", "A6", "A7")


@torch.no_grad()
def run_arm(arm, g, tok, eq, f0, models, gen):
    f, used = f0, np.zeros(len(f0["zhat"]), int)
    if arm == "A0":
        return f0, used
    if arm == "A6":
        return A.state_feats(g, tok, f0["pkv"], f0["prefix_h"], [f0["logits"][k].argmax(-1) for k in C.COARSE]), used + 36
    done = np.zeros(len(used), bool)
    off, ncell = A.offsets(tok.vq.lens)
    edited = torch.zeros(len(used), ncell, dtype=torch.bool)       # a cell is edited at most once per video (all sequential arms)
    for _ in range(BUDGET):
        if arm == "A1":
            e = A.pol_fixed(f, tok, edited)
        elif arm == "A2":
            e = A.pol_random(f, tok, eq, gen, edited)
        elif arm == "A3":
            e = A.pol_conf(f, tok, edited)
        else:
            e = A.pol_learned(f, tok, eq, models["blind" if arm == "A4" else "cross"], "blind" if arm == "A4" else "cross",
                              forced=arm == "A5f", edited=edited)
        e = [None if done[b] else e[b] for b in range(len(e))]
        for b, x in enumerate(e):
            if x is None:
                done[b] = True
            else:
                used[b] += 1
                edited[b, off[x[0]] + x[1]] = True
        f = A.step(g, tok, f, e)
    return f, used


def stage_eval(dev, dl, res):
    tr = json.load(open(os.path.join(R, "adaptive_train.json")))
    assert tr["status"] == "complete" and tr["gate_V"]["ok"], "gate V not passed"
    tok, g = load_frozen(dev)
    eq = make_eq(tok, {int(k): v for k, v in json.load(open(os.path.join(R, "selfcorr_gates.json")))["tau"].items()})
    nets = U.load_probe()
    models = {}
    for nm in ("cross", "blind"):
        m = A.ValueNet(tok.vq.lens).to(dev)
        m.load_state_dict(torch.load(os.path.join(RUNS, f"adaptive_value_{nm}.pt"))["state"]); models[nm] = m.eval()
    pool = SD.det_pool("adeval")
    n = len(pool["pos"])
    S = {a: dict(motion=[], identity=[], psnr=[], traj=[], used=[]) for a in ARMS}
    T = {a: 0.0 for a in ARMS}
    N7 = None
    for s in range(0, n, 32):
        ii = np.arange(s, s + 32)
        I = ctx_inputs(tok, pool, ii, dev)
        sync(); t = time.time()
        torch.manual_seed(31_415_000 + int(ii[0]))
        f0 = C.draft_feats(g, tok, I["z_ctx"], fine_levels=A.FINE)
        sync(); t_draft = time.time() - t
        for arm in ARMS:
            if arm == "A7":
                continue
            sync(); t = time.time()
            f, used = run_arm(arm, g, tok, eq, f0, models, torch.Generator().manual_seed(77 + int(ii[0])))
            fr_z = f["zhat"]
            tok.decode_latent(fr_z.float()); sync()
            T[arm] += time.time() - t + t_draft
            sc = decode_score(tok, nets, fr_z, I)
            for k in ("motion", "identity", "psnr", "traj"):
                S[arm][k].append(sc[k])
            S[arm]["used"].append(used)
        # A7: best-of-N native drafts by NCM coarse log-likelihood; N fixed on the first batch from measured times
        if N7 is None:
            sync(); t = time.time()
            torch.manual_seed(31_415_000 + int(ii[0])); C.draft_ll(g, tok, I["z_ctx"]); sync()
            t_ll = time.time() - t
            t_dec = 0.0
            sync(); t = time.time(); tok.decode_latent(f0["zhat"].float()); sync(); t_dec = time.time() - t
            N7 = next((N for N in (2, 3, 4, 6) if N * t_ll + t_dec >= T["A5"]), 6)
            res["A7_N_rule"] = dict(t_draft_ll=round(t_ll, 4), t_decode=round(t_dec, 4), t_A5_first_batch=round(T["A5"], 4), N=N7)
        sync(); t = time.time()
        zs, lls = [], []
        for r in range(N7):
            torch.manual_seed(31_415_000 + int(ii[0]) + 500_000 * r)
            z_r, ll_r = C.draft_ll(g, tok, I["z_ctx"])
            zs.append(z_r); lls.append(ll_r)
        best = torch.stack(lls, 1).argmax(1)
        z7 = torch.stack(zs, 1)[torch.arange(32, device=dev), best]
        tok.decode_latent(z7.float()); sync()
        T["A7"] += time.time() - t
        sc = decode_score(tok, nets, z7, I)
        for k in ("motion", "identity", "psnr", "traj"):
            S["A7"][k].append(sc[k])
        S["A7"]["used"].append(np.full(32, N7))
        res["A7_draft0_is_shared_draft"] = res.get("A7_draft0_is_shared_draft", True) and bool(torch.equal(zs[0], f0["zhat"]))
        dl.check(f"eval batch {s}")
    np.savez_compressed(EVRAW, ctx_pos=pool["pos"][:n, SD.CTX - 1],
                        **{f"{a}_{k}": np.concatenate(v[k]) for a, v in S.items() for k in v})
    res["ms_per_video"] = {a: round(1000 * t / n, 3) for a, t in T.items()}
    res["n_contexts"] = n
    res["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)


def stage_eval_cpu():
    if os.path.exists(os.path.join(R, "adaptive_final.json")):
        print("exists"); sys.exit(2)
    z = np.load(EVRAW)
    ev = json.load(open(os.path.join(R, "adaptive_eval.json")))
    S = {}
    for a in ARMS:
        S[a] = dict(motion=z[f"{a}_motion"], identity=z[f"{a}_identity"], psnr=z[f"{a}_psnr"], validity=U.validity(z[f"{a}_traj"], z["ctx_pos"]),
                    used=z[f"{a}_used"])
        S[a]["reward_like"] = -S[a]["motion"] + W_ID * S[a]["identity"] - W_VAL * S[a]["validity"]
    keys = ("motion", "identity", "validity", "psnr", "reward_like")
    pr = lambda a, b: {m: boot(S[a][m] - S[b][m]) for m in keys}
    P = {f"{a}-{b}": pr(a, b) for a, b in (("A5", "A0"), ("A5", "A1"), ("A5", "A2"), ("A5", "A3"), ("A5", "A6"), ("A5", "A7"), ("A5", "A4"),
                                           ("A5f", "A0"), ("A5f", "A5"), ("A4", "A0"), ("A1", "A0"), ("A2", "A0"), ("A3", "A0"), ("A6", "A0"), ("A7", "A0"))}
    hi = lambda p, m: P[p][m][2]
    lo = lambda p, m: P[p][m][1]
    F1 = hi("A5-A0", "motion") < 0 and lo("A5-A0", "identity") >= -0.01 and hi("A5-A0", "validity") <= 0.10
    F2 = all(hi(f"A5-{b}", "motion") < 0 for b in ("A1", "A2", "A3", "A6"))
    F3 = hi("A5-A7", "motion") < 0
    F4 = hi("A5-A4", "motion") < 0
    if F1 and F2 and F3:
        verdict = "learned coarse-revision scheduling beats fixed generation at matched compute (narrow pilot)" + ("; fine-to-coarse feedback contributes" if F4 else "; fine-to-coarse feedback NOT shown")
    else:
        verdict = "not supported (see criteria)"
    out = dict(rows={a: {m: round(float(np.mean(S[a][m])), 4) for m in keys + ("used",)} for a in ARMS}, pairs=P,
               criteria=dict(F1=bool(F1), F2=bool(F2), F3=bool(F3), F4=bool(F4)), verdict=verdict, ms_per_video=ev["ms_per_video"],
               A7_N_rule=ev.get("A7_N_rule"))
    dump(out, "adaptive_final.json")
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------
def main_gpu(st):
    absorb_markers()
    out = os.path.join(R, f"adaptive_{st}.json")
    if os.path.exists(out):
        print("exists:", out); sys.exit(2)
    left = min(CAP[st], TOTAL_MIN - spent_min())
    if left <= 0.3:
        print("budget exhausted"); sys.exit(2)
    dl = DL(T_START + (left - 0.2) * 60, st)
    dev = setup_gpu()
    res = dict(stage=st, status="running", label="adaptive coarse-revision scheduling (DESIGN_adaptive.md; narrow pilot)")
    code = 0
    try:
        dl.check("start")
        dict(p2=stage_p2, profile=stage_profile, profile2=stage_profile, collect=stage_collect, train=stage_train, eval=stage_eval)[st](dev, dl, res)
        res["status"] = "complete"
    except GateFailed as e:
        res["status"], res["gate_failed"] = "gate_failed", str(e); code = 4
    except TimeoutError as e:
        res["status"], res["stopped"] = "incomplete_time", str(e); code = 3
    except Exception as e:
        res["status"], res["error"], res["traceback"] = "incomplete_error", repr(e), traceback.format_exc(); code = 1
    finally:
        sec = time.time() - T_START
        res["gpu_sec"] = round(sec, 1)
        try:
            res.setdefault("peak_gib", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        except Exception:
            pass
        dump(res, f"adaptive_{st}.json" if res["status"] in ("complete", "gate_failed") else time.strftime(f"adaptive_{st}_partial_%Y%m%d_%H%M%S.json"))
        ledger(f"adaptive_{st}", sec)
        try:
            os.remove(marker())
        except OSError:
            pass
    print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=1, default=str)[:12000])
    if "traceback" in res:
        print(res["traceback"])
    print("status", res["status"], "| adaptive+diag_util GPU minutes:", round(spent_min(), 2))
    sys.exit(code)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("p2", "profile", "profile2", "collect", "collect_cpu", "train", "eval", "eval_cpu"))
    st = ap.parse_args().stage
    if st == "collect_cpu":
        stage_collect_cpu()
    elif st == "eval_cpu":
        stage_eval_cpu()
    else:
        main_gpu(st)
