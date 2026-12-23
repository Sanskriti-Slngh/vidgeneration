"""Self-correction pilot runner (DESIGN_selfcorr.md). Stages, each a separate process, each refusing to overwrite its results:
  gates    P0 technical checks (GPU), tau statistics (training pool), P1 label validation (DEV pool; on failure: results saved with
           status 'gate_failed' and the stage stops before profiling), profile (training step time -> step count; evaluation batch size)
  overfit  P2 learnability: 64 training contexts, both correctors, detection + replacement + decoded improvement
  train    both correctors on the same on-policy drafts (training pool only)
  eval     FINAL pool (touched only here, only after train completed and the gates passed): all arms, criteria S1-S5, verdict
Budget: all 'selfcorr_*' ledger entries together <= 20 GPU min. A running stage writes a heartbeat marker; a run killed from outside
leaves its marker, and spent_min() charges it (last heartbeat - start + 30 s) until it is entered in the ledger.
A stopped / failed stage writes results/selfcorr_<stage>_partial_<time>.json with its status, never the final file.
Metric notes (disclosed): probe identity is blind to identity SWAPS (audit_identity_swap.json: 0.974 true vs 0.981 swapped); motion
tracking is anchored to the OBSERVED last context frame (located positions there, digit order from that frame's state), not to the
true future; the older ground-truth-initialised tracking is reported as motion_gtinit.
usage: timeout -s KILL <sec> python sc_run.py --stage gates|overfit|train|eval
"""
import argparse, glob, json, math, os, sys, time, traceback

T_START = time.time()

import numpy as np
import torch

import paths
from util import dump, ledger, setup_gpu
from train_gen import load_tok
from revise import load_rev, RANDOM
from probe import load_probe, locate, track, identity
from eval_bidir import TOK, A0P
import sc_core as C
import sc_data as SD

TOTAL_MIN = 20.0
STAGE_MIN = dict(gates=3.0, overfit=2.5, train=11.5, eval=3.5)
TRAIN_MAX_MIN = 10.0            # steps = min(MAX_STEPS, floor(TRAIN_MAX_MIN*60 / sec_per_step))
MAX_STEPS, MIN_STEPS = 3000, 1000
EVAL_BS_CHOICES, EVAL_MEM_GIB = (256, 128, 64, 32), 16.0
CFG = dict(batch=32, lr=3e-4, warmup=100, lr_floor=0.1, wd=0.05, clip=1.0, alpha=2.0, thr=0.5, layers=3, width=256, heads=4,
           tau_quantile=0.9, n_tau=1024, init_seed=0, data_seed=7, overfit_steps=300, overfit_n=64)
R = paths.RESULTS
RUNS = os.path.join(paths.HERE, "runs")


class GateFailed(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------------------------
# budget: ledger + heartbeat markers of runs that ended without writing the ledger (external kill)
def marker_path(stage):
    return os.path.join(R, f"selfcorr_running_{stage}_{int(T_START)}.json")


def spent_min(exclude=None):
    p = os.path.join(R, "gpu_ledger.json")
    rows = json.load(open(p)) if os.path.exists(p) else []
    sec = sum(r["gpu_sec"] for r in rows if r["name"].startswith("selfcorr"))
    for mk in glob.glob(os.path.join(R, "selfcorr_running_*.json")):
        if mk == exclude:
            continue
        try:
            m = json.load(open(mk))
            sec += m["last"] - m["start"] + 30.0
        except Exception:
            sec += STAGE_MIN.get(os.path.basename(mk).split("_")[2], 3.0) * 60   # unreadable marker: charge the stage cap
    return sec / 60


def absorb_stale_markers():
    """Markers left by runs that were killed from outside: charge them to the ledger (last heartbeat - start + 30 s) and remove them."""
    out = []
    for mk in glob.glob(os.path.join(R, "selfcorr_running_*.json")):
        try:
            m = json.load(open(mk))
            sec, name = m["last"] - m["start"] + 30.0, f"selfcorr_{m['stage']}_killed"
        except Exception:
            sec, name = STAGE_MIN.get(os.path.basename(mk).split("_")[2], 3.0) * 60, "selfcorr_unreadable_marker"
        ledger(name, sec)
        os.remove(mk)
        out.append((name, round(sec, 1)))
    return out


def heartbeat(stage, where):
    mk = marker_path(stage)
    json.dump(dict(stage=stage, start=T_START, last=time.time(), where=where), open(mk + ".tmp", "w"))
    os.replace(mk + ".tmp", mk)


def rjson(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


class Deadline:
    def __init__(self, t, stage):
        self.t, self.stage = t, stage

    def check(self, where):
        heartbeat(self.stage, where)
        if time.time() > self.t:
            raise TimeoutError(f"time limit at {where}")


# ---------------------------------------------------------------------------------------------------------------------------------
def load_frozen(dev):
    tok = load_tok(TOK, dev)
    g, _ = load_rev(A0P, tok, dev, init_only=True)
    g.eval().requires_grad_(False)
    return tok, g


def make_eq(tok, tau=None):
    return C.Equiv(tok, tau)


def score_frames(fr, fut, pos, labels, nets, ctx_frame, ctx_pos):
    """fr (n,k,10,64,64) cpu. Motion: positions located in the OBSERVED last context frame are prepended and the digit order is anchored
    there (ctx_pos = that frame's state), then dropped; error against the true future positions. Returns per-context arrays."""
    net, loc = nets
    n, k, T = fr.shape[:3]
    flat = fr.reshape(-1, 64, 64)
    lp = locate(loc, flat).view(n, k, T, 2, 2)
    lc = locate(loc, ctx_frame).view(n, 1, 1, 2, 2).expand(-1, k, -1, -1, -1)
    seq = torch.cat([lc, lp], 2).reshape(n * k, T + 1, 2, 2)
    p = track(seq, ctx_pos[:, None].expand(-1, k, -1, -1).reshape(-1, 2, 2))[:, 1:].reshape(n, k, T, 2, 2)
    err = (p - pos[:, None]).norm(dim=-1)
    p_gt = track(lp.reshape(n * k, T, 2, 2), pos[:, None, 0].expand(-1, k, -1, -1).reshape(-1, 2, 2)).view(n, k, T, 2, 2)
    err_gt = (p_gt - pos[:, None]).norm(dim=-1)
    ident = identity(net, flat, labels[:, None, None].expand(-1, k, T, -1).reshape(-1, 2)).view(n, k, T)
    mse = (fr - fut[:, None]).pow(2).mean((2, 3, 4))
    return dict(identity=ident.mean((1, 2)).numpy(), motion=err.mean((1, 2, 3)).numpy(), within2=(err <= 2).float().mean((1, 2, 3)).numpy(),
                motion_gtinit=err_gt.mean((1, 2, 3)).numpy(), psnr=(10 * torch.log10(1 / mse.clamp_min(1e-10))).mean(1).numpy())


def boot(d, B=2000, seed=0):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return None
    m = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return [round(float(d.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


@torch.no_grad()
def decode_codes(g, tok, codes, f):
    return tok.decode_latent(C.rerun(g, tok, codes, f["pkv"]).float()).clamp(0, 1).cpu()


def drawn_of(f):
    return [f["codes"][k] for k in C.COARSE]


def put(base, mask, repl):
    return [torch.where(mask[k], repl[k], base[k]) for k in C.COARSE]


def trans_rows(arm_codes, drawn, T, eq, flags=None):
    """Per level: boolean transition tensors (cc, ci, ic, ii, changed, sem_changed[, flagged, flagged_err])."""
    out = []
    for k in C.COARSE:
        tr = C.transitions(k, drawn[k], arm_codes[k], T[k], eq, None if flags is None else flags[k])
        if flags is not None:
            tr["flagged_err"] = tr["flagged"] & (tr["ic"] | tr["ii"])
        out.append({kk: v.cpu() for kk, v in tr.items()})
    return out


def summarize_trans(rows):
    """rows: list over drafts/chunks of trans_rows outputs -> rates per level and pooled."""
    out = {}
    for k in C.COARSE:
        out[f"L{k}"] = {kk: round(torch.cat([r[k][kk].flatten() for r in rows]).float().mean().item(), 4) for kk in rows[0][k]}
    keys = rows[0][0].keys()
    out["all"] = {kk: round(torch.cat([r[k][kk].flatten() for r in rows for k in C.COARSE]).float().mean().item(), 4) for kk in keys}
    a = out["all"]
    a["c_to_i_of_correct"] = round(a["ci"] / max(a["cc"] + a["ci"], 1e-9), 4)
    a["i_to_c_of_incorrect"] = round(a["ic"] / max(a["ic"] + a["ii"], 1e-9), 4)
    if "flagged_err" in a:
        a["replacement_acc_on_flagged_errors"] = round(a["ic"] / max(a["flagged_err"], 1e-9), 4)
    return out


def net_per_video(tr):
    return sum(tr[k]["ic"].sum(1).float() - tr[k]["ci"].sum(1).float() for k in C.COARSE).numpy()


def chunks(n, bs):
    return [np.arange(i, min(i + bs, n)) for i in range(0, n, bs)]


# ---------------------------------------------------------------------------------------------------------------------------------
def stage_gates(dev, dl, res):
    tok, g = load_frozen(dev)
    train = SD.det_pool("train")
    res["pools"] = dict(train=dict(n=len(train["pos"]), share=train["share"], drawn=train["n_drawn"]))
    # P0 technical
    x = SD.render_batch(train, np.arange(16), dev)
    z_ctx = tok.encode_latent(x[:, :5])
    torch.manual_seed(11)
    ref, info = g.generate_rev(tok, z_ctx, "off")
    torch.manual_seed(11)
    f = C.draft_feats(g, tok, z_ctx)
    torch.manual_seed(11)
    cc, _, _ = C.draft_coarse(g, tok, z_ctx)
    torch.manual_seed(11)
    zl, _ = C.draft_ll(g, tok, z_ctx)
    torch.manual_seed(11)
    _, znat = g.generate(tok, z_ctx, random_levels=list(RANDOM))
    rr = C.rerun(g, tok, drawn_of(f), f["pkv"])
    m = C.Corrector(tok.vq.lens, layers=CFG["layers"], W=CFG["width"], heads=CFG["heads"]).to(dev)
    f2 = dict(f, h=dict(f["h"]), vec=dict(f["vec"]))
    for k in m.fine_levels:
        f2["h"][k] = f["h"][k] + torch.randn_like(f["h"][k]); f2["vec"][k] = f["vec"][k] + torch.randn_like(f["vec"][k])
    with torch.no_grad():
        db = max((m(f, "blind")[0][k] - m(f2, "blind")[0][k]).abs().max().item() for k in C.COARSE)
    eq = make_eq(tok)
    p0 = dict(draft_equals_generate_rev=bool(torch.equal(f["zhat"], ref)), draft_equals_native_generate=bool(torch.equal(f["zhat"], znat)),
              light_draft_equal=bool(torch.equal(zl, ref)), coarse_draft_equal=all(torch.equal(cc[k], f["codes"][k]) for k in C.COARSE),
              codes_equal=all(torch.equal(f["codes"][k], info["draft_codes"][k]) for k in C.COARSE),
              rerun_equals_draft=bool(torch.equal(rr, ref)), blind_isolation_maxdiff=db,
              equiv_finite=all(bool(torch.isfinite(eq.D[k]).all()) for k in C.COARSE))
    p0["ok"] = all(v for kk, v in p0.items() if kk != "blind_isolation_maxdiff") and db == 0.0
    res["P0"] = p0
    if not p0["ok"]:
        raise GateFailed(f"P0 failed: {p0}")
    dl.check("P0")
    # tau from 1-px shifts of training futures (half shifted in x, half in y), parents = the original true codes
    dists = [[] for _ in C.COARSE]
    for i in range(0, CFG["n_tau"], 128):
        idx = np.arange(i, i + 128)
        x = SD.render_batch(train, idx, dev)
        xs = torch.cat([SD.render_batch(train, idx[:64], dev, shift=(1, 0)), SD.render_batch(train, idx[64:], dev, shift=(0, 1))])
        d = C.shift_distances(tok, eq, tok.encode_latent(x[:, 5:]), tok.encode_latent(xs[:, 5:]))
        for k in C.COARSE:
            dists[k].append(d[k].cpu())
    tau, stats = {}, {}
    rnd = torch.Generator().manual_seed(0)
    for k in C.COARSE:
        d = torch.cat(dists[k])
        tau[k] = float(torch.quantile(d, CFG["tau_quantile"]))
        a, b = torch.randint(0, 1024, (20000,), generator=rnd), torch.randint(0, 1024, (20000,), generator=rnd)
        rp = eq.D[k].cpu()[a, b]
        stats[f"L{k}"] = dict(tau=round(tau[k], 4), n_cells=len(d), share_shift_distance_zero=round((d == 0).float().mean().item(), 4),
                              shift_quantiles={q: round(float(torch.quantile(d, q)), 4) for q in (0.5, 0.75, 0.9, 0.95)},
                              random_pair_quantiles={q: round(float(torch.quantile(rp, q)), 4) for q in (0.01, 0.05, 0.5)},
                              equivalence_class_size_mean=round(eq.D[k].le(tau[k]).float().sum(1).mean().item(), 2))
    eq.set_tau(tau)
    res["tau"] = {str(k): v for k, v in tau.items()}
    res["tau_stats"] = stats
    dl.check("tau")
    res["P1"] = p1_labels(dev, tok, g, eq, dl)
    dl.check("P1")
    if not res["P1"]["criteria"]["ok"]:
        raise GateFailed("P1 failed (see P1.criteria); stopping before the profile")
    res["profile"] = profile(dev, tok, g, eq, train, dl)
    return res


@torch.no_grad()
def p1_labels(dev, tok, g, eq, dl, K=2):
    devp = SD.det_pool("dev")
    nets = load_probe()
    n = len(devp["pos"])
    idx = np.arange(n)
    x = SD.render_batch(devp, idx, dev)
    pos, labels = SD.truth(devp, idx)
    ctx_pos = torch.from_numpy(devp["pos"][idx, SD.CTX - 1]).float()
    fut, ctxf = x[:, 5:].cpu(), x[:, 4].cpu()
    z_ctx, z_true = tok.encode_latent(x[:, :5]), tok.encode_latent(x[:, 5:])
    true = tok.vq.encode(z_true)
    arms = ("E0", "O1_rr", "O1_true", "R_correct", "R_rand", "O1_L0", "O1_L1", "O1_L2", "O2")
    frames = {a: [] for a in arms}
    rates, trs, short = [], {a: [] for a in arms}, []
    gen = torch.Generator(device=dev).manual_seed(5)
    for j in range(K):
        torch.manual_seed(86_420_000 + j)
        f = C.draft_feats(g, tok, z_ctx)
        d = drawn_of(f)
        T, E, _ = C.targets_chain(tok, z_true, d, eq, "rr")
        Tt, Et, _ = C.targets_chain(tok, z_true, d, eq, "true", true_codes=true)
        rates.append([E[k].float().mean().item() for k in C.COARSE])
        # random control: same number of ACTUAL edits as O1 (its edits = the labelled errors, all with t != drawn), among positions
        # where the target differs from the drawn code (so every pick really changes a code); the budget is always feasible here
        cand = [T[k] != d[k] for k in C.COARSE]
        bud = [C.shared_budget(E[k].sum(1), cand[k]) for k in C.COARSE]
        short.append(sum(int(b[1].sum()) for b in bud))
        rand = [C.select_matched(torch.rand(E[k].shape, device=dev, generator=gen), cand[k], bud[k][0]) for k in C.COARSE]
        codes = dict(E0=d, O1_rr=put(d, E, T), O1_true=put(d, Et, Tt), R_correct=put(d, [~e for e in E], T), R_rand=put(d, rand, T),
                     O2=[true[k] for k in C.COARSE])
        for L in C.COARSE:
            codes[f"O1_L{L}"] = put(d, [E[k] if k == L else torch.zeros_like(E[k]) for k in C.COARSE], T)
        for a in arms:
            frames[a].append(decode_codes(g, tok, codes[a], f))
            trs[a].append(trans_rows(codes[a], d, T, eq))
        dl.check(f"P1 draft {j}")
    S = {a: score_frames(torch.stack(frames[a], 1), fut, pos, labels, nets, ctxf, ctx_pos) for a in arms}
    rows = {a: {m: round(float(v.mean()), 4) for m, v in S[a].items()} for a in arms}
    pr = lambda a, b: {m: boot(S[a][m] - S[b][m]) for m in ("identity", "motion", "within2", "motion_gtinit", "psnr")}
    pairs = {f"{a}-E0": pr(a, "E0") for a in arms if a != "E0"}
    pairs["O1_rr-O1_true"] = pr("O1_rr", "O1_true")
    pairs["O1_rr-R_rand"] = pr("O1_rr", "R_rand")
    edits = {a: summarize_trans(trs[a])["all"]["changed"] for a in arms}
    base = np.mean(rates, 0).tolist()
    dm_o1, di_o1 = -pairs["O1_rr-E0"]["motion"][0], pairs["O1_rr-E0"]["identity"][0]
    dm_rc, di_rc = -pairs["R_correct-E0"]["motion"][0], pairs["R_correct-E0"]["identity"][0]
    crit = dict(
        P1a_base_error_rates_in_range=all(0.05 <= r <= 0.95 for r in base),
        P1b_oracle_selective_improves=bool((pairs["O1_rr-E0"]["motion"][0] <= -0.5 and pairs["O1_rr-E0"]["motion"][2] < 0) or
                                           (pairs["O1_rr-E0"]["identity"][0] >= 0.03 and pairs["O1_rr-E0"]["identity"][1] > 0)),
        P1c_replacing_correct_codes_unnecessary=bool(dm_rc <= 0.25 * max(dm_o1, 0) + 1e-9 and di_rc <= 0.25 * max(di_o1, 0) + 1e-9),
        P1d_labels_beat_random_positions=bool(pairs["O1_rr-R_rand"]["motion"][2] < 0))
    crit["ok"] = all(crit.values())
    return dict(n_contexts=n, k=K, base_error_rate=[round(r, 4) for r in base], rows=rows, pairs=pairs,
                transitions={a: summarize_trans(v) for a, v in trs.items()}, actual_edit_rate=edits,
                random_control_shortfall_edits=int(sum(short)), criteria=crit,
                residual_dependency_note="O1_rr - O1_true reported, not a gate; targets stay re-residualized (preregistered)")


def make_models(tok, dev, fine_levels):
    torch.manual_seed(CFG["init_seed"])
    a = C.Corrector(tok.vq.lens, layers=CFG["layers"], W=CFG["width"], heads=CFG["heads"], fine_levels=fine_levels).to(dev)
    b = C.Corrector(tok.vq.lens, layers=CFG["layers"], W=CFG["width"], heads=CFG["heads"], fine_levels=fine_levels).to(dev)
    b.load_state_dict(a.state_dict())   # identical initialization: a paired comparison
    return dict(cross=a, blind=b)


def make_opt(m, steps):
    nd = lambda n, p: p.ndim >= 2 and n not in ("pos", "tok_type")
    decay = [p for n, p in m.named_parameters() if nd(n, p)]
    other = [p for n, p in m.named_parameters() if not nd(n, p)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": CFG["wd"]}, {"params": other, "weight_decay": 0.0}], lr=CFG["lr"], betas=(0.9, 0.95))
    fl = CFG["lr_floor"]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / CFG["warmup"]) * (fl + (1 - fl) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    return opt, sch


def train_step(models, opts, tok, g, eq, pool, idx, seed, dev, w):
    x = SD.render_batch(pool, idx, dev)
    with torch.no_grad():
        z_ctx, z_true = tok.encode_latent(x[:, :5]), tok.encode_latent(x[:, 5:])
        torch.manual_seed(seed)
        f = C.draft_feats(g, tok, z_ctx, fine_levels=models["cross"].fine_levels)
        T, E, _ = C.targets_chain(tok, z_true, drawn_of(f), eq, "rr")
    logs = {}
    for name, m in models.items():
        det, rep = m(f, name)
        loss, log = C.sc_loss(det, rep, E, T, eq, w, CFG["alpha"])
        opt, sch = opts[name]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), CFG["clip"])
        opt.step(); sch.step()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss ({name})")
        logs[name] = dict(loss=round(loss.item(), 4), gnorm=round(gn.item(), 3), **{f"L{k}": {kk: round(v, 4) for kk, v in lv.items()} for k, lv in log.items()})
    return logs


def profile(dev, tok, g, eq, pool, dl, n_steps=12):
    out = {}
    for fl in (C.FINE_ALL, (3, 4, 5)):
        models = make_models(tok, dev, fl)
        opts = {k: make_opt(m, 100) for k, m in models.items()}
        w = C.level_weights(tok.vq.lens)
        rng = np.random.default_rng(1)
        torch.cuda.reset_peak_memory_stats()
        times = []
        for s in range(n_steps):
            torch.cuda.synchronize(); t = time.time()
            train_step(models, opts, tok, g, eq, pool, rng.choice(len(pool["pos"]), CFG["batch"], replace=False), 900_000 + s, dev, w)
            torch.cuda.synchronize(); times.append(time.time() - t)
        sps = float(np.mean(times[3:]))
        steps = int(min(MAX_STEPS, TRAIN_MAX_MIN * 60 // sps))
        out[str(list(fl))] = dict(sec_per_step=round(sps, 4), steps=steps, train_peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        dl.check(f"profile train {fl}")
        if steps >= MIN_STEPS:
            out["choice"] = dict(fine_levels=list(fl), steps=steps, sec_per_step=round(sps, 4))
            break
    if "choice" not in out:
        raise GateFailed(f"fewer than {MIN_STEPS} steps fit even with levels 3-5: {out}")
    # evaluation batch size: one evaluation chunk of 32 contexts x 1 draft with the chosen F block (untrained correctors)
    models = make_models(tok, dev, tuple(out["choice"]["fine_levels"]))
    for m_ in models.values():
        m_.eval()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() / 2 ** 30
    t = time.time()
    eval_contexts(dev, tok, g, eq, models, pool, np.arange(32), 1, 77_000, dl, bs=32)
    torch.cuda.synchronize()
    t32 = time.time() - t
    peak32 = torch.cuda.max_memory_allocated() / 2 ** 30
    pred = {bs: round(base + (peak32 - base) * bs / 32, 2) for bs in EVAL_BS_CHOICES}
    bs = next((b for b in EVAL_BS_CHOICES if pred[b] <= EVAL_MEM_GIB), None)
    if bs is None:
        raise GateFailed(f"no evaluation batch size fits {EVAL_MEM_GIB} GiB: {pred}")
    out["eval"] = dict(peak_gib_32=round(peak32, 2), base_gib=round(base, 2), predicted_peak_gib=pred, batch_size=bs,
                       sec_32x1=round(t32, 2), est_final_min=round(t32 * (256 / 32) * 4 / 60, 2),
                       rule=f"largest of {EVAL_BS_CHOICES} with predicted peak <= {EVAL_MEM_GIB} GiB (linear in batch size)")
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def eval_contexts(dev, tok, g, eq, models, pool, idx, K, seed0, dl, bs=64, timing=False):
    """All arms on pool[idx] x K drafts, processed in bounded chunks of bs contexts. Every arm of a context uses the same draft, so all
    statistics stay paired per context; per-context arrays are concatenated across chunks before the bootstrap."""
    nets = load_probe()
    arms = ("E0", "E1", "E2", "E3", "E3m", "E4", "E4m", "E5", "E6", "E7", "E7c", "O1", "O2")
    per = {a: [] for a in arms}           # per chunk: dict of per-context arrays (mean over drafts)
    trs = {a: [] for a in arms}
    det_data = {k: dict(e=[], cross=[], blind=[], conf=[], ent=[], ctx=[]) for k in C.COARSE}
    budget = dict(m4=0, shared=0, rows=0, rows_short=0)
    fl = models["cross"].fine_levels
    for ch in chunks(len(idx), bs):
        ii = idx[ch]
        x = SD.render_batch(pool, ii, dev)
        pos, labels = SD.truth(pool, ii)
        ctx_pos = torch.from_numpy(pool["pos"][ii, SD.CTX - 1]).float()
        fut, ctxf = x[:, 5:].cpu(), x[:, 4].cpu()
        z_ctx, z_true = tok.encode_latent(x[:, :5]), tok.encode_latent(x[:, 5:])
        true = tok.vq.encode(z_true)
        frames = {a: [] for a in arms}
        for j in range(K):
            seed = seed0 + 1000 * j + int(ii[0])            # one seed per chunk and draft; every arm of a context uses this same draft
            torch.manual_seed(seed)
            f = C.draft_feats(g, tok, z_ctx, fine_levels=fl)
            d = drawn_of(f)
            T, E, _ = C.targets_chain(tok, z_true, d, eq, "rr")
            dets, reps = {}, {}
            lc, flags = {}, {}
            for name in ("cross", "blind"):
                det, rep = models[name](f, name)
                dets[name], reps[name] = det, rep
                pairs = [C.decide(det[k], rep[k], d[k], CFG["thr"]) for k in C.COARSE]
                flags[name], lc[name] = [p[0] for p in pairs], [p[1] for p in pairs]
            amax = [f["logits"][k].argmax(-1) for k in C.COARSE]
            conf = [1 - f["stats"][k][..., 2] for k in C.COARSE]
            rc = [reps["cross"][k].argmax(-1) for k in C.COARSE]
            rb = [reps["blind"][k].argmax(-1) for k in C.COARSE]
            gc = [torch.sigmoid(dets["cross"][k]) for k in C.COARSE]
            gb = [torch.sigmoid(dets["blind"][k]) for k in C.COARSE]
            # shared FEASIBLE edit budget per video and level for every matched arm: min(E4's actual edits, each arm's candidates)
            m4 = [(lc["cross"][k] != d[k]).sum(1) for k in C.COARSE]
            cands = dict(E1=[amax[k] != d[k] for k in C.COARSE], E6=[rc[k] != d[k] for k in C.COARSE],
                         E3m=[rb[k] != d[k] for k in C.COARSE], E4m=[rc[k] != d[k] for k in C.COARSE])
            bud = [C.shared_budget(m4[k], *[cands[a][k] for a in cands])[0] for k in C.COARSE]
            for k in C.COARSE:
                budget["m4"] += int(m4[k].sum()); budget["shared"] += int(bud[k].sum())
                budget["rows"] += len(m4[k]); budget["rows_short"] += int((bud[k] < m4[k]).sum())
            sel = dict(E1=[C.select_matched(conf[k], cands["E1"][k], bud[k]) for k in C.COARSE],
                       E6=[C.select_matched(conf[k], cands["E6"][k], bud[k]) for k in C.COARSE],
                       E3m=[C.select_matched(gb[k], cands["E3m"][k], bud[k]) for k in C.COARSE],
                       E4m=[C.select_matched(gc[k], cands["E4m"][k], bud[k]) for k in C.COARSE])
            codes = dict(E0=d, E1=put(d, sel["E1"], amax), E2=amax, E3=lc["blind"], E3m=put(d, sel["E3m"], rb), E4=lc["cross"],
                         E4m=put(d, sel["E4m"], rc), E5=put(d, flags["cross"], amax), E6=put(d, sel["E6"], rc), O1=put(d, E, T),
                         O2=[true[k] for k in C.COARSE])
            arm_flags = dict(E1=sel["E1"], E2=[torch.ones_like(e) for e in E], E3=flags["blind"], E3m=sel["E3m"], E4=flags["cross"],
                             E4m=sel["E4m"], E5=flags["cross"], E6=sel["E6"], O1=E, O2=[torch.ones_like(e) for e in E])
            for a in ("E1", "E3m", "E4m", "E6"):     # matched arms make exactly the shared number of actual edits
                for k in C.COARSE:
                    assert torch.equal((codes[a][k] != d[k]).sum(1), bud[k]), (a, k)
            # E7 / E7c: 2 or 3 native drafts (draft 0 = the shared draft), the one with the highest NCM coarse log-likelihood
            ll0 = sum(torch.log(f["stats"][k][..., 2].clamp_min(1e-12)).sum(1) for k in C.COARSE)
            zs, lls = [f["zhat"]], [ll0]
            for r in (1, 2):
                torch.manual_seed(seed + 500_000 * r)
                z_r, ll_r = C.draft_ll(g, tok, z_ctx)
                zs.append(z_r); lls.append(ll_r)
            ll, zz = torch.stack(lls, 1), torch.stack(zs, 1)
            ar = torch.arange(len(ii), device=dev)
            for arm, nd in (("E7", 2), ("E7c", 3)):
                frames[arm].append(tok.decode_latent(zz[ar, ll[:, :nd].argmax(1)].float()).clamp(0, 1).cpu())
            for a in codes:
                frames[a].append(tok.decode_latent(f["zhat"].float()).clamp(0, 1).cpu() if a == "E0" else decode_codes(g, tok, codes[a], f))
                trs[a].append(trans_rows(codes[a], d, T, eq, arm_flags.get(a)))
            for k in C.COARSE:
                det_data[k]["e"].append(E[k].cpu()); det_data[k]["cross"].append(gc[k].cpu()); det_data[k]["blind"].append(gb[k].cpu())
                det_data[k]["conf"].append(conf[k].cpu()); det_data[k]["ent"].append(f["stats"][k][..., 0].cpu())
                det_data[k]["ctx"].append(torch.from_numpy(ii)[:, None].expand_as(E[k].cpu()))
            dl.check(f"eval contexts {ii[0]}-{ii[-1]} draft {j}")
        for a in arms:
            sc = score_frames(torch.stack(frames[a], 1), fut, pos, labels, nets, ctxf, ctx_pos)
            if a in trs and trs[a]:
                sc["net_per_video"] = np.mean([net_per_video(t) for t in trs[a][-K:]], 0)
            per[a].append(sc)
    S = {a: {m: np.concatenate([c[m] for c in per[a]]) for m in per[a][0]} for a in arms}
    out = dict(S=S, transitions={a: summarize_trans(v) for a, v in trs.items() if v}, detection=detection_stats(det_data, idx),
               budget=dict(budget, shortfall_edits=budget["m4"] - budget["shared"],
                           share_rows_short=round(budget["rows_short"] / max(budget["rows"], 1), 4)))
    if timing:
        out["compute"] = measure_compute(dev, tok, g, models, SD.render_batch(pool, idx[:min(bs, 64)], dev))
    return out


def detection_stats(dd, idx, B=1000):
    out = {}
    rng = np.random.default_rng(0)
    ctx_ids = np.asarray(idx)
    for k, d in dd.items():
        e = torch.cat([x.flatten() for x in d["e"]]).numpy()
        ctx = torch.cat([x.flatten() for x in d["ctx"]]).numpy()
        sc = {s: torch.cat([x.flatten() for x in d[s]]).numpy() for s in ("cross", "blind", "conf", "ent")}
        row = dict(error_rate=round(float(e.mean()), 4), n_positions=int(len(e)),
                   auroc={s: (round(v, 4) if (v := C.auroc(sc[s], e)) is not None else None) for s in sc})
        for s in ("cross", "blind"):
            flag = sc[s] > CFG["thr"]
            row[f"{s}_flag_rate"] = round(float(flag.mean()), 4)
            row[f"{s}_precision"] = round(float(e[flag].mean()), 4) if flag.any() else None
            row[f"{s}_recall"] = round(float(flag[e].mean()), 4) if e.any() else None
        by_ctx = {c: np.nonzero(ctx == c)[0] for c in ctx_ids}
        diffs = {"cross-conf": [], "cross-blind": []}
        for _ in range(B):
            sel = np.concatenate([by_ctx[c] for c in rng.choice(ctx_ids, len(ctx_ids))])
            a = C.auroc(sc["cross"][sel], e[sel])
            if a is None:
                continue
            for name, other in (("cross-conf", "conf"), ("cross-blind", "blind")):
                o = C.auroc(sc[other][sel], e[sel])
                diffs[name].append(a - o)
        row["auroc_diff_ci"] = {nm: ([round(float(np.mean(v)), 4), round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if v else None)
                                for nm, v in diffs.items()}
        out[f"L{k}"] = row
    return out


@torch.no_grad()
def measure_compute(dev, tok, g, models, x, reps=3):
    """Measured GPU ms per video, end to end from the 5 context frames to decoded frames, each arm with only the computation it needs:
      E0   native NCMGenerator.generate (prefix + 8 level passes) + decode
      E1/E2  draft_coarse (prefix + 3 level passes) + selection / argmax + rerun (5 level passes) + decode  [E1's budget given]
      E3/E4  draft_feats (prefix + 8 level passes, keeping states) + corrector + rerun (5) + decode
      E7/E7c 2 / 3 x draft_ll (prefix + 8 level passes + coarse log-likelihood) + pick + decode
    tok_joint context encoding is included in every arm."""
    fl = models["cross"].fine_levels

    def run(arm):
        z_ctx = tok.encode_latent(x[:, :5])
        if arm == "E0":
            _, z = g.generate(tok, z_ctx, random_levels=list(RANDOM))
        elif arm in ("E1", "E2"):
            d, lg, pkv = C.draft_coarse(g, tok, z_ctx)
            amax = [l.argmax(-1) for l in lg]
            if arm == "E1":
                conf = [1 - l.softmax(-1).gather(-1, c[..., None])[..., 0] for l, c in zip(lg, d)]
                m = [(a != c).sum(1) // 2 for a, c in zip(amax, d)]
                amax = put(d, [C.select_matched(cf, a != c, mm) for cf, a, c, mm in zip(conf, amax, d, m)], amax)
            z = C.rerun(g, tok, amax, pkv)
        elif arm in ("E7", "E7c"):
            outs = [C.draft_ll(g, tok, z_ctx) for _ in range(2 if arm == "E7" else 3)]
            ll = torch.stack([o[1] for o in outs], 1)
            z = torch.stack([o[0] for o in outs], 1)[torch.arange(len(x), device=dev), ll.argmax(1)]
        else:
            name = "blind" if arm == "E3" else "cross"
            f = C.draft_feats(g, tok, z_ctx, fine_levels=fl)
            det, rep = models[name](f, name)
            z = C.rerun(g, tok, [C.decide(det[k], rep[k], f["codes"][k])[1] for k in C.COARSE], f["pkv"])
        return tok.decode_latent(z.float())
    out = {}
    for arm in ("E0", "E1", "E2", "E3", "E4", "E7", "E7c"):
        ts = []
        for _ in range(reps + 1):
            torch.cuda.synchronize(); t = time.time()
            run(arm)
            torch.cuda.synchronize(); ts.append(time.time() - t)
        out[arm] = round(1000 * float(np.median(ts[1:])) / len(x), 3)
    passes = dict(E0="prefix 1 + 8 level", E1="prefix 1 + 3 level + 5 regen", E2="prefix 1 + 3 level + 5 regen",
                  E3="prefix 1 + 8 level + corrector 1 + 5 regen", E4="prefix 1 + 8 level + corrector 1 + 5 regen",
                  E7="2 x (prefix 1 + 8 level)", E7c="3 x (prefix 1 + 8 level)", all="+ tok_joint context encoding + 1 decode")
    return dict(ms_per_video=out, passes=passes, batch=len(x),
                note="E1 timed with a stand-in budget (half its candidates); its real budget comes from E4 and costs nothing extra to apply")


# ---------------------------------------------------------------------------------------------------------------------------------
def stage_overfit(dev, dl, res):
    gates = rjson("selfcorr_gates.json")
    assert gates and gates["status"] == "complete" and gates["P1"]["criteria"]["ok"], "gates not passed"
    tok, g = load_frozen(dev)
    eq = make_eq(tok, {int(k): v for k, v in gates["tau"].items()})
    train = SD.det_pool("train")
    fl = tuple(gates["profile"]["choice"]["fine_levels"])
    bs = gates["profile"]["eval"]["batch_size"]
    models = make_models(tok, dev, fl)
    opts = {k: make_opt(m, CFG["overfit_steps"]) for k, m in models.items()}
    w = C.level_weights(tok.vq.lens)
    rng = np.random.default_rng(CFG["data_seed"])
    sub = np.arange(CFG["overfit_n"])
    for s in range(CFG["overfit_steps"]):
        train_step(models, opts, tok, g, eq, train, rng.choice(sub, CFG["batch"], replace=False), 50_000 + s, dev, w)
        if s % 25 == 0:
            dl.check(f"overfit step {s}")
    for m in models.values():
        m.eval()
    ev = eval_contexts(dev, tok, g, eq, models, train, sub, 2, 99_000, dl, bs=bs)
    crit = {}
    for name, arm in (("cross", "E4"), ("blind", "E3")):
        au = [ev["detection"][f"L{k}"]["auroc"][name] for k in C.COARSE]
        tr = ev["transitions"][arm]["all"]
        racc = tr["replacement_acc_on_flagged_errors"]
        dm = float(np.mean(ev["S"][arm]["motion"] - ev["S"]["E0"]["motion"]))
        dm_o1 = float(np.mean(ev["S"]["O1"]["motion"] - ev["S"]["E0"]["motion"]))
        di = float(np.mean(ev["S"][arm]["identity"] - ev["S"]["E0"]["identity"]))
        crit[name] = dict(auroc=au, auroc_ok=all(a is not None and a >= 0.9 for a in au),
                          replacement_acc_on_flagged_errors=racc, i_to_c_of_incorrect=tr["i_to_c_of_incorrect"], replacement_ok=racc >= 0.8,
                          ic=tr["ic"], ci=tr["ci"], ic_gt_ci=tr["ic"] > tr["ci"],
                          motion_gain=round(-dm, 4), oracle_motion_gain=round(-dm_o1, 4), identity_change=round(di, 4),
                          decoded_ok=(-dm) > 0 and (-dm) >= 0.5 * max(-dm_o1, 0) and di >= -0.01)
        crit[name]["ok"] = crit[name]["auroc_ok"] and crit[name]["replacement_ok"] and crit[name]["ic_gt_ci"] and crit[name]["decoded_ok"]
    crit["ok"] = crit["cross"]["ok"] and crit["blind"]["ok"]
    res["P2"] = dict(criteria=crit, rows={a: {m: round(float(np.nanmean(v)), 4) for m, v in s.items()} for a, s in ev["S"].items()},
                     transitions=ev["transitions"], detection=ev["detection"], budget=ev["budget"])
    if not crit["ok"]:
        raise GateFailed("P2 failed (see P2.criteria)")
    return res


def stage_train(dev, dl, res):
    gates, over = rjson("selfcorr_gates.json"), rjson("selfcorr_overfit.json")
    assert gates and gates["status"] == "complete" and gates["P1"]["criteria"]["ok"], "gates not passed"
    assert over and over["status"] == "complete" and over["P2"]["criteria"]["ok"], "P2 not passed"
    for nm in ("selfcorr_cross.pt", "selfcorr_blind.pt"):
        assert not os.path.exists(os.path.join(RUNS, nm)), f"checkpoint exists: {nm}"
    tok, g = load_frozen(dev)
    eq = make_eq(tok, {int(k): v for k, v in gates["tau"].items()})
    train = SD.det_pool("train")
    ch = gates["profile"]["choice"]
    fl, steps = tuple(ch["fine_levels"]), ch["steps"]
    models = make_models(tok, dev, fl)
    opts = {k: make_opt(m, steps) for k, m in models.items()}
    w = C.level_weights(tok.vq.lens)
    rng = np.random.default_rng(CFG["data_seed"] + 1)
    os.makedirs(RUNS, exist_ok=True)
    log = []
    res["train"] = dict(steps=steps, fine_levels=list(fl), log=log)
    for s in range(1, steps + 1):
        lg = train_step(models, opts, tok, g, eq, train, rng.choice(len(train["pos"]), CFG["batch"], replace=False), 1_000_000 + s, dev, w)
        if s % 50 == 0 or s == 1:
            log.append(dict(step=s, **lg))
            dl.check(f"train step {s}")
    for name, m in models.items():
        torch.save(dict(state=m.state_dict(), fine_levels=list(fl), cfg=CFG, steps=steps), os.path.join(RUNS, f"selfcorr_{name}.pt"))
    return res


def stage_eval(dev, dl, res):
    gates, over, tr = rjson("selfcorr_gates.json"), rjson("selfcorr_overfit.json"), rjson("selfcorr_train.json")
    assert gates and gates["status"] == "complete" and gates["P1"]["criteria"]["ok"], "gates not passed"
    assert over and over["status"] == "complete" and over["P2"]["criteria"]["ok"], "P2 not passed"
    assert tr and tr["status"] == "complete", "training not complete"
    tok, g = load_frozen(dev)
    eq = make_eq(tok, {int(k): v for k, v in gates["tau"].items()})
    fl = tuple(tr["train"]["fine_levels"])
    models = {}
    for name in ("cross", "blind"):
        ck = torch.load(os.path.join(RUNS, f"selfcorr_{name}.pt"), map_location="cpu", weights_only=False)
        m = C.Corrector(tok.vq.lens, layers=CFG["layers"], W=CFG["width"], heads=CFG["heads"], fine_levels=fl).to(dev)
        m.load_state_dict(ck["state"]); models[name] = m.eval()
    final = SD.det_pool("final")       # the only place the final pool is touched
    ev = eval_contexts(dev, tok, g, eq, models, final, np.arange(len(final["pos"])), 4, 13_579_000, dl,
                       bs=gates["profile"]["eval"]["batch_size"], timing=True)
    S = ev["S"]
    keys = ("identity", "motion", "within2", "motion_gtinit", "psnr")
    pr = lambda a, b: {m: boot(S[a][m] - S[b][m]) for m in keys + (("net_per_video",) if "net_per_video" in S[a] and "net_per_video" in S[b] else ())}
    pairs = {f"{a}-{b}": pr(a, b) for a, b in (("E4", "E0"), ("E4", "E2"), ("E4m", "E1"), ("E4", "E3"), ("E4m", "E3m"), ("E4", "E5"), ("E4m", "E6"),
                                               ("E4", "E7"), ("E4", "E7c"), ("E3", "E0"), ("E2", "E0"), ("E1", "E0"), ("O1", "E0"), ("O2", "E0"),
                                               ("E4", "O1"), ("E4m", "E4"))}
    ms = ev["compute"]["ms_per_video"]
    e7 = next((a for a in ("E7", "E7c") if ms[a] >= ms["E4"]), None)
    det = ev["detection"]
    t4 = ev["transitions"]["E4"]["all"]
    nv = boot(S["E4"]["net_per_video"])
    lo = lambda p, m: pairs[p][m][1]
    hi = lambda p, m: pairs[p][m][2]
    pt = lambda p, m: pairs[p][m][0]
    S1 = (nv[1] > 0 and t4["c_to_i_of_correct"] <= 0.05 and
          all(det[f"L{k}"]["auroc"]["cross"] is not None and det[f"L{k}"]["auroc"]["cross"] >= 0.70 for k in C.COARSE) and
          all(det[f"L{k}"]["auroc_diff_ci"]["cross-conf"] and det[f"L{k}"]["auroc_diff_ci"]["cross-conf"][0] >= 0.03 and det[f"L{k}"]["auroc_diff_ci"]["cross-conf"][1] > 0 for k in C.COARSE))
    # S2: unmatched E4 vs E0 and E2; vs the confidence control at the SAME actual edit count (E4m vs E1)
    S2 = (hi("E4-E0", "motion") < 0 and hi("E4-E2", "motion") < 0 and hi("E4m-E1", "motion") < 0 and lo("E4-E0", "identity") >= -0.01 and lo("E4-E2", "identity") >= -0.01)
    # S3: cross-scale value must hold at the SAME actual edit count (E4m vs E3m); the unmatched E4 vs E3 must not be worse
    matched = ((hi("E4m-E3m", "motion") < 0 and pt("E4m-E3m", "identity") >= -0.005) or (lo("E4m-E3m", "identity") > 0 and pt("E4m-E3m", "motion") <= 0.05))
    S3 = matched and pt("E4-E3", "motion") <= 0.05 and pt("E4-E3", "identity") >= -0.005
    S4 = None if e7 is None else bool(hi(f"E4-{e7}", "motion") <= 0.1)
    S5 = dict(learned_detector_contributes=bool(hi("E4m-E6", "motion") < 0), learned_replacer_contributes=bool(hi("E4-E5", "motion") < 0))
    if S1 and S2 and S3 and S4:
        verdict = "supported"
    elif S1 and S2 and S4 and not S3:
        verdict = "selective correction works, cross-scale value not shown"
    elif not (S1 and S2):
        verdict = "not supported"
    else:
        verdict = "inconclusive (see criteria)"
    res["final"] = dict(rows={a: {m: round(float(np.nanmean(v)), 4) for m, v in s.items()} for a, s in S.items()}, pairs=pairs,
                        transitions=ev["transitions"], detection=det, compute=ev["compute"], E7_matched_arm=e7, budget=ev["budget"],
                        criteria=dict(S1=bool(S1), S2=bool(S2), S3=bool(S3), S4=S4, S5=S5, E4_net_per_video=nv), verdict=verdict)
    return res


# ---------------------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGE_MIN))
    st = ap.parse_args().stage
    out = os.path.join(R, f"selfcorr_{st}.json")
    absorbed = absorb_stale_markers()
    if absorbed:
        print("charged runs killed from outside:", absorbed)
    if os.path.exists(out):
        print("results exist; not overwriting:", out); sys.exit(2)
    left = min(STAGE_MIN[st], TOTAL_MIN - spent_min())
    if left <= 0.3:
        print("GPU budget exhausted; not starting"); sys.exit(2)
    heartbeat(st, "start")
    dl = Deadline(T_START + (left - 0.25) * 60, st)
    partial = os.path.join(R, time.strftime(f"selfcorr_{st}_partial_%Y%m%d_%H%M%S.json", time.localtime(T_START)))
    dev = setup_gpu()
    res = dict(label="EXPLORATORY pilot: learned selective self-correction on a frozen NCM (DESIGN_selfcorr.md)", stage=st, status="running",
               cfg=CFG, started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(T_START)),
               metric_notes="identity is blind to identity swaps; motion is tracked from the observed last context frame (motion_gtinit: "
                            "older ground-truth-initialised tracking)")
    code = 0
    try:
        json.dump(res, open(partial, "w"), indent=1, default=str)
        dict(gates=stage_gates, overfit=stage_overfit, train=stage_train, eval=stage_eval)[st](dev, dl, res)
        res["status"] = "complete"
    except GateFailed as e:
        res["status"], res["gate_failed"] = "gate_failed", str(e); code = 4
    except TimeoutError as e:
        res["status"], res["stopped"] = "incomplete_time", str(e); code = 3
    except Exception as e:
        res["status"], res["error"], res["traceback"] = "incomplete_error", repr(e), traceback.format_exc(); code = 1
    finally:
        try:
            torch.cuda.synchronize()
            res["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        except Exception as e:
            res["cuda_final_error"] = repr(e)
        sec = time.time() - T_START
        res["gpu_sec"] = round(sec, 1)
        if res["status"] in ("complete", "gate_failed"):    # a failed gate is a full, final result (kept, stops the pipeline)
            dump(res, f"selfcorr_{st}.json"); os.remove(partial)
        else:
            json.dump(res, open(partial, "w"), indent=1, default=str)
        ledger(f"selfcorr_{st}", sec)
        try:
            os.remove(marker_path(st))
        except OSError:
            pass
    print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=1, default=str)[:15000])
    if "traceback" in res:
        print(res["traceback"])
    print("status:", res["status"], "| selfcorr GPU minutes:", round(spent_min(), 2))
    sys.exit(code)


if __name__ == "__main__":
    main()
