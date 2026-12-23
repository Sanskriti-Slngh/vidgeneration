"""TRAINING-FREE DIAGNOSTIC (exploratory; not run until approved): can a SEPARATELY GENERATED prediction from the same context provide
useful corrective evidence for NCM's coarse codes? The revision implementation is closed: A2's frozen revision pass (runs/ft_rev,
unchanged code and weights) is used only as the READER of evidence, because diag_repr Exp 1 showed it can exploit informative levels 3-4
contributions. Nothing is trained or modified. G3 verdict (FAIL) stands.

Pool: FULLY DETERMINED futures only (every digit-frame of the 10 predicted frames determined, sim.determined), new held-out draws
(sim.simulate(POOL_SEED, POOL_N, train=False): MNIST test digits, a seed used nowhere else), so the recorded future is the only valid
future and every disagreement with it is an error. Ground truth is used only for evaluation and for the labelled ORACLE control.

Per context i and sample j (matched seeds; the draft uses eval_bidir.seed_for(j, i), exactly like the A2off/A2/A3/A6 arms):
  draft D      A2 weights, levels 0-4 at T=1 (levels 0-2 drawn, 3-4 soft), prefix cached; completing it without revision = A2off.
  independent  ONE sample per draft from a separate seed stream (seed_for(j, i) + offset), never chosen by comparing with the truth:
    I_ncm  original pretrained NCM (ncm_mac/runs/gen_ncm_10k, = arm A0), full 8-level generation, its own latent z_I (sum of its levels)
    I_mg   pretrained MaskGIT (ncm_mac/runs/gen_maskgit, single-scale tokenizer tok_single, steps=16, T=1.0, a setting from the
           original evaluation table, not tuned here), decoded to pixels with tok_single, re-encoded with tok_joint -> z_I, codes
Fine evidence for the reader (levels 3-4 inputs of A2's full revision; levels 0-2 inputs always the draft's own codes):
  Fine residual codes are residuals of THEIR OWN coarse codes, so the independent prediction's own levels 3-4 codes do not fit the
  draft's levels 0-2. Two versions are compared:
    *_naive  the independent prediction's own level 3-4 codes (ignores the dependency)
    *_rr     RE-RESIDUALIZED: r = z_I - sum(draft levels 0-2); level 3 code = nearest codebook entry of pool_3(r), subtract its
             contribution, level 4 likewise (the tokenizer's own residual quantization, started from the draft's coarse codes).
             All evidence is hard codes, like the oracle in diag_repr Exp 1.
Conditions (all on the same contexts, drafts and seeds; after revision the standard rule: argmax 0-2, soft 3-4, then levels 5-7 forward):
  draft        A2off: the original draft, no revision                                       [baseline]
  argmax       A6: drafted levels 0-2 replaced by the argmax of the draft's own logits      [sharpening control, see diag_explore]
  blind        A3: blind revision                                                            [baseline]
  own_soft     A2: full revision with the draft's own soft levels 3-4                        [reference]
  own_hard     full revision with the draft's own levels 3-4 as hard argmax codes            [baseline]
  self_rr      full revision, fine = re-residualized OWN completed draft (A2off latent)      [pipeline control: same construction, no new information]
  self_rt_rr   as self_rr, but the own completed draft goes through pixels first (tok_joint decode -> tok_joint encode)
               [matched round-trip control for the MaskGIT conditions, which reach tok_joint through pixels]
  ncm_naive, ncm_rr, mg_naive, mg_rr                                                         [evidence conditions]
  ind_ncm, ind_mg  the independent generators' own outputs                                   [baselines]
  oracle_rr    fine = re-residualized TRUE future latent                                     [ORACLE control, labelled; ceiling of *_rr]
Metrics (fully determined, so the recorded future defines correctness):
  coarse codes, levels 0-2 vs the true codes of the recorded future: accuracy; recovery = share of the draft's WRONG codes made right;
    retention = share of the draft's RIGHT codes kept right; net (corrected - corrupted) codes per video
  identity: probe identity of the decoded frames against the true digit labels
  motion: tracked digit-position error (px) against the true positions, and share of digit-frames within 2 px
  evidence availability (no reader): P(independent coarse code right | draft wrong), P(right | draft right), agreement with the draft,
    and the ORACLE per-position best-of-two upper bound; agreement of *_rr level 3-4 codes with oracle_rr's
  computation: transformer passes per video and measured GPU ms per video for every component
Paired 95% bootstrap over contexts (2000 resamples): every evidence condition vs draft, blind, own_hard, own_soft and its own independent
generator; attribution contrasts ncm_rr - self_rr, mg_rr - self_rr, mg_rr - self_rt_rr (new information vs construction and round trip),
*_rr - *_naive (dependency).
Technical checks (stop on failure): pool fully determined; re-residualizing the true latent from the TRUE coarse codes reproduces the
true level 3-4 codes (>= 0.999); draft / argmax / blind / own_soft frames equal eval_bidir_v2.gen arms A2off / A6 / A3 / A2 on the first
sample (max abs diff < 1e-4).
Size: chosen by a profile run with a rule fixed here: the first of (N, K) = (256, 4), (256, 2), (128, 4), (128, 2) whose estimated
main-run time is <= 3.5 min. Budget: 5 min wall clock for profile + run together (ledger 'diag_indep*'), external hard kill.
usage: timeout -s KILL 280 python diag_indep.py --profile      then      timeout -s KILL <rest> python diag_indep.py --n N --k K
"""
import argparse, json, os, sys, time, traceback

T_START = time.time()

import numpy as np
import torch

import paths
from paths import NCM
from util import dump, ledger, setup_gpu
from train_gen import load_tok, build
from revise import M, load_rev
from sim import simulate, determined
from probe import load_probe, locate, track, identity
from eval_bidir import seed_for, TOK, A0P, A2P
import eval_bidir_v2 as ev2

MG_RUN, MG_STEPS, MG_T = os.path.join(NCM, "runs", "gen_maskgit"), 16, 1.0
POOL_SEED, POOL_N = 97_531, 16_384
OFF_NCM, OFF_MG = 900_000_000, 1_800_000_000
COARSE, FINE = (0, 1, 2), (3, 4)
HARD_MIN = 5.0
SIZES = ((256, 4), (256, 2), (128, 4), (128, 2))
EST_MAX_MIN = 3.5
OUT = os.path.join(paths.RESULTS, "diag_indep.json")
PARTIAL = os.path.join(paths.RESULTS, time.strftime("diag_indep_partial_%Y%m%d_%H%M%S.json", time.localtime(T_START)))
EVIDENCE = ("self_rr", "self_rt_rr", "ncm_naive", "ncm_rr", "mg_naive", "mg_rr", "oracle_rr")
CONDS = ("draft", "argmax", "blind", "own_soft", "own_hard") + EVIDENCE + ("ind_ncm", "ind_mg")
# Executed computation per video, per condition run on its own (shared work counted in every condition that needs it).
# level = NCM level passes (one per level, prefix cached); rev = revision passes; prefix = NCM context-prefix passes (320 tokens);
# maskgit = MaskGIT steps (its own prefix included in every step); tokenizer = tokenizer network passes besides the shared tok_joint
# context encoding (which every NCM condition needs once); decoding the final frames is the same for every condition and not counted.
PASSES = dict(
    draft=dict(level=8, rev=0, prefix=1), argmax=dict(level=8, rev=0, prefix=1),
    blind=dict(level=8, rev=1, prefix=1), own_soft=dict(level=8, rev=1, prefix=1), own_hard=dict(level=8, rev=1, prefix=1),
    self_rr=dict(level=11, rev=1, prefix=1, note="5 draft + 3 to complete the draft for its latent + 3 after revision"),
    self_rt_rr=dict(level=11, rev=1, prefix=1, tokenizer=["tok_joint decode", "tok_joint encode"]),
    oracle_rr=dict(level=8, rev=1, prefix=1, tokenizer=["tok_joint encode of the TRUE future (oracle)"]),
    ncm_naive=dict(level=16, rev=1, prefix=2, note="A2: 5 + 3 after revision; A0 independent: 8"),
    ncm_rr=dict(level=16, rev=1, prefix=2),
    ind_ncm=dict(level=8, rev=0, prefix=1),
    mg_naive=dict(level=8, rev=1, prefix=1, maskgit=16, tokenizer=["tok_single encode (context)", "tok_single decode", "tok_joint encode"]),
    mg_rr=dict(level=8, rev=1, prefix=1, maskgit=16, tokenizer=["tok_single encode (context)", "tok_single decode", "tok_joint encode"]),
    ind_mg=dict(level=0, rev=0, prefix=0, maskgit=16, tokenizer=["tok_single encode (context)", "tok_single decode", "tok_joint encode (scoring codes)"]))


def spent_min():
    p = os.path.join(paths.RESULTS, "gpu_ledger.json")
    rows = json.load(open(p)) if os.path.exists(p) else []
    return sum(r["gpu_sec"] for r in rows if r["name"].startswith("diag_indep")) / 60


def boot_ci(d, B=2000, seed=0):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return None
    m = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return [round(float(d.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4), int(len(d))]


# ---- data -------------------------------------------------------------------------------------------------------------------------
def det_pool(n):
    s = simulate(POOL_SEED, POOL_N, False)
    full = determined(s["before4"]).all((1, 2))
    idx = np.nonzero(full)[0]
    assert len(idx) >= n, f"only {len(idx)} fully determined videos in {POOL_N}"
    idx = idx[:n]
    assert determined(s["before4"][idx]).all()
    return dict(video=torch.from_numpy(s["video"][idx]).float(), pos=torch.from_numpy(s["pos"][idx, 5:]).float(),
                labels=torch.from_numpy(s["labels"][idx]).long(), n_pool=int(full.sum()), share=round(float(full.mean()), 4))


# ---- building blocks --------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def reresidual(tok, z, coarse_sum):
    """Levels 3-4 hard codes/contributions of z, quantized residually starting from the given levels 0-2 sum (tokenizer's own rule)."""
    rest, codes, contribs = (z.float() - coarse_sum.float()), [], []
    B, d = z.shape[0], tok.vq.d
    for k in FINE:
        idx = tok.vq._nearest(tok.vq.to_level_grid(rest, k).reshape(-1, d), tok.vq.cb(k)).view(B, -1)
        c = tok.vq.embed_level(k, idx)
        rest = rest - c
        codes.append(idx)
        contribs.append(c)
    return contribs, codes


@torch.no_grad()
def finish(model, tok, contribs, pkv, rng_state):
    """Levels 5-7 forward from the given levels 0-4 contributions (exactly the tail of RevNCM.generate_rev)."""
    torch.cuda.set_rng_state(rng_state)
    zhat = sum(contribs[1:], contribs[0])
    for k in range(M + 1, model.K):
        c, _, _ = model._forward_level(tok, k, zhat, zhat.shape[0], pkv, 1.0)
        zhat = zhat + c
    return zhat


@torch.no_grad()
def read(model, tok, coarse, fine, pkv, rng_state, mode="full"):
    contribs, codes = model.apply_rule(tok, model.rev_logits(tok, list(coarse) + list(fine), mode, pkv=pkv))
    return finish(model, tok, contribs, pkv, rng_state), codes[:3]


def timed(fn, sink, key):
    torch.cuda.synchronize(); t = time.time()
    out = fn()
    torch.cuda.synchronize(); sink[key] = sink.get(key, 0.0) + time.time() - t
    return out


# ---- one batch ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def run_batch(m, x, i, j, dev, times):
    tok, a2, a0, mg, mg_tok = m["tok"], m["A2"], m["A0"], m["MG"], m["MG_tok"]
    xb = x.to(dev)
    z_ctx = tok.encode_latent(xb[:, :5])
    z_true = tok.encode_latent(xb[:, 5:])
    true_codes = tok.vq.encode(z_true)          # = tok.encode_codes(future frames), without encoding twice
    torch.manual_seed(seed_for(j, i))
    contribs, dcodes, amax, pkv = timed(lambda: a2.draft2(tok, z_ctx, 1.0), times, "draft_levels0_4")
    st = torch.cuda.get_rng_state()
    coarse, csum = contribs[:3], sum(contribs[:3])
    out = {}
    z_draft = timed(lambda: finish(a2, tok, contribs, pkv, st), times, "finish_levels5_7")
    out["draft"] = (z_draft, dcodes[:3])
    out["argmax"] = (finish(a2, tok, [tok.vq.embed_level(k, amax[k]) for k in COARSE] + contribs[3:], pkv, st), amax[:3])
    out["blind"] = read(a2, tok, coarse, contribs[3:], pkv, st, "blind")
    out["own_soft"] = timed(lambda: read(a2, tok, coarse, contribs[3:], pkv, st), times, "revision_read_and_finish")
    out["own_hard"] = read(a2, tok, coarse, [tok.vq.embed_level(k, dcodes[k]) for k in FINE], pkv, st)
    fine_self, codes_self = reresidual(tok, z_draft, csum)
    out["self_rr"] = read(a2, tok, coarse, fine_self, pkv, st)
    # matched round-trip control for MaskGIT: own completed draft -> pixels (tok_joint decoder) -> tok_joint encoder -> re-residualize
    def self_rt():
        fr = tok.decode_latent(z_draft.float()).clamp(0, 1)
        return reresidual(tok, tok.encode_latent(fr), csum)
    fine_rt, codes_rt = timed(self_rt, times, "self_roundtrip_decode_encode_reresidualize")
    out["self_rt_rr"] = read(a2, tok, coarse, fine_rt, pkv, st)
    fine_or, codes_or = reresidual(tok, z_true, csum)
    out["oracle_rr"] = read(a2, tok, coarse, fine_or, pkv, st)
    # independent NCM (original pretrained), its own seed stream
    torch.manual_seed(seed_for(j, i) + OFF_NCM)
    z_n, info_n = timed(lambda: a0.generate_rev(tok, z_ctx, "off"), times, "independent_ncm")
    nc = info_n["draft_codes"]
    out["ind_ncm"] = (z_n, nc[:3])
    out["ncm_naive"] = read(a2, tok, coarse, [tok.vq.embed_level(k, nc[k]) for k in FINE], pkv, st)
    fine_n, codes_n = timed(lambda: reresidual(tok, z_n, csum), times, "reresidualize")
    out["ncm_rr"] = read(a2, tok, coarse, fine_n, pkv, st)
    # independent MaskGIT (own tokenizer), decoded and re-encoded with tok_joint
    torch.manual_seed(seed_for(j, i) + OFF_MG)
    def mg_gen():
        _, zm = mg.generate(mg_tok, mg_tok.encode_latent(xb[:, :5]), steps=MG_STEPS, temperature=MG_T)
        fr = mg_tok.decode_latent(zm.float()).clamp(0, 1)
        z = tok.encode_latent(fr)
        return fr, z, tok.vq.encode(z)          # multiscale codes from the same continuous latent (one encoder pass)
    fr_mg, z_m, mc = timed(mg_gen, times, "independent_maskgit_with_tokenizers")
    out["mg_naive"] = read(a2, tok, coarse, [tok.vq.embed_level(k, mc[k]) for k in FINE], pkv, st)
    fine_m, codes_m = reresidual(tok, z_m, csum)
    out["mg_rr"] = read(a2, tok, coarse, fine_m, pkv, st)
    frames = {c: (tok.decode_latent(z.float()).cpu() if c != "ind_mg" else None) for c, (z, _) in out.items()}
    frames["ind_mg"] = fr_mg.cpu()
    out["ind_mg"] = (None, mc[:3])
    codes = {c: [cc.cpu() for cc in v[1]] for c, v in out.items()}
    ev = dict(true=[c.cpu() for c in true_codes[:3]], draft=[c.cpu() for c in dcodes[:3]],
              fine_agree_with_oracle={n_: [(a == b).float().mean(1).cpu() for a, b in zip(cs, codes_or)]
                                      for n_, cs in (("self_rr", codes_self), ("self_rt_rr", codes_rt), ("ncm_rr", codes_n), ("mg_rr", codes_m))})
    return frames, codes, ev


# ---- scoring ------------------------------------------------------------------------------------------------------------------------
def score_frames(videos, pool, nets):
    """videos (n, k, 10, 64, 64) -> per-context identity, motion error, within-2px share, PSNR."""
    net, loc = nets
    n, k, T = videos.shape[:3]
    flat = videos.reshape(-1, 64, 64)
    true = pool["pos"][:n]                                                               # n, 10, 2, 2
    pos = track(locate(loc, flat).view(n * k, T, 2, 2), true[:, None, 0].expand(-1, k, -1, -1).reshape(-1, 2, 2)).view(n, k, T, 2, 2)
    err = (pos - true[:, None]).norm(dim=-1)                                             # n, k, T, 2
    ident = identity(net, flat, pool["labels"][:n, None, None].expand(-1, k, T, -1).reshape(-1, 2)).view(n, k, T)
    mse = (videos - pool["video"][:n, None, 5:]).pow(2).mean((2, 3, 4))
    return dict(identity=ident.mean((1, 2)).numpy(), motion_err=err.mean((1, 2, 3)).numpy(), within2=(err <= 2).float().mean((1, 2, 3)).numpy(),
                psnr=(10 * torch.log10(1 / mse.clamp_min(1e-10))).mean(1).numpy())


def score_codes(codes, ev):
    """per-context coarse accuracy, recovery, retention, net corrected per video (levels 0-2 pooled, and per level)."""
    true, dr = ev["true"], ev["draft"]
    per = {}
    for L in ("all",) + COARSE:
        ks = COARSE if L == "all" else (L,)
        right = torch.cat([codes[k] == true[k] for k in ks], -1).float()
        dright = torch.cat([dr[k] == true[k] for k in ks], -1).float()
        wrong = 1 - dright
        per[f"acc_{L}"] = right.mean(-1)
        per[f"recovery_{L}"] = torch.where(wrong.sum(-1) > 0, (right * wrong).sum(-1) / wrong.sum(-1).clamp(min=1), torch.tensor(float("nan")))
        per[f"retention_{L}"] = torch.where(dright.sum(-1) > 0, (right * dright).sum(-1) / dright.sum(-1).clamp(min=1), torch.tensor(float("nan")))
        per[f"net_{L}"] = (right * wrong).sum(-1) - ((1 - right) * dright).sum(-1)
    return per


def nanmean_k(stack):
    """(k, n) with NaN -> per-context mean over samples (NaN if none)."""
    a = np.stack(stack)
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(a).all(0), np.nan, np.nanmean(np.where(np.isnan(a), np.nan, a), 0))


# ---- main ---------------------------------------------------------------------------------------------------------------------------
def load_maskgit(dev):
    """train_gen.load_gen, except that the checkpoint's tokenizer path (stored relative to ncm_mac, 'runs/tok_single') is resolved
    against ncm_mac explicitly instead of the working directory."""
    ck = torch.load(os.path.join(MG_RUN, "gen.pt"), map_location="cpu", weights_only=True)
    args = ck["cfg"]
    assert args["model"] == "maskgit", args["model"]
    tok_path = args["tok"] if os.path.isabs(args["tok"]) else os.path.join(NCM, args["tok"])
    assert os.path.exists(os.path.join(tok_path, "tok.pt")), tok_path
    mg_tok = load_tok(tok_path, dev)
    g = build(args, mg_tok)
    g.load_state_dict(ck["state"])
    return g.to(dev).eval(), mg_tok


def load_models(dev):
    tok = load_tok(TOK, dev)
    a2, _ = load_rev(A2P, tok, dev)
    a0, _ = load_rev(A0P, tok, dev, init_only=True)
    mg, mg_tok = load_maskgit(dev)
    return dict(tok=tok, A2=a2.eval(), A0=a0.eval(), MG=mg.eval(), MG_tok=mg_tok)


def save_partial(res):
    tmp = PARTIAL + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, PARTIAL)


def checks(m, pool, dev):
    """Technical checks on the first contexts, sample 0."""
    tok = m["tok"]
    x = pool["video"][:32]
    xb = x.to(dev)
    with torch.no_grad():
        tc = tok.encode_codes(xb[:, 5:])
        zt = tok.encode_latent(xb[:, 5:])
        csum = sum(tok.vq.embed_level(k, tc[k]) for k in COARSE)
        _, rc = reresidual(tok, zt, csum)
    rr_ok = [round((a == b).float().mean().item(), 5) for a, b in zip(rc, tc[3:5])]
    frames, _, _ = run_batch(m, x, 0, 0, dev, {})
    arm_diff = {}
    for cond, arm in (("draft", "A2off"), ("argmax", "A6"), ("blind", "A3"), ("own_soft", "A2")):
        ref, _ = ev2.gen({"A2": m["A2"]}, tok, arm, x, 0, dev)
        arm_diff[cond] = float((frames[cond] - ref).abs().max())
    ok = min(rr_ok) >= 0.999 and max(arm_diff.values()) < 1e-4
    return dict(reresidual_reproduces_true_codes_L3_L4=rr_ok, frames_maxdiff_vs_eval_arms=arm_diff, ok=ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--n", type=int)
    ap.add_argument("--k", type=int)
    a = ap.parse_args()
    if not a.profile and os.path.exists(OUT):
        print("results exist; not overwriting:", OUT); sys.exit(2)
    left = HARD_MIN - spent_min()
    if left <= 0.5:
        print("GPU limit reached; not starting"); sys.exit(2)
    deadline = T_START + (left - 0.4) * 60
    dev = setup_gpu()
    res = dict(label="EXPLORATORY training-free diagnostic: independent predictions as corrective evidence; fully determined futures; "
                     "no training; A2 revision frozen (reader only); G3 verdict (FAIL) stands",
               status="running", mode="profile" if a.profile else "main", stages_done=[],
               settings=dict(pool_seed=POOL_SEED, pool_n=POOL_N, maskgit=dict(run=os.path.relpath(MG_RUN, paths.HERE), steps=MG_STEPS, temperature=MG_T),
                             independent_ncm=os.path.relpath(A0P, paths.HERE), reader=os.path.relpath(A2P, paths.HERE), passes=PASSES))
    code = 0
    try:
        save_partial(res)
        n_need = 16 if a.profile else a.n
        pool = det_pool(max(n_need, 32))
        res["pool"] = dict(n_fully_determined=pool["n_pool"], share=pool["share"])
        m = load_models(dev)
        nets = load_probe()
        res["checks"] = checks(m, pool, dev)
        res["stages_done"].append("checks"); save_partial(res)
        if not res["checks"]["ok"]:
            raise RuntimeError(f"technical check failed: {res['checks']}")
        if a.profile:
            times = {}
            torch.cuda.synchronize(); t = time.time()
            frames, codes, ev = run_batch(m, pool["video"][:16], 0, 0, dev, times)
            torch.cuda.synchronize(); t_gen = time.time() - t
            t = time.time()
            for c in CONDS:
                score_frames(frames[c][:, None], pool, nets); score_codes(codes[c], ev)
            t_score = time.time() - t
            unit = (t_gen + t_score) / 16
            est = {f"{n}x{k}": round(unit * n * k / 60 + 0.4, 2) for n, k in SIZES}   # +0.4 min: loading and checks
            pick = next(((n, k) for n, k in SIZES if est[f"{n}x{k}"] <= EST_MAX_MIN), None)
            res["profile"] = dict(sec_per_context_sample=round(unit, 4), gen_sec=round(t_gen, 2), score_sec=round(t_score, 2),
                                  est_min=est, pick=pick, component_sec=times)
            res["status"] = "complete"
        else:
            n, K = a.n, a.k
            x = pool["video"][:n]
            per = {c: [] for c in CONDS}
            cper = {c: [] for c in CONDS}
            avail, fine_agree = [], {k_: [] for k_ in ("self_rr", "self_rt_rr", "ncm_rr", "mg_rr")}
            times = {}
            for j in range(K):
                if time.time() > deadline:
                    raise TimeoutError(f"GPU limit reached before sample {j}")
                fr_j, codes_j, ev = {c: [] for c in CONDS}, {c: [] for c in CONDS}, None
                for i in range(0, n, 256):   # eval_bidir_v2.gen batching (bs=256), so seeds match the arms
                    f, cd, e = run_batch(m, x[i:i + 256], i, j, dev, times)
                    for c in CONDS:
                        fr_j[c].append(f[c]); codes_j[c].append(cd[c])
                    ev = e if ev is None else {kk: ([torch.cat([u, v]) for u, v in zip(ev[kk], e[kk])] if kk != "fine_agree_with_oracle" else
                                                    {q: [torch.cat([u, v]) for u, v in zip(ev[kk][q], e[kk][q])] for q in ev[kk]}) for kk in ev}
                for c in CONDS:
                    v = torch.cat(fr_j[c])[:, None]
                    per[c].append(score_frames(v, pool, nets))
                    cs = [torch.cat([b[k_] for b in codes_j[c]]) for k_ in range(3)]
                    cper[c].append(score_codes(cs, ev))
                for q in fine_agree:
                    fine_agree[q].append(torch.stack(ev["fine_agree_with_oracle"][q]).mean(0).numpy())
                for ind in ("ind_ncm", "ind_mg"):
                    ic = [torch.cat([b[k_] for b in codes_j[ind]]) for k_ in range(3)]
                    dw = torch.cat([ev["draft"][k_] != ev["true"][k_] for k_ in range(3)], -1)
                    ir = torch.cat([ic[k_] == ev["true"][k_] for k_ in range(3)], -1)
                    agree = torch.cat([ic[k_] == ev["draft"][k_] for k_ in range(3)], -1)
                    avail.append(dict(ind=ind, p_right_given_draft_wrong=(ir & dw).sum().item() / max(dw.sum().item(), 1),
                                      p_right_given_draft_right=(ir & ~dw).sum().item() / max((~dw).sum().item(), 1),
                                      agreement_with_draft=agree.float().mean().item(),
                                      oracle_best_of_two_acc=((ir | ~dw).float().mean().item())))
                res["stages_done"].append(f"sample{j}"); save_partial(res)
            # per-context means over samples
            S = {c: {k_: np.stack([p[k_] for p in per[c]]).mean(0) for k_ in per[c][0]} for c in CONDS}
            for c in CONDS:
                for k_ in cper[c][0]:
                    S[c][k_] = nanmean_k([cp[k_].numpy() for cp in cper[c]])
            res["rows"] = {c: {k_: (round(float(np.nanmean(v)), 4) if not np.isnan(v).all() else None) for k_, v in S[c].items()} for c in CONDS}
            keys = ("identity", "motion_err", "within2", "psnr", "acc_all", "recovery_all", "retention_all", "net_all")
            pairs = {}
            for e_ in EVIDENCE:
                ref_ind = "ind_ncm" if e_.startswith("ncm") else "ind_mg" if e_.startswith("mg") else None
                for b_ in ("draft", "blind", "own_hard", "own_soft") + ((ref_ind,) if ref_ind else ()):
                    pairs[f"{e_}-{b_}"] = {k_: boot_ci(S[e_][k_] - S[b_][k_]) for k_ in keys}
            for x_, y_ in (("ncm_rr", "self_rr"), ("mg_rr", "self_rr"), ("mg_rr", "self_rt_rr"), ("mg_naive", "self_rt_rr"),
                           ("self_rt_rr", "self_rr"), ("ncm_rr", "ncm_naive"), ("mg_rr", "mg_naive"),
                           ("own_hard", "own_soft"), ("blind", "draft"), ("own_soft", "draft"), ("argmax", "draft"),
                           ("ind_ncm", "draft"), ("ind_mg", "draft"), ("ncm_rr", "argmax"), ("mg_rr", "argmax")):
                pairs[f"{x_}-{y_}"] = {k_: boot_ci(S[x_][k_] - S[y_][k_]) for k_ in keys}
            res["pairs"] = pairs
            res["evidence_availability"] = {ind: {kk: round(float(np.mean([r[kk] for r in avail if r["ind"] == ind])), 4)
                                                  for kk in avail[0] if kk != "ind"} for ind in ("ind_ncm", "ind_mg")}
            res["evidence_availability"]["note"] = "coarse levels 0-2 pooled; oracle_best_of_two_acc is an ORACLE upper bound (per-position pick by truth)"
            res["fine_codes_agree_with_oracle_rr"] = {q: round(float(np.mean(v)), 4) for q, v in fine_agree.items()}
            res["gpu_ms_per_video"] = {kk: round(1000 * v / (n * K), 2) for kk, v in times.items()}
            res["settings"].update(n=n, k=K)
            res["status"] = "complete"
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
        name = "diag_indep_profile" if a.profile else "diag_indep"
        if res["status"] == "complete":
            dump(res, f"{name}.json")
            os.remove(PARTIAL)
        else:
            save_partial(res)
        ledger(name, sec)
    print(json.dumps({k_: res[k_] for k_ in res if k_ not in ("pairs", "traceback")}, indent=1, default=str)[:15000])
    if "traceback" in res:
        print(res["traceback"])
    print("status:", res["status"], "| diag_indep GPU minutes:", round(spent_min(), 2))
    sys.exit(code)


if __name__ == "__main__":
    main()
