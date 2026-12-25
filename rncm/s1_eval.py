"""Study 1, S1b evaluation on the dev pool (EXPERIMENT_ROADMAP.md S1b; ARCHITECTURE.md B4, B5).

  gen    (GPU) for one arm and checkpoint: samples of every sampler setting at matched passes, decoded and detected;
         FVD features; distribution-preservation checks; corrective information; coupled edits (M7); held-out pairs.
         Saves runs/s1/eval/<arm>_<ckpt>/<item>.pt
  score  (CPU) per-context ILL / IDN / DET / COV / PREC for every saved item -> runs/s1/eval/<arm>_<ckpt>/<item>.npz
         (one file per item, so a native crash of this VM loses one item only; run under tools/supervise.py)

Settings (generator passes per video): fwd1 (4), fwd2 (8), fwd4 (16), f2c16, blind16, rand16 (16), fwd2_f2c8 (16),
f2cb1_16 (16, block size 1: B5 check 4). Each: 2,048 contexts x 1 sample (ILL, IDN, DET, FVD) and contexts 0..255 x 16
samples (COV / ceiling, PREC, spread). Checkpoints 120k / 240k: fwd2 only (M3). Held-out class pairs: fwd2, 512 x 1 and
128 x 16 (M4). usage: venv python rncm/s1_eval.py gen --arm C [--ckpt gen] ; ... score --arm C [--ckpt gen]
"""
import argparse, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import models as Mo  # noqa: E402
import simcoupled as S  # noqa: E402
import splits, ledger  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("rncm_train_gen", os.path.join(HERE, "train_gen.py"))  # rncm's, not ncm_mac/src's
_tg = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_tg)
load_tok = _tg.load_tok


def encode_batch(tok, x, bs=256):
    """rncm train_gen.encode_batch in chunks (one call on 2,048 videos needs > 20 GiB)."""
    cs, xs = zip(*[_tg.encode_batch(tok, x[i:i + bs].to(dev)) for i in range(0, len(x), bs)])
    return torch.cat(cs), torch.cat(xs)

dev = torch.device("cuda")
SETTINGS = ("fwd1", "fwd2", "fwd4", "f2c16", "blind16", "rand16", "fwd2_f2c8", "f2cb1_16")
N_VAL, N_COV, K = 2048, 256, 16
BS = 256


def outdir(arm, ckpt):
    d = os.path.join(HERE, "runs", "s1", "eval", f"{arm}_{ckpt}")
    os.makedirs(d, exist_ok=True)
    return d


def load_gen(arm, ckpt):
    gen = Mo.AOGen()
    gen.load_state_dict(torch.load(os.path.join(HERE, "runs", "s1", f"gen_{arm}", f"{ckpt}.pt"), map_location="cpu"))
    return gen.to(dev).eval()


@torch.no_grad()
def sample_and_decode(gen, tok, ctx, setting, seed):
    """ctx (N, 64, 5, 8, 8) -> codes (N, 340), frames (N, 10, 64, 64) in [0, 1] (fp16), passes."""
    torch.manual_seed(seed)
    C, Fr = [], []
    for i in range(0, len(ctx), BS):
        with torch.autocast("cuda", dtype=torch.float16):
            c, passes = Mo.run_sampler(gen, ctx[i:i + BS], setting)
            Fr.append(tok.decode(Mo.split_codes(c)).half())
        C.append(c)
    return torch.cat(C), torch.cat(Fr), passes


def detect(frames):
    import evalmetrics as E
    return E.detect(frames[:, None])[:, 0]


@torch.no_grad()
def gen_stage(arm, ckpt, i3d):
    d = outdir(arm, ckpt)
    tok, gen = load_tok(arm), load_gen(arm, ckpt)
    ev = S.EvalSet.cached("dev", splits.seed("dev"), 2048, 64, "train", 16)
    _, ctx_all = encode_batch(tok, ev.frames)
    settings = SETTINGS if ckpt == "gen" else ("fwd2",)
    for s in settings:
        p = os.path.join(d, f"{s}.pt")
        if os.path.exists(p):
            continue
        t = time.time()
        codes, fr, passes = sample_and_decode(gen, tok, ctx_all[:N_VAL], s, seed=1)
        det = detect(fr)
        feats = i3d(fr.float().cpu()) if i3d is not None else None
        cov_ctx = ctx_all[:N_COV].repeat_interleave(K, 0)
        cc, cfr, _ = sample_and_decode(gen, tok, cov_ctx, s, seed=2)
        cdet = detect(cfr).view(N_COV, K, 10, 2, 2)
        torch.save(dict(setting=s, passes=passes, codes=codes.cpu(), frames_u8=(fr.float().clamp(0, 1) * 255).round().byte().cpu(),
                        det=det, cov_det=cdet, cov_codes=cc.view(N_COV, K, -1).cpu(), i3d=feats, sec=time.time() - t), p)
        print(arm, ckpt, s, "passes", passes, round(time.time() - t, 1), "s", flush=True)
        JOB.tick(force=True)
    if ckpt != "gen":
        return
    ceiling_items(tok, ev, d, i3d)
    budget_items(tok, ev, d, i3d)
    # held-out class pairs (M4)
    p = os.path.join(d, "heldout_fwd2.pt")
    if not os.path.exists(p):
        eh = S.EvalSet.cached("dev_heldout", splits.seed("dev") + 1, 512, 64, "heldout", 16)
        _, hctx = encode_batch(tok, eh.frames)
        codes, fr, passes = sample_and_decode(gen, tok, hctx, "fwd2", seed=3)
        cc, cfr, _ = sample_and_decode(gen, tok, hctx[:128].repeat_interleave(K, 0), "fwd2", seed=4)
        torch.save(dict(setting="fwd2", passes=passes, codes=codes.cpu(), frames_u8=(fr.float().clamp(0, 1) * 255).round().byte().cpu(),
                        det=detect(fr), cov_det=detect(cfr).view(128, K, 10, 2, 2)), p)
        JOB.tick(force=True)
    dp_checks(gen, tok, ev, ctx_all, d)
    corrective_information(gen, tok, ev, ctx_all, d)
    coupled_edits(gen, tok, d)


@torch.no_grad()
def ceiling_items(tok, ev, d, i3d):
    """Generator-vs-tokenizer separation (prereg/S1.md section 7 item 5). Two items in the samplers' format, scored the
    same way: sim_truth = simulator videos (the metric floor, no tokenizer); recon_truth = this arm's tokenizer
    reconstruction of the same videos (the best any generator on this arm's codes can score). Values: the recorded
    future of the 2,048 dev contexts; for COV / PREC, 16 fresh simulator futures of contexts 0..255 rendered with the
    context's glyphs (fixed seed, identical for every arm)."""
    if all(os.path.exists(os.path.join(d, f"{k}.pt")) for k in ("sim_truth", "recon_truth")):
        return
    rng = np.random.default_rng(splits.seed("dev") + 99)
    st = np.repeat(ev.state4[:N_COV], K, 0)
    g = ev.glyphs[:N_COV].numpy().repeat(K, 0)
    U = rng.random((len(st), 2, S.KMAX, 2))
    fut = torch.from_numpy(S.simulate(st, U, 11, g)["frames"][:, 1:])          # N_COV*K, 10 (frames 5..14)
    truth = ev.frames[:N_VAL, 5:]
    def rec(x):
        out = []
        for i in range(0, len(x), BS):
            with torch.autocast("cuda", dtype=torch.float16):
                out.append(tok.decode(tok.encode(x[i:i + BS].to(dev))).float().clamp(0, 1).cpu())
        return torch.cat(out)
    for name, f in (("sim_truth", lambda x: x.float()), ("recon_truth", rec)):
        p = os.path.join(d, f"{name}.pt")
        if os.path.exists(p):
            continue
        fr, cfr = f(truth), f(fut)
        torch.save(dict(setting=name, passes=0, frames_u8=(fr.clamp(0, 1) * 255).round().byte(), det=detect(fr),
                        cov_det=detect(cfr).view(N_COV, K, 10, 2, 2), i3d=i3d(fr) if i3d is not None else None), p)
        JOB.tick(force=True)


@torch.no_grad()
def budget_items(tok, ev, d, i3d):
    """Token budget (user request 2026-12-24). The forward sampler generates group g from the context and groups < g
    only, so decoding groups <= g of the fwd2 samples IS a generation with budget 4 / 20 / 84 tokens and 2(g + 1) passes
    (gen_budget{g}). recon_budget{g}: the tokenizer's reconstruction of the true future from groups <= g (its ceiling at
    that budget). Same contexts, metrics and scoring as every other item."""
    src = torch.load(os.path.join(d, "fwd2.pt"), weights_only=False)
    truth = ev.frames[:N_VAL, 5:]
    def dec(codes, g):
        out = []
        for i in range(0, len(codes), BS):
            with torch.autocast("cuda", dtype=torch.float16):
                out.append(tok.decode(Mo.split_codes(codes[i:i + BS].to(dev)), upto=g).float().clamp(0, 1).cpu())
        return torch.cat(out)
    for g in range(3):
        p = os.path.join(d, f"gen_budget{g}.pt")
        if not os.path.exists(p):
            fr = dec(src["codes"], g)
            cfr = dec(src["cov_codes"].reshape(N_COV * K, -1), g)
            torch.save(dict(setting=f"fwd2 groups<={g}", passes=2 * (g + 1), tokens=Mo.OFFS[g + 1], frames_u8=(fr * 255).round().byte(),
                            det=detect(fr), cov_det=detect(cfr).view(N_COV, K, 10, 2, 2), i3d=i3d(fr) if i3d is not None else None), p)
            JOB.tick(force=True)
        p = os.path.join(d, f"recon_budget{g}.pt")
        if not os.path.exists(p):
            codes = encode_batch_codes(tok, truth)
            fr = dec(codes, g)
            torch.save(dict(setting=f"recon groups<={g}", passes=0, tokens=Mo.OFFS[g + 1], frames_u8=(fr * 255).round().byte(),
                            det=detect(fr), cov_det=None, i3d=i3d(fr) if i3d is not None else None), p)
            JOB.tick(force=True)


@torch.no_grad()
def encode_batch_codes(tok, x, bs=256):
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.cat(tok.encode(x[i:i + bs].to(dev)), 1))
    return torch.cat(out)


@torch.no_grad()
def dp_checks(gen, tok, ev, ctx_all, d):
    """B5 checks 1-3: f2c rounds from real codes and from a forward draft; codes and detections at R = 0, 4, 8, 16."""
    p = os.path.join(d, "dp_checks.pt")
    if os.path.exists(p):
        return
    n = 512
    real, _ = encode_batch(tok, ev.frames[:n])
    res = {}
    for start in ("real", "draft"):
        torch.manual_seed(7)
        out = {}
        for i in range(0, n, BS):
            S_ = Mo.Sampler(gen, ctx_all[i:i + BS])
            with torch.autocast("cuda", dtype=torch.float16):
                c = real[i:i + BS].clone() if start == "real" else S_.forward(1)[0]
                done = 0
                for R in (0, 4, 8, 16):
                    c = S_.f2c(c, R - done); done = R
                    out.setdefault(R, []).append((c.clone(), tok.decode(Mo.split_codes(c)).half()))
        res[start] = {R: dict(codes=torch.cat([a for a, _ in v]).cpu(), det=detect(torch.cat([b for _, b in v])),
                              frames_u8=(torch.cat([b for _, b in v]).float().clamp(0, 1) * 255).round().byte().cpu()) for R, v in out.items()}
    # diversity over R: contexts 0..127 x 16 samples from the draft
    torch.manual_seed(8)
    cov = {}
    cctx = ctx_all[:128].repeat_interleave(K, 0)
    for i in range(0, len(cctx), BS):
        S_ = Mo.Sampler(gen, cctx[i:i + BS])
        with torch.autocast("cuda", dtype=torch.float16):
            c = S_.forward(1)[0]; done = 0
            for R in (0, 4, 8, 16):
                c = S_.f2c(c, R - done); done = R
                cov.setdefault(R, []).append(tok.decode(Mo.split_codes(c)).half())
    res["cov_draft"] = {R: detect(torch.cat(v)).view(128, K, 10, 2, 2) for R, v in cov.items()}
    torch.save(res, p)
    JOB.tick(force=True)


@torch.no_grad()
def corrective_information(gen, tok, ev, ctx_all, d):
    """M6 (ARCHITECTURE.md B4) on dev contexts whose future is fully determined by the context frames.
    CI = E[log p(c_oracle | everything else in the draft) - log p(c_oracle | c_<g of the draft, ctx)] over coarse
    tokens (G0, G1) where a forward s = 1 draft differs from the oracle code (the tokenizer's code of the true future).
    Also, on real codes, the generator's own upward predictability: log p(c_i | all other real codes) - log p(c_i | c_<g)."""
    p = os.path.join(d, "corrective_info.json")
    if os.path.exists(p):
        return
    det_ctx = np.flatnonzero(ev.det.all((1, 2)).numpy())[:512]
    oracle, _ = encode_batch(tok, ev.frames[det_ctx])
    ctx = ctx_all[det_ctx]
    torch.manual_seed(9)
    gid = Mo.GROUP_OF.to(dev)
    rows = []
    for i in range(0, len(det_ctx), BS):
        cx, orc = ctx[i:i + BS], oracle[i:i + BS]
        B = len(cx)
        S_ = Mo.Sampler(gen, cx)
        with torch.autocast("cuda", dtype=torch.float16):
            draft = S_.forward(1)[0]
            lp_coarse_d, lp_coarse_r = {}, {}
            for g in (0, 1):
                m = (gid >= g)[None].expand(B, -1)
                lp_coarse_d[g] = gen(cx, draft, m).float().log_softmax(-1)
                lp_coarse_r[g] = gen(cx, orc, m).float().log_softmax(-1)
            ar = torch.arange(B, device=dev)
            for pos in range(Mo.OFFS[2]):
                g = int(gid[pos])
                m = torch.zeros(B, Mo.N_TOK, dtype=torch.bool, device=dev); m[:, pos] = True
                lp_full_d = gen(cx, draft, m).float().log_softmax(-1)[ar, pos]
                lp_full_r = gen(cx, orc, m).float().log_softmax(-1)[ar, pos]
                o = orc[:, pos]
                rows.append(torch.stack([torch.full((B,), pos, device=dev).float(), (draft[:, pos] != o).float(),
                                         lp_full_d[ar, o] - lp_coarse_d[g][ar, pos, o],
                                         lp_full_r[ar, o] - lp_coarse_r[g][ar, pos, o],
                                         torch.arange(i, i + B, device=dev).float()], 1).cpu())
    R = torch.cat(rows).numpy()
    wrong = R[:, 1] == 1
    per_ctx_ci = np.array([R[wrong & (R[:, 4] == c), 2].mean() if (wrong & (R[:, 4] == c)).any() else np.nan for c in range(len(det_ctx))])
    per_ctx_up = np.array([R[R[:, 4] == c, 3].mean() for c in range(len(det_ctx))])
    rng = np.random.default_rng(0)
    def boot(v):
        v = v[~np.isnan(v)]
        b = rng.choice(v, size=(10_000, len(v))).mean(1)
        return dict(est=float(v.mean()), ci95=[float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))], n=int(len(v)))
    out = dict(n_contexts=int(len(det_ctx)), draft_coarse_error_rate=float(wrong.mean()),
               draft_error_rate_by_group=[float(wrong[R[:, 0] < 4].mean()), float(wrong[R[:, 0] >= 4].mean())],
               CI=boot(per_ctx_ci), upward_on_real_codes=boot(per_ctx_up),
               CI_by_group=[float(R[wrong & (R[:, 0] < 4), 2].mean()), float(R[wrong & (R[:, 0] >= 4), 2].mean())])
    json.dump(out, open(p, "w"), indent=1)
    print("CI", json.dumps(out), flush=True)
    JOB.tick(force=True)


@torch.no_grad()
def coupled_edits(gen, tok, d):
    """M7: coarse-event transfer with coupled Gumbel tables on 512 held-out single-intervention pairs (test digits).
    factual: tokenizer codes of a, G0-G1 kept, G2-G3 regenerated (forward s = 1); edited: G0-G1 taken from b's codes,
    G2-G3 regenerated with the same Gumbel table. Same rule for every arm."""
    p = os.path.join(d, "edits.pt")
    if os.path.exists(p):
        return
    src = S.Source(splits.seed("dev") + 17, train=False)
    xa, xb, info = src.pairs(512, "single")
    pos_a, pos_b = src.last_pos
    xa, xb = xa.to(dev), xb.to(dev)
    ca, ctx = encode_batch(tok, xa)
    cb, _ = encode_batch(tok, xb)
    gid = Mo.GROUP_OF.to(dev)
    res = {}
    for name, base in (("factual", ca), ("edited", torch.where((gid <= 1)[None], cb, ca))):
        F_ = []
        for i in range(0, 512, BS):
            S_ = Mo.Sampler(gen, ctx[i:i + BS], gumbel_seed=1000 + i)
            mask = (gid >= 2)[None].expand(len(base[i:i + BS]), -1).clone()
            with torch.autocast("cuda", dtype=torch.float16):
                c, _ = S_.forward(1, base[i:i + BS].clone(), mask, groups=(2, 3))
                F_.append(tok.decode(Mo.split_codes(c)).half())
        res[name] = detect(torch.cat(F_))
    with torch.autocast("cuda", dtype=torch.float16):
        res["oracle_b"] = detect(torch.cat([tok.decode(Mo.split_codes(cb[i:i + BS])).half() for i in range(0, 512, BS)]))
    res.update(info=info, pos_a=torch.as_tensor(pos_a[:, 5:]).float(), pos_b=torch.as_tensor(pos_b[:, 5:]).float())
    torch.save(res, p)
    JOB.tick(force=True)


# ------------------------------------------------------------------------------------------------------------- score
def score_stage(arm, ckpt):
    import evalmetrics as E
    d = outdir(arm, ckpt)
    ev = S.EvalSet.cached("dev", splits.seed("dev"), 2048, 64, "train", 16)
    items = [f for f in sorted(os.listdir(d)) if f.endswith(".pt") and f not in ("dp_checks.pt", "edits.pt")]
    for f in items:
        q = os.path.join(d, f.replace(".pt", ".npz"))
        if os.path.exists(q):
            continue
        r = torch.load(os.path.join(d, f), weights_only=False)
        e = S.EvalSet.cached("dev_heldout", splits.seed("dev") + 1, 512, 64, "heldout", 16) if f.startswith("heldout") else ev
        n = len(r["det"])
        val = E.score(r["det"][:, None], e, np.arange(n), frames=r["frames_u8"].float() / 255)
        cov = E.score(r["cov_det"], e, np.arange(len(r["cov_det"])), cov=True) if r.get("cov_det") is not None else {}
        np.savez(q, **{f"val_{k}": v for k, v in val.items()}, **{f"cov_{k}": v for k, v in cov.items()})
        print("scored", arm, ckpt, f, flush=True)
    dp = os.path.join(d, "dp_checks.pt")
    q = os.path.join(d, "dp_checks.npz")
    if os.path.exists(dp) and not os.path.exists(q):
        r = torch.load(dp, weights_only=False)
        out = {}
        for start in ("real", "draft"):
            for R, v in r[start].items():
                sc = E.score(v["det"][:, None], ev, np.arange(len(v["det"])), frames=v["frames_u8"].float() / 255)
                for k in ("ill", "idn", "det_px"):
                    out[f"{start}_R{R}_{k}"] = sc[k]
                for g in range(4):
                    out[f"{start}_R{R}_hist{g}"] = np.bincount(v["codes"][:, Mo.OFFS[g]:Mo.OFFS[g + 1]].flatten().numpy(), minlength=Mo.VOCAB)
        for R, det in r["cov_draft"].items():
            sc = E.score(det, ev, np.arange(len(det)), cov=True)
            for k in ("cov", "cov_ceiling_ctx", "spread_model", "spread_sim", "prec"):
                out[f"covR{R}_{k}"] = sc[k]
        np.savez(q, **out)
    ed = os.path.join(d, "edits.pt")
    q = os.path.join(d, "edits.json")
    if os.path.exists(ed) and not os.path.exists(q):
        r = torch.load(ed, weights_only=False)
        import metrics as M
        start = r["pos_a"][:, 0]
        trk = {k: M.track_cv(r[k], start) for k in ("factual", "edited", "oracle_b")}
        dg = torch.as_tensor(r["info"][:, 0]).long(); tk = torch.as_tensor(r["info"][:, 1])
        ar = torch.arange(len(dg))
        after = torch.arange(5, 15)[None] > tk[:, None]
        chg = lambda p: p[ar, :, dg]          # n, 10, 2
        oth = lambda p: p[ar, :, 1 - dg]
        def rms_after(p, q):
            e = ((chg(p) - chg(q)) ** 2).sum(-1) * after
            return (e.sum(1) / after.sum(1).clamp_min(1)).sqrt()
        eff = (rms_after(trk["edited"], r["pos_b"]) <= E.EPS_COV).float()
        ref_eff = (rms_after(trk["factual"], r["pos_b"]) <= E.EPS_COV).float()
        fact_ok = (rms_after(trk["factual"], r["pos_a"]) <= E.EPS_COV).float()
        loc_o = (oth(trk["edited"]) - oth(trk["factual"])).norm(dim=-1).mean(1)
        before = ~after
        loc_t = ((trk["edited"] - trk["factual"]).norm(dim=-1).mean(-1) * before).sum(1) / before.sum(1).clamp_min(1)
        has_before = before.any(1)
        out = dict(n=int(len(dg)), EFF=float(eff.mean()), EFF_factual_already_matches_b=float(ref_eff.mean()),
                   factual_matches_a=float(fact_ok.mean()), LOC_o_px=float(loc_o.mean()), LOC_t_px=float(loc_t[has_before].mean()),
                   oracle_b_matches_b=float((rms_after(trk["oracle_b"], r["pos_b"]) <= E.EPS_COV).float().mean()),
                   per_pair=dict(eff=eff.tolist(), loc_o=loc_o.tolist(), loc_t=torch.where(has_before, loc_t, torch.full_like(loc_t, float("nan"))).tolist()))
        json.dump(out, open(q, "w"))


JOB = None


def main():
    global JOB
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gen", "score"))
    ap.add_argument("--arm", required=True, choices="ABCD")
    ap.add_argument("--ckpt", default="gen")
    a = ap.parse_args()
    if a.stage == "gen":
        JOB = ledger.Job(f"S1b eval gen {a.arm} {a.ckpt}")
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ncm_mac", "src"))
        from fvd import I3DFeatures
        gen_stage(a.arm, a.ckpt, I3DFeatures(dev))
        JOB.close()
    else:
        score_stage(a.arm, a.ckpt)


if __name__ == "__main__":
    main()
