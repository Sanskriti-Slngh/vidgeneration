"""fwd-core evaluation of one 240k generator (prereg/S2.md section 4.2).

  gen    (GPU) on dev2 with controlled noise (identical for every arm): fwd2 and fwd1 (2,048 x 1), fwd2 COV (contexts
         0..255 x 16), the 84-token prefix of fwd2, ceilings (recon_truth of the arm's tokenizer incl. COV of 16 simulator
         futures; sim_truth, cached once), I3D features, sharpness / motion, per-level forward CE (512 contexts), and the
         H6-protocol natural-error substitution table on det2. B_fine: G3 only (4 passes = fwd1 match, 8 = fwd2 match),
         decoded with the null plan; B_ref240 additionally gets the null-plan control of its fwd2 samples.
  score  (CPU) ILL / IDN / DET / COV per item (evalmetrics.score), FVD -> <item>.npz, fvd.json.
Outputs runs/s2/eval/<name>/. usage: venv python rncm/study2/eval2.py gen --name B_flat --tok_arm B_flat --gen PATH
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2common as C  # noqa: E402
import models as Mo, simcoupled as S, ledger  # noqa: E402
from csampler import CSampler  # noqa: E402

dev = torch.device("cuda")
BS, N_VAL, N_COV, K = 256, 2048, 256, 16
SEED_VAL, SEED_COV, SEED_DET = 31_001, 31_002, 31_003
lap = lambda v: (4 * v[..., 1:-1, 1:-1] - v[..., :-2, 1:-1] - v[..., 2:, 1:-1] - v[..., 1:-1, :-2] - v[..., 1:-1, 2:]).abs().mean((1, 2, 3))
mot = lambda v: (v[:, 1:] - v[:, :-1]).abs().mean((1, 2, 3))
psnr = lambda a, b: 10 * torch.log10(1 / (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10))
JOB = None


def done_(d, item):
    return os.path.exists(os.path.join(d, f"{item}.pt"))


def null_plan(tok):
    """per-position modal code of G0-G2 over 4,096 training videos (stream Source(40_999)); B's tokenizer."""
    p = os.path.join(C.RUNS2, "nullplan_B.pt")
    if os.path.exists(p):
        return torch.load(p).to(dev)
    x = S.Source(40_999).single(4096)
    codes, _ = C.encode(tok, x)
    plan = torch.zeros(Mo.N_TOK, dtype=torch.long, device=dev)
    for i in range(Mo.OFFS[3]):
        plan[i] = torch.bincount(codes[:, i], minlength=Mo.VOCAB).argmax()
    torch.save(plan.cpu(), p)
    return plan


def sample(gen, ctx, ids, seed, s, fine_only, plan):
    def f(i):
        c, j = ctx[i:i + BS], ids[i:i + BS]
        S_ = CSampler(gen, c, j, seed)
        if not fine_only:
            return S_.forward(s)[0]
        hide = (Mo.GROUP_OF.to(dev) < 3)[None].expand(len(c), -1)
        codes, _ = S_.forward(4 * s, groups=(3,), hide=hide)
        return torch.where(hide, plan[None].expand_as(codes), codes)
    return torch.cat([f(i) for i in range(0, len(ctx), BS)])


@torch.no_grad()
def gen_stage(a):
    import evalmetrics as E
    sys.path.insert(0, os.path.join(os.path.dirname(C.RNCM), "ncm_mac", "src"))
    from fvd import I3DFeatures
    i3d = I3DFeatures(dev)
    d = os.path.join(C.RUNS2, "eval", a.name + ("_smoke" if a.limit else "")); os.makedirs(d, exist_ok=True)
    global N_VAL, N_COV
    if a.limit:
        N_VAL, N_COV = a.limit, 32
    tok, gen = C.load_tok(a.tok_arm), C.load_gen(a.gen)
    ctx_tok = C.load_tok(a.ctx_arm) if a.ctx_arm else None
    plan = null_plan(C.load_tok("B")) if (a.fine_only or a.name.startswith("B_ref240")) and not a.natural_only else None
    if a.natural_only:      # H6 on the Study 1 generators (prereg 4.3)
        if not done_(d, "natural_errors"):
            r = dict(item="natural_errors", **natural_errors(tok, gen, ctx_tok, E))
            torch.save(r, os.path.join(d, "natural_errors.pt"))
        open(os.path.join(d, "DONE_gen"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        return
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:N_VAL], ctx_tok)
    truth = ev.frames[:N_VAL, 5:].float()

    def save(item, codes=None, fr=None, cov_fr=None, extra=None):
        p = os.path.join(d, f"{item}.pt")
        r = dict(item=item)
        if fr is not None:
            r.update(det=E.detect(fr[:, None])[:, 0], frames_u8=C.u8(fr), i3d=i3d(fr) if item in ("fwd2", "recon_truth") else None, sharp=lap(fr) / lap(truth[:len(fr)]),
                     motion=mot(fr) / mot(truth[:len(fr)]), psnr_truth=psnr(fr, truth[:len(fr)]))
        if cov_fr is not None:
            r["cov_det"] = E.detect(cov_fr[:, None])[:, 0].view(N_COV, K, 10, 2, 2)
        if codes is not None:
            r["codes"] = codes.short().cpu()
        r.update(extra or {})
        torch.save(r, p)
        JOB.tick(force=True)
        print(a.name, item, flush=True)

    done = lambda item: os.path.exists(os.path.join(d, f"{item}.pt"))
    ids = torch.arange(N_VAL, device=dev)
    cids = torch.arange(N_COV * K, device=dev)
    cctx = ctx[:N_COV].repeat_interleave(K, 0)
    for s in (2, 1):
        item = f"fwd{s}"
        if not done(item):
            t = time.time()
            codes = sample(gen, ctx, ids, SEED_VAL, s, a.fine_only, plan)
            cc = sample(gen, cctx, cids, SEED_COV, s, a.fine_only, plan) if s == 2 else None
            save(item, codes, C.decode(tok, codes), C.decode(tok, cc) if cc is not None else None,
                 dict(sec=time.time() - t, passes=(4 * s), cov_codes=cc.short().cpu() if cc is not None else None))
    f2 = torch.load(os.path.join(d, "fwd2.pt"), weights_only=False)
    if not a.fine_only and not done("prefix84"):
        save("prefix84", None, C.decode(tok, f2["codes"].long().to(dev), upto=2),
             C.decode(tok, f2["cov_codes"].long().to(dev), upto=2))
    if plan is not None and not a.fine_only and not done("fwd2_nullplan"):    # B_ref240-null control
        c = torch.where((Mo.GROUP_OF.to(dev) < 3)[None], plan[None], f2["codes"].long().to(dev))
        cc = torch.where((Mo.GROUP_OF.to(dev) < 3)[None], plan[None], f2["cov_codes"].long().to(dev))
        save("fwd2_nullplan", None, C.decode(tok, c), C.decode(tok, cc))
    if not done("recon_truth"):
        rng = np.random.default_rng(C.splits.seed("dev2") + 99)
        st = np.repeat(ev.state4[:N_COV], K, 0)
        g = ev.glyphs[:N_COV].numpy().repeat(K, 0)
        U = rng.random((len(st), 2, S.KMAX, 2))
        fut = torch.from_numpy(S.simulate(st, U, 11, g)["frames"][:, 1:])
        futc, _ = C.encode(tok, torch.cat([ev.frames[:N_COV].repeat_interleave(K, 0)[:, :5], fut], 1))
        save("recon_truth", true, C.decode(tok, true), C.decode(tok, futc))
        simp = os.path.join(shared_dir(a), "sim_truth.pt")
        if not os.path.exists(simp):
            r = dict(item="sim_truth", det=E.detect(truth[:, None])[:, 0], frames_u8=C.u8(truth), i3d=i3d(truth),
                     cov_det=E.detect(fut.float()[:, None])[:, 0].view(N_COV, K, 10, 2, 2))
            torch.save(r, simp)
            np.save(os.path.join(shared_dir(a), "dev2_i3d_real.npy"), r["i3d"])
        if a.fine_only:     # cost of the null plan: true G3 + null G0-G2 vs all true codes
            c = torch.where((Mo.GROUP_OF.to(dev) < 3)[None], plan[None], true)
            save("recon_nullplan", None, C.decode(tok, c))
    if not done("level_ce"):
        nce = min(512, N_VAL)
        vc, vx = true[:nce], ctx[:nce]
        gid = Mo.GROUP_OF.to(dev)[None].expand(nce, -1)
        ce = []
        for g in ((3,) if a.fine_only else range(4)):
            mask = torch.ones_like(gid, dtype=torch.bool) if a.fine_only else gid >= g
            tot = 0.0
            for i in range(0, nce, 128):
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = gen(vx[i:i + 128], vc[i:i + 128], mask[i:i + 128])
                sel = gid[i:i + 128] == g
                tot += F.cross_entropy(lg[sel].float(), vc[i:i + 128][sel], reduction="sum").item()
            ce.append(tot / (nce * Mo.GROUPS[g]))
        save("level_ce", extra=dict(fwd_ce=ce))
    if not a.fine_only and not done("natural_errors"):
        save("natural_errors", extra=natural_errors(tok, gen, ctx_tok, E, n=a.limit or 512))
    open(os.path.join(d, "DONE_gen"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


@torch.no_grad()
def natural_errors(tok, gen, ctx_tok, E, n=512):
    """H6 protocol on det2: substitute the generator's level g (fwd2 sample) into the oracle code set (natural error) vs
    uniformly random codes at the same mismatched positions (random error); decode; locator position error (unordered,
    vs the unique truth) and PSNR vs the clean decode. Also the full generated sample and the oracle reconstruction."""
    ev = C.det2()
    true, ctx = C.encode(tok, ev.frames[:n], ctx_tok)
    ids = torch.arange(n, device=dev)
    gen_c = torch.cat([CSampler(gen, ctx[i:i + BS], ids[i:i + BS], SEED_DET).forward(2)[0] for i in range(0, n, BS)])
    clean = C.decode(tok, true)
    p = ev.pos[:n, 1:].float()

    def pos_err(fr):
        dd = E.detect(fr[:, None])[:, 0]
        e1 = (dd - p).norm(dim=-1).mean(-1); e2 = (dd - p.flip(2)).norm(dim=-1).mean(-1)
        return torch.minimum(e1, e2).mean(1)
    out = dict(oracle_pos_err=pos_err(clean), full_sample_pos_err=pos_err(C.decode(tok, gen_c)), level={})
    rg = torch.Generator(device=dev).manual_seed(SEED_DET + 1)
    rnd = torch.randint(0, Mo.VOCAB, true.shape, generator=rg, device=dev)
    gid = Mo.GROUP_OF.to(dev)
    for g in range(4):
        sel = (gid == g)[None]
        mm = sel & (gen_c != true)
        nat = torch.where(sel, gen_c, true)
        ran = torch.where(mm, rnd, true)
        fn, fr = C.decode(tok, nat), C.decode(tok, ran)
        out["level"][g] = dict(mismatch=(mm.float().sum(1) / sel.sum()).cpu(), natural_pos_err=pos_err(fn), random_pos_err=pos_err(fr),
                               natural_psnr_clean=psnr(fn, clean), random_psnr_clean=psnr(fr, clean))
    return out


def shared_dir(a):
    """cache shared by all full-size evaluations (simulator truth, real I3D features); smoke runs use their own copy."""
    d = os.path.join(C.RUNS2, "eval", "_smoke_shared" if a.limit else "")
    os.makedirs(d, exist_ok=True)
    return d


def score_stage(a):
    import evalmetrics as E
    sys.path.insert(0, os.path.join(os.path.dirname(C.RNCM), "ncm_mac", "src"))
    from fvd import frechet
    d = os.path.join(C.RUNS2, "eval", a.name + ("_smoke" if a.limit else ""))
    global N_COV
    if a.limit:
        N_COV = 32
    ev = C.dev2()
    real = np.load(os.path.join(shared_dir(a), "dev2_i3d_real.npy"))
    fp = os.path.join(d, "fvd.json")
    fvd = json.load(open(fp)) if os.path.exists(fp) else {}
    items = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".pt") and f not in ("level_ce.pt", "natural_errors.pt")]
    if not os.path.exists(os.path.join(shared_dir(a), "sim_truth.npz")):
        items.append(os.path.join(shared_dir(a), "sim_truth.pt"))
    for p in items:
        q = p.replace(".pt", ".npz")
        if os.path.exists(q):
            continue
        r = torch.load(p, weights_only=False)
        out = {}
        cache = os.path.join(os.path.dirname(p), "chunks", os.path.basename(p).replace(".pt", ""))
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        if "det" in r:
            out.update({f"val_{k}": v for k, v in C.score_chunked(cache + "_val", r["det"], ev, frames=r["frames_u8"]).items()})
            for k in ("sharp", "motion", "psnr_truth"):
                if k in r:
                    out[k] = r[k].float().cpu().numpy()
        if r.get("cov_det") is not None:
            out.update({f"cov_{k}": v for k, v in C.score_chunked(cache + "_cov", r["cov_det"], ev, cov=True, chunk=32).items()})
        if r.get("i3d") is not None and r["item"] not in fvd:
            fvd[r["item"]] = frechet(r["i3d"], real)
            json.dump(fvd, open(fp, "w"), indent=1)
        np.savez(q, **out)
        print("scored", a.name, os.path.basename(p), flush=True)
    open(os.path.join(d, "DONE_score"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    global JOB
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gen", "score"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--tok_arm")
    ap.add_argument("--gen")
    ap.add_argument("--ctx_arm", default=None)
    ap.add_argument("--fine_only", action="store_true")
    ap.add_argument("--natural_only", action="store_true", help="only the H6 natural-error table (Study 1 generators)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: N contexts (COV 32 x 16); output <name>_smoke")
    a = ap.parse_args()
    if a.stage == "gen":
        JOB = ledger.Job(f"S2 eval gen {a.name}{' smoke' if a.limit else ''}", mem_gib=C.MEM_EVAL)
        gen_stage(a)
        JOB.close()
    else:
        score_stage(a)


if __name__ == "__main__":
    main()
