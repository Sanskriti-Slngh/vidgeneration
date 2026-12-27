"""Study 3 evaluation of one generator (S3-1 / S3-2; PREREG.md, MECHANISM.md 3.4).

  std    (GPU) dev2, 8-pass arm sampler (s3sampler): fwd2 2,048 x 1 (detections + frames for ILL / IDN / DET), COV 256 x 16,
         per-level forward CE (S-free arms), tokenizer ceiling (recon_truth incl. COV of 16 simulator futures; reused
         read-only from Study 2 for the frozen seed-0 tokenizers).
  p3     (GPU) dev3ev contexts 0..255, Phase 3 items:
           nested   P = 16 S keys x F = 8 R keys (unique per (p, f)) -> 32,768 samples
           coupled  16 key pairs (a, alpha), (a, beta), (b, alpha), (b, beta) -> 16,384 samples
           per sample (GPU side): locator detections, glyph-fit event readout (simevents.events_gpu), identity table
           (cos of the crop at each detection with each glyph), appearance (8 x 8 pooled crops assigned to the glyph they
           match, frame-averaged) and sharpness. Frames are not stored.
           pathway (G6): first-realization-pass token KL between two S draws, 512 dev2 contexts; G-LAT posterior gain
           masked family (hier / mask arms; dev2 COV contexts 0..255 x 16, Study 2's D1 COV protocol, fwd1 draft):
             gen, masked (G2 drawn all-hidden, G3 with G0 / G1 hidden; draft prefix decoded), masked_reenc (prefix
             re-inferred by re-encoding the decoded masked video), masked_up (G-MASK only: prefix re-drawn by the
             trained upward pattern given the masked G2, G3)
  score  (CPU) std items: evalmetrics ILL / IDN / DET / COV (s2common.score_chunked); p3 items: legal-graph tracked
         trajectories; masked-family COV.
Outputs runs/s3/eval/<name>/. usage: venv python rncm/study3/eval3.py gen --name X --arm hier --tok A_ovr --gen PATH
"""
import argparse, json, os, sys, time
# CPU score stage (fix 2026-12-26 19:50): on this VM, importing simevents with CUDA_VISIBLE_DEVICES=-1 makes pickle.load of
# the evaluation pools crash natively (access violation, reproducible; with the device visible it loads). The score
# stage therefore un-hides the device but disables CUDA in-process (is_available -> False, Tensor.cuda raises), so it
# can never use the GPU; it asserts at exit that CUDA was never initialized.
_CPU_ONLY = len(sys.argv) > 1 and sys.argv[1] == "score"
if _CPU_ONLY and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    os.environ.pop("CUDA_VISIBLE_DEVICES")
import numpy as np
import torch
if _CPU_ONLY:
    torch.cuda.is_available = lambda: False

    def _no_cuda(*a, **k):
        raise RuntimeError("CUDA disabled in the CPU score stage")
    torch.Tensor.cuda = _no_cuda
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3common as C  # noqa: E402
import models as Mo, simcoupled as S, ledger  # noqa: E402
import latent_gen as LG, s3sampler as SS, simevents as SE  # noqa: E402
from csampler import CSampler, regenerate  # noqa: E402

dev = torch.device("cuda")
BS = 256
N_VAL, N_COV, K_COV = 2048, 256, 16
N_P3, P_S, F_R, N_PAIR = 256, 16, 8, 16
SEED_VAL, SEED_COV, SEED_P3, SEED_CPL, SEED_PATH, SEED_MASKED = 41_001, 41_002, 41_003, 41_004, 41_005, 41_006
lap = lambda v: (4 * v[..., 1:-1, 1:-1] - v[..., :-2, 1:-1] - v[..., 2:, 1:-1] - v[..., 1:-1, :-2] - v[..., 1:-1, 2:]).abs().mean((1, 2, 3))
JOB = None


def out_dir(name, smoke=False):
    d = os.path.join(C.RUNS3, "eval", name + ("_smoke" if smoke else ""))
    os.makedirs(d, exist_ok=True)
    return d


def load_gen(arm, path):
    g = LG.AOGenS(arm) if arm in ("lat", "noise", "naive") else Mo.AOGen()
    g.load_state_dict(torch.load(path, map_location="cpu"))
    return g.to(dev).eval()


def batched_sample(gen, arm, ctx, ids, s_seed, r_seed):
    return torch.cat([SS.sample(gen, arm, ctx[i:i + BS], ids[i:i + BS], s_seed, r_seed)[0] for i in range(0, len(ctx), BS)])


def tick():
    if JOB is not None:
        JOB.tick(force=True)


# ------------------------------------------------------------------------------------------------------------ std
@torch.no_grad()
def std_stage(a, d, tok, gen):
    import evalmetrics as E
    ev = C.dev2()
    nv = a.limit or N_VAL
    nc = 32 if a.limit else N_COV
    true, ctx = C.encode(tok, ev.frames[:nv])
    done = lambda item: os.path.exists(os.path.join(d, f"{item}.pt"))
    if not done("tokgates"):                       # G1 / G2 / G3 inputs of this run's tokenizer (deterministic encoding)
        ft = ev.frames[:nv, 5:].float()
        ps = lambda r: (10 * torch.log10(1 / (r - ft).pow(2).flatten(1).mean(1).clamp_min(1e-10))).mean().item()
        torch.save(dict(item="tokgates", tok=a.tok, codes=true.short().cpu(), n_videos=nv,
                        psnr_upto={up: ps(C.decode(tok, true, upto=up)) for up in range(4)},
                        psnr_mean_video=ps(ft.mean(0, keepdim=True).expand_as(ft))), os.path.join(d, "tokgates.pt"))
        tick()
    if not done("fwd2"):
        t = time.time()
        ids = torch.arange(nv, device=dev)
        codes = batched_sample(gen, a.arm, ctx, ids, SEED_VAL, SEED_VAL + 500)
        fr = C.decode(tok, codes)
        cids = torch.arange(nc * K_COV, device=dev)
        cc = batched_sample(gen, a.arm, ctx[:nc].repeat_interleave(K_COV, 0), cids, SEED_COV, SEED_COV + 500)
        cfr = C.decode(tok, cc)
        torch.save(dict(item="fwd2", det=E.detect(fr[:, None])[:, 0], frames_u8=C.u8(fr), codes=codes.short().cpu(),
                        cov_det=E.detect(cfr[:, None])[:, 0].view(nc, K_COV, 10, 2, 2), sharp=lap(fr) / lap(ev.frames[:nv, 5:].float()),
                        sec=time.time() - t), os.path.join(d, "fwd2.pt"))
        tick(); print(a.name, "fwd2", flush=True)
    if a.arm in ("hier", "mask", "flat") and not done("level_ce"):
        n = min(512, nv)
        gid = Mo.GROUP_OF.to(dev)[None].expand(n, -1)
        ce = []
        for g in range(4):
            tot = 0.0
            for i in range(0, n, 128):
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = gen(ctx[i:i + 128], true[i:i + 128], (gid >= g)[i:i + 128])
                sel = gid[i:i + 128] == g
                tot += F.cross_entropy(lg[sel].float(), true[i:i + 128][sel], reduction="sum").item()
            ce.append(tot / (n * Mo.GROUPS[g]))
        torch.save(dict(item="level_ce", fwd_ce=ce), os.path.join(d, "level_ce.pt")); tick()
    if a.tok not in ("A", "A_ovr") and not done("recon_truth"):          # new tokenizer: its own ceiling
        rng = np.random.default_rng(C.C2.splits.seed("dev2") + 99)            # Study 2's recon_truth futures
        st = np.repeat(ev.state4[:nc], K_COV, 0)
        g = ev.glyphs[:nc].numpy().repeat(K_COV, 0)
        U = rng.random((len(st), 2, S.KMAX, 2))
        fut = torch.from_numpy(S.simulate(st, U, 11, g)["frames"][:, 1:])
        futc, _ = C.encode(tok, torch.cat([ev.frames[:nc].repeat_interleave(K_COV, 0)[:, :5], fut], 1))
        rfr = C.decode(tok, true)
        torch.save(dict(item="recon_truth", det=E.detect(rfr[:, None])[:, 0], frames_u8=C.u8(rfr),
                        cov_det=E.detect(C.decode(tok, futc)[:, None])[:, 0].view(nc, K_COV, 10, 2, 2),
                        psnr=(10 * torch.log10(1 / (rfr - ev.frames[:nv, 5:].float()).pow(2).flatten(1).mean(1).clamp_min(1e-10)))),
                   os.path.join(d, "recon_truth.pt")); tick()


# ------------------------------------------------------------------------------------------------------------ p3
@torch.no_grad()
def features(frames10, pool, i, det):
    """per-sample GPU-side measures for k samples of dev3ev context i."""
    import metrics as M
    k = frames10.shape[0]
    evr = SE.events_gpu(frames10, pool, i, det, device="cuda")
    gl = pool.glyphs[i].to(dev).float()                                 # 2, 32, 32
    fr = frames10.to(dev).float()
    crops = torch.stack([M.crops(fr, det[:, :, [j, j]].cpu())[:, :, 0] for j in range(2)], 2)   # positions on CPU (metrics.crops)   # k, 10, 2det, 32, 32
    cos = F.cosine_similarity(crops.flatten(-2)[:, :, :, None], gl.flatten(-2)[None, None, None], dim=-1, eps=1e-6)  # k,10,2det,2gl
    own_det = cos.argmax(2)                                             # k, 10, 2gl: which detection matches glyph g
    pooled = F.avg_pool2d(crops.reshape(-1, 1, 32, 32), 4).view(k, 10, 2, 64)
    app = torch.stack([pooled[torch.arange(k)[:, None], torch.arange(10)[None], own_det[..., g]] for g in range(2)], 2).mean(1)  # k, 2, 64
    return dict(det=det.cpu().half(), tracked=evr["tracked"].float().numpy().astype(np.float32), ev_cls=evr["cls"], ev_cell=evr["cell"], ev_reason=evr["reason"], ev_presence=evr["presence"],
                ev_blend=evr["blend"], idcos=cos.cpu().half(), app=app.cpu().half(), sharp=lap(fr).cpu())


def s_state_of(arm, st):
    """(B, 20) int16 identity of the shared early variable S as drawn (amendment S3-A, review finding 4): hier / mask the
    G0 u G1 codes (positions 0..19); flat the codes at its S positions (positions + values, (B, 40)); lat the 20 latent
    ids; noise / naive the 20 nu ids."""
    if arm in ("hier", "mask"):
        return st["codes"][:, :20].short()
    if arm == "flat":
        return torch.cat([st["s_pos"], torch.gather(st["codes"], 1, st["s_pos"])], 1).short()
    return st["s"].short()


def p3_item(a, d, name, tok, gen, ctx_all, pool, n_ctx, slots, s_seed, r_seed):
    """slots: list of (s_slot, r_slot) per sample; every context gets the same slot list. Key ids per row:
    S id = 10^6 i + s_slot, R id = 10^6 i + r_slot, with fixed seeds, so rows sharing (i, s_slot) share S exactly and
    every R draw is its own keyed stream. Saves <name>.pt."""
    import evalmetrics as E
    p = os.path.join(d, f"{name}.pt")
    if os.path.exists(p):
        return
    t = time.time()
    k = len(slots)
    sl = torch.tensor(slots, device=dev)
    res = {}
    per = max(1, BS // k)
    for i0 in range(0, n_ctx, per):
        cs = list(range(i0, min(n_ctx, i0 + per)))
        c = torch.cat([ctx_all[i:i + 1].expand(k, -1, -1, -1, -1) for i in cs])
        base = torch.cat([torch.full((k,), 10 ** 6 * i, device=dev, dtype=torch.long) for i in cs])
        s_ids = base + sl[:, 0].repeat(len(cs)); r_ids = base + sl[:, 1].repeat(len(cs))
        outs = [SS.sample(gen, a.arm, c[j:j + BS], s_ids[j:j + BS], s_seed, r_seed, r_ids[j:j + BS]) for j in range(0, len(c), BS)]
        codes = torch.cat([o[0] for o in outs])
        s_state = torch.cat([s_state_of(a.arm, o[1]) for o in outs])     # the S actually drawn, per row (design check)
        fr = C.decode(tok, codes)
        det = E.detect(fr[:, None])[:, 0]
        for q, i in enumerate(cs):
            f = features(fr[q * k:(q + 1) * k], pool, i, det[q * k:(q + 1) * k])
            f["codes_S"] = codes[q * k:(q + 1) * k, :20].short().cpu() if a.arm in ("hier", "mask") else None
            f["S_state"] = s_state[q * k:(q + 1) * k].cpu()
            for kk, v in f.items():
                res.setdefault(kk, []).append(v)
        if i0 % 16 == 0:
            tick(); print(a.name, name, i0, f"{time.time() - t:.0f}s", flush=True)
    out = {kk: (torch.stack(v) if isinstance(v[0], torch.Tensor) else (np.stack(v) if v[0] is not None else None)) for kk, v in res.items()}
    out.update(item=name, slots=slots, s_seed=s_seed, r_seed=r_seed, n_ctx=n_ctx, sec=time.time() - t)
    torch.save(out, p)
    tick()


@torch.no_grad()
def pathway(a, d, tok, gen):
    p = os.path.join(d, "pathway.pt")
    if os.path.exists(p):
        return
    ev = C.dev2()
    n = 64 if a.limit else 512
    true, ctx = C.encode(tok, ev.frames[:n])
    ids = torch.arange(n, device=dev)
    kls = []
    for i in range(0, n, 128):
        la = SS.first_r_logprobs(gen, a.arm, ctx[i:i + 128], ids[i:i + 128], SEED_PATH)
        lb = SS.first_r_logprobs(gen, a.arm, ctx[i:i + 128], ids[i:i + 128], SEED_PATH + 1)
        kls.append(SS.mean_token_kl(la, lb).cpu())
    out = dict(kl_swap=float(torch.cat(kls).mean()))
    if a.arm == "lat":
        gains = []
        for i in range(0, n, 128):
            c, x = true[i:i + 128], ctx[i:i + 128]
            zq, _, idx = gen.post.eval()(x, c)
            other = idx.roll(1, 0)
            allh = torch.ones_like(c, dtype=torch.bool)
            noh = torch.zeros(idx.shape, dtype=torch.bool, device=dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lo, _ = gen.forward_s(x, c, allh, gen.s_embed_ids(idx), noh)
                lx, _ = gen.forward_s(x, c, allh, gen.s_embed_ids(other), noh)
            ce_o = F.cross_entropy(lo.float().reshape(-1, Mo.VOCAB), c.reshape(-1), reduction="none").view(c.shape).mean(1)
            ce_x = F.cross_entropy(lx.float().reshape(-1, Mo.VOCAB), c.reshape(-1), reduction="none").view(c.shape).mean(1)
            gains.append((ce_x - ce_o).cpu())
        out["posterior_gain"] = float(torch.cat(gains).mean())
        out["latent_live_codes"] = int((gen.post.vq.cs > 0.1).sum())          # EMA count > 0.1 per step (restarts start at 0.05)
    torch.save(out, p); tick()
    print(a.name, "pathway", out, flush=True)


@torch.no_grad()
def masked_family(a, d, tok, gen):
    import evalmetrics as E
    if a.arm not in ("hier", "mask"):
        return
    ev = C.dev2()
    nc = 32 if a.limit else N_COV
    true, ctx = C.encode(tok, ev.frames[:nc])
    cids = torch.arange(nc * K_COV, device=dev)
    cctx = ctx.repeat_interleave(K_COV, 0)
    sdc = SEED_MASKED
    gid = Mo.GROUP_OF.to(dev)
    items = ["gen", "masked", "masked_reenc"] + (["masked_up"] if a.arm == "mask" else [])
    todo = [x for x in items if not os.path.exists(os.path.join(d, f"cov_{x}.pt"))]
    if not todo:
        return
    draft = torch.cat([CSampler(gen, cctx[i:i + BS], cids[i:i + BS], sdc).forward(1)[0] for i in range(0, len(cids), BS)])
    masked = torch.cat([regenerate(gen, cctx[i:i + BS], cids[i:i + BS], sdc, draft[i:i + BS], 1, (2, 3), draft[i:i + BS], hide_prefix=True)
                        for i in range(0, len(cids), BS)])
    for X in todo:
        if X == "gen":
            codes = draft
        elif X == "masked":
            codes = masked
        elif X == "masked_reenc":
            fr = C.decode(tok, masked)
            x15 = torch.cat([ev.frames[:nc].repeat_interleave(K_COV, 0)[:, :5], fr], 1)
            re, _ = C.encode(tok, x15)
            codes = torch.where((gid <= 1)[None], re, masked)
        else:          # masked_up: G0 u G1 redrawn given the masked G2, G3 (G-MASK's trained c/v/v pattern)
            hide = (gid <= 1)[None].expand(len(cids), -1)
            codes = torch.cat([CSampler(gen, cctx[i:i + BS], cids[i:i + BS], sdc + 1).forward(1, masked[i:i + BS].clone(), hide[i:i + BS].clone(), groups=(0, 1))[0]
                               for i in range(0, len(cids), BS)])
        fr = C.decode(tok, codes)
        torch.save(dict(X=X, cov_det=E.detect(fr[:, None])[:, 0].view(nc, K_COV, 10, 2, 2), codes=codes.short().cpu()),
                   os.path.join(d, f"cov_{X}.pt"))
        tick(); print(a.name, "masked family", X, flush=True)


@torch.no_grad()
def p3_stage(a, d, tok, gen):
    pool = SE.p3_pool(a.pool)
    n = 8 if a.limit else N_P3
    _, ctx = C.encode(tok, pool.frames[:n])
    nested = [(p, 1000 + 10 * p + f) for p in range(P_S) for f in range(F_R)]        # S slot p; R slot unique per (p, f)
    p3_item(a, d, "nested", tok, gen, ctx, pool, n, nested, SEED_P3, SEED_P3 + 1)
    pairs = []
    for q in range(N_PAIR):
        sa, sb, ra, rb = 100 + 2 * q, 101 + 2 * q, 5000 + 2 * q, 5001 + 2 * q
        pairs += [(sa, ra), (sa, rb), (sb, ra), (sb, rb)]
    p3_item(a, d, "coupled", tok, gen, ctx, pool, n, pairs, SEED_CPL, SEED_CPL + 1)
    pathway(a, d, tok, gen)
    masked_family(a, d, tok, gen)


# ------------------------------------------------------------------------------------------------------------ score
def score_stage(a):
    import evalmetrics as E
    torch.set_num_threads(4)
    d = out_dir(a.name, bool(a.limit))
    ev = C.dev2()
    for item in ("fwd2", "recon_truth"):
        p = os.path.join(d, f"{item}.pt")
        q = os.path.join(d, f"{item}.npz")
        if not os.path.exists(p) or os.path.exists(q):
            continue
        r = torch.load(p, weights_only=False)
        cache = os.path.join(d, "chunks", item); os.makedirs(os.path.dirname(cache), exist_ok=True)
        out = {f"val_{k}": v for k, v in C.score_chunked(cache + "_val", r["det"], ev, frames=r["frames_u8"]).items()}
        out.update({f"cov_{k}": v for k, v in C.score_chunked(cache + "_cov", r["cov_det"], ev, cov=True, chunk=32).items()})
        np.savez(q, **out); print("scored", a.name, item, flush=True)
    for X in ("gen", "masked", "masked_reenc", "masked_up"):
        p = os.path.join(d, f"cov_{X}.pt"); q = os.path.join(d, f"cov_{X}.npz")
        if not os.path.exists(p) or os.path.exists(q):
            continue
        r = torch.load(p, weights_only=False)
        cache = os.path.join(d, "chunks", f"cov_{X}")
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(q, **{f"cov_{k}": v for k, v in C.score_chunked(cache, r["cov_det"], ev, cov=True, chunk=32).items()})
        print("scored", a.name, "cov", X, flush=True)
    pool = SE.p3_pool(a.pool)
    for item in ("nested", "coupled"):
        p = os.path.join(d, f"{item}.pt"); q = os.path.join(d, f"{item}_tracked.npz")
        if not os.path.exists(p) or os.path.exists(q):
            continue
        r = torch.load(p, weights_only=False)
        if r.get("tracked") is not None:                               # tracked on the GPU side (events_gpu)
            np.savez(q, tracked=np.asarray(r["tracked"])); print("tracked (from gen stage)", a.name, item, flush=True)
            continue
        det = r["det"].float()                                          # n, k, 10, 2, 2
        parts = []
        for i in range(det.shape[0]):
            cp = os.path.join(d, "chunks", f"{item}_trk{i:04d}.npy")
            if not os.path.exists(cp):
                tp = SE.track(pool, [i], det[i:i + 1])[0].numpy().astype(np.float32)   # k, 11, 2, 2
                np.save(cp + ".tmp.npy", tp); os.replace(cp + ".tmp.npy", cp)
            parts.append(np.load(cp))
        np.savez(q, tracked=np.stack(parts)); print("tracked", a.name, item, flush=True)
    open(os.path.join(d, "DONE_score" + a.marker), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    global JOB
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gen", "score"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--arm", choices=("hier", "mask", "flat", "lat", "noise", "naive"))
    ap.add_argument("--tok")
    ap.add_argument("--gen")
    ap.add_argument("--parts", default="std,p3")
    ap.add_argument("--limit", type=int, default=0)
    # completion-marker suffix (2026-12-26, S3-1 hold): a std-only evaluation of an arm that also has a Phase 3
    # evaluation (GHIER_s41) writes DONE_gen_std / DONE_score_std, so the later std,p3 job (DONE_gen / DONE_score) is not
    # skipped. Default "" keeps every existing marker unchanged.
    ap.add_argument("--marker", default="")
    # amendment S3-A: Phase 3 items on another event pool (dev3t); outputs go to runs/s3/eval/<name>__<pool>, so the
    # dev3ev outputs are never touched. Default dev3ev = the preregistered behaviour.
    ap.add_argument("--pool", default="dev3ev", choices=("dev3ev", "dev3t"))
    a = ap.parse_args()
    if a.pool != "dev3ev":
        a.name = f"{a.name}__{a.pool}"
    if a.stage == "score":
        score_stage(a)
        assert not torch.cuda.is_initialized(), "CUDA was initialized in the CPU score stage"
        return
    JOB = ledger.Job(f"S3 eval {a.name}{' smoke' if a.limit else ''}", mem_gib=C.MEM_EVAL)
    d = out_dir(a.name, bool(a.limit))
    json.dump(vars(a), open(os.path.join(d, "config.json"), "w"), indent=1)
    tok, gen = C.load_tok(a.tok), load_gen(a.arm, a.gen)
    if "std" in a.parts:
        std_stage(a, d, tok, gen)
    if "p3" in a.parts:
        p3_stage(a, d, tok, gen)
    open(os.path.join(d, "DONE_gen" + a.marker), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    JOB.close()


if __name__ == "__main__":
    main()
