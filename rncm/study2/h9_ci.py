"""H9 controlled upward feedback and the corrected CI_fine (prereg/S2.md section 5), Study 1 generators (seed 0).

  gen    (GPU)
    H9: from one fwd1 draft per context, R = 8 rounds of [pass 1: redraw a coarse block S_r; pass 2: redraw the fine set
        F_r given everything]. feedback and blind share draft, weights, context, S_r (b = 2 positions inside one group,
        G0 : G1 drawn 1 : 4), F_r ("full" = G2 u G3, "eighth" = a keyed 1/8 of each), every pass's Gumbel noise, and two
        calls per round; only pass 1's mask differs (feedback: S_r; blind: S_r u G2 u G3). Hashes of (S_r, F_r, noise key)
        are logged per round for both arms and compared (gate). Decoded at R = 0, 4, 8 on dev2 (2,048; ILL, IDN), dev2
        contexts 0..255 x 16 (COV; R = 0 also gives best-of-N headroom) and det2 (512; DET); per-round position error on
        det2 (locator, GPU) for improve / worsen rates; block code-change rates.
    CI_fine: det2 contexts 0..127, every coarse token i (G0 u G1). Conditionals with only i hidden ("fine visible") and
        with i u G2 u G3 hidden ("fine hidden"), on the oracle code set (case a) and on the fwd1 draft (cases b, c).
        Candidates: top-16 under each of the four conditionals, plus the oracle and draft codes. Each candidate v is
        substituted at i into the oracle set; G2-G3 are regenerated with fwd1 and fixed noise; the decoded video's locator
        positions are compared with the oracle-coarse regeneration (consequence class: mean distance <= 1.0 px, then
        unchanged IDN outcome, checked in score). PSNR rule (decode with oracle fine, >= 35 dB) recorded for agreement.
  score  (CPU) ILL / IDN / DET / COV of the H9 items (chunked), best-of-N, IDN of position-equivalent candidates, CI_fine.
usage: venv python rncm/study2/h9_ci.py gen --arm B ; ... score --arm B
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2common as C  # noqa: E402
import models as Mo, ledger  # noqa: E402
from csampler import CSampler, keyed, regenerate, TAG_BLOCK, TAG_FINE, TAG_GROUP  # noqa: E402

dev = torch.device("cuda")
BS = 256
SEED = dict(dev2=41_001, det2=41_002, cov=41_003, ci=41_004)
ROUNDS = 8
N_COV, K = 256, 16
N_CI, TOPK, CLASS_PX, PSNR_EQ = 128, 16, 1.0, 35.0
psnr = lambda a, b: 10 * torch.log10(1 / (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10))
JOB = None


def round_sets(ids, seed, r, variant, dev):
    """S_r: 2 positions inside one coarse group (G0 w.p. 0.2, else G1); F_r: fine set. Keyed on (seed, id, round)."""
    B = len(ids)
    ug = keyed(ids, seed, r, 0, TAG_GROUP, (1,), dev)[:, 0]
    p0 = keyed(ids, seed, r, 0, TAG_BLOCK, (Mo.GROUPS[0],), dev, kind="perm")[:, :2] + Mo.OFFS[0]
    p1 = keyed(ids, seed, r, 1, TAG_BLOCK, (Mo.GROUPS[1],), dev, kind="perm")[:, :2] + Mo.OFFS[1]
    pos = torch.where((ug < 0.2)[:, None], p0, p1)
    blk = torch.zeros(B, Mo.N_TOK, dtype=torch.bool, device=dev).scatter_(1, pos, True)
    gid = Mo.GROUP_OF.to(dev)
    if variant == "full":
        fine = (gid >= 2)[None].expand(B, -1).clone()
    else:
        fine = torch.zeros(B, Mo.N_TOK, dtype=torch.bool, device=dev)
        for g in (2, 3):
            k = max(1, round(Mo.GROUPS[g] / 8))
            fine.scatter_(1, keyed(ids, seed, r, g, TAG_FINE, (Mo.GROUPS[g],), dev, kind="perm")[:, :k] + Mo.OFFS[g], True)
    return blk, fine


def h9_run(gen, ctx, ids, seed, draft, variant, mode, det_cb=None):
    """-> codes at R = 4 and 8, per-round hashes, block change rates, per-round callback outputs; 2 calls per round."""
    S_ = CSampler(gen, ctx, ids, seed)
    gid = Mo.GROUP_OF.to(dev)
    codes = draft.clone()
    out, hashes, chg, per_round = {}, [], [], []
    for r in range(1, ROUNDS + 1):
        blk, fine = round_sets(ids, seed, r, variant, dev)
        h = hashlib.sha1(blk.cpu().numpy().tobytes() + fine.cpu().numpy().tobytes() + str((seed, r)).encode()).hexdigest()[:16]
        hashes.append(h)
        m1 = blk if mode == "feedback" else (blk | (gid >= 2)[None])
        lg = S_.logits(codes, m1)
        new = torch.where(blk, S_.gumbel_draw(lg, blk, 1000 + r, 1), codes)
        chg.append(float(((new != codes) & blk).float().sum() / blk.float().sum()))
        codes = new
        lg = S_.logits(codes, fine)
        codes = torch.where(fine, S_.gumbel_draw(lg, fine, 1000 + r, 2), codes)
        if r in (4, 8):
            out[r] = codes.clone()
        if det_cb is not None:
            per_round.append(det_cb(codes))
    assert S_.passes == 2 * ROUNDS
    return out, hashes, chg, per_round


@torch.no_grad()
def gen_stage(a):
    import evalmetrics as E
    d = os.path.join(C.RUNS2, "h9", a.arm + ("_smoke" if a.limit else "")); os.makedirs(d, exist_ok=True)
    global N_COV, N_CI
    if a.limit:
        N_COV, N_CI = 16, 4
    tok = C.load_tok(a.arm)
    gen = C.load_gen(os.path.join(C.RNCM, "runs", "s1", f"gen_{a.arm}", "gen.pt"))
    pools = dict(dev2=C.dev2(), det2=C.det2())
    meta_p = os.path.join(d, "meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    for pool in ("det2", "dev2", "cov"):
        ev = pools["dev2" if pool == "cov" else pool]
        x = ev.frames[:N_COV] if pool == "cov" else ev.frames[:a.limit or ev.n]
        _, ctx = C.encode(tok, x)
        if pool == "cov":
            ctx = ctx.repeat_interleave(K, 0)
        N = len(ctx)
        ids = torch.arange(N, device=dev)
        sd = SEED[pool]
        draft = torch.cat([CSampler(gen, ctx[i:i + BS], ids[i:i + BS], sd).forward(1)[0] for i in range(0, N, BS)])
        p = os.path.join(d, f"{pool}_R0.pt")
        if not os.path.exists(p):
            fr = C.decode(tok, draft)
            dt = E.detect(fr[:, None])[:, 0]
            torch.save(dict(det=dt.view(N_COV, K, 10, 2, 2) if pool == "cov" else dt, frames_u8=None if pool == "cov" else C.u8(fr)), p)
        for variant in ("full", "eighth"):
            for mode in ("feedback", "blind"):
                key = f"{pool}_{variant}_{mode}"
                if all(os.path.exists(os.path.join(d, f"{key}_R{r}.pt")) for r in (4, 8)):
                    continue
                t = time.time()
                res = {4: [], 8: []}
                hs, chs, prs = [], [], []
                for i in range(0, N, BS):
                    cb = None
                    if pool == "det2":
                        pp = pools["det2"].pos[i:min(i + BS, N), 1:].float()
                        def cb(codes, pp=pp):
                            dd = E.detect(C.decode(tok, codes)[:, None])[:, 0]
                            e1 = (dd - pp).norm(dim=-1).mean(-1); e2 = (dd - pp.flip(2)).norm(dim=-1).mean(-1)
                            return torch.minimum(e1, e2).mean(1)
                    out, h, ch, pr = h9_run(gen, ctx[i:i + BS], ids[i:i + BS], sd, draft[i:i + BS], variant, mode, cb)
                    for r in (4, 8):
                        res[r].append(out[r])
                    hs.append(h); chs.append(ch); prs.append(torch.stack(pr, 1) if pr else None)
                for r in (4, 8):
                    codes = torch.cat(res[r])
                    fr = C.decode(tok, codes)
                    dt = E.detect(fr[:, None])[:, 0]
                    torch.save(dict(det=dt.view(N_COV, K, 10, 2, 2) if pool == "cov" else dt,
                                    frames_u8=None if pool == "cov" else C.u8(fr), codes=codes.short().cpu()), os.path.join(d, f"{key}_R{r}.pt"))
                meta[key] = dict(hashes=hs, block_change=np.mean(chs, 0).tolist(), sec=time.time() - t, calls_per_round=2)
                if pool == "det2":
                    torch.save(torch.cat(prs), os.path.join(d, f"{key}_per_round_pos_err.pt"))
                json.dump(meta, open(meta_p, "w"), indent=1)
                JOB.tick(force=True)
                print(a.arm, key, f"{time.time() - t:.1f}s", flush=True)
    # gate: identical rounds across feedback / blind
    for pool in ("det2", "dev2", "cov"):
        for variant in ("full", "eighth"):
            meta[f"gate_{pool}_{variant}"] = meta[f"{pool}_{variant}_feedback"]["hashes"] == meta[f"{pool}_{variant}_blind"]["hashes"]
    json.dump(meta, open(meta_p, "w"), indent=1)
    assert all(v for k, v in meta.items() if k.startswith("gate_")), "H9 gate failed: rounds differ between arms"
    ci_stage(tok, gen, d, E)
    open(os.path.join(d, "DONE_gen"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


@torch.no_grad()
def ci_stage(tok, gen, d, E):
    p = os.path.join(d, "ci_gen.pt")
    if os.path.exists(p):
        return
    ev = C.det2()
    x = ev.frames[:N_CI]
    oracle, ctx = C.encode(tok, x)
    ids = torch.arange(N_CI, device=dev)
    sd = SEED["ci"]
    draft = CSampler(gen, ctx, ids, sd).forward(1)[0]
    gid = Mo.GROUP_OF.to(dev)
    S_ = CSampler(gen, ctx, ids, sd)
    npos = Mo.OFFS[2]
    lp = {}
    for case, base in (("a", oracle), ("b", draft)):
        for vis in ("full", "hid"):
            L = []
            for i in range(npos):
                m = torch.zeros(N_CI, Mo.N_TOK, dtype=torch.bool, device=dev); m[:, i] = True
                if vis == "hid":
                    m |= (gid >= 2)[None]
                L.append(S_.logits(base, m)[:, i].log_softmax(-1))
            lp[(case, vis)] = torch.stack(L, 1)                              # N_CI, 20, V
    cand = torch.cat([lp[k].topk(TOPK, -1).indices for k in lp] + [oracle[:, :npos, None], draft[:, :npos, None]], -1)   # N_CI, 20, 66
    # reference: oracle coarse, G2-G3 regenerated with fixed noise
    ref_codes = regenerate(gen, ctx, ids, sd, oracle, 1, (2, 3), oracle)
    ref_fr = C.decode(tok, ref_codes)
    ref_det = E.detect(ref_fr[:, None])[:, 0]
    clean_fr = C.decode(tok, oracle)
    trip = []                                                               # unique (context, position, code)
    for c in range(N_CI):
        for i in range(npos):
            for v in torch.unique(cand[c, i]).tolist():
                trip.append((c, i, v))
    trip = torch.tensor(trip, device=dev)
    dist, ps, keep_fr, keep_det = [], [], [], []
    for s in range(0, len(trip), BS):
        t = trip[s:s + BS]
        c, i, v = t[:, 0], t[:, 1], t[:, 2]
        codes = oracle[c].clone()
        codes[torch.arange(len(t), device=dev), i] = v
        rg = regenerate(gen, ctx[c], c, sd, codes, 1, (2, 3), codes)
        fr = C.decode(tok, rg)
        dd = E.detect(fr[:, None])[:, 0]
        rd = ref_det[c.cpu()]
        e1 = (dd - rd).norm(dim=-1).mean(-1); e2 = (dd - rd.flip(2)).norm(dim=-1).mean(-1)
        dist.append(torch.minimum(e1, e2).mean(1))
        ps.append(psnr(C.decode(tok, codes), clean_fr[c.cpu()]))
        keep_fr.append(C.u8(fr)); keep_det.append(dd)
        JOB.tick()
    dist, ps, frames, dets = torch.cat(dist), torch.cat(ps), torch.cat(keep_fr), torch.cat(keep_det)
    pos_eq = dist <= CLASS_PX
    torch.save(dict(trip=trip.cpu(), dist=dist, psnr=ps, pos_eq=pos_eq, frames_u8=frames[pos_eq], det_eq=dets[pos_eq], frames_idx=torch.nonzero(pos_eq)[:, 0],
                    ref_det=ref_det, ref_frames_u8=C.u8(ref_fr), oracle=oracle[:, :npos].cpu(), draft=draft[:, :npos].cpu(),
                    lp={f"{k[0]}_{k[1]}": v.cpu() for k, v in lp.items()}), p)
    JOB.tick(force=True)


def score_stage(a):
    import evalmetrics as E
    d = os.path.join(C.RUNS2, "h9", a.arm + ("_smoke" if a.limit else ""))
    global N_COV
    if a.limit:
        N_COV = 16
    evs = dict(dev2=C.dev2(), det2=C.det2())
    os.makedirs(os.path.join(d, "chunks"), exist_ok=True)
    for f in sorted(os.listdir(d)):
        if not (f.endswith(".pt") and "_R" in f):
            continue
        q = os.path.join(d, f.replace(".pt", ".npz"))
        if os.path.exists(q):
            continue
        r = torch.load(os.path.join(d, f), weights_only=False)
        cache = os.path.join(d, "chunks", f.replace(".pt", ""))
        if f.startswith("cov"):
            sc = C.score_chunked(cache, r["det"], evs["dev2"], cov=True, chunk=32)
            # per-sample ILL for best-of-N headroom (each sample scored as its own video)
            flat = r["det"].reshape(N_COV * K, 10, 2, 2)
            ill = []
            for i in range(0, N_COV, 32):
                j = min(N_COV, i + 32)
                idx = np.repeat(np.arange(i, j), K)
                ill.append(E.score(flat[i * K:j * K][:, None], evs["dev2"], idx)["ill"])
            sc["ill_per_sample"] = np.concatenate(ill).reshape(N_COV, K)
            np.savez(q, **{f"cov_{k}": v for k, v in sc.items()})
        else:
            pool = f.split("_")[0]
            sc = C.score_chunked(cache, r["det"], evs[pool], frames=r["frames_u8"])
            np.savez(q, **{f"val_{k}": v for k, v in sc.items()})
        C.clear_chunks(cache)
        print("scored", a.arm, f, flush=True)
    p = os.path.join(d, "ci_scored.npz")
    if not os.path.exists(p):
        r = torch.load(os.path.join(d, "ci_gen.pt"), weights_only=False, mmap=True)   # 2.4 GB: mmap so a restart is cheap
        ev = evs["det2"]
        trip = r["trip"]
        cidx = trip[r["frames_idx"], 0].numpy()
        ref = C.score_chunked(os.path.join(d, "chunks", "ci_ref"), r["ref_det"], ev, frames=r["ref_frames_u8"])
        # IDN of the position-equivalent candidates (their detections were stored by the GPU stage)
        dets = r["det_eq"]
        # fix 04:20 2026-12-26: one cached file per 256-candidate batch (57,880 candidates; the uncached loop could not
        # finish between this VM's native CPU crashes). Same computation and order as before.
        idn = []
        os.makedirs(os.path.join(d, "chunks"), exist_ok=True)
        for i in range(0, len(cidx), 256):
            q = os.path.join(d, "chunks", f"ci_idn.{i // 256:04d}.npy")
            if not os.path.exists(q):
                idx = cidx[i:i + 256]
                v = np.asarray(E.score(dets[i:i + 256][:, None], ev, idx, frames=r["frames_u8"][i:i + 256].float() / 255)["idn"])
                np.save(q + ".tmp.npy", v); os.replace(q + ".tmp.npy", q)
            idn.append(np.load(q))
        idn = np.concatenate(idn) if idn else np.zeros(0)
        np.savez(p, idn_cand=idn, idn_ref=ref["idn"], cand_ctx=cidx)
    open(os.path.join(d, "DONE_score"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    global JOB
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gen", "score"))
    ap.add_argument("--arm", required=True, choices=("A", "B"))
    ap.add_argument("--limit", type=int, default=0, help="smoke: N contexts per pool, COV 16 x 16, CI 4 contexts")
    a = ap.parse_args()
    if a.stage == "gen":
        JOB = ledger.Job(f"S2 H9 + CI_fine gen {a.arm}{' smoke' if a.limit else ''}", mem_gib=C.MEM_EVAL)
        gen_stage(a)
        JOB.close()
    else:
        score_stage(a)


if __name__ == "__main__":
    main()
