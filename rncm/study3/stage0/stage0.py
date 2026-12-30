"""Stage 0 GPU stage (PROTOCOL_STAGE0.md): training-free self-consistency revision on G-FLAT. Existing checkpoints only, no
training, dev2 contexts only (confirm3 sealed). Own ledger results/s3/stage0/gpu_ledger.json, cap 1.5 h (approval
2026-12-29); no closed ledger is written. Legality / VREF scoring happens offline on the CPU (stage0_analyze.py).

  Part T  contexts 0..NT-1 (default 255; F2 valid futures exist), 4 base samples each: coarse PLL s_i for the 20 coarse
          positions; for each coarse position, substitution by the nearest stored valid future's token + fine refit under
          K_T keys, and the unsubstituted control under the same keys; detections saved.
  Part R  contexts 0..NR-1 (default 511), 4 base samples each: BASE, BoN-2/3/4 (coarse-PLL selection), REV-G-1/2
          (guided: lowest-s_i positions), REV-R-1/2 (random positions; same keys and acceptance); detections, sample-0
          frames, scores, acceptance; per-component GPU timings for the latency accounting.
usage: python stage0.py --seed 40 [--profile] [--nt 256] [--nr 512] [--kt 3]
"""
import os, sys, time, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.dirname(HERE)
sys.path.insert(0, S3)
import s3common as C  # noqa: E402  (points the env at the Study 3 ledger; re-pointed below before any Job exists)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import models as Mo  # noqa: E402
import s3sampler as SP  # noqa: E402
import evalmetrics as EM  # noqa: E402

# ------------------------------------------------------------------ ledger: own file, cap 1.5 h
RES = os.path.join(C.RES3, "stage0")
RUNS = os.path.join(C.RUNS3, "stage0")
os.makedirs(RES, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
LEDGER = os.path.join(RES, "gpu_ledger.json")
CAP = 1.5
os.environ["RNCM_LEDGER"], os.environ["RNCM_LEDGER_CAP"] = LEDGER, str(CAP)
os.environ["RNCM_CRASH_LOG"] = os.path.join(RES, "cpu_crash_log.jsonl")
C.ledger.PATH, C.ledger.CAP_H = LEDGER, CAP
assert C.ledger.PATH.endswith(os.path.join("s3", "stage0", "gpu_ledger.json")) and C.ledger.CAP_H == 1.5

dev = torch.device("cuda")
NC_, NF = 20, Mo.N_TOK - 20            # coarse = groups 0, 1 (positions 0..19); fine = 20..339
B_PER = 4                              # base samples per context
S_SEED, R_SEED = 74_101, 74_102        # base samples (BoN candidate j: + 10 j)
T_REFIT = 74_301                       # + e: Part T refit keys
REV_RES, REV_REFIT, REV_RAND = 74_201, 74_311, 74_401   # + r: revision resample / refit / random positions
TAG_REFIT, TAG_RES = 950, 960
ARMS = ("BASE", "BoN2", "BoN3", "BoN4", "REVG1", "REVG2", "REVR1", "REVR2")
PASSES = dict(BASE=8, BoN2=56, BoN3=84, BoN4=112, REVG1=53, REVG2=78, REVR1=53, REVR2=78)


class Timer:
    """GPU time per component (CUDA-synchronized) and rows processed (sample-passes = rows x passes)."""
    def __init__(self):
        self.t, self.rows = {}, {}

    def run(self, name, rows, fn, *a, **k):
        torch.cuda.synchronize(); t0 = time.time()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        self.t[name] = self.t.get(name, 0.0) + time.time() - t0
        self.rows[name] = self.rows.get(name, 0) + rows
        return out

    def per_row_ms(self):
        return {k: 1000 * self.t[k] / max(self.rows[k], 1) for k in self.t}


def fwd(gen, ctx, codes, mask):
    with torch.autocast("cuda", dtype=torch.float16):
        return gen(ctx, codes, mask).float()


@torch.no_grad()
def score_coarse(gen, ctx, codes, chunk=256):
    """s (B, 20): log p(x_i | x_-i, c), one pass per coarse position with only that position masked."""
    B = len(codes)
    out = torch.empty(B * NC_, device=dev)
    ar = torch.arange(B * NC_, device=dev)
    for a in range(0, B * NC_, chunk):
        r = ar[a:a + chunk]
        b, p = r // NC_, r % NC_
        cc = codes[b]
        m = torch.zeros(len(r), Mo.N_TOK, dtype=torch.bool, device=dev)
        m[torch.arange(len(r), device=dev), p] = True
        lg = fwd(gen, ctx[b], cc, m)
        sel = lg[torch.arange(len(r), device=dev), p].log_softmax(-1)
        out[a:a + len(r)] = sel.gather(-1, cc[torch.arange(len(r), device=dev), p][:, None])[:, 0]
    return out.view(B, NC_)


@torch.no_grad()
def refit_fine(gen, ctx, codes, ids, seed):
    """regenerate the 320 fine positions (19 / 45 / 75 / 181 in 4 passes, keyed order) given context + 20 coarse tokens."""
    kd = SP.KeyDraw(ids, seed, dev)
    order = kd.perm(NF) + NC_
    mask = torch.zeros(len(codes), Mo.N_TOK, dtype=torch.bool, device=dev)
    mask[:, NC_:] = True
    out, _ = SP._commit_positions(gen, ctx, codes.clone(), mask, order, SP.R_COUNTS_HIER, kd, TAG_REFIT)
    return out


@torch.no_grad()
def resample(gen, ctx, codes, P, ids, seed):
    """mask positions P (B, k) and draw them from the model's conditionals in one pass (keyed Gumbel, T = 1)."""
    mask = torch.zeros(len(codes), Mo.N_TOK, dtype=torch.bool, device=dev)
    mask.scatter_(1, P, True)
    lg = fwd(gen, ctx, codes, mask)
    draw = SP.KeyDraw(ids, seed, dev).gumbel(lg, TAG_RES, 1)
    return torch.where(mask, draw, codes)


@torch.no_grad()
def decode_detect(tok, codes, frames_out=False):
    fr = C.decode(tok, codes, bs=256)                       # CPU float (n, 10, 64, 64)
    det = EM.detect(fr[:, None])[:, 0]                       # (n, 10, 2, 2)
    return (det.numpy().astype(np.float32), C.u8(fr).numpy()) if frames_out else det.numpy().astype(np.float32)


def nearest_future(det, fut_pos, cidx):
    """order-invariant trajectory distance of raw detections (n, 10, 2, 2) to the 16 stored futures of each context."""
    d = torch.as_tensor(det)[:, None]                                            # n, 1, 10, 2, 2
    F = torch.stack([fut_pos[c * 16:(c + 1) * 16, 1:] for c in cidx]).float()   # n, 16, 10, 2, 2
    a = ((d - F) ** 2).sum(-1).mean(-1)                                          # n, 16, 10
    b = ((d - F.flip(-2)) ** 2).sum(-1).mean(-1)
    return torch.minimum(a, b).mean(-1).sqrt().argmin(1)                         # n


def flops_per_pass(gen, ctx, codes):
    from torch.utils.flop_counter import FlopCounterMode
    m = torch.zeros(1, Mo.N_TOK, dtype=torch.bool, device=dev); m[:, 0] = True
    with FlopCounterMode(display=False) as fc:
        fwd(gen, ctx[:1], codes[:1], m)
    return int(fc.get_total_flops())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=(40, 41))
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--nt", type=int, default=256)
    ap.add_argument("--nr", type=int, default=512)
    ap.add_argument("--kt", type=int, default=3)
    ap.add_argument("--chunk_ctx", type=int, default=32)
    a = ap.parse_args()
    if a.profile:
        a.nt = a.nr = 16
    tag = f"GFLAT_s{a.seed}" + ("_profile" if a.profile else "")
    outd = os.path.join(RUNS, tag)
    os.makedirs(outd, exist_ok=True)
    job = C.ledger.Job(f"Stage 0 {tag}", mem_gib=10.0)
    t_job = time.time()
    tok = C.load_tok("A_ovr")
    gen = Mo.AOGen()
    gen.load_state_dict(torch.load(os.path.join(C.RUNS3, f"gen_GFLAT_s{a.seed}", "gen.pt"), map_location="cpu"))
    gen = gen.to(dev).eval()
    ev = C.dev2()
    fut = torch.load(os.path.join(C.RUNS3, "f2", "futures", "futures_codes.pt"), weights_only=False)
    fut_codes, fut_pos = fut["codes"].long(), fut["pos"]
    assert fut["n_ctx"] == 256 and a.nt <= 256
    T = Timer()
    meta = dict(seed=a.seed, profile=a.profile, nt=a.nt, nr=a.nr, kt=a.kt, passes=PASSES)
    n_ctx_all = max(a.nt, a.nr)
    # ------------------------------------------------------------------ Part R (contexts 0..nr-1); Part T reuses base samples
    R = {k: [] for k in ("S", "s0", "acc_g", "acc_r", "det", "fr0")}
    base_codes, base_s = [], []
    fl = None
    for c0 in range(0, a.nr, a.chunk_ctx):
        cidx = list(range(c0, min(a.nr, c0 + a.chunk_ctx)))
        nb = len(cidx) * B_PER
        _, ctx1 = C.encode(tok, ev.frames[cidx], bs=128)
        ctx = ctx1.repeat_interleave(B_PER, 0)
        ids = torch.tensor([4 * c + b for c in cidx for b in range(B_PER)], device=dev)
        cand, sc = [], []
        for j in range(4):
            x = T.run("sample", nb, lambda: SP.sample(gen, "flat", ctx, ids, S_SEED + 10 * j, R_SEED + 10 * j)[0])
            s = T.run("score", nb, score_coarse, gen, ctx, x)
            cand.append(x); sc.append(s)
        if fl is None:
            fl = flops_per_pass(gen, ctx, cand[0])
        Ssum = torch.stack([s.sum(1) for s in sc], 1)                       # nb, 4
        finals = {"BASE": cand[0]}
        for N in (2, 3, 4):
            pick = Ssum[:, :N].argmax(1)
            finals[f"BoN{N}"] = torch.stack(cand[:N], 1)[torch.arange(nb, device=dev), pick]
        for kind in ("G", "R"):
            y, sy = cand[0].clone(), sc[0].clone()
            accs = []
            for r in range(2):
                if kind == "G":
                    P = sy.argsort(1)[:, :2]
                else:
                    P = SP.KeyDraw(ids, REV_RAND + r, dev).perm(NC_)[:, :2]
                y2 = T.run("resample", nb, resample, gen, ctx, y, P, ids, REV_RES + r)
                y2 = T.run("refit", nb, refit_fine, gen, ctx, y2, ids, REV_REFIT + r)
                s2 = T.run("score", nb, score_coarse, gen, ctx, y2)
                acc = s2.sum(1) > sy.sum(1)
                y = torch.where(acc[:, None], y2, y); sy = torch.where(acc[:, None], s2, sy)
                accs.append(acc)
                finals[f"REV{kind}{r + 1}"] = y.clone()
            R["acc_" + kind.lower()].append(torch.stack(accs, 1).cpu().numpy())
        dets, frs = [], []
        for arm in ARMS:
            d, f = T.run("decode_detect", nb, decode_detect, tok, finals[arm], True)
            dets.append(d.reshape(len(cidx), B_PER, 10, 2, 2)); frs.append(f.reshape(len(cidx), B_PER, 10, 64, 64)[:, 0])
        R["det"].append(np.stack(dets)); R["fr0"].append(np.stack(frs))
        R["S"].append(Ssum.cpu().numpy().reshape(len(cidx), B_PER, 4)); R["s0"].append(sc[0].cpu().numpy())
        if c0 < a.nt:
            base_codes.append(cand[0]); base_s.append(sc[0])
        job.tick()
        print(f"R ctx {cidx[-1]} {time.time() - t_job:.0f}s", flush=True)
    np.savez_compressed(os.path.join(outd, "partR.npz"), arms=np.array(ARMS), S=np.concatenate(R["S"]),
                        s0=np.concatenate(R["s0"]), acc_g=np.concatenate(R["acc_g"]), acc_r=np.concatenate(R["acc_r"]),
                        det=np.concatenate(R["det"], 1), ctx=np.arange(a.nr))
    np.save(os.path.join(outd, "partR_frames0.npy"), np.concatenate(R["fr0"], 1))
    # ------------------------------------------------------------------ Part T (contexts 0..nt-1)
    x_all = torch.cat(base_codes)[:a.nt * B_PER]; s_all = torch.cat(base_s)[:a.nt * B_PER]
    TT = {k: [] for k in ("det_base", "fstar", "sub", "det_int", "det_ctrl")}
    blk = 12                                                         # samples per block (252 refit rows)
    for s0_ in range(0, len(x_all), blk):
        x = x_all[s0_:s0_ + blk]; n = len(x)
        sid = torch.arange(s0_, s0_ + n, device=dev)                  # sample id = 4 c + b
        cidx = (sid // B_PER).tolist()
        _, ctx1 = C.encode(tok, ev.frames[sorted(set(cidx))], bs=128)
        cmap = {c: i for i, c in enumerate(sorted(set(cidx)))}
        ctx = ctx1[[cmap[c] for c in cidx]]
        db = T.run("decode_detect_T", n, decode_detect, tok, x)
        fs = nearest_future(db, fut_pos, cidx)                        # n
        fcodes = fut_codes[torch.tensor(cidx) * 16 + fs].to(dev)      # n, 340
        sub = (fcodes[:, :NC_] != x[:, :NC_])                         # n, 20
        xi = x[:, None].repeat(1, NC_, 1)                             # n, 20, 340
        ar = torch.arange(NC_, device=dev)
        xi[:, ar, ar] = fcodes[:, :NC_]
        rows = torch.cat([xi.reshape(-1, Mo.N_TOK), x])               # n*20 interventions, then n controls
        rctx = torch.cat([ctx.repeat_interleave(NC_, 0), ctx])
        rids = torch.cat([sid.repeat_interleave(NC_), sid])
        di, dc = [], []
        for e in range(a.kt):
            y = T.run("refit_T", len(rows), refit_fine, gen, rctx, rows, rids, T_REFIT + e)
            d = T.run("decode_detect_T", len(rows), decode_detect, tok, y)
            di.append(d[:n * NC_].reshape(n, NC_, 10, 2, 2)); dc.append(d[n * NC_:])
        TT["det_base"].append(db); TT["fstar"].append(fs.numpy()); TT["sub"].append(sub.cpu().numpy())
        TT["det_int"].append(np.stack(di, 2)); TT["det_ctrl"].append(np.stack(dc, 1))
        job.tick()
        if (s0_ // blk) % 8 == 0:
            print(f"T sample {s0_ + n} {time.time() - t_job:.0f}s", flush=True)
    np.savez_compressed(os.path.join(outd, "partT.npz"), s=s_all.cpu().numpy(), sample_ctx=np.arange(len(x_all)) // B_PER,
                        **{k: np.concatenate(v) for k, v in TT.items()})
    meta.update(flops_per_pass=fl, gpu_sec_total=time.time() - t_job, component_sec=T.t, component_rows=T.rows,
                per_row_ms=T.per_row_ms(), torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    json.dump(meta, open(os.path.join(outd, "meta.json"), "w"), indent=1)
    if a.profile:
        # projection of the full run from per-row timings (rows scale linearly in contexts and keys)
        pr = T.per_row_ms()
        def proj(nt, nr, kt):
            rR = nr * B_PER
            sec = (pr["sample"] * 4 * rR + pr["score"] * (4 + 4) * rR + pr["resample"] * 4 * rR + pr["refit"] * 4 * rR
                   + pr["decode_detect"] * 8 * rR) / 1000
            rT = nt * B_PER
            sec += (pr["decode_detect_T"] * (rT + kt * rT * (NC_ + 1)) + pr["refit_T"] * kt * rT * (NC_ + 1)) / 1000
            return sec / 3600 * 1.10                                  # +10% for loading / encoding overheads
        meta["projection_h_per_seed"] = {f"nt{nt}_nr{nr}_kt{kt}": proj(nt, nr, kt) for nt, nr, kt in
                                         ((256, 512, 3), (256, 256, 3), (256, 256, 2), (128, 256, 2))}
        json.dump(meta, open(os.path.join(RES, f"profile_{tag}.json"), "w"), indent=1)
        print(json.dumps(meta["projection_h_per_seed"]), flush=True)
    job.close()
    print("done", tag, round(time.time() - t_job), "s", flush=True)


if __name__ == "__main__":
    main()
