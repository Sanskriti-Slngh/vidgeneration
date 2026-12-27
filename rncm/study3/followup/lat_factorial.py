"""Study 3 follow-up F1 jobs (exploratory; PROTOCOL_F1.md). Frozen G-LAT checkpoints; nothing is trained.
Outputs runs/s3/followup/f1/<GLAT_s4x>_<tag>/ ; the evaluation code is eval3's (std_stage, p3 items, score_stage),
called with only the realization swapped (lat_order.sample_variant) and the output directory redirected.

  repro  --seed S            (GPU) reproduction of the existing G-LAT sampler: dev2 val contexts 0..255 through
                             lat_order C1 and through s3sampler.sample vs the stored fwd2 codes; dev3t nested contexts
                             0..1 vs the stored detections; the S draws of every dev2 std row (val + cov); actual
                             generator-call counts per condition; interleaved latency benchmark of C1..C4
  std    --seed S --cond C   (GPU) eval3.std_stage (dev2 fwd2 2,048 x 1 + COV 256 x 16) under condition C (2, 3, 4);
                             also saves the S draws and generator-call counts
  p3     --seed S --cond C   (GPU) dev3t nested + coupled items on contexts 0..N_P3F-1 (reduced; protocol) under C
  c1p3   --seed S            (CPU) condition 1 = the existing evaluation: its dev3t nested / coupled items on the same
                             contexts sliced from runs/s3/eval/GLAT_s4x__dev3t (no regeneration)
  oracle --seed S            (GPU; Phase 3 branch B only) dev2 fwd2 + COV with the latent replaced by the posterior of
                             the TRUE future (ORACLE) and by the posterior of another context (SHUF: context i takes
                             context (i + 1) mod n's), realization = C1 with the same R keys
  score  --dir NAME [--marker _std]   (CPU) eval3.score_stage on a follow-up directory
"""
import os, sys
STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
_CPU_ONLY = STAGE in ("score", "c1p3")
if _CPU_ONLY and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":      # see eval3.py header (VM pickle crash)
    os.environ.pop("CUDA_VISIBLE_DEVICES")
import argparse, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
if _CPU_ONLY:
    sys.argv[1] = "score"                     # eval3 reads argv[1] at import: CPU-only mode (CUDA disabled in-process)
import eval3 as E3  # noqa: E402
import s3common as C  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import models as Mo  # noqa: E402
import s3sampler as SS  # noqa: E402
import lat_order as L  # noqa: E402

FU = os.path.join(C.RUNS3, "followup", "f1")
N_P3F = 64                       # PROTOCOL_F1.md: reduced dev3t trajectory items (fixed from profiling, before outcomes)
REF_EVAL = lambda s: os.path.join(C.RUNS3, "eval", f"GLAT_s{s}__dev3t")
GEN_PATH = lambda s: os.path.join(C.RUNS3, f"gen_GLAT_s{s}", "gen.pt")


def fdir(name):
    d = os.path.join(FU, name)
    os.makedirs(d, exist_ok=True)
    return d


def ns(name, seed, pool="dev3t"):
    return argparse.Namespace(name=name, arm="lat", tok="A_ovr", gen=GEN_PATH(seed), limit=0, pool=pool, marker="")


def patch(cond, log):
    """route every SS.sample(gen, 'lat', ...) of eval3 through lat_order condition `cond`; log S draws and calls."""
    def smp(gen, arm, ctx, ids, s_seed, r_seed, r_ids=None):
        assert arm == "lat"
        cc = L.CallCounter(gen)
        counter = {}
        codes, st = L.sample_variant(gen, ctx, ids, s_seed, r_seed, r_ids, cond=cond, counter=counter)
        cc.restore()
        log["calls"].append(cc.n); log["once"].append(counter["commits_exactly_once"])
        log["S"].append(st["s"].short().cpu()); log["ids"].append(ids.cpu()); log["s_seed"].append(s_seed)
        return codes, st
    SS.sample = smp
    E3.out_dir = lambda name, smoke=False: fdir(name)


def save_log(d, log, extra=None):
    torch.save(dict(calls_per_batch=log["calls"], commits_exactly_once=all(log["once"]), S=torch.cat(log["S"]) if log["S"] else None,
                    ids=torch.cat(log["ids"]) if log["ids"] else None, s_seed=log["s_seed"], **(extra or {})), os.path.join(d, "sampler_log.pt"))


def job(label):
    E3.JOB = C.ledger.Job(f"S3 follow-up F1 {label}", mem_gib=C.MEM_EVAL)
    return E3.JOB


@torch.no_grad()
def stage_std(seed, cond):
    name = f"GLAT_s{seed}_C{cond}"
    j = job(name + " std")
    d = fdir(name)
    log = dict(calls=[], once=[], S=[], ids=[], s_seed=[])
    patch(cond, log)
    a = ns(name, seed)
    tok, gen = C.load_tok(a.tok), E3.load_gen(a.arm, a.gen)
    t = time.time()
    E3.std_stage(a, d, tok, gen)
    torch.cuda.synchronize()
    save_log(d, log, dict(cond=cond, order_sched=L.COND[cond], wall_sec=time.time() - t))
    open(os.path.join(d, "DONE_gen"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    j.close()


@torch.no_grad()
def stage_p3(seed, cond):
    name = f"GLAT_s{seed}_C{cond}"
    j = job(name + " p3")
    d = fdir(name)
    log = dict(calls=[], once=[], S=[], ids=[], s_seed=[])
    patch(cond, log)
    E3.N_P3 = N_P3F
    E3.pathway = lambda *a, **k: None
    E3.masked_family = lambda *a, **k: None
    a = ns(name, seed)
    tok, gen = C.load_tok(a.tok), E3.load_gen(a.arm, a.gen)
    # context encoding fix (2026-12-27 03:55, after the repro job and before any p3 output; PROTOCOL_F1.md addendum A1):
    # the existing evaluation encoded the dev3t contexts as ONE chunk of E3's N_P3 = 256 videos. Encoding only the first
    # N_P3F (another batch shape) can flip near-tied fp16 tokenizer codes, so C2-C4 would see slightly different contexts
    # from the stored C1 (repro: 74-79% of nested rows equal with a 2-video encode). Encode the same 256 and slice.
    import simevents as SE
    pool = SE.p3_pool(a.pool)
    enc = C.encode

    def enc_as_reference(tok_, x):
        assert x.shape[0] == N_P3F and torch.equal(x, pool.frames[:N_P3F])
        cs, xs = enc(tok_, pool.frames[:256])
        return cs[:N_P3F], xs[:N_P3F]
    C.encode = enc_as_reference
    # in-job check of the fix: condition 1 on contexts 0..1 vs the stored nested detections (expected: all rows equal)
    import evalmetrics as EM
    _, pctx = enc_as_reference(tok, pool.frames[:N_P3F])
    slots = [(p, 1000 + 10 * p + f) for p in range(E3.P_S) for f in range(E3.F_R)]
    sl = torch.tensor(slots, device=E3.dev)
    k = len(slots)
    cc = torch.cat([pctx[i:i + 1].expand(k, -1, -1, -1, -1) for i in range(2)])
    base = torch.cat([torch.full((k,), 10 ** 6 * i, device=E3.dev, dtype=torch.long) for i in range(2)])
    codes = L.sample_variant(gen, cc, base + sl[:, 0].repeat(2), E3.SEED_P3, E3.SEED_P3 + 1, base + sl[:, 1].repeat(2), cond=1)[0]
    det = EM.detect(C.decode(tok, codes)[:, None])[:, 0].half().cpu().view(2, k, 10, 2, 2)
    sdet = torch.load(os.path.join(REF_EVAL(seed), "nested.pt"), weights_only=False)["det"][:2]
    chk = dict(c1_nested_ctx01_det_equal_rows=float((det == sdet).flatten(2).all(-1).float().mean()),
               c1_nested_ctx01_det_max_abs_diff=float((det.float() - sdet.float()).abs().max()),
               encoding="pool.frames[:256] in one call, sliced to N_P3F (as the existing evaluation)")
    json.dump(chk, open(os.path.join(d, "p3_context_check.json"), "w", encoding="utf-8"), indent=1)
    print(chk, flush=True)
    log["calls"].clear(); log["once"].clear(); log["S"].clear(); log["ids"].clear(); log["s_seed"].clear()
    E3.p3_stage(a, d, tok, gen)
    C.encode = enc
    open(os.path.join(d, "DONE_p3"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    j.close()


def stage_c1p3(seed):
    """condition 1's trajectory items = the existing evaluation's first N_P3F contexts (same keys, same batches)."""
    d = fdir(f"GLAT_s{seed}_C1")
    for item in ("nested", "coupled"):
        r = torch.load(os.path.join(REF_EVAL(seed), f"{item}.pt"), weights_only=False)
        n = r["n_ctx"]
        out = {}
        for k, v in r.items():
            if isinstance(v, (torch.Tensor, np.ndarray)) and v.shape[:1] == (n,):
                out[k] = v[:N_P3F]
            else:
                out[k] = v
        out["n_ctx"] = N_P3F
        out["derived_from"] = os.path.join(REF_EVAL(seed), f"{item}.pt") + f" contexts 0..{N_P3F - 1}"
        torch.save(out, os.path.join(d, f"{item}.pt"))
        q = os.path.join(REF_EVAL(seed), f"{item}_tracked.npz")
        np.savez(os.path.join(d, f"{item}_tracked.npz"), tracked=np.load(q)["tracked"][:N_P3F])
    for f in ("fwd2.pt", "fwd2.npz"):          # condition 1's dev2 std items: the existing evaluation (read-only link)
        open(os.path.join(d, f + ".source"), "w").write(os.path.join(REF_EVAL(seed), f))
    for m in ("DONE_p3", "DONE_score"):          # tracked arrays come from the existing evaluation: nothing to score
        open(os.path.join(d, m), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


@torch.no_grad()
def stage_repro(seed):
    name = f"GLAT_s{seed}_repro"
    j = job(name)
    d = fdir(name)
    a = ns(name, seed)
    tok, gen = C.load_tok(a.tok), E3.load_gen(a.arm, a.gen)
    ev = C.dev2()
    _, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    out = {}
    # 1. dev2 val contexts 0..255 (the first eval batch) vs the stored codes
    stored = torch.load(os.path.join(REF_EVAL(seed), "fwd2.pt"), weights_only=False)["codes"].long()
    ids = torch.arange(E3.BS, device=E3.dev)
    a_orig = SS.sample(gen, "lat", ctx[:E3.BS], ids, E3.SEED_VAL, E3.SEED_VAL + 500)[0].cpu()
    a_c1 = L.sample_variant(gen, ctx[:E3.BS], ids, E3.SEED_VAL, E3.SEED_VAL + 500, cond=1)[0].cpu()
    out["val_first_batch"] = dict(c1_equals_s3sampler=bool(torch.equal(a_orig, a_c1)),
                                  c1_equals_stored_rows=float((a_c1 == stored[:E3.BS]).all(1).float().mean()),
                                  c1_equals_stored_tokens=float((a_c1 == stored[:E3.BS]).float().mean()))
    # 2. dev3t nested contexts 0..1 (one batch of 256 rows) vs the stored detections
    import evalmetrics as EM
    import simevents as SE
    pool = SE.p3_pool("dev3t")
    _, pctx = C.encode(tok, pool.frames[:2])
    slots = [(p, 1000 + 10 * p + f) for p in range(E3.P_S) for f in range(E3.F_R)]
    sl = torch.tensor(slots, device=E3.dev)
    k = len(slots)
    c = torch.cat([pctx[i:i + 1].expand(k, -1, -1, -1, -1) for i in range(2)])
    base = torch.cat([torch.full((k,), 10 ** 6 * i, device=E3.dev, dtype=torch.long) for i in range(2)])
    codes = L.sample_variant(gen, c, base + sl[:, 0].repeat(2), E3.SEED_P3, E3.SEED_P3 + 1, base + sl[:, 1].repeat(2), cond=1)[0]
    det = EM.detect(C.decode(tok, codes)[:, None])[:, 0].half().cpu().view(2, k, 10, 2, 2)
    sdet = torch.load(os.path.join(REF_EVAL(seed), "nested.pt"), weights_only=False)["det"][:2]
    out["dev3t_nested_ctx01"] = dict(det_equal_rows=float((det == sdet).flatten(2).all(-1).float().mean()),
                                     det_max_abs_diff=float((det.float() - sdet.float()).abs().max()))
    # 3. S draws of every dev2 std row (val 2,048: ids 0..2047, SEED_VAL; cov 256 x 16: ids 0..4095, SEED_COV)
    sv = torch.cat([SS.draw_S(gen, "lat", ctx[i:i + E3.BS], torch.arange(i, i + E3.BS, device=E3.dev), E3.SEED_VAL)["s"].cpu()
                    for i in range(0, E3.N_VAL, E3.BS)])
    cctx = ctx[:E3.N_COV].repeat_interleave(E3.K_COV, 0)
    sc = torch.cat([SS.draw_S(gen, "lat", cctx[i:i + E3.BS], torch.arange(i, i + E3.BS, device=E3.dev), E3.SEED_COV)["s"].cpu()
                    for i in range(0, len(cctx), E3.BS)])
    torch.save(dict(S_val=sv.short(), S_cov=sc.short()), os.path.join(d, "S_c1.pt"))
    # 4. generator calls and latency (interleaved, 1 warm-up + 3 timed batches of 256 per condition, cuda-synchronized)
    calls, lat = {}, {c_: [] for c_ in L.COND}
    for c_ in L.COND:
        cc = L.CallCounter(gen)
        L.sample_variant(gen, ctx[:E3.BS], ids, E3.SEED_VAL, E3.SEED_VAL + 500, cond=c_)
        calls[c_] = cc.n
        cc.restore()
    for rep in range(3):
        for c_ in L.COND:
            torch.cuda.synchronize(); t = time.time()
            L.sample_variant(gen, ctx[:E3.BS], ids, E3.SEED_VAL, E3.SEED_VAL + 500, cond=c_)
            torch.cuda.synchronize(); lat[c_].append(time.time() - t)
    out["generator_calls_per_batch"] = calls
    out["latency_sec_per_batch_256"] = {c_: dict(each=v, median=float(np.median(v))) for c_, v in lat.items()}
    out["latency_note"] = "shared GPU (other jobs may run); interleaved order C1..C4 x 3 reduces drift; 8 generator calls in every condition"
    json.dump(out, open(os.path.join(d, "repro.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1), flush=True)
    open(os.path.join(d, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    j.close()


@torch.no_grad()
def stage_oracle(seed):
    """Phase 3 branch B: latent = posterior of the true future (ORACLE) / of another context (SHUF); realization C1,
    the same R keys as the std evaluation. Saves fwd2.pt as eval3.std_stage does (det, frames, codes, COV detections,
    sharpness) plus the latent used."""
    import evalmetrics as EM
    j = job(f"GLAT_s{seed} oracle")
    a = ns(f"GLAT_s{seed}_ORACLE", seed)
    tok, gen = C.load_tok(a.tok), E3.load_gen(a.arm, a.gen)
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    post = torch.cat([gen.post(ctx[i:i + E3.BS], true[i:i + E3.BS])[2] for i in range(0, E3.N_VAL, E3.BS)])
    for tag, S_all in (("ORACLE", post), ("SHUF", post.roll(-1, 0))):
        d = fdir(f"GLAT_s{seed}_{tag}")
        if os.path.exists(os.path.join(d, "DONE_gen")):
            continue
        t = time.time()
        ids = torch.arange(E3.N_VAL, device=E3.dev)
        codes = torch.cat([L.sample_variant(gen, ctx[i:i + E3.BS], ids[i:i + E3.BS], E3.SEED_VAL, E3.SEED_VAL + 500, cond=1,
                                            s_override=S_all[i:i + E3.BS])[0] for i in range(0, E3.N_VAL, E3.BS)])
        fr = C.decode(tok, codes)
        cids = torch.arange(E3.N_COV * E3.K_COV, device=E3.dev)
        cS = S_all[:E3.N_COV].repeat_interleave(E3.K_COV, 0)
        cctx = ctx[:E3.N_COV].repeat_interleave(E3.K_COV, 0)
        cc = torch.cat([L.sample_variant(gen, cctx[i:i + E3.BS], cids[i:i + E3.BS], E3.SEED_COV, E3.SEED_COV + 500, cond=1,
                                         s_override=cS[i:i + E3.BS])[0] for i in range(0, len(cids), E3.BS)])
        cfr = C.decode(tok, cc)
        torch.save(dict(item="fwd2", det=EM.detect(fr[:, None])[:, 0], frames_u8=C.u8(fr), codes=codes.short().cpu(),
                        cov_det=EM.detect(cfr[:, None])[:, 0].view(E3.N_COV, E3.K_COV, 10, 2, 2), sharp=E3.lap(fr) / E3.lap(ev.frames[:E3.N_VAL, 5:].float()),
                        latent=S_all.short().cpu(), latent_kind=tag, sec=time.time() - t), os.path.join(d, "fwd2.pt"))
        open(os.path.join(d, "DONE_gen"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        E3.tick()
    open(os.path.join(fdir(f"GLAT_s{seed}_ORACLE"), "DONE_oracle"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    j.close()


def stage_score(name, marker):
    """marker "_std" after the std job (DONE_score_std), "" after the p3 / oracle job (DONE_score)."""
    E3.out_dir = lambda nm, smoke=False: fdir(nm)
    a = argparse.Namespace(name=name, limit=0, pool="dev3t", marker=marker)
    E3.score_stage(a)
    assert not torch.cuda.is_initialized(), "CUDA was initialized in the CPU score stage"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("repro", "std", "p3", "c1p3", "oracle", "score"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--cond", type=int, choices=(1, 2, 3, 4))
    ap.add_argument("--dir")
    ap.add_argument("--marker", default="")
    a = ap.parse_args([STAGE] + sys.argv[2:])       # STAGE: the stage as given (argv[1] was rewritten for eval3's guard)
    if a.stage == "c1p3":
        return stage_c1p3(a.seed)
    if a.stage == "score":
        return stage_score(a.dir, a.marker)
    {"repro": lambda: stage_repro(a.seed), "std": lambda: stage_std(a.seed, a.cond), "p3": lambda: stage_p3(a.seed, a.cond),
     "oracle": lambda: stage_oracle(a.seed)}[a.stage]()


if __name__ == "__main__":
    main()
