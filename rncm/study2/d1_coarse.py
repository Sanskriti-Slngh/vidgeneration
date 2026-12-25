"""D1: does the generator use the coarse levels as an intermediate plan? (prereg/S2.md section 3)

  gen    (GPU) for one generator: every (pool, k, X, case) item of the plan -> runs/s2/d1/<name>/<item>.pt with codes,
         locator detections, frames (uint8, for IDN), and GPU-side per-context measures (PSNR vs truth, PSNR vs the
         draft's decode, sharpness, motion energy); token-level KL / argmax-change of the first dependent level and of G3
         under the C2 conditional; COV items (dev2 contexts 0..255 x 16).
  score  (CPU) per item: ILL, IDN, DET (evalmetrics.score), tracked trajectories, temporal jerk, plan following (altvalid),
         context following, influence (trajectory change vs the draft) -> <item>.npz. Run under tools/supervise.py.

Prefix conditions X: gen, oracle (ORACLE), other, random, masked, altvalid (ORACLE-sim, dev2), crand_r / cnat_r (ORACLE
base, det2), cdraft_r (dev2); cases C1 (post-hoc), C2 (finest only), C3 (all dependents), C3g (C3 dependents, draft prefix).
--core: k = 1 and X in {gen, oracle, other, random, masked, altvalid}, cases C1, C3, C3g, plus COV (new arms).
usage: venv python rncm/study2/d1_coarse.py gen --name A --tok_arm A --gen runs/s1/gen_A/gen.pt [--core]
       venv python rncm/study2/d1_coarse.py score --name A
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2common as C  # noqa: E402
import models as Mo, ledger  # noqa: E402
from csampler import CSampler, regenerate  # noqa: E402

dev = torch.device("cuda")
BS = 256
SEED = dict(dev2=21_001, det2=21_002)
RHOS = (0.1, 0.25, 0.5)
N_COV, K_COV = 256, 16
lap = lambda v: (4 * v[..., 1:-1, 1:-1] - v[..., :-2, 1:-1] - v[..., 2:, 1:-1] - v[..., 1:-1, :-2] - v[..., 1:-1, 2:]).abs().mean((1, 2, 3))
mot = lambda v: (v[:, 1:] - v[:, :-1]).abs().mean((1, 2, 3))
psnr = lambda a, b: 10 * torch.log10(1 / (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10))


def plan(core):
    """list of (pool, k, X, case)."""
    out = []
    if core:
        for pool in ("det2", "dev2"):
            for X in ("oracle", "other", "random", "masked") + (("altvalid",) if pool == "dev2" else ()):
                for case in (("C3",) if X == "masked" else ("C1", "C3", "C3g")):
                    out.append((pool, 1, X, case))
        return out
    for pool in ("det2", "dev2"):
        Xs = ["oracle", "other", "random", "masked"]
        Xs += [f"crand{r}" for r in RHOS] + [f"cnat{r}" for r in RHOS] if pool == "det2" else ["altvalid"] + [f"cdraft{r}" for r in RHOS]
        for k in (0, 1, 2):
            for X in Xs:
                cases = ["C1", "C2", "C3", "C3g"] if k < 2 else ["C1", "C3", "C3g"]
                if pool == "dev2" and k != 1:
                    cases = [c for c in cases if c != "C2"]
                if X == "masked":
                    cases = [c for c in cases if c in ("C2", "C3")]   # masked: generator-only by construction
                out += [(pool, k, X, c) for c in cases]
    return out


def batched(fn, N, *arrs):
    outs = []
    for i in range(0, N, BS):
        outs.append(fn(i, *[a[i:i + BS] for a in arrs]))
    return torch.cat(outs) if isinstance(outs[0], torch.Tensor) else outs


@torch.no_grad()
def gen_stage(a):
    import evalmetrics as E
    d = os.path.join(C.RUNS2, "d1", a.name + ("_smoke" if a.limit else "")); os.makedirs(d, exist_ok=True)
    tok, gen = C.load_tok(a.tok_arm), C.load_gen(a.gen)
    ctx_tok = C.load_tok(a.ctx_arm) if a.ctx_arm else None
    gid = Mo.GROUP_OF.to(dev)
    todo = plan(a.core)
    for pool in ("det2", "dev2"):
        ev = C.det2() if pool == "det2" else C.dev2()
        N, sd = min(ev.n, a.limit or ev.n), SEED[pool]
        x = ev.frames[:N]
        true, ctx = C.encode(tok, x, ctx_tok)
        ids = torch.arange(N, device=dev)
        draft = batched(lambda i, c, j: CSampler(gen, c, j, sd).forward(1)[0], N, ctx, ids)
        base_fr = C.decode(tok, draft)
        base_det = E.detect(base_fr[:, None])[:, 0]
        truth = x[:, 5:].float()
        torch.save(dict(codes=draft.short().cpu(), det=base_det, frames_u8=C.u8(base_fr), psnr_truth=psnr(base_fr, truth),
                        sharp=lap(base_fr) / lap(truth), motion=mot(base_fr) / mot(truth)), os.path.join(d, f"{pool}_draft.pt"))
        rg = torch.Generator(device=dev).manual_seed(sd + 1)
        rnd = torch.randint(0, Mo.VOCAB, true.shape, generator=rg, device=dev)
        u = torch.rand(true.shape, generator=rg, device=dev)            # nested corruption sets: replaced iff u < rho
        perm = (torch.arange(N, device=dev) + 1) % N
        src = dict(gen=draft, oracle=true, other=draft[perm], random=rnd, masked=draft)
        for r in RHOS:
            src[f"crand{r}"] = torch.where(u < r, rnd, true)
            src[f"cnat{r}"] = torch.where(u < r, draft, true)
            src[f"cdraft{r}"] = torch.where(u < r, rnd, draft)
        alt_pos = None
        if pool == "dev2":
            alt_fr, alt_pos = C.alt_futures(ev, sd + 7, N)
            alt_codes, _ = C.encode(tok, torch.cat([x[:, :5], alt_fr], 1))
            src["altvalid"] = alt_codes
            p = os.path.join(d, "dev2_altrecon.pt")
            if not os.path.exists(p):
                fr = C.decode(tok, alt_codes)
                torch.save(dict(det=E.detect(fr[:, None])[:, 0], alt_pos=alt_pos), p)
        resample = batched(lambda i, c, j: CSampler(gen, c, j, sd + 500).forward(1)[0], N, ctx, ids)
        # ---- token level: KL of the first dependent level, and of G3 under the C2 conditional
        p = os.path.join(d, f"{pool}_tokenkl.pt")
        if not os.path.exists(p):
            kl = {}
            for k in ((1,) if a.core else (0, 1, 2)):
                j = k + 1
                for X in ["resample"] + sorted({X_ for (pl, k_, X_, _) in todo if pl == pool and k_ == k}):
                    pre = resample if X == "resample" else src[X]
                    def f(i, c, ii, pg, pd):
                        S_ = CSampler(gen, c, ii, sd)
                        hide = (gid <= k)[None].expand(len(c), -1) if X == "masked" else None
                        lp0 = S_.first_level_probs(pd, j)
                        lpx = S_.first_level_probs(torch.where((gid <= k)[None], pg, pd), j, hide)
                        k1 = (lp0.exp() * (lp0 - lpx)).sum(-1).mean(1)
                        ch = (lp0.argmax(-1) != lpx.argmax(-1)).float().mean(1)
                        if k < 2:   # G3 given draft intermediates (C2 conditional)
                            l3 = S_.first_level_probs(pd, 3)
                            l3x = S_.first_level_probs(torch.where((gid <= k)[None], pg, pd), 3, hide)
                            k3 = (l3.exp() * (l3 - l3x)).sum(-1).mean(1)
                        else:
                            k3 = torch.full_like(k1, float("nan"))
                        return torch.stack([k1, ch, k3], 1)
                    kl[f"k{k}_{X}"] = batched(f, N, ctx, ids, pre, draft).cpu()
            torch.save(kl, p)
            JOB.tick(force=True)
        # ---- decoded items
        for (pl, k, X, case) in todo:
            if pl != pool:
                continue
            p = os.path.join(d, f"{pool}_k{k}_{X}_{case}.pt")
            if os.path.exists(p):
                continue
            t = time.time()
            pre = src[X]
            dep = tuple(range(k + 1, 4))
            def f(i, c, ii, pg, pd):
                if case == "C1":
                    return torch.where((gid <= k)[None], pg, pd)
                levels = (3,) if case == "C2" else dep
                codes = regenerate(gen, c, ii, sd, pg if X != "masked" else pd, k, levels, pd, hide_prefix=X == "masked")
                if case == "C3g":
                    codes = torch.where((gid <= k)[None], pd, codes)
                return codes
            codes = batched(f, N, ctx, ids, pre, draft)
            fr = C.decode(tok, codes)
            torch.save(dict(pool=pool, k=k, X=X, case=case, oracle=X in ("oracle", "altvalid") or X.startswith(("crand", "cnat")),
                            codes=codes.short().cpu(), det=E.detect(fr[:, None])[:, 0], frames_u8=C.u8(fr),
                            psnr_truth=psnr(fr, truth), psnr_draft=psnr(fr, base_fr), sharp=lap(fr) / lap(truth),
                            motion=mot(fr) / mot(truth), sec=time.time() - t), p)
            print(a.name, pool, k, X, case, f"{time.time() - t:.1f}s", flush=True)
            JOB.tick(force=True)
        # ---- COV items (dev2, k = 1)
        if pool == "dev2":
            cids = torch.arange(N_COV * K_COV, device=dev)              # sample j of context i: id 16 i + j
            cctx = ctx[:N_COV].repeat_interleave(K_COV, 0)
            sdc = sd + 77
            cdraft = None
            for X in ("gen", "masked", "random", "other"):
                p = os.path.join(d, f"cov_k1_{X}_C3.pt")
                if os.path.exists(p):
                    continue
                if cdraft is None:
                    cdraft = batched(lambda i, c, j: CSampler(gen, c, j, sdc).forward(1)[0], len(cids), cctx, cids)
                if X == "gen":
                    codes = cdraft
                else:
                    if X == "random":
                        pre = torch.randint(0, Mo.VOCAB, cdraft.shape, generator=torch.Generator(device=dev).manual_seed(sdc + 1), device=dev)
                    elif X == "other":
                        pre = cdraft.view(N_COV, K_COV, -1)[(torch.arange(N_COV, device=dev) + 1) % N_COV].reshape(N_COV * K_COV, -1)
                    else:
                        pre = cdraft
                    codes = batched(lambda i, c, j, pg, pd: regenerate(gen, c, j, sdc, pg, 1, (2, 3), pd, hide_prefix=X == "masked"),
                                    len(cids), cctx, cids, pre, cdraft)
                fr = C.decode(tok, codes)
                torch.save(dict(X=X, cov_det=E.detect(fr[:, None])[:, 0].view(N_COV, K_COV, 10, 2, 2)), p)
                JOB.tick(force=True)
        torch.cuda.empty_cache()
    open(os.path.join(d, "DONE_gen"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


# ----------------------------------------------------------------------------------------------------------- score
def score_stage(a):
    """per item: evalmetrics.score + trajectory measures, in crash-safe chunks (s2common.score_chunked)."""
    import metrics as M
    d = os.path.join(C.RUNS2, "d1", a.name + ("_smoke" if a.limit else ""))
    evs = dict(det2=C.det2(), dev2=C.dev2())
    altp = os.path.join(d, "dev2_altrecon.pt")
    alt = torch.load(altp, weights_only=False) if os.path.exists(altp) else None
    drafts = {}

    def draft_track(pool, idx):
        if pool not in drafts:
            drafts[pool] = torch.load(os.path.join(d, f"{pool}_draft.pt"), weights_only=False)["det"]
        return C.tracked(evs[pool], drafts[pool][idx], idx)

    files = sorted(f for f in os.listdir(d) if f.endswith(".pt") and not f.endswith(("tokenkl.pt", "altrecon.pt")))
    for f in files:
        q = os.path.join(d, f.replace(".pt", ".npz"))
        if os.path.exists(q):
            continue
        r = torch.load(os.path.join(d, f), weights_only=False)
        cache = os.path.join(d, "chunks", f.replace(".pt", ""))
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        if f.startswith("cov_"):
            sc = C.score_chunked(cache, r["cov_det"], evs["dev2"], cov=True, chunk=32)
            np.savez(q, **{f"cov_{k}": v for k, v in sc.items()})
            print("scored", a.name, f, flush=True)
            continue
        pool = f.split("_")[0]
        ev = evs[pool]

        def extra(idx, det, pool=pool, ev=ev, is_draft=f.endswith("draft.pt")):
            tp = C.tracked(ev, det, idx)
            base = tp if is_draft else draft_track(pool, idx)
            o = dict(traj_change_vs_draft=M.traj_dist(tp, base).numpy(),
                     jerk=(tp[:, 2:] - 2 * tp[:, 1:-1] + tp[:, :-2]).norm(dim=-1).mean((1, 2)).numpy(),
                     truth_dist=M.traj_dist(tp, ev.pos[idx]).numpy())
            if pool == "dev2" and alt is not None:
                o["alt_dist"] = M.traj_dist(tp, alt["alt_pos"][idx]).numpy()
            return o
        sc = C.score_chunked(cache, r["det"], ev, frames=r["frames_u8"], extra=extra)
        out = {(k if k in ("traj_change_vs_draft", "jerk", "truth_dist", "alt_dist") else f"val_{k}"): v for k, v in sc.items()}
        for k in ("psnr_truth", "psnr_draft", "sharp", "motion"):
            if k in r:
                out[k] = r[k].float().cpu().numpy()
        np.savez(q, **out)
        C.clear_chunks(cache)
        print("scored", a.name, f, flush=True)
    if alt is not None and not os.path.exists(os.path.join(d, "dev2_altrecon.npz")):
        ev = evs["dev2"]
        n = len(alt["det"])
        parts = []
        for i in range(0, n, 256):
            idx = np.arange(i, min(n, i + 256))
            tp = C.tracked(ev, alt["det"][idx], idx)
            parts.append((M.traj_dist(tp, alt["alt_pos"][idx]).numpy(), M.traj_dist(tp, ev.pos[idx]).numpy()))
        np.savez(os.path.join(d, "dev2_altrecon.npz"), alt_dist=np.concatenate([p[0] for p in parts]),
                 truth_dist=np.concatenate([p[1] for p in parts]))
    open(os.path.join(d, "DONE_score"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


JOB = None


def main():
    global JOB
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gen", "score"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--tok_arm", default=None)
    ap.add_argument("--gen", default=None)
    ap.add_argument("--core", action="store_true")
    ap.add_argument("--ctx_arm", default=None)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N contexts of each pool (output dir <name>_smoke)")
    a = ap.parse_args()
    if a.stage == "gen":
        JOB = ledger.Job(f"S2 D1 gen {a.name}{' core' if a.core else ''}{' smoke' if a.limit else ''}", mem_gib=C.MEM_EVAL)
        gen_stage(a)
        JOB.close()
    else:
        score_stage(a)


if __name__ == "__main__":
    main()
