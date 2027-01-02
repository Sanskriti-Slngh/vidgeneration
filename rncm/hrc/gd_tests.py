"""GD correctness checks (protocol §4), CPU. -> results/hrc/gd/gd_tests.json"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import hrc_model as HM, hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE  # noqa: E402
import cd_common as CC, gd_common as G, gd_run as GR  # noqa: E402
from tools import splits as SPL  # noqa: E402

C = H.C
OUT = os.path.join(H.RES, "gd", "gd_tests.json")
S = SD.S


def main():
    R = {}
    ev = C.dev2()
    ids = torch.tensor(GR.EVAL[:2])
    tok = C.load_tok("A_ovr", dev="cpu")
    codes, ctx = C.encode(tok, ev.frames[GR.EVAL[:2]], bs=16, dev="cpu")
    m = SE.load_sd(os.path.join(DD.ROOT, "gen_DENSE_s40", "gen.pt"), "cpu")

    # T1 partial plan + completion reproduce the f22 prior sample with the same key; keys reproducible and distinct
    z, V = G.partial_plan(m, ctx, ids, 87_001, "S2")
    full = G.complete(m, ctx, z, V, ids, 87_001)
    ref = CC.sample_prior(m, ctx, ids, 87_001)
    z_b, _ = G.partial_plan(m, ctx, ids, 87_001, "S2")
    z_c, _ = G.partial_plan(m, ctx, ids, 87_002, "S2")
    R["sampler"] = dict(equals_f22=bool(torch.equal(full, ref)), V_is_z1=bool(V[:, :HM.K1].all() and not V[:, HM.K1:].any()),
                        hidden_zero=bool((z[~V] == 0).all()), visible_kept=bool(torch.equal(full[V], z[V])),
                        reproducible=bool(torch.equal(z, z_b)), keys_differ=bool(not torch.equal(z, z_c)))
    z3, V3 = G.partial_plan(m, ctx, ids, 87_001, "S3")
    z3b, V3b = G.partial_plan(m, ctx, ids, 87_002, "S3")
    R["sampler"]["S3_size"] = bool((V3.sum(1) == HM.K1 + 5).all())
    R["sampler"]["S3_same_V_across_plans"] = bool(torch.equal(V3, V3b))
    R["sampler"]["S3_z1_equals_S2"] = bool(torch.equal(z3[:, :HM.K1], z[:, :HM.K1]))
    R["sampler"]["ok"] = all(R["sampler"].values())

    # T2 single-pass U / M2 == per-edge brute force
    U, M2, du = G.state_maps(m, ctx, z, V, cand=range(HM.K1))
    rng = np.random.default_rng(0)
    dmax_u, dmax_m = 0.0, 0.0
    E = G.usable(V)
    hidV = ~V
    l0 = CC.plan_lp(m, ctx, z, hidV, G.graph_with(V, torch.zeros(2, S, S)))
    for _ in range(12):
        i, j = int(rng.integers(0, HM.K1)), int(rng.integers(HM.K1, S))
        only = torch.zeros(2, S, S); only[:, i, j] = 1.0
        li = CC.plan_lp(m, ctx, z, hidV, G.graph_with(V, only))
        minus = E.float().clone(); minus[:, i, j] = 0.0
        lm = CC.plan_lp(m, ctx, z, hidV, G.graph_with(V, minus))
        u = (du.exp() * (li - l0)).sum(-1)[:, j]
        mm = (du.exp() * (du - lm)).sum(-1)[:, j]
        dmax_u = max(dmax_u, float((u - U[:, i, j]).abs().max())); dmax_m = max(dmax_m, float((mm - M2[:, i, j]).abs().max()))
    Ua, Ma, _ = G.state_maps(m, ctx, z3, V3, cand=None)
    Ub, Mb, _ = G.state_maps(m, ctx, z3, V3, cand=range(S))
    dmax_rows = float(max((torch.nan_to_num(Ua) - torch.nan_to_num(Ub)).abs().max(), (torch.nan_to_num(Ma) - torch.nan_to_num(Mb)).abs().max()))
    R["state_maps_exact"] = dict(max_abs_U=dmax_u, max_abs_M2=dmax_m, per_row_sources_vs_all=dmax_rows, ok=dmax_u < 1e-4 and dmax_m < 1e-4 and dmax_rows < 1e-4)

    # T3 no target leakage: maps invariant to any change of hidden values
    zr = torch.where(V, z, torch.randint(0, SD.CZ, z.shape))
    U2, M22, _ = G.state_maps(m, ctx, zr, V, cand=range(HM.K1))
    R["no_target_leak"] = dict(ok=bool(torch.equal(torch.nan_to_num(U, 7.0), torch.nan_to_num(U2, 7.0))
                                       and torch.equal(torch.nan_to_num(M2, 7.0), torch.nan_to_num(M22, 7.0))))

    # T4 degree matching and graph structure
    ok = []
    for d in (1, 2, 3):
        Gs = G.select_degree(torch.randn(2, S, S), V, d)
        ok.append(bool((Gs.sum(1)[hidV] == d).all() and (Gs.sum(1)[V] == 0).all() and not (Gs.bool() & ~E).any()))
    Gs = G.select_degree(U, V, 2)
    ok.append(bool(((Gs.bool() & E).sum(1)[hidV] == 2).all()))
    gw = G.graph_with(V, torch.zeros(2, S, S))
    ok.append(bool((gw[~E] == 1).all() and (gw[E] == 0).all()))
    ce_d = G.state_ce(m, ctx, full, V, E.float())
    lp = CC.plan_lp(m, ctx, full, hidV, torch.ones(2, S, S))
    ref_ce = S * (-lp.gather(-1, full[..., None])[..., 0] * hidV).sum(1) / hidV.sum(1)
    ok.append(bool(torch.allclose(ce_d, ref_ce, atol=1e-4)))
    R["degree_and_graphs"] = dict(checks=ok, ok=all(ok))

    # T5 M3 Monte Carlo vs exact (1 context)
    ex = G.m3_map(m, ctx[:1], z[:1], V[:1], ids[:1], 87_201, exact=True)[0, 0]
    mc = G.m3_map(m, ctx[:1], z[:1], V[:1], ids[:1], 87_201, R=64)[0].mean(0)
    f = torch.isfinite(ex)
    rel = float((mc[f].sum() - ex[f].sum()).abs() / ex[f].sum())
    corr = float(np.corrcoef(mc[f].numpy(), ex[f].numpy())[0, 1])
    R["m3_mc_vs_exact"] = dict(rel_total=rel, corr=corr, ok=rel < 0.25 and corr > 0.8)

    # T6 variance components recover known values; r2_sys positive for signal and ~0 for noise
    g = np.random.default_rng(1)
    Cn, P, Rr, Ed = 400, 8, 4, 20
    X = g.normal(0, 1.0, (Cn, 1, 1, Ed)) + g.normal(0, 0.7, (Cn, P, 1, Ed)) + g.normal(0, 0.5, (Cn, P, Rr, Ed))
    sc, sp, sr = G.vc3(X)
    sc2, sp2 = G.vc2(X.mean(2))
    ok6 = [abs(sc.mean() - 1.0) < 0.15, abs(sp.mean() - 0.49) < 0.07, abs(sr.mean() - 0.25) < 0.03,
           abs(sp2.mean() - (0.49 + 0.25 / Rr)) < 0.07]
    N, p = 512, 40
    F = g.normal(size=(N, p)); W = g.normal(size=(p, 10)) * 0.3
    grp = np.repeat(np.arange(N // 4), 4)
    r_sig = G.r2_sys(F, F @ W + g.normal(size=(N, 10)), grp, nboot=200)
    r_noise = G.r2_sys(F, g.normal(size=(N, 10)), grp, nboot=200)
    ok6 += [r_sig["ci95"][0] > 0, r_noise["ci95"][0] <= 0 <= r_noise["ci95"][1] or r_noise["est"] < 0.02]
    R["statistics"] = dict(checks=[bool(x) for x in ok6], r_sig=r_sig["est"], r_noise=r_noise["est"], ok=all(ok6))

    # T7 keys fresh; context sets disjoint from CD0, D1 primary / discovery; no sealed pool
    used = set(SPL.SEEDS.values()) | {SPL._FINAL, SPL._CONFIRM2} | set(SPL.OLD_POOLS.values())
    new = {GR.KEY_PLAN + k for k in range(8)} | {GR.KEY_COMP + k for k in range(4)} | {GR.KEY_M3, 87_300, GR.KEY_PERM,
           GR.KEY_PERM + 1, GR.KEY_PERM + 2, 87_600} | {GR.KEY_RAND + r for r in (1, 2, 3)}
    cd0 = set(range(256, 768))
    sets = set(GR.RANK) | set(GR.EVAL)
    R["keys_and_sets"] = dict(ok=not (new & used) and not (sets & (cd0 | set(DD.PRIMARY) | set(DD.DISC)))
                              and not (set(GR.RANK) & set(GR.EVAL)))
    R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(R, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
