"""GD amendment regression tests (protocol §6, amendments A1-A6), CPU. -> results/hrc/gd/gd_amend_tests.json
The original checks (gd_tests.py -> gd_tests.json) are reused; this file covers only what the amendments add or change."""
import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import hrc_model as HM, hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE  # noqa: E402
import cd_common as CC, gd_common as G, gd_run as GR, gd_analyze as GA  # noqa: E402
from tools import splits as SPL  # noqa: E402

C = H.C
OUT = os.path.join(H.RES, "gd", "gd_amend_tests.json")
S = SD.S


class FakeJob:
    def __init__(self, t0):
        self.t0 = t0

    def tick(self, force=False, done=False):
        pass


def t_budget():
    now = time.time()
    L = GR.GPU_LABEL
    jobs = [dict(label=f"{L} full seeds 40,41", t0=now - 7200, t1=now - 7200 + 360, done=True),          # 0.1 h
            dict(label=f"{L} full retry", t0=now - 3600, t1=now - 3600 + 180, done=False),               # crashed: 0.05 + 60 s
            dict(label="CD0 dense-model check", t0=now - 9000, t1=now - 5000, done=True)]                # other label
    used = GR.gd_gpu_used(jobs, now)
    exp = 0.1 + (180 + 60) / 3600
    ok = [abs(used - exp) < 1e-9]
    try:
        GR.gd_gpu_used(jobs + [dict(label=f"{L} live", t0=now - 100, t1=now - 10, done=False)], now)
        ok.append(False)
    except RuntimeError:
        ok.append(True)
    # combined allowance: 0.3 h total, 0.2 h used before -> this job may run 0.1 - margin h
    b = GR.Budget(FakeJob(time.time() - (0.1 - GR.MARGIN_H) * 3600 + 5), 0.3, 0.2)
    b.check(); ok.append(True)                                                         # 5 s left: no stop
    b = GR.Budget(FakeJob(time.time() - (0.1 - GR.MARGIN_H) * 3600 - 1), 0.3, 0.2)
    try:
        b.check(); ok.append(False)
    except GR.BudgetStop:
        ok.append(True)
    try:
        GR.Budget(FakeJob(time.time()), 0.3, 0.3 - GR.MARGIN_H / 2); ok.append(False)    # nothing left: refuse to start
    except GR.BudgetStop:
        ok.append(True)
    # Runner.guard uses the shared budget: two seeds' runners see the same allowance
    b = GR.Budget(FakeJob(time.time() - 3600), 0.3, 0.0)
    r1, r2 = GR.Runner(os.path.join(H.RES, "gd", "_tmp"), 40, b), GR.Runner(os.path.join(H.RES, "gd", "_tmp"), 41, b)
    stops = []
    for r in (r1, r2):
        try:
            r.guard(); stops.append(False)
        except GR.BudgetStop:
            stops.append(True)
    ok.append(stops == [True, True])
    for s in (40, 41):
        os.rmdir(os.path.join(H.RES, "gd", "_tmp", f"s{s}"))
    os.rmdir(os.path.join(H.RES, "gd", "_tmp"))
    return dict(used_h=used, expected_h=exp, checks=ok, ok=all(ok))


def t_estimators():
    """synthetic: X = a_c + b_cp + u (1 + 0.5 b_cp) + 0.3 eps; sigma2_plan = var(E_u[X | c, p]) = 0.25 exactly.
    u shared by the plans of a context (coupled) or drawn per plan (independent)."""
    g = np.random.default_rng(5)
    Cn, P, R, E = 3000, 4, 4, 6
    a = g.normal(0, 1, (Cn, 1, 1, E)); b = g.normal(0, 0.5, (Cn, P, 1, E))
    uc = g.normal(0, 1, (Cn, 1, R, E)); ui = g.normal(0, 1, (Cn, P, R, E)); eps = g.normal(0, 0.3, (Cn, P, R, E))
    Xc = a + b + uc * (1 + 0.5 * b) + eps
    Xi = a + b + ui * (1 + 0.5 * b) + eps
    nest_i = G.vc3(Xi)[1].mean(); nest_c = G.vc3(Xc)[1].mean()
    cr_c = G.vc3_crossed(Xc); cr_i = G.vc3_crossed(Xi)
    ctx_c, ctx_i = cr_c[0].mean(), G.vc3(Xi)[0].mean()
    ok = [abs(nest_i - 0.25) < 0.04, abs(cr_c[1].mean() - 0.25) < 0.04, abs(cr_i[1].mean() - 0.25) < 0.04,
          nest_c < 0.1, abs(ctx_c - 1.0) < 0.1, abs(ctx_i - 1.0) < 0.1]
    return dict(truth=0.25, nested_independent=float(nest_i), crossed_coupled=float(cr_c[1].mean()),
                crossed_independent=float(cr_i[1].mean()), nested_coupled_biased=float(nest_c), checks=ok, ok=all(ok))


def main():
    R = {}
    R["A1_budget"] = t_budget()
    R["A2_estimators"] = t_estimators()

    ev = C.dev2()
    tok = C.load_tok("A_ovr", dev="cpu")
    m = SE.load_sd(os.path.join(DD.ROOT, "gen_DENSE_s40", "gen.pt"), "cpu")
    n = 6
    ids = torch.tensor(GR.EVAL[:n])
    codes, ctx = C.encode(tok, ev.frames[GR.EVAL[:n]], bs=16, dev="cpu")

    # A2 real model: coupled keys give identical completions of identical partial plans; independent keys do not
    z, V = G.partial_plan(m, ctx, ids, GR.KEY_PLAN, "S2")
    c_a = G.complete(m, ctx, z, V, ids, GR.KEY_COMP + 0)
    c_b = G.complete(m, ctx, z, V, ids, GR.KEY_COMP + 0)
    i_a = G.complete(m, ctx, z, V, ids, GR.comp_key(0, 0))
    i_b = G.complete(m, ctx, z, V, ids, GR.comp_key(1, 0))
    keys_ind = [GR.comp_key(p, r) for p in range(9) for r in range(16)]
    R["A2_keys"] = dict(coupled_identical=bool(torch.equal(c_a, c_b)), independent_differ_rows=int((i_a != i_b).any(1).sum()),
                        comp_keys_distinct=len(set(keys_ind)) == len(keys_ind),
                        comp_keys_disjoint_from_coupled=not (set(keys_ind) & {GR.KEY_COMP + r for r in range(4)}),
                        m3_keys_distinct=len({GR.KEY_M3_IND + p for p in list(range(8)) + [9]}) == 9)
    R["A2_keys"]["ok"] = bool(R["A2_keys"]["coupled_identical"] and R["A2_keys"]["independent_differ_rows"] == n
                              and R["A2_keys"]["comp_keys_distinct"] and R["A2_keys"]["comp_keys_disjoint_from_coupled"]
                              and R["A2_keys"]["m3_keys_distinct"])

    # A3 alternative valid future of the same context
    idx = GR.EVAL[:64]
    rend = G.render(ev.pos[idx].numpy(), ev.glyphs[idx].numpy())
    alt = G.alt_future_frames(ev, GR.EVAL[:n], GR.M_REF)
    codes_a, ctx_a = C.encode(tok, alt, bs=16, dev="cpu")
    zs = CC.zstar(m, ctx, codes); za = CC.zstar(m, ctx, codes_a)
    R["A3_alt_future"] = dict(render_reproduces_recorded=bool(np.array_equal(rend, ev.frames[idx, 4:].numpy())),
                              context_frames_identical=bool(torch.equal(alt[:, :5], ev.frames[GR.EVAL[:n], :5])),
                              context_encoding_identical=bool(torch.equal(ctx_a, ctx)),
                              futures_differ=int((ev.refs[GR.EVAL[:n], GR.M_REF] != ev.pos[GR.EVAL[:n]]).flatten(1).any(1).sum()),
                              zstar_rows_differ=int((zs != za).any(1).sum()))
    q = R["A3_alt_future"]
    q["ok"] = q["render_reproduces_recorded"] and q["context_frames_identical"] and q["context_encoding_identical"] and q["futures_differ"] > 0

    # A4 S3: donor plans at the recipient's V; every eligible score finite (new construction); the old one was not
    P = 2
    pl = [G.partial_plan(m, ctx, ids, GR.KEY_PLAN + p, "S3") for p in range(P)]
    Z, Vs = torch.stack([x[0] for x in pl]), torch.stack([x[1] for x in pl])
    maps = torch.stack([G.state_maps(m, ctx, Z[p], Vs[p])[0] for p in range(P)])
    pic = GR.derange(n, GR.KEY_PERM + 1)
    w = Vs[0].clone(); w[:, :HM.K1] = False
    dz, dV = G.partial_plan(m, ctx[pic], ids[pic], GR.KEY_PLAN, "S3", w=w)
    dmap = G.state_maps(m, ctx[pic], dz, dV)[0]
    own_w = G.partial_plan(m, ctx, ids, GR.KEY_PLAN, "S3", w=G.s3_slots(ids, n, "cpu"))
    vis, nfill = G.fill_undefined(torch.nanmean(maps.flatten(0, 1), 0))
    Vp = Vs[0]
    scores = dict(PLAN=maps[0], PLANSHUF=maps[1], CTX=maps[1], CTXSHUF_new=dmap, VIS=vis.expand(n, S, S), POSTMATCH=maps[1],
                  RAND=G.rand_scores(ids, GR.KEY_RAND + 1, n, "cpu"))
    nonfin = {k: G.eligible_nonfinite(v, Vp) for k, v in scores.items()}
    old = G.eligible_nonfinite(maps[1][pic], Vp)                                   # the pre-amendment CTX-SHUF at S3
    R["A4_s3_ctxshuf"] = dict(donor_V_equals_recipient=bool(torch.equal(dV, Vp)), donor_values_from_donor=bool(
                                  torch.equal(dz[:, :HM.K1], G.partial_plan(m, ctx[pic], ids[pic], GR.KEY_PLAN, "S2")[0][:, :HM.K1])),
                              w_override_equals_default=bool(torch.equal(own_w[0], Z[0]) and torch.equal(own_w[1], Vs[0])),
                              nonfinite_eligible=nonfin, vis_filled=nfill, old_construction_nonfinite=old,
                              counter_counts_only_eligible=G.eligible_nonfinite(torch.full((n, S, S), float("nan")), Vp) == int(G.usable(Vp).sum()))
    q = R["A4_s3_ctxshuf"]
    q["ok"] = bool(q["donor_V_equals_recipient"] and q["donor_values_from_donor"] and q["w_override_equals_default"]
                   and not any(nonfin.values()) and old > 0 and q["counter_counts_only_eligible"])

    # sampler path changed (partial_plan gained w): the S2 sample still equals the f22 prior sample
    full = G.complete(m, ctx, z, V, ids, GR.KEY_PLAN)
    R["sampler_rerun"] = dict(equals_f22=bool(torch.equal(full, CC.sample_prior(m, ctx, ids, GR.KEY_PLAN))))
    R["sampler_rerun"]["ok"] = R["sampler_rerun"]["equals_f22"]

    # A6 missing outputs -> INCOMPLETE, never a pass or a falsification by default
    e1p = dict(U=dict(pdi=dict(est=0.5), r2_sys=dict(ci95=[0.1, 0.2])))
    e1f = dict(U=dict(pdi=dict(est=0.05), r2_sys=dict(ci95=[-0.1, 0.2])))
    bm = lambda e: dict(est=e, ci95=[e - 0.1, e + 0.1])
    post = {f"d{d}": dict(best_minus_plan=bm(1.0), planshuf_minus_plan=bm(0.6), postmatch_minus_plan=bm(0.3)) for d in GR.DS}
    e2p = dict(posterior=post)
    cases = dict(
        both_pass=GA.rules({40: dict(E1_S2=e1p, E2_S2=e2p), 41: dict(E1_S2=e1p, E2_S2=e2p)}),
        seed_missing=GA.rules({40: dict(E1_S2=e1p, E2_S2=e2p)}),
        e1_fail_e2_missing=GA.rules({40: dict(E1_S2=e1f, E2_S2=None), 41: dict(E1_S2=e1f, E2_S2=None)}),
        r2_missing=GA.rules({40: dict(E1_S2=dict(U=dict(pdi=dict(est=0.5))), E2_S2=e2p), 41: dict(E1_S2=e1p, E2_S2=e2p)}))
    got = {k: (v["E1"]["status"], v["E2"]["status"], v["H_GD_in_this_representation"]) for k, v in cases.items()}
    want = dict(both_pass=("PASS", "PASS", "PASS"), seed_missing=("INCOMPLETE", "INCOMPLETE", "INCOMPLETE"),
                e1_fail_e2_missing=("FAIL", "INCOMPLETE", "FAIL"), r2_missing=("INCOMPLETE", "PASS", "INCOMPLETE"))
    R["A6_missing_outputs"] = dict(got=got, completions_missing_label=cases["both_pass"]["E2"]["labels"].get("robust_to_plan_source"),
                                   ok=got == want and cases["both_pass"]["E2"]["labels"].get("robust_to_plan_source") is None)

    # keys fresh (amended key set)
    used = set(SPL.SEEDS.values()) | {SPL._FINAL, SPL._CONFIRM2} | set(SPL.OLD_POOLS.values())
    new = ({GR.KEY_PLAN + k for k in range(8)} | {GR.KEY_COMP + k for k in range(4)} | set(keys_ind)
           | {GR.KEY_M3_IND + p for p in list(range(8)) + [9]} | {GR.KEY_M3, 87_300, GR.KEY_PERM, GR.KEY_PERM + 1,
           GR.KEY_PERM + 2, 87_600} | {GR.KEY_RAND + r for r in (1, 2, 3)})
    R["keys_fresh"] = dict(n_keys=len(new), ok=not (new & used))
    R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(R, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1, default=str)
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
