"""E4 v2 pipeline tests (E4_V2_AMENDMENTS.md §B9). CPU. Neural code paths checked against exact enumeration, the
role-freeness of the models, end-to-end smoke runs of every Stage 1 world, and unit tests of the decision rules.
  python e4_pipeline_tests.py [P1 P2 ...] -> results/hrc/e4/e4_pipeline_tests.json (named tests rerun and merge)
  P1  teacher-forced exact q sums to 1 over the grid for every policy type (Seq, Fixed, Random, Scored static and
      dynamic, Oracle mixture, Measured) with a neural F
  P2  the sampler's empirical distribution equals the teacher-forced q (chi-square over the grid)
  P3  single-site MH kernels built from the neural F: detailed balance and stationarity w.r.t. q_SEQ, every selection kind
  P4  role-freeness: shared embedding / vocabulary / head; position is the only per-variable parameter; permuting
      variables together with their position parameters permutes the outputs exactly
  P5  smoke runs of all five Stage 1 worlds (complete, no non-finite values) and their timings
  P6  decision rules on synthetic inputs (PASS / FAIL / INCONCLUSIVE / INCOMPLETE, the ratio guard, precedence)
  P7  4E's Bayes ceiling equals brute-force enumeration with the visible-set selection effect (small world)
  P8  the decision rules find every key they read in real runner output (the P5 smoke JSONs)"""
import copy, itertools, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import e4_core as K  # noqa: E402
import e4_decide as D  # noqa: E402
import e4_eq as Q  # noqa: E402
import e4_exact as X  # noqa: E402
import e4_models as M  # noqa: E402
import e4_world as W  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "hrc", "e4", "e4_pipeline_tests.json")
PY = sys.executable


def small_F():
    w = Q.EqWorld(n=7, V=3, R=3, kappa_L=1.5, seed=88_301)
    Fm = K.train_F(w, 40, 300, batch=256)
    gs = M.Gate(7, 3, mode="state"); gc = M.Gate(7, 3, mode="ctx")
    torch.manual_seed(0)
    for g in (gs, gc):                                    # random but non-trivial gates (the code path, not quality)
        for p in g.parameters():
            p.data.normal_(0, 0.3)
        K.freeze(g)
    return w, Fm, gs, gc


def grid_of(w):
    return torch.tensor(list(itertools.product(range(w.V), repeat=w.n)))


def p1(w, Fm, gs, gc):
    grid = grid_of(w)
    c = np.random.default_rng(1).standard_normal(8).astype(np.float32)
    cc = torch.from_numpy(c)[None].expand(len(grid), -1)
    prior = np.exp(w.log_prior(c[None]))[0]
    sums = {}
    pols = dict(Seq=K.Seq(7), Fixed=K.Fixed(torch.tensor([0, 1, 0, 1, 2, 2, 0]), 3),
                Random=K.Fixed(K.random_assign(1, 7, 3, 5)[0], 3), ScoredStatic=K.Scored(gc, 3, 0.02, static=True),
                ScoredDynamic=K.Scored(gs, 3, 0.02), Measured=K.Measured(Fm, 3, 0.02, m=2, mi=1))
    for name, pol in pols.items():
        lq, ps, cost = K.teacher_forced_logq(Fm, pol, cc, grid)
        sums[name] = dict(sum=float(np.exp(lq.numpy()).sum()), mean_passes=float(ps.mean()))
    q = sum(prior[ci] * np.exp(K.teacher_forced_logq(Fm, K.Oracle(w, np.full(len(grid), ci)), cc, grid)[0].numpy()) for ci in range(w.C))
    sums["OracleMixture"] = dict(sum=float(q.sum()))
    # the measured score must be a function of the committed state only: batch order and hidden values must not matter
    rng = np.random.default_rng(5)
    B = 64
    cB = torch.from_numpy(rng.standard_normal((B, 8)).astype(np.float32)); xB = torch.randint(0, w.V, (B, w.n))
    vB = torch.rand(B, w.n) < 0.4
    d0 = K.dC1_F(Fm, cB, xB, vB, 0.02, 2, 1)
    perm = torch.randperm(B)
    d1 = K.dC1_F(Fm, cB[perm], xB[perm], vB[perm], 0.02, 2, 1)
    xs = torch.where(vB, xB, torch.randint(0, w.V, (B, w.n)))
    d2 = K.dC1_F(Fm, cB, xs, vB, 0.02, 2, 1)
    inv = dict(batch_permutation=float(torch.nan_to_num(d1 - d0[perm]).abs().max()),
               hidden_values=float(torch.nan_to_num(d2 - d0).abs().max()))
    pr = torch.tensor([0.2, 0.5, 0.3])
    u = K.keyed_uniform(torch.arange(200_000), 3)
    f = np.bincount(K.keyed_categorical(pr.expand(200_000, 3), u).numpy(), minlength=3) / 200_000
    keyed = dict(freq=f.tolist(), max_dev=float(np.abs(f - pr.numpy()).max()))
    ok = all(abs(v["sum"] - 1) < 1e-5 for v in sums.values()) and max(inv.values()) < 1e-6 and keyed["max_dev"] < 0.005
    return dict(sums=sums, measured_invariance=inv, keyed_sampler=keyed, ok=bool(ok),
                history="first run: Measured q summed to 0.988 (MC draws from a shared generator made its schedule depend "
                        "on batch position); fixed by state-keyed noise (e4_core.state_key)")


def p2(w, Fm, gs):
    grid = grid_of(w)
    c = np.random.default_rng(2).standard_normal(8).astype(np.float32)
    cc = torch.from_numpy(c)[None].expand(len(grid), -1)
    pol = K.Scored(gs, 3, 0.02)
    q = np.exp(K.teacher_forced_logq(Fm, pol, cc, grid)[0].numpy())
    N = 60_000
    xs = K.sample_policy(Fm, pol, torch.from_numpy(c)[None].expand(N, -1), torch.Generator().manual_seed(3), 7)
    cnt = np.bincount(np.ravel_multi_index(xs.numpy().T, w.cards), minlength=len(grid)).astype(float)
    e = q * N
    m = e > 5
    chi = float((((cnt - e) ** 2 / e)[m]).sum()); df = int(m.sum() - 1)
    z = (chi - df) / np.sqrt(2 * df)
    return dict(chi2=chi, df=df, z=float(z), ok=bool(abs(z) < 4))


def p3(w, Fm):
    grid = grid_of(w)
    c = np.random.default_rng(4).standard_normal(8).astype(np.float32)
    cc = torch.from_numpy(c)[None].expand(len(grid), -1)
    F = K.NeuralTable(Fm, w, c)
    pi = np.exp(K.teacher_forced_logq(Fm, K.Seq(7), cc, grid)[0].numpy()).reshape(w.cards)
    pi = pi / pi.sum()
    a = [0, 1, 0, 1, 2, 2, 0]
    before = {i: [k for k in range(7) if a[k] < a[i]] for i in range(7)}
    Xs = W.states(w.cards)
    out, ok = {}, True
    for kind in ("UNIFORM", "CONF", "SURPRISE", "IMPROB", "DEP", "DEPCONF"):
        wts = X.site_weights(kind, F, Xs, w.cards, before)
        Km = X.single_site_mh_kernel(F, pi, wts, w.cards)
        p = pi.reshape(-1)
        db = float(np.abs(p[:, None] * Km - (p[:, None] * Km).T).max())
        st = float(np.abs(p @ Km - p).max())
        rows = float(np.abs(Km.sum(1) - 1).max())
        out[kind] = dict(detailed_balance=db, stationarity=st, row_sum_dev=rows, min_entry=float(Km.min()))
        ok &= db < 1e-12 and st < 1e-10 and rows < 1e-10 and Km.min() >= -1e-15
    brook = W.brook_inconsistency(F, w.cards, n_pairs=100)
    return dict(kinds=out, neural_F_brook_inconsistency=brook, ok=bool(ok),
                note="pi = F's own sequential joint q_SEQ (a coherent reference), distinct from the simulator p")


def p4():
    n, V = 13, 8
    Fm = M.FullNet(n, V); g = M.Gate(n, V, mode="state")
    per_var = {k: tuple(v.shape) for k, v in list(Fm.named_parameters()) + [("gate." + a, b) for a, b in g.named_parameters()]
               if n in tuple(v.shape)[:1] or (len(v.shape) == 2 and tuple(v.shape) == (n, n))}
    allowed = {"tok.pos", "gate.tok.pos", "gate.pb"}
    shared = Fm.tok.emb.num_embeddings == V + 1 and Fm.head.out_features == V
    torch.manual_seed(0)
    c = torch.randn(4, 8); x = torch.randint(0, V, (4, n)); vis = torch.rand(4, n) < 0.5
    perm = torch.randperm(n)
    with torch.no_grad():
        y = Fm(c, x, vis)
        F2 = copy.deepcopy(Fm); F2.tok.pos.data = Fm.tok.pos.data[perm]
        y2 = F2(c, x[:, perm], vis[:, perm])
    eq = float((y2 - y[:, perm]).abs().max())
    ok = set(per_var) <= allowed and shared and eq < 1e-5
    return dict(per_variable_parameters=per_var, allowed=sorted(allowed), shared_vocab_and_head=bool(shared),
                permutation_equivariance_max_err=eq, ok=bool(ok))


def p5():
    out, ok = {}, True
    for world in ("SMALL-BIJ-H", "SMALL-STATIC", "POS-BIJ-H", "POS-COPY-H", "STATIC-BIJ"):
        t = time.time()
        r = subprocess.run([PY, os.path.join(HERE, "e4_run.py"), "--world", world, "--seed", "40", "--smoke"],
                           capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "RNCM_THREADS": os.environ.get("RNCM_THREADS", "2")})
        fn = os.path.join(ROOT, "runs", "hrc", "e4", f"{world}_s40_smoke", f"e4_{world}_s40_smoke.json")
        good = r.returncode == 0 and os.path.exists(fn)
        R = json.load(open(fn, encoding="utf-8")) if good else {}
        out[world] = dict(returncode=r.returncode, complete=bool(R.get("complete")), nonfinite=R.get("nonfinite"),
                          seconds=round(time.time() - t, 1), timings=R.get("timings"), stderr_tail=r.stderr[-400:] if r.returncode else "")
        ok &= good and R.get("complete") and R.get("nonfinite") == 0
    refused = subprocess.run([PY, os.path.join(HERE, "e4_run.py"), "--world", "SMALL-STATIC", "--seed", "40"], capture_output=True, text=True)
    approved = os.path.exists(os.path.join(ROOT, "runs", "hrc", "E4_RUN_APPROVED"))
    out["full_run_refused_without_approval"] = approved or ("refused" in (refused.stdout + refused.stderr))
    ok &= out["full_run_refused_without_approval"]
    out["ok"] = bool(ok)
    return out


def synth(pos=True, ratio_den_lo=0.2, f_ratio=0.1, eq_copy=0.95):
    b = lambda est, lo, hi: dict(est=est, ci95=[lo, hi], n=100)
    R = dict(smoke=False, complete=True, nonfinite=0, F_adequacy=dict(ratio=f_ratio))
    big = 0.8 if pos else 0.0
    R["4AB"] = dict(primary="switch_visible")
    R["4AB"]["switch_visible"] = dict(d={str(d): dict(delta={"MEAS_CTX-MEAS_STATE": b(big, big - 0.2, big + 0.2) if pos else b(0.01, -0.05, 0.07),
                                           "MEAS_SHUF-MEAS_STATE": b(big, big - 0.2, big + 0.2) if pos else b(0.0, -0.05, 0.05),
                                           "G_SRC_CTX-G_SRC_STATE": b(0.3, 0.1, 0.5) if pos else b(0.01, -0.02, 0.04),
                                           "G_SRC_SHUF-G_SRC_STATE": b(0.5, 0.3, 0.7) if pos else b(0.0, -0.03, 0.03)})
                          for d in (1, 2)},
                    auroc=dict(G_SRC_SUP=b(0.97, 0.96, 0.98), G_SRC_STATE=b(0.95, 0.94, 0.96), G_SRC_EQ=b(eq_copy if not pos else 0.55, 0.5, 0.6)))
    c4 = dict(D_static_star_minus_dyn=b(0.2, 0.1, 0.3) if pos else b(0.0, -0.01, 0.01), static_star="FIXED_BEST",
              D_ctx_minus_dyn=b(0.1, 0.05, 0.15), D_random_minus_dyn=b(0.2, 0.1, 0.3),
              ratio_dyn_over_static_excess=dict(est=0.3, ci95=[0.2, 0.45], den=dict(est=0.4, ci95=[ratio_den_lo, 0.6])))
    c3 = copy.deepcopy(c4)
    R["4C"] = dict(budgets={"4": dict(matched_flops=c4, matched_passes=copy.deepcopy(c4)),
                            "3": dict(matched_flops=c3, matched_passes=copy.deepcopy(c3))})
    R["4D"] = dict(attribution_4_steps={"CONF-DEP": b(0.03, 0.02, 0.04), "SURPRISE-DEP": b(0.05, 0.04, 0.06),
                                        "UNIFORM-DEP": b(0.01, 0.005, 0.02), "NONE-DEP": b(0.4, 0.3, 0.5)},
                   matched_compute=dict(budget_F_passes=88, by_kind={"UNIFORM": dict(steps=11, minus_DEP_at_4=b(-0.04, -0.05, -0.03)),
                                                                     "DEP": dict(steps=4, minus_DEP_at_4=b(0.0, 0.0, 0.0))}),
                   forward=dict(SEQ=dict(KL_p=b(0.0, 0.0, 0.0))), revisers=dict(DEP=dict(KL_p={"4": b(0.05, 0.04, 0.06)})))
    k = lambda acc: dict(acc=b(acc, acc - 0.05, acc + 0.05), acc_held_out_configs=b(acc - 0.1, acc - 0.2, acc), abstain_rate=0.9)
    R["4E"] = dict(by_k={"4": dict(G_GEN_STATE=k(0.85), BAYES_CEILING=k(0.9), paired={"STATE-CTX": b(0.3, 0.2, 0.4), "STATE-POS": b(0.4, 0.3, 0.5), "STATE-SHUF": b(0.4, 0.3, 0.5),
                                                                                  "STATE-VIS_BAYES": b(0.2, 0.1, 0.3), "STATE-VIS_BAYES_held_out": b(0.2, 0.1, 0.3),
                                                                                  "STATE-POS_held_out": b(0.4, 0.3, 0.5)}),
                         "0": dict(G_GEN_STATE=k(0.3))}, development_gain_over_VIS_BAYES_k4_minus_k0=b(0.15, 0.1, 0.2))
    return R


def p6():
    cases = {}

    def run(worlds):
        return D.decide(lambda w, s: (worlds[w], None) if worlds.get(w) is not None else (None, f"missing {w}"))
    good = {"POS-BIJ-H": synth(), "POS-COPY-H": synth(pos=True, eq_copy=0.95), "STATIC-BIJ": synth(pos=False), "SMALL-BIJ-H": synth()}
    good["POS-COPY-H"]["4AB"]["switch_visible"]["auroc"]["G_SRC_EQ"] = dict(est=0.95, ci95=[0.94, 0.96])
    o = run(good)
    cases["all_pass"] = {k: v["outcome"] for k, v in o.items()}
    miss = dict(good); miss.pop("POS-COPY-H")
    cases["missing_copy_world"] = run(miss)["4B_learning"]["outcome"]
    unres = copy.deepcopy(good); unres["POS-BIJ-H"]["4C"]["budgets"]["4"]["matched_flops"]["ratio_dyn_over_static_excess"]["den"]["ci95"][0] = 0.01
    cases["unresolved_ratio_denominator"] = run(unres)["4C_dynamic_vs_static"]["outcome"]
    fail = copy.deepcopy(good); fail["POS-BIJ-H"]["4C"]["budgets"]["4"]["matched_flops"]["D_static_star_minus_dyn"] = dict(est=-0.1, ci95=[-0.2, -0.05])
    cases["resolved_failure"] = run(fail)["4C_dynamic_vs_static"]["outcome"]
    inc = copy.deepcopy(good); inc["POS-BIJ-H"]["4C"]["budgets"]["4"]["matched_flops"]["D_static_star_minus_dyn"] = dict(est=0.2, ci95=[-0.01, 0.4])
    cases["pass_side_ci_not_clear"] = run(inc)["4C_dynamic_vs_static"]["outcome"]
    sup = copy.deepcopy(good); sup["POS-BIJ-H"]["4AB"]["switch_visible"]["auroc"]["G_SRC_SUP"] = dict(est=0.6, ci95=[0.55, 0.65])
    cases["sup_control_fails"] = run(sup)["4B_learning"]["outcome"]
    eqi = copy.deepcopy(good); eqi["POS-COPY-H"]["4AB"]["switch_visible"]["auroc"]["G_SRC_EQ"] = dict(est=0.6, ci95=[0.55, 0.65])
    cases["eq_control_invalid"] = run(eqi)["4B_learning"]["outcome"]
    inadequate = copy.deepcopy(good); inadequate["POS-BIJ-H"]["F_adequacy"]["ratio"] = 0.5
    fn_in = lambda w, s: ((None, "F inadequate") if (w == "POS-BIJ-H" and inadequate[w]["F_adequacy"]["ratio"] > D.F_ADEQ) else (inadequate[w], None))
    cases["F_inadequate"] = D.decide(fn_in)["4C_dynamic_vs_static"]["outcome"]
    nul = copy.deepcopy(good); nul["STATIC-BIJ"]["4C"]["budgets"]["4"]["matched_flops"]["D_static_star_minus_dyn"] = dict(est=0.1, ci95=[0.08, 0.12])
    cases["null_world_effect"] = run(nul)["4C_dynamic_vs_static"]["outcome"]
    rnd = copy.deepcopy(good); rnd["POS-BIJ-H"]["4C"]["budgets"]["4"]["matched_flops"]["D_random_minus_dyn"] = dict(est=-0.05, ci95=[-0.07, -0.03])
    cases["worse_than_random"] = run(rnd)["4C_dynamic_vs_static"]["outcome"]
    neg = copy.deepcopy(good); neg["POS-BIJ-H"]["4C"]["budgets"]["4"]["matched_flops"]["ratio_dyn_over_static_excess"]["den"] = dict(est=-0.01, ci95=[-0.02, 0.0])
    cases["negative_denominator"] = run(neg)["4C_dynamic_vs_static"]["outcome"]
    bn = copy.deepcopy(good); bn["STATIC-BIJ"]["4AB"]["switch_visible"]["d"]["1"]["delta"]["G_SRC_SHUF-G_SRC_STATE"] = dict(est=0.3, ci95=[0.2, 0.4])
    cases["null_world_gate_effect"] = run(bn)["4B_learning"]["outcome"]
    el = copy.deepcopy(good); el["POS-BIJ-H"]["4E"]["development_gain_over_VIS_BAYES_k4_minus_k0"] = dict(est=-0.05, ci95=[-0.1, -0.01])
    cases["discovery_explained_by_elimination"] = run(el)["4E_discovery"]["outcome"]
    sp = copy.deepcopy(good); sp["POS-BIJ-H"]["4E"]["by_k"]["4"]["paired"]["STATE-SHUF"] = dict(est=0.0, ci95=[-0.02, 0.02])
    cases["values_not_used"] = run(sp)["4E_discovery"]["outcome"]
    sm = copy.deepcopy(good); sm["SMALL-BIJ-H"]["4D"]["attribution_4_steps"]["SURPRISE-DEP"] = dict(est=-0.03, ci95=[-0.04, -0.02])
    cases["surprise_beats_dep"] = run(sm)["4D_revision_attribution"]["outcome"]
    cases["matched_compute_loss_limits_claim"] = run(good)["4D_revision_attribution"]["claim_scope"]
    sm_worlds = {"SMALL-BIJ-H": synth(), "SMALL-STATIC": synth(pos=False)}
    o_s = D.decide(lambda w_, s_: (sm_worlds[w_], None) if w_ in sm_worlds else (None, f"missing {w_}"), "small")
    cases["small_scope"] = {k: v["outcome"] for k, v in o_s.items() if isinstance(v, dict) and "outcome" in v}
    sm2 = copy.deepcopy(sm_worlds); sm2["SMALL-STATIC"]["4C"]["budgets"]["3"]["matched_flops"]["D_static_star_minus_dyn"] = dict(est=0.1, ci95=[0.08, 0.12])
    cases["small_scope_null_leak"] = D.decide(lambda w_, s_: (sm2.get(w_), None if w_ in sm2 else "missing"), "small")["4C_dynamic_vs_static"]["outcome"]
    expect = dict(small_scope={"4A_measurement": "REPORTED", "4B_learning": "REPORTED", "4C_dynamic_vs_static": "PASS",
                               "4D_revision_attribution": "PASS", "4E_discovery": "PASS"}, small_scope_null_leak="FAIL",
                  discovery_explained_by_elimination="FAIL", values_not_used="INCONCLUSIVE", surprise_beats_dep="FAIL",
                  matched_compute_loss_limits_claim=("dependency-guided selection beats confidence-only, surprise, random and no "
                                                     "revision per step; NOT a claim that revision is the better use of compute"),
                  null_world_gate_effect="FAIL", null_world_effect="FAIL", worse_than_random="FAIL", negative_denominator="INCONCLUSIVE", all_pass={k: "PASS" for k in cases["all_pass"]}, missing_copy_world="INCOMPLETE",
                  unresolved_ratio_denominator="INCONCLUSIVE", resolved_failure="FAIL", pass_side_ci_not_clear="INCONCLUSIVE",
                  sup_control_fails="INCONCLUSIVE", eq_control_invalid="INCONCLUSIVE", F_inadequate="INCOMPLETE")
    ok = all(cases[k] == v for k, v in expect.items())
    return dict(cases=cases, expected=expect, ok=bool(ok))


def p7():
    """4E's Bayes ceiling against brute-force enumeration on the small world, including the selection effect (the
    visible set is drawn among non-switch positions): p(loc | x_V, V, c) = sum over full states consistent with x_V
    of p(x, cfg | c) p(V | cfg), with p(V | cfg) = 0 when the switch is visible."""
    import math as _m
    import e4_run as RUN
    w = Q.EqWorld(**RUN.WORLDS["SMALL-BIJ-H"])
    grid = grid_of(w).numpy()
    lpg = w.log_p_given_config(torch.from_numpy(grid)).numpy()                    # (G, C)
    out, worst_dev, agree, tot = {}, 0.0, 0, 0
    for k in (0, 2, 4):
        c, ci, x, vis = RUN.disc_states(w, np.random.default_rng(88_990 + k), 24, k)
        post = w.posterior_config_partial(x.numpy(), vis.numpy(), c.numpy()).numpy()
        for b in range(len(c)):
            pri = np.exp(w.log_prior(c[b:b + 1].numpy()))[0]
            v = vis[b].numpy()
            cons = (grid[:, v] == x[b].numpy()[v]).all(1)
            sel = np.array([0.0 if v[list(sw)].any() else 1.0 / _m.comb(w.n - len(sw), k) for sw in w.configs])
            pc = (np.exp(lpg[cons]) * pri[None]).sum(0) * sel
            pc /= pc.sum()
            loc_bf = np.zeros(w.n); loc_run = np.zeros(w.n)
            for cfg, sw in enumerate(w.configs):
                loc_bf[sw[0]] += pc[cfg]; loc_run[sw[0]] += post[b, cfg]
            loc_run = np.where(v, 0.0, loc_run); loc_run /= loc_run.sum()             # the run scores hidden candidates only
            worst_dev = max(worst_dev, float(np.abs(loc_bf - loc_run).max()))
            agree += int(loc_bf.argmax() == loc_run.argmax()); tot += 1
        out[str(k)] = dict(n=len(c))
    return dict(max_abs_dev_location_posterior=worst_dev, argmax_agreement=agree / tot, n=tot,
                ok=bool(worst_dev < 1e-9 and agree == tot),
                note="the run's ceiling (posterior with all configurations, argmax over hidden candidates) equals the "
                     "brute-force posterior that conditions on the selection of the visible set")


def p8():
    """the decision rules read every key they need from REAL runner output (the P5 smoke JSONs, smoke flag ignored;
    outcomes are meaningless at smoke size, only 'missing key' matters). Seed 41 reuses seed 40's smoke output."""
    fns = {w_: os.path.join(ROOT, "runs", "hrc", "e4", f"{w_}_s40_smoke", f"e4_{w_}_s40_smoke.json")
           for w_ in ("SMALL-BIJ-H", "SMALL-STATIC", "POS-BIJ-H", "POS-COPY-H", "STATIC-BIJ")}
    Rs = {w_: json.load(open(f, encoding="utf-8")) for w_, f in fns.items() if os.path.exists(f)}
    out = D.decide(lambda w_, s_: (Rs.get(w_), None if w_ in Rs else "missing"))
    out_small = D.decide(lambda w_, s_: (Rs.get(w_), None if w_ in Rs else "missing"), "small")
    missing = []

    def walk(o, path):
        if isinstance(o, dict):
            for k_, v_ in o.items():
                walk(v_, path + [str(k_)])
        elif isinstance(o, (list, tuple)):
            for v_ in o:
                walk(v_, path)
        elif isinstance(o, str) and ("missing key" in o or o.startswith("missing")):
            missing.append("/".join(path) + ": " + o)
    walk(out, [])
    walk({k_: v_ for k_, v_ in out_small.items() if k_ != "4B_learning"}, ["small"])   # 4B small: no COPY world by design
    return dict(outcomes={k_: v_["outcome"] for k_, v_ in out.items() if isinstance(v_, dict) and "outcome" in v_},
                missing=missing, worlds=sorted(Rs), ok=bool(len(Rs) == 5 and not missing))


def main():
    only = set(sys.argv[1:])
    R = json.load(open(OUT, encoding="utf-8")) if only and os.path.exists(OUT) else {}
    t0 = time.time()
    need_F = not only or only & {"P1", "P2", "P3"}
    if need_F:
        w, Fm, gs, gc = small_F()
    for name, fn in (("P1", lambda: p1(w, Fm, gs, gc)), ("P2", lambda: p2(w, Fm, gs)), ("P3", lambda: p3(w, Fm)),
                     ("P4", p4), ("P5", p5), ("P6", p6), ("P7", p7), ("P8", p8)):
        if only and name not in only:
            continue
        R[name] = fn(); R[name]["seconds"] = round(time.time() - t0, 1)
        print(name, R[name]["ok"], R[name]["seconds"], flush=True)
    R["all_ok"] = all(R.get(k, {}).get("ok", False) for k in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"))
    R.setdefault("rerun_log", []).append(dict(only=sorted(only) or "all", seconds=round(time.time() - t0, 1)))
    json.dump(R, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1, default=float)
    print("written", OUT, R["all_ok"])


if __name__ == "__main__":
    main()
