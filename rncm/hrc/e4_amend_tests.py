"""E4 v2 amendment tests (E4_V2_AMENDMENTS.md §B). Exact, enumerable worlds only (7 variables x 3 values = 2,187 states;
8 x 3 = 6,561 for the distributed switch). CPU, numpy. -> results/hrc/e4/e4_amend_tests.json
  T7b  exhaustive discovery: every single and every pair (mixed switch/content included), eta = 0.02 and eta -> 0,
       the search fallback (no structural role supplied), every switch location, the static null, distributed
       switches, hidden-location worlds (the context prior, and after values develop)
  T10  dynamic versus static organization: fixed-best, context-best, random, oracle-role order, dynamic (exact),
       at pass budgets 2-4 and at matched computation
  T11  revision attribution: none / uniform (matched-count random and full) / confidence-only / dependency-only /
       dependency x confidence, against p and against the model's own reference pi, matched steps and matched cost,
       and improved forward ordering
  T12  distributional validity: MC forward KL against exact, the pooled pair lower bound against exact KL, and an
       adversarial cross-group coupling that the group-wise bound cannot see
  T13  equalization: cardinalities, uniform marginals, the switch's pairwise independence, no positional prior"""
import itertools, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import e4_eq as Q  # noqa: E402
import e4_exact as X  # noqa: E402
import e4_world as W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "hrc", "e4", "e4_amend_tests.json")
SMALL = dict(n=7, V=3, R=3, kappa_L=1.5, seed=88_301)
ETAS = (1e-10, 0.02)
MARGIN = 0.25


def rnd(d, k=4):
    if isinstance(d, dict):
        return {str(a): rnd(b, k) for a, b in d.items()}
    if isinstance(d, (list, tuple)):
        return [rnd(b, k) for b in d]
    if isinstance(d, (float, np.floating)):
        return round(float(d), k)
    if isinstance(d, (np.integer,)):
        return int(d)
    return d


def contexts(K, seed=88_400):
    return np.random.default_rng(seed).standard_normal((K, 8))


def pair_tables(P):
    n = P.ndim
    return {(i, j): W.marg(P, [i, j]).squeeze() for i, j in itertools.combinations(range(n), 2)}


def pair_lb_exact(q, P):
    pq, pp = pair_tables(q), pair_tables(P)
    return max(W.kl(pq[k], pp[k]) for k in pq)


def pair_lb_sampled(xs, P, floor_xs=None):
    """plug-in + Miller-Madow max over pairs of KL(q_ij_hat || p_ij), minus the same statistic on true samples."""
    V = P.shape[0]
    pp = pair_tables(P)

    def stat(x):
        N = len(x); best = -np.inf
        for (i, j), T in pp.items():
            cnt = np.zeros((V, V)); np.add.at(cnt, (x[:, i], x[:, j]), 1)
            ph = cnt / N; m = ph > 0
            v = float((ph[m] * (np.log(ph[m]) - np.log(T[m]))).sum()) - (m.sum() - 1) / (2 * N)
            best = max(best, v)
        return best
    s = stat(xs)
    return s - (stat(floor_xs) if floor_xs is not None else 0.0)


def sample_table(q, N, rng):
    fl = rng.choice(q.size, N, p=q.reshape(-1) / q.sum())
    return np.array(np.unravel_index(fl, q.shape)).T


# ------------------------------------------------------------------------------------------------ T13
def t13():
    out = {}
    ok = True
    for name, kw in (("pos_hidden", {}), ("pos_fixed", dict(loc="fixed", fixed_config=3)), ("static", dict(mode="static")),
                     ("sum_hidden", dict(transform="sum")), ("copy_hidden", dict(transform="copy"))):
        w = Q.EqWorld(**{**SMALL, **kw}); P = w.joint_table(np.zeros(8))
        um = max(float(np.abs(W.marg(P, [i]).squeeze() - 1 / 3).max()) for i in range(P.ndim))
        out[name] = dict(cards=list(set(P.shape)), max_marginal_dev_from_uniform=um)
        ok &= um < 1e-12 and len(set(P.shape)) == 1
    sw = {}
    for L in range(7):
        w = Q.EqWorld(**{**SMALL, "loc": "fixed", "fixed_config": L}); P = w.joint_table(np.zeros(8))
        sw[L] = max(W.mi_exact(P, L, j) for j in range(7) if j != L)
    out["fixed_switch_max_pairwise_MI_by_location"] = sw
    ok &= max(sw.values()) < 1e-12
    wd = Q.EqWorld(**{**SMALL, "n": 8, "distributed": True, "loc": "fixed", "fixed_config": 5}); Pd = wd.joint_table(np.zeros(8))
    a, b = wd.configs[0]
    out["distributed_half_switch_max_pairwise_MI"] = max(W.mi_exact(Pd, s, j) for s in (a, b) for j in range(8) if j != s)
    out["distributed_half_switch_MI_with_any_content_pair"] = max(
        W.total_correlation(Pd, [a, j, k]) - W.mi_exact(Pd, j, k) for j, k in itertools.combinations([q for q in range(8) if q not in (a, b)], 2))
    ok &= out["distributed_half_switch_max_pairwise_MI"] < 1e-12
    wf = Q.EqWorld(); c = np.random.default_rng(3).standard_normal((20000, 8))
    mp = np.exp(wf.log_prior(c)).mean(0)
    out["full_world_mean_location_prior_min_max"] = [float(mp.min()), float(mp.max())]
    P2 = wf.pooled_pairs(np.full(wf.C, 1 / wf.C))
    out["full_world_pooled_pair_row_dev"] = float(np.abs(P2.sum(3) - 1 / 8).max())
    ok &= out["full_world_pooled_pair_row_dev"] < 1e-12
    out["ok"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------ T7b
def t7b():
    res, ok = {}, True
    fixed = {}
    for L in range(7):
        w = Q.EqWorld(**{**SMALL, "loc": "fixed", "fixed_config": L}); P = w.joint_table(np.zeros(8))
        row = {}
        for eta in ETAS:
            cr = X.Crit(P, eta)
            ch, tab = X.discover(cr, margin=MARGIN)
            one = {i: X.delta_C1(P, (i,), {}, eta) for i in range(7)}
            mixed = {k: v for k, v in tab["pairs"].items() if L in k}
            row[f"eta={eta:g}"] = dict(chosen=ch, correct=ch == (L,), dC_singles=[tab["singles"][(i,)] for i in range(7)],
                                       dC1_singles=[one[i] for i in range(7)], onestep_top=int(max(one, key=one.get)),
                                       best_pair=max(tab["pairs"], key=tab["pairs"].get), best_pair_dC=max(tab["pairs"].values()),
                                       best_mixed_pair_dC=max(mixed.values()), best_content_pair_dC=max(v for k, v in tab["pairs"].items() if L not in k))
            ok &= ch == (L,) and int(max(one, key=one.get)) == L
        fixed[L] = row
    res["fixed_location_every_L"] = fixed
    st = {}
    for fc in (0, 3):
        w = Q.EqWorld(**{**SMALL, "mode": "static", "fixed_config": fc}); P = w.joint_table(np.zeros(8))
        for eta in ETAS:
            ch, tab = X.discover(X.Crit(P, eta), margin=MARGIN)
            st[f"free={fc},eta={eta:g}"] = dict(chosen=ch, max_single=max(tab["singles"].values()), max_pair=max(tab["pairs"].values()))
            ok &= ch is None
    res["static_null"] = st
    dist = {}
    for fc in (0, 11, 22):
        w = Q.EqWorld(**{**SMALL, "n": 8, "distributed": True, "loc": "fixed", "fixed_config": fc}); P = w.joint_table(np.zeros(8))
        true = tuple(w.configs[0])
        for eta in ETAS:
            cr = X.Crit(P, eta)
            ch, tab = X.discover(cr, margin=MARGIN)
            mixed = {k: v for k, v in tab["pairs"].items() if len(set(k) & set(true)) == 1}
            pair_arg = max(tab["pairs"], key=tab["pairs"].get)
            # sequential discovery: commit the chosen half (every value), rediscover with nothing supplied
            second = {}
            if ch is not None and len(ch) == 1:
                for v in range(w.V):
                    ch2, _ = X.discover(cr, margin=MARGIN, committed={ch[0]: v}, with_pairs=True)
                    second[v] = ch2
            partner_ok = ch is not None and set(ch) <= set(true) and (len(ch) == 2 or all(
                c2 is not None and set(ch) | set(c2) == set(true) for c2 in second.values()))
            dist[f"pair={true},eta={eta:g}"] = dict(chosen=ch, chosen_in_true_pair=ch is not None and set(ch) <= set(true),
                                                  rediscovered_after_commit=second, sequential_discovery_recovers_pair=partner_ok,
                                                  pair_search_argmax=pair_arg, pair_search_argmax_is_true=pair_arg == true,
                                                  max_single=max(tab["singles"].values()), true_pair_dC=tab["pairs"][true],
                                                  best_mixed_pair_dC=max(mixed.values()),
                                                  best_content_pair_dC=max(v for k, v in tab["pairs"].items() if not set(k) & set(true)))
            ok &= partner_ok and pair_arg == true
    res["distributed_fixed"] = dist
    # hidden location: at the empty state with informative contexts, and after values develop (no role supplied)
    w = Q.EqWorld(**SMALL)
    cs = contexts(12)
    rng = np.random.default_rng(88_410)
    hid = []
    for k, c in enumerate(cs):
        P = w.joint_table(c)
        prior = np.exp(w.log_prior(c[None]))[0]
        row = dict(prior_max=float(prior.max()), prior_argmax=int(prior.argmax()))
        cr = X.Crit(P, 0.02)
        ch, tab = X.discover(cr, margin=MARGIN, with_pairs=False)
        row["empty_state_chosen"] = ch
        # develop: sample a true (config, x), commit 2 random non-switch variables, rediscover
        _, ci, x = w.sample(rng, 1, c=c[None])
        L = w.configs[int(ci[0])][0]
        vis = [int(v) for v in rng.permutation([q for q in range(7) if q != L])[:2]]
        com = {v: int(x[0, v]) for v in vis}
        ch2, tab2 = X.discover(cr, margin=MARGIN, committed=com, with_pairs=False)
        row.update(true_L=int(L), committed=vis, after_2_chosen=ch2)
        hid.append(row)
    res["hidden_location"] = hid
    res["hidden_summary"] = dict(
        empty_state_chosen_equals_prior_argmax=float(np.mean([r["empty_state_chosen"] == (r["prior_argmax"],) for r in hid if r["empty_state_chosen"]])) if any(r["empty_state_chosen"] for r in hid) else None,
        empty_state_abstain_rate=float(np.mean([r["empty_state_chosen"] is None for r in hid])),
        after_2_chosen_is_true_switch=float(np.mean([r["after_2_chosen"] == (r["true_L"],) for r in hid])))
    res["ok"] = bool(ok)
    res["note"] = ("criterion dC(S | s) = C(H \\ S | s) - E C(H \\ S | s, x_S) with set-level greedy (T7 v2's pairwise pass "
                   "count is blind to a switch whose marginals are equalized); margin 0.25 passes. Distributed switch: "
                   "the criterion credits ONE half because the rest contains its partner (which then becomes decisive); "
                   "the first run's expectation that no single fires was wrong for this criterion and was replaced by "
                   "sequential discovery (commit the chosen half, rediscover) plus the exhaustive pair-search argmax")
    return res


# ------------------------------------------------------------------------------------------------ T10, T11, T12
def build_context_tables(w, cs):
    return [w.joint_table(c) for c in cs]


def t10(w, cs, Ps):
    Fs = [W.TableF(P) for P in Ps]
    out = {}
    for P_ in (2, 3, 4):
        row = {}
        a, s = X.search_fixed(Ps, Fs, 7, P_, seed=88_420)
        row["FIXED_BEST"] = dict(assign=list(a), per_ctx=[W.kl(P, X.q_of_policy(F, X.FixedPolicy(a), P.shape)) for P, F in zip(Ps, Fs)])
        cb = []
        for P, F in zip(Ps, Fs):
            a1, _ = X.search_fixed([P], [F], 7, P_, seed=88_421, restarts=2)
            cb.append(W.kl(P, X.q_of_policy(F, X.FixedPolicy(a1), P.shape)))
        row["CTX_BEST"] = dict(per_ctx=cb)
        rng = np.random.default_rng(88_422)
        rr = []
        for P, F in zip(Ps, Fs):
            vals = []
            for _ in range(6):
                a2 = tuple(rng.permutation(np.arange(7) % P_))
                vals.append(W.kl(P, X.q_of_policy(F, X.FixedPolicy(a2), P.shape)))
            rr.append(float(np.mean(vals)))
        row["RANDOM"] = dict(per_ctx=rr)
        orc = []
        for c, P, F in zip(cs, Ps, Fs):
            prior = np.exp(w.log_prior(c[None]))[0]
            q = sum(prior[ci] * X.q_of_policy(F, X.OracleRolePolicy(w, ci), P.shape) for ci in range(w.C))
            orc.append(W.kl(P, q))
        row["ORACLE_ROLE"] = dict(per_ctx=orc)
        for eta in ETAS:
            dyn = [W.kl(P, X.q_of_policy(F, X.DynamicPolicy(P, P_, eta), P.shape)) for P, F in zip(Ps, Fs)]
            row[f"DYNAMIC_eta={eta:g}"] = dict(per_ctx=dyn)
            nos = [W.kl(P, X.q_of_policy(F, X.DynamicPolicy(P, P_, eta, structural=False), P.shape)) for P, F in zip(Ps, Fs)]
            row[f"DYNAMIC_NOSTRUCT_eta={eta:g}"] = dict(per_ctx=nos)
        for k, v in row.items():
            v["mean"] = float(np.mean(v["per_ctx"]))
        out[f"passes={P_}"] = row
    out["matched_compute_gamma1"] = {f"dynamic@{p}_vs_static@{2 * p}": dict(
        dynamic=out[f"passes={p}"]["DYNAMIC_eta=0.02"]["mean"],
        static_best=min(out[f"passes={2 * p}"][m]["mean"] for m in ("FIXED_BEST", "CTX_BEST", "RANDOM")) if f"passes={2 * p}" in out else None)
        for p in (2,)}
    out["note"] = ("dynamic = exact measurement (cost not counted); matched compute with gamma = 1 (a gate call costs one "
                   "F pass) compares dynamic at P passes with static at 2P")
    return out


def t11(w, cs, Ps, fixed_assign, kinds=("UNIFORM", "CONF", "DEP", "DEPCONF"), steps=(0, 1, 2, 4, 8, 16)):
    """T11 (committed result: kinds UNIFORM/CONF/DEP/DEPCONF, where 'CONF' was 1 - F(x_i | x_-i), now named IMPROB).
    T11b (amendment B10): six kinds, every step 0..16, matched-step and matched-compute attribution kept separate."""
    n = 7
    shape = Ps[0].shape
    Xs = W.states(shape)
    before = {}
    P_ = max(fixed_assign) + 1
    for i in range(n):
        before[i] = [k for k in range(n) if fixed_assign[k] < fixed_assign[i]]
    out = {}
    i4 = steps.index(4)
    for fam, eps_F in (("coherent_F", 0.0), ("incoherent_F", 0.6)):
        rows = {kind: {"KL_p": [], "KL_pi": []} for kind in kinds}
        fwd = {"KL_p": [], "KL_pi": []}
        for P in Ps:
            F = W.TableF(P, eps=eps_F, seed=88_430)
            pi = P if eps_F == 0 else W.chain_q(F, lambda c: [min(k for k in range(n) if k not in c)], shape)
            q0 = X.q_of_policy(F, X.FixedPolicy(fixed_assign), shape).reshape(-1)
            for kind in rows:
                wts = X.site_weights(kind, F, Xs, shape, before)
                K = X.single_site_mh_kernel(F, pi, wts, shape)
                q = q0.copy(); kp, kpi = [], []
                for t in range(max(steps) + 1):
                    if t in steps:
                        kp.append(W.kl(q, P.reshape(-1))); kpi.append(W.kl(q, pi.reshape(-1)))
                    q = q @ K
                rows[kind]["KL_p"].append(kp); rows[kind]["KL_pi"].append(kpi)
            fwd["KL_p"].append([W.kl(X.q_of_policy(F, X.FixedPolicy(a), shape), P) for a in ([fixed_assign] + [tuple(range(n))])])
            fwd["KL_pi"].append([W.kl(X.q_of_policy(F, X.FixedPolicy(a), shape), pi) for a in ([fixed_assign] + [tuple(range(n))])])
        summ = {}
        for kind, d in rows.items():
            summ[kind] = dict(KL_p_by_step=dict(zip(map(str, steps), np.mean(d["KL_p"], 0).tolist())),
                              KL_pi_by_step=dict(zip(map(str, steps), np.mean(d["KL_pi"], 0).tolist())),
                              cost_per_step=X.revision_cost(kind, n))
        k = str(steps[i4])
        diffs = {f"{a}-DEP@{k}": np.array(rows[a]["KL_p"])[:, i4] - np.array(rows["DEP"]["KL_p"])[:, i4] for a in kinds if a != "DEP"}
        summ["attribution_at_4_steps_KL_p"] = {a: dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max())) for a, v in diffs.items()}
        if len(steps) == max(steps) + 1:                                  # every step recorded: exact affordable counts
            budget = 4 * X.revision_cost("DEP", n)
            mc = {}
            for a in kinds:
                ka = min(budget // X.revision_cost(a, n), max(steps))
                v = np.array(rows[a]["KL_p"])[:, ka] - np.array(rows["DEP"]["KL_p"])[:, i4]
                mc[a] = dict(steps=int(ka), minus_DEP_at_4=dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max())))
            summ["matched_compute_vs_DEP_at_4_KL_p"] = dict(budget_F_passes=int(budget), by_kind=mc)
        summ["forward"] = dict(start_assign=list(fixed_assign), KL_p_start_and_sequential=np.mean(fwd["KL_p"], 0).tolist(),
                               KL_pi_start_and_sequential=np.mean(fwd["KL_pi"], 0).tolist(), sequential_cost_passes=n)
        out[fam] = summ
    out["note"] = ("UNIFORM at k steps is the matched-count random reviser; UNIFORM at 2n = 14+ steps approximates full "
                   "revision. cost_per_step in F passes; 'sequential' is the improved forward ordering (7 passes)")
    return out


def t12(w, cs, Ps, fixed_assign):
    rng = np.random.default_rng(88_440)
    n = 7
    out = {"schedules": [], "pair_lb": []}
    ok = True
    for P in Ps[:3]:
        F = W.TableF(P)
        for name, pol in (("FIXED", X.FixedPolicy(fixed_assign)), ("DYNAMIC", X.DynamicPolicy(P, 2, 0.02))):
            q = X.q_of_policy(F, pol, P.shape)
            ex = W.kl(P, q)
            xs = sample_table(P, 4096, rng)
            fl = np.ravel_multi_index(xs.T, P.shape)
            d = np.log(P.reshape(-1)[fl]) - np.log(np.maximum(q.reshape(-1)[fl], 1e-300))
            est, se = float(d.mean()), float(d.std() / np.sqrt(len(d)))
            lbx = pair_lb_exact(q, P); revkl = W.kl(q, P)
            lbs = pair_lb_sampled(sample_table(q, 4096, rng), P, sample_table(P, 4096, rng))
            out["schedules"].append(dict(policy=name, exact_forward_KL=ex, mc=est, se=se, exact_reverse_KL=revkl,
                                         pair_lb_exact=lbx, pair_lb_sampled=lbs))
            ok &= abs(est - ex) < 4 * se + 1e-9 and lbx <= revkl + 1e-12
    # adversarial coupling in a fixed-location world: every group's tuple (given r) and the switch preserved exactly
    wf = Q.EqWorld(**{**SMALL, "loc": "fixed", "fixed_config": 2}); P = wf.joint_table(np.zeros(8))
    L = wf.configs[0][0]
    grid = W.states(P.shape)
    qa = np.zeros(len(grid))
    rho = 0.6
    for idx, x in enumerate(grid):
        r = int(x[L] % wf.R)
        g1, g2 = wf.parts[0, r]
        T1 = [np.prod([wf.p_tie * (x[m] == wf.Fg[0, r, 0, k, l]) + (1 - wf.p_tie) / wf.V for k, m in enumerate(g1)]) for l in range(wf.V)]
        T2 = [np.prod([wf.p_tie * (x[m] == wf.Fg[0, r, 1, k, l]) + (1 - wf.p_tie) / wf.V for k, m in enumerate(g2)]) for l in range(wf.V)]
        indep = np.mean(T1) * np.mean(T2)
        coupled = np.mean([T1[l] * T2[l] for l in range(wf.V)])
        qa[idx] = (1 / wf.V) * ((1 - rho) * indep + rho * coupled)
    qa = qa.reshape(P.shape)
    # group-wise D_LB (3) of v2: switch marginal + per-group tuple KL given r
    dlb = 0.0
    for v in range(wf.V):
        r = v % wf.R
        for gi in range(wf.NG):
            mem = list(wf.parts[0, r, gi])
            sl = [slice(None)] * 7; sl[L] = v
            qv, pv = qa[tuple(sl)], P[tuple(sl)]
            free = [k for k in range(7) if k != L]
            ax = [free.index(m) for m in mem]
            tq = qv.sum(axis=tuple(a for a in range(6) if a not in ax)); tp = pv.sum(axis=tuple(a for a in range(6) if a not in ax))
            dlb += W.kl(tq / tq.sum(), tp / tp.sum()) * float(qv.sum())
    out["adversarial_cross_group"] = dict(exact_KL=W.kl(qa, P), group_wise_DLB=dlb, pair_lb_exact=pair_lb_exact(qa, P),
                                          pair_lb_sampled=pair_lb_sampled(sample_table(qa, 4096, rng), P, sample_table(P, 4096, rng)))
    a = out["adversarial_cross_group"]
    ok &= a["group_wise_DLB"] < 1e-12 and a["exact_KL"] > 1e-3 and a["pair_lb_exact"] > 1e-3 and a["pair_lb_exact"] <= a["exact_KL"] + 1e-12
    out["ok"] = bool(ok)
    return out


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    t0 = time.time()
    R = json.load(open(OUT, encoding="utf-8")) if only and os.path.exists(OUT) else {}
    if only in (None, "T13"):
        R["T13_equalization"] = t13(); print("T13", R["T13_equalization"]["ok"], round(time.time() - t0), flush=True)
    if only in (None, "T7b"):
        R["T7b_discovery_exhaustive"] = t7b(); print("T7b", R["T7b_discovery_exhaustive"]["ok"], round(time.time() - t0), flush=True)
    if only == "T11b":
        w = Q.EqWorld(**SMALL)
        cs = contexts(6)
        Ps = build_context_tables(w, cs)
        fa = tuple(R["T10_dynamic_vs_static"]["passes=2"]["FIXED_BEST"]["assign"])
        R["T11b_revision_attribution"] = t11(w, cs, Ps, fa, kinds=("UNIFORM", "CONF", "SURPRISE", "IMPROB", "DEP", "DEPCONF"),
                                             steps=tuple(range(17)))
        print("T11b done", round(time.time() - t0), flush=True)
    if only is None:
        w = Q.EqWorld(**SMALL)
        cs = contexts(6)
        Ps = build_context_tables(w, cs)
        R["T10_dynamic_vs_static"] = t10(w, cs, Ps); print("T10 done", round(time.time() - t0), flush=True)
        fa = tuple(R["T10_dynamic_vs_static"]["passes=2"]["FIXED_BEST"]["assign"])
        R["T11_revision_attribution"] = t11(w, cs, Ps, fa); print("T11 done", round(time.time() - t0), flush=True)
        R["T12_distributional_validity"] = t12(w, cs, Ps, fa); print("T12", R["T12_distributional_validity"]["ok"], round(time.time() - t0), flush=True)
    R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict) and "ok" in v)
    R["note"] = "T10 and T11 are exact characterizations (no pass/fail): they inform the Stage 1 predictions"
    R.setdefault("rerun_log", []).append(dict(only=only or "all", seconds=round(time.time() - t0, 1)))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rnd(R, 6), open(OUT, "w", encoding="utf-8", newline="\n"), indent=1)
    print("written", OUT, R["all_ok"])


if __name__ == "__main__":
    main()
