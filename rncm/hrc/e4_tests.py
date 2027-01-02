"""E4 v2 correctness tests (E4_DESIGN_V2.md §9). CPU, numpy. Small worlds are enumerated exactly (6 content slots, 3
values, 2 regimes, one switch: 1,458 states). -> results/hrc/e4/e4_design_tests.json"""
import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import e4_world as W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "hrc", "e4", "e4_design_tests.json")
SMALL = dict(n_slots=6, V=3, R=2, gsize=3, p_tie=0.85, kappa=0.0, seed=88_001)


def small(**kw):
    return W.World(**{**SMALL, **kw})


def pointwise_cmi(P, i, j, committed):
    """I(x_i; x_j | x_C = c) at the committed values (C = committed dict)."""
    idx = tuple(committed.get(k, slice(None)) for k in range(P.ndim))
    Q = P[idx]
    Q = Q / Q.sum()
    free = [k for k in range(P.ndim) if k not in committed]
    a, b = free.index(i), free.index(j)
    keep = lambda ax: Q.sum(axis=tuple(k for k in range(Q.ndim) if k not in ax))
    pij = keep((a, b)); pi_ = pij.sum(1, keepdims=True); pj = pij.sum(0, keepdims=True)
    m = pij > 0
    return float((pij[m] * (np.log(pij[m]) - np.log((pi_ * pj)[m]))).sum())


def greedy_parallel(P, committed, eta=1e-10, order=None):
    hidden = [k for k in range(P.ndim) if k not in committed]
    order = hidden if order is None else [k for k in order if k in hidden]
    chosen = []
    for k in order:
        if all(pointwise_cmi(P, k, c, committed) < eta for c in chosen):
            chosen.append(k)
    return chosen


def expected_passes(F, passes_fn, shape):
    """E[# passes] of a (possibly state-dependent) schedule, by the same recursion as chain_q."""
    import itertools
    n = len(shape)
    tot = [0.0]

    def rec(committed, prob, k):
        if len(committed) == n:
            tot[0] += prob * k
            return
        A = sorted(passes_fn(dict(committed)))
        H = [q for q in range(n) if q not in committed]
        for vals in itertools.product(*[range(shape[q]) for q in A]):
            pr = prob
            for i, v in zip(A, vals):
                idx = tuple(committed[q] if q in committed else (v if q == i else 0) for q in range(n))
                pr *= F.single(i, H)[idx]
            if pr > 1e-15:
                c2 = dict(committed); c2.update(dict(zip(A, vals)))
                rec(c2, pr, k + 1)
    rec({}, 1.0, 0)
    return tot[0]


def main():
    t0 = time.time()
    R = {}
    rng = np.random.default_rng(0)

    # ---- T1 exact likelihood and sampler (all transforms)
    t1 = {}
    for tr in ("copy", "shift", "bijection", "sum"):
        w = small(transform=tr)
        P, raw = w.joint_table()
        _, x = w.sample(rng, 40_000)
        cnt = np.bincount(np.ravel_multi_index(x.T, w.cards), minlength=P.size).astype(float)
        exp_ = P.reshape(-1) * len(x)
        chi = float((((cnt - exp_) ** 2) / exp_).sum()); df = P.size - 1
        t1[tr] = dict(normalization=raw, chi2_over_df=chi / df, ok=abs(raw - 1) < 1e-9 and abs(chi / df - 1) < 4 * np.sqrt(2 / df))
    big = W.World(transform="shift")
    gd = [big.group_tuple_dist(r, g).sum() for r in range(4) for g in range(4)]
    t1["full_size_group_tables_sum_to_1"] = bool(np.allclose(gd, 1.0))
    R["T1_likelihood_and_sampler"] = dict(per_transform=t1, ok=all(v["ok"] for v in t1.values() if isinstance(v, dict)) and t1["full_size_group_tables_sum_to_1"])

    # ---- T2 null worlds (review point 5)
    t2 = {}
    for nul in ("none", "structure", "full"):
        w = small(null=nul)
        P, _ = w.joint_table()
        content = list(range(1, P.ndim))
        Psw = W.marg(P, [0]); Pc = W.marg(P, content)
        mi = W.kl(P, np.broadcast_to(Psw * Pc, P.shape))                       # I(z_0; content)
        cross_given = max(W.mi_exact(P, i, j, (0,)) for i in range(1, 7) for j in range(i + 1, 7)
                          if not any({i - 1, j - 1} <= set(g) for g in w.parts[0]) and not any({i - 1, j - 1} <= set(g) for g in w.parts[1]))  \
            if nul == "none" else None
        t2[nul] = dict(I_switch_content=mi, max_cross_group_cmi_given_switch=cross_given)
    wf = W.World(null="full"); ws = W.World(null="structure")
    t2["full_size_full_null_params_shared"] = bool((wf.parts == wf.parts[:1]).all() and np.allclose(wf.pi, wf.pi[:1]))
    t2["full_size_structure_null_pi_differs"] = bool(not np.allclose(ws.pi, ws.pi[:1]))
    R["T2_null_worlds"] = dict(res=t2, ok=t2["full"]["I_switch_content"] < 1e-12 and t2["structure"]["I_switch_content"] > 1e-3
                               and t2["none"]["I_switch_content"] > 1e-3 and t2["full_size_full_null_params_shared"]
                               and t2["full_size_structure_null_pi_differs"],
                               note="'structure' is the CD1-style null that E4 v1 proposed: the switch still moves the content")

    # ---- T3 KL estimation (review points 1, 6)
    w = small(); P, _ = w.joint_table(); F = W.TableF(P)
    seq = lambda c: [min(k for k in range(P.ndim) if k not in c)]                        # switch first, one at a time
    q_seq = W.chain_q(F, seq, P.shape)
    fixed = [[1, 4], [2, 5], [3, 6], [0]]                                               # switch last, 2 content per pass
    late = lambda c: next(p for p in fixed if not set(p) & set(c))
    q_late = W.chain_q(F, late, P.shape)
    kl_exact = W.kl(P, q_late)
    _, xs = w.sample(rng, 4096)
    fl = np.ravel_multi_index(xs.T, P.shape)
    d = np.log(P.reshape(-1)[fl]) - np.log(q_late.reshape(-1)[fl])
    est, se = float(d.mean()), float(d.std() / np.sqrt(len(d)))
    wb = W.World(n_slots=12, V=8, R=4, transform="shift")
    cb, xb = wb.sample(rng, 4096)
    lpb = wb.log_p(xb, cb)
    keys, inv, cnt = np.unique(xb, axis=0, return_inverse=True, return_counts=True)
    phat = cnt / len(xb)
    lp_first = np.array([lpb[np.flatnonzero(inv.reshape(-1) == k)[0]] for k in range(len(keys))])
    plug = float((phat * (np.log(phat) - lp_first)).sum())                               # plug-in KL(p_hat || p), truth 0
    R["T3_kl_estimation"] = dict(chain_q_sums_to_1=float(q_late.sum()), sequential_F_equals_p_KL=W.kl(P, q_seq),
                                 switch_late_fixed_KL_exact=kl_exact, mc_estimate=est, mc_se=se,
                                 plugin_KL_of_exact_samples_full_world=plug, plugin_distinct_states=int(len(keys)),
                                 ok=abs(q_late.sum() - 1) < 1e-9 and W.kl(P, q_seq) < 1e-10 and abs(est - kl_exact) < 4 * se and plug > 1.0)

    # ---- T4 hidden-to-hidden dependence (review point 4)
    pairs = [(1, 2), (1, 4), (2, 6), (3, 5)]
    t4 = {}
    dmax = 0.0
    for i, j in pairs:
        v0 = W.hidden_pair_info_via_commit(F, [], i, j, P.shape)
        est0 = float((np.broadcast_to(v0, P.shape) * P).sum())
        vs = W.hidden_pair_info_via_commit(F, [0], i, j, P.shape)
        est1 = float((np.broadcast_to(vs, P.shape) * P).sum())
        ex0, ex1 = W.mi_exact(P, i, j), W.mi_exact(P, i, j, (0,))
        dmax = max(dmax, abs(est0 - ex0), abs(est1 - ex1))
        # parallel commit of {i, j} first (the rest sequential) costs exactly I(x_i; x_j)
        par = lambda c, i=i, j=j: [i, j] if not c else [min(k for k in range(P.ndim) if k not in c)]
        t4[f"{i},{j}"] = dict(I=ex0, I_given_switch=ex1, parallel_pair_KL=W.kl(P, W.chain_q(F, par, P.shape)))
    tri = [1, 2, 3]
    par3 = lambda c: tri if not c else [min(k for k in range(P.ndim) if k not in c)]
    ws_ = small(transform="sum"); Ps, _ = ws_.joint_table(); Fs = W.TableF(Ps)
    g0 = [int(s) + 1 for s in ws_.parts[0][0]]                                           # a, b, c of one group (regime 0)
    syn = dict(I_ac_given_switch=W.mi_exact(Ps, g0[0], g0[2], (0,)), I_bc_given_switch=W.mi_exact(Ps, g0[1], g0[2], (0,)),
               TC_abc_given_switch=W.total_correlation(Ps, g0, (0,)))
    R["T4_hidden_hidden"] = dict(commit_repredict_vs_exact_max_abs=dmax, pairs=t4,
                                 parallel_triple_KL=W.kl(P, W.chain_q(F, par3, P.shape)), TC_triple=W.total_correlation(P, tri),
                                 synergy_sum_world=syn,
                                 ok=dmax < 1e-10 and all(abs(v["parallel_pair_KL"] - v["I"]) < 1e-10 for v in t4.values())
                                 and abs(W.kl(P, W.chain_q(F, par3, P.shape)) - W.total_correlation(P, tri)) < 1e-10,
                                 note="the E2 U map scores visible -> hidden edges only; parallel commits need hidden-hidden I and, "
                                      "for synergy (sum world), set-level TC")

    # ---- T5 DEP-MH validity (review point 2)
    X = W.states(P.shape); fl = W.ravel(X, P.shape)
    loo = lambda Fm: np.stack([Fm.single(i, [i]).reshape(-1)[fl] for i in range(P.ndim)], 1)          # F(x_i | x_-i)
    trig = lambda Fm, x: [i for i in range(len(x)) if Fm.single(i, [i])[tuple(x)] < 0.2]
    Kd, zero_rev = W.det_trigger_kernel(F, P, trig, P.shape, mh=True)
    Kraw, _ = W.det_trigger_kernel(F, P, trig, P.shape, mh=False)
    p = P.reshape(-1)
    proposed_off = float(sum(zero_rev * p))
    moved_mh = float((p * (1 - np.diag(Kd))).sum())
    st_raw = W.stationary(Kraw)
    sig = lambda u: 1 / (1 + np.exp(-u))
    rho = lambda Fm, XX: 0.05 + 0.9 * sig(8.0 * (0.2 - loo(Fm)))
    K = W.mh_kernel(F, P, rho, P.shape)
    db = float(np.abs(p[:, None] * K - (p[:, None] * K).T).max())
    Fi = W.TableF(P, eps=0.6)
    q_sw = W.chain_q(Fi, seq, P.shape)                                                 # coherent joint of the incoherent F
    Ki = W.mh_kernel(Fi, q_sw, rho, P.shape)
    qs = q_sw.reshape(-1)
    db_i = float(np.abs(qs[:, None] * Ki - (qs[:, None] * Ki).T).max())
    q_rev = W.chain_q(Fi, lambda c: [max(k for k in range(P.ndim) if k not in c)], P.shape)
    g_st = W.stationary(W.gibbs_kernel(Fi, P.shape))
    R["T5_dep_mh"] = dict(
        deterministic_trigger=dict(proposal_mass_with_zero_reverse_probability=proposed_off, prob_chain_moves_per_step=moved_mh,
                                   raw_stationary_KL_from_p=W.kl(p, st_raw), raw_pK_minus_p=float(np.abs(p @ Kraw - p).max())),
        stochastic_selection_mh=dict(detailed_balance_max_abs=db, stationarity_max_abs=float(np.abs(p @ K - p).max()),
                                     prob_moves=float((p * (1 - np.diag(K))).sum()),
                                     incoherent_F_target_q_switch_first=dict(detailed_balance_max_abs=db_i,
                                                                             stationarity_max_abs=float(np.abs(qs @ Ki - qs).max()))),
        incoherence=dict(brook_path_inconsistency_coherent=W.brook_inconsistency(F, P.shape),
                         brook_path_inconsistency_incoherent=W.brook_inconsistency(Fi, P.shape),
                         KL_q_switch_first_vs_q_switch_last=W.kl(qs, q_rev.reshape(-1)),
                         KL_pseudo_gibbs_stationary_vs_q_switch_first=W.kl(g_st, qs),
                         KL_pseudo_gibbs_stationary_vs_q_switch_last=W.kl(g_st, q_rev.reshape(-1)),
                         coherent_pseudo_gibbs_equals_p_KL=W.kl(W.stationary(W.gibbs_kernel(F, P.shape)), p)),
        ok=proposed_off > 0 and db < 1e-12 and db_i < 1e-12 and W.kl(p, st_raw) > 1e-4
        and W.brook_inconsistency(F, P.shape) < 1e-9 and W.brook_inconsistency(Fi, P.shape) > 1e-3)

    # ---- T6 switch-first baseline and revision at matched cost (review point 3)
    def sw_first_recomp(c):
        if 0 not in c:
            return [0]
        return greedy_parallel(P, c)
    def late_recomp(c):
        hidden = [k for k in range(P.ndim) if k not in c]
        if hidden == [0]:
            return [0]
        return greedy_parallel(P, c, order=[k for k in hidden if k != 0]) or [0]
    t6 = {}
    for name, fn in (("switch_first_recompute", sw_first_recomp), ("switch_late_fixed", late), ("switch_late_recompute", late_recomp),
                     ("sequential", seq)):
        q = W.chain_q(F, fn, P.shape)
        t6[name] = dict(KL_p_q=W.kl(P, q), KL_q_p=W.kl(q, P), expected_passes=expected_passes(F, fn, P.shape))
    # revision: switch-late-fixed then k sweeps of the valid MH kernel (target p); KL(q K^k || p) must not increase
    qk = q_late.reshape(-1); kls = [W.kl(qk, p)]
    for _ in range(5):
        qk = qk @ K; kls.append(W.kl(qk, p))
    t6["revision_mh_KL_q_p_by_sweep"] = kls
    t6["revision_mh_moves_per_step"] = float((qk * (1 - np.diag(K))).sum())
    R["T6_switch_first_and_revision"] = dict(res=t6, ok=t6["switch_first_recompute"]["KL_p_q"] < 1e-10
                                             and t6["switch_late_fixed"]["KL_p_q"] > 1e-3 and all(b <= a + 1e-12 for a, b in zip(kls, kls[1:])),
                                             note="one MH 'sweep' here is one kernel step; cost accounting in the design, §5")

    # ---- T7 discovering the structurally important decision (review point 7)
    # candidate 1 (planned, FAILED, kept on record): dTC_i = TC(x_-i) - TC(x_-i | x_i) = sum_k I(x_i; x_k) - I(x_i; x_-i).
    # candidate 2 (operational): C(S) = expected passes of 'commit S in one pass, then greedy parallel recompute' (eta);
    # the structurally important set is argmin_S C(S). Exact P here; in E4, the pointwise CMIs come from F by
    # commit-and-repredict (T4 shows that estimator equals the exact I for a coherent F).
    def first_then_greedy(P_, S):
        def fn(c):
            if not set(S) <= set(c):
                return [k for k in S if k not in c]
            hidden = [k for k in range(P_.ndim) if k not in c]
            return greedy_parallel(P_, c) or hidden[:1]
        return fn
    t7 = {}
    for name, kw in (("positive_switch_at_3", dict(switch_pos=3)), ("full_null_switch_at_3", dict(switch_pos=3, null="full")),
                     ("structure_null_switch_at_3", dict(switch_pos=3, null="structure")),
                     ("distributed_switch", dict(switch_pos=3, distributed_switch=True))):
        w7 = small(**kw); P7, _ = w7.joint_table(); F7 = W.TableF(P7)
        n = P7.ndim
        roles = w7.roles()
        sw = [k for k, r in enumerate(roles) if r[0] == "switch"]
        dtc = []
        for i in range(n):
            rest = [k for k in range(n) if k != i]
            dtc.append(W.total_correlation(P7, rest) - W.total_correlation(P7, rest, (i,)))
        cost = [expected_passes(F7, first_then_greedy(P7, [i]), P7.shape) for i in range(n)]
        r = dict(switch_index=sw, dTC=[round(v, 6) for v in dtc], dTC_top=int(np.argmax(dtc)),
                 passes_after_committing_i_first=[round(v, 4) for v in cost], passes_top=int(np.argmin(cost)))
        if len(sw) == 2:
            r["passes_after_committing_switch_pair_first"] = expected_passes(F7, first_then_greedy(P7, sw), P7.shape)
            r["passes_after_best_content_pair_first"] = min(expected_passes(F7, first_then_greedy(P7, [i, j]), P7.shape)
                                                            for i in range(n) for j in range(i + 1, n) if i not in sw and j not in sw)
        t7[name] = r
    pos, nul, dist = t7["positive_switch_at_3"], t7["full_null_switch_at_3"], t7["distributed_switch"]
    R["T7_discovery"] = dict(
        res=t7,
        dTC_candidate_identifies_switch=pos["dTC_top"] in pos["switch_index"],
        ok=pos["passes_top"] in pos["switch_index"]
        and pos["passes_after_committing_i_first"][3] < min(v for k, v in enumerate(pos["passes_after_committing_i_first"]) if k != 3) - 0.5
        and nul["passes_after_committing_i_first"][3] >= min(nul["passes_after_committing_i_first"]) - 1e-9
        and dist["passes_after_committing_switch_pair_first"] < min(dist["passes_after_committing_i_first"]) - 0.5
        and dist["passes_after_committing_switch_pair_first"] < dist["passes_after_best_content_pair_first"] - 0.5,
        note="dTC (the planned criterion) is NOT a valid structural-importance score: committing the switch raises the "
             "remaining TC (it sharpens within-group dependence), so dTC_switch < 0. The pass-count criterion is used instead.")

    # ---- T8 beyond copies: transformations (the E4 requirement). All quantities at regime 0 (switch = 0 visible).
    def t8_world(tr, seed):
        w8 = small(transform=tr, seed=seed); P8, _ = w8.joint_table()
        P0 = P8[:1] / P8[:1].sum()
        grp = [int(s) + 1 for s in w8.parts[0][0]]
        tgt = grp[2]; cands = [k for k in range(1, 7) if k != tgt]
        mis = {k: W.mi_exact(P0, k, tgt) for k in cands}
        eqr = {k: float((W.marg(P0, [k, tgt]).squeeze() * np.eye(3)).sum()) for k in cands}
        out = dict(utility_choice_in_group=max(mis, key=mis.get) in grp, copy_heuristic_choice_in_group=max(eqr, key=eqr.get) in grp,
                   P_equal_in_group=float(np.mean([eqr[k] for k in grp if k != tgt])),
                   P_equal_cross_group=float(np.mean([eqr[k] for k in cands if k not in grp])),
                   I_in_group=float(np.mean([mis[k] for k in grp if k != tgt])),
                   I_cross_group=float(np.mean([mis[k] for k in cands if k not in grp])))
        if tr == "sum":
            out["I_target_a"], out["I_target_b"] = mis[grp[0]], mis[grp[1]]
            out["I_target_given_pair_ab"] = W.total_correlation(P0, grp) - W.mi_exact(P0, grp[0], grp[1])
        return out
    t8 = {tr: t8_world(tr, SMALL["seed"]) for tr in ("copy", "shift", "bijection", "sum")}
    sweep = {tr: [t8_world(tr, 88_100 + k) for k in range(12)] for tr in ("shift", "bijection")}
    t8["seed_sweep_12"] = {tr: dict(utility_in_group_rate=float(np.mean([v["utility_choice_in_group"] for v in vs])),
                                    copy_heuristic_in_group_rate=float(np.mean([v["copy_heuristic_choice_in_group"] for v in vs])))
                           for tr, vs in sweep.items()}
    R["T8_transformations"] = dict(
        res=t8,
        ok=all(t8[tr]["utility_choice_in_group"] for tr in ("copy", "shift", "bijection"))
        and all(v["utility_in_group_rate"] == 1.0 for v in t8["seed_sweep_12"].values())
        and t8["sum"]["I_target_a"] < 1e-9 and t8["sum"]["I_target_b"] < 1e-9 and t8["sum"]["I_target_given_pair_ab"] > 0.1,
        note="Under shift/bijection, P(equal) is informative only by accident of the value distribution (the copy heuristic finds the group in 7/12 and 8/12 seeds); exact MI always does. The sum-world copy_heuristic flag is a tie (all P = 1/3). In the sum world no single "
             "source informs the target (pairwise I = 0) while the pair does: a one-source copy gate cannot work there.")

    # ---- T9 noise: agreement is not the target (review point 6)
    agree = []
    for r in range(4):
        for g in range(4):
            T = big.group_tuple_dist(r, g)
            grp = big.parts[r][g]
            a = np.zeros(T.shape)
            for idx in np.ndindex(T.shape):
                a[idx] = max(sum(int(idx[k] == big.f(s, (lat,))) for k, s in enumerate(grp)) for lat in range(big.V))
            agree.append([float(T[a == k].sum()) for k in (1, 2, 3)])
    agree = np.array(agree).mean(0)
    R["T9_noise_agreement"] = dict(exact_P_agreement_1_2_3=agree.tolist(), ok=bool(agree[2] < 0.9 and agree[1] > 0.05),
                                   note="perfect within-group agreement has probability < 1 under the simulator")
    R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict) and "ok" in v)
    R["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(R, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
