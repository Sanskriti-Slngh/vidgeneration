"""E4 v2 Stage 1 run (E4_V2_AMENDMENTS.md §C). CPU only. One process per (world, seed):
  python e4_run.py --world POS-BIJ-H|POS-COPY-H|STATIC-BIJ|SMALL-BIJ-H|SMALL-STATIC --seed 40|41 [--smoke]
A non-smoke run is REFUSED unless runs/hrc/E4_RUN_APPROVED exists.
-> runs/hrc/e4/<world>_s<seed>[_smoke]/ (models) and results/hrc/e4/e4_<world>_s<seed>[_smoke].json
Full worlds: F adequacy, 4A/4B (source dependence, beyond copies), 4C (ordering at matched compute, exact forward KL by
eq. 2 on p-samples), 4E (discovery, held-out switch locations). Small (enumerable) worlds: the same plus EXACT 4C
(teacher forcing over the whole grid) and EXACT 4D (single-site MH kernels built from the neural F)."""
import argparse, itertools, json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F_  # noqa: E402

import e4_core as K  # noqa: E402
import e4_eq as Q  # noqa: E402
import e4_exact as X  # noqa: E402
import e4_models as M  # noqa: E402
import e4_world as W  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "runs", "hrc", "e4")
RES = os.path.join(ROOT, "results", "hrc", "e4")
APPROVAL = os.path.join(ROOT, "runs", "hrc", "E4_RUN_APPROVED")
ETA, MARGIN = 0.02, 0.25

WORLDS = {
    "POS-BIJ-H": dict(n=13, V=8, R=4, transform="bijection", mode="pos", kappa_L=2.0, seed=88_200),
    "POS-COPY-H": dict(n=13, V=8, R=4, transform="copy", mode="pos", kappa_L=2.0, seed=88_200),
    "STATIC-BIJ": dict(n=13, V=8, R=4, transform="bijection", mode="static", kappa_L=2.0, seed=88_200),
    "SMALL-BIJ-H": dict(n=7, V=3, R=3, transform="bijection", mode="pos", kappa_L=1.5, seed=88_301),
    "SMALL-STATIC": dict(n=7, V=3, R=3, transform="bijection", mode="static", kappa_L=1.5, seed=88_301),
}

FULL = dict(F_STEPS=16_000, F_BATCH=512, SRC_STEPS=2000, N_GEN=1024, GEN_STEPS=1500, N_SRC=1024, N_EVAL=4096, N_VAL=512,
            N_DISC=2048, N_MEAS=256, K_CTX=64, M_CH=8, M_I=2)
SMOKE = dict(F_STEPS=30, F_BATCH=64, SRC_STEPS=10, N_GEN=16, GEN_STEPS=10, N_SRC=48, N_EVAL=96, N_VAL=32,
             N_DISC=48, N_MEAS=8, K_CTX=3, M_CH=2, M_I=1)


def held_out(world):
    if world.C == 1:
        return []
    k = 3 if world.n >= 13 else 2
    return sorted(int(v) for v in np.random.default_rng(88_250).permutation(world.C)[:k])


def train_F_cosine(world, seed, steps, batch, lr=2e-3):
    torch.manual_seed(seed)
    Fm = M.FullNet(world.n, world.V)
    opt = torch.optim.AdamW(Fm.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = np.random.default_rng(1000 * seed + 11)
    tr = []
    for s in range(steps):
        c, _, x = world.sample(rng, batch)
        c, x = K.tt(c), K.tt(x)
        hid = K.rand_hidden(rng, batch, world.n)
        ce = F_.cross_entropy(Fm(c, x, ~hid).reshape(-1, world.V), x.reshape(-1), reduction="none").view(batch, world.n)
        loss = (world.n * (ce * hid).sum(1) / hid.sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tr.append(loss.item())
    return K.freeze(Fm), tr


def trace_summary(tr):
    tr = np.asarray(tr)
    return dict(first50=float(tr[:50].mean()), last100=float(tr[-100:].mean()), n=int(len(tr)))


# ------------------------------------------------------------------------------------------------ F adequacy
def f_adequacy(Fm, w, S, small):
    n = w.n
    if small:
        grid = torch.tensor(list(itertools.product(range(w.V), repeat=n)))
        cs = np.random.default_rng(88_450).standard_normal((16, 8)).astype(np.float32)
        kl, tc = [], []
        for c in cs:
            p = w.log_p(grid.numpy(), np.repeat(c[None], len(grid), 0)).numpy()
            lq, _, _ = K.teacher_forced_logq(Fm, K.Seq(n), torch.from_numpy(c)[None].expand(len(grid), -1), grid)
            P = np.exp(p)
            kl.append((P * (p - lq.numpy())).sum()); tc.append((P * p).sum() + n * math.log(w.V))
        return dict(excess_kl=K.boot(kl), tc=K.boot(tc), ratio=float(np.mean(kl) / np.mean(tc)), exact=True)
    c, _, x = w.sample(np.random.default_rng(88_451), S["N_EVAL"])
    lp = w.log_p(x, c).numpy()
    lq, _, _ = K.teacher_forced_logq(Fm, K.Seq(n), K.tt(c), K.tt(x))
    d = lp - lq.numpy()
    tc = lp + n * math.log(w.V)
    return dict(excess_kl=K.boot(d), tc=K.boot(tc), ratio=float(d.mean() / tc.mean()), exact=False)


# ------------------------------------------------------------------------------------------------ 4A / 4B
def run_4ab(Fm, w, S, seed, train_cfg, held, out_dir):
    n = w.n
    allowed = train_cfg if held else None

    def util_data(rng, B):
        c, ci, x, vis, T = K.src_states(w, rng, B, allowed=allowed)
        u, valid = K.removal_utility(Fm, c, x, vis)
        return c, x, vis, None, None, torch.nan_to_num(u), valid

    def sup_data(rng, B):
        c, ci, x, vis, T = K.src_states(w, rng, B, allowed=allowed)
        valid = vis[:, :, None] & ~vis[:, None, :]
        return c, x, vis, None, None, T, valid
    gates, traces = {}, {}
    for name, mk, fn, sup in (("G_SRC_STATE", lambda: M.Gate(n, w.V, mode="state"), util_data, False),
                              ("G_SRC_CTX", lambda: M.Gate(n, w.V, mode="ctx"), util_data, False),
                              ("G_SRC_EQ", lambda: M.Gate(n, w.V, mode="eq"), util_data, False),
                              ("G_SRC_POS", lambda: M.GatePos(n), util_data, False),
                              ("G_SRC_SUP", lambda: M.Gate(n, w.V, mode="state"), sup_data, True)):
        tr = []
        gates[name] = K.train_gate(mk(), fn, S["SRC_STEPS"], batch=128, seed=1000 * seed + 21, trace=tr, sup=sup)
        traces[name] = trace_summary(tr)
        torch.save(gates[name].state_dict(), os.path.join(out_dir, f"{name}.pt"))
    rng = np.random.default_rng(88_900 + seed)
    c, ci, x, vis, T = K.src_states(w, rng, S["N_SRC"], switch_visible=True)
    N = len(c)
    perm = torch.roll(torch.arange(N), 1)
    u, valid = K.removal_utility(Fm, c, x, vis)
    # MEAS-CTX: mean map over 7 other states of the same context (fresh config and values), same visible set
    uc = torch.zeros_like(u)
    for r in range(7):
        _, _, x2 = w.sample(np.random.default_rng(88_910 + r), N, c=c.numpy())
        u2, _ = K.removal_utility(Fm, c, K.tt(x2), vis)
        uc += torch.nan_to_num(u2) / 7
    us, _ = K.removal_utility(Fm, c, x[perm], vis)
    with torch.no_grad():
        sc = {g: gates[g](c, x, vis)[1] for g in gates}
        sc["G_SRC_SHUF"] = gates["G_SRC_STATE"](c, x[perm], vis)[1]
    scores = dict(MEAS_STATE=u, MEAS_CTX=uc, MEAS_SHUF=us, ORACLE=T * 1e3 + torch.nan_to_num(u), **sc)
    res = dict(n_states=N, traces=traces, d={})
    for d in (1, 2):
        rows = {}
        for name, s in scores.items():
            rows[name] = K.src_loss(Fm, c, x, vis, K.topd(s, vis, d)).numpy()
        rows["DENSE"] = K.src_loss(Fm, c, x, vis, vis[:, :, None] & ~vis[:, None, :]).numpy()
        rows["EMPTY"] = K.src_loss(Fm, c, x, vis, torch.zeros(N, n, n, dtype=torch.bool)).numpy()
        diffs = {}
        for a, b in (("MEAS_CTX", "MEAS_STATE"), ("MEAS_SHUF", "MEAS_STATE"), ("G_SRC_CTX", "G_SRC_STATE"),
                     ("G_SRC_SHUF", "G_SRC_STATE"), ("G_SRC_POS", "G_SRC_STATE"), ("G_SRC_EQ", "G_SRC_STATE"),
                     ("G_SRC_STATE", "MEAS_STATE"), ("EMPTY", "MEAS_STATE"), ("MEAS_STATE", "ORACLE"), ("MEAS_STATE", "DENSE")):
            diffs[f"{a}-{b}"] = K.boot(rows[a] - rows[b])
        res["d"][str(d)] = dict(loss={k: K.boot(v) for k, v in rows.items()}, delta=diffs)
    vv = valid
    res["auroc"] = {k: K.boot(K.auroc_rows(scores[k], T, vv)) for k in
                    ("MEAS_STATE", "G_SRC_STATE", "G_SRC_CTX", "G_SRC_EQ", "G_SRC_POS", "G_SRC_SUP", "G_SRC_SHUF")}
    hd = np.isin(ci.numpy(), held)
    if held and hd.any() and (~hd).any():
        res["auroc_by_split"] = {k: dict(train=K.boot(K.auroc_rows(scores[k][~hd], T[~hd], vv[~hd])),
                                         held_out=K.boot(K.auroc_rows(scores[k][hd], T[hd], vv[hd])))
                                 for k in ("MEAS_STATE", "G_SRC_STATE", "G_SRC_POS")}
    return res


# ------------------------------------------------------------------------------------------------ G-GEN (ordering gates)
def gen_dataset(Fm, w, S, seed, allowed):
    rng = np.random.default_rng(1000 * seed + 31)
    c, ci, x = (w.sample(rng, S["N_GEN"]) if not allowed else K.sample_allowed(w, rng, S["N_GEN"], allowed))
    n = w.n
    k = rng.integers(0, n - 1, len(c))
    rk = rng.random((len(c), n)).argsort(1).argsort(1)
    vis = torch.from_numpy(rk < k[:, None])
    c, x = K.tt(c), K.tt(x)
    g = torch.Generator().manual_seed(1000 * seed + 32)
    d = torch.cat([K.dC1_F(Fm, c[a:a + 128], x[a:a + 128], vis[a:a + 128], ETA, S["M_CH"], S["M_I"], g) for a in range(0, len(c), 128)])
    I, vI = K.pair_info(Fm, c, x, vis)
    mv = ~vis
    return K.Dataset(c, x, vis, torch.nan_to_num(d), mv, I, vI)


def train_gen_gates(ds, w, S, seed, out_dir):
    n = w.n
    gates, traces = {}, {}
    for name, mk in (("G_GEN_STATE", lambda: M.Gate(n, w.V, mode="state")), ("G_GEN_CTX", lambda: M.Gate(n, w.V, mode="ctx")),
                     ("G_GEN_POS", lambda: M.GatePos(n))):
        tr = []
        gates[name] = K.train_gate(mk(), ds, S["GEN_STEPS"], batch=128, seed=1000 * seed + 41, trace=tr)
        traces[name] = trace_summary(tr)
        torch.save(gates[name].state_dict(), os.path.join(out_dir, f"{name}.pt"))
    return gates, traces


def gamma(Fm, gate, n):
    return M.flops_per_row(gate, n + 4) / M.flops_per_row(Fm, n + 4)


# ------------------------------------------------------------------------------------------------ 4C
def policies_4c(Fm, w, gates, P_dyn, P_s, fixed_assign, ci_eval, B, key):
    return {"DYN_LEARNED": K.Scored(gates["G_GEN_STATE"], P_dyn, ETA),
            "CTX_LEARNED": K.Scored(gates["G_GEN_CTX"], P_s, ETA, static=True),
            "FIXED_BEST": K.Fixed(torch.tensor(fixed_assign[P_s]), P_s),
            "RANDOM": K.Fixed(K.random_assign(B, w.n, P_s, key), P_s),
            "SEQ": K.Seq(w.n),
            "ORACLE_ROLE": K.Oracle(w, ci_eval)}


def run_4c(Fm, w, S, seed, gates, small, out_dir):
    n = w.n
    gam = gamma(Fm, gates["G_GEN_STATE"], n)
    res = dict(gamma_gate_over_F=gam, budgets={})
    rng = np.random.default_rng(88_920 + seed)
    cv, civ, xv = w.sample(rng, S["N_VAL"])                                  # held-in validation (static selection)
    cv, xv = K.tt(cv), K.tt(xv)
    Ps_all = sorted({p for P in ((2, 3) if small else (3, 4)) for p in (P, int(math.ceil(P * (1 + gam))), 2 * P)})
    fixed_assign = {}
    for p in Ps_all:
        if p < n:
            fixed_assign[p], _, _ = K.search_fixed_F(Fm, cv, xv, n, p, seed=88_930 + p)
    for P_dyn in ((2, 3) if small else (3, 4)):
        P_s = int(math.ceil(P_dyn * (1 + gam)))
        row = dict(P_dyn=P_dyn, P_static_matched=P_s)
        # static selection on the validation split
        val = {}
        for name, pol in policies_4c(Fm, w, gates, P_dyn, P_s, fixed_assign, civ, len(cv), 88_940).items():
            if name in ("CTX_LEARNED", "FIXED_BEST", "RANDOM"):
                lq, _, _ = K.teacher_forced_logq(Fm, pol, cv, xv)
                val[name] = float(-lq.mean())
        row["static_star"] = min(val, key=val.get)
        row["validation_nll"] = val
        if small:
            row.update(exact_4c(Fm, w, S, gates, P_dyn, P_s, fixed_assign, row["static_star"]))
        else:
            c, ci, x = w.sample(np.random.default_rng(88_950 + seed), S["N_EVAL"])
            lp = w.log_p(x, c).numpy()
            c, x = K.tt(c), K.tt(x)
            kl, passes, cost = {}, {}, {}
            for name, pol in policies_4c(Fm, w, gates, P_dyn, P_s, fixed_assign, ci, len(c), 88_960).items():
                lq, ps, cs = K.teacher_forced_logq(Fm, pol, c, x)
                kl[name] = lp - lq.numpy(); passes[name] = float(ps.mean()); cost[name] = dict(F=cs.F, G=cs.G)
            m = S["N_MEAS"]
            lq, ps, cs = K.teacher_forced_logq(Fm, K.Measured(Fm, P_dyn, ETA, S["M_CH"], S["M_I"]), c[:m], x[:m])
            kl["MEAS_REF"] = lp[:m] - lq.numpy(); passes["MEAS_REF"] = float(ps.mean()); cost["MEAS_REF"] = dict(F=cs.F, G=0)
            row["KL"] = {k: K.boot(v) for k, v in kl.items()}
            row["passes"], row["cost_batches"] = passes, cost
            st = row["static_star"]
            row["D_static_star_minus_dyn"] = K.boot(kl[st] - kl["DYN_LEARNED"])
            row["D_ctx_minus_dyn"] = K.boot(kl["CTX_LEARNED"] - kl["DYN_LEARNED"])
            row["D_random_minus_dyn"] = K.boot(kl["RANDOM"] - kl["DYN_LEARNED"])
            row["ratio_dyn_over_static_excess"] = K.boot_ratio(kl["DYN_LEARNED"] - kl["SEQ"], kl[st] - kl["SEQ"])
            row["MEAS_REF_minus_dyn_same_contexts"] = K.boot(kl["MEAS_REF"] - kl["DYN_LEARNED"][:m])
            held = held_out(w)
            if held:
                hd = np.isin(ci, held)
                row["D_ctx_minus_dyn_by_split"] = dict(train=K.boot((kl["CTX_LEARNED"] - kl["DYN_LEARNED"])[~hd]),
                                                       held_out=K.boot((kl["CTX_LEARNED"] - kl["DYN_LEARNED"])[hd]))
        res["budgets"][str(P_dyn)] = row
    return res, fixed_assign


def grid_tensor(w):
    return torch.tensor(list(itertools.product(range(w.V), repeat=w.n)))


def exact_4c(Fm, w, S, gates, P_dyn, P_s, fixed_assign, static_star):
    """exact forward KL per context (teacher forcing over the full grid; q must sum to 1) plus the MC estimate on
    p-samples, for the estimator validation (§B5)."""
    grid = grid_tensor(w)
    cs = np.random.default_rng(88_955).standard_normal((S["K_CTX"], 8)).astype(np.float32)
    kl = {}
    qsum, mc_check = [], []
    rng = np.random.default_rng(88_956)
    for k, c in enumerate(cs):
        lp = w.log_p(grid.numpy(), np.repeat(c[None], len(grid), 0)).numpy()
        P = np.exp(lp)
        cc = torch.from_numpy(c)[None].expand(len(grid), -1)
        prior = np.exp(w.log_prior(c[None]))[0]
        for name, pol in policies_4c(Fm, w, gates, P_dyn, P_s, fixed_assign, np.zeros(len(grid), int), len(grid), 88_960 + k).items():
            if name == "ORACLE_ROLE":
                q = sum(prior[ci] * np.exp(K.teacher_forced_logq(Fm, K.Oracle(w, np.full(len(grid), ci)), cc, grid)[0].numpy())
                        for ci in range(w.C))
                lq = np.log(np.maximum(q, 1e-300))
            elif name == "RANDOM":
                a = K.random_assign(1, w.n, P_s, 88_960 + k)[0]
                lq = K.teacher_forced_logq(Fm, K.Fixed(a, P_s), cc, grid)[0].numpy()
            else:
                lq = K.teacher_forced_logq(Fm, pol, cc, grid)[0].numpy()
            qsum.append(float(np.exp(lq).sum()))
            kl.setdefault(name, []).append(float((P * (lp - lq)).sum()))
            if name == "DYN_LEARNED" and k < 4:
                fl = rng.choice(len(grid), 2048, p=P / P.sum())
                d = lp[fl] - lq[fl]
                mc_check.append(dict(exact=kl[name][-1], mc=float(d.mean()), se=float(d.std() / math.sqrt(len(d)))))
    kl = {k: np.array(v) for k, v in kl.items()}
    out = dict(exact=True, KL={k: K.boot(v) for k, v in kl.items()}, q_sum_min_max=[min(qsum), max(qsum)], mc_vs_exact=mc_check)
    out["D_static_star_minus_dyn"] = K.boot(kl[static_star] - kl["DYN_LEARNED"])
    out["D_ctx_minus_dyn"] = K.boot(kl["CTX_LEARNED"] - kl["DYN_LEARNED"])
    out["D_random_minus_dyn"] = K.boot(kl["RANDOM"] - kl["DYN_LEARNED"])
    out["ratio_dyn_over_static_excess"] = K.boot_ratio(kl["DYN_LEARNED"] - kl["SEQ"], kl[static_star] - kl["SEQ"])
    return out


# ------------------------------------------------------------------------------------------------ 4D (enumerable worlds, exact)
def run_4d_exact(Fm, w, S, fixed_assign, gates):
    n = w.n
    grid = grid_tensor(w)
    cs = np.random.default_rng(88_957).standard_normal((S["K_CTX"], 8)).astype(np.float32)
    start_P = 2
    a = fixed_assign[start_P]
    before = {i: [k for k in range(n) if a[k] < a[i]] for i in range(n)}
    steps = (0, 1, 2, 4, 8, 16)
    kinds = ("UNIFORM", "CONF", "DEP", "DEPCONF")
    rec = {k: dict(KL_p=[], KL_pi=[]) for k in kinds}
    fwd = dict(start=[], SEQ=[], DYN3=[], FIXED4=[])
    Xs = W.states(w.cards)
    for c in cs:
        lp = w.log_p(grid.numpy(), np.repeat(c[None], len(grid), 0)).numpy()
        P = np.exp(lp).reshape(w.cards)
        F = K.NeuralTable(Fm, w, c)
        cc = torch.from_numpy(c)[None].expand(len(grid), -1)
        pi = np.exp(K.teacher_forced_logq(Fm, K.Seq(n), cc, grid)[0].numpy()).reshape(w.cards)
        q0 = np.exp(K.teacher_forced_logq(Fm, K.Fixed(torch.tensor(a), start_P), cc, grid)[0].numpy())
        fwd["start"].append([W.kl(q0.reshape(w.cards), P), W.kl(q0.reshape(w.cards), pi)])
        fwd["SEQ"].append([W.kl(pi, P), 0.0])
        q3 = np.exp(K.teacher_forced_logq(Fm, K.Scored(gates["G_GEN_STATE"], 3, ETA), cc, grid)[0].numpy()).reshape(w.cards)
        fwd["DYN3"].append([W.kl(q3, P), W.kl(q3, pi)])
        if 4 in fixed_assign:
            q4 = np.exp(K.teacher_forced_logq(Fm, K.Fixed(torch.tensor(fixed_assign[4]), 4), cc, grid)[0].numpy()).reshape(w.cards)
            fwd["FIXED4"].append([W.kl(q4, P), W.kl(q4, pi)])
        for kind in kinds:
            wts = X.site_weights(kind, F, Xs, w.cards, before)
            Kmat = X.single_site_mh_kernel(F, pi, wts, w.cards)
            q = q0.copy(); kp, kpi = [], []
            for t in range(max(steps) + 1):
                if t in steps:
                    kp.append(W.kl(q, P.reshape(-1))); kpi.append(W.kl(q, pi.reshape(-1)))
                q = q @ Kmat
            rec[kind]["KL_p"].append(kp); rec[kind]["KL_pi"].append(kpi)
    out = dict(start=dict(P=start_P, assign=list(a)), steps=list(steps),
               cost_per_step={k: X.revision_cost(k, n) for k in kinds}, revisers={}, forward={})
    for kind in kinds:
        kp, kpi = np.array(rec[kind]["KL_p"]), np.array(rec[kind]["KL_pi"])
        out["revisers"][kind] = dict(KL_p={str(s): K.boot(kp[:, i]) for i, s in enumerate(steps)},
                                     KL_pi={str(s): K.boot(kpi[:, i]) for i, s in enumerate(steps)})
    i4 = steps.index(4)
    kp = {k: np.array(rec[k]["KL_p"])[:, i4] for k in kinds}
    out["attribution_4_steps"] = {"CONF-DEP": K.boot(kp["CONF"] - kp["DEP"]), "UNIFORM-DEP": K.boot(kp["UNIFORM"] - kp["DEP"]),
                                  "DEPCONF-DEP": K.boot(kp["DEPCONF"] - kp["DEP"]), "NONE-DEP": K.boot(np.array(fwd["start"])[:, 0] - kp["DEP"])}
    # matched cost: UNIFORM gets DEP's cost in steps (cost 4 * c_DEP / c_UNIFORM, rounded down to a recorded step)
    cD, cU = X.revision_cost("DEP", n), X.revision_cost("UNIFORM", n)
    kU = max(s for s in steps if s <= 4 * cD / cU)
    out["matched_cost"] = dict(DEP_steps=4, UNIFORM_steps=kU, cost=4 * cD,
                               **{"UNIFORM@matched-DEP@4": K.boot(np.array(rec["UNIFORM"]["KL_p"])[:, steps.index(kU)] - kp["DEP"])})
    out["forward"] = {k: dict(KL_p=K.boot(np.array(v)[:, 0]), KL_pi=K.boot(np.array(v)[:, 1])) for k, v in fwd.items() if v}
    out["forward"]["cost_passes"] = dict(start=start_P, SEQ=n, DYN3="3 passes + 3 gate calls", FIXED4=4)
    return out


# ------------------------------------------------------------------------------------------------ 4E
def disc_states(w, rng, N, k):
    """p-samples with the switch hidden and k random non-switch variables visible."""
    c, ci, x = w.sample(rng, N)
    vis = np.zeros((N, w.n), bool)
    for b in range(N):
        cand = [q for q in range(w.n) if q not in w.configs[ci[b]]]
        vis[b, rng.permutation(cand)[:k]] = True
    return K.tt(c), ci, K.tt(x), torch.from_numpy(vis)


def run_4e(Fm, w, S, seed, gates):
    held = held_out(w)
    res = dict(held_out_configs=held, by_k={})
    for k in (0, 2, 4):
        c, ci, x, vis = disc_states(w, np.random.default_rng(88_970 + 10 * seed + k), S["N_DISC"], k)
        hid = ~vis
        with torch.no_grad():
            sc = {g: gates[g](c, x, vis)[0] for g in ("G_GEN_STATE", "G_GEN_CTX", "G_GEN_POS")}
        post = w.posterior_config_partial(x.numpy(), vis.numpy(), c.numpy()).float()
        pos_prob = torch.zeros(len(c), w.n)
        for cfg, sw in enumerate(w.configs):
            for s in sw:
                pos_prob[:, s] += post[:, cfg]
        sc["BAYES_CEILING"] = pos_prob
        m = S["N_MEAS"]
        dm = K.dC1_F(Fm, c[:m], x[:m], vis[:m], ETA, S["M_CH"], S["M_I"], torch.Generator().manual_seed(88_980 + k))
        row, corr_of = {}, {}
        true = np.array([w.configs[int(a)][0] for a in ci])
        hd = np.isin(ci, held)
        for name, s in list(sc.items()) + [("MEAS_REF", dm)]:
            s = torch.where(hid[:len(s)], torch.nan_to_num(s, nan=-1e9), torch.full_like(s, -float("inf")))
            top = s.argmax(1).numpy()
            corr = (top == true[:len(top)]).astype(float)
            corr_of[name] = corr
            r = dict(acc=K.boot(corr))
            if w.mode == "pos" and held:
                h = hd[:len(top)]
                if h.any() and (~h).any():
                    r["acc_train_configs"] = K.boot(corr[~h]); r["acc_held_out_configs"] = K.boot(corr[h])
            if name != "BAYES_CEILING":
                mx = s.max(1).values.numpy()
                r["abstain_rate"] = float((mx <= MARGIN).mean())
            row[name] = r
        a_ = corr_of["G_GEN_STATE"]
        row["paired"] = {"STATE-CTX": K.boot(a_ - corr_of["G_GEN_CTX"]), "STATE-POS": K.boot(a_ - corr_of["G_GEN_POS"])}
        if w.mode == "pos" and held and hd.any() and (~hd).any():
            row["paired"]["STATE-POS_held_out"] = K.boot((a_ - corr_of["G_GEN_POS"])[hd])
            row["paired"]["STATE-POS_train"] = K.boot((a_ - corr_of["G_GEN_POS"])[~hd])
        res["by_k"][str(k)] = row
    return res


def count_nonfinite(o):
    if isinstance(o, dict):
        return sum(count_nonfinite(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return sum(count_nonfinite(v) for v in o)
    if isinstance(o, (float, np.floating)):
        return int(not np.isfinite(o))
    return 0


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=list(WORLDS), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if not a.smoke and not os.path.exists(APPROVAL):
        raise SystemExit("refused: E4 runs are not approved (runs/hrc/E4_RUN_APPROVED missing)")
    S = SMOKE if a.smoke else FULL
    w = Q.EqWorld(**WORLDS[a.world])
    small = w.n <= 8
    tag = f"{a.world}_s{a.seed}" + ("_smoke" if a.smoke else "")
    out_dir = os.path.join(RUNS, tag); os.makedirs(out_dir, exist_ok=True)
    held = held_out(w)
    train_cfg = [i for i in range(w.C) if i not in held]
    t0 = time.time()
    res = dict(world=a.world, world_kw=WORLDS[a.world], seed=a.seed, smoke=a.smoke, settings=S, eta=ETA, margin=MARGIN,
               held_out_configs=held, timings={})

    def tick(name):
        res["timings"][name] = round(time.time() - t0, 1); print(name, res["timings"][name], flush=True)
    Fm, tr = train_F_cosine(w, a.seed, S["F_STEPS"], S["F_BATCH"])
    torch.save(Fm.state_dict(), os.path.join(out_dir, "F.pt"))
    res["F_trace"] = trace_summary(tr); tick("F")
    res["F_adequacy"] = f_adequacy(Fm, w, S, small); tick("F_adequacy")
    res["4AB"] = run_4ab(Fm, w, S, a.seed, train_cfg, held, out_dir); tick("4AB")
    ds = gen_dataset(Fm, w, S, a.seed, train_cfg if held else None); tick("gen_dataset")
    gates, gtr = train_gen_gates(ds, w, S, a.seed, out_dir); res["gen_gate_traces"] = gtr; tick("gen_gates")
    res["4C"], fixed_assign = run_4c(Fm, w, S, a.seed, gates, small, out_dir); tick("4C")
    if small:
        res["4D"] = run_4d_exact(Fm, w, S, fixed_assign, gates); tick("4D")
    res["4E"] = run_4e(Fm, w, S, a.seed, gates); tick("4E")
    res["nonfinite"] = count_nonfinite(res)
    res["complete"] = True
    os.makedirs(RES, exist_ok=True)
    fn = os.path.join(RES if not a.smoke else out_dir, f"e4_{tag}.json")
    json.dump(res, open(fn, "w", encoding="utf-8", newline="\n"), indent=1, default=float)
    print("written", fn, round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
