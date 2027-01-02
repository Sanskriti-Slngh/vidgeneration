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
ETA, MARGIN = 0.02, 0.25       # MARGIN: development-calibrated (amendment B2); 0.5 reported as a sensitivity analysis
F_ADEQ = 0.25                   # hard stop: KL(p || q_SEQ) / TC_p above this ends the run before any downstream stage
# F architecture (width D, layers L) per world size. Full-size value fixed by the P0 probes (amendment B8/B11): the
# original D = 64, L = 3 failed adequacy (0.613); it is set only after the approved D = 128, L = 4 probe's result.
F_ARCH = {"small": (64, 3), "full": (64, 3)}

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


def train_F_cosine(world, seed, steps, batch, lr=2e-3, arch=(64, 3)):
    torch.manual_seed(seed)
    Fm = M.FullNet(world.n, world.V, D=arch[0], L=arch[1])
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
    # evaluated under both switch conditions with the same gates (trained on a 50/50 mix). PRIMARY (ruled):
    # switch_visible (v2 §8: z_0 visible): once the organizing decision is generated, is the dependence of the
    # remaining variables on the generated ones state-dependent, measurable (4A) and learnable (4B)? SECONDARY
    # (reported): switch_hidden: is that dependence detectable before the organizing decision is committed?
    res = dict(traces=traces, primary="switch_visible")
    for cond, sv, key in (("switch_visible", True, 88_900), ("switch_hidden", False, 88_905)):
        res[cond] = eval_4ab(Fm, w, S, gates, held, np.random.default_rng(key + seed), sv)
    return res


def eval_4ab(Fm, w, S, gates, held, rng, switch_visible):
    n = w.n
    c, ci, x, vis, T = K.src_states(w, rng, S["N_SRC"], switch_visible=switch_visible)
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
    res = dict(n_states=N, d={})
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
                     ("G_GEN_POS", lambda: M.GatePos(n)), ("G_GEN_NOVAL", lambda: M.Gate(n, w.V, mode="noval"))):
        tr = []
        gates[name] = K.train_gate(mk(), ds, S["GEN_STEPS"], batch=128, seed=1000 * seed + 41, trace=tr)
        traces[name] = trace_summary(tr)
        torch.save(gates[name].state_dict(), os.path.join(out_dir, f"{name}.pt"))
    return gates, traces


def gamma(Fm, gate, n):
    return M.flops_per_row(gate, n + 4) / M.flops_per_row(Fm, n + 4)


# ------------------------------------------------------------------------------------------------ 4C
def policies_4c(Fm, w, gates, P_dyn, bud, fixed_assign, ci_eval, B, key):
    """bud: passes per static policy {CTX_LEARNED, FIXED_BEST, RANDOM} (§B10: matched FLOPs or matched passes)."""
    return {"DYN_LEARNED": K.Scored(gates["G_GEN_STATE"], P_dyn, ETA),
            "CTX_LEARNED": K.Scored(gates["G_GEN_CTX"], bud["CTX_LEARNED"], ETA, static=True),
            "FIXED_BEST": K.Fixed(torch.tensor(fixed_assign[bud["FIXED_BEST"]]), bud["FIXED_BEST"]),
            "RANDOM": K.Fixed(K.random_assign(B, w.n, bud["RANDOM"], key), bud["RANDOM"]),
            "DYN_NOVAL": K.Scored(gates["G_GEN_NOVAL"], P_dyn, ETA),     # reported: dynamic, generated values withheld
            "SEQ": K.Seq(w.n),
            "ORACLE_ROLE": K.Oracle(w, ci_eval)}


GATE_CALLS_STATIC = {"CTX_LEARNED": 1, "FIXED_BEST": 0, "RANDOM": 0}


def static_budgets(P_dyn, gam, n, match):
    """matched_flops: DYN_LEARNED makes P_dyn F calls and P_dyn - 1 gate calls (none on the last pass), i.e.
    P_dyn + (P_dyn - 1) gamma F-units; each static policy gets the smallest P_s with P_s + g_s gamma >= that
    (static never gets less compute). matched_passes: P_s = P_dyn."""
    if match == "matched_passes":
        return {k: P_dyn for k in GATE_CALLS_STATIC}
    need = P_dyn + (P_dyn - 1) * gam
    return {k: int(min(n, max(P_dyn, math.ceil(need - g * gam - 1e-9)))) for k, g in GATE_CALLS_STATIC.items()}


def realized_units(cost, gam):
    return cost.F + cost.G * gam


def run_4c(Fm, w, S, seed, gates, small, out_dir):
    n = w.n
    gam = gamma(Fm, gates["G_GEN_STATE"], n)
    res = dict(gamma_gate_over_F=gam, primary_matching="matched_flops", budgets={})
    rng = np.random.default_rng(88_920 + seed)
    cv, civ, xv = w.sample(rng, S["N_VAL"])                                  # held-in validation (static selection)
    cv, xv = K.tt(cv), K.tt(xv)
    P_list = (2, 3) if small else (3, 4)
    Ps_all = {2, 4} | {p for P in P_list for m in ("matched_flops", "matched_passes")
                       for p in static_budgets(P, gam, n, m).values()} | {2 * P for P in P_list}
    fixed_assign = {}
    for p in sorted(Ps_all):
        if p < n:
            fixed_assign[p], _, _ = K.search_fixed_F(Fm, cv, xv, n, p, seed=88_930 + p)
        else:
            fixed_assign[p] = torch.arange(n)                              # a budget of n passes: sequential
    for P_dyn in P_list:
        row = dict(P_dyn=P_dyn, dyn_compute_units=P_dyn + (P_dyn - 1) * gam)
        meas_cache = {}                          # MEAS_REF does not depend on the static budgets: computed once per P_dyn
        for match in ("matched_flops", "matched_passes"):
            bud = static_budgets(P_dyn, gam, n, match)
            e = dict(budgets=bud)
            val = {}
            for name, pol in policies_4c(Fm, w, gates, P_dyn, bud, fixed_assign, civ, len(cv), 88_940).items():
                if name in GATE_CALLS_STATIC:
                    lq, _, _ = K.teacher_forced_logq(Fm, pol, cv, xv)
                    val[name] = float(-lq.mean())
            e["static_star"] = min(val, key=val.get)
            e["validation_nll"] = val
            if small:
                e.update(exact_4c(Fm, w, S, gates, P_dyn, bud, fixed_assign, e["static_star"], gam))
            else:
                e.update(mc_4c(Fm, w, S, seed, gates, P_dyn, bud, fixed_assign, e["static_star"], gam, meas_cache))
            row[match] = e
        res["budgets"][str(P_dyn)] = row
    return res, fixed_assign


def compare_4c(kl, st):
    return dict(D_static_star_minus_dyn=K.boot(kl[st] - kl["DYN_LEARNED"]),
                D_ctx_minus_dyn=K.boot(kl["CTX_LEARNED"] - kl["DYN_LEARNED"]),
                D_fixed_minus_dyn=K.boot(kl["FIXED_BEST"] - kl["DYN_LEARNED"]),
                D_random_minus_dyn=K.boot(kl["RANDOM"] - kl["DYN_LEARNED"]),
                D_oracle_role_minus_dyn=K.boot(kl["ORACLE_ROLE"] - kl["DYN_LEARNED"]),
                D_noval_minus_dyn=K.boot(kl["DYN_NOVAL"] - kl["DYN_LEARNED"]),
                D_static_star_minus_noval=K.boot(kl[st] - kl["DYN_NOVAL"]),
                ratio_dyn_over_static_excess=K.boot_ratio(kl["DYN_LEARNED"] - kl["SEQ"], kl[st] - kl["SEQ"]))


def mc_4c(Fm, w, S, seed, gates, P_dyn, bud, fixed_assign, st, gam, meas_cache):
    c, ci, x = w.sample(np.random.default_rng(88_950 + seed), S["N_EVAL"])
    lp = w.log_p(x, c).numpy()
    c, x = K.tt(c), K.tt(x)
    kl, passes, cost = {}, {}, {}
    for name, pol in policies_4c(Fm, w, gates, P_dyn, bud, fixed_assign, ci, len(c), 88_960).items():
        lq, ps, cs = K.teacher_forced_logq(Fm, pol, c, x)
        kl[name] = lp - lq.numpy(); passes[name] = float(ps.mean())
        cost[name] = dict(F_calls=cs.F, gate_calls=cs.G, units=realized_units(cs, gam))
    m = S["N_MEAS"]
    if "MEAS_REF" not in meas_cache:
        lq, ps, cs = K.teacher_forced_logq(Fm, K.Measured(Fm, P_dyn, ETA, S["M_CH"], S["M_I"]), c[:m], x[:m])
        meas_cache["MEAS_REF"] = (lp[:m] - lq.numpy(), float(ps.mean()), cs.F)
    kl["MEAS_REF"], passes["MEAS_REF"], fcalls = meas_cache["MEAS_REF"]
    cost["MEAS_REF"] = dict(F_calls=fcalls, gate_calls=0, units=None, note="measurement F calls not counted: not cost-matched")
    out = dict(exact=False, KL={k: K.boot(v) for k, v in kl.items()}, passes=passes, realized_cost=cost,
               static_compute_ge_dyn={k: cost[k]["units"] >= cost["DYN_LEARNED"]["units"] - 1e-9 for k in GATE_CALLS_STATIC})
    out.update(compare_4c(kl, st))
    out["MEAS_REF_minus_dyn_same_contexts"] = K.boot(kl["MEAS_REF"] - kl["DYN_LEARNED"][:m])
    held = held_out(w)
    if held:
        hd = np.isin(ci, held)
        out["D_ctx_minus_dyn_by_split"] = dict(train=K.boot((kl["CTX_LEARNED"] - kl["DYN_LEARNED"])[~hd]),
                                               held_out=K.boot((kl["CTX_LEARNED"] - kl["DYN_LEARNED"])[hd]))
    return out


def grid_tensor(w):
    return torch.tensor(list(itertools.product(range(w.V), repeat=w.n)))


def exact_4c(Fm, w, S, gates, P_dyn, bud, fixed_assign, st, gam):
    """exact forward KL per context (teacher forcing over the full grid; q must sum to 1) plus the MC estimate on
    p-samples, for the estimator validation (§B5)."""
    grid = grid_tensor(w)
    cs = np.random.default_rng(88_955).standard_normal((S["K_CTX"], 8)).astype(np.float32)
    kl, cost = {}, {}
    qsum, mc_check = [], []
    rng = np.random.default_rng(88_956)
    for k, c in enumerate(cs):
        lp = w.log_p(grid.numpy(), np.repeat(c[None], len(grid), 0)).numpy()
        P = np.exp(lp)
        cc = torch.from_numpy(c)[None].expand(len(grid), -1)
        prior = np.exp(w.log_prior(c[None]))[0]
        for name, pol in policies_4c(Fm, w, gates, P_dyn, bud, fixed_assign, np.zeros(len(grid), int), len(grid), 88_960 + k).items():
            if name == "ORACLE_ROLE":
                q = sum(prior[ci] * np.exp(K.teacher_forced_logq(Fm, K.Oracle(w, np.full(len(grid), ci)), cc, grid)[0].numpy())
                        for ci in range(w.C))
                lq = np.log(np.maximum(q, 1e-300))
            else:
                if name == "RANDOM":
                    pol = K.Fixed(K.random_assign(1, w.n, bud["RANDOM"], 88_960 + k)[0], bud["RANDOM"])
                lq_t, _, cs_ = K.teacher_forced_logq(Fm, pol, cc, grid)
                lq = lq_t.numpy()
                cost[name] = dict(F_calls=cs_.F, gate_calls=cs_.G, units=realized_units(cs_, gam))
            qsum.append(float(np.exp(lq).sum()))
            kl.setdefault(name, []).append(float((P * (lp - lq)).sum()))
            if name == "DYN_LEARNED" and k < 4:
                fl = rng.choice(len(grid), 2048, p=P / P.sum())
                d = lp[fl] - lq[fl]
                mc_check.append(dict(exact=kl[name][-1], mc=float(d.mean()), se=float(d.std() / math.sqrt(len(d)))))
    kl = {k: np.array(v) for k, v in kl.items()}
    out = dict(exact=True, KL={k: K.boot(v) for k, v in kl.items()}, q_sum_min_max=[min(qsum), max(qsum)], mc_vs_exact=mc_check,
               realized_cost=cost,
               static_compute_ge_dyn={k: cost[k]["units"] >= cost["DYN_LEARNED"]["units"] - 1e-9 for k in GATE_CALLS_STATIC})
    out.update(compare_4c(kl, st))
    return out


# ------------------------------------------------------------------------------------------------ 4D (enumerable worlds, exact)
def run_4d_exact(Fm, w, S, fixed_assign, gates):
    n = w.n
    grid = grid_tensor(w)
    cs = np.random.default_rng(88_957).standard_normal((S["K_CTX"], 8)).astype(np.float32)
    start_P = 2
    a = fixed_assign[start_P]
    before = {i: [k for k in range(n) if a[k] < a[i]] for i in range(n)}
    steps = tuple(range(17))                                  # every step: exact affordable counts (amendment B10)
    kinds = ("UNIFORM", "CONF", "SURPRISE", "IMPROB", "DEP", "DEPCONF")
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
    # MATCHED STEPS (the attribution question: which selection rule targets revision best per step)
    out["attribution_4_steps"] = {f"{k}-DEP": K.boot(kp[k] - kp["DEP"]) for k in kinds if k != "DEP"}
    out["attribution_4_steps"]["NONE-DEP"] = K.boot(np.array(fwd["start"])[:, 0] - kp["DEP"])
    out["attribution_4_steps"]["FULL16-DEP"] = K.boot(np.array(rec["UNIFORM"]["KL_p"])[:, 16] - kp["DEP"])
    # MATCHED COMPUTE (the efficiency question), kept separate: every reviser at the exact number of steps that
    # DEP's 4-step cost affords (floor), e.g. UNIFORM 11 steps at n = 7
    budget = 4 * X.revision_cost("DEP", n)
    out["matched_compute"] = dict(budget_F_passes=budget, by_kind={})
    for k in kinds:
        ka = min(budget // X.revision_cost(k, n), max(steps))
        out["matched_compute"]["by_kind"][k] = dict(steps=int(ka), minus_DEP_at_4=K.boot(np.array(rec[k]["KL_p"])[:, ka] - kp["DEP"]))
    out["forward"] = {k: dict(KL_p=K.boot(np.array(v)[:, 0]), KL_pi=K.boot(np.array(v)[:, 1])) for k, v in fwd.items() if v}
    out["forward"]["cost_F_passes"] = dict(start=start_P, start_plus_DEP4=start_P + budget, SEQ=n,
                                           DYN3=f"3 F + 2 gate calls", FIXED4=4)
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
    for k in (0, 2, 3, 4):                      # k = 3: the small world's actual adaptive decision point (after pass 1)
        c, ci, x, vis = disc_states(w, np.random.default_rng(88_970 + 10 * seed + k), S["N_DISC"], k)
        hid = ~vis
        # controls for candidate elimination (amendment B10): every scorer's argmax is over the same hidden
        # candidates. VIS_BAYES = exact value-blind optimum (the context prior over the hidden candidates: no
        # procedure that ignores the visible values can do better). G_GEN_SHUF = the state gate with the visible
        # values replaced by another state's (same visibility pattern and candidates).
        perm = torch.roll(torch.arange(len(c)), 1)
        x_shuf = torch.where(vis, x[perm], x)
        with torch.no_grad():
            sc = {g: gates[g](c, x, vis)[0] for g in ("G_GEN_STATE", "G_GEN_CTX", "G_GEN_POS", "G_GEN_NOVAL")}
            sc["G_GEN_SHUF"] = gates["G_GEN_STATE"](c, x_shuf, vis)[0]

        def loc_prob(post):
            pp = torch.zeros(len(c), w.n)
            for cfg, sw in enumerate(w.configs):
                for s_ in sw:
                    pp[:, s_] += post[:, cfg]
            return pp
        sc["BAYES_CEILING"] = loc_prob(w.posterior_config_partial(x.numpy(), vis.numpy(), c.numpy()).float())
        sc["VIS_BAYES"] = loc_prob(torch.from_numpy(np.exp(w.log_prior(c.numpy()))).float())
        if w.mode == "pos" and held:
            # reference only: the ceiling of a procedure told which split the configuration is in
            split_of = np.isin(np.arange(w.C), held)
            lp_ = w.log_prior(c.numpy()) + w.log_p_partial_given_config(x.numpy(), vis.numpy()).numpy()
            in_split = split_of[None, :] == np.isin(ci, held)[:, None]
            lp_ = np.where(in_split, lp_, -np.inf)
            sc["BAYES_SPLIT_KNOWN"] = loc_prob(torch.softmax(torch.from_numpy(lp_), -1).float())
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
            if name.startswith("G_GEN") or name == "MEAS_REF":
                mx = s.max(1).values.numpy()
                r["abstain_rate"] = float((mx <= MARGIN).mean())              # development-calibrated margin 0.25
                r["abstain_rate_margin_0.5"] = float((mx <= 0.5).mean())       # sensitivity: v2's original margin
                # forced choice (acc, above) vs selective: accuracy among the states where the gate commits
                com = mx > MARGIN
                r["coverage"] = float(com.mean())
                r["acc_when_committing"] = K.boot(corr[com]) if com.any() else None
            row[name] = r
        a_ = corr_of["G_GEN_STATE"]
        row["paired"] = {f"STATE-{b_}": K.boot(a_ - corr_of[k_]) for b_, k_ in
                         (("CTX", "G_GEN_CTX"), ("POS", "G_GEN_POS"), ("SHUF", "G_GEN_SHUF"), ("VIS_BAYES", "VIS_BAYES"),
                          ("NOVAL", "G_GEN_NOVAL"))}
        row["gain_over_VIS_BAYES_per_state"] = a_ - corr_of["VIS_BAYES"]          # for the development rule (dropped below)
        if w.mode == "pos" and held and hd.any() and (~hd).any():
            for b_, k_ in (("POS", "G_GEN_POS"), ("VIS_BAYES", "VIS_BAYES"), ("SHUF", "G_GEN_SHUF")):
                row["paired"][f"STATE-{b_}_held_out"] = K.boot((a_ - corr_of[k_])[hd])
                row["paired"][f"STATE-{b_}_train"] = K.boot((a_ - corr_of[k_])[~hd])
        res["by_k"][str(k)] = row
    # development beyond candidate elimination: the gain over the value-blind optimum grows from k = 0 to k = 4
    # (independent samples per k: a two-sample bootstrap)
    g0, g4 = res["by_k"]["0"].pop("gain_over_VIS_BAYES_per_state"), res["by_k"]["4"].pop("gain_over_VIS_BAYES_per_state")
    g3 = res["by_k"]["3"].pop("gain_over_VIS_BAYES_per_state")
    res["by_k"]["2"].pop("gain_over_VIS_BAYES_per_state", None)
    rb3 = np.random.default_rng(1)
    bs3 = [g3[rb3.integers(0, len(g3), len(g3))].mean() - g0[rb3.integers(0, len(g0), len(g0))].mean() for _ in range(2000)]
    res["development_gain_over_VIS_BAYES_k3_minus_k0_reported"] = dict(est=float(g3.mean() - g0.mean()),
                                                                       ci95=[float(v) for v in np.percentile(bs3, [2.5, 97.5])])
    res["scheduler_states"] = scheduler_states(Fm, w, S, seed, gates)
    rb = np.random.default_rng(0)
    bs = [g4[rb.integers(0, len(g4), len(g4))].mean() - g0[rb.integers(0, len(g0), len(g0))].mean() for _ in range(2000)]
    res["development_gain_over_VIS_BAYES_k4_minus_k0"] = dict(est=float(g4.mean() - g0.mean()),
                                                              ci95=[float(v) for v in np.percentile(bs, [2.5, 97.5])])
    res["bayes_ceiling_note"] = ("BAYES_CEILING = exact p(location | x_V, c) with every configuration in the prior: the "
                                 "right ceiling on both splits, because no scorer is told the split. BAYES_SPLIT_KNOWN "
                                 "(prior restricted to the row's split) is reported as a reference only.")
    return res


@torch.no_grad()
def scheduler_states(Fm, w, S, seed, gates, P_dyn=None):
    """discovery on the states the schedulers actually produce (reported; amendment B12). Each policy is run for its
    first P - 1 passes, (a) teacher-forced on p-samples (true switch known) and (b) free-running from F (values drawn
    from F; scored by p's exact posterior over the location, since a q-sample has no true configuration). Recorded
    per decision pass t: the fraction of rows whose switch was committed at pass t, and, on rows where it is still
    hidden, whether the gate's top-1 hidden candidate is the switch (forced choice) against BAYES_CEILING / VIS_BAYES."""
    n = w.n
    P_dyn = P_dyn or (3 if n <= 8 else 4)
    N = S["N_DISC"]
    c, ci, x = w.sample(np.random.default_rng(88_975 + seed), N)
    c, x = K.tt(c), K.tt(x)
    sw = torch.tensor([w.configs[int(a)][0] for a in ci])
    prior = torch.from_numpy(np.exp(w.log_prior(c.numpy()))).float()
    out = {}
    for mode_ in ("teacher_forced", "free_running"):
        g = torch.Generator().manual_seed(88_976 + seed)
        res = {}
        for name, gname in (("DYN_LEARNED", "G_GEN_STATE"), ("DYN_NOVAL", "G_GEN_NOVAL"), ("CTX_LEARNED", "G_GEN_CTX")):
            pol = K.Scored(gates[gname], P_dyn, ETA, static=(name == "CTX_LEARNED"))
            xs = x.clone()
            vis = torch.zeros(N, n, dtype=torch.bool)
            cost = K.Cost()
            per = []
            for t in range(P_dyn - 1):
                s_gate = gates[gname](c, xs, vis if name != "CTX_LEARNED" else torch.zeros_like(vis))[0]
                post = w.posterior_config_partial(xs.numpy(), vis.numpy(), c.numpy()).float()
                locp = torch.zeros(N, n); vb = torch.zeros(N, n)
                for cfg, s_ in enumerate(w.configs):
                    locp[:, s_[0]] += post[:, cfg]; vb[:, s_[0]] += prior[:, cfg]
                hid = ~vis
                top = lambda sc: torch.where(hid, torch.nan_to_num(sc, nan=-1e9), torch.full_like(sc, -float("inf"))).argmax(1)
                tg, tb, tv = top(s_gate), top(locp), top(vb)
                if mode_ == "teacher_forced":
                    alive = hid[torch.arange(N), sw]
                    acc = lambda tt_: K.boot((tt_ == sw)[alive].float().numpy()) if alive.any() else None
                    row = dict(t=t, switch_hidden_frac=float(alive.float().mean()), acc_gate=acc(tg), acc_bayes=acc(tb), acc_vis_bayes=acc(tv))
                else:
                    pm = lambda tt_: K.boot(locp[torch.arange(N), tt_].numpy())     # p's posterior mass on the choice
                    row = dict(t=t, post_mass_gate=pm(tg), post_mass_bayes=pm(tb), post_mass_vis_bayes=pm(tv))
                A = pol.choose(c, xs, vis, t, cost) & ~vis
                if mode_ == "teacher_forced":
                    row["switch_committed_this_pass"] = float(A[torch.arange(N), sw].float().mean())
                else:
                    lp = K.logp(Fm, c, xs, vis)
                    smp = torch.multinomial(lp.exp().reshape(-1, Fm.V), 1, generator=g).view(N, n)
                    xs = torch.where(A, smp, xs)
                    row["bayes_location_mass_committed_this_pass"] = float((locp * A.float()).sum(1).mean())
                vis = vis | A
                per.append(row)
            res[name] = per
        out[mode_] = res
    out["P_dyn"] = P_dyn
    out["random_commit_rate_pass0"] = float(math.ceil(n / P_dyn) / n)
    return out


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
    arch = F_ARCH["small" if small else "full"]
    res["F_arch"] = dict(D=arch[0], L=arch[1])
    Fm, tr = train_F_cosine(w, a.seed, S["F_STEPS"], S["F_BATCH"], arch=arch)
    torch.save(Fm.state_dict(), os.path.join(out_dir, "F.pt"))
    res["F_trace"] = trace_summary(tr); tick("F")
    res["F_adequacy"] = f_adequacy(Fm, w, S, small); tick("F_adequacy")
    stop = res["F_adequacy"]["ratio"] > F_ADEQ
    res["F_adequacy"].update(threshold=F_ADEQ, adequate=not stop)
    if stop and not a.smoke:                                          # hard stop (amendment B10 item 6)
        res.update(complete=False, stopped="F inadequate: KL(p || q_SEQ) / TC_p = %.4f > %.2f; no downstream stage was run"
                   % (res["F_adequacy"]["ratio"], F_ADEQ), nonfinite=count_nonfinite(res))
        os.makedirs(RES, exist_ok=True)
        fn = os.path.join(RES, f"e4_{tag}.json")
        json.dump(res, open(fn, "w", encoding="utf-8", newline="\n"), indent=1, default=float)
        print("STOPPED", res["stopped"], "->", fn)
        return
    if stop:
        res["F_adequacy"]["smoke_note"] = "a full run would stop here (smoke F is untrained by design)"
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
