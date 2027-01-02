"""E4 Stage 1(b) follow-up (exploratory, post hoc; status X): an exact ladder on the small world that separates
representation, estimation and scheduling, using each run's saved F and gates.
Per context c (the run's exact-4C contexts, key 88_955), exact forward KL(p || q) of:
  SEQ                        F's floor (7 passes)
  DYN_EXACT_P@P              exact measured schedule, criterion on the TRUE p table   (perfect estimation)
  DYN_EXACT_F@P              exact measured schedule, criterion on F's own joint q_SEQ (what F represents)
  DYN_LEARNED@P / NOVAL@P    the learned gates (amortized estimation; values withheld)
  FIXED@P / CTX@P / ORACLE   static orders and switch-first
for P in (3, 4), plus the static policies at the matched-FLOP budgets of P. Generation always uses F's conditionals,
so every difference is due to the schedule.
  representation = DYN_EXACT_P - DYN_EXACT_F; estimation (amortization) = DYN_EXACT_F - DYN_LEARNED;
  scheduling value at zero gate cost = static@P - DYN_EXACT_P; overhead = static@matched - static@P.
  python e4_followup.py SMALL-BIJ-H 40 [n_ctx] -> results/hrc/e4/e4_followup_<world>_s<seed>.json"""
import json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import e4_core as K  # noqa: E402
import e4_eq as Q  # noqa: E402
import e4_exact as X  # noqa: E402
import e4_models as M  # noqa: E402
import e4_run as RUN  # noqa: E402
import e4_world as W  # noqa: E402


class GatePolicy:
    """a learned gate as an exact-table policy (same decision rule as e4_core.Scored, one state at a time)."""

    def __init__(self, gate, P_, eta, static=False):
        self.s = K.Scored(gate, P_, eta, static=static)
        self.n = gate.n
        self.cache = {}

    def choose(self, committed, t):
        key = (tuple(sorted(committed.items())), t)
        if key not in self.cache:
            x = torch.zeros(1, self.n, dtype=torch.long); vis = torch.zeros(1, self.n, dtype=torch.bool)
            for k, v in committed.items():
                x[0, k] = v; vis[0, k] = True
            A = self.s.choose(self.c, x, vis, t, K.Cost())      # static: the root (t = 0) call caches the empty-state scores
            self.cache[key] = [int(i) for i in torch.nonzero(A[0])[:, 0]]
        return self.cache[key]


def main():
    world, seed = sys.argv[1], int(sys.argv[2])
    n_ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    smoke = "--smoke" in sys.argv
    tag = f"{world}_s{seed}" + ("_smoke" if smoke else "")
    d = os.path.join(RUN.RUNS, tag)
    w = Q.EqWorld(**RUN.WORLDS[world]); n = w.n
    S = RUN.SMOKE if smoke else RUN.FULL
    Fm = M.FullNet(n, w.V); Fm.load_state_dict(torch.load(os.path.join(d, "F.pt"))); K.freeze(Fm)
    gates = {}
    for name, mk in (("G_GEN_STATE", lambda: M.Gate(n, w.V, mode="state")), ("G_GEN_CTX", lambda: M.Gate(n, w.V, mode="ctx")),
                     ("G_GEN_NOVAL", lambda: M.Gate(n, w.V, mode="noval"))):
        g = mk(); g.load_state_dict(torch.load(os.path.join(d, f"{name}.pt"))); gates[name] = K.freeze(g)
    gam = RUN.gamma(Fm, gates["G_GEN_STATE"], n)
    rng = np.random.default_rng(88_920 + seed)                                   # the run's validation split, recomputed
    cv, civ, xv = w.sample(rng, S["N_VAL"]); cv, xv = K.tt(cv), K.tt(xv)
    budgets = sorted({3, 4} | {RUN.static_budgets(P, gam, n, "matched_flops")["FIXED_BEST"] for P in (3, 4)}
                     | {RUN.static_budgets(P, gam, n, "matched_flops")["CTX_LEARNED"] for P in (3, 4)})
    fixed = {p: (K.search_fixed_F(Fm, cv, xv, n, p, seed=88_930 + p)[0] if p < n else torch.arange(n)) for p in budgets}
    cs = np.random.default_rng(88_955).standard_normal((S["K_CTX"], 8)).astype(np.float32)[:n_ctx]
    rows = []
    t0 = time.time()
    for k, c in enumerate(cs):
        P = w.joint_table(c)
        F = K.NeuralTable(Fm, w, c)
        grid = F.grid
        cc = torch.from_numpy(c)[None].expand(len(grid), -1)
        pi = np.exp(K.teacher_forced_logq(Fm, K.Seq(n), cc, grid)[0].numpy()).reshape(w.cards); pi /= pi.sum()
        r = {"SEQ": W.kl(P, pi)}
        for P_ in (3, 4):
            r[f"DYN_EXACT_P@{P_}"] = W.kl(P, X.q_of_policy(F, X.DynamicPolicy(P, P_, RUN.ETA), w.cards))
            r[f"DYN_EXACT_F@{P_}"] = W.kl(P, X.q_of_policy(F, X.DynamicPolicy(pi, P_, RUN.ETA), w.cards))
            for nm, gname, st in (("DYN_LEARNED", "G_GEN_STATE", False), ("DYN_NOVAL", "G_GEN_NOVAL", False)):
                gp = GatePolicy(gates[gname], P_, RUN.ETA, static=st); gp.c = torch.from_numpy(c)[None]
                r[f"{nm}@{P_}"] = W.kl(P, X.q_of_policy(F, gp, w.cards))
        for p in budgets:
            r[f"FIXED@{p}"] = W.kl(P, X.q_of_policy(F, X.FixedPolicy(tuple(int(v) for v in fixed[p])), w.cards))
            gp = GatePolicy(gates["G_GEN_CTX"], p, RUN.ETA, static=True); gp.c = torch.from_numpy(c)[None]
            r[f"CTX@{p}"] = W.kl(P, X.q_of_policy(F, gp, w.cards))
        prior = np.exp(w.log_prior(c[None]))[0]
        qo = sum(prior[ci] * X.q_of_policy(F, X.OracleRolePolicy(w, ci), w.cards) for ci in range(w.C))
        r["ORACLE_ROLE"] = W.kl(P, qo)
        rows.append(r)
        print(k, round(time.time() - t0), {a: round(b, 3) for a, b in r.items()}, flush=True)
    keys = rows[0].keys()
    A = {a: np.array([r_[a] for r_ in rows]) for a in keys}
    out = dict(world=world, seed=seed, n_ctx=len(rows), gamma=gam, budgets=budgets, fixed_assign={str(p): [int(v) for v in fixed[p]] for p in budgets},
               KL={a: K.boot(v) for a, v in A.items()}, status="X (exploratory, post hoc)")
    dec = {}
    for P_ in (3, 4):
        mf = RUN.static_budgets(P_, gam, n, "matched_flops")
        st_same = np.minimum(A[f"FIXED@{P_}"], A[f"CTX@{P_}"])
        st_mf = np.minimum(A[f"FIXED@{mf['FIXED_BEST']}"], A[f"CTX@{mf['CTX_LEARNED']}"])
        dec[str(P_)] = dict(
            representation_DYN_EXACT_F_minus_P=K.boot(A[f"DYN_EXACT_F@{P_}"] - A[f"DYN_EXACT_P@{P_}"]),
            estimation_LEARNED_minus_EXACT_F=K.boot(A[f"DYN_LEARNED@{P_}"] - A[f"DYN_EXACT_F@{P_}"]),
            value_use_NOVAL_minus_LEARNED=K.boot(A[f"DYN_NOVAL@{P_}"] - A[f"DYN_LEARNED@{P_}"]),
            scheduling_value_static_same_passes_minus_EXACT_P=K.boot(st_same - A[f"DYN_EXACT_P@{P_}"]),
            scheduling_value_static_matched_flops_minus_EXACT_P=K.boot(st_mf - A[f"DYN_EXACT_P@{P_}"]),
            learned_static_same_passes_minus_LEARNED=K.boot(st_same - A[f"DYN_LEARNED@{P_}"]),
            learned_static_matched_flops_minus_LEARNED=K.boot(st_mf - A[f"DYN_LEARNED@{P_}"]),
            one_extra_static_pass_gain=K.boot(st_same - np.minimum(A[f"FIXED@{P_ + 1}"], A[f"CTX@{P_ + 1}"]))
            if f"FIXED@{P_ + 1}" in A else None,
            matched_flop_budgets=mf)
    out["decomposition"] = dec
    fn = os.path.join(RUN.RES if not smoke else d, f"e4_followup_{tag}.json")
    json.dump(out, open(fn, "w", encoding="utf-8", newline="\n"), indent=1, default=float)
    print("written", fn, round(time.time() - t0))


if __name__ == "__main__":
    main()
