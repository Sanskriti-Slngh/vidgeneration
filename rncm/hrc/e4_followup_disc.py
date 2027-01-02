"""E4 Stage 1(b) follow-up (exploratory; status X): where does discovery break? On the same states (the run's exact
contexts, key 88_955; k = 0 and k = 3 committed non-switch variables), the structural score's top-1 hidden
candidate is compared with the true switch for:
  EXACT_P   one-step criterion dC1 on the TRUE p table            (is the criterion itself a discovery signal?)
  EXACT_F   dC1 on F's own joint q_SEQ                              (does F's representation carry it?)
  MC_F      dC1_F by MC chains through F's conditionals (m = 8)     (the gates' training target)
  GATE      G_GEN_STATE                                            (amortization)
  VIS_BAYES / BAYES  the context prior / exact posterior over locations (references)
  python e4_followup_disc.py SMALL-BIJ-H 40 [n_ctx] [n_states] -> results/hrc/e4/e4_followup_disc_<world>_s<seed>.json"""
import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import e4_core as K  # noqa: E402
import e4_eq as Q  # noqa: E402
import e4_exact as X  # noqa: E402
import e4_models as M  # noqa: E402
import e4_run as RUN  # noqa: E402


def main():
    world, seed = sys.argv[1], int(sys.argv[2])
    n_ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    n_st = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    d = os.path.join(RUN.RUNS, f"{world}_s{seed}")
    w = Q.EqWorld(**RUN.WORLDS[world]); n = w.n
    Fm = M.FullNet(n, w.V); Fm.load_state_dict(torch.load(os.path.join(d, "F.pt"))); K.freeze(Fm)
    g = M.Gate(n, w.V, mode="state"); g.load_state_dict(torch.load(os.path.join(d, "G_GEN_STATE.pt"))); K.freeze(g)
    cs = np.random.default_rng(88_955).standard_normal((RUN.FULL["K_CTX"], 8)).astype(np.float32)[:n_ctx]
    rng = np.random.default_rng(88_990 + seed)
    rec = {k: {m: [] for m in ("EXACT_P", "EXACT_F", "MC_F", "GATE", "VIS_BAYES", "BAYES")} for k in (0, 3)}
    absn = {k: {m: [] for m in ("EXACT_P", "EXACT_F", "MC_F", "GATE")} for k in (0, 3)}
    t0 = time.time()
    for ic, c in enumerate(cs):
        P = w.joint_table(c)
        F = K.NeuralTable(Fm, w, c)
        cc = torch.from_numpy(c)[None].expand(len(F.grid), -1)
        pi = np.exp(K.teacher_forced_logq(Fm, K.Seq(n), cc, F.grid)[0].numpy()).reshape(w.cards); pi /= pi.sum()
        _, ci, x = w.sample(rng, n_st, c=np.repeat(c[None], n_st, 0))
        for k in (0, 3):
            for b in range(n_st if k else 1):
                sw = w.configs[int(ci[b])][0]
                vis = np.zeros(n, bool)
                if k:
                    vis[rng.permutation([q for q in range(n) if q != sw])[:k]] = True
                com = {int(q): int(x[b, q]) for q in np.flatnonzero(vis)}
                hid = [q for q in range(n) if not vis[q]]
                sc = {"EXACT_P": np.array([X.delta_C1(P, (i,), com, RUN.ETA) for i in hid]),
                      "EXACT_F": np.array([X.delta_C1(pi, (i,), com, RUN.ETA) for i in hid])}
                xt, vt = torch.from_numpy(x[b:b + 1]), torch.from_numpy(vis[None])
                sc["MC_F"] = K.dC1_F(Fm, torch.from_numpy(c[None]), xt, vt, RUN.ETA, 8, 2)[0, hid].numpy()
                with torch.no_grad():
                    sc["GATE"] = g(torch.from_numpy(c[None]), xt, vt)[0][0, hid].numpy()
                post = w.posterior_config_partial(x[b:b + 1], vis[None], c[None]).numpy()[0]
                pri = np.exp(w.log_prior(c[None]))[0]
                loc = np.zeros(n); vb = np.zeros(n)
                for cfg, s_ in enumerate(w.configs):
                    loc[s_[0]] += post[cfg]; vb[s_[0]] += pri[cfg]
                sc["BAYES"], sc["VIS_BAYES"] = loc[hid], vb[hid]
                if k == 0:                                     # at k = 0 score the expected accuracy exactly (prior mass)
                    for m, v in sc.items():
                        rec[k][m].append(float(vb[hid[int(np.argmax(v))]] / vb[hid].sum()))
                else:
                    for m, v in sc.items():
                        rec[k][m].append(float(hid[int(np.argmax(v))] == sw))
                for m in absn[k]:
                    absn[k][m].append(float(np.max(sc[m]) <= RUN.MARGIN))
        print(ic, round(time.time() - t0), {k: {m: round(float(np.mean(v)), 3) for m, v in rec[k].items()} for k in rec}, flush=True)
    out = dict(world=world, seed=seed, n_ctx=n_ctx, n_states_k3=n_ctx * n_st, status="X (exploratory, post hoc)",
               top1={str(k): {m: K.boot(v) for m, v in rec[k].items()} for k in rec},
               abstain_rate={str(k): {m: float(np.mean(v)) for m, v in absn[k].items()} for k in absn},
               note="k = 0: expected accuracy = prior mass on the chosen location; k = 3: top-1 == true switch")
    fn = os.path.join(RUN.RES, f"e4_followup_disc_{world}_s{seed}.json")
    json.dump(out, open(fn, "w", encoding="utf-8", newline="\n"), indent=1)
    print("written", fn, round(time.time() - t0))


if __name__ == "__main__":
    main()
