"""E4 v2 F-adequacy diagnosis (E4_V2_AMENDMENTS.md §B8b). CPU. Where does F's approximation error come from?
Compares F's conditionals with the EXACT simulator conditionals at full size:
    p(x_i = v | x_V, c) = sum_cfg p(cfg | c) p(x_V, x_i = v | cfg) / sum_cfg p(cfg | c) p(x_V | cfg)
(e4_eq.log_p_partial_given_config: hidden content slots integrate out, a hidden switch value is summed over).
Per (state, hidden target) it records KL(p(. | x_V) || F(. | x_V)), the exact conditional entropy, and F's
cross-entropy, and breaks the KL down by
  - number of visible variables (stratified: 256 p-states for each k = 0..n-1, random k-subset visible),
  - switch visibility (the realized switch location visible or not) and whether the target is the switch,
  - the target's visible group-mates under the realized partition (0, 1, 2),
  - the exact posterior certainty of the configuration given x_V (how well the partition is identified),
  - sequential generation position t (vis = x_<t, target x_t): the chain rule gives
        KL(p || q_SEQ) = sum_t E_p KL(p(x_t | x_<t) || F(x_t | x_<t)),
    so the per-position terms must add up to the adequacy probe's KL (a validity check).
A Bayes-structured reference is also reported: the KL of the "partition-known" predictor p(x_i | x_V, cfg, r) to
the exact conditional, i.e. how much of the conditional's information is carried by knowing the partition.
  python e4_f_diagnose.py <tag> [<tag> ...]  (weights runs/hrc/e4/fprobe_<tag>.pt) -> results/hrc/e4/e4_f_diagnose_<tag>.json"""
import json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import e4_core as K  # noqa: E402
import e4_eq as Q  # noqa: E402
import e4_models as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "hrc", "e4")
RUNS = os.path.join(ROOT, "runs", "hrc", "e4")


def exact_cond(w, c, x, vis, b, i, chunk=2048):
    """targets (b[m], i[m]) -> exact log p(x_i = v | x_V, c) (M, V); x_V = vis[b] (target hidden)."""
    V = w.V
    lpr = torch.from_numpy(w.log_prior(c))                                           # (N, C)
    den = torch.cat([torch.logsumexp(lpr[a:a + chunk] + w.log_p_partial_given_config(x[a:a + chunk], vis[a:a + chunk]), -1)
                     for a in range(0, len(x), chunk)])
    M_ = len(b)
    xb = x[b].repeat_interleave(V, 0)
    vb = vis[b].repeat_interleave(V, 0)
    ib = i.repeat_interleave(V)
    vals = torch.arange(V).repeat(M_)
    xb[torch.arange(len(xb)), ib] = vals
    vb[torch.arange(len(vb)), ib] = True
    lprb = lpr[b].repeat_interleave(V, 0)
    num = torch.cat([torch.logsumexp(lprb[a:a + chunk] + w.log_p_partial_given_config(xb[a:a + chunk], vb[a:a + chunk]), -1)
                     for a in range(0, len(xb), chunk)])
    return num.view(M_, V) - den[b][:, None]


def known_partition_cond(w, ci, x, vis, b, i):
    """log p(x_i | x_V, cfg, r) with the realized configuration and regime known (the switch value is known even if
    hidden): the target's group is fixed, its visible mates enter through the group likelihood."""
    V, out = w.V, np.zeros((len(b), w.V))
    for m, (bb, ii) in enumerate(zip(b.tolist(), i.tolist())):
        cfg = int(ci[bb]); r = w.regime(cfg, x[bb].numpy())
        g = w.group_of(cfg, r)
        if g[ii] < 0:                       # the target is the switch (single switch): known r fixes x_sw mod R
            ok = (np.arange(V) % w.R) == r
            out[m] = np.where(ok, -math.log(ok.sum()), -np.inf); continue
        mem = w.parts[cfg, r, g[ii]]
        ft = w.Fg[cfg, r, g[ii]]                                                    # (gs, L)
        lik = np.ones(ft.shape[1])
        for mm, pos in enumerate(mem):
            if pos != ii and vis[bb, pos]:
                lik *= w.p_tie * (ft[mm] == int(x[bb, pos])) + (1 - w.p_tie) / V
        me = list(mem).index(ii)
        pv = np.array([(lik * (w.p_tie * (ft[me] == v) + (1 - w.p_tie) / V)).sum() for v in range(V)])
        out[m] = np.log(pv / pv.sum())
    return torch.from_numpy(out)


def kl_rows(lp, lq):
    pe = lp.exp()
    return torch.where(pe > 0, pe * (lp - lq), torch.zeros_like(pe)).sum(-1)


def summarize(kl, mask):
    v = kl[mask].numpy()
    if len(v) == 0:
        return None
    return dict(mean=float(v.mean()), se=float(v.std() / math.sqrt(len(v))), n=int(len(v)), sum_share=None)


def diagnose(tag, n_per_k=256, n_seq=1024, seed=88_470):
    ck = torch.load(os.path.join(RUNS, f"fprobe_{tag}.pt"))
    w = Q.EqWorld()
    n, V = w.n, w.V
    Fm = M.FullNet(n, V, D=ck["D"], L=ck["L"]); Fm.load_state_dict(ck["state"]); K.freeze(Fm)
    rng = np.random.default_rng(seed)
    res = dict(tag=tag, D=ck["D"], L=ck["L"], step=ck["step"], n_per_k=n_per_k, n_seq=n_seq)
    t0 = time.time()

    # ---- stratified random visibility
    rows = []
    for k in range(n):
        c, ci, x = w.sample(rng, n_per_k)
        vis = np.zeros((n_per_k, n), bool)
        for r_ in range(n_per_k):
            vis[r_, rng.permutation(n)[:k]] = True
        rows.append((c, ci, x, vis))
    c = np.concatenate([r_[0] for r_ in rows]); ci = np.concatenate([r_[1] for r_ in rows])
    x = torch.from_numpy(np.concatenate([r_[2] for r_ in rows])); vis = torch.from_numpy(np.concatenate([r_[3] for r_ in rows]))
    b, i = torch.nonzero(~vis, as_tuple=True)
    lp = exact_cond(w, c, x, vis, b, i)
    norm_dev = float((lp.exp().sum(-1) - 1).abs().max())
    lq = K.logp(Fm, K.tt(c), x, vis)[b, i].double()
    kl = kl_rows(lp, lq)
    H = -(lp.exp() * lp).sum(-1)
    ce = -lq[torch.arange(len(b)), x[b, i]]
    lk = known_partition_cond(w, ci, x, vis, b, i)
    kl_known = kl_rows(lk, lp)                                                      # info in knowing the partition, beyond x_V
    sw = torch.tensor([w.configs[int(a)][0] for a in ci])
    nvis = vis.sum(1)[b]
    sw_vis = vis[b, sw[b]]
    tgt_sw = i == sw[b]
    mates = torch.zeros(len(b), dtype=torch.long)
    for m, (bb, ii) in enumerate(zip(b.tolist(), i.tolist())):
        cfg = int(ci[bb]); g = w.group_of(cfg, w.regime(cfg, x[bb].numpy()))
        if g[ii] >= 0:
            mates[m] = int(sum(vis[bb, p] for p in w.parts[cfg, w.regime(cfg, x[bb].numpy()), g[ii]] if p != ii))
        else:
            mates[m] = -1
    post = torch.cat([w.posterior_config_partial(x[a:a + 2048].numpy(), vis[a:a + 2048].numpy(), c[a:a + 2048]).max(1).values
                      for a in range(0, len(x), 2048)])[b]
    total = float(kl.sum())

    def block(mask):
        v = kl[mask]
        if mask.sum() == 0:
            return None
        info = math.log(V) - float(H[mask].mean())                  # information available beyond the uniform marginal
        return dict(kl_mean=float(v.mean()), kl_se=float(v.std() / math.sqrt(len(v))) if len(v) > 1 else None,
                    info_available=info, share_captured=(1 - float(v.mean()) / info) if info > 1e-6 else None,
                    share_of_total_kl=float(v.sum() / total), H_exact_mean=float(H[mask].mean()), ce_F_mean=float(ce[mask].mean()),
                    info_in_partition_beyond_xV=float(kl_known[mask].mean()), n=int(mask.sum()))
    res["validity"] = dict(exact_conditional_normalization_max_dev=norm_dev,
                           ce_minus_H_minus_kl_mean=float((ce - H).mean() - kl.mean()),
                           note="E[CE_F] - E[H_exact] estimates E[KL] (different estimator of the same mean)")
    res["random_visibility"] = dict(
        all=block(torch.ones_like(kl, dtype=torch.bool)),
        by_n_visible={str(k): block(nvis == k) for k in range(n)},
        by_switch={"target_is_switch": block(tgt_sw), "switch_visible": block(sw_vis & ~tgt_sw), "switch_hidden": block(~sw_vis & ~tgt_sw)},
        by_visible_group_mates={str(m): block(mates == m) for m in (0, 1, 2)},
        by_switch_and_mates={f"switch_{'vis' if s else 'hid'}_mates{m}": block((sw_vis == s) & (mates == m)) for s in (True, False) for m in (0, 1, 2)},
        by_config_posterior_max={lab: block((post >= lo) & (post < hi)) for lab, lo, hi in
                                 (("<0.5", 0, .5), ("0.5-0.9", .5, .9), ("0.9-0.99", .9, .99), (">=0.99", .99, 1.01))},
        by_switch_visibility_and_n_visible={f"{'vis' if s else 'hid'}_k{k}": block((sw_vis == s) & (nvis == k) & ~tgt_sw)
                                            for s in (True, False) for k in range(0, n, 2)})
    # ---- distractor test: is the error in FINDING the group-mates among the visible variables, or in APPLYING the
    # within-group relation? Same targets (switch visible, >= 1 visible mate), same exact reference, three visible sets:
    # full (as sampled), switch + visible mates only (distractors removed), visible mates only (switch hidden too).
    sel = torch.nonzero(sw_vis & ~tgt_sw & (mates >= 1))[:, 0]
    sel = sel[torch.randperm(len(sel), generator=torch.Generator().manual_seed(0))[:4000]]
    bs, is_ = b[sel], i[sel]
    v_mates = torch.zeros(len(sel), n, dtype=torch.bool)
    for m, (bb, ii) in enumerate(zip(bs.tolist(), is_.tolist())):
        cfg = int(ci[bb]); r_ = w.regime(cfg, x[bb].numpy()); g = w.group_of(cfg, r_)
        for pos in w.parts[cfg, r_, g[ii]]:
            if pos != ii and vis[bb, pos]:
                v_mates[m, pos] = True
    v_sw = v_mates.clone(); v_sw[torch.arange(len(sel)), sw[bs]] = True
    cs_, xs_ = c[bs.numpy()], x[bs]
    dist = {}
    for lab, vv in (("full", vis[bs]), ("switch_and_mates_only", v_sw), ("mates_only", v_mates)):
        lp_ = exact_cond(w, cs_, xs_, vv, torch.arange(len(sel)), is_)
        lq_ = K.logp(Fm, K.tt(cs_), xs_, vv)[torch.arange(len(sel)), is_].double()
        kk = kl_rows(lp_, lq_)
        Hm = float((-(lp_.exp() * lp_).sum(-1)).mean())
        dist[lab] = dict(kl_mean=float(kk.mean()), kl_se=float(kk.std() / math.sqrt(len(kk))), H_exact_mean=Hm,
                         info_available=math.log(V) - Hm, share_captured=1 - float(kk.mean()) / (math.log(V) - Hm),
                         n_visible_mean=float(vv.sum(1).float().mean()))
    res["distractor_test"] = dict(conditions=dist, n=int(len(sel)),
                                  note="targets with the switch and >= 1 group-mate visible. Removing the other visible "
                                       "variables also removes what identifies the switch LOCATION (being visible does not mark "
                                       "a variable as the switch), so the exact conditional changes too: compare share_captured "
                                       "= 1 - KL / (log V - H_exact), not raw KL")
    res["seconds_random"] = round(time.time() - t0, 1)

    # ---- sequential positions (the adequacy KL's chain-rule terms)
    c, ci, x = w.sample(np.random.default_rng(88_451), n_seq)                       # the probe's evaluation key
    x = torch.from_numpy(x)
    per_t, per_t_sw = [], []
    sw = np.array([w.configs[int(a)][0] for a in ci])
    for t in range(n):
        vis = torch.zeros(n_seq, n, dtype=torch.bool); vis[:, :t] = True
        b = torch.arange(n_seq); i = torch.full((n_seq,), t)
        lp = exact_cond(w, c, x, vis, b, i)
        lq = K.logp(Fm, K.tt(c), x, vis)[:, t].double()
        kl = kl_rows(lp, lq)
        s_before = torch.from_numpy(sw < t); s_is = torch.from_numpy(sw == t)
        Ht = float((-(lp.exp() * lp).sum(-1)).mean())
        per_t.append(dict(t=t, kl_mean=float(kl.mean()), kl_se=float(kl.std() / math.sqrt(n_seq)), H_exact=Ht,
                          share_captured=(1 - float(kl.mean()) / (math.log(V) - Ht)) if math.log(V) - Ht > 1e-6 else None,
                          kl_switch_already_generated=float(kl[s_before].mean()) if s_before.any() else None,
                          kl_switch_not_yet=float(kl[~s_before & ~s_is].mean()) if (~s_before & ~s_is).any() else None,
                          kl_target_is_switch=float(kl[s_is].mean()) if s_is.any() else None))
    seq_sum = sum(p["kl_mean"] for p in per_t)
    seq_se = math.sqrt(sum(p["kl_se"] ** 2 for p in per_t))
    res["sequential"] = dict(per_position=per_t, sum_kl=seq_sum, sum_se_indep=seq_se,
                             note="sum over t must match the probe's MC KL(p || q_SEQ) on the same key (88_451)")
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    for tag in sys.argv[1:]:
        r = diagnose(tag)
        json.dump(r, open(os.path.join(OUT, f"e4_f_diagnose_{tag}.json"), "w", encoding="utf-8", newline="\n"), indent=1)
        print(tag, json.dumps(r["validity"]), r["sequential"]["sum_kl"], r["seconds"], flush=True)


if __name__ == "__main__":
    main()
