"""POST-HOC, EXPLORATORY audit of the GD S3 secondary result (user request 2027-01-01, items 1-5). CPU only.
Uses the saved GD units (runs/hrc/gd/s<seed>/); extra work is limited to CPU evaluation passes on the SAME saved
states (no new contexts, plans or completions are sampled; no GPU; no sealed pool). Nothing here changes any rule,
threshold or verdict of GENERATED_DEPENDENCE_REVIEW_AND_PROTOCOL.md.
  python gd_s3_audit.py  -> results/hrc/gd/gd_s3_audit.json"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import hrc_model as HM, hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE  # noqa: E402
import cd_common as CC, gd_common as G, gd_run as GR  # noqa: E402

S, K1 = SD.S, HM.K1
OUT = os.path.join(H.RES, "gd", "gd_s3_audit.json")
torch.manual_seed(0)


def boot(x):
    return SE.boot(np.asarray(x, np.float64))


def ld(d, n):
    return torch.load(os.path.join(d, f"{n}.pt"))


@torch.no_grad()
def slot_ce(m, ctx, z, V, Gm, bs=128):
    """per-slot CE (B, S) under the usable graph Gm (all other edges open)."""
    out = []
    for a in range(0, len(z), bs):
        b = slice(a, a + bs)
        lp = CC.plan_lp(m, ctx[b], z[b], ~V[b], G.graph_with(V[b], Gm[b]))
        out.append(-lp.gather(-1, z[b][..., None])[..., 0])
    return torch.cat(out)


def agg(ce, T):
    """24/|T| sum over targets T (the state_ce scale)."""
    return (S * (ce * T).sum(1) / T.sum(1)).double().numpy()


def restrict(score, allowed):
    """keep only sources in `allowed` (S,) bool; others get -inf so select_degree never takes them."""
    return torch.where(allowed[None, :, None], torch.nan_to_num(score, nan=-1e30), torch.full_like(score, float("-inf")))


def sel_stats(Gm, V):
    """Gm (B, S, S) binary; composition of selected edges by source level (fine targets only at S3/S2)."""
    e = Gm.bool()
    fine_src = e[:, K1:, :].sum((1, 2)).float(); tot = e.sum((1, 2)).float()
    n_fine_vis = V[:, K1:].sum(1).float(); n_vis = V.sum(1).float()
    return dict(frac_fine_to_fine=float((fine_src / tot).mean()), availability_fine=float((n_fine_vis / n_vis).mean()))


def diversity(Gm, V):
    """d = 1: per state, distinct sources used by the hidden targets and the share of targets reading the modal source."""
    src = Gm.argmax(1)                                                   # (B, S): source of each target
    hid = ~V
    nd, top = [], []
    for b in range(len(Gm)):
        s = src[b][hid[b]]
        u, cnt = s.unique(return_counts=True)
        nd.append(len(u)); top.append(float(cnt.max()) / len(s))
    return dict(mean_distinct_sources=float(np.mean(nd)), mean_modal_source_share=float(np.mean(top)), n_targets=int(hid[0].sum()))


def one_source(score, V, d):
    """the d sources with the largest summed score over the hidden targets, read by EVERY hidden target."""
    E = G.usable(V)
    sc = torch.where(E, torch.nan_to_num(score, nan=0.0), torch.zeros_like(score)).sum(2)        # (B, S) per source
    sc = torch.where(V, sc, torch.full_like(sc, float("-inf")))
    top = sc.topk(d, 1).indices
    Gm = torch.zeros_like(score)
    for k in range(d):
        Gm[torch.arange(len(V)), top[:, k], :] = 1.0
    return Gm * E


def permute_targets(Gm, V, seed=87_950):
    """keep the multiset of PLAN's (d = 1) sources, re-assign them to targets by a fixed per-state derangement."""
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros_like(Gm)
    changed = []
    for b in range(len(Gm)):
        h = torch.nonzero(~V[b]).flatten()
        src = Gm[b][:, h].argmax(0)
        while True:
            p = torch.randperm(len(h), generator=g)
            if (p != torch.arange(len(h))).all():
                break
        out[b, src[p], h] = 1.0
        changed.append(float((src[p] != src).float().mean()))
    return out, float(np.mean(changed))


def main():
    res = {}
    for seed in (40, 41):
        d = os.path.join(GR.RUNS, "gd", f"s{seed}")
        inp = torch.load(os.path.join(GR.RUNS, "gd", "inputs.pt"))
        m = SE.load_sd(os.path.join(DD.ROOT, f"gen_DENSE_s{seed}", "gen.pt"), "cpu")
        n3 = GR.FULL["n_s3"]
        ce_all = inp["ctx_e"]
        p3, me3, mr3, mp3, mpa3, md3 = (ld(d, k) for k in ("plans_S3_eval", "maps_S3_eval", "maps_S3_rank", "maps_S3_post", "maps_S3_postalt", "maps_S3_donor"))
        p2, me2, mr2, mp2 = (ld(d, k) for k in ("plans_S2_eval", "maps_S2_eval", "maps_S2_rank", "maps_S2_post"))
        zs = ld(d, "zstar")["z"][:n3]
        ctx = ce_all[:n3]
        P3 = p3["z"].shape[0]
        R = {}

        # ---- item 1: PLAN-U against the M2 comparators, paired, from the saved evaluations
        it1 = {}
        for state in ("S2", "S3"):
            cp, cr = (GR.FULL["comp_p"], GR.FULL["comp_r"]) if state == "S2" else (GR.FULL["comp3_p"], GR.FULL["comp3_r"])
            post = ld(d, f"eval_post_{state}")
            comps = [ld(d, f"eval_comp_{state}_p{p}_r{r}") for p in range(cp) for r in range(cr)]
            for src, ev in (("posterior", {k: v.double() for k, v in post.items() if not k.startswith("_")}),
                            ("completions", {k: torch.stack([c[k] for c in comps]).double().mean(0) for k in comps[0] if not k.startswith("_")})):
                for dd in GR.DS:
                    pl = ev[f"PLAN_d{dd}"].numpy()
                    it1[f"{state}_{src}_d{dd}"] = {f"{x}_minus_PLAN_U": boot(ev[f"{x}_d{dd}"].numpy() - pl)
                                                   for x in ("VIS_M2", "CTX_M2", "PLAN_M2", "VIS", "CTX")}
        R["item1_plan_u_vs_m2_comparators"] = it1

        # ---- S3 states for items 2-5: posterior (z*, plan-0 V) and the 2 completion states
        states = []
        Vp = p3["V"][0]
        states.append(("posterior", zs, Vp, dict(PLAN=mp3["U"], PLAN_M2=mp3["M2"], PLANSHUF=me3["U"][0], CTX=torch.nanmean(me3["U"][1:], 0),
                                                  CTX_M2=torch.nanmean(me3["M2"][1:], 0), POSTMATCH=mpa3["U"]), mp2["U"][:n3], 0))
        for p in range(GR.FULL["comp3_p"]):
            zc = ld(d, f"comp_S3_p{p}_r0")["z"]
            others = [q for q in range(P3) if q != p]
            states.append((f"comp_p{p}", zc, p3["V"][p], dict(PLAN=me3["U"][p], PLAN_M2=me3["M2"][p], PLANSHUF=me3["U"][(p + P3 // 2) % P3],
                                                             CTX=torch.nanmean(me3["U"][others], 0), CTX_M2=torch.nanmean(me3["M2"][others], 0)),
                           me2["U"][p][:n3], p))
        VIS_M2 = G.fill_undefined(torch.nanmean(mr3["M2"].flatten(0, 1), 0))[0]
        VIS_U = G.fill_undefined(torch.nanmean(mr3["U"].flatten(0, 1), 0))[0]
        VIS2_M2 = torch.nanmean(mr2["M2"].flatten(0, 1), 0)
        fine_mask = torch.zeros(S, dtype=torch.bool); fine_mask[K1:] = True
        coarse_mask = ~fine_mask

        it2, it3, it4, it5 = {}, {}, {}, {}
        rows = {k: [] for k in ("S2_DENSE", "S2_EMPTY", "S2_PLAN_d1", "S2_VISM2_d1", "S2_PLAN_d2", "S2_VISM2_d2",
                                "S3_DENSE", "S3_EMPTY", "S3c_DENSE", "S3f_DENSE",
                                *[f"S3{r}_{pol}_d{dd}" for r in ("", "c", "f") for pol in ("PLAN", "VISM2") for dd in GR.DS],
                                *[f"ONE_{pol}_d{dd}" for pol in ("PLAN", "VISM2") for dd in GR.DS], "PERM_PLAN_d1")}
        per_target = dict(recovery=[], recovery_fine_src=[], recovery_coarse_src=[])
        stab = []
        for name, zf, V, sc, U2, p in states:
            B = len(zf)
            sc = dict(sc, VIS=VIS_U.expand(B, S, S), VIS_M2=VIS_M2.expand(B, S, S), RAND=G.rand_scores(GR.EVAL[:B], GR.KEY_RAND + 1, B, "cpu"))
            # item 2: composition of selected edges
            it2[name] = {f"{pol}_d{dd}": sel_stats(G.select_degree(s_, V, dd), V) for pol, s_ in sc.items() for dd in GR.DS}
            # item 3: diversity of PLAN's and VIS-M2's d = 1 sources
            it3[name] = {pol: diversity(G.select_degree(sc[pol], V, 1), V) for pol in ("PLAN", "PLAN_M2", "VIS_M2", "CTX_M2", "CTX")}
            # item 4: agreement of PLAN's d = 1 source with the static comparators (same target)
            Gp = G.select_degree(sc["PLAN"], V, 1)
            hid = ~V
            src_p = Gp.argmax(1)
            it4[name] = {f"agree_PLAN_with_{pol}": float((src_p == G.select_degree(sc[pol], V, 1).argmax(1))[hid].float().mean())
                         for pol in ("VIS_M2", "CTX_M2", "CTX", "PLANSHUF", "PLAN_M2")}
            zv_eq = []
            for b in range(B):
                for j in torch.nonzero(hid[b]).flatten().tolist():
                    i = int(src_p[b, j])
                    if i >= K1:
                        zv_eq.append(float(zf[b, i] == zf[b, j]))
            it4[name]["fine_pair_value_equal_rate"] = float(np.mean(zv_eq)) if zv_eq else None
            # ---- CPU evaluation passes on the saved state (items 3-5)
            E = G.usable(V).float()
            T = hid.clone()                                                          # the 11 S3 targets
            ceD, ceE = slot_ce(m, ctx, zf, V, E), slot_ce(m, ctx, zf, V, torch.zeros_like(E))
            rows["S3_DENSE"].append(agg(ceD, T)); rows["S3_EMPTY"].append(agg(ceE, T))
            rows["S3c_DENSE"].append(agg(slot_ce(m, ctx, zf, V, E * coarse_mask[None, :, None]), T))
            rows["S3f_DENSE"].append(agg(slot_ce(m, ctx, zf, V, E * fine_mask[None, :, None]), T))
            for dd in GR.DS:
                for pol, s_ in (("PLAN", sc["PLAN"]), ("VISM2", sc["VIS_M2"])):
                    for rtag, allowed in (("", None), ("c", coarse_mask), ("f", fine_mask)):
                        s2 = s_ if allowed is None else restrict(s_, allowed)
                        Gm = G.select_degree(s2, V, dd)
                        ce = slot_ce(m, ctx, zf, V, Gm)
                        rows[f"S3{rtag}_{pol}_d{dd}"].append(agg(ce, T))
                        if rtag == "" and pol == "PLAN" and dd == 1:
                            gain = (ceE - ceD)
                            rec = ((ceE - ce) / gain.clamp_min(1e-6))[T & (gain > 0.05)]
                            fs = (Gp.argmax(1) >= K1)[T & (gain > 0.05)]
                            per_target["recovery"].append(rec.numpy()); per_target["recovery_fine_src"].append(rec[fs].numpy())
                            per_target["recovery_coarse_src"].append(rec[~fs].numpy())
                    rows[f"ONE_{pol}_d{dd}"].append(agg(slot_ce(m, ctx, zf, V, one_source(s_, V, dd)), T))
            Gperm, frac_changed = permute_targets(Gp, V)
            rows["PERM_PLAN_d1"].append(agg(slot_ce(m, ctx, zf, V, Gperm), T))
            it3[name]["perm_fraction_of_targets_whose_source_changed"] = frac_changed
            # item 5: the S2 state (z1 visible only) scored on the SAME 11 targets
            V2 = torch.zeros_like(V); V2[:, :K1] = True
            z2s = torch.where(V2 | T, zf, torch.zeros_like(zf))           # the 5 S3-visible fine values are hidden at S2
            E2 = G.usable(V2).float()
            rows["S2_DENSE"].append(agg(slot_ce(m, ctx, z2s, V2, E2), T))
            rows["S2_EMPTY"].append(agg(slot_ce(m, ctx, z2s, V2, torch.zeros_like(E2)), T))
            for dd in GR.DS:
                rows[f"S2_PLAN_d{dd}"].append(agg(slot_ce(m, ctx, z2s, V2, G.select_degree(U2, V2, dd)), T))
                rows[f"S2_VISM2_d{dd}"].append(agg(slot_ce(m, ctx, z2s, V2, G.select_degree(VIS2_M2.expand(B, S, S), V2, dd)), T))
            print(seed, name, "done", flush=True)
        # selection stability of PLAN (completion states): the same target across the 4 partial plans of a context
        srcs = torch.stack([G.select_degree(me3["U"][p], p3["V"][p], 1).argmax(1) for p in range(P3)])     # (P, B, S)
        hid = ~p3["V"][0]
        modal = []
        for b in range(srcs.shape[1]):
            for j in torch.nonzero(hid[b]).flatten().tolist():
                s_ = srcs[:, b, j]
                modal.append(float(s_.unique(return_counts=True)[1].max()) / P3)
        it4["plan_source_stability_across_plans_of_a_context"] = dict(mean_modal_share=float(np.mean(modal)), chance_if_random=None)
        rec = {k: np.concatenate(v) for k, v in per_target.items()}
        it4["per_target_recovery_of_dense_gain_PLAN_d1"] = {k: dict(median=float(np.median(v)), frac_ge_0_9=float((v >= 0.9).mean()), n=int(len(v)))
                                                             for k, v in rec.items() if len(v)}
        X = {k: np.concatenate(v) for k, v in rows.items()}                     # (3 * 128,) states: posterior + 2 completions
        mean = {k: float(v.mean()) for k, v in X.items()}
        it5 = dict(mean_rmce_on_the_11_S3_targets=mean, contrasts={
            "S2_VISM2_minus_S2_PLAN_d1": boot(X["S2_VISM2_d1"] - X["S2_PLAN_d1"]),
            "S3c_VISM2_minus_S3c_PLAN_d1": boot(X["S3c_VISM2_d1"] - X["S3c_PLAN_d1"]),
            "S3f_VISM2_minus_S3f_PLAN_d1": boot(X["S3f_VISM2_d1"] - X["S3f_PLAN_d1"]),
            "S3_VISM2_minus_S3_PLAN_d1": boot(X["S3_VISM2_d1"] - X["S3_PLAN_d1"]),
            "S3_VISM2_minus_S3_PLAN_d2": boot(X["S3_VISM2_d2"] - X["S3_PLAN_d2"]),
            "S3c_PLAN_minus_S3_PLAN_d1": boot(X["S3c_PLAN_d1"] - X["S3_PLAN_d1"]),
            "S3f_PLAN_minus_S3_PLAN_d1": boot(X["S3f_PLAN_d1"] - X["S3_PLAN_d1"]),
            "S2_PLAN_minus_S3c_PLAN_d1": boot(X["S2_PLAN_d1"] - X["S3c_PLAN_d1"]),
            "S2_DENSE_minus_S3_DENSE": boot(X["S2_DENSE"] - X["S3_DENSE"]),
            "S3c_DENSE_minus_S3_DENSE": boot(X["S3c_DENSE"] - X["S3_DENSE"]),
            "S3f_DENSE_minus_S3_DENSE": boot(X["S3f_DENSE"] - X["S3_DENSE"]),
            "ONE_PLAN_minus_PLAN_d1": boot(X["ONE_PLAN_d1"] - X["S3_PLAN_d1"]),
            "ONE_PLAN_minus_PLAN_d2": boot(X["ONE_PLAN_d2"] - X["S3_PLAN_d2"]),
            "ONE_VISM2_minus_PLAN_d1": boot(X["ONE_VISM2_d1"] - X["S3_PLAN_d1"]),
            "PERM_PLAN_minus_PLAN_d1": boot(X["PERM_PLAN_d1"] - X["S3_PLAN_d1"]),
            "ONE_PLAN_minus_VISM2_d1": boot(X["ONE_PLAN_d1"] - X["S3_VISM2_d1"])})
        R.update(item2_selected_edge_composition=it2, item3_source_diversity=it3, item4_redundancy=it4, item5_decomposition=it5)
        res[seed] = R
    out = dict(note="POST-HOC EXPLORATORY audit; no rule, threshold or verdict changes; CPU only; saved GD states only",
               units="nats per state on the 24/|T| scale; Delta X - Y > 0 means Y better", seeds=res)
    json.dump(out, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1, default=float)
    print("written", OUT)


if __name__ == "__main__":
    main()
