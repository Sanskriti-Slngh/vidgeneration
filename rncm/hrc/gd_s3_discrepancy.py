"""POST-HOC, EXPLORATORY: why PLAN beats VIS-M2 at S3 although both copy exact codes about equally often
(user items 1-5, 2027-01-01). CPU only; the saved GD S3 states (no new contexts, plans or completions); no verdict changes.

Per state and hidden target j (d = 1), the per-target CE (nats) under each selector:
  PLAN, VIS-M2       the GD policies (U at the state; the ranking-set mean of M2)
  PRED-COPY          read the visible fine slot i maximizing p_Du(z_j = z_i | s) (one DENSE-usable pass; no target value)
  VALUE-GROUP        every target reads the lowest-index member of the largest visible same-code group
  MATCH-PLAN / MATCH-VIS
                     PLAN's (VIS-M2's) fine source replaced by a DIFFERENT visible fine slot holding the SAME code (keyed
                     choice); targets without such an alternative keep their source and are flagged
  DENSE, EMPTY       all / no usable edges
Cases: copy(policy, j) = the source is fine and holds z_j's code. Bootstrap: contexts resampled, the states of a context
kept together (completions: 2 states per context). Posterior and generated (completion) states reported separately.
Units: mean nats PER TARGET (the state score / 24).
  python gd_s3_discrepancy.py -> runs/hrc/gd/s<seed>/disc_pertarget.pt, results/hrc/gd/gd_s3_discrepancy.json"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import hrc_model as HM, hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE  # noqa: E402
import cd_common as CC, gd_common as G, gd_run as GR  # noqa: E402
import gd_s3_audit as A  # noqa: E402

S, K1 = SD.S, HM.K1
OUT = os.path.join(H.RES, "gd", "gd_s3_discrepancy.json")
NBOOT = 2000


def src_of(Gm):
    return Gm.argmax(1)                                              # (B, S) source of each target (d = 1)


def graph_from_src(src, V):
    B = len(src)
    Gm = torch.zeros(B, S, S)
    hid = ~V
    b, j = torch.nonzero(hid, as_tuple=True)
    Gm[b, src[b, j], j] = 1.0
    return Gm * G.usable(V).float()


@torch.no_grad()
def pred_copy_src(m, ctx, z, V):
    lp = CC.plan_lp(m, ctx, z * V, ~V, G.graph_with(V, G.usable(V).float()))          # p_Du(z_j | s)
    B = len(z)
    src = torch.zeros(B, S, dtype=torch.long)
    for b in range(B):
        vf = [i for i in range(K1, S) if V[b, i]]
        for j in range(S):
            if V[b, j]:
                continue
            sc = torch.stack([lp[b, j, z[b, i]] for i in vf])
            src[b, j] = vf[int(sc.argmax())]                           # ties -> first (lowest index)
    return src


def value_group_src(z, V):
    B = len(z)
    src = torch.zeros(B, S, dtype=torch.long)
    for b in range(B):
        vf = [i for i in range(K1, S) if V[b, i]]
        codes = [int(z[b, i]) for i in vf]
        best = max(set(codes), key=lambda c: (codes.count(c), -min(i for i, cc in zip(vf, codes) if cc == c)))
        src[b, :] = min(i for i, cc in zip(vf, codes) if cc == best)
    return src


def matched_src(src, z, V, seed):
    g = torch.Generator().manual_seed(seed)
    out, swapped = src.clone(), torch.zeros_like(src, dtype=torch.bool)
    for b in range(len(z)):
        for j in torch.nonzero(~V[b]).flatten().tolist():
            i = int(src[b, j])
            if i < K1:
                continue
            alt = [k for k in range(K1, S) if V[b, k] and k != i and z[b, k] == z[b, i]]
            if alt:
                out[b, j] = alt[int(torch.randint(len(alt), (1,), generator=g))]; swapped[b, j] = True
    return out, swapped


def cluster_boot(num, den, ctx_ids, seed=0):
    """num, den: per (state, target) arrays flattened with their context id; statistic sum(num)/sum(den), contexts
    resampled with all their states and targets."""
    u, inv = np.unique(ctx_ids, return_inverse=True)
    N = np.bincount(inv, weights=num, minlength=len(u)); D = np.bincount(inv, weights=den, minlength=len(u))
    est = N.sum() / max(D.sum(), 1e-12)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(NBOOT):
        k = rng.integers(0, len(u), len(u))
        bs.append(N[k].sum() / max(D[k].sum(), 1e-12))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(est=float(est), ci95=[float(lo), float(hi)], n=int(D.sum()))


def main():
    res = {}
    for seed in (40, 41):
        d = os.path.join(GR.RUNS, "gd", f"s{seed}")
        inp = torch.load(os.path.join(GR.RUNS, "gd", "inputs.pt"))
        m = SE.load_sd(os.path.join(DD.ROOT, f"gen_DENSE_s{seed}", "gen.pt"), "cpu")
        n3 = GR.FULL["n_s3"]
        ctx = inp["ctx_e"][:n3]
        p3, me3, mr3, mp3 = (A.ld(d, k) for k in ("plans_S3_eval", "maps_S3_eval", "maps_S3_rank", "maps_S3_post"))
        zs = A.ld(d, "zstar")["z"][:n3]
        VIS_M2 = G.fill_undefined(torch.nanmean(mr3["M2"].flatten(0, 1), 0))[0]
        states = [("posterior", zs, p3["V"][0], mp3["U"])]
        for p in range(GR.FULL["comp3_p"]):
            states.append((f"generated_p{p}", A.ld(d, f"comp_S3_p{p}_r0")["z"], p3["V"][p], me3["U"][p]))
        store = {}
        for name, z, V, U in states:
            B = len(z)
            srcs = dict(PLAN=src_of(G.select_degree(U, V, 1)), VIS_M2=src_of(G.select_degree(VIS_M2.expand(B, S, S), V, 1)))
            srcs["PRED_COPY"] = pred_copy_src(m, ctx, z, V)
            srcs["VALUE_GROUP"] = value_group_src(z, V)
            srcs["MATCH_PLAN"], sw_p = matched_src(srcs["PLAN"], z, V, 87_960)
            srcs["MATCH_VIS"], sw_v = matched_src(srcs["VIS_M2"], z, V, 87_961)
            ce = {k: A.slot_ce(m, ctx, z, V, graph_from_src(s_, V)) for k, s_ in srcs.items()}
            E = G.usable(V).float()
            ce["DENSE"], ce["EMPTY"] = A.slot_ce(m, ctx, z, V, E), A.slot_ce(m, ctx, z, V, torch.zeros_like(E))
            avail = torch.zeros(B, S, dtype=torch.bool)                       # some visible fine slot holds z_j
            for b in range(B):
                vf = [i for i in range(K1, S) if V[b, i]]
                for j in range(S):
                    avail[b, j] = any(bool(z[b, i] == z[b, j]) for i in vf)
            store[name] = dict(z=z, V=V, src=srcs, ce=ce, swapped_plan=sw_p, swapped_vis=sw_v, avail=avail)
            print(seed, name, "done", flush=True)
        torch.save(store, os.path.join(d, "disc_pertarget.pt"))
        # ---- analysis
        R = {}
        for group, names in (("posterior", ["posterior"]), ("generated", [n for n in store if n.startswith("generated")])):
            cols = {k: [] for k in ("cid", "hid", "avail", "sw_p", "sw_v", "dist_plan", "dist_vis", "src_plan", "src_vis")}
            cop, fine, ce = {}, {}, {}
            for n in names:
                s_ = store[n]; z, V = s_["z"], s_["V"]
                hid = ~V
                cols["cid"].append(np.repeat(np.arange(len(z))[:, None], S, 1))
                cols["hid"].append(hid.numpy()); cols["avail"].append(s_["avail"].numpy())
                cols["sw_p"].append(s_["swapped_plan"].numpy()); cols["sw_v"].append(s_["swapped_vis"].numpy())
                jj = np.arange(S)[None].repeat(len(z), 0)
                cols["dist_plan"].append(np.abs(s_["src"]["PLAN"].numpy() - jj)); cols["dist_vis"].append(np.abs(s_["src"]["VIS_M2"].numpy() - jj))
                cols["src_plan"].append(s_["src"]["PLAN"].numpy()); cols["src_vis"].append(s_["src"]["VIS_M2"].numpy())
                for k, sr in s_["src"].items():
                    zz = z.gather(1, sr)
                    cop.setdefault(k, []).append(((sr >= K1) & (zz == z)).numpy())
                    fine.setdefault(k, []).append((sr >= K1).numpy())
                for k, v in s_["ce"].items():
                    ce.setdefault(k, []).append(v.numpy())
            C_ = {k: np.concatenate(v) for k, v in cols.items()}
            cop = {k: np.concatenate(v) for k, v in cop.items()}; fine = {k: np.concatenate(v) for k, v in fine.items()}
            ce = {k: np.concatenate(v).astype(np.float64) for k, v in ce.items()}
            h = C_["hid"]; cid = C_["cid"]
            flat = lambda x: x[h]
            ids = flat(cid)
            one = np.ones(int(h.sum()))
            q = dict(n_targets=int(h.sum()))
            # item 1: verify the copy rates and split the PLAN vs VIS-M2 gain
            q["copy_rate"] = {k: float(flat(v).mean()) for k, v in cop.items()}
            q["fine_source_rate"] = {k: float(flat(v).mean()) for k, v in fine.items()}
            q["copy_rate_given_fine"] = {k: float(flat(cop[k])[flat(fine[k])].mean()) for k in cop}
            dv = flat(ce["VIS_M2"] - ce["PLAN"])                                   # > 0: PLAN better
            q["VIS_M2_minus_PLAN_per_target"] = cluster_boot(dv, one, ids)
            cp, cv, fp = flat(cop["PLAN"]), flat(cop["VIS_M2"]), flat(fine["PLAN"])
            same = flat(C_["src_plan"]) == flat(C_["src_vis"])
            cases = {"both_copy_same_source": cp & cv & same,
                     "both_copy_diff_source": cp & cv & ~same,
                     "neither_copy_plan_fine": ~cp & ~cv & fp, "only_PLAN_copies": cp & ~cv,
                     "only_VIS_copies_plan_fine": ~cp & cv & fp, "PLAN_coarse_source": ~fp}
            tot = dv.sum()
            q["cases"] = {k: dict(share_of_targets=float(msk.mean()), mean_gain=cluster_boot(dv * msk, msk.astype(float), ids),
                                  share_of_total_gain=float(dv[msk].sum() / tot) if tot != 0 else None,
                                  sub_vis_copies=float(cv[msk].mean()) if msk.any() else None)
                          for k, msk in cases.items()}
            # PLAN coarse: does VIS-M2 copy there?
            # item 2: no visible fine slot holds the target code
            na = ~flat(C_["avail"])
            q["no_copy_available"] = dict(share=float(na.mean()), VIS_M2_minus_PLAN=cluster_boot(dv * na, na.astype(float), ids),
                                          PRED_COPY_minus_PLAN=cluster_boot(flat(ce["PRED_COPY"] - ce["PLAN"]) * na, na.astype(float), ids),
                                          EMPTY_minus_PLAN=cluster_boot(flat(ce["EMPTY"] - ce["PLAN"]) * na, na.astype(float), ids),
                                          DENSE_minus_PLAN=cluster_boot(flat(ce["DENSE"] - ce["PLAN"]) * na, na.astype(float), ids))
            # item 3: controls (all targets)
            q["controls_minus_PLAN"] = {k: cluster_boot(flat(ce[k] - ce["PLAN"]), one, ids)
                                        for k in ("VIS_M2", "PRED_COPY", "VALUE_GROUP", "MATCH_PLAN", "MATCH_VIS", "DENSE", "EMPTY")}
            q["mean_ce_per_target"] = {k: float(flat(v).mean()) for k, v in ce.items()}
            # item 4: position beyond code identity (matched-code swaps, evaluated on the swapped targets only)
            sp, sv = flat(C_["sw_p"]), flat(C_["sw_v"])
            q["matched_code_swap"] = dict(
                PLAN_share_swapped=float(sp.mean()), MATCH_PLAN_minus_PLAN_on_swapped=cluster_boot(flat(ce["MATCH_PLAN"] - ce["PLAN"]) * sp, sp.astype(float), ids),
                VIS_share_swapped=float(sv.mean()), MATCH_VIS_minus_VIS_on_swapped=cluster_boot(flat(ce["MATCH_VIS"] - ce["VIS_M2"]) * sv, sv.astype(float), ids),
                PLAN_copy_targets_swapped_minus_PLAN=cluster_boot(flat(ce["MATCH_PLAN"] - ce["PLAN"]) * (sp & cp), (sp & cp).astype(float), ids))
            q["source_target_distance"] = dict(PLAN_mean=float(flat(C_["dist_plan"])[fp].mean()), VIS_M2_mean=float(flat(C_["dist_vis"]).mean()),
                                               PLAN_copy_mean=float(flat(C_["dist_plan"])[cp].mean()), VIS_copy_mean=float(flat(C_["dist_vis"])[cv].mean()))
            R[group] = q
        res[seed] = R
    json.dump(dict(note="POST-HOC EXPLORATORY; CPU; saved GD S3 states; units: mean nats PER TARGET; bootstrap over "
                        "contexts with a context's states kept together; no verdict changes", seeds=res),
              open(OUT, "w", encoding="utf-8", newline="\n"), indent=1, default=float)
    print("written", OUT)


if __name__ == "__main__":
    main()
