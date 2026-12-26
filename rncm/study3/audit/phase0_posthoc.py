"""Study 3 Phase 0, post hoc audit of saved Study 2 outputs (CPU only; reads runs/s2, writes results/s3/phase0).
No checkpoint is loaded, no sample is generated, no pool other than the approved dev2 / det2 index arrays is read.
Every number here is POST HOC and descriptive; no preregistered Study 2 verdict is changed.

Part 1  D1 masked condition, decomposed by pass (Study 1 A and B ran the full D1 plan, so masked items exist at k = 0, 1, 2
        with cases C2 (only G3 regenerated) and C3 (all dependents regenerated)). From phase0_masks.py:
          k2 masked C3 : G3 drawn under the all-hidden mask (in distribution, 7.46% of training draws)
          k1 masked C2 : G3 drawn under H/H/v/H (never trained), G2 = draft (coordinated)
          k1 masked C3 : G2 drawn under the all-hidden mask (in distribution) THEN G3 under H/H/v/H (never trained)
          k0 masked C2 : G3 under H/v/v/H (never trained); k0 masked C3: G1 all-hidden, G2 H/v/H/H, G3 H/v/v/H (never)
        Paired (per-context) bootstrap differences against the draft (D1 'gen').
Part 2  CI_fine: bounds under the uncovered probability mass, G0 / G1 split, class membership by candidate rank.
usage: CUDA_VISIBLE_DEVICES=-1 venv python rncm/study3/audit/phase0_posthoc.py
"""
import json, os, pickle, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RNCM = os.path.dirname(os.path.dirname(HERE))
RUNS2 = os.path.join(RNCM, "runs", "s2")
OUT = os.path.join(RNCM, "results", "s3", "phase0")
PARTS = os.path.join(OUT, "parts")
os.makedirs(PARTS, exist_ok=True)
NB = 10_000


def part(key, fn):
    p = os.path.join(PARTS, key + ".pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    r = fn()
    pickle.dump(r, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print("part", key, flush=True)
    return r


def boot(n, seed=12345):
    return np.random.default_rng(seed + n).integers(0, n, size=(NB, n))


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    I = boot(len(a))
    s = a[I].mean(1) - b[I].mean(1)
    return dict(est=float(a.mean() - b.mean()), ci95=[float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))], n=int(ok.sum()))


def mean_ci(per):
    per = np.asarray(per, float)
    per = per[~np.isnan(per)]
    if not len(per):
        return dict(est=None, n=0)
    I = boot(len(per))
    b = per[I].mean(1)
    return dict(est=float(per.mean()), ci95=[float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))], n=int(len(per)))


# ------------------------------------------------------------------------------------------------------------ part 1
ITEMS = [("draft (gen)", "draft"), ("k2 masked C3", "k2_masked_C3"), ("k1 masked C2", "k1_masked_C2"),
         ("k1 masked C3", "k1_masked_C3"), ("k0 masked C2", "k0_masked_C2"), ("k0 masked C3", "k0_masked_C3"),
         ("k1 oracle C2 (reference, in-distribution G3 pass)", "k1_oracle_C2")]
PASSES = {"k2_masked_C3": "G3: all-hidden mask (in distribution, 7.46%)",
          "k1_masked_C2": "G3: H/H/v/H (never trained); G2 = draft",
          "k1_masked_C3": "G2: all-hidden (in distribution); G3: H/H/v/H (never trained)",
          "k0_masked_C2": "G3: H/v/v/H (never trained); G1, G2 = draft",
          "k0_masked_C3": "G1: all-hidden (in dist.); G2: H/v/H/H, G3: H/v/v/H (never trained)",
          "k1_oracle_C2": "G3: v/v/v/H (in distribution, 0.91%), true G0-G2"}
KEYS = dict(det2=("val_det_px", "jerk", "sharp", "motion", "psnr_draft"),
            dev2=("val_ill", "val_idn", "truth_dist", "alt_dist", "traj_change_vs_draft", "sharp", "motion", "psnr_draft"))


def d1_decomp():
    out = {}
    for arm in ("A", "B"):
        d = os.path.join(RUNS2, "d1", arm)
        res = {}
        for pool in ("det2", "dev2"):
            base = dict(np.load(os.path.join(d, f"{pool}_draft.npz")))
            rows = {}
            for label, it in ITEMS:
                f = os.path.join(d, f"{pool}_{it}.npz") if it != "draft" else os.path.join(d, f"{pool}_draft.npz")
                if not os.path.exists(f):
                    continue
                z = dict(np.load(f))
                row = dict(passes=PASSES.get(it, "forward draft"))
                for k in KEYS[pool]:
                    if k not in z:
                        continue
                    row[k] = float(np.nanmean(z[k]))
                    if it != "draft" and k in base and k not in ("traj_change_vs_draft", "psnr_draft"):
                        row[k + "_minus_draft"] = paired(z[k], base[k])
                rows[label] = row
            res[pool] = rows
        out[arm] = res
    return out


# ------------------------------------------------------------------------------------------------------------ part 2
def ci_bounds(arm):
    d = os.path.join(RUNS2, "h9", arm)
    r = torch.load(os.path.join(d, "ci_gen.pt"), weights_only=False, mmap=True)
    sc = dict(np.load(os.path.join(d, "ci_scored.npz")))
    trip = r["trip"].numpy()
    pos_eq = r["pos_eq"].numpy()
    idn_ok = np.zeros(len(trip), bool)
    eq_idx = r["frames_idx"].numpy()
    ic, ir = sc["idn_cand"], sc["idn_ref"][sc["cand_ctx"]]
    idn_ok[eq_idx] = (np.isnan(ic) & np.isnan(ir)) | (ic == ir)
    incls = pos_eq & idn_ok                                  # identical to s2_analyze.ci_fine
    lp = {k: v.numpy().astype(np.float64) for k, v in r["lp"].items()}
    oracle, draft = r["oracle"].numpy(), r["draft"].numpy()
    nC, nP = oracle.shape
    cls = [[[] for _ in range(nP)] for _ in range(nC)]
    cand = [[[] for _ in range(nP)] for _ in range(nC)]
    for (c, i, v), ok in zip(trip, incls):
        cand[c][i].append(v)
        if ok:
            cls[c][i].append(v)
    rows = []
    rank_tab = {}
    for c in range(nC):
        for i in range(nP):
            K = np.array(cls[c][i], int); cv = np.array(cand[c][i], int)
            row = dict(c=c, i=i, group=0 if i < 4 else 1, draft_in_class=bool(draft[c, i] in cls[c][i]),
                       cls_frac=len(K) / len(cv))
            for case in ("a", "b"):
                f, h = lp[f"{case}_full"][c, i], lp[f"{case}_hid"][c, i]
                pf, ph = np.exp(f), np.exp(h)
                lbf, lbh = pf[K].sum(), ph[K].sum()
                uf, uh = max(0.0, 1 - pf[cv].sum()), max(0.0, 1 - ph[cv].sum())
                rho = len(K) / len(cv)
                row[f"exact_{case}"] = float(f[oracle[c, i]] - h[oracle[c, i]])
                row[f"class_lb_{case}"] = float(np.log(lbf) - np.log(lbh)) if lbf > 0 and lbh > 0 else np.nan
                row[f"class_lo_{case}"] = float(np.log(lbf) - np.log(lbh + uh)) if lbf > 0 else np.nan
                row[f"class_hi_{case}"] = float(np.log(lbf + uf) - np.log(lbh)) if lbh > 0 else np.nan
                row[f"class_extrap_{case}"] = float(np.log(lbf + rho * uf) - np.log(lbh + rho * uh)) if lbf + lbh > 0 else np.nan
                row[f"uncovered_{case}_full"], row[f"uncovered_{case}_hid"] = float(uf), float(uh)
                # entropy of the conditionals (nats): how spread the coarse-token distribution is
                row[f"H_{case}_full"] = float(-(pf * f).sum()); row[f"H_{case}_hid"] = float(-(ph * h).sum())
            # class membership by rank of the candidate under the case-(a) fine-hidden conditional
            order = np.argsort(-lp["a_hid"][c, i]); rank = np.empty_like(order); rank[order] = np.arange(len(order))
            for v in cv:
                rk = int(rank[v]) + 1
                b = "1" if rk == 1 else "2-4" if rk <= 4 else "5-16" if rk <= 16 else "17-64" if rk <= 64 else ">64"
                t = rank_tab.setdefault(b, [0, 0]); t[0] += int(v in cls[c][i]); t[1] += 1
            rows.append(row)

    def agg(key, sel=lambda r_: True):
        per = []
        for c in range(nC):
            v = [r_[key] for r_ in rows if r_["c"] == c and sel(r_) and not np.isnan(r_[key])]
            per.append(np.mean(v) if v else np.nan)
        return mean_ci(per)

    res = {}
    for case in ("a", "b"):
        for k in ("exact", "class_lb", "class_lo", "class_hi", "class_extrap"):
            res[f"{k}_{case}"] = agg(f"{k}_{case}")
            for g in (0, 1):
                res[f"{k}_{case}_G{g}"] = agg(f"{k}_{case}", lambda r_, g=g: r_["group"] == g)
    out_c = lambda r_: not r_["draft_in_class"]
    for k in ("exact", "class_lb", "class_lo", "class_hi", "class_extrap"):
        res[f"{k}_c"] = agg(f"{k}_b", out_c)
    res["uncovered_mass_mean"] = {k: float(np.mean([r_[k] for r_ in rows])) for k in rows[0] if k.startswith("uncovered")}
    res["entropy_nats_mean"] = {k: float(np.mean([r_[k] for r_ in rows])) for k in rows[0] if k.startswith("H_")}
    res["class_fraction_of_candidates"] = float(np.mean([r_["cls_frac"] for r_ in rows]))
    res["class_membership_by_rank_under_a_hid"] = {b: dict(in_class=t[0], n=t[1], rate=t[0] / t[1]) for b, t in rank_tab.items()}
    res["n_positions_outside_class_c"] = int(sum(out_c(r_) for r_ in rows))
    return res


def main():
    out = dict(note="POST HOC (Study 3 Phase 0). Saved Study 2 outputs only; no preregistered verdict changed.")
    out["d1_masked_decomposition"] = part("d1_decomp", d1_decomp)
    out["ci_fine_bounds"] = {arm: part(f"ci_bounds_{arm}", lambda arm=arm: ci_bounds(arm)) for arm in ("B", "A")}
    json.dump(out, open(os.path.join(OUT, "posthoc_phase0.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("written results/s3/phase0/posthoc_phase0.json", flush=True)


if __name__ == "__main__":
    main()
