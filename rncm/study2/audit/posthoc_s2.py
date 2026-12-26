"""POST HOC, EXPLORATORY audit of Study 2 (requested by the reviewer on 2026-12-26, after the interim analysis).
Uses only saved measurements; no GPU, no new samples, no change to any preregistered rule or verdict.
  1. coarse information vs uncertainty: D1 COV / spread / precision / legality per prefix condition, paired bootstraps
  2. plan following table (verification of PF_gen / PF_altvalid per case)
  3. tokenizer technical gate (prereg 4.2): usage per level on the training-eval pool (256 videos) and on the saved
     dev2 encodings (2,048 videos), uniform-draw expectations, reconstruction vs parent
  4. attribution facts (parameters / FLOPs) for A_ovr and B_res
  5. completeness of crash-and-resume scoring: array lengths, NaN counts, leftover chunk files, spot re-scoring
Writes results/s2/posthoc.json. CPU only; resumable per part.
usage: CUDA_VISIBLE_DEVICES=-1 venv python rncm/study2/tools/supervise.py ... study2/audit/posthoc_s2.py"""
import json, os, pickle, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import s2common as C  # noqa: E402
import s2_analyze as A  # noqa: E402
import models as Mo  # noqa: E402

PARTS = os.path.join(C.RES2, "posthoc_parts")
D1, EV, H9 = (os.path.join(C.RUNS2, k) for k in ("d1", "eval", "h9"))
ARMS_D1 = ("A", "B", "A_ref240", "B_ref240", "B_flat", "A_att", "A_T", "A_ovr", "B_res", "B_ctxA")


def part(key, fn, final=True):
    os.makedirs(PARTS, exist_ok=True)
    p = os.path.join(PARTS, key + ".pkl")
    if final and os.path.exists(p):
        return pickle.load(open(p, "rb"))
    r = fn()
    if final:
        pickle.dump(r, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print("part", key, flush=True)
    return r


def ci(s):
    return [float(np.nanquantile(s, 0.025)), float(np.nanquantile(s, 0.975))]


def pdiff(x, y, den=None):
    """x - y (mean over contexts defined in both; / mean(den) if given) with a 95% paired context-bootstrap CI."""
    est, s, n = A.paired(x, y, den)
    return dict(est=float(est), ci95=ci(s), n=n)


def ratio_of_means(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    ok = ~(np.isnan(num) | np.isnan(den))
    I = A.boot_idx(int(ok.sum()))
    s = num[ok][I].mean(1) / den[ok][I].mean(1)
    return dict(est=float(num[ok].mean() / den[ok].mean()), ci95=ci(s), n=int(ok.sum()))


def paired_ratio_diff(nx, dx, ny, dy):
    """(mean nx / mean dx) - (mean ny / mean dy), joint context bootstrap."""
    arrs = [np.asarray(a, float) for a in (nx, dx, ny, dy)]
    ok = ~np.any([np.isnan(a) for a in arrs], 0)
    a, b, c, d = (v[ok] for v in arrs)
    I = A.boot_idx(int(ok.sum()))
    s = a[I].mean(1) / b[I].mean(1) - c[I].mean(1) / d[I].mean(1)
    return dict(est=float(a.mean() / b.mean() - c.mean() / d.mean()), ci95=ci(s), n=int(ok.sum()))


# ------------------------------------------------------------------------------------------------------------ 1
def coarse_uncertainty(arm):
    d = os.path.join(D1, arm)
    if not os.path.exists(os.path.join(d, "DONE_score")):
        return "incomplete"
    L = lambda f: A.load(os.path.join(d, f + ".npz"))
    g = L("cov_k1_gen_C3")
    out = dict(gen=dict(cov_over_ceiling=ratio_of_means(g["cov_cov"], g["cov_cov_ceiling_ctx"]),
                        spread_ratio=ratio_of_means(g["cov_spread_model"], g["cov_spread_sim"]),
                        precision=float(np.nanmean(g["cov_prec"])), ill_16=float(np.nanmean(g["cov_ill"])),
                        det_px_16=float(np.nanmean(g["cov_det_px"]))))
    for X in ("masked", "other", "random"):
        z = L(f"cov_k1_{X}_C3")
        if z is None:
            continue
        out[X] = dict(
            cov_over_ceiling=ratio_of_means(z["cov_cov"], z["cov_cov_ceiling_ctx"]),
            spread_ratio=ratio_of_means(z["cov_spread_model"], z["cov_spread_sim"]),
            d_cov_vs_gen=pdiff(z["cov_cov"], g["cov_cov"], den=g["cov_cov_ceiling_ctx"]),
            d_spread_ratio_vs_gen=paired_ratio_diff(z["cov_spread_model"], z["cov_spread_sim"], g["cov_spread_model"], g["cov_spread_sim"]),
            d_precision_vs_gen=pdiff(z["cov_prec"], g["cov_prec"]),
            d_ill_16_vs_gen=pdiff(z["cov_ill"], g["cov_ill"]),
            d_det_px_16_vs_gen=pdiff(z["cov_det_px"], g["cov_det_px"]))
    # single-sample readouts: dev2 (2,048; ILL, IDN, sharpness, motion, jerk) and det2 (512; DET) for each prefix condition
    dd, td = L("dev2_draft"), L("det2_draft")
    single = {}
    for X in ("masked", "other", "random", "oracle"):
        zd, zt = L(f"dev2_k1_{X}_C3"), L(f"det2_k1_{X}_C3")
        r = {}
        if zd is not None:
            for k in ("val_ill", "val_idn", "sharp", "motion", "jerk", "psnr_draft"):
                if k in zd and k in dd:
                    r[f"d_{k}_vs_gen"] = pdiff(zd[k], dd[k])
                elif k in zd:
                    r[k] = float(np.nanmean(zd[k]))
        if zt is not None:
            r["d_det_px_vs_gen"] = pdiff(zt["val_det_px"], td["val_det_px"])
        single[X] = r
    out["single_sample"] = single
    out["gen_single"] = {k: float(np.nanmean(dd[k])) for k in ("val_ill", "val_idn", "sharp", "motion", "jerk")}
    out["gen_det_px"] = float(np.nanmean(td["val_det_px"]))
    kl = os.path.join(d, "dev2_tokenkl.pt")
    if os.path.exists(kl):
        k = torch.load(kl)
        out["token_kl_dev2"] = {x: dict(kl_first=float(v[:, 0].nanmean()), argmax_change=float(v[:, 1].nanmean()))
                                for x, v in k.items() if x.startswith("k1_")}
    return out


# ------------------------------------------------------------------------------------------------------------ 2
def plan_following(arm):
    d = os.path.join(D1, arm)
    if not os.path.exists(os.path.join(d, "DONE_score")):
        return "incomplete"
    r = A.part(f"d1_{arm}", lambda: A.d1_arm(arm, arm not in ("A", "B")))
    t = {}
    for k, v in r["PF"].items():
        t[k] = dict(PF_gen=v["PF_gen"], PF_alt=v["PF_alt"], PF_ceil=v["PF_ceil"], PFR=v["PFR"], n=v["n"])
    # oracle-prefix truth following on det2 (generated coarse vs labelled coarse), for "can it make its own plan"
    tests = {x["name"].split(":")[1]: x for x in r["_tests"]}
    t["U_det2_px"] = dict(est=tests["U"]["est"], DET_gen=r["DET_gen"])
    t["M_det2_px"] = dict(est=tests["M"]["est"])
    return t


# ------------------------------------------------------------------------------------------------------------ 3
def expected_distinct(V, n):
    return float(V * (1 - (1 - 1 / V) ** n))


def tokenizer_gate():
    out = dict(gate_text="prereg/S2.md section 4.2: 'Gate for every tokenizer arm: reconstruction (all levels) within 1.5 dB "
                         "of its parent and usage >= 900 codes per level; failing arms are reported as technical failures "
                         "(retried once with the Study 1 E0 fixes if the failure is codebook collapse), never as evidence.'",
               pool_specified="not specified in the prereg",
               implemented="not enforced anywhere in the Study 2 code (train_tok2.py logs usage; s2_analyze.py screens() "
                           "does not read it); found by the reviewer's audit")
    parent = dict(B_flat="B", B_res="B", A_att="A", A_T="A", A_ovr="A")
    ref_gen = dict(A="A_ref240", B="B_ref240", B_flat="B_flat", B_res="B_res", A_att="A_att", A_T="A_T", A_ovr="A_ovr")
    per = {}
    for arm in ("A", "B", "B_flat", "A_att", "A_T", "A_ovr", "B_res"):
        r = {}
        fe = os.path.join(C.RNCM, "runs", "s1" if arm in ("A", "B") else "s2", f"tok_{arm}", "final_eval.json")
        if os.path.exists(fe):
            j = json.load(open(fe))
            r["train_eval"] = dict(pool="Study 1 dev pool, 256 videos" if arm in ("A", "B") else "dev2 videos 0-255",
                                   usage=j["usage"], psnr_upto=j["psnr_upto"])
        p = os.path.join(EV, ref_gen[arm], "recon_truth.pt")
        if os.path.exists(p):
            codes = torch.load(p, weights_only=False)["codes"].long()
            us = [int(torch.unique(codes[:, Mo.GROUP_OF == g]).numel()) for g in range(4)]
            n = len(codes)
            r["dev2_2048"] = dict(pool=f"dev2 videos 0-{n - 1} (saved encodings of eval/{ref_gen[arm]}/recon_truth.pt)", usage=us,
                                  draws_per_level=[n * k for k in Mo.GROUPS],
                                  uniform_expected=[round(expected_distinct(Mo.VOCAB, n * k), 1) for k in Mo.GROUPS])
            q = A.load(os.path.join(EV, ref_gen[arm], "recon_truth.npz"))
            if q is not None:
                r["dev2_recon_psnr"] = float(np.nanmean(q["psnr_truth"]))
        per[arm] = r
    for arm, par in parent.items():
        r = per[arm]
        if "dev2_recon_psnr" in r and "dev2_recon_psnr" in per[par]:
            r["recon_minus_parent_db"] = r["dev2_recon_psnr"] - per[par]["dev2_recon_psnr"]
        for pool in ("train_eval", "dev2_2048"):
            if pool in r:
                r[f"usage_ge_900_all_levels_{pool}"] = bool(min(r[pool]["usage"]) >= 900)
    out["arms"] = per
    out["uniform_expected_256_videos"] = [round(expected_distinct(Mo.VOCAB, 256 * k), 1) for k in Mo.GROUPS]
    return out


# ------------------------------------------------------------------------------------------------------------ 4
def attribution():
    fl = json.load(open(os.path.join(C.RES2, "flops_arms.json")))
    pr = json.load(open(os.path.join(C.RES2, "profile.json")))
    return dict(flops=fl, profile=pr, note="see ARMS.md sections 2-4 for every simultaneous change")


# ------------------------------------------------------------------------------------------------------------ 5
def expected_n(fname, root):
    if root == "d1":
        return 512 if fname.startswith("det2") else 2048 if fname.startswith("dev2") else 256
    if root == "eval":
        return 2048
    return 512 if fname.startswith("det2") else 2048 if fname.startswith("dev2") else 256


def completeness():
    out = {}
    for root in ("d1", "eval", "h9"):
        base = os.path.join(C.RUNS2, root)
        for arm in sorted(os.listdir(base)):
            d = os.path.join(base, arm)
            if not os.path.isdir(d) or "smoke" in arm or arm.startswith("_"):
                continue
            rec = dict(items=0, bad_length=[], nan_share={}, leftover_chunks=0, done=os.path.exists(os.path.join(d, "DONE_score")))
            ch = os.path.join(d, "chunks")
            if os.path.isdir(ch):
                rec["leftover_chunks"] = sum(1 for f in os.listdir(ch) if f.endswith(".npz"))
            for f in sorted(os.listdir(d)):
                if not f.endswith(".npz") or f in ("ci_scored.npz",):
                    continue
                z = np.load(os.path.join(d, f))
                rec["items"] += 1
                for k in z.files:
                    v = z[k]
                    n_exp = 256 if k.startswith("cov_") else expected_n(f, root)
                    if root == "eval" and k.startswith("cov_"):
                        n_exp = 256
                    if v.shape[0] != n_exp:
                        rec["bad_length"].append(f"{f}:{k}:{v.shape[0]}!={n_exp}")
                    if v.dtype.kind == "f":
                        key = k
                        sh = float(np.isnan(v).mean())
                        rec["nan_share"].setdefault(key, []).append(sh)
            rec["nan_share"] = {k: dict(min=round(min(v), 4), max=round(max(v), 4)) for k, v in rec["nan_share"].items()}
            out[f"{root}/{arm}"] = rec
    return out


def spot_rescore():
    """re-score one chunk of three already-scored items from their saved detections and compare exactly."""
    import evalmetrics as E
    checks = []
    for arm, f, pool in (("B", "det2_k1_masked_C3", "det2"), ("B_ref240", "dev2_k1_other_C3", "dev2")):
        d = os.path.join(D1, arm)
        r = torch.load(os.path.join(d, f + ".pt"), weights_only=False)
        ev = C.dev2() if pool == "dev2" else C.det2()
        idx = np.arange(256, 512)
        sc = E.score(r["det"][idx][:, None], ev, idx, frames=r["frames_u8"][idx].float() / 255)
        z = np.load(os.path.join(d, f + ".npz"))
        for k in ("ill", "idn", "det_px"):
            a, b = sc[k], z[f"val_{k}"][idx]
            checks.append(dict(item=f"d1/{arm}/{f}", key=k, contexts="256-511",
                               identical=bool(np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)]))))
    d = os.path.join(EV, "A_ovr")
    r = torch.load(os.path.join(d, "fwd2.pt"), weights_only=False)
    ev = C.dev2()
    idx = np.arange(512, 768)
    sc = E.score(r["det"][idx][:, None], ev, idx, frames=r["frames_u8"][idx].float() / 255)
    z = np.load(os.path.join(d, "fwd2.npz"))
    for k in ("ill", "idn", "det_px"):
        a, b = sc[k], z[f"val_{k}"][idx]
        checks.append(dict(item="eval/A_ovr/fwd2", key=k, contexts="512-767",
                           identical=bool(np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)]))))
    return checks


def main():
    res = {"label": "POST HOC, EXPLORATORY (reviewer request 2026-12-26); no preregistered verdict is revised"}
    res["coarse_uncertainty"] = {a: part(f"cu_{a}", lambda a=a: coarse_uncertainty(a),
                                         final=os.path.exists(os.path.join(D1, a, "DONE_score"))) for a in ARMS_D1}
    res["plan_following"] = {a: plan_following(a) for a in ARMS_D1}
    res["tokenizer_gate"] = tokenizer_gate()
    res["attribution"] = attribution()
    res["completeness"] = completeness()
    res["spot_rescore"] = part("spot_rescore", spot_rescore)
    res["mask_family_freqs"] = A.part("mask_freqs", A.mask_freqs)
    json.dump(res, open(os.path.join(C.RES2, "posthoc.json"), "w"), indent=1, default=float)
    print("written results/s2/posthoc.json", flush=True)


if __name__ == "__main__":
    main()
