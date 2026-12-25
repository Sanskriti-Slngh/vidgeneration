"""Study 1 report: per-arm summaries, the preregistered comparisons (prereg/S1.md) with paired context bootstraps and
outcome classes, secondary readouts, training curves and visual comparisons. CPU only.
Writes results/s1/summary.json, results/s1/REPORT_tables.md and figures in results/s1/. usage: python rncm/s1_report.py
"""
import json, os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import evalmetrics as E  # noqa: E402

RES = os.path.join(HERE, "results", "s1")
EV = os.path.join(HERE, "runs", "s1", "eval")
ARMS = "ABCD"
SETTINGS = ("fwd1", "fwd2", "fwd4", "f2c16", "blind16", "rand16", "fwd2_f2c8", "f2cb1_16")
# primary metrics: (key in npz, lower is better?, MES, relative?)
PRIMARY = dict(ILL=("val_ill", True, 0.10, True), IDN=("val_idn", True, 0.10, True),
               COVc=("cov_cov", False, 0.03, False), DET=("val_det_px", True, 0.10, True))


# Disk cache for the expensive CPU steps (paired bootstraps, Frechet distances): this VM's native crashes strike at
# random during long numpy work (REVIEW_RESPONSE.md), so a supervised restart resumes instead of starting over.
import hashlib, pickle  # noqa: E402
CACHE = os.path.join(HERE, "runs", "s1", "report_cache")


def cached(fn):
    def wrap(*args, **kw):
        h = hashlib.sha1(fn.__name__.encode())
        for x in list(args) + sorted(kw.items()):
            if isinstance(x, tuple):
                h.update(repr(x[0]).encode()); x = x[1]
            if isinstance(x, np.ndarray):
                h.update(np.ascontiguousarray(x).tobytes())
            elif isinstance(x, dict):
                for k in sorted(x):
                    h.update(k.encode()); v = x[k]
                    h.update(np.ascontiguousarray(v).tobytes() if isinstance(v, np.ndarray) else repr(v).encode())
            else:
                h.update(repr(x).encode())
        os.makedirs(CACHE, exist_ok=True)
        p = os.path.join(CACHE, h.hexdigest() + ".pkl")
        if os.path.exists(p):
            with open(p, "rb") as fh:
                return pickle.load(fh)
        r = fn(*args, **kw)
        with open(p + ".tmp", "wb") as fh:
            pickle.dump(r, fh)
        os.replace(p + ".tmp", p)
        return r
    wrap.__name__ = fn.__name__
    return wrap


def load(arm, ckpt="gen", item="fwd2"):
    p = os.path.join(EV, f"{arm}_{ckpt}", f"{item}.npz")
    return dict(np.load(p)) if os.path.exists(p) else None


def summary(z):
    s = {}
    for k in ("val_ill", "val_idn", "val_idn_swap", "val_idn_lost", "val_det_px", "cov_cov", "cov_prec"):
        if k in z:
            s[k] = float(np.nanmean(z[k]))
    if "cov_cov" in z:
        s["cov_over_ceiling"] = float(np.nanmean(z["cov_cov"]) / np.nanmean(z["cov_cov_ceiling_ctx"]))
        s["spread_ratio"] = float(np.nanmean(z["cov_spread_model"]) / np.nanmean(z["cov_spread_sim"]))
    s["undeterminable_share"] = float(np.mean(np.isnan(z["val_idn"])))
    return s


@cached
def cached_boot(a, b):
    return E.paired_boot(a, b)


@cached
def compare(za, zb, name):
    """a vs b on one primary metric: difference a - b with paired bootstrap; 'better' oriented so that positive = a better.
    COV / ceiling: difference of COV divided by the mean ceiling (a ratio of means, as in the summary)."""
    key, lower, mes, rel = PRIMARY[name]
    a, b = za[key], zb[key]
    if name == "COVc":
        r = E.paired_boot(a, b, ratio_den=za["cov_cov_ceiling_ctx"])
    else:
        r = E.paired_boot(a, b)
    sign = -1 if lower else 1
    base = float(np.nanmean(b))
    scale = base if rel else 1.0
    est = sign * r["est"] / scale
    ci95 = sorted([sign * v / scale for v in r["ci95"]])
    ci90 = sorted([sign * v / scale for v in r["ci90"]])
    eq = mes / 2
    if ci95[0] > 0 and est >= mes:
        cls = "supported (promotion criterion met on this metric)"
    elif ci90[0] > -eq and ci90[1] < eq:
        cls = "practically equivalent"
    elif ci95[1] < 0:
        cls = "harmful"
    elif ci95[0] > 0:
        cls = "inconclusive (small effect: CI excludes 0, below MES)"
    else:
        cls = "inconclusive"
    harm_beyond_eq = ci95[1] < -eq
    return dict(metric=name, improvement=round(est, 4), ci95=[round(v, 4) for v in ci95], ci90=[round(v, 4) for v in ci90],
                mes=mes, relative=rel, b_value=round(base, 4), n=r["n"], cls=cls, harm_beyond_eq=bool(harm_beyond_eq))


def promote(rows):
    good = any(r["cls"].startswith("supported") for r in rows)
    harm = any(r["harm_beyond_eq"] for r in rows)
    return bool(good and not harm)


def probe_signature(c, d):
    """C's R_1 or TC_1 lower than D's with a bootstrap CI excluding 0 (per-video values, independent samples of the same
    dev contexts: paired by context)."""
    pc, pd = [json.load(open(os.path.join(RES, f"probes_{x}.json"))) for x in (c, d)]
    out = {}
    for key, idx in (("R_1", ("R", 1)), ("TC_1", ("TC", 1))):
        a = np.array(pc["real"]["per_video"][idx[0]])[:, idx[1]]
        b = np.array(pd["real"]["per_video"][idx[0]])[:, idx[1]]
        r = E.paired_boot(a, b)
        out[key] = dict(c_minus_d=round(r["est"], 3), ci95=[round(v, 3) for v in r["ci95"]], lower_with_ci=bool(r["ci95"][1] < 0))
    out["signature"] = bool(out["R_1"]["lower_with_ci"] or out["TC_1"]["lower_with_ci"])
    return out


# ---------------------------------------------------------------------------------------------------- figures
def strip(frames):
    T = frames.shape[0]
    row = np.full((64, T * 66, 3), 255, np.uint8)
    for t in range(T):
        f = (np.asarray(frames[t], np.float32).clip(0, 1) * 255).astype(np.uint8)
        row[:, t * 66:t * 66 + 64] = np.stack([f] * 3, -1)
    return row


def figure(rows, labels, path, left=150):
    W = left + max(r.shape[1] for r in rows)
    H = sum(r.shape[0] + 4 for r in rows)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    y = 0
    for r, lab in zip(rows, labels):
        img.paste(Image.fromarray(r), (left, y))
        d.text((4, y + 26), lab, fill=(0, 0, 0))
        y += r.shape[0] + 4
    img.save(path)


def line_plot(series, path, title, xlab, ylab, W=640, H=360):
    """series: {name: (xs, ys)}. Minimal PIL plot (no matplotlib in this venv)."""
    cols = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189)]
    img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
    xs = np.concatenate([np.asarray(v[0], float) for v in series.values()]); ys = np.concatenate([np.asarray(v[1], float) for v in series.values()])
    x0, x1, y0, y1 = xs.min(), xs.max(), np.nanmin(ys), np.nanmax(ys)
    if y1 == y0:
        y1 = y0 + 1
    L, R, T, B = 60, 20, 30, 40
    px = lambda x: L + (x - x0) / max(x1 - x0, 1e-9) * (W - L - R)
    py = lambda y: H - B - (y - y0) / (y1 - y0) * (H - T - B)
    d.rectangle([L, T, W - R, H - B], outline=(0, 0, 0))
    d.text((L, 8), title, fill=(0, 0, 0)); d.text((W // 2, H - 18), xlab, fill=(0, 0, 0)); d.text((4, T - 14), ylab, fill=(0, 0, 0))
    for v in (y0, (y0 + y1) / 2, y1):
        d.text((4, py(v) - 6), f"{v:.3g}", fill=(0, 0, 0))
    for v in (x0, (x0 + x1) / 2, x1):
        d.text((px(v) - 10, H - B + 4), f"{v:.3g}", fill=(0, 0, 0))
    for i, (name, (x, y)) in enumerate(series.items()):
        pts = [(px(a), py(b)) for a, b in zip(x, y) if np.isfinite(b)]
        if len(pts) > 1:
            d.line(pts, fill=cols[i % len(cols)], width=2)
        d.text((W - R - 140, T + 6 + 14 * i), name, fill=cols[i % len(cols)])
    img.save(path)


def _dedup(rows, key):
    """a resumed run re-executes the steps after its checkpoint: keep the last row per step."""
    d = {}
    for r in rows:
        d[key(r)] = r
    return [d[k] for k in sorted(d)]


def curves():
    tok_ser = {k: {} for k in ("bce_train", "psnr_heldout_pairs", "perplexity_L0", "perplexity_L3")
               + tuple(f"psnr_upto_L{g}" for g in range(4)) + tuple(f"usage_L{g}" for g in range(4))}
    gen_ser = {k: {} for k in ("loss", "fwd_ce_G0", "fwd_ce_G1", "fwd_ce_G2", "fwd_ce_G3", "ao_ce")}
    for arm in ARMS:
        p = os.path.join(HERE, "runs", "s1", f"tok_{arm}", "log.jsonl")
        if os.path.exists(p):
            rows = [json.loads(l) for l in open(p)]
            tr = _dedup([r for r in rows if "eval" not in r and r.get("kind") == "single"], lambda r: r["step"])
            ev = _dedup([r["eval"] for r in rows if "eval" in r], lambda e: e["step"])
            tok_ser["bce_train"][arm] = ([16 * (r["s_done"] + 2.58 * r["p_done"]) for r in tr], [r["bce"] for r in tr])
            x = [e["videos_equiv"] for e in ev]
            for g in range(4):
                tok_ser[f"psnr_upto_L{g}"][arm] = (x, [e["psnr_upto"][g] for e in ev])
                tok_ser[f"usage_L{g}"][arm] = (x, [e["usage"][g] for e in ev])
            for g in (0, 3):
                tok_ser[f"perplexity_L{g}"][arm] = (x, [e["perplexity"][g] for e in ev])
            hp = [(e["videos_equiv"], e["psnr_heldout_pair_members"]) for e in ev if "psnr_heldout_pair_members" in e]
            if hp:
                tok_ser["psnr_heldout_pairs"][arm] = tuple(map(list, zip(*hp)))
        p = os.path.join(HERE, "runs", "s1", f"gen_{arm}", "log.jsonl")
        if os.path.exists(p):
            rows = [json.loads(l) for l in open(p)]
            tr = _dedup([r for r in rows if "eval" not in r], lambda r: r["step"])
            ev = _dedup([r["eval"] for r in rows if "eval" in r], lambda e: e["step"])
            gen_ser["loss"][arm] = ([r["videos"] for r in tr], [r["loss"] for r in tr])
            for g in range(4):
                gen_ser[f"fwd_ce_G{g}"][arm] = ([e["videos"] for e in ev], [e["fwd_ce"][g] for e in ev])
            gen_ser["ao_ce"][arm] = ([e["videos"] for e in ev], [e["ao_ce_r05"] for e in ev])
    for k, s in tok_ser.items():
        if s:
            line_plot(s, os.path.join(RES, f"curve_tok_{k}.png"), f"tokenizer {k} (dev for psnr/usage)", "single-video equivalents", k)
    for k, s in gen_ser.items():
        if s:
            line_plot(s, os.path.join(RES, f"curve_gen_{k}.png"), f"generator {k} (dev for CE)", "training videos", k)


def sample_figures():
    import simcoupled as S, splits
    ev = S.EvalSet.cached("dev", splits.seed("dev"), 2048, 64, "train", 16)
    for ids in ((0, 1, 2), (3, 4, 5)):
        rows, labels = [], []
        for i in ids:
            rows.append(strip(np.concatenate([ev.frames[i, :5].numpy(), ev.frames[i, 5:].numpy()])))
            labels.append(f"dev {i}: context + truth")
            for arm in ARMS:
                p = os.path.join(EV, f"{arm}_gen", "fwd2.pt")
                if os.path.exists(p):
                    r = torch.load(p, weights_only=False)
                    rows.append(strip(np.concatenate([ev.frames[i, :5].numpy(), r["frames_u8"][i].float().numpy() / 255])))
                    labels.append(f"  {arm} fwd s=2")
        figure(rows, labels, os.path.join(RES, f"fig_samples_{ids[0]}.png"))
    # cross-arm: partial reconstructions and budget-truncated generations on the same contexts
    for i in (0, 3):
        rows, labels = [strip(ev.frames[i, 5:].numpy())], [f"dev {i} truth (f5-14)"]
        for arm in ARMS:
            for g in range(3):
                p = os.path.join(EV, f"{arm}_gen", f"recon_budget{g}.pt")
                if os.path.exists(p):
                    rows.append(strip(torch.load(p, weights_only=False)["frames_u8"][i].float().numpy() / 255)); labels.append(f"{arm} recon L0-{g}")
            p = os.path.join(EV, f"{arm}_gen", "recon_truth.pt")
            if os.path.exists(p):
                rows.append(strip(torch.load(p, weights_only=False)["frames_u8"][i].float().numpy() / 255)); labels.append(f"{arm} recon all")
        figure(rows, labels, os.path.join(RES, f"fig_partial_cross_arm_{i}.png"))
        rows, labels = [strip(ev.frames[i, 5:].numpy())], [f"dev {i} truth (f5-14)"]
        for arm in ARMS:
            for g in range(3):
                p = os.path.join(EV, f"{arm}_gen", f"gen_budget{g}.pt")
                if os.path.exists(p):
                    rows.append(strip(torch.load(p, weights_only=False)["frames_u8"][i].float().numpy() / 255)); labels.append(f"{arm} gen L0-{g}")
            p = os.path.join(EV, f"{arm}_gen", "fwd2.pt")
            if os.path.exists(p):
                rows.append(strip(torch.load(p, weights_only=False)["frames_u8"][i].float().numpy() / 255)); labels.append(f"{arm} gen all")
        figure(rows, labels, os.path.join(RES, f"fig_budget_gen_cross_arm_{i}.png"))
    # revision settings for arm C (and the others) on one context
    for arm in ARMS:
        rows, labels = [], []
        i = 7
        rows.append(strip(ev.frames[i].numpy())); labels.append(f"dev {i} truth")
        for s in ("fwd1", "fwd2", "fwd4", "f2c16", "blind16", "rand16"):
            p = os.path.join(EV, f"{arm}_gen", f"{s}.pt")
            if os.path.exists(p):
                r = torch.load(p, weights_only=False)
                rows.append(strip(np.concatenate([ev.frames[i, :5].numpy(), r["frames_u8"][i].float().numpy() / 255])))
                labels.append(f"{arm} {s}")
        if len(rows) > 1:
            figure(rows, labels, os.path.join(RES, f"fig_samplers_{arm}.png"))
    # samples during training (visual record contexts 1024..1031)
    for arm in ARMS:
        d = os.path.join(HERE, "runs", "s1", f"gen_{arm}")
        if not os.path.isdir(d):
            continue
        fs = sorted([f for f in os.listdir(d) if f.startswith("samples_")], key=lambda f: int(f[8:-4].rstrip("k")))
        rows, labels = [], []
        for f in fs:
            r = torch.load(os.path.join(d, f), weights_only=False)
            if not rows:
                rows.append(strip(np.concatenate([r["context"][0].float().numpy(), r["truth"][0].float().numpy()]))); labels.append("context + truth")
            rows.append(strip(np.concatenate([r["context"][0].float().numpy(), r["sample"][0].float().numpy()]))); labels.append(f"{arm} @ {f[8:-3]}")
        if rows:
            figure(rows, labels, os.path.join(RES, f"fig_training_samples_{arm}.png"))


def main():
    os.makedirs(RES, exist_ok=True)
    out = dict(arms={}, comparisons={}, secondary={})
    Z = {arm: {s: load(arm, "gen", s) for s in SETTINGS} for arm in ARMS}
    for arm in ARMS:
        out["arms"][arm] = {s: summary(z) for s, z in Z[arm].items() if z is not None}
        for ck in ("gen_120k", "gen_240k"):
            z = load(arm, ck, "fwd2")
            if z is not None:
                out["arms"][arm][f"{ck}_fwd2"] = summary(z)
        z = load(arm, "gen", "heldout_fwd2")
        if z is not None:
            out["arms"][arm]["heldout_fwd2"] = summary(z)
        for f in ("corrective_info.json", "edits.json"):
            p = os.path.join(EV, f"{arm}_gen", f)
            if os.path.exists(p):
                j = json.load(open(p)); j.pop("per_pair", None)
                out["arms"][arm][f[:-5]] = j
        for name in ("tokdiag", "probes"):
            p = os.path.join(RES, f"{name}_{arm}.json")
            if os.path.exists(p):
                j = json.load(open(p))
                if name == "probes":
                    j = {k: ({kk: vv for kk, vv in v.items() if kk != "per_video"} if isinstance(v, dict) else v) for k, v in j.items()}
                out["arms"][arm][name] = j
    def cmp(a, b, s="fwd2"):
        if Z[a][s] is None or Z[b][s] is None:
            return None
        rows = [compare(Z[a][s], Z[b][s], m) for m in PRIMARY]
        return dict(rows=rows, promote=promote(rows))
    for a, b in (("C", "D"), ("C", "B"), ("B", "A"), ("D", "B"), ("C", "A")):
        r = cmp(a, b)
        if r:
            out["comparisons"][f"{a}_vs_{b}"] = r
    if all(os.path.exists(os.path.join(RES, f"probes_{x}.json")) for x in "CD"):
        out["comparisons"]["C_vs_D_signature"] = probe_signature("C", "D")
        out["comparisons"]["C_vs_B_signature"] = probe_signature("C", "B")
    for k in ("C_vs_D", "C_vs_B"):
        if k in out["comparisons"] and f"{k}_signature" in out["comparisons"]:
            out["comparisons"][k]["promote_with_signature"] = out["comparisons"][k]["promote"] and out["comparisons"][f"{k}_signature"]["signature"] if k == "C_vs_D" else \
                out["comparisons"][k]["promote"] and out["comparisons"]["C_vs_D_signature"]["signature"]
    # H-R: f2c vs blind at 16 passes, per arm
    for arm in ARMS:
        if Z[arm]["f2c16"] is not None and Z[arm]["blind16"] is not None:
            rows = [compare(Z[arm]["f2c16"], Z[arm]["blind16"], m) for m in PRIMARY]
            ci = out["arms"][arm].get("corrective_info", {}).get("CI", {})
            out["comparisons"][f"H-R_{arm}_f2c_vs_blind"] = dict(rows=rows, promote=promote(rows) and bool(ci and ci["ci95"][0] > 0),
                                                                   CI=ci, f2c_vs_rand=[compare(Z[arm]["f2c16"], Z[arm]["rand16"], m) for m in PRIMARY],
                                                                   f2c_vs_fwd4=[compare(Z[arm]["f2c16"], Z[arm]["fwd4"], m) for m in PRIMARY],
                                                                   b1_vs_b2=[compare(Z[arm]["f2cb1_16"], Z[arm]["f2c16"], m) for m in PRIMARY])
    # generator vs tokenizer separation (prereg/S1.md section 7 item 5): each arm's recon_truth (its tokenizer ceiling)
    # and sim_truth (metric floor); per-context gap = generator fwd2 - recon_truth; arms' gaps compared with the same
    # paired bootstrap (secondary readout; the preregistered comparisons above are unchanged)
    C_ = {arm: {k: load(arm, "gen", k) for k in ("recon_truth", "sim_truth")} for arm in ARMS}
    for arm in ARMS:
        for k, z in C_[arm].items():
            if z is not None:
                out["arms"][arm][k] = summary(z)
    def gap(arm, key):
        g, r = Z[arm]["fwd2"], C_[arm]["recon_truth"]
        return None if g is None or r is None else g[key] - r[key]
    sep = {}
    for a, b in (("C", "D"), ("C", "B"), ("B", "A"), ("D", "B"), ("C", "A")):
        rows = {}
        for m, (key, lower, mes, rel) in PRIMARY.items():
            ga, gb = gap(a, key), gap(b, key)
            if ga is None or gb is None:
                continue
            r = cached_boot(ga, gb)
            sign = -1 if lower else 1
            rows[m] = dict(gap_a=float(np.nanmean(ga)), gap_b=float(np.nanmean(gb)), diff_a_better=sign * r["est"],
                           ci95_a_better=sorted(sign * v for v in r["ci95"]))
        if rows:
            sep[f"{a}_vs_{b}"] = rows
    out["generator_minus_tokenizer_ceiling"] = sep
    # token budget and passes (user request 2026-12-24): generation (fwd2 truncated after group g, 2(g+1) passes) vs the
    # tokenizer's reconstruction at the same budget; B vs A paired bootstrap at each budget (secondary)
    bud = {}
    for arm in ARMS:
        rows = {}
        for g in range(4):
            zg = load(arm, "gen", f"gen_budget{g}") if g < 3 else Z[arm]["fwd2"]
            zr = load(arm, "gen", f"recon_budget{g}") if g < 3 else C_[arm]["recon_truth"]
            rows[f"groups<={g} ({[4, 20, 84, 340][g]} tokens)"] = dict(gen=summary(zg) if zg is not None else None,
                                                                    recon=summary(zr) if zr is not None else None)
        bud[arm] = rows
    out["token_budget"] = bud
    bvsa = {}
    for g in range(4):
        za = load("A", "gen", f"gen_budget{g}") if g < 3 else Z["A"]["fwd2"]
        zb = load("B", "gen", f"gen_budget{g}") if g < 3 else Z["B"]["fwd2"]
        if za is not None and zb is not None:
            bvsa[f"groups<={g}"] = [compare(zb, za, m) for m in PRIMARY if PRIMARY[m][0] in za and PRIMARY[m][0] in zb]
    # B's 84 tokens vs A's 340 (the user's observation: equal reconstruction at a quarter of the tokens)
    zb2, za3 = load("B", "gen", "gen_budget2"), Z["A"]["fwd2"]
    if zb2 is not None and za3 is not None:
        bvsa["B_groups<=2_vs_A_all"] = [compare(zb2, za3, m) for m in PRIMARY]
    out["B_vs_A_by_budget"] = bvsa
    # predictability: generator validation CE per group (nats / token) and the probes' entropy terms
    pred = {}
    for arm in ARMS:
        pth = os.path.join(HERE, "runs", "s1", f"gen_{arm}", "final_eval.json")
        if os.path.exists(pth):
            fe = json.load(open(pth))
            pred[arm] = dict(fwd_ce_per_group=fe["fwd_ce"], ao_ce_r05=fe["ao_ce_r05"],
                             fwd_nats_per_video=float(sum(c * n for c, n in zip(fe["fwd_ce"], (4, 16, 64, 256)))))
    out["predictability"] = pred
    # secondary: M1 step curve, M3, M4
    for arm in ARMS:
        a = out["arms"][arm]
        sec = {}
        if all(s in a for s in ("fwd1", "fwd2", "fwd4")):
            sec["M1_steps_ILL"] = [a[s]["val_ill"] for s in ("fwd1", "fwd2", "fwd4")]
            sec["M1_steps_COVc"] = [a[s]["cov_over_ceiling"] for s in ("fwd1", "fwd2", "fwd4")]
        if "gen_120k_fwd2" in a and "fwd2" in a:
            sec["M3_ILL_120k_240k_480k"] = [a[k]["val_ill"] for k in ("gen_120k_fwd2", "gen_240k_fwd2", "fwd2")]
        if "heldout_fwd2" in a and "fwd2" in a:
            sec["M4_heldout_minus_indist_ILL"] = a["heldout_fwd2"]["val_ill"] - a["fwd2"]["val_ill"]
            sec["M4_heldout_minus_indist_IDN"] = a["heldout_fwd2"]["val_idn"] - a["fwd2"]["val_idn"]
        out["secondary"][arm] = sec
    # FVD per arm and setting (dev real features)
    import scipy.linalg  # noqa: F401  (shim)
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ncm_mac", "src"))
    from fvd import frechet as _frechet
    frechet = cached(_frechet)
    real = np.load(os.path.join(HERE, "runs", "evalsets", "dev_i3d_real2048.npy"))
    for arm in ARMS:
        for s in SETTINGS + ("recon_truth", "sim_truth") + tuple(f"{k}_budget{g}" for k in ("gen", "recon") for g in range(3)):
            p = os.path.join(EV, f"{arm}_gen", f"{s}.pt")
            if os.path.exists(p):
                r = torch.load(p, weights_only=False)
                if r.get("i3d") is not None:
                    fv = round(frechet(r["i3d"], real), 2)
                    out["arms"][arm].setdefault(s, {})["fvd"] = fv
                    for g in range(3):
                        for k in ("gen", "recon"):
                            if s == f"{k}_budget{g}" and out["token_budget"][arm][f"groups<={g} ({[4, 20, 84, 340][g]} tokens)"][k]:
                                out["token_budget"][arm][f"groups<={g} ({[4, 20, 84, 340][g]} tokens)"][k]["fvd"] = fv
                    if s in ("fwd2", "recon_truth"):
                        k = "gen" if s == "fwd2" else "recon"
                        if out["token_budget"][arm]["groups<=3 (340 tokens)"][k]:
                            out["token_budget"][arm]["groups<=3 (340 tokens)"][k]["fvd"] = fv
    json.dump(out, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
    curves()
    sample_figures()
    print(json.dumps(out["comparisons"], indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
