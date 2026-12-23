"""Tables and figures from results/metrics.jsonl, runs/*/final_val.json and runs/tok_*/final_eval.json.

usage: python src/analyze.py
"""
import json, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
RUNS = os.path.join(ROOT, "runs")

# reference palette, categorical slots 1-3 (validated all-pairs, light mode) + text inks
C = {"NCM": "#257de0", "MaskGIT": "#f47230", "NCM-AR": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.dpi": 150})


def _key(r):
    return (r.get("run"), json.dumps(r.get("sampler", {}), sort_keys=True))


def load_metrics():
    p = os.path.join(RES, "metrics.jsonl")
    rows = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    sp = os.path.join(RES, "speed.jsonl")
    speed = {_key(json.loads(l)): json.loads(l) for l in open(sp)} if os.path.exists(sp) else {}
    for r in rows:  # clean timings (src/speed.py) replace the timings taken during evaluation
        r["ms_per_video"] = None if r.get("ref") else r.get("ms_per_video")
        if _key(r) in speed:
            r["ms_per_video"] = speed[_key(r)]["gen_ms_per_video"]
        elif r.get("split") == "test" and not r.get("ref"):
            r["ms_per_video"] = None  # no clean timing
        sp = r.get("sampler", {})
        if "max_levels" in sp:
            r["nfe"] = sp["max_levels"]
    return rows


def jload(*parts):
    p = os.path.join(*parts)
    return json.load(open(p)) if os.path.exists(p) else None


def family(name):
    for k in ("NCM-AR", "MaskGIT", "NCM"):
        if name.startswith(k):
            return k
    return None


def line(ax, xs, ys, label, color, end_label=True):
    ax.plot(xs, ys, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3,
            label=None if end_label else label)
    ax.scatter(xs, ys, s=40, color=color, edgecolor="white", linewidth=2, zorder=4)
    if end_label:
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)


def refline(ax, y, text):
    ax.axhline(y, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=2)
    ax.annotate(text, (1, y), xycoords=("axes fraction", "data"), xytext=(-4, 3), textcoords="offset points",
                ha="right", va="bottom", color=INK2, fontsize=8)


def fmt(v, nd=2):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main_table(rows):
    test = [r for r in rows if r.get("split") == "test" and r.get("oracle_levels", 0) == 0]
    lines = ["| method | sampler | NFE | ms / video | FVD (N=2048) | SSIM best@10 | PSNR best@10 | SSIM mean | PSNR mean |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(test, key=lambda r: r.get("fvd", 1e9)):
        s = ", ".join(f"{k}={v}" for k, v in r.get("sampler", {}).items()) or "-"
        lines.append(f"| {r['name']} | {s} | {fmt(r.get('nfe'))} | {fmt(r.get('ms_per_video'))} | {fmt(r.get('fvd'), 1)} | "
                     f"{fmt(r.get('ssim_best'), 3)} | {fmt(r.get('psnr_best'), 2)} | {fmt(r.get('ssim_mean'), 3)} | {fmt(r.get('psnr_mean'), 2)} |")
    return "\n".join(lines)


def slabel(r):
    sp = r.get("sampler", {})
    if sp.get("soft"):
        return f"first {sp['soft_from']} levels random, rest soft" if sp.get("soft_from") else "soft decisions"
    t = sp.get("temperature", 1.0)
    lab = "greedy" if t == 0 else f"T={t}"
    if "max_levels" in sp:
        lab += f", stop at {sp['max_levels']} levels"
    if r["name"].startswith("MaskGIT"):
        n = sp.get("steps", 8)
        lab += f", {n} step{'s' if n > 1 else ''}"
    return lab


def fig_quality_speed(rows, refs):
    """Two panels on shared axes: both models at 72k training videos, both at 160k."""
    panels = [("72k training videos each", "runs/gen_ncm", "runs/gen_maskgit_4500"),
              ("160k training videos each", "runs/gen_ncm_10k", "runs/gen_maskgit")]
    # label offsets (points) per panel and family; settings not listed here get no label (full list: README table)
    off = {(0, "NCM"): {"T=1.0": (8, 0), "T=0.4": (8, 5), "greedy": (-8, 4), "soft decisions": (9, -2), "greedy, stop at 6 levels": (4, 11), "first 3 levels random, rest soft": (0, -18)},
           (0, "MaskGIT"): {"T=1.0, 8 steps": (8, 4), "T=0.4, 8 steps": (8, -4), "greedy, 8 steps": (9, 0)},
           (1, "NCM"): {"T=1.0": (8, 0), "T=0.4": (8, 5), "greedy": (-8, 2), "first 3 levels random, rest soft": (0, -18), "greedy, stop at 6 levels": (7, -6)},
           (1, "MaskGIT"): {"T=1.0, 8 steps": (9, 5), "T=1.0, 16 steps": (0, -15), "T=1.0, 32 steps": (0, -15), "greedy, 8 steps": (8, 4),
                            "greedy, 1 step": (4, 11)}}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharex=True, sharey=True)
    for i, (title, ncm, mg) in enumerate(panels):
        ax = axes[i]
        for fam, run in (("NCM", ncm), ("MaskGIT", mg)):
            fp = [r for r in rows if r.get("split") == "test" and r.get("run") == run and r.get("oracle_levels", 0) == 0 and r.get("ms_per_video")]
            fp = [r for r in fp if fam == "NCM" or not r["sampler"].get("soft")]
            fp = [r for r in fp if r["sampler"].get("soft_from") in (None, 3) and not (i and r["sampler"] == {"soft": True})]  # 160k: show the mixed setting, not its near-twins
            if fam == "MaskGIT":  # more steps at T=1: one connected line
                seq = sorted([r for r in fp if r["sampler"]["temperature"] == 1.0], key=lambda r: r["ms_per_video"])
                ax.plot([r["ms_per_video"] for r in seq], [r["fvd"] for r in seq], color=C[fam], lw=2, zorder=3)
            ax.scatter([r["ms_per_video"] for r in fp], [r["fvd"] for r in fp], s=64, color=C[fam], edgecolor="white", linewidth=2, zorder=4, label=fam)
            for r in fp:
                lab = slabel(dict(r, name=fam))
                if lab not in off[(i, fam)]:
                    continue
                dx, dy = off[(i, fam)][lab]
                star = {"greedy, stop at 6 levels": "greedy, 6 levels", "first 3 levels random, rest soft": f"3 random levels, rest soft: {r['fvd']:.0f}", "T=1.0, 32 steps": f"32 steps: {r['fvd']:.0f}", "T=1.0, 16 steps": "16 steps"}
                ax.annotate(star.get(lab, lab) if i or lab.startswith(('first', 'greedy, stop')) else lab, (r["ms_per_video"], r["fvd"]), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK,
                            va="center", ha="right" if dx <= -8 else "left" if dx >= 4 else "center")
        for y, t, side in refs:
            ax.axhline(y, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=2)
            if i == 0:
                ax.annotate(t, (0.99, y), xycoords=("axes fraction", "data"), xytext=(0, 3 if side != "below" else -10),
                            textcoords="offset points", ha="right", va="bottom", color=INK2, fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(2.4, 150)
        ax.set_xticks([3, 10, 30, 100], ["3", "10", "30", "100"])
        ax.minorticks_off()
        ax.set_ylim(0, 330)
        ax.set_xlabel("generation time per video, ms (M5 GPU, log scale)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("FVD, 2048 test videos (lower is better)")
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_quality_speed.png"))
    plt.close(fig)


def fig_levels(tok, ncm_val, ar_val, oracle_rows, levels):
    panels = [p for p in [tok is not None, ncm_val is not None, bool(oracle_rows)] if p]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6))
    axes = [axes] if len(panels) == 1 else list(axes)
    i = 0
    xs = list(range(len(levels)))
    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    xt = [f"L{k}\n{l[0]}{'³'}" if len(set(l)) == 1 else f"L{k}\n{l[0]}·{l[1]}²" if l[1] == l[2] else f"L{k}" for k, l in enumerate(levels)]
    if tok is not None:
        ax = axes[i]; i += 1
        line(ax, xs, tok["psnr_by_levels"], "tokenizer", INK2, end_label=False)
        ax.set_xticks(xs, xt, fontsize=7)
        ax.set_ylabel("reconstruction PSNR, dB")
        ax.set_title("What each level adds\n(decode levels 0..k)", loc="left")
    if ncm_val is not None:
        ax = axes[i]; i += 1
        two = ar_val is not None
        line(ax, xs, ncm_val["val_ce"], "NCM (parallel within level)", C["NCM"], end_label=not two)
        if two:
            line(ax, xs, ar_val["val_ce"], "within-level AR (sees earlier codes too)", C["NCM-AR"], end_label=False)
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.set_xticks(xs, xt, fontsize=7)
        ax.set_ylabel("teacher-forced CE, nats / code")
        ax.set_title("How predictable each level is\n(given the true coarser levels)", loc="left")
    if oracle_rows:
        ax = axes[i]; i += 1
        series = [("NCM", 1.0, "NCM, sampled (T=1)", C["NCM"]), ("NCM", 0, "NCM, greedy", "#8fbcef"),
                  ("NCM-AR", 1.0, "within-level AR (T=1)", C["NCM-AR"])]
        for fam, temp, lab, col in series:
            o = sorted([r for r in oracle_rows if r.get("name") == fam and r.get("sampler", {}).get("temperature") == temp
                        and r.get("run", "").endswith(("gen_ncm", "gen_ncm_ar2"))], key=lambda r: r["oracle_levels"])
            if o:
                line(ax, [r["oracle_levels"] for r in o], [r["fvd"] for r in o], lab, col, end_label=False)
        tr = sorted([r for r in oracle_rows if r.get("tag") == "trunc"], key=lambda r: r["levels"])
        if tr:
            line(ax, [r["levels"] for r in tr], [r["fvd"] for r in tr], "true levels only, no fine detail", INK2, end_label=False)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        ax.set_xlabel("true levels given (rest generated)")
        ax.set_ylabel("FVD (N=1024)")
        ax.set_title("Which levels' errors hurt\n(oracle coarse levels)", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_levels.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    rows = load_metrics()
    refs = []
    for r in rows:
        if r.get("split") == "test" and r.get("ref") == "copy_last":
            refs.append((r["fvd"], f"repeat last context frame: {r['fvd']:.0f}", "left"))
        if r.get("split") == "test" and r.get("ref") == "recon" and r["tok"].endswith("tok_joint"):
            refs.append((r["fvd"], f"multiscale tokenizer reconstruction: {r['fvd']:.0f}", "right"))
    floor = jload(RES, "fvd_floor.json")
    if floor:
        refs.append((floor["fvd_real_val_vs_test"], f"real vs real: {floor['fvd_real_val_vs_test']:.0f}", "below"))
    fig_quality_speed(rows, refs)
    tok = jload(RUNS, "tok_joint", "final_eval.json")
    ncm_val = jload(RUNS, "gen_ncm", "final_val.json")
    ar_val = jload(RUNS, "gen_ncm_ar2", "final_val.json")  # two-stream (clean) diagnostic
    ar1_val = jload(RUNS, "gen_ncm_ar", "final_val.json")
    oracle = [r for r in rows if r.get("split") == "val" and (r.get("tag") in ("oracle", "trunc") or
              (r.get("oracle_levels", 0) == 0 and r.get("name") in ("NCM", "NCM-AR") and "soft" not in r.get("sampler", {})
               and "max_levels" not in r.get("sampler", {})
               and r.get("sampler", {}).get("temperature") in (0, 1.0) and "top_p" not in r.get("sampler", {})))]
    oracle = [dict(r, oracle_levels=r.get("oracle_levels", 0)) for r in oracle]
    levels = [tuple(l) for l in json.load(open(os.path.join(RUNS, "tok_joint", "config.json")))["levels"]]
    fig_levels(tok, ncm_val, ar_val, oracle, levels)
    with open(os.path.join(RES, "summary.md"), "w") as f:
        f.write("## Test results\n\n" + main_table(rows) + "\n")
        refs_rows = [r for r in rows if r.get("ref") and r.get("split") == "test"]
        if refs_rows:
            f.write("\n## References\n\n| reference | FVD | SSIM | PSNR |\n|---|---|---|---|\n")
            for r in refs_rows:
                f.write(f"| {r['ref']} {os.path.basename(r.get('tok', ''))} | {fmt(r.get('fvd'), 1)} | {fmt(r.get('ssim_best'), 3)} | {fmt(r.get('psnr_best'), 2)} |\n")
        if ncm_val and ar_val:
            f.write("\n## Teacher-forced CE per level (nats/code): NCM vs within-level AR (two-stream)\n\n| level | grid | codes | NCM | within-level AR | NCM minus AR, per code | per level (nats) |\n|---|---|---|---|---|---|---|\n")
            for k, l in enumerate(levels):
                n = math.prod(l)
                a, b = ncm_val["val_ce"][k], ar_val["val_ce"][k]
                f.write(f"| {k} | {l} | {n} | {a:.3f} | {b:.3f} | {a - b:.3f} | {(a - b) * n:.0f} |\n")
        if oracle:
            f.write("\n## Oracle coarse levels\n\n| model | GT levels | FVD (N=1024) | SSIM mean | PSNR mean |\n|---|---|---|---|---|\n")
            for r in sorted(oracle, key=lambda r: (r["name"], str(r.get("sampler")), r.get("levels") or r["oracle_levels"])):
                lv = r.get("levels") if r.get("tag") == "trunc" else r["oracle_levels"]
                f.write(f"| {r['name']} {r.get('sampler', '')} | {lv} | {fmt(r.get('fvd'), 1)} | {fmt(r.get('ssim_mean'), 3)} | {fmt(r.get('psnr_mean'), 2)} |\n")
    print(open(os.path.join(RES, "summary.md")).read())


if __name__ == "__main__":
    main()
