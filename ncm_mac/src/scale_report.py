"""Performance against training compute -> results/scale.md and results/fig_scale.png.

Reads results/scale.jsonl (evaluate.py rows of the scaling runs) plus results/metrics.jsonl (the runs trained on the Mac) and each run's config
and log. Training FLOPs = generator forward + backward per video (flops.py, counted) x training videos. For every run, the decoding
setting is the one with the lowest validation FVD; its test FVD is what is plotted. "Every level random" is NCM's plain sampling.
"""
import functools, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def rows():
    out = []
    for name in ("metrics.jsonl", "scale.jsonl"):
        p = os.path.join(RES, name)
        if os.path.exists(p):
            out += [json.loads(l) for l in open(p)]
    return [r for r in out if r.get("run") and not r.get("oracle_levels") and r.get("split") in ("val", "test") and r.get("fvd") is not None]


def canon(s):
    """One spelling per decoding setting (soft / soft_from / random_levels describe the same things)."""
    if "random_levels" in s:
        lv = tuple(s["random_levels"])
    elif s.get("soft"):
        lv = tuple(range(s.get("soft_from", 0))) if s.get("soft_from") is not None else ()
    else:
        lv = None
    if lv is not None and set(s) <= {"random_levels", "soft", "soft_from", "temperature"} and s.get("temperature", 1.0) == 1.0 or lv == ():
        return "levels random: " + ("all" if len(lv) == 8 else ",".join(map(str, lv)) or "none")
    if s == {"temperature": 1.0} or s == {}:
        return "levels random: all"
    return json.dumps(s, sort_keys=True)


@functools.lru_cache(maxsize=None)
def flops_per_video(model, tok, D, layers, heads):
    from flops import measure
    return measure(dict(model=model, tok=tok, D=D, layers=layers, heads=heads))["train"]


def collect():
    runs = {}
    for r in rows():
        c = os.path.join(ROOT, r["run"], "config.json")
        if not os.path.exists(c):
            continue
        cfg = json.load(open(c))
        if cfg["model"] not in ("ncm", "maskgit") or cfg.get("det") or cfg.get("fixed") or "tok_space" in cfg["tok"]:
            continue
        e = runs.setdefault(r["run"], dict(cfg=cfg, val={}, test={}))
        e[r["split"]][canon(r["sampler"])] = r
    out = []
    for run, e in runs.items():
        cfg, v, t = e["cfg"], e["val"], e["test"]
        both = [s for s in v if s in t]
        if not both:
            continue
        best = min(both, key=lambda s: v[s]["fvd"])
        videos = cfg["steps"] * cfg["batch"]
        out.append(dict(run=run, model=cfg["model"], size={256: "S", 512: "M", 768: "L"}[cfg["D"]], D=cfg["D"], params_M=cfg["params_M"], videos=videos, seed=cfg["seed"], lr=cfg["lr"],
                        flops=videos * flops_per_video(cfg["model"], cfg["tok"], cfg["D"], cfg["layers"], cfg["heads"]),
                        best=best, val=v[best]["fvd"], test=t[best]["fvd"], plain=t["levels random: all"]["fvd"] if "levels random: all" in t else None))
    return sorted(out, key=lambda r: (r["model"], r["flops"], r["seed"]))


def figure(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyze import C, INK, INK2  # also applies the shared style
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    series = [("ncm", "test", C["NCM"], "-", "NCM, best decoding"), ("ncm", "plain", "#8fbcef", "-", "NCM, every level random"), ("maskgit", "test", C["MaskGIT"], "-", "MaskGIT, best decoding")]
    for model, key, col, ls, lab in series:
        pts = [(r["flops"], r[key], r["size"]) for r in R if r["model"] == model and r[key] is not None]
        front, best = [], float("inf")
        for f, y, _ in sorted(pts):  # best result reached with at most this much compute
            if y < best:
                best = y; front.append((f, y))
        if front:
            ax.plot([f for f, _ in front], [y for _, y in front], color=col, lw=2, ls=ls, zorder=3)
        for size, mk in (("S", "o"), ("M", "s"), ("L", "D")):
            p = [(f, y) for f, y, z in pts if z == size]
            if p:
                ax.scatter(*zip(*p), s=52, marker=mk, color=col, edgecolor="white", linewidth=1.5, zorder=4)
        ax.plot([], [], color=col, lw=2, label=lab)
    for size, mk, t in (("S", "o", "5-7M parameters"), ("M", "s", "26-30M"), ("L", "D", "87-91M")):
        if any(r["size"] == size for r in R):
            ax.scatter([], [], marker=mk, color=INK2, s=40, label=t)
    for y, t in ((19.2, "multiscale tokenizer: 19"), (179.6, "repeat last frame: 180")):
        ax.axhline(y, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=2)
        ax.annotate(t, (0.01, y), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points", color=INK2, fontsize=8)
    ax.set_xscale("log"); ax.set_ylim(0)
    ax.set_xlabel("training compute, FLOPs (log scale)"); ax.set_ylabel("FVD, 2048 test videos (lower is better)")
    ax.set_title("Quality against training compute", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_scale.png")); plt.close(fig)


def main():
    R = collect()
    L = ["# Quality against training compute", "", "| method | size | parameters | training videos | training FLOPs | lr | seed | decoding chosen on validation | val FVD | test FVD | every level random, test FVD |", "|" + "---|" * 11]
    for r in R:
        L.append(f"| {r['model']} | {r['size']} | {r['params_M']:.0f}M | {r['videos'] / 1e3:.0f}k | {r['flops']:.1e} | {r['lr']:g} | {r['seed']} | {r['best']} | {r['val']:.0f} | {r['test']:.0f} | {'-' if r['plain'] is None else format(r['plain'], '.0f')} |")
    open(os.path.join(RES, "scale.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    figure(R)


if __name__ == "__main__":
    main()
