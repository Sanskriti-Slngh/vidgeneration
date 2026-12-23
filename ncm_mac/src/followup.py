"""Tables for the follow-up experiments (run after the outside critique) -> results/followup.md.
Reads results/metrics.jsonl, overfit.jsonl, reveal_curve.jsonl and runs/*/final_val.json; rows that have not
been produced yet are printed as "pending", so it can be run at any time.

usage: python src/followup.py
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, RUNS = os.path.join(ROOT, "results"), os.path.join(ROOT, "runs")


def jl(name):
    p = os.path.join(RES, name)
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


M = jl("metrics.jsonl")


def find(split="val", oracle=0, sampler=None, corrupt=None, **kw):
    """Last matching row (a retried job supersedes the earlier one)."""
    hit = None
    for r in M:
        if r.get("split") == split and r.get("oracle_levels", 0) == oracle and r.get("sampler") == sampler \
                and r.get("corrupt") == corrupt and all(r.get(k) == v for k, v in kw.items()):
            hit = r
    return hit


def v(r, key="fvd", nd=0):
    return "pending" if r is None or r.get(key) is None else f"{r[key]:.{nd}f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def gen_rows(specs, split="val"):
    out = []
    for label, run, samplers in specs:
        out.append([label] + [v(find(split, run=run, sampler=s)) for s in samplers])
    return out


T = lambda t, **k: dict(temperature=t, **k)
G = lambda t, s=8: dict(steps=s, temperature=t)


def main():
    L = ["# Follow-up experiments (validation, FVD on 1024 videos, real-vs-real floor 19.4; lower is better)", ""]

    L += ["## 1. Overfit 128 fixed videos", ""]
    o = jl("overfit.jsonl")
    if o:
        r = o[-1]
        L += [f"Teacher-forced loss per level: {r['teacher_forced']['val_ce']}. Reconstruction PSNR vs ground truth: {r['recon_psnr_vs_gt']}.", ""]
        L += table(["decoding", "generated codes equal to the true codes, per level", "PSNR vs ground truth", "PSNR vs reconstruction"],
                   [[n, " / ".join(f"{100 * x:.0f}%" for x in r[n]["code_match_per_level"]), str(r[n]["psnr_vs_gt"]), str(r[n]["psnr_vs_recon"])]
                    for n in ("greedy", "T=1")])
    else:
        L += ["pending", ""]

    L += ["## 2. Decoder sensitivity: corrupt the true codes, then decode", ""]
    rows = []
    for p in (0.05, 0.25, 0.5, 0.85, 1.0):
        row = [f"{100 * p:.0f}%"]
        for mode in ("random", "near"):
            for tok in ("runs/tok_joint", "runs/tok_single"):
                r = find(tok=tok, corrupt=dict(p=p, levels=None, mode=mode))
                row.append("-" if r is None else v(r))
        rows.append(row)
    L += table(["codes replaced", "multiscale, random", "single-scale, random", "multiscale, near", "single-scale, near"], rows)
    L += ["What fills the fine levels when the coarse levels are true:", ""]
    rows = []
    for name, f in [
        ("left out", lambda k: find(tok="runs/tok_joint", ref="recon", levels=k)),
        ("near-miss codes (100% wrong)", lambda k: find(tok="runs/tok_joint", corrupt=dict(p=1.0, levels=list(range(k, 8)), mode="near"))),
        ("uniformly random codes", lambda k: find(tok="runs/tok_joint", corrupt=dict(p=1.0, levels=list(range(k, 8)), mode="random"))),
        ("NCM, greedy", lambda k: find(run="runs/gen_ncm", oracle=k, sampler=T(0))),
        ("NCM, T = 1", lambda k: find(run="runs/gen_ncm", oracle=k, sampler=T(1.0))),
    ]:
        rows.append([name, v(f(4)), v(f(6))])
    L += table(["fine levels", "levels 4-7 (4 true levels)", "levels 6-7 (6 true levels)"], rows)

    L += ["## 3. Matched training videos", ""]
    L += table(["model", "T = 1", "T = 0.4", "greedy"],
               gen_rows([("NCM, 72k videos", "runs/gen_ncm", [T(1.0), T(0.4), T(0)]),
                         ("NCM, 160k videos", "runs/gen_ncm_10k", [T(1.0), T(0.4), T(0)]),
                         ("MaskGIT, 72k videos", "runs/gen_maskgit_4500", [G(1.0), G(0.4), G(0)]),
                         ("MaskGIT, 160k videos", "runs/gen_maskgit", [G(1.0), G(0.4), G(0)])]))

    L += ["## 4. MaskGIT refinement inside NCM's levels", ""]
    L += table(["steps per level", "T = 1", "T = 0.4", "greedy"],
               [[str(s)] + [(lambda r: "-" if r is None and (t, s) not in ((1.0, 1), (1.0, 2), (1.0, 4), (1.0, 8), (0.4, 8), (0, 1), (0, 8)) else v(r))
                            (find(run="runs/gen_ncm_mask", sampler=dict(temperature=t, steps=s))) for t in (1.0, 0.4, 0)]
                for s in (1, 2, 4, 8)])
    L += ["Is the gain from codes informing each other, or only from keeping confident guesses? In the blind control the model",
          "keeps confident guesses as usual but never sees them (T = 1):", ""]
    B = lambda run: [v(find(run=run, sampler=dict(temperature=1.0, steps=1))), v(find(run=run, sampler=dict(temperature=1.0, steps=8, blind=True))),
                     v(find(run=run, sampler=dict(temperature=1.0, steps=8)))]
    L += table(["model", "1 step", "8 steps, blind", "8 steps"],
               [["NCM, refinement inside levels"] + B("runs/gen_ncm_mask"), ["MaskGIT (160k videos)"] + B("runs/gen_maskgit")])
    curve = {}
    for r in jl("reveal_curve.jsonl"):
        curve[(r["run"], r["reveal"])] = r["ce_hidden"]
    if curve:
        L += ["Loss on hidden codes (nats) when a fraction of the same level's true codes is revealed:", ""]
        L += table(["revealed"] + [f"L{k}" for k in range(8)] + ["single-scale MaskGIT"],
                   [[f"{100 * x:.0f}%"] + [f"{c:.2f}" for c in curve.get(("runs/gen_ncm_mask", x), [float("nan")] * 8)]
                    + [f"{curve.get(('runs/gen_maskgit', x), [float('nan')])[0]:.2f}"] for x in (0.0, 0.25, 0.5, 0.75, 0.9)])

    L += ["## 5. Spatial-only hierarchy", ""]
    L += table(["hierarchy", "reconstruction", "T = 1", "T = 0.4", "greedy", "soft"],
               [["time and space", v(find(ref="recon", tok="runs/tok_joint", name="recon-joint"))]
                + gen_rows([("", "runs/gen_ncm", [T(1.0), T(0.4), T(0), T(1.0, soft=True)])])[0][1:],
                ["space only", v(find(ref="recon", tok="runs/tok_space"))]
                + gen_rows([("", "runs/gen_ncm_space", [T(1.0), T(0.4), T(0), dict(soft=True)])])[0][1:]])

    L += ["## 6. Deterministic bounces (validation videos with reflecting walls, 72k training videos each)", ""]
    L += table(["model", "T = 1", "T = 0.4", "greedy"],
               gen_rows([("NCM", "runs/gen_ncm_det", [T(1.0), T(0.4), T(0)]),
                         ("MaskGIT", "runs/gen_maskgit_det", [G(1.0), G(0.4), G(0)])], split="val_det"))
    L += ["Repeat last frame: " + v(find("val_det", ref="copy_last")) + "; reconstruction: multiscale "
          + v(find("val_det", ref="recon", tok="runs/tok_joint")) + ", single-scale " + v(find("val_det", ref="recon", tok="runs/tok_single")), ""]
    L += ["## 7. Does longer training help NCM? (72k vs 160k training videos)", ""]
    runs = [("NCM, 72k videos", "runs/gen_ncm"), ("NCM, 160k videos", "runs/gen_ncm_10k")]
    six, soft = T(0, max_levels=6), dict(soft=True)
    L += ["Validation (1024 videos):", ""]
    L += table(["model", "T = 1", "T = 0.4", "greedy", "soft", "greedy, stop after 6 levels"],
               [[n] + [v(find(run=r, sampler=x)) for x in (T(1.0), T(0.4), T(0))]
                + [v(find(run=r, sampler=soft) or find(run=r, sampler=T(1.0, soft=True))), v(find(run=r, sampler=six))] for n, r in runs])
    L += ["Test (2048 videos, floor 10.2):", ""]
    L += table(["model", "T = 1", "T = 0.4", "greedy", "soft", "greedy, stop after 6 levels"],
               [[n] + [v(find("test", run=r, sampler=x)) for x in (T(1.0), T(0.4), T(0), soft, six)] for n, r in runs]
               + [[n] + [v(find("test", run=r, sampler=x)) for x in (G(1.0), G(0.4), G(0))] + ["-", "-"]
                  for n, r in (("MaskGIT, 72k videos", "runs/gen_maskgit_4500"), ("MaskGIT, 160k videos", "runs/gen_maskgit"))])
    L += ["Soft decisions for both methods (validation). MaskGIT's decoder gets the expected code vector from the step that fixed each code:", ""]
    S = lambda t, n: dict(steps=n, temperature=t, soft=True)
    L += table(["model", "NCM, 8 levels", "MaskGIT, 1 step", "MaskGIT, 8 steps, T = 1", "MaskGIT, 8 steps, T = 0.4", "MaskGIT, 8 steps, greedy"],
               [["72k videos", v(find(run="runs/gen_ncm", sampler=T(1.0, soft=True)))] + [v(find(run="runs/gen_maskgit_4500", sampler=x)) for x in (S(0, 1), S(1.0, 8), S(0.4, 8), S(0, 8))],
                ["160k videos", v(find(run="runs/gen_ncm_10k", sampler=soft))] + [v(find(run="runs/gen_maskgit", sampler=x)) for x in (S(0, 1), S(1.0, 8), S(0.4, 8), S(0, 8))]])
    L += ["MaskGIT, 160k videos, more settings (test): " + ", ".join(f"{n} {v(find('test', run='runs/gen_maskgit', sampler=x))}" for n, x in (
        ("T = 0.7", G(0.7)), ("16 steps", G(1.0, 16)), ("32 steps", G(1.0, 32)), ("soft 1 step", S(0, 1)), ("soft 8 steps T = 1", S(1.0, 8)), ("soft 8 steps T = 0.4", S(0.4, 8)))), ""]
    L += ["Do the generated fine levels help? (validation, true coarse levels given)", ""]
    L += table(["fine levels", "levels 4-7 (4 true levels)", "levels 6-7 (6 true levels)"],
               [["left out"] + [v(find(tok="runs/tok_joint", ref="recon", levels=k)) for k in (4, 6)]]
               + [[f"{n}, {d}"] + [v(find(run=r, oracle=k, sampler=T(t))) for k in (4, 6)]
                  for d, t in (("greedy", 0), ("T = 1", 1.0)) for n, r in runs])
    L += ["Held-out loss per level (nats per code, true coarser levels given):", ""]
    rows = []
    for n, r in runs:
        p = os.path.join(RUNS, os.path.basename(r), "final_val.json")
        rows.append([n] + ([f"{c:.2f}" for c in json.load(open(p))["val_ce"]] if os.path.exists(p) else ["pending"] * 8))
    L += table(["model"] + [f"L{k}" for k in range(8)], rows)
    L += ["## 8. Random coarse levels, soft decisions for the rest (NCM, 160k videos, T = 1)", ""]
    R, N10 = [("none (fully soft)", soft)] + [(f"first {k}", T(1.0, soft=True, soft_from=k)) for k in (1, 2, 3, 4, 6)] + [("all 8 (plain sampling)", T(1.0))], "runs/gen_ncm_10k"
    div = {(r.get("run"), json.dumps(r["sampler"], sort_keys=True)): r for r in jl("diversity.jsonl")}
    dv = lambda run, x: (lambda r: ["-"] * 2 if r is None else [f"{r['spread']:.2f}", "-" if r["corr_with_true"] is None else f"{r['corr_with_true']:.2f}"])(
        div.get((run, json.dumps(x, sort_keys=True))))
    row = lambda run, x: [v(find(run=run, sampler=x)), v(find("test", run=run, sampler=x)), v(find("test", run=run, sampler=x), "ssim_best", 3), v(find("test", run=run, sampler=x), "ssim_mean", 3)]
    rows = [[f"NCM, random levels: {n}"] + row(N10, x) + dv(N10, T(1.0, soft=True) if x == soft else x) for n, x in R]
    rows = [["-" if c == "pending" else c for c in r] if "first 6" in r[0] else r for r in rows]  # not run on the test set
    rows.append(["NCM, 72k videos, random levels: first 3"] + row("runs/gen_ncm", T(1.0, soft=True, soft_from=3)) + ["-", "-"])
    rows += [[f"MaskGIT, {n}"] + row("runs/gen_maskgit", x) + dv("runs/gen_maskgit", x) for n, x in (("8 steps, T = 1", G(1.0)), ("8 steps, T = 0.7", G(0.7)), ("32 steps, T = 1", G(1.0, 32)))]
    if div:
        rows.append(["true futures (a second, independent set)", "-", "-", "-", "-"] + dv(None, None))
    L += table(["method", "val FVD", "test FVD", "SSIM best@10", "SSIM mean", "spread, pixels", "correlation with true spread"], rows)
    txt = "\n".join(L)
    open(os.path.join(RES, "followup.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
