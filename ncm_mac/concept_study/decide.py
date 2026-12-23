"""Applies the registered rules to results/main_*.npz -> results/decision.json, results/decision.md, results/fig_decision.png.
Written before any score of the main experiment was looked at."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
rng = np.random.default_rng(0)
IDX = rng.integers(0, 512, (4000, 512))


def load(n, s):
    p = os.path.join(R, f"main_{n}_s{s}.npz")
    return np.load(p)["nats"] if os.path.exists(p) else None


def ci(a):
    b = a[IDX].mean(1)
    return [round(float(v), 2) for v in (a.mean(), *np.percentile(b, [2.5, 97.5]))]


def ratio(a, b):
    r = a[IDX].mean(1) / b[IDX].mean(1)
    return [round(float(v), 3) for v in (a.mean() / b.mean(), *np.percentile(r, [2.5, 97.5]))]


def main():
    ent = np.load(os.path.join(HERE, "cache", "test.npz"))["entropy"]
    seeds = [s for s in (0, 1, 2) if load("free", s) is not None and load("price_codes", s) is not None and load("price_ctrl", s) is not None]
    L = {n: {s: load(n, s).sum(1) for s in seeds} for n in ("direct", "C3", "control", "oracle", "free")}
    price = {"C3": {s: load("price_codes", s).sum(1) for s in seeds}, "control": {s: load("price_ctrl", s).sum(1) for s in seeds},
             "oracle": {s: ent for s in seeds}, "free": {s: 0 * ent for s in seeds}}
    gross = {n: {s: L["direct"][s] - L[n][s] for s in seeds} for n in price}
    net = {n: {s: gross[n][s] - price[n][s] for s in seeds} for n in price}
    pool = lambda d: np.mean([d[s] for s in seeds], 0)
    out = dict(seeds=seeds, direct_codelength=ci(pool(L["direct"])))
    for n in price:
        out[n] = dict(gross=ci(pool(gross[n])), price=ci(pool(price[n])), net=ci(pool(net[n])), net_by_seed={s: ci(net[n][s]) for s in seeds},
                      efficiency=None if n == "free" else ratio(pool(gross[n]), pool(price[n])))
    s0 = seeds[0]
    for n, l in (("C1", 1), ("C2", 9)):
        if load(n, 0) is not None:
            g, p = L["direct"][0] - load(n, 0).sum(1), load("price_codes", 0)[:, :l].sum(1)
            out[n] = dict(gross=ci(g), price=ci(p), net=ci(g - p), efficiency=ratio(g, p))
    if load("shuffled", 0) is not None:
        out["shuffled"] = dict(gross=ci(L["direct"][0] - load("shuffled", 0).sum(1)))
    nll = np.load(os.path.join(R, "ncm_nll_test.npz"))["nll"][:, :3].sum(1)  # secondary: the 7M-parameter NCM's price for the same codes
    out["C3_priced_by_full_NCM"] = dict(price=ci(nll), net=ci(pool(gross["C3"]) - nll), efficiency=ratio(pool(gross["C3"]), nll))
    p = os.path.join(R, "maskgit_price_test.npz")
    if os.path.exists(p):
        m = np.load(p)["nll"]; out["control_priced_by_full_MaskGIT"] = dict(price=ci(m), net=ci(pool(gross["control"]) - m), efficiency=ratio(pool(gross["control"]), m))
    # ---- the registered rules
    v, o = {}, out["oracle"]
    sh = out.get("shuffled", {}).get("gross")
    v["assay: oracle net saving > 0"] = o["net"][1] > 0
    v["assay: shuffled concept saves nothing"] = None if sh is None else bool(sh[1] <= 0 or sh[0] < 0.05 * o["gross"][0])
    v["S1: C3 net saving > 0 in every seed"] = len(seeds) == 3 and all(out["C3"]["net_by_seed"][s][1] > 0 for s in seeds)
    d = ci(pool(net["C3"]) - pool(net["control"])); out["C3_minus_control_net"] = d
    v["S2: C3 net saving > equal-size control"] = d[1] > 0
    out["C3_over_oracle_net"] = ratio(pool(net["C3"]), pool(net["oracle"]))
    v["S3: at least 25% of the oracle's net saving"] = out["C3_over_oracle_net"][0] >= 0.25
    assay = v["assay: oracle net saving > 0"] and v["assay: shuffled concept saves nothing"]
    s1, s2, s3 = (v[k] for k in v if k.startswith("S"))
    out["checks"] = v
    out["verdict"] = "INVALID ASSAY" if not assay else "SUCCESS" if s1 and s2 and s3 else "PARTIAL" if s1 else "FAILURE"
    json.dump(out, open(os.path.join(R, "decision.json"), "w"), indent=1)
    f = lambda a: "-" if a is None else f"{a[0]:.1f} [{a[1]:.1f}, {a[2]:.1f}]"
    g = lambda a: "-" if a is None else f"{a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}]"
    T = ["| concept | saved in the renderer | price of the concept | net saving | saved per nat spent |", "|---|---|---|---|---|"]
    for n, lab in (("C1", "level 0 (1 code)"), ("C2", "levels 0-1 (9 codes)"), ("C3", "**levels 0-2 (36 codes)**"), ("control", "control: 36 single-scale codes"), ("oracle", "oracle: both positions, every frame"),
                   ("free", "free oracle: only what the context fixes"), ("C3_priced_by_full_NCM", "levels 0-2, priced by the full NCM"), ("control_priced_by_full_MaskGIT", "control, priced by the full MaskGIT")):
        if n in out:
            q = out[n]; T.append(f"| {lab} | {f(q.get('gross', out['C3' if n.startswith('C3') else 'control']['gross']))} | {f(q['price'])} | {f(q['net'])} | {g(q.get('efficiency'))} |")
    if sh:
        T.append(f"| shuffled concept (negative control) | {f(sh)} | - | - | - |")
    T += ["", f"Direct codelength: {f(out['direct_codelength'])} nats per video. Intervals: 95% paired bootstrap over 512 test videos; seeds averaged: {seeds}.", ""] + [f"- {k}: **{x}**" for k, x in v.items()] + ["", f"**Verdict: {out['verdict']}**"]
    open(os.path.join(R, "decision.md"), "w").write("\n".join(T) + "\n"); print("\n".join(T))
    for n in ("C3", "control"):
        print(n, "net by seed", out[n]["net_by_seed"])


if __name__ == "__main__":
    main()
