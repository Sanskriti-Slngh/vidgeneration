"""Exploratory, written AFTER the registered verdict (invalid assay). No training. -> results/exploratory.json
(a) C3 against the equal-size control: both trained for the same 1,500 steps, so the direct arm's extra training does not enter.
(b) every seed-0 arm against the shuffled-concept arm: same network, same steps, no usable information. Not registered and not compute-matched: the
    concept arms also spent 0.41 x 1,500 steps on their price predictor."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
rng = np.random.default_rng(1); IDX = rng.integers(0, 512, (4000, 512))
ci = lambda a: [round(float(v), 1) for v in (a.mean(), *np.percentile(a[IDX].mean(1), [2.5, 97.5]))]
L = lambda n, s: np.load(os.path.join(R, f"main_{n}_s{s}.npz"))["nats"]
P = lambda n, s, l=36: L("price_" + n, s)[:, :l].sum(1)
ent = np.load(os.path.join(HERE, "cache", "test.npz"))["entropy"]
out = {"a. renderer: control minus C3, by seed": {s: ci(L("control", s).sum(1) - L("C3", s).sum(1)) for s in (0, 1, 2)},
       "a. price: control minus C3, by seed": {s: ci(P("ctrl", s) - P("codes", s)) for s in (0, 1, 2)}}
base = L("shuffled", 0)
for n, p in (("C1", P("codes", 0, 1)), ("C2", P("codes", 0, 9)), ("C3", P("codes", 0)), ("control", P("ctrl", 0)), ("oracle", ent), ("free", 0 * ent), ("direct", 0 * ent)):
    g = base.sum(1) - L(n, 0).sum(1)
    out["b. " + n] = dict(saved=ci(g), price=ci(p), net=ci(g - p), per_nat=None if p.mean() == 0 else round(float(g.mean() / p.mean()), 2))
lam = np.linspace(-9, -np.log(0.3467), 25); mid = (lam[1:] + lam[:-1]) / 2
out["b. C3 saving by noise level (share of total, most noise to least, 4 equal bands of log signal-to-noise)"] = [round(float(v), 2) for v in (lambda d: d / d.sum())((base - L("C3", 0)).mean(0).reshape(4, 6).sum(1))]
out["seed-to-seed spread of the direct codelength"] = [round(float(L("direct", s).sum(1).mean()), 1) for s in (0, 1, 2)]
out["last check was the best check (network still improving)"] = {n: [int(np.load(os.path.join(R, f"main_{n}_s{s}.npz"))["best_step"]) for s in (0, 1, 2)] for n in ("direct", "C3", "oracle", "price_codes", "price_ctrl")}
json.dump(out, open(os.path.join(R, "exploratory.json"), "w"), indent=1)
for k, v in out.items(): print(k, v)
