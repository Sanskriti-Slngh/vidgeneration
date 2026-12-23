"""EXPLORATORY CPU diagnostic after gate V (DESIGN_lite.md). Uses only existing data; no GPU, no retraining of the value
transformers (their saved checkpoints are only run forward on CPU), no new rollouts. Gate V stays FAIL.
Two processes (with torch loaded in the same process, numpy fits crashed nondeterministically with access violations on this
Windows venv; pure-numpy processes do not):
  CUDA_VISIBLE_DEVICES=-1 python diag_lite.py --stage prep      # torch: features + CPU forward of the saved transformers
  CUDA_VISIBLE_DEVICES=-1 python diag_lite.py --stage analyze   # numpy only (asserts torch is never imported)
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R, RUNS = os.path.join(HERE, "results"), os.path.join(HERE, "runs")
RAW = os.path.join(R, "adaptive_collect_raw.npz")
REW = os.path.join(R, "adaptive_rewards.npz")
FEAT = os.path.join(RUNS, "adaptive_collect_feats.pt")
INP = os.path.join(R, "diag_lite_inputs.npz")
OUT = os.path.join(R, "diag_lite.json")
NPOS, NC = 8, 4
NUM_NAMES = ["logp_cand", "logratio_cand_cur", "rank_j", "edit_size", "entropy", "max_p", "p_current", "rank_current"]
N_HELD = 192


class U:
    """numpy-only copies of the metric helpers (sc_core.auroc, diag_utility.auroc_or_none / spearman) so analyze never imports torch."""

    @staticmethod
    def auroc_or_none(score, label):
        score, label = np.asarray(score, float), np.asarray(label, bool)
        n1, n0 = int(label.sum()), int((~label).sum())
        if n1 == 0 or n0 == 0:
            return None
        u, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
        ranks = ((np.cumsum(cnt) - cnt) + (cnt + 1) / 2.0)[inv]
        return round(float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), 4)

    @staticmethod
    def spearman(a, b):
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        return round(float(np.corrcoef(ra, rb)[0, 1]), 4) if len(a) > 2 else None


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# --------------------------------------------------------------------------------------------------------------------- features
def build_features(cf, sel, stats, lens):
    """cf (n,8,4,4) [logp, logratio, j/3, D/10]; sel (n,8) global coarse cell; stats {k: (n,L_k,4)} [ent, maxp, p_cur, rank_cur].
    Returns numeric (n,8,4,8), level (n,8), global cell (n,8)."""
    off = np.cumsum([0] + list(lens[:-1]))
    level = np.searchsorted(off, sel, side="right") - 1
    cell = sel - off[level]
    n = sel.shape[0]
    ps = np.zeros((n, NPOS, 4), np.float32)
    for k in range(len(lens)):
        m = level == k
        r_, c_ = np.nonzero(m)
        ps[r_, c_] = stats[k][r_, cell[m]]
    num = np.concatenate([cf, np.repeat(ps[:, :, None], NC, 2)], -1).astype(np.float64)
    return num, level, sel


def design_linear(num, gcell, ncell, mu=None, sd=None):
    X = num.reshape(-1, num.shape[-1])
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-8
    oh = np.zeros((X.shape[0], ncell))
    oh[np.arange(X.shape[0]), np.repeat(gcell.reshape(-1), NC)] = 1.0
    return np.concatenate([(X - mu) / sd, oh], 1), mu, sd


def design_tree(num, level, gcell):
    X = num.reshape(-1, num.shape[-1])
    return np.concatenate([X, np.repeat(level.reshape(-1), NC)[:, None], np.repeat(gcell.reshape(-1), NC)[:, None]], 1)


# --------------------------------------------------------------------------------------------------------------------- models
def fit_ridge(X, y, lam=1.0):
    A = np.concatenate([X, np.ones((len(X), 1))], 1)
    P = lam * np.eye(A.shape[1]); P[-1, -1] = 0
    w = np.linalg.solve(A.T @ A + P, A.T @ y)
    return lambda Z: np.concatenate([Z, np.ones((len(Z), 1))], 1) @ w


def _aug(X):
    return np.concatenate([X, np.ones((len(X), 1))], 1)


def fit_huber_linear(X, y, l2=1e-4, iters=100):
    """min mean Huber(delta=1)(Xw+b, y) + l2*|w|^2 by IRLS (intercept unpenalized)."""
    A, N = _aug(X), len(X)
    P = 2 * l2 * np.eye(A.shape[1]); P[-1, -1] = 0
    beta = np.linalg.solve(A.T @ A / N + P, A.T @ y / N)
    for _ in range(iters):
        res = np.abs(A @ beta - y)
        wt = np.where(res <= 1.0, 1.0, 1.0 / np.maximum(res, 1e-12))
        new = np.linalg.solve((A * wt[:, None]).T @ A / N + P, (A * wt[:, None]).T @ y / N)
        if np.max(np.abs(new - beta)) < 1e-10:
            beta = new; break
        beta = new
    return lambda Z: _aug(Z) @ beta


def fit_logit_linear(X, y, l2=1e-3, iters=50):
    """min mean BCE(Xw+b, y) + l2*|w|^2 by Newton (intercept unpenalized)."""
    A, N = _aug(X), len(X)
    P = 2 * l2 * np.eye(A.shape[1]); P[-1, -1] = 0
    beta = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ beta)))
        g = A.T @ (p - y) / N + P @ beta
        H = (A * (p * (1 - p))[:, None]).T @ A / N + P
        step = np.linalg.solve(H, g)
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return lambda Z: _aug(Z) @ beta


def fit_rank_linear(X, r, l2=1e-3, iters=50):
    """RankNet over all within-context pairs with r_a > r_b: min mean softplus(-(s_a - s_b)) + l2*|w|^2, damped Newton.
    X (nc*32, d) context-major, r (nc,32)."""
    nc, d = r.shape[0], X.shape[1]
    Xc = X.reshape(nc, NPOS * NC, d)
    mask = (r[:, :, None] > r[:, None, :]).astype(float)
    npair = mask.sum()
    w = np.zeros(d)

    def obj(w):
        s = Xc @ w
        D = s[:, :, None] - s[:, None, :]
        return (np.logaddexp(0, -D) * mask).sum() / npair + l2 * w @ w, s, D
    f, s, D = obj(w)
    for _ in range(iters):
        sg = 1 / (1 + np.exp(D))                    # sigma(-D) = -d softplus(-D)/dD
        G = -sg * mask / npair                      # dLoss/dD_ab
        gs = G.sum(2) - G.sum(1)                    # dLoss/ds
        g = np.einsum("cad,ca->d", Xc, gs) + 2 * l2 * w
        Hw = sg * (1 - sg) * mask / npair
        Hs = Hw + Hw.transpose(0, 2, 1)
        Lap = np.zeros_like(Hs); i = np.arange(NPOS * NC)
        Lap[:, i, i] = Hs.sum(2)
        Lap -= Hs
        LX = Lap @ Xc                                                   # (c,32,d)
        H = Xc.reshape(-1, d).T @ LX.reshape(-1, d) + 2 * l2 * np.eye(d)
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            fn, sn, Dn = obj(w - t * step)
            if fn <= f + 1e-12 or t < 1e-6:
                break
            t /= 2
        w, f, s, D = w - t * step, fn, sn, Dn
        if np.max(np.abs(t * step)) < 1e-9:
            break
    return lambda Z: Z @ w


class GBT:
    """Small histogram gradient-boosted regression trees (squared or logistic loss)."""

    def __init__(self, loss="sq", rounds=200, lr=0.05, depth=3, min_leaf=100, bins=32, lam=1.0):
        self.loss, self.rounds, self.lr, self.depth, self.min_leaf, self.bins, self.lam = loss, rounds, lr, depth, min_leaf, bins, lam

    def _bin(self, X):
        return np.stack([np.searchsorted(e, X[:, f], side="right") for f, e in enumerate(self.edges)], 1).astype(np.int64)

    def fit(self, X, y):
        y = np.asarray(y, np.float64)
        q = np.linspace(0, 1, self.bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, f], q)) for f in range(X.shape[1])]
        Xb = self._bin(X)
        if self.loss == "sq":
            self.f0 = float(y.mean())
        else:
            p = np.clip(y.mean(), 1e-6, 1 - 1e-6); self.f0 = float(np.log(p / (1 - p)))
        F = np.full(len(y), self.f0)
        self.trees = []
        for _ in range(self.rounds):
            if self.loss == "sq":
                g, h = F - y, np.ones_like(y)
            else:
                p = 1 / (1 + np.exp(-F)); g, h = p - y, np.maximum(p * (1 - p), 1e-6)
            t = self._build(Xb, g, h, np.arange(len(y)), 0)
            self.trees.append(t)
            F += self.lr * self._pt(t, Xb, np.arange(len(y)))
        return self

    def _build(self, Xb, g, h, idx, d):
        G, H = g[idx].sum(), h[idx].sum()
        leaf = ("leaf", -G / (H + self.lam))
        if d == self.depth or len(idx) < 2 * self.min_leaf:
            return leaf
        best = (1e-12, None, None)
        parent = G * G / (H + self.lam)
        for f in range(Xb.shape[1]):
            nb = len(self.edges[f]) + 1
            if nb < 2:
                continue
            b = Xb[idx, f]
            GL = np.cumsum(np.bincount(b, g[idx], nb))[:-1]
            HL = np.cumsum(np.bincount(b, h[idx], nb))[:-1]
            CL = np.cumsum(np.bincount(b, minlength=nb))[:-1]
            ok = (CL >= self.min_leaf) & (len(idx) - CL >= self.min_leaf)
            if not ok.any():
                continue
            gain = GL ** 2 / (HL + self.lam) + (G - GL) ** 2 / (H - HL + self.lam) - parent
            gain[~ok] = -np.inf
            t = int(np.argmax(gain))
            if gain[t] > best[0]:
                best = (gain[t], f, t)
        if best[1] is None:
            return leaf
        _, f, t = best
        m = Xb[idx, f] <= t
        return ("split", f, t, self._build(Xb, g, h, idx[m], d + 1), self._build(Xb, g, h, idx[~m], d + 1))

    def _pt(self, node, Xb, idx):
        out = np.zeros(len(idx))
        stack = [(node, np.arange(len(idx)))]
        while stack:
            nd, pos = stack.pop()
            if nd[0] == "leaf":
                out[pos] = nd[1]
                continue
            m = Xb[idx[pos], nd[1]] <= nd[2]
            stack += [(nd[3], pos[m]), (nd[4], pos[~m])]
        return out

    def predict(self, X):
        Xb = self._bin(X)
        idx = np.arange(len(X))
        return self.f0 + self.lr * sum(self._pt(t, Xb, idx) for t in self.trees)


# --------------------------------------------------------------------------------------------------------------------- metrics
def boot(vals, B=2000, seed=0):
    """Mean with a 95% bootstrap interval over contexts (one value per context)."""
    vals = np.asarray(vals, float)
    m = vals[np.random.default_rng(seed).integers(0, len(vals), (B, len(vals)))].mean(1)
    return [round(float(vals.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def huber_np(p, y):
    d = np.abs(p - y)
    return float(np.where(d <= 1, 0.5 * d * d, d - 0.5).mean())


def pooled(pred, r, ben, const=None):
    p, rr, b = pred.reshape(-1), r.reshape(-1), ben.reshape(-1)
    o = dict(auroc_beneficial=U.auroc_or_none(p, b), spearman_r=U.spearman(p, rr))
    if const is not None:
        o.update(mse=round(float(((p - rr) ** 2).mean()), 4), mse_const=round(float(((const - rr) ** 2).mean()), 4),
                 huber=round(huber_np(p, rr), 4), huber_const=round(huber_np(np.full_like(rr, const), rr), 4))
    return o


def _spear_rows(a, b):
    ra = np.argsort(np.argsort(a, -1), -1).astype(float)
    rb = np.argsort(np.argsort(b, -1), -1).astype(float)
    ra -= ra.mean(-1, keepdims=True); rb -= rb.mean(-1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(-1) * (rb ** 2).sum(-1))
    ok = den > 0
    return (ra * rb).sum(-1)[ok] / den[ok]


def within(pred, r, ben):
    """pred, r, ben: (nc,8,4)."""
    nc = r.shape[0]
    P, Rr, B = pred.reshape(nc, -1), r.reshape(nc, -1), ben.reshape(nc, -1)
    sc = _spear_rows(P, Rr)
    sp = _spear_rows(pred.reshape(-1, NC), r.reshape(-1, NC))
    au = [U.auroc_or_none(P[c], B[c]) for c in range(nc)]
    au = [a for a in au if a is not None]
    top = B[np.arange(nc), P.argmax(1)]
    return dict(spearman_ctx=boot(sc), spearman_pos=round(float(sp.mean()), 4),
                auroc_ctx=round(float(np.mean(au)), 4), n_ctx_auroc=len(au), top1_beneficial=round(float(top.mean()), 4),
                base_rate=round(float(B.mean()), 4))


def choose(score, granularity):
    """Index of the top-scored action. S1: over 32 per context -> (nc,) flat index; S2: over 4 per position -> (nc,8)."""
    nc = score.shape[0]
    return score.reshape(nc, -1).argmax(1) if granularity == "S1" else score.argmax(-1)


def realized(score, tau, out, granularity):
    """Per-context realized outcome dict for 'edit the top action iff its score > tau'. out: dict of (nc,8,4) outcome arrays."""
    nc = score.shape[0]
    if granularity == "S1":
        j = choose(score, "S1")
        top = score.reshape(nc, -1)[np.arange(nc), j]
        go = top > tau
        res = {k: np.where(go, v.reshape(nc, -1)[np.arange(nc), j], 0.0) for k, v in out.items()}
        res["edit"] = go.astype(float)
    else:
        j = choose(score, "S2")
        top = np.take_along_axis(score, j[..., None], -1)[..., 0]
        go = top > tau
        res = {k: np.where(go, np.take_along_axis(v, j[..., None], -1)[..., 0], 0.0).mean(1) for k, v in out.items()}
        res["edit"] = go.mean(1).astype(float)
    return res


def pick_tau(score, out, granularity):
    """tau from 0-100th percentiles (step 5) of the training top scores plus 'never', maximizing training mean reward."""
    nc = score.shape[0]
    top = score.reshape(nc, -1).max(1) if granularity == "S1" else score.max(-1).reshape(-1)
    cands = list(np.percentile(top, np.arange(0, 101, 5)) - 1e-12) + [np.inf]
    vals = [realized(score, t, out, granularity)["r"].mean() for t in cands]
    return float(cands[int(np.argmax(vals))])


def summarize(res, ref=None):
    nc = len(res["r"])
    o = dict(r=boot(res["r"]), dmotion=round(float(res["dm"].mean()), 4), didentity=round(float(res["did"].mean()), 4),
             dvalidity=round(float(res["dval"].mean()), 4), edit_rate=round(float(res["edit"].mean()), 4),
             share_ctx_r_neg=round(float((res["r"] < 0).mean()), 4))
    if ref is not None:
        for name, rv in ref.items():
            o[f"diff_vs_{name}"] = boot(res["r"] - rv, seed=1)
    return o


def reference_policies(out, cf, granularity):
    """Per-context realized outcomes of the fixed reference policies."""
    nc = out["r"].shape[0]
    pols = {}
    zero = {k: np.zeros(nc) for k in out}
    pols["no_edit"] = dict(zero, edit=np.zeros(nc))
    if granularity == "S1":
        flat = {k: v.reshape(nc, -1) for k, v in out.items()}
        pols["random_edit"] = dict({k: v.mean(1) for k, v in flat.items()}, edit=np.ones(nc))
        pols["random_or_none"] = dict({k: v.sum(1) / (v.shape[1] + 1) for k, v in flat.items()}, edit=np.full(nc, 32 / 33))
        j = flat["r"].argmax(1)
        go = flat["r"][np.arange(nc), j] > 0
        pols["oracle_hindsight"] = dict({k: np.where(go, v[np.arange(nc), j], 0.0) for k, v in flat.items()}, edit=go.astype(float))
        lr0 = np.full(out["r"].shape, -np.inf); lr0[:, :, 0] = cf[:, :, 0, 1]      # argmax: candidate j=0 if it beats current
        pols["argmax"] = realized(lr0, 0.0, out, "S1")
    else:
        pols["random_edit"] = dict({k: v.mean(-1).mean(1) for k, v in out.items()}, edit=np.ones(nc))
        pols["random_or_none"] = dict({k: (v.sum(-1) / (NC + 1)).mean(1) for k, v in out.items()}, edit=np.full(nc, NC / (NC + 1)))
        j = out["r"].argmax(-1)
        best = np.take_along_axis(out["r"], j[..., None], -1)[..., 0]
        go = best > 0
        pols["oracle_hindsight"] = dict({k: np.where(go, np.take_along_axis(v, j[..., None], -1)[..., 0], 0.0).mean(1) for k, v in out.items()},
                                        edit=go.mean(1).astype(float))
        lr0 = np.full(out["r"].shape, -np.inf); lr0[:, :, 0] = cf[:, :, 0, 1]
        pols["argmax"] = realized(lr0, 0.0, out, "S2")
    pols["size_always"] = realized(cf[..., 3], -np.inf, out, granularity)
    return pols


# --------------------------------------------------------------------------------------------------------------------- driver
MODELS = ("size", "ridge", "huber_lin", "logit", "rank_lin", "gbt_reg", "gbt_cls", "gbt_rank")
REGRESSORS = ("ridge", "huber_lin", "gbt_reg")


def fit_predict(name, tr, te, D):
    """Returns predictions (n_ctx,8,4) for train and test contexts."""
    num, level, gcell, r, ben, ncell = D["num"], D["level"], D["gcell"], D["r"], D["ben"], D["ncell"]
    shp = lambda c, p: p.reshape(len(c), NPOS, NC)
    if name == "size":
        return num[tr][..., 3], num[te][..., 3]
    if name in ("ridge", "huber_lin", "logit", "rank_lin"):
        Xtr, mu, sd = design_linear(num[tr], gcell[tr], ncell)
        Xte, _, _ = design_linear(num[te], gcell[te], ncell, mu, sd)
        if name == "ridge":
            f = fit_ridge(Xtr, r[tr].reshape(-1))
        elif name == "huber_lin":
            f = fit_huber_linear(Xtr, r[tr].reshape(-1), 1e-4)
        elif name == "logit":
            f = fit_logit_linear(Xtr, ben[tr].reshape(-1).astype(float), 1e-3)
        else:
            f = fit_rank_linear(Xtr, r[tr].reshape(len(tr), -1))
        return shp(tr, f(Xtr)), shp(te, f(Xte))
    Xtr, Xte = design_tree(num[tr], level[tr], gcell[tr]), design_tree(num[te], level[te], gcell[te])
    if name == "gbt_reg":
        m = GBT("sq").fit(Xtr, r[tr].reshape(-1))
    elif name == "gbt_cls":
        m = GBT("logistic").fit(Xtr, ben[tr].reshape(-1).astype(float))
    else:
        y = r[tr] - r[tr].reshape(len(tr), -1).mean(1)[:, None, None]
        m = GBT("sq").fit(Xtr, y.reshape(-1))
    return shp(tr, m.predict(Xtr)), shp(te, m.predict(Xte))


def evaluate_split(folds, D, models, extra_preds=None, log=print):
    """folds: list of (train ctx idx, test ctx idx). Out-of-fold predictions and realized selection outcomes."""
    n = D["r"].shape[0]
    out_all = dict(r=D["r"], dm=D["dm"], did=D["did"], dval=D["dval"])
    oof = {m: np.full((n, NPOS, NC), np.nan) for m in models}
    sel = {(m, g, mode): {k: np.full(n, np.nan) for k in ("r", "dm", "did", "dval", "edit")}
           for m in models for g in ("S1", "S2") for mode in ("always", "gated", "pred_pos")}
    taus = {m: {"S1": [], "S2": []} for m in models}
    for fi, (tr, te) in enumerate(folds):
        o_tr = {k: v[tr] for k, v in out_all.items()}
        o_te = {k: v[te] for k, v in out_all.items()}
        for m in models:
            t0 = time.time()
            if extra_preds is not None and m in extra_preds:
                p_tr, p_te = extra_preds[m][tr], extra_preds[m][te]
            else:
                p_tr, p_te = fit_predict(m, tr, te, D)
            oof[m][te] = p_te
            for g in ("S1", "S2"):
                modes = {"always": -np.inf, "gated": pick_tau(p_tr, o_tr, g)}
                if m in REGRESSORS or m.startswith("tf_"):
                    modes["pred_pos"] = 0.0
                taus[m][g].append(None if not np.isfinite(modes["gated"]) else round(modes["gated"], 4))
                for mode, tau in modes.items():
                    res = realized(p_te, tau, o_te, g)
                    for k in res:
                        sel[(m, g, mode)][k][te] = res[k]
            log(f"  fold {fi} {m} {time.time() - t0:.1f}s")
    test = np.unique(np.concatenate([te for _, te in folds]))
    O = {k: v[test] for k, v in out_all.items()}
    cf = D["cf"][test]
    out = dict(n_test_contexts=int(len(test)), references={}, models={})
    refs = {g: reference_policies(O, cf, g) for g in ("S1", "S2")}
    for g in ("S1", "S2"):
        cmp_ = {"no_edit": refs[g]["no_edit"]["r"], "random_edit": refs[g]["random_edit"]["r"], "size_always": refs[g]["size_always"]["r"]}
        out["references"][g] = {p: summarize(v, {k: cmp_[k] for k in ("random_edit",)} if p != "random_edit" else None) for p, v in refs[g].items()}
        for m in models:
            for mode in ("always", "gated", "pred_pos"):
                s = sel[(m, g, mode)]
                if np.isnan(s["r"][test]).all():
                    continue
                cm = dict(cmp_)
                if m != "size":
                    cm["size_gated"] = sel[("size", g, "gated")]["r"][test] if "size" in models else None
                cm = {k: v for k, v in cm.items() if v is not None and k != "no_edit"}
                out["models"].setdefault(m, {}).setdefault("selection", {}).setdefault(g, {})[mode] = summarize({k: v[test] for k, v in s.items()}, cm)
    for m in models:
        P = oof[m][test]
        const = None
        if m in REGRESSORS or m.startswith("tf_"):
            const = float(np.mean([D["r"][tr].mean() for tr, _ in folds]))
        out["models"][m]["pooled"] = pooled(P, O["r"], D["ben"][test], const)
        out["models"][m]["within"] = within(P, O["r"], D["ben"][test])
        out["models"][m]["tau_per_fold"] = taus[m]
    return out, oof


def alignment(D):
    r, ben, n = D["r"], D["ben"], D["r"].shape[0]
    tot = r.var()
    cm = r.reshape(n, -1).mean(1)
    pm = r.mean(-1)
    ctx_ben = ben.reshape(n, -1)
    return dict(
        auroc_beneficial_of_true_r=U.auroc_or_none(r.reshape(-1), ben.reshape(-1)),
        auroc_beneficial_of_true_neg_dmotion=U.auroc_or_none(-D["dm"].reshape(-1), ben.reshape(-1)),
        auroc_beneficial_of_true_r_minus_ctx_mean=U.auroc_or_none((r - cm[:, None, None]).reshape(-1), ben.reshape(-1)),
        var_share_between_contexts=round(float(cm.var() / tot), 4),
        var_share_between_positions_within_context=round(float((pm - cm[:, None]).var() / tot), 4),
        var_share_within_position=round(float((r - pm[..., None]).var() / tot), 4),
        r_std=round(float(r.std()), 4), share_abs_r_gt_1=round(float((np.abs(r) > 1).mean()), 4),
        share_abs_r_minus_mean_gt_1=round(float((np.abs(r - r.mean()) > 1).mean()), 4),
        corr_r_ben=round(float(np.corrcoef(r.reshape(-1), ben.reshape(-1).astype(float))[0, 1]), 4),
        share_beneficial_with_r_neg=round(float((r[ben] < 0).mean()), 4),
        share_r_pos_not_beneficial=round(float((~ben[r > 0]).mean()), 4),
        share_r_pos=round(float((r > 0).mean()), 4), beneficial_rate=round(float(ben.mean()), 4),
        reward_terms_std=dict(neg_dmotion=round(float(D["dm"].std()), 4), id_x5=round(float(5 * D["did"].std()), 4),
                              val_x05=round(float(0.5 * D["dval"].std()), 4)),
        contexts_with_any_beneficial=round(float(ctx_ben.any(1).mean()), 4),
        contexts_with_any_r_pos=round(float((r.reshape(n, -1) > 0).any(1).mean()), 4))


def prep():
    """torch process: features from the cached state statistics, and CPU forward passes of the saved gate V value transformers
    (no training). Writes results/diag_lite_inputs.npz."""
    import torch
    if torch.cuda.is_available():
        print("refusing: CUDA visible (run with CUDA_VISIBLE_DEVICES=-1)"); sys.exit(3)
    if os.path.exists(INP):
        print("exists", INP); sys.exit(2)
    sys.path.insert(0, HERE)
    import ad_run as AR
    from train_gen import load_tok
    from eval_bidir import TOK
    t0 = time.time()
    z, w = np.load(RAW), np.load(REW)
    feats = torch.load(FEAT, map_location="cpu")
    lens = [feats["stats"][k].shape[1] for k in (0, 1, 2)]
    stats = {f"stats{k}": feats["stats"][k].float().numpy().copy() for k in (0, 1, 2)}   # features are built in analyze (numpy only)
    tok = load_tok(TOK, "cpu")
    Dd = AR.to_dev(feats, z["sel"], z["cand"], z["cfeats"], w["r"], "cpu")
    n = len(z["ctx"])
    tf = {}
    for name, m in AR.make_values(tok, "cpu").items():
        ck = torch.load(os.path.join(RUNS, f"adaptive_value_{name}.pt"), map_location="cpu")
        m.load_state_dict(ck["state"]); m.eval()
        t1 = time.time()
        with torch.no_grad():
            q = torch.cat([AR.predict(m, name, tok, Dd, np.arange(i, min(i + 64, n)))[0] for i in range(0, n, 64)]).numpy()
        tf[f"tf_{name}"] = q.astype(np.float64)
        print(f"transformer {name} CPU forward {time.time() - t1:.1f}s", flush=True)
    np.savez_compressed(INP, lens=np.array(lens), **stats, **tf)
    print(f"prep done {time.time() - t0:.1f}s -> {INP}")


def analyze():
    if os.path.exists(OUT):
        print("exists", OUT); sys.exit(2)
    T0 = time.time()
    logf = open(os.path.join(R, "diag_lite_log.txt"), "w")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    zi, z, w = np.load(INP), np.load(RAW), np.load(REW)
    lens = [int(x) for x in zi["lens"]]
    num, level, gcell = build_features(z["cfeats"], z["sel"], {k: zi[f"stats{k}"] for k in (0, 1, 2)}, lens)
    D = dict(num=num, level=level, gcell=gcell, ncell=int(sum(lens)), cf=z["cfeats"], r=w["r"].astype(np.float64), ben=w["ben"],
             dm=w["dm"].astype(np.float64), did=w["did"].astype(np.float64), dval=w["dval"].astype(np.float64), pre=z["pre"])
    extra = {k: zi[k] for k in zi.files if k.startswith("tf_")}
    n = D["r"].shape[0]
    log(f"loaded {n} contexts")
    res = dict(status="EXPLORATORY (DESIGN_lite.md); gate V stays FAIL; CPU only; existing data only",
               features=NUM_NAMES + ["level / global coarse cell"], alignment=alignment(D))
    perm = np.random.default_rng(0).permutation(n)
    folds = [(np.sort(np.setdiff1d(perm, f)), np.sort(f)) for f in np.array_split(perm, 8)]
    for tr, te in folds:
        assert len(np.intersect1d(tr, te)) == 0
    log("grouped 8-fold CV")
    res["cv_grouped_8fold"], _ = evaluate_split(folds, D, MODELS, log=log)
    log("gate V split")
    fixed = [(np.arange(n - N_HELD), np.arange(n - N_HELD, n))]
    res["gateV_split"], _ = evaluate_split(fixed, D, list(MODELS) + list(extra), extra, log=log)
    tr = fixed[0][0]
    res["gateV_split"]["transformers_on_training_contexts_in_sample"] = {
        m: dict(pooled=pooled(p[tr], D["r"][tr], D["ben"][tr]), within=within(p[tr], D["r"][tr], D["ben"][tr])) for m, p in extra.items()}
    assert "torch" not in sys.modules, "analyze must not import torch"
    res["cpu_sec_analyze"] = round(time.time() - T0, 1)
    dump(res, OUT)
    log(f"done {res['cpu_sec_analyze']}s -> {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("prep", "analyze"), required=True)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        print("refusing: set CUDA_VISIBLE_DEVICES=-1"); sys.exit(3)
    prep() if a.stage == "prep" else analyze()


if __name__ == "__main__":
    main()
