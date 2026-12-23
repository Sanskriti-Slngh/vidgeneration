"""CPU tests for diag_lite.py on synthetic data (no project data needed)."""
import numpy as np

import diag_lite as L


def synth(n=400, seed=0, signal=1.0):
    rng = np.random.default_rng(seed)
    num = rng.normal(size=(n, 8, 4, 8))
    r = signal * num[..., 3] + 0.3 * rng.normal(size=(n, 8, 4)) - 0.5
    lens = [1, 8, 27]
    sel = np.stack([np.concatenate([[0], 1 + rng.choice(8, 3, replace=False), 9 + rng.choice(27, 4, replace=False)]) for _ in range(n)])
    level = np.searchsorted(np.cumsum([0] + lens[:-1]), sel, side="right") - 1
    cf = np.zeros((n, 8, 4, 4)); cf[..., 3] = num[..., 3]; cf[..., 1] = num[..., 1]
    return dict(num=num, level=level, gcell=sel, ncell=36, cf=cf, r=r, ben=r > 0.2, dm=-r, did=np.zeros_like(r), dval=np.zeros_like(r))


def test_features_level():
    lens = [1, 8, 27]
    sel = np.array([[0, 1, 5, 8, 9, 20, 30, 35]])
    stats = {k: np.arange(lens[k] * 4, dtype=np.float32).reshape(1, lens[k], 4) + 100 * k for k in range(3)}
    cf = np.zeros((1, 8, 4, 4))
    num, level, _ = L.build_features(cf, sel, stats, lens)
    assert level.tolist() == [[0, 1, 1, 1, 2, 2, 2, 2]]
    assert num[0, 3, 0, 4] == stats[1][0, 7, 0] and num[0, 7, 2, 4] == stats[2][0, 26, 0]


def test_models_learn_signal():
    D = synth()
    tr, te = np.arange(300), np.arange(300, 400)
    for m in L.MODELS:
        _, p = L.fit_predict(m, tr, te, D)
        a = L.within(p, D["r"][te], D["ben"][te])["spearman_ctx"][0]
        assert a > 0.8, (m, a)


def test_gbt_step_function():
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(3000, 3))
    y = (X[:, 1] > 0.5).astype(float)
    m = L.GBT("sq", rounds=100, lr=0.2, min_leaf=20).fit(X, y)
    assert np.abs(m.predict(X) - y).mean() < 0.05
    c = L.GBT("logistic", rounds=100, lr=0.2, min_leaf=20).fit(X, y)
    assert ((c.predict(X) > 0) == (y > 0.5)).mean() > 0.98


def test_selection_and_gate():
    D = synth(n=50)
    out = dict(r=D["r"], dm=D["dm"], did=D["did"], dval=D["dval"])
    refs = L.reference_policies(out, D["cf"], "S1")
    assert np.all(refs["no_edit"]["r"] == 0)
    assert np.allclose(refs["oracle_hindsight"]["r"], np.maximum(0, D["r"].reshape(50, -1).max(1)))
    assert np.allclose(refs["random_edit"]["r"], D["r"].reshape(50, -1).mean(1))
    assert np.allclose(L.realized(D["r"], -np.inf, out, "S1")["r"], D["r"].reshape(50, -1).max(1))
    neg = {k: (-np.abs(v) - 1 if k == "r" else v) for k, v in out.items()}
    assert L.pick_tau(np.random.default_rng(0).normal(size=(50, 8, 4)), neg, "S1") == np.inf    # all rewards negative -> never edit
    s2 = L.realized(D["r"], np.inf, out, "S2")
    assert np.all(s2["r"] == 0) and np.all(s2["edit"] == 0)
    s2o = L.reference_policies(out, D["cf"], "S2")["oracle_hindsight"]["r"]
    assert np.allclose(s2o, np.maximum(0, D["r"].max(-1)).mean(1))


def test_no_leak_in_evaluate():
    D = synth(n=80)
    perm = np.random.default_rng(0).permutation(80)
    folds = [(np.sort(np.setdiff1d(perm, f)), np.sort(f)) for f in np.array_split(perm, 4)]
    res, oof = L.evaluate_split(folds, D, ("size", "ridge"), log=lambda s: None)
    assert res["n_test_contexts"] == 80 and not np.isnan(oof["ridge"]).any()
    assert res["models"]["ridge"]["selection"]["S1"]["gated"]["r"][0] > 0




def test_linear_solvers_optimal():
    """Newton/IRLS solutions are stationary: tiny perturbations never lower the objective."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(2000, 5)); y = X @ np.array([1., -2, 0, .5, 3]) + rng.standard_t(2, 2000)
    f = L.fit_huber_linear(X, y, 1e-4)
    w0 = np.linalg.lstsq(L._aug(X), f(X), rcond=None)[0]
    def hub(w):
        d = np.abs(L._aug(X) @ w - y); return np.where(d <= 1, .5 * d * d, d - .5).mean() + 1e-4 * (w[:-1] ** 2).sum()
    for _ in range(20):
        assert hub(w0) <= hub(w0 + 1e-3 * rng.normal(size=6)) + 1e-12
    yb = (y > 0).astype(float)
    g = L.fit_logit_linear(X, yb, 1e-3)
    assert ((g(X) > 0) == (yb > 0)).mean() > 0.8


def test_analyze_is_torch_free():
    import sys
    assert "torch" not in sys.modules


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
