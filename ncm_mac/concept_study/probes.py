"""Q1: what does each level encode? Q3 (part): do the concept codes pin down which future happened? CPU ridge regressions. -> results/q1.json"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import CTX, HERE, ROOT, futures
from train_gen import load_tok

torch.set_num_threads(5)
CPU, rng = torch.device("cpu"), np.random.default_rng(0)
tok = load_tok(os.path.join(ROOT, "runs", "tok_joint"), CPU)
D = {s: np.load(os.path.join(HERE, "cache", s + ".npz")) for s in ("fit", "test")}
B = 1000  # bootstrap draws over test videos


@torch.no_grad()
def level_features(codes, k):
    """Reconstruction after the first k levels, flattened."""
    c = torch.from_numpy(codes.astype(np.int64)).split(tok.vq.lens, 1)[:k]
    n = len(codes)
    return torch.cat([tok.vq.cumulative([a[i:i + 250] for a in c])[-1].flatten(1) for i in range(0, n, 250)])


def grams(Fa, Fb):
    m = Fa.mean(0); Fa, Fb = Fa - m, Fb - m
    s = Fa.pow(2).sum(1).mean()
    K, Kt = torch.zeros(len(Fa), len(Fa), dtype=torch.double), torch.zeros(len(Fb), len(Fa), dtype=torch.double)
    for a, b in zip(Fa.split(8192, 1), Fb.split(8192, 1)):  # double precision, so that low-rank Gram matrices stay positive semidefinite
        a, b = a.double(), b.double(); K += a @ a.T; Kt += b @ a.T
    return K / s, Kt / s


def targets(s):
    d = D[s]
    p = d["pos"][:, CTX:].astype(np.float64).mean(2)  # mean position of the two digits, (n, 10, 2)
    f, _ = futures(d["before4"], 200, 11)
    inn = p - f.mean(3).mean(1)
    ident = np.zeros((len(p), 10)); ident[np.arange(len(p))[:, None], d["labels"]] = 1
    return dict(position=p.reshape(len(p), -1), velocity=np.diff(p, axis=1).reshape(len(p), -1), innovation=inn.reshape(len(p), -1), identity=ident)


Y = {s: targets(s) for s in D}
NAMES = list(Y["fit"]); cut = np.cumsum([0] + [Y["fit"][t].shape[1] for t in NAMES])
Yf, Yt = (torch.from_numpy(np.concatenate([Y[s][t] for t in NAMES], 1)) for s in ("fit", "test"))
tr, va = slice(0, 5000), slice(5000, 6000)
LAM = [10.0 ** e for e in np.arange(-5, 1.01, 0.5)]


def ident_recall(pred, true):
    top = pred.argsort(1, descending=True)[:, :2]
    return (true.gather(1, top).sum(1) / true.sum(1))


def per_video(name, pred, true, mean):
    if name == "identity":
        return ident_recall(pred, true), None
    return (pred - true).pow(2).sum(1), (true - mean).pow(2).sum(1)


def summarise(name, a, b):
    f = (lambda i: a[i].mean().item()) if b is None else (lambda i: (1 - a[i].sum() / b[i].sum()).item())
    n = len(a); boots = [f(torch.from_numpy(rng.integers(0, n, n))) for _ in range(B)]
    return [round(float(v), 4) for v in (f(torch.arange(n)), *np.percentile(boots, [2.5, 97.5]))]


def ridge(K, Kt):
    """Separate penalty per target group, chosen on fitting videos held back from the first fit; then refit on all 6,000."""
    m = Yf[tr].mean(0); ev, Q = torch.linalg.eigh(K[tr, tr]); P = Q.T @ (Yf[tr] - m)
    best = {}
    for lam in LAM:
        pv = K[va, tr] @ (Q @ (P / (ev + lam)[:, None])) + m
        for i, t in enumerate(NAMES):
            a, b = per_video(t, pv[:, cut[i]:cut[i + 1]], Yf[va][:, cut[i]:cut[i + 1]], m[cut[i]:cut[i + 1]])
            sc = a.mean().item() if b is None else (1 - a.sum() / b.sum()).item()
            if t not in best or sc > best[t][0]:
                best[t] = (sc, lam)
    m, out = Yf.mean(0), {}
    for lam in sorted({l for _, l in best.values()}):
        al = torch.cholesky_solve(Yf - m, torch.linalg.cholesky(K + lam * torch.eye(len(K), dtype=K.dtype)))
        pt = Kt @ al + m
        for i, t in enumerate(NAMES):
            if best[t][1] == lam:
                out[t] = summarise(t, *per_video(t, pt[:, cut[i]:cut[i + 1]], Yt[:, cut[i]:cut[i + 1]], m[cut[i]:cut[i + 1]]))
    return out


res, t0 = dict(columns="value, 95% low, 95% high", context_only=None, codes_only={}, context_and_codes={}), time.time()
cx = {s: torch.from_numpy(D[s]["ctx"].astype(np.float32)).flatten(1) for s in D}
Kc, Kct = grams(cx["fit"], cx["test"]); del cx
res["context_only"] = ridge(Kc, Kct); print("context only", res["context_only"], flush=True)
for k in range(1, 9):
    K, Kt = grams(level_features(D["fit"]["codes"], k), level_features(D["test"]["codes"], k))
    res["codes_only"][k] = ridge(K, Kt); res["context_and_codes"][k] = ridge(K + Kc, Kt + Kct)
    print(f"levels 0-{k - 1} ({round(time.time() - t0)} s) codes only", res["codes_only"][k], "\n    + context", res["context_and_codes"][k], flush=True)
perm = torch.from_numpy(rng.permutation(len(Yf))); Yf = Yf[perm]  # control: labels shuffled, all levels
res["shuffled_labels_all_levels"] = ridge(K, Kt); print("shuffled labels", res["shuffled_labels_all_levels"], flush=True)
json.dump(res, open(os.path.join(HERE, "results", "q1.json"), "w"), indent=1)
