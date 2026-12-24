"""Changed-token selection for swap training, and the diagnostics that detect degenerate selections (review criticism 5).

delta (P, N): per pair, per token, the distance between the two members' pre-quantisation embeddings.

Locatello et al. 2020 midpoint rule: S = {i : delta_i > tau}, tau = (max + min) / 2, strict '>'.
  - It can never select every token: argmin delta is never above tau when the distances are finite and not all equal,
    and nothing is selected when all are equal. So "|S| = N" is unreachable and a guard on it never fires.
  - It can select N - 1 tokens (one small outlier) or 1 token (one large outlier), and is scale-invariant per pair.

Diagnostics (all per pair, summarised over pairs):
  size        |S|, its distribution (quantiles) and the share of pairs with |S| = 0, |S| > k_max
  n_eff       participation ratio (sum d)^2 / sum d^2 of delta: tokens "needed" for the change, independent of the threshold
  leak        share of the total change mass outside S (unintended change in token space)
  overlap     Jaccard index between the selected sets of two different intervention types (e.g. digit 0 vs digit 1
              bounces); a high overlap means one set of tokens absorbs every intervention (over-concentration)
  token_load  how often each token is selected across pairs; max share flags a "dump" token used by every intervention
Guard (pre-declared; replaces the unreachable |S| = N rule): a pair is degenerate if |S| = 0, or |S| > k_max with
k_max = N // 4, or leak > 0.5. Collapse flags (pre-declared): median overlap between intervention types > 0.8, or one
token selected in > 90% of pairs of every type.
"""
import numpy as np


def midpoint_select(delta):
    delta = np.asarray(delta, float)
    tau = 0.5 * (delta.max(-1, keepdims=True) + delta.min(-1, keepdims=True))
    return delta > tau


def topk_select(delta, k):
    """The fixed-budget alternative (Locatello's known-k variant): exactly k tokens per pair."""
    delta = np.asarray(delta, float)
    idx = np.argsort(-delta, -1)[..., :k]
    S = np.zeros_like(delta, bool)
    np.put_along_axis(S, idx, True, -1)
    return S


def n_eff(delta):
    d = np.asarray(delta, float)
    return d.sum(-1) ** 2 / np.maximum((d ** 2).sum(-1), 1e-30)


def leak(delta, S):
    d = np.asarray(delta, float)
    return (d * ~S).sum(-1) / np.maximum(d.sum(-1), 1e-30)


def jaccard(S1, S2):
    inter, union = (S1 & S2).sum(-1), (S1 | S2).sum(-1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def diagnostics(delta, S, kinds=None, k_max=None):
    delta, S = np.asarray(delta, float), np.asarray(S, bool)
    P, N = delta.shape
    k_max = N // 4 if k_max is None else k_max
    size, lk = S.sum(-1), leak(delta, S)
    degenerate = (size == 0) | (size > k_max) | (lk > 0.5)
    r = dict(n_pairs=int(P), n_tokens=int(N), k_max=int(k_max),
             size_quantiles={q: float(np.quantile(size, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
             share_empty=float((size == 0).mean()), share_over_kmax=float((size > k_max).mean()),
             n_eff_median=float(np.median(n_eff(delta))), leak_median=float(np.median(lk)),
             share_degenerate=float(degenerate.mean()))
    if kinds is not None:
        kinds = np.asarray(kinds)
        load = {}
        for k in np.unique(kinds):
            load[str(k)] = S[kinds == k].mean(0)
        r["max_token_load_per_kind"] = {k: float(v.max()) for k, v in load.items()}
        u = list(load)
        if len(u) >= 2:
            # overlap of the typical selected sets of two kinds (tokens selected in > 50% of that kind's pairs)
            a, b = load[u[0]] > 0.5, load[u[1]] > 0.5
            r["typical_set_jaccard"] = float(jaccard(a[None], b[None])[0])
        shared_dump = np.min(np.stack(list(load.values())), 0).max()  # the same token, heavily used by every kind
        r["max_shared_token_load"] = float(shared_dump)
        r["collapse_flag"] = bool(r.get("typical_set_jaccard", 0) > 0.8 or shared_dump > 0.9)
    return r
