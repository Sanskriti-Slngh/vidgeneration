"""Study 3 Phase 0 audit (CPU only, no checkpoints, no pools): training exposure of the exact masks that Study 2's D1,
H9 and CI_fine code presented to the generators.

Method
  1. Instrument the *actual* Study 2 samplers (csampler.CSampler / regenerate, h9_ci.h9_run / round_sets, the CI_fine
     conditionals of h9_ci.ci_stage) with a recording stand-in for the generator: it records every (mask, drawn
     positions) pair the sampler presents and returns zero logits. Nothing else in the sampler is changed.
  2. For each recorded pattern compute, analytically, its probability under models.train_masks (the training mask
     distribution of every Study 1 / Study 2 generator except B_fine):
       exact      P(train mask == this exact 340-bit pattern)
       signature  P(train mask has the same hidden count in every group)   [the quantity s2_analyze.mask_freqs measured]
     and the expected number of training draws with that pattern (480k draws for Study 1 generators, 240k for the
     Study 2 240k generators; the loss is on every hidden position, so each such draw trains every target position).
  3. Check the analytic signature probabilities against Monte Carlo of the real models.train_masks (10^6 draws).
  4. Neighbourhood exposure: P(training mask whose per-group hidden fraction is within 0.125 of the pattern's in every
     group), Monte Carlo, as a softer notion of "near the training distribution".

Output: results/s3/phase0/mask_exposure.json. Usage (CPU):
  CUDA_VISIBLE_DEVICES=-1 venv python rncm/study3/audit/phase0_masks.py
"""
import json, math, os, sys, warnings
from collections import OrderedDict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RNCM = os.path.dirname(os.path.dirname(HERE))
S2 = os.path.join(RNCM, "study2")
for p in (RNCM, os.path.join(RNCM, "tools"), S2):
    if p not in sys.path:
        sys.path.insert(0, p)
warnings.filterwarnings("ignore", message=".*CUDA is not available.*")
warnings.filterwarnings("ignore", message=".*autocast.*")
import models as Mo  # noqa: E402
import csampler  # noqa: E402
from csampler import CSampler, regenerate  # noqa: E402
import h9_ci  # noqa: E402
h9_ci.dev = torch.device("cpu")   # module global used inside h9_run; the audit runs the stand-in on the CPU

OUT = os.path.join(RNCM, "results", "s3", "phase0")
os.makedirs(OUT, exist_ok=True)
G = Mo.GROUPS
NT = Mo.N_TOK
GID = Mo.GROUP_OF
cpu = torch.device("cpu")
N_DRAWS = {"Study 1 generators (480k videos)": 480_000, "Study 2 240k generators": 240_000}
P_KIND = (0.5, 0.35, 0.15)   # forward, any-order, single group (models.train_masks)


# ------------------------------------------------------------------------------------------------ recording sampler
class RecordingGen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.log = []

    def forward(self, ctx, codes, mask):
        self.log.append(dict(mask=mask.clone().cpu(), drawn=None))
        return torch.zeros(codes.shape[0], NT, Mo.VOCAB)


_orig_draw = CSampler.gumbel_draw


def _rec_draw(self, lg, sel, a, b):
    if isinstance(self.gen, RecordingGen) and self.gen.log and self.gen.log[-1]["drawn"] is None:
        self.gen.log[-1]["drawn"] = sel.clone().cpu()
    return _orig_draw(self, lg, sel, a, b)


CSampler.gumbel_draw = _rec_draw


# ---------------------------------------------------------------------------------------------- analytic exposures
def p_cc(n, h):
    """P(models.cosine_count(n, u) == h), u ~ U(0, 1): count = min(max(ceil(cos(u pi / 2) n), 1), n)."""
    if h < 1 or h > n:
        return 0.0
    lo = (h - 1) / n
    hi = h / n
    # ceil(c n) == h  <=>  (h-1)/n < c <= h/n ; c = cos(u pi/2) <=> u = (2/pi) acos(c); h = 1 also absorbs c <= 0 (none)
    return (2 / math.pi) * (math.acos(lo) - math.acos(hi))


def log_comb(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def exposure(mask):
    """mask: (340,) bool. -> dict(exact, signature, by_kind) probabilities under models.train_masks."""
    h = [int(mask[GID == g].sum()) for g in range(4)]
    tot = sum(h)
    full = [h[g] == G[g] for g in range(4)]
    none = [h[g] == 0 for g in range(4)]
    ex = dict(forward=0.0, any_order=0.0, single=0.0)
    sig = dict(forward=0.0, any_order=0.0, single=0.0)
    for g in range(4):
        # forward: groups < g visible, group g has cosine_count hidden (uniform subset), groups > g hidden
        if all(none[:g]) and all(full[g + 1:]) and h[g] >= 1:
            pg = 0.25 * p_cc(G[g], h[g])
            sig["forward"] += P_KIND[0] * pg
            ex["forward"] += P_KIND[0] * pg * math.exp(-log_comb(G[g], h[g]))
        # single group: only group g hidden (cosine_count of it)
        if all(none[j] for j in range(4) if j != g) and h[g] >= 1:
            pg = 0.25 * p_cc(G[g], h[g])
            sig["single"] += P_KIND[2] * pg
            ex["single"] += P_KIND[2] * pg * math.exp(-log_comb(G[g], h[g]))
    if tot >= 1:   # any-order: a uniform subset of cosine_count(340) positions
        pa = p_cc(NT, tot)
        if pa > 0:
            l_sig = sum(log_comb(G[g], h[g]) for g in range(4)) - log_comb(NT, tot)
            sig["any_order"] = P_KIND[1] * pa * math.exp(l_sig)
            ex["any_order"] = P_KIND[1] * pa * math.exp(-log_comb(NT, tot))
            # log10 kept separately: the exact any-order term underflows for large subsets
            ex["any_order_log10"] = (math.log10(P_KIND[1] * pa) - log_comb(NT, tot) / math.log(10))
    return dict(hidden_per_group=h, exact=ex["forward"] + ex["any_order"] + ex["single"],
                exact_any_order_log10=ex.get("any_order_log10"),
                signature=sig["forward"] + sig["any_order"] + sig["single"],
                signature_by_kind=sig)


# ------------------------------------------------------------------------------------------------- Monte Carlo check
def mc(n=1_000_000, batch=50_000, seed=0, patterns=()):
    """signature frequencies of the real models.train_masks, plus neighbourhood mass for each pattern."""
    torch.manual_seed(seed)
    sig_counts = {}
    nb = np.zeros(len(patterns))
    frac_p = np.array([[h / G[g] for g, h in enumerate(p)] for p in patterns]) if patterns else None
    tot = 0
    for _ in range(n // batch):
        m, _ = Mo.train_masks(batch, cpu)
        hc = torch.stack([m[:, GID == g].sum(1) for g in range(4)], 1).numpy()
        tot += len(m)
        keys, cnt = np.unique(hc, axis=0, return_counts=True)
        for k, c in zip(map(tuple, keys), cnt):
            sig_counts[k] = sig_counts.get(k, 0) + int(c)
        if patterns:
            fr = hc / np.array(G)[None]
            nb += (np.abs(fr[None] - frac_p[:, None]) <= 0.125 + 1e-9).all(-1).sum(1)
    return {k: v / tot for k, v in sig_counts.items()}, (nb / tot if patterns else None), tot


# ------------------------------------------------------------------------------------------------------ the record
def record_all():
    B = 2
    ids = torch.arange(B)
    ctx = torch.zeros(B, 64, 5, 8, 8)
    codes0 = torch.randint(0, Mo.VOCAB, (B, NT), generator=torch.Generator().manual_seed(1))
    codes1 = torch.randint(0, Mo.VOCAB, (B, NT), generator=torch.Generator().manual_seed(2))
    rec = OrderedDict()

    def run(name, fn):
        g = RecordingGen()
        fn(g)
        rec[name] = [dict(mask=e["mask"][0], drawn=None if e["drawn"] is None else e["drawn"][0]) for e in g.log]

    # forward draft, s = 1 (every D1 / H9 draft, the D1 'gen' condition)
    run("draft fwd1 (D1 'gen', H9 / CI_fine draft)", lambda g: CSampler(g, ctx, ids, 0).forward(1))
    # forward s = 2 (the fwd2 sampler of the generator-quality screens)
    run("draft fwd2 (screens)", lambda g: CSampler(g, ctx, ids, 0).forward(2))
    # D1: regenerate with prefix visible (oracle / other / random / altvalid / crand / cnat / cdraft), C3 and C2
    for k in (0, 1, 2):
        dep = tuple(range(k + 1, 4))
        run(f"D1 k={k} C3 prefix visible (oracle/other/random/altvalid)",
            lambda g, k=k, dep=dep: regenerate(g, ctx, ids, 0, codes0, k, dep, codes1))
        run(f"D1 k={k} C3 masked (hide_prefix)",
            lambda g, k=k, dep=dep: regenerate(g, ctx, ids, 0, codes1, k, dep, codes1, hide_prefix=True))
        if k < 2:
            run(f"D1 k={k} C2 prefix visible", lambda g, k=k: regenerate(g, ctx, ids, 0, codes0, k, (3,), codes1))
            run(f"D1 k={k} C2 masked (hide_prefix)",
                lambda g, k=k: regenerate(g, ctx, ids, 0, codes1, k, (3,), codes1, hide_prefix=True))
    # D1 token-level KL conditionals (first_level_probs), k = 1
    hide1 = (GID <= 1)[None].expand(B, -1)
    run("D1 tokenKL k=1 first dependent level G2, prefix visible", lambda g: CSampler(g, ctx, ids, 0).first_level_probs(codes0, 2))
    run("D1 tokenKL k=1 first dependent level G2, masked", lambda g: CSampler(g, ctx, ids, 0).first_level_probs(codes0, 2, hide1))
    run("D1 tokenKL k=1 G3 (C2 conditional), masked", lambda g: CSampler(g, ctx, ids, 0).first_level_probs(codes0, 3, hide1))
    # COV masked items (dev2, k = 1): the same regenerate call as above, s = 1
    # H9: one round of each mode / variant (rounds differ only in which positions; signatures are identical)
    for variant in ("full", "eighth"):
        for mode in ("feedback", "blind"):
            def f(g, variant=variant, mode=mode):
                g.log = []
                h9_ci.h9_run(g, ctx, ids, 41_001, codes0.clone(), variant, mode)
            run(f"H9 {variant} {mode} (8 rounds x 2 passes)", f)
    # CI_fine conditionals (h9_ci.ci_stage): position i hidden, with ("hid") or without ("full") G2 u G3 hidden
    for i_name, i in (("G0 token", 0), ("G1 token", Mo.OFFS[1])):
        for vis in ("full", "hid"):
            m = torch.zeros(NT, dtype=torch.bool)
            m[i] = True
            if vis == "hid":
                m |= GID >= 2
            d = torch.zeros(NT, dtype=torch.bool)
            d[i] = True
            rec[f"CI_fine {i_name}, fine {'visible' if vis == 'full' else 'hidden'}"] = [dict(mask=m, drawn=d)]
    return rec


def describe(mask):
    h = [int(mask[GID == g].sum()) for g in range(4)]
    return "/".join("H" if h[g] == G[g] else "v" if h[g] == 0 else f"{h[g]}h" for g in range(4))


def main():
    rec = record_all()
    rows, patterns = [], []
    for name, passes in rec.items():
        for j, e in enumerate(passes):
            ex = exposure(e["mask"])
            tgt = None if e["drawn"] is None else [int(e["drawn"][GID == g].sum()) for g in range(4)]
            rows.append(dict(condition=name, call=j + 1, pattern=describe(e["mask"]), targets_per_group=tgt, **ex,
                             expected_training_draws={k: ex["exact"] * v for k, v in N_DRAWS.items()},
                             expected_training_draws_signature={k: ex["signature"] * v for k, v in N_DRAWS.items()}))
            patterns.append(tuple(ex["hidden_per_group"]))
    uniq = sorted(set(patterns))
    sig_mc, nb, tot = mc(patterns=uniq)
    nbm = dict(zip(uniq, nb))
    for r in rows:
        k = tuple(r["hidden_per_group"])
        r["signature_mc"] = sig_mc.get(k, 0.0)
        r["neighbourhood_mc_0.125"] = float(nbm[k])
    # analytic vs Monte Carlo agreement over all signatures with analytic mass >= 1e-3
    check = []
    for k in uniq:
        m = torch.zeros(NT, dtype=torch.bool)
        for g in range(4):
            m[Mo.OFFS[g]:Mo.OFFS[g] + k[g]] = True
        a = exposure(m)["signature"]
        s = sig_mc.get(k, 0.0)
        se = math.sqrt(max(a * (1 - a), 1e-12) / tot)
        check.append(dict(signature=list(k), analytic=a, mc=s, z=(s - a) / se))
    out = dict(
        note="Masks recorded from the actual Study 2 sampler code (csampler, h9_ci) with a recording stand-in generator; "
             "exposure under models.train_masks. 'pattern' per group: H = fully hidden, v = fully visible, nh = n hidden.",
        mc_draws=tot, rows=rows, analytic_vs_mc=check,
        max_abs_z=max(abs(c["z"]) for c in check),
        study2_reported_family="'D1 masked k=1: levels <=1 hidden while level 2 partly visible' = 0.001619 vs "
                               "'D1 generate level 2, later passes' = 0.110703 (s2_analyze.mask_freqs)")
    json.dump(out, open(os.path.join(OUT, "mask_exposure.json"), "w", encoding="utf-8"), indent=1, default=float)
    # compact table
    seen = set()
    for r in rows:
        key = (r["condition"], r["pattern"], str(r["targets_per_group"]))
        if key in seen:
            continue
        seen.add(key)
        print(f"{r['condition'][:62]:62s} call {r['call']:2d} {r['pattern']:16s} tgt {str(r['targets_per_group']):18s} "
              f"exact {r['exact']:.3e} sig {r['signature']:.3e} mc {r['signature_mc']:.3e} nb {r['neighbourhood_mc_0.125']:.3e}")
    print("max |z| analytic vs MC:", out["max_abs_z"])


if __name__ == "__main__":
    main()
