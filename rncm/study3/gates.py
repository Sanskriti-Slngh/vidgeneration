"""Study 3 technical gates (PREREG_DRAFT.md section G). Every gate is a pure function of measured quantities. Each returns
a dict with `pass` (bool), the statistic, the threshold and the reason, so a gate decision can be logged verbatim. Unit
tests: tests/test_gates.py (CPU).

These gates decide whether a run is *eligible as evidence*. A failing run is reported as a technical failure, never as
evidence for or against a hypothesis. Gates never compare arms: comparability (reconstruction matching) is an analysis
covariate (PREREG_DRAFT.md section A3), not a gate.

G1  codebook usage, finite-sample aware: needs >= 8 V token draws per level, then live codes >= V/2 and Miller-Madow
    perplexity >= V/8. Draw protocol: dev2, first 2,048 videos, deterministic (argmin) encoding of every token position.
G2  reconstruction floor: full-code PSNR >= 20.0 dB; every nested prefix that the arm claims to decode beats the dataset
    mean-video PSNR by >= 1.0 dB; and not worse than the parent by more than 1.5 dB (one-sided).
G3  generator near-chance FLAG (not an exclusion): any level with forward-pattern CE > unigram code entropy - 0.75 nats.
    Margin calibrated on Study 2 (audit/calib_chance.py): it flags B_res (gain 0.61 nats) and no other Study 2 arm.
    Per-level gain does NOT separate poor from usable generators (B_flat 0.99 usable, A_T 1.49 poor), so G3 detects
    failed training only. A flagged run is retried once with a new generator seed. If the retry is also flagged, the
    run is KEPT in every analysis as a property of its arm, because generator failure may itself be an effect of the
    tokenizer factor under test.
G5  mask exposure: every mask a probe presents has exact training probability >= 1e-3 under the generator's training
    mask distribution, or is listed as explicitly trained.
G6  latent usage (Phase 3 latent controls): swapping the shared latent changes the first realization pass (mean token KL
    >= 0.05 nats) and carries event information (between-latent share >= 0.2); the naive-noise negative control must
    show KL < 0.01 nats, which validates the estimator.
G7  readout validity: bounce-outcome readout accuracy >= 0.90 and identity accuracy >= 0.95 on tokenizer
    reconstructions of simulator videos.
(G4, determinism and resume, and G8, sealed pools, reuse Study 2's tests and tools/splits.py.)
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

V_DEFAULT = 1024
MIN_DRAWS_PER_CODE = 8          # G1: n >= 8 V draws, so a live code with p >= 1/(8 V) is seen with prob >= 1 - e^-1
LIVE_FRACTION = 0.5             # G1: at least half the codebook alive
PPL_FRACTION = 0.125            # G1: Miller-Madow perplexity >= V / 8
PSNR_FLOOR_DB = 20.0            # G2 (lowest Study 1 / 2 tokenizer: A, 21.99 dB on dev2)
PREFIX_MARGIN_DB = 1.0          # G2
PARENT_MAX_DROP_DB = 1.5        # G2, one-sided (the Study 2 ambiguity resolved prospectively)
CHANCE_MARGIN_NATS = 0.75       # G3 (calibrated on Study 2: flags only B_res)
EXPOSURE_MIN = 1e-3             # G5
LATENT_KL_MIN, LATENT_SHARE_MIN, NAIVE_KL_MAX = 0.05, 0.2, 0.01   # G6
READOUT_EVENT_MIN, READOUT_ID_MIN = 0.90, 0.95                   # G7


def _res(ok, stat, thr, reason):
    return {"pass": bool(ok), "statistic": stat, "threshold": thr, "reason": reason}


# --------------------------------------------------------------------------------------------- G1: codebook usage
def expected_distinct(p, n):
    """E[number of distinct codes] in n iid draws from probabilities p (exact)."""
    p = np.asarray(p, float)
    p = p / p.sum()
    return float(np.sum(1.0 - np.exp(n * np.log1p(-np.clip(p, 0, 1 - 1e-15)))))


def var_distinct(p, n):
    """Var[number of distinct codes] in n iid draws (exact; indicator covariances)."""
    p = np.asarray(p, float)
    p = p / p.sum()
    q = np.exp(n * np.log1p(-np.clip(p, 0, 1 - 1e-15)))           # P(code unseen)
    pair = np.exp(n * np.log(np.clip(1 - p[:, None] - p[None, :], 1e-300, 1)))
    np.fill_diagonal(pair, q)
    return float(pair.sum() - q.sum() ** 2)


def zipf(V, s):
    w = 1.0 / np.arange(1, V + 1) ** s
    return w / w.sum()


def miller_madow_perplexity(counts):
    counts = np.asarray(counts, float)
    n = counts.sum()
    nz = counts[counts > 0]
    H = -(nz / n * np.log(nz / n)).sum() + (len(nz) - 1) / (2 * n)
    return float(math.exp(H))


def usage_gate(codes, V=V_DEFAULT):
    """codes: 1-D integer array of every token of one level over the protocol's videos (deterministic encoding)."""
    codes = np.asarray(codes).ravel()
    n = codes.size
    if n < MIN_DRAWS_PER_CODE * V:
        return _res(False, dict(n_draws=n), dict(min_draws=MIN_DRAWS_PER_CODE * V),
                    f"insufficient draws: {n} < {MIN_DRAWS_PER_CODE * V}; usage cannot be judged (protocol error, not a "
                    f"tokenizer failure)")
    counts = np.bincount(codes, minlength=V)
    live = int((counts > 0).sum())
    ppl = miller_madow_perplexity(counts)
    ok = live >= LIVE_FRACTION * V and ppl >= PPL_FRACTION * V
    return _res(ok, dict(n_draws=n, live=live, perplexity=ppl), dict(live=LIVE_FRACTION * V, perplexity=PPL_FRACTION * V),
                "pass" if ok else ("collapse: too few live codes" if live < LIVE_FRACTION * V else "collapse: low perplexity"))


def occupancy_table(V=V_DEFAULT, draws=(1024, 8192, 32768), laws=(("uniform", 0.0), ("zipf 0.5", 0.5), ("zipf 1.0", 1.0),
                                                                      ("zipf 1.5", 1.5))):
    """Finite-sample justification of G1: expected distinct codes (and sd) per usage law and number of draws, plus a
    half-collapsed codebook (512 live codes, uniform)."""
    rows = []
    for name, s in laws:
        p = zipf(V, s) if s > 0 else np.full(V, 1.0 / V)
        for n in draws:
            rows.append(dict(law=name, n=n, E_distinct=expected_distinct(p, n), sd=math.sqrt(max(var_distinct(p, n), 0)),
                             perplexity=float(np.exp(-(p * np.log(p)).sum()))))
    half = np.r_[np.full(V // 2, 2.0 / V), np.zeros(V // 2)]
    for n in draws:
        rows.append(dict(law="half collapsed (512 live, uniform)", n=n, E_distinct=expected_distinct(half[half > 0], n), sd=0.0,
                         perplexity=V / 2))
    return rows


# ----------------------------------------------------------------------------------------- G2: reconstruction floor
def recon_gate(psnr_full, psnr_parent=None, psnr_prefix=None, psnr_mean_video=None):
    """psnr_prefix: dict {prefix level: PSNR} for every prefix the arm claims to decode (nested-dropout arms)."""
    fails = []
    if psnr_full < PSNR_FLOOR_DB:
        fails.append(f"full PSNR {psnr_full:.2f} < floor {PSNR_FLOOR_DB}")
    if psnr_parent is not None and psnr_full < psnr_parent - PARENT_MAX_DROP_DB:
        fails.append(f"full PSNR {psnr_full:.2f} more than {PARENT_MAX_DROP_DB} dB below parent {psnr_parent:.2f}")
    if psnr_prefix:
        if psnr_mean_video is None:
            raise ValueError("prefix check needs the mean-video PSNR")
        for k, v in sorted(psnr_prefix.items()):
            if v < psnr_mean_video + PREFIX_MARGIN_DB:
                fails.append(f"prefix <= G{k} PSNR {v:.2f} < mean-video {psnr_mean_video:.2f} + {PREFIX_MARGIN_DB}")
    return _res(not fails, dict(full=psnr_full, parent=psnr_parent, prefix=psnr_prefix, mean_video=psnr_mean_video),
                dict(floor=PSNR_FLOOR_DB, parent_max_drop=PARENT_MAX_DROP_DB, prefix_margin=PREFIX_MARGIN_DB),
                "pass" if not fails else "; ".join(fails))


# ------------------------------------------------------------------------------------------ G3: near-chance generator
def unigram_entropy(codes, V=V_DEFAULT):
    c = np.bincount(np.asarray(codes).ravel(), minlength=V).astype(float)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log(p)).sum())


def chance_gate(ce_per_level, unigram_per_level):
    bad = [g for g, (ce, h) in enumerate(zip(ce_per_level, unigram_per_level)) if ce > h - CHANCE_MARGIN_NATS]
    return _res(not bad, dict(ce=list(ce_per_level), unigram=list(unigram_per_level)), dict(margin=CHANCE_MARGIN_NATS),
                "pass" if not bad else f"near-chance levels {bad}: FLAG (retry once with a new seed; if it repeats, keep the "
                                       f"run and analyse it as a property of the arm)")


# ------------------------------------------------------------------------------------------------ G5: mask exposure
def mask_exposure_gate(mask, trained=(), exposure_fn=None):
    """mask: (340,) bool (True = hidden). trained: list of (340,) bool patterns explicitly added to training at a stated
    rate. exposure_fn defaults to study3/audit/phase0_masks.exposure (models.train_masks)."""
    m = np.asarray(mask, bool)
    for t in trained:
        if np.array_equal(m, np.asarray(t, bool)):
            return _res(True, dict(explicitly_trained=True), dict(min_exposure=EXPOSURE_MIN), "explicitly trained pattern")
    if exposure_fn is None:
        sys.path.insert(0, os.path.join(HERE, "audit"))
        import torch
        from phase0_masks import exposure as _exp
        exposure_fn = lambda x: _exp(torch.as_tensor(x))["exact"]   # noqa: E731
    e = float(exposure_fn(m))
    return _res(e >= EXPOSURE_MIN, dict(exact_exposure=e), dict(min_exposure=EXPOSURE_MIN),
                "pass" if e >= EXPOSURE_MIN else "probe mask essentially never trained: train it explicitly or drop the probe")


# -------------------------------------------------------------------------------------------------- G6: latent usage
def latent_usage_gate(kl_swap, between_share, naive_kl=None):
    fails = []
    if kl_swap < LATENT_KL_MIN:
        fails.append(f"swap KL {kl_swap:.4f} < {LATENT_KL_MIN}: latent ignored")
    if between_share < LATENT_SHARE_MIN:
        fails.append(f"between-latent event share {between_share:.3f} < {LATENT_SHARE_MIN}")
    if naive_kl is not None and naive_kl >= NAIVE_KL_MAX:
        fails.append(f"negative control KL {naive_kl:.4f} >= {NAIVE_KL_MAX}: estimator invalid")
    return _res(not fails, dict(kl_swap=kl_swap, between_share=between_share, naive_kl=naive_kl),
                dict(kl=LATENT_KL_MIN, share=LATENT_SHARE_MIN, naive=NAIVE_KL_MAX), "pass" if not fails else "; ".join(fails))


# ---------------------------------------------------------------------------------------------------- G7: readouts
def readout_gate(event_acc, id_acc):
    ok = event_acc >= READOUT_EVENT_MIN and id_acc >= READOUT_ID_MIN
    return _res(ok, dict(event_acc=event_acc, id_acc=id_acc), dict(event=READOUT_EVENT_MIN, id=READOUT_ID_MIN),
                "pass" if ok else "readout too inaccurate to score events / identity")


# ------------------------------------------------------------------------------------ variance decomposition helper
def variance_decomposition(Y):
    """Y: (P prefixes, F completions, d) for ONE context. One-way random-effects ANOVA with unbiased components:
    sigma2_between = (MSB - MSW) / F (floored at 0), sigma2_within = MSW, summed over the d coordinates.
    Returns dict(between, within, share_between)."""
    Y = np.asarray(Y, float)
    P, F = Y.shape[:2]
    Y = Y.reshape(P, F, -1)
    m_p = Y.mean(1)
    grand = m_p.mean(0)
    msb = F * ((m_p - grand) ** 2).sum(0) / (P - 1)
    msw = ((Y - m_p[:, None]) ** 2).sum((0, 1)) / (P * (F - 1))
    sb = np.maximum((msb - msw) / F, 0).sum()
    sw = msw.sum()
    return dict(between=float(sb), within=float(sw), share_between=float(sb / (sb + sw)) if sb + sw > 0 else float("nan"))


def entropy_decomposition(E, n_classes, n_perm=200, seed=0):
    """E: (P, F) integer event outcomes for ONE context. H(E) = I(E; prefix) + H(E | prefix), plug-in with Miller-Madow.
    With F completions per prefix spread over many classes, the plug-in H(E | prefix) is strongly biased downward: a prefix
    with no influence appears to explain about 35% of the entropy at P = 16, F = 8, 36 classes (tests/test_gates.py). The
    information is therefore corrected by a permutation null: completions are shuffled across prefixes within the
    context, and I_corr = I_obs - mean(I_null), floored at 0. Returns H, H_cond, I_obs, I_null, I (corrected),
    share_between = I / H, and p_perm, the share of null I >= I_obs."""
    E = np.asarray(E)
    P, F = E.shape

    def H(x):
        c = np.bincount(x.ravel(), minlength=n_classes).astype(float)
        nz = c[c > 0]
        n = c.sum()
        return float(-(nz / n * np.log(nz / n)).sum() + (len(nz) - 1) / (2 * n))

    def I_of(x):
        return H(x) - float(np.mean([H(x[p]) for p in range(P)]))
    Ht = H(E)
    I_obs = I_of(E)
    rng = np.random.default_rng(seed)
    flat = E.ravel()
    null = np.array([I_of(rng.permutation(flat).reshape(P, F)) for _ in range(n_perm)])
    I = max(I_obs - float(null.mean()), 0.0)
    return dict(H=Ht, H_cond=Ht - I_obs, I_obs=I_obs, I_null=float(null.mean()), I=I,
                share_between=I / Ht if Ht > 0 else float("nan"), p_perm=float((null >= I_obs).mean()))
