"""Study 3 technical gates (PREREG.md section G). Every gate is a pure function of measured quantities. Each returns a
dict with `pass` (bool), the statistic, the threshold and the reason, so a gate decision can be logged verbatim. Unit
tests: tests/test_gates.py (CPU).

These gates decide whether a measurement or a run is *technically valid*. A failing run is reported as a technical
failure, never as evidence for or against a hypothesis. Gates never compare arms, and (review 2, criticism 4) no gate
tests a quantity that a hypothesis is about: event coordination, coverage, calibration and precision are results.

Input validation (review 2, criticism 3): every gate raises GateInputError on non-finite numbers, values outside their
range, empty measurements, mismatched lengths or undefined quantities. `decide(gate, *args)` turns a refusal into a
logged failure ("invalid input: ..."), so an undefined measurement can never pass.

G1  codebook usage, finite-sample aware: needs >= 8 V token draws per level, then live codes >= V/2 and Miller-Madow
    perplexity >= V/8. Draw protocol: dev2, first 2,048 videos, deterministic (argmin) encoding of every token position.
G2  reconstruction floor: full-code PSNR >= 20.0 dB; every nested prefix that the arm claims to decode beats the dataset
    mean-video PSNR by >= 1.0 dB; and not worse than the parent by more than 1.5 dB (one-sided).
G3  generator near-chance FLAG (diagnostic, never an exclusion): any level with forward-pattern CE > unigram code entropy
    - 0.75 nats. Calibrated on Study 2 (audit/calib_chance.py): it flags B_res and no other Study 2 arm.
G5  mask exposure, for PRIMARY comparisons only: every mask a primary probe presents has exact training probability
    >= 1e-3 under the generator's training mask distribution, or is explicitly trained. Out-of-distribution
    diagnostics (H3-4's masked condition on G-HIER) are exempt by declaration and labelled OOD.
G6  conditioning pathway (Phase 3 shared-variable arms; technical only, review 2):
      sensitivity  swapping S changes the first realization pass: mean token KL >= 0.05 nats (G-LAT, G-NOISE)
      information  G-LAT only: teacher-forced CE of R given the POSTERIOR latent of the true video is lower than given
                   another context's latent by >= 0.05 nats per token (the encoder-decoder pathway carries information)
      estimator    G-NOISE-naive (trained with S independent of the target) shows KL < 0.01 nats: the KL estimator does
                   not report use where none was trained
    An arm failing G6 stays in every comparison, labelled "pathway not functioning"; a recovery run, if any, is a
    separate arm reported separately.
G7  readout validity: on tokenizer reconstructions of simulator videos, bounce-event accuracy >= 0.90 and identity
    accuracy >= 0.95 (n >= 200 each); on degraded videos (simevents.degrade), false-valid rate <= 0.10 for every
    invalid-by-construction degradation and accuracy >= 0.80 for every legal degradation.
(G4, determinism and resume, and G8, sealed pools, reuse Study 2's tests and tools/splits.py.)
"""
import math
import numbers
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

V_DEFAULT = 1024
N_LEVELS = 4
MIN_DRAWS_PER_CODE = 8          # G1: n >= 8 V draws, so a live code with p >= 1/(8 V) is seen with prob >= 1 - e^-1
LIVE_FRACTION = 0.5             # G1: at least half the codebook alive
PPL_FRACTION = 0.125            # G1: Miller-Madow perplexity >= V / 8
PSNR_FLOOR_DB = 20.0            # G2 (lowest Study 1 / 2 tokenizer: A, 21.99 dB on dev2)
PREFIX_MARGIN_DB = 1.0          # G2
PARENT_MAX_DROP_DB = 1.5        # G2, one-sided
PSNR_RANGE = (0.0, 100.0)       # G2 input range (dB); 100 dB = MSE 1e-10, the clamp of every PSNR in this repository
CHANCE_MARGIN_NATS = 0.75       # G3
EXPOSURE_MIN = 1e-3             # G5
PATHWAY_KL_MIN, POSTERIOR_GAIN_MIN, NAIVE_KL_MAX = 0.05, 0.05, 0.01   # G6
READOUT_EVENT_MIN, READOUT_ID_MIN, READOUT_MIN_N = 0.90, 0.95, 200     # G7
DEGRADED_FALSE_VALID_MAX, DEGRADED_LEGAL_ACC_MIN = 0.10, 0.80        # G7


class GateInputError(ValueError):
    pass


def _res(ok, stat, thr, reason):
    return {"pass": bool(ok), "statistic": stat, "threshold": thr, "reason": reason}


def decide(gate, *args, **kw):
    """Run a gate; a refused (invalid) input becomes a failed decision with the refusal as its reason."""
    try:
        return gate(*args, **kw)
    except GateInputError as e:
        return _res(False, dict(args=[repr(a)[:200] for a in args], kw={k: repr(v)[:200] for k, v in kw.items()}), None,
                    f"invalid input: {e}")


def _num(x, name, lo=-math.inf, hi=math.inf):
    if isinstance(x, (bool, np.bool_, str, bytes)) or x is None:
        raise GateInputError(f"{name} is not a number: {x!r}")
    if not isinstance(x, (numbers.Real, np.floating, np.integer)):
        try:
            a = np.asarray(x)
            if a.size != 1 or a.dtype.kind not in "iuf":
                raise TypeError
            x = float(a.item())
        except Exception as e:  # noqa: BLE001
            raise GateInputError(f"{name} is not a number: {x!r}") from e
    x = float(x)
    if not math.isfinite(x):
        raise GateInputError(f"{name} is not finite: {x}")
    if not lo <= x <= hi:
        raise GateInputError(f"{name} = {x} outside [{lo}, {hi}]")
    return x


def _vec(x, name, n=None, lo=-math.inf, hi=math.inf):
    a = np.asarray(x, dtype=float).ravel()
    if a.size == 0:
        raise GateInputError(f"{name} is empty")
    if n is not None and a.size != n:
        raise GateInputError(f"{name} has length {a.size}, expected {n}")
    if not np.isfinite(a).all():
        raise GateInputError(f"{name} contains non-finite values")
    if (a < lo).any() or (a > hi).any():
        raise GateInputError(f"{name} outside [{lo}, {hi}]")
    return a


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
    if n <= 0:
        raise GateInputError("no draws")
    nz = counts[counts > 0]
    H = -(nz / n * np.log(nz / n)).sum() + (len(nz) - 1) / (2 * n)
    return float(math.exp(H))


def usage_gate(codes, V=V_DEFAULT):
    """codes: 1-D integer array of every token of one level over the protocol's videos (deterministic encoding)."""
    codes = np.asarray(codes).ravel()
    if codes.size == 0:
        raise GateInputError("no codes")
    if not np.issubdtype(codes.dtype, np.integer):
        raise GateInputError(f"codes must be integers, got {codes.dtype}")
    if codes.min() < 0 or codes.max() >= V:
        raise GateInputError(f"codes outside [0, {V})")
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
    psnr_full = _num(psnr_full, "psnr_full", *PSNR_RANGE)
    if psnr_parent is not None:
        psnr_parent = _num(psnr_parent, "psnr_parent", *PSNR_RANGE)
    if psnr_prefix is not None:
        if not isinstance(psnr_prefix, dict) or not psnr_prefix:
            raise GateInputError("psnr_prefix must be a non-empty dict {level: PSNR}")
        for k in psnr_prefix:
            if not isinstance(k, (int, np.integer)) or not 0 <= int(k) < N_LEVELS:
                raise GateInputError(f"prefix level {k!r} invalid")
        psnr_prefix = {int(k): _num(v, f"psnr_prefix[{k}]", *PSNR_RANGE) for k, v in psnr_prefix.items()}
        if psnr_mean_video is None:
            raise GateInputError("prefix check needs the mean-video PSNR")
        psnr_mean_video = _num(psnr_mean_video, "psnr_mean_video", *PSNR_RANGE)
    fails = []
    if psnr_full < PSNR_FLOOR_DB:
        fails.append(f"full PSNR {psnr_full:.2f} < floor {PSNR_FLOOR_DB}")
    if psnr_parent is not None and psnr_full < psnr_parent - PARENT_MAX_DROP_DB:
        fails.append(f"full PSNR {psnr_full:.2f} more than {PARENT_MAX_DROP_DB} dB below parent {psnr_parent:.2f}")
    if psnr_prefix:
        for k, v in sorted(psnr_prefix.items()):
            if v < psnr_mean_video + PREFIX_MARGIN_DB:
                fails.append(f"prefix <= G{k} PSNR {v:.2f} < mean-video {psnr_mean_video:.2f} + {PREFIX_MARGIN_DB}")
    return _res(not fails, dict(full=psnr_full, parent=psnr_parent, prefix=psnr_prefix, mean_video=psnr_mean_video),
                dict(floor=PSNR_FLOOR_DB, parent_max_drop=PARENT_MAX_DROP_DB, prefix_margin=PREFIX_MARGIN_DB),
                "pass" if not fails else "; ".join(fails))


# ------------------------------------------------------------------------------------------ G3: near-chance generator
def unigram_entropy(codes, V=V_DEFAULT):
    codes = np.asarray(codes).ravel()
    if codes.size == 0 or not np.issubdtype(codes.dtype, np.integer) or codes.min() < 0 or codes.max() >= V:
        raise GateInputError("codes must be a non-empty integer array in [0, V)")
    c = np.bincount(codes, minlength=V).astype(float)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log(p)).sum())


def chance_gate(ce_per_level, unigram_per_level, V=V_DEFAULT):
    ce = _vec(ce_per_level, "ce_per_level", N_LEVELS, 0.0, 50.0)
    h = _vec(unigram_per_level, "unigram_per_level", N_LEVELS, 0.0, math.log(V) + 1e-9)
    bad = [g for g in range(N_LEVELS) if ce[g] > h[g] - CHANCE_MARGIN_NATS]
    return _res(not bad, dict(ce=ce.tolist(), unigram=h.tolist()), dict(margin=CHANCE_MARGIN_NATS),
                "pass" if not bad else f"near-chance levels {bad}: FLAG (diagnostic; the run is kept in every analysis)")


# ------------------------------------------------------------------------------------------------ G5: mask exposure
def mask_exposure_gate(mask, trained=(), exposure_fn=None, ood_diagnostic=False):
    """mask: (340,) bool (True = hidden). trained: (340,) bool patterns explicitly added to training at a stated rate.
    ood_diagnostic: the probe is a declared out-of-distribution diagnostic (H3-4 on G-HIER): not gated, labelled OOD."""
    m = np.asarray(mask)
    if m.shape != (340,) or m.dtype != bool:
        raise GateInputError(f"mask must be (340,) bool, got {m.shape} {m.dtype}")
    for t in trained:
        t = np.asarray(t)
        if t.shape != (340,) or t.dtype != bool:
            raise GateInputError("trained patterns must be (340,) bool")
        if np.array_equal(m, t):
            return _res(True, dict(explicitly_trained=True), dict(min_exposure=EXPOSURE_MIN), "explicitly trained pattern")
    if exposure_fn is None:
        sys.path.insert(0, os.path.join(HERE, "audit"))
        import torch
        from phase0_masks import exposure as _exp
        exposure_fn = lambda x: _exp(torch.as_tensor(x))["exact"]   # noqa: E731
    e = _num(exposure_fn(m), "exposure", 0.0, 1.0)
    if ood_diagnostic:
        return _res(True, dict(exact_exposure=e, ood=e < EXPOSURE_MIN), dict(min_exposure=EXPOSURE_MIN),
                    "declared OOD diagnostic: not a primary comparison" + (" (mask essentially never trained)" if e < EXPOSURE_MIN else ""))
    return _res(e >= EXPOSURE_MIN, dict(exact_exposure=e), dict(min_exposure=EXPOSURE_MIN),
                "pass" if e >= EXPOSURE_MIN else "probe mask essentially never trained: train it explicitly or drop the probe")


# ---------------------------------------------------------------------------------------- G6: conditioning pathway
def pathway_gate(kl_swap, posterior_gain=None, naive_kl=None):
    """kl_swap: mean token KL (nats) of the first realization pass between two S values, same context (>= 0).
    posterior_gain: G-LAT only, CE(R | other context's latent) - CE(R | own posterior latent), nats per token.
    naive_kl: kl_swap of G-NOISE-naive, if available (validates the KL estimator)."""
    kl_swap = _num(kl_swap, "kl_swap", 0.0, 50.0)
    if posterior_gain is not None:
        posterior_gain = _num(posterior_gain, "posterior_gain", -50.0, 50.0)
    if naive_kl is not None:
        naive_kl = _num(naive_kl, "naive_kl", 0.0, 50.0)
    fails = []
    if kl_swap < PATHWAY_KL_MIN:
        fails.append(f"swap KL {kl_swap:.4f} < {PATHWAY_KL_MIN}: S does not reach the realization")
    if posterior_gain is not None and posterior_gain < POSTERIOR_GAIN_MIN:
        fails.append(f"posterior-latent CE gain {posterior_gain:.4f} < {POSTERIOR_GAIN_MIN}: latent carries no information")
    if naive_kl is not None and naive_kl >= NAIVE_KL_MAX:
        fails.append(f"negative control KL {naive_kl:.4f} >= {NAIVE_KL_MAX}: KL estimator invalid")
    return _res(not fails, dict(kl_swap=kl_swap, posterior_gain=posterior_gain, naive_kl=naive_kl),
                dict(kl=PATHWAY_KL_MIN, posterior_gain=POSTERIOR_GAIN_MIN, naive=NAIVE_KL_MAX),
                "pass" if not fails else "; ".join(fails) + " (arm kept in every comparison, labelled)")


def naive_control_gate(naive_kl):
    naive_kl = _num(naive_kl, "naive_kl", 0.0, 50.0)
    return _res(naive_kl < NAIVE_KL_MAX, dict(naive_kl=naive_kl), dict(naive=NAIVE_KL_MAX),
                "pass" if naive_kl < NAIVE_KL_MAX else "negative control uses independent noise: KL estimator invalid")


# ---------------------------------------------------------------------------------------------------- G7: readouts
def readout_gate(event_acc, id_acc, n_event, n_id, degraded=None):
    """event_acc / id_acc in [0, 1] on n_event / n_id reconstruction items (each >= READOUT_MIN_N).
    degraded: {name: dict(kind='invalid', false_valid=x, n=..) | dict(kind='legal', acc=x, n=..)}, simevents.degrade."""
    event_acc = _num(event_acc, "event_acc", 0.0, 1.0)
    id_acc = _num(id_acc, "id_acc", 0.0, 1.0)
    n_event = int(_num(n_event, "n_event", 0, 1e9))
    n_id = int(_num(n_id, "n_id", 0, 1e9))
    if n_event < READOUT_MIN_N or n_id < READOUT_MIN_N:
        raise GateInputError(f"too few readout items ({n_event}, {n_id} < {READOUT_MIN_N})")
    fails = []
    if event_acc < READOUT_EVENT_MIN:
        fails.append(f"event accuracy {event_acc:.3f} < {READOUT_EVENT_MIN}")
    if id_acc < READOUT_ID_MIN:
        fails.append(f"identity accuracy {id_acc:.3f} < {READOUT_ID_MIN}")
    stat = dict(event_acc=event_acc, id_acc=id_acc, n_event=n_event, n_id=n_id)
    if degraded is not None:
        if not degraded:
            raise GateInputError("degraded results empty")
        stat["degraded"] = {}
        for name, d in degraded.items():
            n = int(_num(d.get("n"), f"degraded[{name}].n", 1, 1e9))
            if d.get("kind") == "invalid":
                fv = _num(d.get("false_valid"), f"degraded[{name}].false_valid", 0.0, 1.0)
                stat["degraded"][name] = dict(kind="invalid", false_valid=fv, n=n)
                if fv > DEGRADED_FALSE_VALID_MAX:
                    fails.append(f"{name}: false-valid rate {fv:.3f} > {DEGRADED_FALSE_VALID_MAX}")
            elif d.get("kind") == "legal":
                acc = _num(d.get("acc"), f"degraded[{name}].acc", 0.0, 1.0)
                stat["degraded"][name] = dict(kind="legal", acc=acc, n=n)
                if acc < DEGRADED_LEGAL_ACC_MIN:
                    fails.append(f"{name}: accuracy {acc:.3f} < {DEGRADED_LEGAL_ACC_MIN}")
            else:
                raise GateInputError(f"degraded[{name}] kind must be 'invalid' or 'legal'")
    return _res(not fails, stat, dict(event=READOUT_EVENT_MIN, id=READOUT_ID_MIN, false_valid=DEGRADED_FALSE_VALID_MAX,
                                      legal_acc=DEGRADED_LEGAL_ACC_MIN),
                "pass" if not fails else "; ".join(fails) + " -> event metrics not computed for that arm")


# ------------------------------------------------------------------------------------ variance decomposition helper
def variance_components(Y):
    """Y: (P prefixes, F completions, d) for ONE context, finite. One-way random-effects ANOVA, unbiased components summed
    over the d coordinates: between = (MSB - MSW) / F (NOT floored, so contexts pool without bias), within = MSW.
    Pool contexts by averaging components (variance_share)."""
    Y = np.asarray(Y, float)
    if Y.ndim < 2 or Y.shape[0] < 2 or Y.shape[1] < 2:
        raise GateInputError(f"Y must be (P >= 2, F >= 2, ...), got {Y.shape}")
    if not np.isfinite(Y).all():
        raise GateInputError("Y contains non-finite values")
    P, F = Y.shape[:2]
    Y = Y.reshape(P, F, -1)
    m_p = Y.mean(1)
    grand = m_p.mean(0)
    msb = F * ((m_p - grand) ** 2).sum(0) / (P - 1)
    msw = ((Y - m_p[:, None]) ** 2).sum((0, 1)) / (P * (F - 1))
    return dict(between=float(((msb - msw) / F).sum()), within=float(msw.sum()))


def variance_share(comps):
    """pooled between-prefix share over contexts: mean between / (mean between + mean within); nan if undefined."""
    if not comps:
        raise GateInputError("no contexts")
    b = float(np.mean([c["between"] for c in comps]))
    w = float(np.mean([c["within"] for c in comps]))
    tot = b + w
    return dict(between=b, within=w, share_between=b / tot if tot > 1e-12 else float("nan"),
                reason="ok" if tot > 1e-12 else "no variation: undefined")


def variance_decomposition(Y):
    """single-context share (descriptive; floored at 0). Kept for continuity with 10b1c0a."""
    c = variance_components(Y)
    sb = max(c["between"], 0.0)
    sw = c["within"]
    return dict(between=sb, within=sw, share_between=sb / (sb + sw) if sb + sw > 0 else float("nan"))
