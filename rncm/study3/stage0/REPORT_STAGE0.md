# Stage 0 report: training-free self-consistency revision on G-FLAT, and the two CPU tasks

**Protocol:** `PROTOCOL_STAGE0.md`, committed in c0e186f before any GPU use.

**GPU:** 0.6227 of the 1.5 GPU-h cap (`results/s3/stage0/gpu_ledger.json`).
- Profiles took 0.03 h. One profile crashed with an out-of-memory error under this process's own 10 GiB cap; its ledger entry
  was corrected by hand to the true crash time (0.0015 h).
- The full runs took 0.30 h and 0.29 h.

**Unchanged.**
- Existing checkpoints only; no training.
- dev2 only; confirm3, confirm2 and the Study 1 pool stay sealed.
- No closed ledger was written, and no earlier result or verdict changed.
- No other user's process was touched.

**Results:**
- `results/s3/stage0/stage0_analysis.json`, from `stage0_analyze.py`, run on CPU with the GPU never initialized;
- `results/s3/stage0/aovr_redundancy.json`;
- `results/branchintent/validation_v2.json`.

## 0. Summary

1. **Preregistered outcome: NO-GO for revision.** Both rules fail at both seeds.
   - (a) **Detection.** Held-out token-level AUROC of the coarse pseudo-log-likelihood (PLL) for harmful coarse tokens:
     - seed 40: 0.487 [0.458, 0.515] under legality and 0.488 [0.442, 0.540] under valid-reference precision;
     - seed 41: 0.482 [0.447, 0.514] and 0.471 [0.415, 0.524].

     All are at chance, against a threshold of 0.70. Rank correlation with the continuous intervention effects is |ρ| ≤ 0.011.
   - (b) **Revision vs best-of-N at matched compute.** REV-G-1 − BoN-2 in LEGAL is −0.003 [−0.022, 0.016] and
     +0.005 [−0.016, 0.026]. In VREF it is −0.007 [−0.022, 0.008] and −0.001 [−0.017, 0.016]. The threshold was ≥ +0.03 with
     the CI above 0.
   - **Control.** Guided revision equals random-position revision: REV-G-1 − REV-R-1 is +0.006 [−0.002, 0.015] and
     −0.004 [−0.013, 0.005] in LEGAL. Both equal the base sample.
   - **Compute matching held on all three measures** (passes, FLOPs and measured latency) at every pairing, with BoN ≥ revision.
2. **Scope (fixed in the protocol).** This is evidence against **training-free self-consistency revision on G-FLAT**: an
   any-order model over A_ovr tokens that was never trained for revision. It is **not** evidence against learned hierarchical
   revision in general.
3. **Why it fails (CPU task 1).** In A_ovr the "coarse" token groups are **nominal for trajectories**.
   - Replacing all 4 G0 tokens or all 16 G1 tokens with random codes moves decoded trajectories by a median of 0.15 / 0.25 px.
     Legality flips in 0.8% / 1.6% of videos.
   - A decode from the coarse levels alone is about 11 px off.
   - Trajectory content sits in G3 (256 tokens): randomizing it gives 3.4 px median and flips legality in 84% of videos.
   - Single tokens of any level are effect-redundant: median 0.02–0.07 px, ≥ 99% under 0.5 px. Re-encoding sends 58–80% of
     substituted tokens back to the original code.
   - So there are no coarse *decisions* in the coarse tokens for a coarse-given-fine score to detect. This is the A_ovr pattern
     that HRC's test T4 is designed to catch.
4. **Corrected branching-intent evaluator (CPU task 2).** `validation_v2.json` passes all 14 checks.
   - The readout is renamed "heading" and validated against dominant intent: 0.831 ≥ 0.80, target unchanged.
   - All 14 original check results reproduce identically, including the failed readout check.
   - The original `validation.json` is preserved unchanged.
5. **Consequence for HRC, by the protocol's rule.** Revision is dropped from the primary design. The revised implementation plan
   (proposal §6) trains HRC without the revision objective. Its success criterion is beating G-FLAT / G-HIER, and its
   failure-mode tests T1–T7 include whether a non-nominal coarse level emerges at all.

## 1. Design, briefly (see the protocol for the full text)

- **Models:** GFLAT_s40 and GFLAT_s41 (existing `gen.pt`), with the frozen A_ovr tokenizer.
- **Coarse positions:** the 20 tokens of groups 0 and 1.
- **Score:** s_i = log p(x_i | x₋ᵢ, c), one masked pass per position. The sample score is S = Σ s_i.
- **Part T (dev2 contexts 0–255; 1,024 base samples per seed).**
  - Each coarse token is replaced by the token of the **nearest stored valid future**, chosen among 16 by an order-invariant
    trajectory distance. The fine tokens are then refit.
  - This is compared with the unsubstituted refit under 3 shared keys.
  - harmful_L: the legality bottleneck falls by more than 1 px. harmful_V: the distance to the nearest of 64 valid references
    falls by more than 1 px.
  - 89.5% of positions differed from the nearest future and were substituted; the rest are excluded.
- **Part R (dev2 contexts 0–511; 2,048 samples per seed per arm).**
  - Arms: BASE; BoN-2/3/4 selected by S; REV-G-1/2 (the 2 lowest-s_i coarse tokens resampled, fine tokens refit, accepted if S
    rises); REV-R-1/2 (random positions, the same keys and acceptance).
  - Every masked scoring pass is counted.

## 2. Part T: does a low coarse PLL identify harmful coarse tokens?

| | seed 40 | seed 41 |
|---|---|---|
| (sample, position) pairs with a substitution | 18,319 | 18,341 |
| base rate harmful_L / harmful_V | 0.048 / 0.013 | 0.045 / 0.015 |
| base rate of the opposite ("helpful", Δ > +1 px), L / V | 0.041 / 0.012 | 0.045 / 0.013 |
| mean Δworst / Δvref (px) | −0.019 / −0.009 | −0.008 / −0.004 |
| **held-out (odd contexts) AUROC, harmful_L** | **0.487 [0.458, 0.515]** | **0.482 [0.447, 0.514]** |
| **held-out AUROC, harmful_V** | **0.488 [0.442, 0.540]** | **0.471 [0.415, 0.524]** |
| replication (even contexts) AUROC, L / V | 0.486 / 0.462 | 0.513 / 0.496 |
| Spearman (−s, −Δworst) / (−s, −Δvref), all | 0.002 / −0.007 | 0.009 / 0.007 |
| AUROC by group, G0 / G1 (L) | 0.503 / 0.481 | 0.485 / 0.504 |

**Reading.**
- Substituting a single coarse token from the nearest valid future, then refitting the fine tokens, rarely changes a video by
  more than 1 px: 4–5% of cases under legality, 1–1.5% under valid-reference precision.
- The effect is equally often harmful and helpful, with a mean near 0. That is what a token the decoder barely uses produces
  (§4): it nudges the fine refit in a random direction.
- The model's own coarse PLL does not rank the harmful cases above the rest under either definition, at either seed.

## 3. Part R: revision vs best-of-N vs random revision at matched compute

### 3.1 Levels

LEGAL = 1 − ILL, the Study 3 headline "precision". VREF = valid-reference precision.

| arm | passes | GFLOPs per sample | latency, ms per sample (s40 / s41) | LEGAL s40 / s41 | VREF s40 / s41 | COV/ceiling s40 / s41 | IDN failure s40 / s41 |
|---|---|---|---|---|---|---|---|
| BASE | 8 | 141 | 9.4 / 8.9 | 0.507 / 0.499 | 0.721 / 0.715 | 0.742 / 0.744 | 0.388 / 0.445 |
| BoN-2 | 56 | 990 | 62.2 / 58.9 | 0.516 / 0.493 | 0.726 / 0.715 | 0.737 / 0.747 | 0.376 / 0.440 |
| BoN-3 | 84 | 1,485 | 93.4 / 88.3 | 0.526 / 0.493 | 0.731 / 0.702 | 0.733 / 0.729 | 0.345 / 0.407 |
| BoN-4 | 112 | 1,980 | 124.5 / 117.7 | 0.543 / 0.499 | 0.731 / 0.698 | 0.735 / 0.726 | 0.333 / 0.376 |
| REV-G-1 | 53 | 937 | 58.7 / 55.5 | 0.513 / 0.498 | 0.719 / 0.714 | 0.737 / 0.751 | 0.383 / 0.458 |
| REV-G-2 | 78 | 1,379 | 86.2 / 81.6 | 0.512 / 0.499 | 0.722 / 0.712 | 0.747 / 0.751 | 0.383 / 0.456 |
| REV-R-1 | 53 | 937 | 58.7 / 55.5 | 0.507 / 0.502 | 0.720 / 0.715 | 0.744 / 0.745 | 0.392 / 0.447 |
| REV-R-2 | 78 | 1,379 | 86.2 / 81.6 | 0.512 / 0.505 | 0.723 / 0.716 | 0.746 / 0.748 | 0.390 / 0.454 |

- FLOPs per generator pass: 17.68 GFLOPs, measured with `torch.utils.flop_counter`.
- Decoding plus detection costs 4.4 / 3.7 ms per sample in every arm, and is excluded from the table.
- BASE LEGAL reproduces G-FLAT's published 0.519 / 0.504 within sampling error.

### 3.2 Preregistered comparisons (paired context bootstrap, 95% CI)

| comparison | LEGAL s40 | LEGAL s41 | VREF s40 | VREF s41 |
|---|---|---|---|---|
| **REV-G-1 − BoN-2 (rule b)** | −0.003 [−0.022, 0.016] | +0.005 [−0.016, 0.026] | −0.007 [−0.022, 0.008] | −0.001 [−0.017, 0.016] |
| **REV-G-1 − REV-R-1 (control)** | +0.006 [−0.002, 0.015] | −0.004 [−0.013, 0.005] | −0.001 [−0.007, 0.004] | −0.001 [−0.007, 0.005] |
| REV-G-2 − BoN-3 | −0.014 [−0.036, 0.009] | +0.006 [−0.017, 0.029] | −0.010 [−0.026, 0.007] | +0.010 [−0.008, 0.028] |
| REV-G-2 − REV-R-2 | +0.000 [−0.011, 0.012] | −0.006 [−0.018, 0.005] | −0.001 [−0.008, 0.006] | −0.003 [−0.011, 0.004] |
| REV-G-1 − BASE | +0.006 [−0.002, 0.016] | −0.000 [−0.011, 0.010] | −0.002 [−0.008, 0.003] | −0.001 [−0.007, 0.005] |
| BoN-4 − BASE | +0.036 [0.013, 0.060] | +0.000 [−0.023, 0.023] | +0.010 [−0.008, 0.028] | −0.018 [−0.036, 0.001] |

**Other measures.**
- **Acceptance rates.** Guided revision proposals are accepted in 17% of sweeps, random ones in 4–5%. Resampling the
  lowest-PLL tokens mechanically raises the PLL, but it does not make videos better.
- **Sample-level AUROC of S.** 0.502 / 0.525 for the sample's own LEGAL, and 0.566 / 0.580 for VREF. Even as a selector
  between whole samples, the coarse PLL is weak, which is why BoN by S barely beats BASE.
- **Compute matching.** BoN ≥ revision on passes, FLOPs and latency at every pairing, so no latency fallback was needed.

## 4. CPU task 1: effect-redundancy of the A_ovr tokens (dev2 contexts 0–127, true futures)

Displacement is measured in px per tracked position against the unsubstituted decode.

| substitution | median displacement | share < 0.5 px | share > 2 px | legality flips | re-encode returns the original code | re-encode keeps the substitute |
|---|---|---|---|---|---|---|
| single token, nearest-neighbour code, G0 / G1 / G2 / G3 | 0.027 / 0.020 / 0.020 / 0.017 | ≥ 0.994 | ≤ 0.006 | ≤ 0.2% | 0.80 / 0.78 / 0.80 / 0.68 | 0.02–0.04 |
| single token, random code, G0 / G1 / G2 / G3 | 0.066 / 0.046 / 0.042 / 0.034 | ≥ 0.992 | ≤ 0.006 | ≤ 0.4% | 0.76 / 0.74 / 0.68 / 0.58 | ≤ 0.002 |
| whole level, nearest-neighbour codes, G0 / G1 / G2 / G3 | 0.06 / 0.10 / 0.30 / 0.71 | 0.99 / 0.99 / 0.91 / 0.10 | | 0 / 0 / 2.3% / 3.1% | | |
| **whole level, random codes**, G0 (4) / G1 (16) / G2 (64) / G3 (256) | **0.15 / 0.25 / 0.73 / 3.43** | 0.95 / 0.94 / 0.08 / 0.00 | 0.02 / 0.02 / 0.02 / 0.97 | **0.8% / 1.6% / 3.9% / 84%** | | |
| coarse-only decode: G0 only / G0–G1 / G0–G2 | 11.3 / 10.5 / 0.94 | 0 / 0 / 0.02 | 1.0 / 1.0 / 0.06 | LEGAL 0 / 0 / 0.87, vs 0.96 for the full decode | | |

- **The token space is strongly effect-redundant.** Single-token changes at any level are almost never visible in the
  trajectory. The encoder maps most substituted decodes back to the original code, so many token sequences decode to
  practically one video.
- **The hierarchy is nominal for trajectories.**
  - When the finer levels are present, the decoder ignores G0 and G1. Fully randomized, they move trajectories by ≤ 0.25 px.
  - Yet without the finer levels, G0 and G1 carry no usable trajectory at all (about 11 px).
  - G2 carries most of the trajectory when G3 is absent (0.94 px), but G3 overrides it when present.
  - The A_ovr levels each quantize the same latent on their own grid, and the decoder fuses them. Nothing in that design makes
    a coarse level a *decision* that finer levels must respect.
- **Consequences.**
  1. G-HIER's coarse-first order commits first to tokens that the decoder later ignores. That is consistent with G-HIER ≈ G-FLAT.
  2. A coarse-given-fine score on these tokens has nothing to detect, which is Stage 0's outcome.
  3. Per-token likelihood on A_ovr rewards exact codes among effect-equivalent alternatives.
  4. A model whose concepts are supposed to be hierarchical must be **tested** for a non-nominal coarse level. HRC's T4 does
     exactly this, using the same measurement.

## 5. CPU task 2: corrected branching-intent evaluator (`branchintent/bi_validate_v2.py`)

- **Reproduction.** The original validation code was rerun unchanged with identical seeds into a scratch directory. All 14 check
  results and the readout agreement (0.756) reproduced exactly. `results/branchintent/validation.json` was verified
  byte-identical before and after.
- **Correction.** The readout, net geodesic progress, is renamed **heading**. It is validated against the **dominant intent**,
  the goal held for most of frames 5–14: **0.831 ≥ 0.80**, target unchanged.
  - The check against final intent is replaced, not deleted. Its value (0.756, FAIL) is reported in `validation_v2.json` and
    preserved in `validation.json`.
  - Goal calibration (goal_tv) keeps its definition: the same readout applied to references and samples, now documented as
    heading calibration.
- **Descriptive measures, not checks** (the cut below was chosen after the audit):
  - final-intent agreement 0.901 on identifiable samples (no switch, or ≥ 5 frames since the last switch; 73% of samples);
  - 0.931 with no switch;
  - 0.219 when the last switch is in the final 2 frames.
- **Result:** all 14 v2 checks pass.

## 6. What this changes

- **Revision.** Following the protocol's NO-GO rule, revision is dropped from HRC's primary design and claims. Within HRC, the
  any-subset prior rows still provide p(z¹ | z², c) at no extra cost, so revision on *learned* concept levels can be checked
  later without training. This happens only if HRC's coarse level is shown to be non-nominal (T3, T4). It is not part of any
  GO decision.
- **Unchanged:** the V-C verdict, every earlier verdict, and the preserved failed validation.
- **New, and central to the proposal:** the existing token hierarchy is nominal. The case for learning concepts above the tokens
  rests on this measurement. So does the requirement that HRC demonstrate an emergent, non-nominal coarse level, not assume one.
