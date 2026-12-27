# Amendment S3-A (2026-12-26): continuous trajectory coordination as the primary Phase 3 measurement

**Status: APPROVED (conditionally) by the user on 2026-12-26, revision 2.** The approval required the independent
review's findings to be fixed before any new Phase 3 outcome exists. Revision 2 (§0) fixes them and is binding from the
commit that adds it. That commit precedes every dev3t output: no dev3t Phase 3 evaluation had been run when it was
made. Revision 1 is in git history (commits c946f17, f4121ba).

## 0. Revision 2: the independent review's findings and what changed

| finding | fix | verification (synthetic or already-observed data only) |
|---|---|---|
| 1. `s3a_analyze.py` used `ARMS` and `EXPL` without defining them (NameError in `h3_t1`, `h3_t3`) | rewritten; arms defined; loading separated from pure summary and rule functions | `tests/test_s3a_analyze.py`, full path on synthetic arms of known coordination: both-seed and seed-41 verdicts, missing arms, failed design check, paired H3-T3 with Holm and min over seeds, empty and one-context subsets, serialization with `allow_nan=False` (all pass) |
| 2. `traj3.nested_stats`: total was the variance of the flattened, dependent 16 × 8 samples. Its expectation is σw² + σb²·n_r(n_s−1)/(N−1) = σw² + (120/127)σb², so at 100% between-S variation the share was 127/120 = 1.0583 (reviewer: 1.05833) | total = between + within (both unbiased); the old estimator is kept as `nested_total_flattened_v1` | `tests/test_amend_stats.py`: known components (3 settings) recovered within 1–3%; 100% between → share exactly 1; 0% → 0.00; the old estimator reproduces 1.05833 |
| 3. `separated()` read the recorded positions of both digits; an earlier stochastic bounce of the other digit made the selection depend on the recorded future | `traj3.separated_context_only(state4, target, t*)`: accepts only if the other digit has no wall draw before t*, so both digits' window positions are the same for every future; separation from that deterministic path | counterfactual test, 32 redrawn futures per context: the old rule's decision changed with the future in 40 / 256 calibration and 55 / 256 dev3ev contexts; the new rule accepts no future-dependent context and reads no future. Pass rate 29% (was 42%): 74 of the 256 dev3ev contexts |
| 4. Promised measurements missing | added: coordination with and without the > 6 px samples (all-sample primary); missingness and selection effects; every supporting statistic on the separated subset; null + reason for undefined values; dev3t directories wired into the dev2 precision / coverage / G6 pathway readers (`s3_analyze.find`); excess-TV families specified (§4.4); shared-S design check | tests above; G-HIER s40 code check on dev3ev (exploratory) runs end to end; shared-S check (below) |
| 4. Shared S under fp16 batch sensitivity | `eval3.p3_item` now stores each row's drawn S (`S_state`) for every arm; the analysis checks it per arm. A failed check makes that arm's tests "invalid" | stored G-HIER s40 outputs at the real layout: 4,096 / 4,096 nested and 8,192 / 8,192 coupled groups identical. GPU precheck (`amend_scheck.py`, smoke generators of all 6 arms, calibration contexts, the exact p3_item batch layout): identical in every group, and identical to a one-context-per-batch layout |
| 5. Interpretation | §4.6: three questions kept apart; per-arm table of coordination next to precision, diversity, coverage, appearance; equal-step compute reported | — |

**Superseded exploratory numbers** (kept unchanged in `results/s3/amend/superseded_v1/`). Only totals, diversity
(D_T) and between-shares change; κ_T and within-S components are unaffected. G-HIER s40, dev3ev, constant-velocity
tracker:

| quantity | revision 1 | revision 2 |
|---|---|---|
| κ_T | 0.364 [0.344, 0.386] | 0.364 [0.344, 0.386] (unchanged) |
| D_T (diversity) | 0.536 | 0.556 [0.530, 0.584] |
| between-S share | 0.679 | 0.655 [0.630, 0.678] |
| legal graph: between share / D_T | 0.776 / 0.512 | 0.744 / 0.534 |
| aggregate two-digit share (legal graph / cv / nearest) | 0.82 / 0.68 / 0.75 | 0.79 / 0.66 / 0.72 |
| appearance between-S share, target | 0.42 | 0.41 |
| synthetic "coordinated", σ = 1: share | 1.004 (impossible) | 0.952 |

Every synthetic pass / fail of H3-T1 is unchanged. **No threshold was changed** (κ_T LB 0.25, D_T LB 0.30, MES 0.10,
6 px, 2.5 px, 16 px); `tests/test_s3a_analyze.py` asserts them.

**New exploratory readings (G-HIER s40, dev3ev, cv tracker; revision 2 code):**
- measured only (9.9% unmeasured; 254 of 256 contexts defined): κ_T 0.379 [0.359, 0.400], D_T 0.539;
- missingness is weakly S-driven (between-S share of the indicator 0.19); κ_T on complete contexts 0.370 vs 0.361 on
  contexts with missing samples;
- separated subset (74 contexts): κ_T 0.392 [0.354, 0.432], D_T 0.548, pre-contact error 1.63 px (all: 2.15);
- recovery (descriptive): P(a sibling under the same S is pre-contact legal | one is not) 0.25, against a marginal 0.57.
  Early errors are partly shared within an S draw.

**Unchanged:**
- The original event readout v2.1 and H3-1 stay as recorded. On G-HIER s40 the readout **failed its validity
  requirement** (valid-event rate 0.017 < 0.5), so H3-1 = "not supported: validity floor". That verdict is not revised.
- H3-0 (replication), G1–G7, and the precision and coverage parts of H3-2 and H3-3 on dev2.
- confirm3, confirm2 and the Study 1 final pool stay sealed.

**Everything about G-HIER s40 below is exploratory.** Its Phase 3 outputs had already been seen when this was written.

Code:
- `study3/traj3.py`: readout v3.
- `study3/amend_audit.py`: the G-HIER s40 audit, written to `results/s3/amend/audit_GHIER_s40.json`.
- `study3/amend_validate.py`: calibration-data validation, written to `results/s3/amend/readout_v3_validation.json`.
- `study3/amend_visual.py`: the visual check, written to `results/s3/amend/visual_GHIER_s40_part*.png`.

## 1. Audit of the original failure (item 4; exploratory, G-HIER s40)

### 1a. Why 9.4% passed the tracked-path checks but only 1.7% passed the readout
The 9.4% diagnostic omitted one of the readout's acceptance conditions: the **continuation check**. The readout also
requires the path after the 3-frame window, up to the next contact, to be legal within 1.5 px.

Sequential acceptance on tracked (locator) positions:

| checks applied | share passing |
|---|---|
| pre-contact ≤ 1.5 px | 24.0% |
| window ≤ 1.5 px | 24.5% |
| pre-contact + window | **9.4%** |
| pre-contact + window + continuation | **0.8%** |
| glyph-fit readout: valid | **1.7%** |

How the glyph-fit readout rejects samples:

| glyph-fit reason | share |
|---|---|
| pre-bounce | 58.7% |
| no class | 39.3% |
| absent | 0.3% |
| blend | 0.0% |

Contributions:
- **The continuation check:** removes 9.4 − 0.8 = 8.6 points.
- **The position estimate** (glyph fit at integer positions inside ±2-px boxes, versus locator detections at
  sub-pixel positions): it changes which samples pass, not how many.

| tracked-strict vs glyph-fit | share of samples |
|---|---|
| both valid | 0.19% |
| tracked only | 0.63% |
| glyph only | 1.53% |

- **Presence and blend:** 0.3 points.

Both estimators agree that the strict outcome cannot be read from roughly 98–99% of G-HIER's samples.

### 1b. Is generator precision alone responsible? Only partly.
Locator-plus-tracker error is already about 1 px on clean video. Median of the per-video maximum pre-contact deviation:

| source | median max pre-contact deviation (px) |
|---|---|
| true frames (calibration data) | 1.03 |
| A_ovr reconstructions | 1.44 |
| G-HIER s40 samples | 2.23 |

So about half of the generated error is generator error and the rest is measurement and tokenizer error.
- The strict 1.5-px tolerance was validated for the glyph fit, whose reconstruction accuracy was 0.952.
- A locator-based check at 1.5 px would reject many true videos.
- The visual check on independently selected samples is reported in §1e.

### 1c. Does legal-graph tracking influence the estimates? On the pre-contact spread, yes; on coordination, little.
- Identity assignment is identical for 89% of frames (legal graph vs constant velocity vs nearest-previous).
- 21–24% of videos differ in at least one frame.

| G-HIER s40 nested | legal graph | constant velocity (no graph) | nearest-previous (no graph) |
|---|---|---|---|
| post-contact velocity: between-S variance / law variance (κ_T) | 0.397 [0.377, 0.419] | 0.364 [0.344, 0.386] | 0.371 [0.349, 0.392] |
| post-contact velocity: between-S share of generated variance (rev. 2; rev. 1 0.776 / 0.679 / 0.736) | 0.744 | 0.655 | 0.707 |
| pre-contact positions: within-S variance per frame (px²) | 1.46 | 3.80 | 2.76 |
| pre-contact: between-S share (rev. 2; rev. 1 0.47 / 0.26 / 0.34) | 0.46 | 0.26 | 0.33 |
| aggregate two-digit trajectory: between-S share (the earlier "0.79"; rev. 2; rev. 1 0.82 / 0.68 / 0.75) | 0.79 | 0.66 | 0.72 |

The legal graph pulls ambiguous frames toward legal positions. That makes the deterministic part look tighter and more
S-driven. **Proposal: the primary tracker is constant velocity** (no simulator graph), with the legal graph reported as
a sensitivity check.

### 1d. Separated measurements (item 1; G-HIER s40, constant-velocity tracker unless stated)

| measurement | value |
|---|---|
| **Pre-contact (deterministic given the context)**: absolute error, mean over frames, per sample | 2.15 px (CI 1.95–2.38); median of per-sample max 2.25 px |
| Pre-contact error explained by S (between-S share of the per-sample error) | 0.16 (legal graph: 0.49) |
| **Post-contact velocity**: law variance (36 outcomes; along-wall −4..4, away 1..4 px/frame) | 7.92 px²/frame² |
| Generated total variance / law (diversity; rev. 2, rev. 1 0.54) | 0.56 (legal graph 0.53): **futures are under-dispersed, about half the true spread** |
| Between-S (coarse draw) variance / law, bias-corrected (κ_T) | 0.36 [0.34, 0.39] |
| Within-S (fine draw plus measurement noise) / law | 0.19 |
| Broad 6-class distribution vs law: excess TV | 0.19 (over-produces "along-wall ≈ 0, slow") |
| Contact-timing estimate: τ̂ − t* = 0 / −1 / −2 | 0.48 / 0.17 / 0.29 (on true frames: 0.84 exact; see §3) |
| **Appearance** (pooled glyph features): between-S share, target / other digit (rev. 2; rev. 1 0.42 / 0.41) | 0.41 / 0.40 |
| **Legality** (Study 2 ILL on dev2, standard) | 0.464 |
| Precision; COV / ceiling | 0.536; 0.762 |

### 1e. Coupled design (item 2; G-HIER s40)

| change in | only S changes | only R changes |
|---|---|---|
| post-contact velocity, mean squared (px²/frame²), constant velocity | 8.57 [8.14, 9.00] | 3.05 [2.77, 3.39] |
| same, / (2 × law variance) | 0.54 | 0.19 |
| broad class changes (law expectation for independent draws: 0.83) | 0.69 | 0.41 |
| pre-contact positions, per frame (px²), constant velocity | 7.86 | 7.73 |
| target appearance (feature distance²) | 0.57 | 0.38 |

- Changing S moves the future about 2.8 times as much as changing R. It does **not** move the deterministic
  pre-contact part more than R does (7.86 vs 7.73).
- S also changes appearance more than R (share 0.60).
- Legality preservation (pre-contact ≤ 2.5 px; descriptive): P(legal after an S change | legal before) = 0.76, against
  a marginal rate of 0.49.

**Visual check:** see the addendum at the end.

## 2. Readout v3 (proposed; `traj3.py`)
Extraction is separate from validity, and nothing is forced into a class.
- **Extraction (always computed):**
  - post-contact velocity v̂: a least-squares slope of the target over frames t*..t*+3. The window is fixed by the
    context, not chosen per sample. It is expressed in wall coordinates (along-wall, away-from-wall).
  - one of 6 broad classes from v̂: along < −1.5 / within ±1.5 / > 1.5 px/frame, crossed with away < 2.5 / ≥ 2.5.
  - contact-timing error from a two-line breakpoint fit.
  - on noiseless simulator paths, every estimate is exact.
- **Ground truth:** the 36 simulator outcome paths per context, measured with the same estimator.
- **Validity (separate, never used to pick v̂):**
  - pre-contact deviation, contact timing and straight-line residual (continuous);
  - the validated strict readout v2.1 valid rate (recorded for every arm);
  - Study 2 ILL and precision on dev2.

## 3. Validation on calibration data only
mcal3 contexts 1024–1279 were not used by any earlier fit. No generator output is involved.

**Pixel space** (locator + constant-velocity tracker):

| kind | broad-class accuracy (vs the true outcome) | v̂ RMSE (px/frame) |
|---|---|---|
| true frames | 0.89 (legal graph 0.95) | 1.02 |
| A_ovr reconstructions | 0.89 | 1.34 |
| blur | 0.91 | 1.04 |
| identity swap (the target drawn with the other glyph after contact) | 0.89 (positions unaffected, by design; identity is measured by idcos) | 1.31 |
| rendered jitter 1 px | 0.79 | 1.50 |
| rendered jitter 2 px | 0.65 | 1.84 |
| rendered jitter 3 px | 0.55 | 2.23 |
| **contrast + noise** | **0.23: the locator fails** (pre-contact median 12 px). A limitation; the glyph fit handled this kind (0.896). | 3.81 |
| impossible motion (teleport / frozen / rebounce / blend) | 0.47 / 0.15 / 0.21 / 0.42 | 2.5–3.8 (v̂ is moved, as it should be) |

**v3's continuous legality is weak** at the thresholds the rule produced:

| kind | passes as legal |
|---|---|
| teleport | 0.87 |
| rebounce | 0.81 |
| blend | 0.88 |
| frozen | 0.42 |
| missing target | 0.01 |
| early bounce | 0.12 |

The threshold rule also failed: the 0.995 quantile of reconstruction pre-contact error is 20 px, because of
tracking outliers.

**Therefore v3 is not used as a legality test.** Legality stays with the validated strict readout v2.1 (false-valid
≤ 0.006 on every invalid kind), Study 2's ILL and precision, and continuous descriptive errors. v3 is used only to
measure where the future goes.

**Position space (synthetic generators, known coordination):**
- Each context's 36 true paths, with:
  - jitter σ = 1 / 2 / 3 px;
  - optionally a realistic mix: 20% timing errors of ±1 frame, 5% missing target (the locator finds the other digit),
    5% teleport, 5% frozen, and 5% per-frame identity swaps.
- Nested 16 × 8 and coupled 16 × 4, exactly as in the Phase 3 design.

κ_T = bias-corrected between-S variance of v̂ / law variance:

| generator (what S controls) | σ = 1 | σ = 2 | σ = 3 | σ = 2 + mix |
|---|---|---|---|---|
| coordinated (future keyed by S) | 0.997 | 0.996 | 0.994 | 0.674 |
| half (S decides with probability ½) | 0.255 | 0.254 | 0.253 | 0.171 |
| uncoordinated (future keyed by R) | 0.003 | 0.004 | 0.005 | 0.001 |
| collapsed (one future; diversity / law = noise only: 0.05 / 0.20 / 0.46) | 0.000 | 0.000 | −0.001 | 0.000 |
| consistent pre-contact error keyed by S, future keyed by R | 0.003 | 0.004 | 0.005 | 0.002 |

- κ_T is unaffected by jitter, because the bias correction removes the noise variance.
- A consistent S-driven error in the deterministic part does **not** register as coordination; the aggregate
  trajectory share would register it.
- Contamination (the mix) shrinks κ_T toward 0, a conservative direction.
- The coupled squared change, by contrast, carries a noise floor: 0.05 / 0.21 / 0.47 at σ = 1 / 2 / 3. It is reported,
  not used as the primary statistic.

## 4. Proposed hypotheses and decision rules
Contexts are a **fresh** pool **dev3t**, seed 6,005,567:
- drawn with `secrets` and recorded in `s3splits.py` before any further outcome;
- no hit in the repository;
- 256 contexts, same selection rules as dev3ev.

The design is otherwise unchanged: P = 16, F = 8, 16 coupled quadruples. The tracker is constant velocity, with the
legal graph as a sensitivity check. CIs are context-bootstrap 95%.

**H3-T1 (coarse randomness coordinates the future; G-HIER, absolute).** Supported if, at both seeds:
- κ_T 95% LB ≥ 0.25 (more than the "half" generator);
- diversity D_T = generated variance / law variance, 95% LB ≥ 0.30 (a large share of negligible variation does not
  count);
- coupled ΔS 95% LB > ΔR 95% UB.

On the synthetic generators:

| generator | result |
|---|---|
| coordinated, σ ≤ 3 | passes |
| coordinated + mix | passes (κ_T 0.67) |
| half | fails (LB < 0.25) |
| uncoordinated, collapsed, consistent-error | fail |

**Prospectivity of H3-T1:**
- The thresholds were set from the synthetic calibration, but after the exploratory G-HIER s40 value (κ_T ≈ 0.36–0.40)
  had been seen.
- G-HIER s41 is fully prospective and is reported separately.
- G-HIER s40 on dev3t uses new contexts, but the design was informed by it.

**H3-T3 (confirmatory, comparative; per seed, Holm over 2; Study 2 classification, min over seeds; MES 0.10 on κ_T):**
- κ_T(G-HIER) − κ_T(G-LAT);
- κ_T(G-HIER) − κ_T(G-NOISE).

In G-LAT and G-NOISE, "S" is the latent code and the shared-noise draw, keyed exactly as in the preregistered arms.
Verdicts:
- "hierarchy coordinates more" if supported for a comparator;
- "the comparator coordinates as well" if equivalent;
- the reverse if harmful.

H3-2 and H3-3 (precision, COV / ceiling on dev2) are unchanged and remain confirmatory.

**Context sets and sample sets (revision 2).** Every statistic is computed on *all* 256 dev3t contexts (primary) and
on the *separated* subset (`traj3.separated_context_only`, supporting). Coordination is also computed on *measured
only* samples (pre-contact deviation ≤ 6 px; unbalanced estimator `traj3.nested_stats_masked`, contexts with < 2 S
groups of ≥ 2 kept completions dropped and counted). The all-sample result is primary. Missingness is reported per arm:
the unmeasured rate, the share of contexts with any or a majority unmeasured, the between-S share of the missingness
indicator, and κ_T on complete contexts vs contexts with missing samples. Undefined values (empty sets, zero
denominators, fewer than two contexts) are JSON null with a reason; NaN cannot be written (`allow_nan=False`).

**Shared-S design check (revision 2).** For every arm the stored S of all rows sharing an S key must be identical
(nested and coupled). An arm that fails has its H3-T1 / H3-T3 tests reported as "invalid: shared-S check failed"; its
statistics are still reported.

**Supporting (not gates), reported for every arm:**
- (i) the strict v2.1 valid rate (original measurement) and Study 2 ILL;
- (ii) the item 1 table: pre-contact error and its S-share, post-contact variance components, appearance shares,
  timing;
- (iii) coupled absolute and normalized changes, and P(legal after an S change | legal before) with pre-contact
  ≤ 2.5 px as a fixed, descriptive cut;
- (iv) the broad 6-class excess TV and change rates;
- (v) all of the above under the legal-graph tracker.

### 4.4 The original event-based families under the amendment (specified before any dev3t output)
- **H3-1** is not revised. Seed 40 stays as recorded on dev3ev (not supported: validity floor). Seed 41's Phase 3 runs
  on dev3t, so its original H3-1 criteria are computed there with readout v2.1, and the verdict follows the original
  rule.
- **H3-2 and H3-3 keep their Holm families unchanged:** per seed, one family of 5 tests: H3-2 precision, excess TV,
  COV / ceiling; H3-3 COV / ceiling, excess TV. Classification and min over seeds are also unchanged.
  - Precision and COV / ceiling come from dev2, wherever an arm's dev2 files are (`<arm>` or `<arm>__dev3t`).
  - The excess-TV columns use readout v2.1 on the dev3t outputs of every arm, so contexts are paired. They are never
    computed against dev3ev.
  - Excess TV is computed on v2.1-valid samples only. If either arm's v2.1 valid rate is below 0.5, the class is
    reported but labelled *measurement-limited*. It is then not read as evidence about the future distribution.
- **H3-T3 is a separate family** (2 tests per seed). It is not merged with H3-2 / H3-3.
- **G6** uses dev2 only and is read from either directory.
- The original event κ differences stay descriptive, on dev3t.

### 4.5 Seed status
- G-HIER s41 is the fully prospective seed and gets its own verdict (`verdict_seed41_prospective`).
- G-HIER s40 on dev3t uses new contexts, but the amendment was designed after its dev3ev outputs had been seen. It is
  reported separately (`verdict_seed40_dev3t`).
- The confirmatory H3-T1 verdict needs both seeds.

### 4.6 Interpretation
**Three questions kept apart:**
- **Coordinating a future:** H3-T1 and H3-T3.
- **Selecting a physically valid future:** precision and ILL (H3-2), the strict v2.1 valid rate, and legality
  preservation under S changes. These are not merged with coordination.
- **Recovering from incorrect early decisions:** Question 4 descriptives as preregistered (validity κ, rescue rate,
  prefix profile, masked family). They use the strict v2.1 validity, which is well-defined but rare, so they are
  low-powered. Labelled exploratory. Added (descriptive): P(a sibling under the same S is pre-contact legal | one is
  not), against the marginal rate.

**A high κ_T alone is not evidence of better video generation.** Every report puts it next to:
- diversity D_T;
- precision and ILL;
- COV / ceiling;
- pre-contact error;
- the strict valid rate;
- appearance shares.

These are listed per arm in `s3a_analysis.json: comparison_table`, with G-HIER − comparator point differences in
`paired_descriptive`.

**Compute.** G-HIER vs G-NOISE is an equal-step comparison. G-NOISE's nominal training compute is 2.33× G-HIER's
(PREREG.md). The measured training wall-hours of each generator are reported (`compute`). They are upper bounds, because
up to 3 jobs shared the GPU.

## 5. Order and budget (unchanged 12 union GPU-hour cap; S3-1 runs first)

Planned GPU-hours:

| item | union GPU-hours |
|---|---|
| used before S3-1 | 3.05 |
| S3-1 (actual) | 1.86 |
| shared-S precheck | 0.03 |
| **ledger at revision 2** | **4.94** |
| **remaining** | **7.06** |

S3-2 priority under S3-A (the scheduler's projected-union rule stops launches that would cross the cap):
1. G-NOISE s40: finish (0.15 h, from its checkpoint).
2. G-LAT s40 and s41; G-NOISE s41 (3.8 h wall, the longest).
3. Phase 3 on dev3t: G-HIER s41, G-HIER s40, G-LAT ×2, G-NOISE ×2.
4. Only if the budget remains: G-NAIVE, G-MASK, G-FLAT (exploratory, single seed) and G-NOISE-EC. Expected **not to
   fit**; they are reported as not run.

## 6. Unresolved; the simplest defensible alternatives
1. **The locator fails on low-contrast, noisy frames.** If generated frames are like that, v̂ is unreliable.
   - Mitigation: report the sharpness / contrast of generated samples. A sample whose pre-contact deviation exceeds
     6 px is counted as "unmeasured" (rate reported per arm), and κ_T is reported with and without them.
2. **There is no validated continuous legality test.** Legality uses the strict readout (rarely satisfied by any
   current generator), ILL and precision.
3. **Timing estimates are noisy** (0.84 exact on true frames). They are descriptive only.
4. **Alternative if S3-A is not approved:** report H3-1 as not supported (validity floor); report G-HIER s40's
   trajectory measures as exploratory; finish S3-1 only.

## Addendum: visual check (exploratory; `results/s3/amend/visual_GHIER_s40_part0/1.png`, `visual_GHIER_s40.json`)
**Sample:**
- 8 contexts of dev3ev 0–255 × 2 S slots × 2 R draws, chosen by RNG seed 20,261,226 before looking, not by outcome.
- They were regenerated with the stored keys. Four contexts reproduce the stored tracks (max difference ≤ 0.6 px). In
  four, GPU fp16 at a different batch size flipped some token draws (differences up to 6.8 px), so those are fresh
  draws from the same keys. That is still an outcome-independent visual sample.

**Overlays:**
- green: the known pre-contact path;
- blue: the 36 true outcome positions;
- red: the tracked target;
- yellow: the other digit.

**What the montages show:**
1. **Clean, separated digits** (contexts 130, 186, 245):
   - The tracked target follows the known path within 1–3 px.
   - Post-contact positions fall inside the cloud of true outcomes, but not on one outcome within 1.5 px.
   - This is generator imprecision, as claimed. The readout's "no class" verdicts look correct.
2. **Real generator errors** (context 70, all 4 samples):
   - The known path runs through empty space; the generator drew the target 12–18 px away.
   - The rejection (pre-contact deviation) is correct.
3. **Overlapping digits around contact** (contexts 13, 54, 94, 100):
   - The two 32-px glyphs overlap heavily in the 64-px frame.
   - The post-contact digit is often smeared or changes shape (context 100's "7", context 54).
   - Position is ill-defined here, and the locator-plus-tracker is least reliable: most "pre-bounce" rejections in these
     contexts mix generator error and overlap ambiguity.
4. No case was seen where a clean, correctly placed target was rejected because of a readout fault.

**Conclusion:**
- Generator imprecision explains the failure for well-separated digits.
- Overlap ambiguity is a second, measurement-side contributor that the original audit had not separated.

**Proposal (added to S3-A):** report every S3-A statistic also on the subset of **separated contexts**: the two
digits' true centres are at least 16 px (half a glyph) apart in each of frames t*−2..t*.
- **Revision 2:** the rule must be context-only. It now also requires that the other digit has no stochastic wall draw
  before t*. The revision 1 rule read the recorded positions of both digits and was not context-only (review finding 3).
  On calibration contexts 29% pass (revision 1 claimed 42%), which predicts about 74 of 256 dev3t contexts.
- A first version (all 36 outcome paths ≥ 20 px apart in t*−1..t*+3) selected no context and was replaced before any
  S3-A output.
