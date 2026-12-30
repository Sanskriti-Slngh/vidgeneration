# Technical review of the CGC diagnostic (commit f3059d3): training signal, plan definitions, equivalence, evaluator

**Scope.** This is an exploratory follow-up of a closed, preregistered diagnostic.
- **The V-C verdict stands.** Nothing here changes it, and CGC is not trained.
- Everything was computed on CPU from saved results and saved checkpoints, with the GPU visible but never initialized
  (asserted in every script).
- No training, no GPU run, no downloads. confirm3, confirm2 and the Study 1 pool stay sealed, and no closed ledger was written.
- **Terminology note (added 2026-12-29, after Stage 0).** The "precision" of the Study 3 / PPL headline tables (G-FLAT 0.519 / 0.504,
  G-HIER 0.536 / 0.532) is LEGAL = 1 − ILL (`p2_analyze.val_arrays`). The "precise" of this review and of the CGC diagnostic is
  valid-reference precision (VREF). Numbers below are unchanged; only this label is added.

**Code:** `study3/cgcdiag/review/` (`rcommon.py`, `r1_gradients.py`, `r2_definitions.py`, `r3_equivalence.py`, `r_combine.py`)
and `branchintent/bi_readout_audit.py`.

**Results:** `results/s3/cgcdiag/review/` (`review_analysis.json` and the per-arm npz/json files) and
`results/branchintent/readout_audit.json`.

**Statistics.** CIs are percentile bootstraps over contexts (10,000 resamples, seed 0). "Useful" plans are defined two ways
throughout:
- **P** (preregistered): all 3 realizations precise;
- **PL**: all 3 realizations precise **and** legal.

**Proposal** for the next architecture: `proposal/HIERARCHICAL_REVISABLE_CONCEPTS.md`.

## 0. Summary

1. **Actual training signal.** Measured on C0_s40, SGSS_s40 and LAT40SG_s40, 20 G1-eligible contexts each. The measure is the
   finite-difference change in each sampled plan's log-probability under a step of the real training losses, with the real masks
   and all shared parameters.
   - **The preregistered push proxy has the wrong sign balance.**
     - It ranks plans similarly to the actual step (ρ 0.26–0.46).
     - It says 80–87% of plans are pushed down, but the actual step lowers only 51–54% of them.
     - The earlier reading that most useful plans are pushed down does not hold for the actual update. **About half of useful
       plans gain probability and half lose it** (44–54% lose).
   - **The step barely prefers useful plans.** Within-context rank correlation between a plan's probability change and its
     usefulness, single-reference step:
     - 0.16 / 0.19 / 0.06 under P;
     - 0.08 / 0.18 / −0.05 under PL.
   - **The expected gradient across valid futures** (16 simulator futures, conditioned on the context) is better aligned with
     usefulness in SGSS and LAT40SG: ρ 0.29 / 0.22 under P, 0.27 / 0.12 under PL. In C0 it is not (0.15 / 0.05). It still lowers
     39–50% of useful plans.
   - **Single-reference gradients are noisy estimates of the expected gradient.** Cosine is 0.25–0.41 for the prior loss and
     0.52–0.55 for the realizer loss.
   - **The prior and realizer gradients are nearly orthogonal** on the shared parameters (0.00–0.05).
   - **Actual training** (AdamW, step 3,750 → 7,500) raised useful and non-useful plans alike under both definitions. Every
     difference CI includes 0.
   - **Reading.** The weakness is mainly in *what the losses reward*, not in the single-reference noise. Averaging over valid
     futures helps modestly in two of three arms and does not make the step favour useful plans.

2. **Definitions of a useful plan.** The independent figure is verified:
   - Among plans that are good under the three-realization precision criterion (G1-eligible contexts), the share that fail
     legality on **all three** realizations is 0.309 / 0.329 (C0), 0.315 / 0.342 (SGSS) and 0.387 / 0.397 (LAT40SG).
   - At the level of single realizations, **49–58% of precise realizations are illegal**.
   - **The cause is how each metric aggregates error.** Precision is a root-mean error over 11 frames × 2 objects against the
     nearest sampled reference, so it averages local faults away. Legality takes the worst 2-frame window along the best legal
     path, so a locally impossible segment fails no matter how good the rest is.
   - The same threshold (4.361 px) is used for an average and for a maximum. Precise-but-illegal realizations have a median
     RMSE of 3.5 px but a median worst window of 5.5 px.
   - **Under PL, the V-C conclusion gets stronger.** s0_obs is worse than the best comparator (lp0) at **all six** arms, with
     every CI below 0. Under P, five of six CIs are below 0.
3. **Representation equivalence.** Measured on C0_s40, SGSS_s40 and LAT40SG_s40.
   - **Embedding similarity explains most of the effect.** A substitution's effect on the realizer is predicted by the
     embedding distance of the codes: cross-validated R² of 0.93 / 0.81 / 0.64.
   - **Genuinely interchangeable distinct codes are absent or rare.** 0% / 0% / 4.4% of embedding-far substitutions have a
     nearest-neighbour-level effect.
   - **No slot is ignored.** Every slot changes the realizer.
   - **What is ignored** is the variation *between posterior draws of the same future*: whole-plan KL is 0.11–0.24, against
     2.4–3.2 for a random plan.
   - **On trajectories, with matched substitutions and matched randomness,** magnitudes are sub-additive for two reasons:
     1. **vector cancellation** between slots: the norm of the summed single-slot displacements is 0.42–0.76 of the sum of
        their norms (noise-corrected);
     2. **genuine interaction:** for random pairs at 16 keys, the noise-corrected residual is ≈ 0.57 of the summed
        displacement, with residual power above 0.
   - Nearest-neighbour substitutions carry almost no trajectory signal (expected displacement 0.06–0.35 px).
   - **Equivalence is learnable from effects, but cheaply only through the realizer's predictive distribution.** Trajectory
     displacements need about 16 realizations per substitution to reach split-half reliability of about 0.6.
4. **Branching-intent evaluator.** The independent figures are reproduced: final-intent accuracy is 0.937 with no switch, 0.531
   with any switch and 0.235 when the last switch is in the final two frames.
   - The readout measures **net progress (heading)**, and it is applied to an outcome that is not identifiable when the switch
     is late.
   - An ideal observer (kNN over labelled simulator samples) does no better: 0.920 / 0.566 / 0.278.
   - Accuracy rises from 0.18 to 0.86 with the number of frames since the last switch.
   - The failed validation (`validation.json`, readout agreement 0.756) is preserved unchanged. §4 proposes how to fix the
     target, not the threshold.

5. **Research direction.** See `proposal/HIERARCHICAL_REVISABLE_CONCEPTS.md`, which proposes Hierarchical Revisable Concepts
   (HRC).
   - **Architecture:** one masked model over context, coarse concepts, fine concepts and video tokens, with independent mask
     rates per level. A posterior encoder is trained through the video likelihood plus an exact per-level rate to a factorized,
     context-only prior. Revision is driven by the model's own coarse-given-fine conditionals and gated by pseudo-likelihood.
   - **Novelty is modest at the component level.** The closest work is LARP/CRT, FlexTok and Token-Critic/ReMDM. The proposal
     is worth pursuing only if it beats G-FLAT / G-HIER.
   - **The first step is a training-free go/no-go** on the existing G-FLAT checkpoints (≤ 1.5 GPU-h), which needs your approval.


## 1. Item 1: the actual training signal (`r1_gradients.py`; C0_s40, SGSS_s40, LAT40SG_s40; 20 G1-eligible contexts each)

### 1.1 What was measured
- **The losses are rebuilt from the training code** for the final checkpoint:
  - **P**: the prior-row loss. Cosine count of hidden slots; visible slots hold the posterior code; all code tokens are hidden.
    The target is the soft q for C0/SGSS and the hard index for LAT40SG.
  - **R**: the realizer-row loss. CE under `LG.r_masks`: all 340 tokens hidden with probability 0.5, otherwise `train_masks`.
  - The training step uses T = P + R. Each term is a mean over its own rows, as in training.
- **Parameters.** All shared non-posterior parameters. The posterior's parameters are excluded; it is asserted that they do not
  affect log Q.
- **Two gradients per loss:**
  - **single-reference (obs):** the one observed future x_obs, averaged over 8 mask draws;
  - **expected (exp):** the mean over 16 simulator futures of the same context (the F2 valid-future samples) × 2 mask draws
    each. This approximates E_{x ~ p(x | c)}[∇L].
- **Effect on plans.** For the 16 sampled gate plans of each context, the change in path log Q (one fixed order) and in log p0 is
  computed under a step along −g.
  - Method: central finite difference along the unit direction, H = 1e-2, with exact parameter restore. Checks against 2H agree
    to a median of 0.6–1.5%.
  - The step is scaled by ‖g‖, i.e. the first-order effect of one SGD step at unit learning rate.
  - **Caveat:** training used AdamW. Its preconditioned step direction differs from −g, so the *realized* update below is the
    measure of what training actually did.
- **Realized update.** log Q under `gen_120k.pt` (step 3,750) vs `gen.pt` (step 7,500), the same plans and order.
  - **Caveat:** the plans were sampled from the final model, so their mean log Q rises by selection. The useful-vs-non-useful
    *difference* is not affected by this.

### 1.2 Results

| | C0_s40 | SGSS_s40 | LAT40SG_s40 |
|---|---|---|---|
| cos(P_obs, P_exp) | 0.33 [0.17, 0.48] | 0.41 [0.29, 0.52] | 0.25 [0.15, 0.36] |
| cos(R_obs, R_exp) | 0.54 [0.43, 0.64] | 0.55 [0.48, 0.63] | 0.52 [0.41, 0.62] |
| cos(P_obs, R_obs) / cos(P_exp, R_exp) | 0.05 / 0.12 | 0.02 / 0.15 | 0.00 / 0.10 |
| within-context Spearman of the effects, obs vs exp (T) | 0.51 [0.36, 0.67] | 0.50 [0.30, 0.69] | 0.45 [0.25, 0.63] |

**Does a step raise useful plans?** Within-context Spearman (plan's Δlog Q, its usefulness share), with 95% CI, and the share of
useful plans whose probability *decreases*.

| direction | def | C0_s40 | SGSS_s40 | LAT40SG_s40 |
|---|---|---|---|---|
| T_obs (the actual single-reference step) | P | 0.16 [0.03, 0.29]; dec 0.48 | 0.19 [0.06, 0.32]; dec 0.46 | 0.06 [−0.07, 0.19]; dec 0.47 |
| | PL | 0.08 [−0.06, 0.23]; dec 0.46 | 0.18 [0.03, 0.32]; dec 0.44 | −0.05 [−0.19, 0.10]; dec 0.54 |
| T_exp (the expected step over valid futures) | P | 0.15 [0.00, 0.28]; dec 0.48 | 0.29 [0.19, 0.40]; dec 0.45 | 0.22 [0.12, 0.32]; dec 0.39 |
| | PL | 0.05 [−0.07, 0.17]; dec 0.50 | 0.27 [0.15, 0.38]; dec 0.39 | 0.12 [0.00, 0.23]; dec 0.39 |
| P_obs (prior rows only) | P | 0.12 [−0.01, 0.25] | 0.16 [0.03, 0.28] | 0.05 [−0.09, 0.18] |
| R_obs (realizer rows only) | P | 0.12 [0.00, 0.23] | 0.15 [0.03, 0.26] | 0.01 [−0.12, 0.14] |
| P_exp | P | 0.09 [−0.04, 0.22] | 0.23 [0.14, 0.32] | 0.11 [−0.02, 0.22] |
| R_exp | P | 0.12 [−0.03, 0.26] | 0.25 [0.14, 0.37] | 0.22 [0.12, 0.32] |
| realized update (3,750 → 7,500), useful − non-useful Δlog Q (nats) | P | +0.95 [−1.41, 3.21] | +1.52 [−0.38, 3.95] | −0.63 [−2.89, 1.72] |
| | PL | −0.33 [−2.83, 2.16] | +0.16 [−2.36, 2.58] | −0.48 [−3.24, 2.72] |
| realized update, Spearman with usefulness | P / PL | 0.02 / 0.05 | 0.10 / 0.02 | 0.00 / −0.02 |

**The push proxy vs the actual step** (same 16 plans per context):

| | C0_s40 | SGSS_s40 | LAT40SG_s40 |
|---|---|---|---|
| Spearman (push, T_obs effect) within context | 0.31 [0.17, 0.43] | 0.26 [0.15, 0.37] | 0.46 [0.35, 0.57] |
| share of plans with push < 0 / with actual Δlog Q < 0 | 0.87 / 0.54 | 0.87 / 0.51 | 0.80 / 0.53 |
| sign agreement | 0.58 | 0.54 | 0.65 |

### 1.3 Interpretation
- **The proxy's ranking is partly right, but its sign is not.** The local logit-gradient push ignores the normalization and
  parameter sharing that redistribute probability across all plans.
  - The proxy says most plans, useful ones included, are pushed down.
  - The actual step moves about half of the sampled plans up and half down.
  - The statement "most useful plans are pushed down" (REPORT_CGCDIAG loss audit) is a statement about the proxy. It should not
    be read as a statement about training.
- **What the actual step does to useful plans is close to neutral.** Correlations with usefulness range from −0.05 to 0.19 for
  the real single-reference step, and are weaker under PL. Over the second half of real training, useful plans gained no more
  probability than non-useful ones.
- **Single-reference vs expected gradients.**
  - With one observed future, the per-context gradient is a noisy estimate of the expected one (cosine 0.25–0.55).
  - The expected gradient is more aligned with usefulness in SGSS and LAT40SG (+0.10 and +0.16 in ρ under P), but not in C0.
  - Even the expected step lowers 39–50% of useful plans.
  - So access to the full set of valid futures would not by itself make these losses favour useful plans. The deficiency is in
    the objective's target (code reproduction under these masks), not only in sampling noise.
  - Across a batch of 32 contexts the noise would average out, but the bias toward reproducing codes would not.
- **The two losses act on the shared parameters almost independently** (cosine ≈ 0–0.15). The realizer term's effect on useful
  plans is as large as the prior term's, and in LAT40SG's expected gradient it is larger.
- **Limits.**
  - The effect is first-order SGD, not AdamW. The realized update covers AdamW.
  - Path log Q is under one fixed order.
  - 20 contexts per arm; one seed per family.
  - The 16 plans are the model's own samples, not all useful plans.


## 2. Item 2: definitions of a useful plan

### 2.1 Verification (G1-eligible contexts; plans with y = 1, i.e. all 3 realizations precise)

| arm | good plans | share illegal on all 3 | share legal on all 3 | share of precise realizations that are illegal | share of plans useful under P / PL |
|---|---|---|---|---|---|
| C0_s40 | 1,845 | **0.309** | 0.362 | 0.490 | 0.524 / 0.189 |
| C0_s41 | 1,817 | **0.329** | 0.330 | 0.514 | 0.500 / 0.165 |
| SGSS_s40 | 1,981 | **0.315** | 0.334 | 0.508 | 0.538 / 0.180 |
| SGSS_s41 | 1,956 | **0.342** | 0.329 | 0.524 | 0.507 / 0.167 |
| LAT40SG_s40 | 1,776 | **0.387** | 0.292 | 0.571 | 0.466 / 0.136 |
| LAT40SG_s41 | 1,721 | **0.397** | 0.279 | 0.577 | 0.448 / 0.125 |

- The independent "≈ 31–34%" is reproduced for C0 and SGSS. LAT40SG is higher, at 39–40%.
- **This is not metric noise:**
  - the legality metric's held-out false-alarm rate on true futures is 1.17% (`metric_validation.json`);
  - the simulator references used here score 0.0% illegal (`r2_*.npz`, `ref_illegal_rate`).

### 2.2 Why the two criteria disagree (`tools/metrics.py`, `evalmetrics.py`, `r2_definitions.py`)

| | precision (`precise`) | legality (`legal`) |
|---|---|---|
| compared against | the nearest of the M **sampled** reference futures of the context | **every** legal path of the per-object state graph, all branches |
| trajectory | identity-ordered track (`track_legal`) | unordered detections, per object (the nearer detection explains each state) |
| aggregation | **root-mean** over 11 frames × 2 objects | **min over legal paths of the max** over 2-frame windows (mean of 2 frames) |
| threshold | RMSE ≤ 4.361 px | worst window ≤ 4.361 px |

- Legality is more lenient in its references and its tracking. It is much stricter in aggregation: it is a sup norm along the
  path, while precision is an average.
- **A realization is precise but illegal** when it stays close to one valid future on average but contains at least one segment
  that no physically legal path explains within 4.361 px. Typical cases are a transient jump, a wrong bounce or a late drift.
- The per-realization profiles agree with this. They are pooled over the six arms, and the ranges are across arms:

| realization class | median RMSE | median worst window | median max per-frame error vs matched reference | mean frames > 4.361 px vs matched reference | share with exactly one frame over | share whose max error is at frame 14 |
|---|---|---|---|---|---|---|
| precise & legal | 2.98–3.05 | 3.45–3.57 | 6.26–6.49 | 2.75–2.92 | 0.17–0.18 | 0.54–0.56 |
| precise & illegal | 3.51–3.57 | **5.44–5.66** | 7.36–7.59 | **4.06–4.17** | 0.04–0.06 | 0.46–0.49 |

- **Not single-frame glitches.** Only 4–6% of precise-illegal realizations exceed the tolerance in exactly one frame. On average
  four frames are off. The 2-frame window would halve a one-frame glitch anyway.
- **The faults sit late in the future.** The largest error falls in the last generated frame about half the time, in both
  classes. Precise-legal realizations also exceed 4.361 px in some frames against their matched sampled reference; they stay
  legal because another legal branch explains those frames.
- **Object proximity is a minor factor.** Minimum inter-object distance < 8 px occurs in 52–58% of precise-illegal realizations
  vs 47–50% of precise-legal ones.
- **Reading.** The three-realization precision criterion admits many futures that are "approximately right on average, but
  physically impossible somewhere". PL is the closer match to "useful plan" in the sense of a valid future: it keeps only
  12.5–19% of plans. P keeps 45–54%.

### 2.3 G1 and the loss audit under both definitions (exploratory; Spearman within context, then averaged)

The outcome per plan is the share of its 3 realizations that meet the definition. The comparator is the best of the
preregistered comparator set under that definition; it is lp0 in every cell.

| arm | ρ s0_obs (P / PL) | ρ lp0 (P / PL) | Δ s0_obs − best, P | Δ s0_obs − best, PL | Δ s0_best − best, PL |
|---|---|---|---|---|---|
| C0_s40 | 0.153 / 0.109 | 0.192 / 0.175 | −0.038 [−0.084, 0.008] | **−0.067 [−0.118, −0.015]** | +0.138 [0.091, 0.185] |
| C0_s41 | 0.151 / 0.085 | 0.241 / 0.252 | −0.090 [−0.142, −0.040] | **−0.168 [−0.223, −0.114]** | +0.050 [0.001, 0.099] |
| SGSS_s40 | 0.153 / 0.118 | 0.232 / 0.222 | −0.079 [−0.128, −0.031] | **−0.104 [−0.156, −0.052]** | +0.090 [0.046, 0.133] |
| SGSS_s41 | 0.117 / 0.084 | 0.210 / 0.227 | −0.093 [−0.140, −0.046] | **−0.142 [−0.193, −0.092]** | +0.095 [0.052, 0.137] |
| LAT40SG_s40 | 0.161 / 0.119 | 0.249 / 0.214 | −0.087 [−0.135, −0.039] | **−0.095 [−0.145, −0.046]** | +0.148 [0.108, 0.189] |
| LAT40SG_s41 | 0.214 / 0.138 | 0.287 / 0.254 | −0.073 [−0.121, −0.027] | **−0.116 [−0.163, −0.069]** | +0.107 [0.066, 0.148] |

- **s0_obs is weaker under PL than under P at every arm.** The realizer's likelihood of the one observed future tracks closeness
  on average, not physical validity.
- **s0_best (the best of 16 simulator futures) stays ahead of lp0 under PL at all six arms.** Consequence scoring against the
  *set* of valid futures carries information; scoring against a single reference does not. This is the same conclusion as the
  preregistered exploratory note, now under the stricter definition.
- **Legal-only definition (L).** s0_obs is 0.073–0.128 and lp0 0.203–0.269, so s0_obs is worse still.

**Loss audit (the preregistered local push proxy), under both definitions:**

| arm | good plans with push < 0, P / PL | bad plans with push < 0, P / PL | push good − bad, P | push good − bad, PL |
|---|---|---|---|---|
| C0_s40 | 0.841 / 0.844 | 0.912 / 0.888 | +0.013 [0.006, 0.020] | +0.007 [−0.001, 0.015] |
| C0_s41 | 0.879 / 0.891 | 0.959 / 0.934 | +0.017 [0.008, 0.025] | +0.008 [−0.001, 0.017] |
| SGSS_s40 | 0.850 / 0.863 | 0.938 / 0.904 | +0.026 [0.011, 0.040] | +0.006 [−0.012, 0.022] |
| SGSS_s41 | 0.857 / 0.871 | 0.929 / 0.904 | +0.026 [0.016, 0.036] | +0.022 [0.010, 0.034] |
| LAT40SG_s40 | 0.779 / 0.799 | 0.893 / 0.840 | +0.202 [0.106, 0.299] | +0.074 [−0.064, 0.214] |
| LAT40SG_s41 | 0.736 / 0.733 | 0.847 / 0.801 | +0.112 [0.018, 0.205] | +0.111 [−0.024, 0.248] |

- Under either definition, **most useful plans have a negative local push** (73–89%).
- The proxy's small preference for useful over non-useful plans shrinks under PL. Its CI includes 0 at five of six arms.
- Whether the *actual* gradient update behaves like this proxy is item 1: it does not. The actual step lowers only 51–54% of plans, and useful ones about as often as the rest (§1.2).

## 3. Item 3: representation equivalence from effects (`r3_equivalence.py`; C0_s40, SGSS_s40, LAT40SG_s40)

**Design.**
- **Part B (deterministic; 32 G1-eligible contexts × 20 slots).** Each slot of the observed future's posterior plan z_ref is
  replaced by one of:
  - **NN**, the nearest other code;
  - **QA1/QA2**, the two most probable *other* codes under q(· | x_obs): posterior alternatives;
  - **RA/RB**, two keyed random codes.

  The effect is the mean per-token KL between the realizer's first-pass predictive distributions over all 340 tokens, z_ref vs
  the substituted plan. No sampling noise is involved.
- **Whole-plan references:**
  - POST: an independent posterior draw of the same future;
  - RAND20: a random plan;
  - SHUF: another context's plan;
  - MASK: all slots hidden.
- **Part A (trajectories; 12 contexts; 4 keyed slots per context).**
  - NN and random substitutions as singles (4), pairs (6) and the joint 4-slot change (1).
  - Every variant, and the reference, is realized under the **same** realization keys: K = 4 for all three arms, plus a K = 16
    rerun for SGSS and LAT40SG.
  - Trajectories are identity-ordered by the evaluator's tracker. **Signed** displacement vectors (variant − reference, same
    key; 10 frames × 2 objects × 2 coordinates) are compared **before** any magnitude is taken.
  - Noise is separated from signal with split-half estimates over keys: for independent halves a, b, the dot product a·b is
    unbiased for ‖E‖².

### 3.1 Embedding similarity vs genuinely interchangeable codes (Part B)

| | C0_s40 | SGSS_s40 | LAT40SG_s40 |
|---|---|---|---|
| median KL: NN / posterior alternative / random | 0.00021 / 0.0023 / 0.031 | 0.0017 / 0.0036 / 0.029 | 0.0058 / 0.0083 / 0.045 |
| median embedding distance (1 − cos): NN / posterior alternative / random | 0.007 / 0.064 / 0.86 | 0.066 / 0.12 / 0.96 | 0.092 / 0.13 / 0.98 |
| Spearman (embedding distance, KL), pooled | 0.963 | 0.888 | 0.776 |
| cross-validated R² of log KL from log embedding distance (4 folds over contexts) | **0.93** | **0.81** | **0.64** |
| … adding the posterior probability of the substitute | 0.93 | 0.81 | 0.64 |
| embedding-far substitutions (beyond the median random distance) with an NN-level effect (≤ NN 95th percentile) | **0.000** | **0.000** | **0.044** |
| random substitutions with an NN-level effect | 0.011 | 0.040 | 0.120 |
| posterior alternatives with an NN-level effect | 0.27 | 0.65 | 0.81 |

- **Embedding similarity vs interchangeability.** In the two soft-target arms, effect-equivalence is embedding-local. Codes that
  are far apart in the codebook do not act alike.
  - In the argmin-VQ arm (LAT40SG), the embedding explains less: R² 0.64, and 4.4% of far substitutions are effect-equivalent.
  - So genuinely interchangeable distinct codes exist only there, and rarely.
- **Posterior uncertainty mostly lies within effect-equivalence neighbourhoods.** The posterior's own alternatives are
  NN-level in 27–81% of cases.
- **The posterior probability of a substitute adds nothing beyond embedding distance.**

### 3.2 Ignored information (Part B)

| | C0_s40 | SGSS_s40 | LAT40SG_s40 |
|---|---|---|---|
| whole-plan KL: POST / RAND20 / SHUF / MASK | 0.108 / 2.40 / 3.88 / 1.68 | 0.131 / 2.37 / 3.91 / 1.67 | 0.239 / 3.17 / 4.79 / 2.23 |
| coefficient of variation of per-slot random-substitution KL | 0.13 | 0.21 | 0.16 |
| slots with < 10% of the median sensitivity | 0 | 0 | 0 |

- **No slot is ignored.** All 20 slots matter to the realizer, with similar weight.
- **What the realizer ignores is the variation between posterior draws of the same future.** A fresh posterior draw changes the
  realizer's prediction 13–22× less than a random plan does.
- That is the representational fact behind PPL-4's "information lives in neighbourhoods". It is also the fact that makes
  exact-code credit (s0_obs and lq_post) a poor training target.

### 3.3 Additivity on signed trajectory vectors (Part A)

Displacements are in px per tracked position. Values are context-bootstrap estimates with 95% CIs. "Noise-corrected" values
are split-half point estimates.

| | C0 RAND (K=4) | SGSS RAND (K=16) | LAT40SG RAND (K=16) | LAT40SG NN (K=16) | SGSS NN (K=16) | C0 NN (K=4) |
|---|---|---|---|---|---|---|
| expected single-slot displacement | 0.78 [0.64, 0.94] | 0.79 [0.59, 1.04] | 0.83 [0.58, 1.23] | 0.35 [0.26, 0.49] | 0.21 [0.11, 0.36] | 0.06 [0.04, 0.09] |
| signal share of a single matched-key displacement | 0.31 | 0.22 | 0.23 | 0.16 | 0.07 | 0.06 |
| split-half reliability of a single displacement | 0.48 | 0.59 | 0.65 | 0.57 | 0.31 | 0.14 |
| raw cos(Σ singles, actual pair) | 0.90 [0.88, 0.92] | 0.86 [0.79, 0.92] | 0.87 [0.79, 0.92] | 0.87 [0.82, 0.92] | 0.76 | 0.74 |
| raw cos(Σ 4 singles, actual joint) | 0.87 [0.80, 0.92] | 0.78 [0.50, 0.94] | 0.78 [0.55, 0.93] | 0.87 [0.78, 0.94] | 0.79 | 0.61 |
| raw ‖joint‖ / ‖Σ singles‖ | 0.95 [0.84, 1.05] | 0.87 [0.74, 0.98] | 0.83 [0.67, 0.96] | 0.76 [0.62, 0.88] | 0.77 | 0.62 |
| residual power ‖E[pair − Σ]‖² (px²), noise-corrected | 0.02 [−0.62, 0.96] | **0.98 [0.25, 1.90]** | **1.42 [0.16, 3.60]** | **0.13 [0.003, 0.30]** | −0.23 [−0.63, 0.14] | ≈ 0 |
| summed power ‖E[Σ]‖² (px²), noise-corrected | 1.50 [0.93, 2.07] | 2.94 [1.54, 4.67] | 4.44 [1.28, 8.52] | 0.62 [0.23, 1.11] | 0.47 [−0.16, 1.26] | ≈ 0 |
| non-additivity ‖E r‖ / ‖E Σ‖, pairs (point) | 0.12 | **0.58** | **0.57** | 0.45 | no signal | no signal |
| non-additivity, 4-slot joint (point; residual-power CI includes 0) | 0.00 | 0.88 | 0.90 | 0.71 | 0.21 | no signal |
| cancellation ‖E Σ D_j‖ / Σ ‖E D_j‖ (point) | 0.42 | 0.74 | 0.76 | 0.70 | no signal | no signal |
| raw cancellation index (noise-inflated) | 0.59 | 0.63 | 0.62 | 0.61 | 0.63 | 0.65 |

- **Displacements are compared as vectors, before magnitudes.** The magnitude comparison ‖joint‖ vs Σ‖single‖ is strongly
  sub-additive everywhere: raw cancellation index about 0.6. That figure conflates three things:
  1. **Noise.** Single matched-key displacements are 69–94% noise at these key counts. Noise inflates Σ‖single‖ more than ‖Σ‖.
  2. **Cancellation.** Even noise-corrected, the single-slot expected displacements point in partly opposing directions: their
     sum is 42–76% of the sum of their norms. Changing different slots moves the trajectories in different directions, and
     their effects partly offset. This is **not** interaction.
  3. **Genuine interaction.** With 16 keys, the noise-corrected residual of pairs is above 0 for random substitutions in SGSS
     and LAT40SG, at about 0.57 of the summed displacement. The 4-slot joint estimates (0.88–0.90) have residual-power CIs that
     touch 0. With 4 keys, C0's interaction is not detectable.
- **Nearest-neighbour substitutions are trajectory-equivalent in C0 and SGSS.** Their expected displacement is ≤ 0.21 px and
  their signal is not distinguishable from 0. In LAT40SG they are detectable (0.35 px) and interact modestly.
- **Realization noise vs code effects.** Under different keys, the reference trajectory itself spreads by 2.0–3.3 px per
  position, against a ≤ 0.83 px expected effect of a single random slot change. Without matched randomness, single-code effects
  are invisible.

### 3.4 Can semantic equivalence be learned from effects on generated trajectories?

- **Yes in principle, but the trajectory signal is expensive.**
  - Distinguishing a single-code effect needs matched randomness and about 16 realizations per substitution to reach
    split-half reliability of about 0.6.
  - The realizer's predictive distribution measures the same thing deterministically (Part B), and embedding distance already
    predicts it (R² 0.64–0.93).
- **For design:** an effect-based equivalence signal should be computed on the realizer's distribution, not on sampled
  trajectories. In this generator it would mostly rediscover the embedding metric.
- **Interaction limits per-slot equivalence classes.** Random-code effects interact (≈ 0.57 non-additive for pairs), so whether
  two codes are equivalent in one slot can depend on the rest of the plan. Equivalence is a property of plans in context, not
  of codes in isolation.
- **Consequence for the proposal:** effect-equivalence is handled by metric neighbourhoods and rate canonicalization (HRC), not
  by an explicit equivalence model. The effect-calibration term remains a fallback (proposal §3.4) for representations like
  LAT40SG's, where embedding and effect diverge.


## 4. Item 4: the branching-intent evaluator (`bi_readout_audit.py`, 4,096 simulator samples)

| target | all | no switch (56.8%) | any switch (43.2%) | last switch in final 2 frames (12.4%) |
|---|---|---|---|---|
| readout vs **final** intent | 0.762 | 0.937 | 0.531 | 0.235 |
| readout vs **initial** intent | 0.723 | 0.937 | 0.441 | 0.679 |
| readout vs **dominant** intent (most frames) | **0.837** | 0.937 | 0.704 | 0.757 |
| ideal observer (kNN-5 over labelled simulator samples) vs final | 0.767 | 0.920 | 0.566 | 0.278 |
| ideal observer vs initial | 0.803 | — | 0.678 | — |

Readout accuracy on final intent, by frames since the last switch:

| frames since last switch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| accuracy | 0.18 | 0.29 | 0.42 | 0.49 | 0.55 | 0.72 | 0.81 | 0.86 | 0.86 |

- **The mismatch.** The readout is the landmark with the largest geodesic **net progress** from frame 4 to frame 14. That is a
  summary of where the agent went. The validation target is the **final** intent, which is where the agent *intends* to go
  after its last switch.
- **Switches take effect only at cell centres.** A switch in the last one or two frames therefore leaves almost no trace in the
  observed frames. The ideal observer is no better than the readout there (0.278 vs 0.235), so final intent is **not
  identifiable** from the frames in this case. The 0.80 target was being checked against a quantity that the data do not
  determine.
- **Readout vs dominant intent is 0.837.** The readout is a good heading statistic; it is the wrong label for final intent.
- **The preserved failure.** `results/branchintent/validation.json` (13 / 14 checks, readout agreement 0.756 FAIL) is unchanged,
  as is DESIGN.md §4.4. Its explanation there, "the limit is the environment, not the readout", is now sharpened: the limit is
  *identifiability of the target*, concentrated in late switches.
- **Proposed correction (for your approval; nothing applied).** A new, separately named validation would be one of:
  1. **Rename and recalibrate:** call the readout "heading" and validate it against dominant intent with the unchanged 0.80
     target, which it passes at 0.837. Intent calibration then uses heading frequencies of references vs samples. This is
     legitimate because the readout is applied identically to both.
  2. **Make the final intent identifiable:** forbid switches in the last k = 3 frames of the generated window, a simulator
     change. Then re-validate final intent at the 0.80 target.
  3. **Lengthen the window** so that every switch has at least 5 frames to act on, a simulator and cost change.

  I recommend (1) for its cost and (2) if intent switching is meant to be a primary test. Either way the target stays at 0.80,
  the old file stays, and the new validation gets a new file name.

## 5. What this changes and what it does not

- **Unchanged:** the V-C verdict; the decision not to train CGC; all earlier verdicts.
- **Strengthened:**
  - single-reference consequence scores (s0_obs) are not a usable training signal for plan usefulness, and are worse under the
    physically stricter definition;
  - consequence against the set of valid futures (s0_best) remains informative.
- **Corrected:** the loss audit's "most useful plans are pushed down" holds for the local proxy only. The actual training step
  is close to neutral toward useful plans, with a weak positive preference in two of three arms. Realized training did not
  favour useful plans (§1).
- **New for the design** (`proposal/HIERARCHICAL_REVISABLE_CONCEPTS.md`):
  - outcomes must be reported under P and PL;
  - credit to individual candidate plans assigned by the realizer is not the way to train the prior. An analytic rate to a
    context-only prior is proposed instead;
  - more valid futures per context would not fix the existing losses (expected-gradient ρ ≤ 0.29). Their target is what must
    change;
  - equivalence is handled as stated in item 3;
  - the branching-intent evaluator needs an identifiable target before it can test intent revision.
