# HRC: audit of §12, and proposal for Direction A (generation objective) and Direction B (learned upward revision)

Written 2026-12-31, after commit 5769a9f. **Status: analysis and proposal only.** No GPU job, training run, large
inference run or dataset generation was started for this document. Every number in §1–§3 comes from CPU analyses of
saved evaluation files and existing checkpoints (`hrc_audit12.py`, `hrc_audit_lik.py`, `hrc_traj_probe.py`,
`hrc_loss_scale_cpu.py`). Results files are in `results/hrc/audit12/`.

The analyses are post hoc and exploratory. They change no preregistered verdict:
- The §4 / §11 failures stand.
- The §12.7 / §12.9 verdicts (A narrowed, B objective hurts, C mixed, D yes, both dimensions not established) stand
  as computed.
- `results/hrc/exp12_analysis.json` is unmodified.
- confirm2, confirm3 and the Study 1 pool remain sealed.

Every GPU experiment in §4–§8 needs approval before launch.

## 1. Audit of commit 5769a9f (Part 1)

All values are reported as s40 / s41 unless a seed is named. Intervals are 95% paired bootstrap CIs. p-values are
one-sided permutation tests.

### 1.1 Spearman with average ranks (corrected analysis; the original is preserved)

- **What changed:** `hrc_analyze_exp12.spearman` ranked with `argsort(argsort(x))`, which gives tied values distinct,
  order-dependent ranks. `hrc_audit12.py` recomputes every Q2 / Q3 correlation with average ranks (scipy `rankdata`
  "average"). It keeps the original estimator side by side and uses the same bootstrap and permutation draw order.
- **What moved:** only the variable that is entirely tied, `rho_U_active_fine_slots` (an integer count). It goes from
  0.418 to 0.458 at s40 final, and from 0.387 to 0.397 at s41 final. Every other ρ, CI and p is unchanged at 3
  decimals: U has 1,004 distinct values out of 1,024, and the other variables are continuous.
- **Verdicts:** Q2 stays "no" and Q3 stays "yes" for HRCv2x, E2 at step 7,059 and E2 final, at both seeds.
- **Test:** `tests/test_hrc.py::audit12_rank_stats_cpu`. On a tied toy example, average ranks give 0.9487 and the
  argsort ranks give 1.0.

### 1.2 Q2: the shuffled-control discrepancy, and shuffling z² with z¹ fixed

**The discrepancy is confirmed.**
- §12.9 describes Q2 as "gain2_given_1 compared against its shuffled control".
- The code (`hrc_analyze_exp12.organization`) compares against **hiding** z²: share_fine_adds_nothing =
  mean(gain2_given_1 ≤ 0).
- `hrc_lik` never computes (true z¹, shuffled z²). The original Q2 answer stands as computed and is not re-scored.

**New measurement** (`hrc_audit_lik.py`, 512 contexts, nats per video of the true future, the same 4 keyed masks for
every condition):
- The true z¹* is visible in every condition. z² is either the posterior z²*, hidden, or shuffled, with matched mask
  randomness across conditions.
- There are two shuffles:
  - *donor*: z² taken from another context (roll by 1);
  - *matched donor*: z² from another context with an identical z¹* tuple. Such a donor exists for 68% / 37% of
    contexts.

| contrast (nats; > 0 means the true z² helps) | s40 | s41 |
|---|---|---|
| true z² vs hidden (the code's control) | 7.7 [6.0, 9.5] | 6.9 [5.3, 8.5] |
| true z² vs donor z² | 24.5 [20.1, 29.6] | 20.8 [17.0, 24.7] |
| true z² vs matched-donor z² | 22.6 [17.9, 27.7] | 21.7 [15.7, 28.9] |
| donor z² − hidden (cost of a wrong z²) | +16.8 [12.9, 21.3] | +13.9 [10.8, 17.1] |
| uniform-random z² − hidden | +1.3 [0.4, 2.1] | +3.7 [2.5, 5.0] |

| share where z² adds nothing | hide | donor | matched donor |
|---|---|---|---|
| s40 | 0.25 | 0.23 | 0.22 |
| s41 | 0.31 | 0.26 | 0.27 |

| ρ(U, gain) | hide | donor | matched donor |
|---|---|---|---|
| s40 | 0.11 (p 0.005) | 0.02 (p 0.30) | −0.03 (p 0.69) |
| s41 | −0.00 (p 0.53) | 0.01 (p 0.40) | 0.04 (p 0.25) |

**Reading:**
- Hiding and shuffling measure different things. A *wrong* fine plan is actively harmful, costing 14–17 nats more
  than no fine plan. So the true z²'s gain is three times larger against a shuffle than against hiding.
- A uniformly random z² costs much less than a donor z². The decoder treats an incoherent z² as weak evidence, and a
  coherent but wrong one as strong evidence.
- Under either control, the gain from z² does not grow with the context's uncertainty U. The small positive ρ at s40
  with hiding disappears under the shuffle. **Q2 "no" is robust to the choice of control.**

**Limitation:** the masks are generated per device (`keyed` uses `torch.Generator(device)`), so CPU masks differ from
the GPU masks in `lik.pt`. Means agree with `lik.pt` and token codes are equal (100% of z¹ codes; argmax agreement
99.8%), but per-video values differ (mean |Δ| 64–81 nats). Every contrast above is within one CPU job with shared
masks.

### 1.3 Erratum: the schedule-effect statement in §12.10

- §12.10 says the step-7,500 schedule effects (E2 − HRCv2x) had "CIs including or touching 0".
- That is wrong for s41 PRIOR VREF: −0.070 [−0.137, −0.004]. That CI **excludes 0**.
- s41 PRIOR LEGAL is −0.066 with CI upper bound 0.000, which touches 0.
- The s40 effects (LEGAL −0.027 [−0.094, 0.043], VREF −0.051 [−0.117, 0.016]) include 0.
- Corrected statement: at s41, E2 at step 7,500 is significantly below HRCv2x at 7,500 on PRIOR VREF. Every other
  schedule effect includes or touches 0. This is still expected mid-cosine, and no verdict depends on it.
- The erratum is recorded in PROTOCOL_HRC.md §12.11. The text of §12.10 is annotated, not rewritten.

### 1.4 The final s40 T1 failure, and what the shrinking vocabulary is

**s40 fails T1 at the final checkpoint:** kl1 = 1.81 < 2.0 (T1 flags when either level's KL falls below its floor).
This is reported as a failed gate. It does not change C's "s40 strengthens", which §12.9 defines on T3 and the
ablations, not on T1.

**Diagnostic trajectory at s40, steps 1,500 to 14,118:**

| measure | step 1,500 | step 14,118 |
|---|---|---|
| distinct z¹ codes in use | 131 | 20 |
| distinct z¹ tuples | 201 | 102 |
| posterior entropy Hq1 (nats) | 1.75 | 0.45 |
| kl1 (nats) | 2.52 | 1.66 |
| z¹ prior hit rate | 0.54 | 0.81 |
| z¹ true-vs-shuffled gain (nats) | 3.6 | 7.4 |

Over the same steps, the code vocabulary shrinks, the posterior sharpens, the prior predicts z¹ better, and z¹
becomes *more* useful to the decoder.

**Free bits:** all 8 z¹ slots are below λ = 0.5 nats per slot at both seeds and both checkpoints. E therefore gets
**no rate gradient on z¹** from the KL term; its z¹ is shaped only by reconstruction and the predictability
objectives.

**Final checkpoints, 1,024 dev2 videos:**

| | s40 | s41 |
|---|---|---|
| distinct z¹ codes / tuples | 28 / 345 | 5 / 686 |
| slots with > 90% of their mass on one code | 3 (slots 0, 2, 5) | 0 (top-code share 0.29–0.46) |
| z¹ information per nat of rate (step 7,059 → final) | 2.69 → 4.18 | 3.31 → 4.59 |
| slots whose unique contribution has CI > 0 (ablation: hide one slot, z² hidden) | 2 (slots 0 and 5, 0.11 and 0.08 nats) | 1 (slot 2, 0.40 nats) |
| T1 | **fails** (kl1 1.81) | passes (kl1 3.21) |

**Reading:**
- **s40 is a partial collapse that coexists with useful compression.** Three slots are nearly constant, yet the
  information per nat rises, and z¹'s total effect on the true future's likelihood stays large (Z1 vs NONE: 3.3
  nats).
- **s41 is productive combinatorial compression.** It uses only 5 codes, but its slots are balanced and it forms 686
  distinct tuples, i.e. information carried by combinations of slots.
- **Both seeds' slots are largely redundant.** Each slot's unique contribution is ≤ 0.4 nats, against a 3–5 nat
  total for z¹.
- **Detection rule going forward:** report T1 and the per-slot dominant-code share together. A T1 failure with
  rising information per nat is not a dead level, but it does mean fewer independent coarse decisions.

### 1.5 Independent trajectory probes (exploratory; results pending)

D's two targets were near duplicates. Motion = (final − frame-4 position) / 10, and the frame-4 position was a
context feature, so D effectively tested **one** target, final position.

`hrc_traj_probe.py` probes 2,048 dev2 contexts for these targets:
- intermediate positions (frames 7 and 10);
- first-contact time (first change of a digit's per-frame displacement, i.e. a wall bounce);
- whether any contact occurs;
- the number of direction changes;
- the velocity before and after the first contact;
- D's two targets, for comparison.

**Two context baselines:**
- **lin:** D's linear simulator context.
- **lin+bayes:** lin plus E[target | c], the mean over the 64 valid reference futures. This is a Monte Carlo
  Bayes-optimal context-only predictor. A gain over it is information about *this* future, not a linearization of
  context information. The bounce geometry makes the future non-linear in the context.

**Positive controls:**
- the true future's 340 tokens;
- the target plus Gaussian noise of equal variance.

**Permutation counts:** the first run (lin, deterministic one-hot) used 1,000 permutations, giving p resolution
1/1001 ≈ 0.001. The remaining runs use 200 permutations (resolution 1/201 ≈ 0.005), with user approval
(2026-12-31), because a 1,000-permutation run took about 2.8 h under CPU contention. The first run's p-values are
carried over verbatim from its log. All of these results are exploratory.

**Completed so far (s40, lin baseline, one-hot):**

| target | gain in R² over lin |
|---|---|
| intermediate positions | +0.114 (p 0.001) |
| motion | +0.145 (p 0.001) |
| final position | +0.315 (p 0.001) |
| velocity after contact | +0.014 (p 0.001) |
| velocity before contact | −0.000 (p 1.0) |
| contact time | −0.068 |
| any contact | −0.066 |
| direction changes | −0.045 |

Negative gains mean adding the codes made the ridge fit worse.

<!-- TRAJ_RESULTS -->

The lin+bayes rows, which decide whether these gains are future-specific, are pending.

### 1.6 Loss scale of pooled-cosine vs ARDM reconstruction (Direction A evidence)

`hrc_loss_scale_cpu.py`: 256 dev2 videos × 8 masks, on the trained E2 s40 generator and on a fresh initialization
(seed 40).

| | pooled-cosine | ARDM | ratio |
|---|---|---|---|
| at initialization | (equal) | (equal) | 1.000 |
| trained E2 s40 | 942 nats per video | 803 | 1.174 |

- The two weightings integrate to the same total weight over mask levels, which the 1.000 at initialization confirms.
- After training, pooled-cosine is 17% larger. Its weight w(x) = x/√(1−x²) concentrates on high mask fractions, and
  per-token CE rises from 2.04 at 0–10% masked to 3.15 at 90–100%.
- For Direction A, the reconstruction term would therefore weigh about 1.17× more against the concept objectives at
  E2's operating point. §4.4 monitors this rather than rescaling.

### 1.7 B1 evidence from existing checkpoints (oracle opportunity; not achievable improvement)

Every number here uses the posterior z¹* of the TRUE future, scored by the likelihood of that one future. It shows
that an opportunity exists. It does not show that the opportunity can be found at inference.

| | s40 | s41 |
|---|---|---|
| share of z¹ slots where the prior plan differs from z¹* | 0.27 | 0.64 |
| contexts with any differing slot | 0.79 | 0.98 |
| replace one differing slot with its z¹* value (z² hidden; nats; < 0 better) | −3.4 [−4.4, −2.4] | −2.9 [−3.5, −2.4] |
| share of single edits that improve / harm | 0.70 / 0.30 | 0.66 / 0.34 |
| best single edit per context | −4.6 [−6.6, −3.1] | −5.0 [−6.6, −3.7] |
| replace all differing slots | −6.8 [−10.9, −3.7] | −7.9 [−12.2, −4.2] |
| (sum of single edits) − (all at once) | −2.2 [−3.7, −1.2] | −7.1 [−10.6, −4.4] |
| p(z¹* \| c, z²*) − p_fac(z¹* \| c), NLL per slot (untrained role V) | −0.004 [−0.030, 0.022] | +0.006 [−0.022, 0.032] |
| coarse hit rate: factorized / given z²* | 0.80 / 0.81 | 0.48 / 0.49 |

**Reading:**
1. **Coarse edits toward the truth help, but are not safe.** Even oracle single-slot edits harm the true-future
   likelihood a third of the time. Edits interact: the sum of single edits overstates the joint edit, strongly at
   s41. A revision mechanism must therefore score whole edited plans, not slots independently.
2. **Fine concepts currently carry no usable information about coarse ones.** M's coarse-given-fine conditional is no
   better than the factorized coarse prior, even when it is given the true future's z²*. Role V was never trained,
   so this is expected. It means **upward information flow must be trained (B2)**. It cannot be read out of the
   current model.
3. Whether revising coarse and regenerating fine beats resampling fine alone, and the effects on validity, identity,
   trajectory and diversity, **cannot be answered from saved results**. These need generation, which is what B-opp
   (§5.6) is designed to measure.

## 2. What REGEN shows (Part 2)

**Definitions:**
- **REGEN:** the true future's z¹*, then z² regenerated by the prior given (c, z¹*), then video.
- **FULL:** z¹* and z²*.
- **COARSE:** z¹*, z² hidden.
- **FINE:** z²*, z¹ hidden.
- **PRIOR:** the ordinary prior plan.
- **NOPLAN:** both levels hidden.
- **SWAPZ1_REGEN:** another context's z¹*, then regenerated z².

All on 512 contexts, one sample each, paired.

### 2.1 Paired generation contrasts

| contrast | LEGAL s40 | LEGAL s41 | VREF s40 | VREF s41 |
|---|---|---|---|---|
| REGEN − NOPLAN | **+0.088** [0.039, 0.137] | **+0.129** [0.080, 0.180] | **+0.084** | **+0.105** |
| REGEN − COARSE | +0.041 [−0.006, 0.088] | **+0.092** [0.045, 0.141] | +0.037 | +0.020 |
| REGEN − SWAPZ1_REGEN | **+0.080** [0.037, 0.119] | **+0.150** [0.104, 0.197] | **+0.107** | **+0.098** |
| REGEN − PRIOR | +0.004 [−0.047, 0.053] | **+0.051** [0.004, 0.100] | −0.002 | +0.035 [−0.006, 0.076] |
| FULL − REGEN | +0.049 [−0.004, 0.100] | +0.020 [−0.025, 0.064] | +0.020 | +0.033 |

Bold means the CI excludes 0.

**Other metrics:**
- **Identity (IDN):** no contrast differs, except REGEN − NOPLAN at s41 (−0.068 [−0.121, −0.021]; planning costs a
  little identity).
- **Trajectory error on the undetermined part (privileged; uses the true future):**
  - REGEN beats PRIOR by −1.07 / −1.68 px and SWAPZ1_REGEN by −1.66 / −2.35 px.
  - FULL beats REGEN by −2.80 / −2.10 px.
  - REGEN − COARSE is +0.28 / +0.21 px (CIs include 0).
- **Diversity:** REGEN has one sample per context, so its diversity is **not measurable** from saved results. The
  closest available is the prior with z¹ fixed and z² resampled. Its spread of final positions is 0.79 / 0.72 of
  independent prior samples, so fixing the coarse plan removes about a quarter of the outcome variance.

**Share of the FULL − NOPLAN LEGAL gap recovered:**

| | s40 | s41 |
|---|---|---|
| REGEN | 0.64 | 0.87 |
| PRIOR | 0.61 | 0.53 |
| FINE | 0.56 | 0.51 |
| COARSE | 0.34 | 0.25 |
| SWAPZ1_REGEN | ≈ 0 | ≈ 0 |

### 2.2 Mechanism: coarse-to-fine organization, direct coarse effects, or plausible filler?

The generation contrasts cannot separate these, because REGEN changes both "which z²" and "whether any z² is shown".
A likelihood factorial on the true future (512 contexts, shared masks; nats; < 0 means better) can:

| contrast | what it isolates | s40 | s41 |
|---|---|---|---|
| z¹*+REGEN z² − z¹*+prior-plan z² | is a z² generated *from z¹** better than a plausible z² not informed by z¹*? | −0.72 [−3.06, 1.69] | −0.72 [−2.72, 1.30] |
| z¹ hidden: REGEN z² − prior-plan z² | z¹*'s effect reaching the video **only through** generated z² | −1.6 [−4.1, 0.8] | **−2.4** [−4.7, −0.2] |
| z¹* visible − hidden, REGEN z² fixed | z¹*'s **direct** effect | **−2.6** [−3.7, −1.6] | **−3.3** [−4.5, −2.2] |
| z¹*+prior-plan z² − z¹*, z² hidden | cost of filling z² with a plausible uninformed plan | **+4.9** [3.1, 6.8] | **+3.1** [1.6, 4.9] |
| z¹*+uniform-random z² − z¹*, z² hidden | cost of filling z² with random tokens | **+1.3** [0.4, 2.1] | **+3.7** [2.5, 5.0] |
| z¹*+REGEN z² − z¹*, z² hidden (REGEN vs COARSE) | | **+4.2** [2.4, 6.0] | **+2.4** [0.9, 4.1] |
| FULL − z¹*+REGEN z² | | **−11.9** | **−9.3** |
| z¹*+REGEN z² − PRIOR | | **−6.5** | **−9.0** |

**Plan-space coupling:**
- When z¹ is swapped, 79% / 81% of regenerated z² slots stay equal, even in contexts where the swap changes z¹.
- The prior over z² moves only 0.12 / 0.10 nats per slot.

**Reading:**
1. **Top-down coarse-to-fine information is small.** A z² generated from z¹* is not detectably better than a plausible
   z² from an unrelated plan (−0.7 nats at both seeds, CIs include 0). In the REGEN pipeline, z¹*'s total effect is
   −4.2 / −5.8 nats. Of that, the channel z¹* → z² → video is −1.6 / −2.4 nats (38% / 42%), and the CI excludes 0 only
   at s41.
2. **Most of the coarse plan's effect is direct** (about 60%). Showing z¹* to the video decoder is worth 2.6–3.3 nats
   on top of the regenerated z².
3. **In true-future likelihood, any non-posterior z² costs fit,** whether REGEN, plausible or random. Yet REGEN beats
   COARSE in *generation* LEGAL, significantly at s41. The generation benefit of filling z² is therefore not explained
   by information about this future. It is consistent with **supplying a complete, in-distribution plan**: the
   decoder generates more legal videos when conditioned on some coherent fine plan than when the fine slots are
   hidden.
4. **REGEN does not prove a hierarchy.** Its advantages are best explained by direct effects of the coarse codes plus
   a "plausible filler" effect, with a small coarse-to-fine component that is significant at s41 only.
   **The T3 verdict (fails at both seeds) is unchanged.**

**Matched generation control (proposed; GPU, about 0.05 union h for both seeds; needs approval):** generate video from
"z¹* + z² from an independent prior plan of the same context" (Z1_Z2PRIOR) and "z¹* + uniform-random z²", on the same
512 contexts and keys as REGEN.
- If REGEN − Z1_Z2PRIOR has a LEGAL CI including 0 while REGEN − COARSE stays positive, the REGEN generation gain is a
  filler effect.
- A coarse-to-fine organization requires REGEN > Z1_Z2PRIOR.

## 3. What the fine KL–uncertainty correlation reflects (Part 3)

### 3.1 True videos (stored, average ranks)

| ρ with context uncertainty U | s40 | s41 |
|---|---|---|
| KL² | 0.47 | 0.46 |
| sampled CE(q², p²) | 0.42 | 0.26 |
| posterior entropy H(q²) | 0.09 | 0.00 |
| prior hit rate | −0.35 | −0.26 |
| decoding gain of z² (vs hidden) | 0.08 | 0.03 (n.s.) |
| decoding gain of z² (vs shuffled) | 0.04 (n.s.) | 0.04 (n.s.) |

KL² rises with U through the cross-entropy term (the prior's surprise), not through posterior entropy. The decoding
value of z² does not rise with U.

### 3.2 Valid-future decomposition (16 simulator futures per context, 256 contexts)

For each context c, with q_k the posterior for future k and q̄ the average of q_k over the 16 futures, the following
identity holds exactly per slot:

mean_k KL(q_k ‖ p) = I(z; future | c) + KL(q̄ ‖ p)

- **I** is information: how much the posterior differs *across valid futures*.
- **M** is mismatch: how far the average posterior sits from the prior.

Joint information over slots is bracketed by InfoNCE (lower) and leave-one-out (upper) estimators. Level 2 is
computed within groups of futures that share an identical sampled z¹ tuple, so that the prior p(z² | c, z¹) is
common.

| | s40 L1 | s41 L1 | s40 L2 \| z¹ | s41 L2 \| z¹ |
|---|---|---|---|---|
| mean KL | 1.71 | 3.16 | 6.58 | 5.55 |
| per-slot information ΣI | 1.33 | 2.47 | 4.20 | 2.25 |
| per-slot mismatch ΣM | 0.38 | 0.69 | 2.38 | 3.30 |
| joint information bracket [lower, upper] | [0.65, 0.84] | [1.08, 1.43] | [1.18, 6.19] | [0.63, 6.66] |
| ρ(U, KL) | 0.41 | 0.57 | 0.66 | 0.50 |
| ρ(U, ΣI) | 0.54 | 0.73 | 0.65 | 0.47 |
| ρ(U, ΣM) | −0.14 | −0.41 | +0.11 (p 0.048) | +0.21 (p 0.012) |
| ρ(U, joint information, lower / upper) | 0.55 / 0.60 | 0.85 / 0.86 | 0.53 / 0.68 | 0.38 / 0.58 |
| share of futures in a group of ≥ 2 | — | — | 0.53 | 0.14 |

**Reading:**
1. **Coarse level:** the KL–U correlation reflects **information about which valid future occurs**. Information rises
   with U (ρ up to 0.86 for the joint bounds at s41), while prior mismatch *falls* with U.
2. **Fine level:** it reflects **both**. Information carries most of the correlation (ρ 0.65 / 0.47). Mismatch is a
   smaller, positive contribution (ρ 0.11 / 0.21), and mismatch is a larger share of the fine KL at s41 (3.3 of 5.6
   nats).
3. **Information is not usefulness.** The fine posterior distinguishes futures more where U is high, but the
   decoder's gain from z² does not grow with U (§1.2, §3.1). So the fine level encodes more about uncertain futures
   without the decoder using that extra information.
4. **Per-slot redundancy:** at level 1, ΣI exceeds the joint upper bound (1.33 vs 0.84; 2.47 vs 1.43). The slots
   carry overlapping information, consistent with §1.4.

**Estimator assumptions and limitations:**
- q is the amortized posterior encoder, an approximation of the true posterior.
- p is p_fac, the factorized prior used in the logged KL, not the sampling prior.
- The 16 futures stand in for p(v | c). Every information estimate is capped at log 16 = 2.77 nats, and the InfoNCE
  lower bound cannot exceed it. Information above 2.77 nats is invisible, so fine-level information is
  **underestimated**, and the level-2 brackets are very wide.
- Because q factorizes over slots given v, ΣI ≥ joint information and ΣM ≤ joint mismatch.
- Level 2 uses only futures in z¹ groups of size ≥ 2: 53% of futures at s40 and only 14% at s41. The s41 level-2
  estimates come from a selected subset of contexts with low coarse diversity and may not generalize.
- The sampling of z inside the bounds is Monte Carlo (S = 256 per estimate). The posteriors for each future are
  exact.
- `tests/test_hrc.py::audit12_info_mismatch_decomposition_cpu` checks the identity (error 0) and shows the bounds'
  looseness on a toy case (deterministic posteriors: lower bound log 16 = 2.77, upper bound 27.6).

## 4. Direction A: HRC with G-FLAT's reconstruction weighting (HRC-P)

### 4.1 What changes and what is fixed

| component | E2 (HRC v2 recipe) | HRC-P (proposed) |
|---|---|---|
| architecture | M (684 tokens, D = 320, 8 layers) + E (2 layers, d = 160), 8 + 16 slots × 256 codes | unchanged |
| roles and shares (SHARES_V2) | R .25, R1 .10, R2 .05, R0 .05, A/B/P .15 each, RH .10 | unchanged |
| role weights | R 1, R1 .25, R2 .10, R0 .10, A/B/P 1, RH .25 | unchanged |
| direct video rows per step | 17 (R 8, R1 3, R2 2, R0 1, RH 3) | unchanged |
| steps, schedule | 14,118 steps, warm-up 282 (2%), cosine, lr / optimizer / clip as E2 | unchanged |
| mask of R / R1 / R2 / R0 rows | k ~ U{1..340} (ARDM) | **k = ⌈340 cos(πu/2)⌉, u ~ U(0,1) (G-FLAT's `flat_masks`)** |
| per-role reconstruction estimator | mean over the role's rows of 340 · mean_hidden CE | **340 · (Σ_rows Σ_hidden CE) / (Σ_rows k), pooled within the role** |
| RH rows | v fully hidden (k = 340) | unchanged (pooling within RH equals the per-row mean) |
| 10% visible-code corruption | R-type rows | unchanged |
| concept objectives A (KL z¹), B (KL z²), P (within-level prior) | free bits λ = 0.5, split gradients | unchanged |
| gradient isolation (detached inputs in B / P / V; E's rate gradient only through q) | as `hrc_loss` | unchanged |
| relaxed Gumbel warm-up (1,500 steps, τ 1.0 → 0.3), RH anti-collapse | on | unchanged |
| revision (role V) | share 0 | share 0 (no revision in this experiment) |
| evaluation | §12 protocol (fwd2 2,048 contexts, cond, fixc, post, lik, curve2) | unchanged |

Only two things change, both inside the realizer term of the four R-type roles: the mask distribution and the
pooling of cross-entropy. Pooling is **within each role**, so the role weights, and therefore the balance between
the realizer and the concept terms, keep their meaning. Pooling across roles, as G-FLAT does over its single role,
would silently re-weight R1 / R2 / R0 by their hidden-token counts.

**E1 did not isolate anything.** Relative to G-FLAT, E1 changed four things at once:
- the mask distribution (cosine → uniform k);
- the normalization (pooled → per-row mean);
- the role weighting (one role → R / R1 / R2 / R0 / RH with weights);
- the share of fully masked rows (0 → 6 of 32 RH rows).

Its "objective hurts" verdict refers to that bundle. HRC-P changes only the first two, inside HRC, and keeps HRC's
roles and RH rows. If HRC-P closes the gap, the cause is still not uniquely the masks or uniquely the pooling. A 2 × 2
factorial (cosine masks with per-row mean; uniform masks with pooling) would separate them; §8 costs it as optional.

### 4.2 Objective

For a role r with rows I_r, hidden sets H_i (|H_i| = k_i) and per-token cross-entropies ℓ_it
= −log p_M(v_t | c, z_vis(r), v_{¬H_i}):

- E2: L_r^ARDM = (1/|I_r|) Σ_{i∈I_r} N · (1/k_i) Σ_{t∈H_i} ℓ_it, with k_i ~ U{1..N}.
- HRC-P: L_r^P = N · (Σ_{i∈I_r} Σ_{t∈H_i} ℓ_it) / (Σ_{i∈I_r} k_i), with k_i = ⌈N cos(πu_i/2)⌉.

The total loss is unchanged otherwise: (1/N) Σ_r W_r L_r + A + B + P terms, exactly as `hrc_loss.step_loss`.

**Weight over mask levels.** Write x = k/N and CE(x) for the expected per-token cross-entropy at mask level x.
- E2: E[L^ARDM] = N ∫ CE(x) dx. Every level gets weight 1.
- HRC-P, for large batches: E[L^P] → N ∫ w(x) CE(x) dx, with w(x) = x p_cos(x) / E[x], p_cos(x) = (2/π)/√(1−x²) and
  E[x] = 2/π. So w(x) = x / √(1−x²).
- Both weightings integrate to 1 over (0, 1]. In expectation the two estimators put the **same total weight** on
  reconstruction and differ only in how it is spread:
  - pooled cosine moves weight toward heavily masked states (w → ∞ as x → 1);
  - it removes weight from lightly masked ones (w → 0 as x → 0).

Heavily masked states are where an any-order sampler spends its first, plan-committing passes. This gives a concrete,
testable explanation of why G-FLAT's recipe generates better while ARDM is the better likelihood estimator.

### 4.3 Consequences for the likelihood-bound interpretation (explicit)

1. **The training objective is no longer an ELBO.**
   - E2's realizer term is an unbiased estimate of the any-order autoregressive bound, E[L^ARDM] ≥ −log p_mix(v | c, z).
   - E2's training total, L^ARDM + KL₁ + KL₂ (with λ = 0 and without the auxiliary roles), is the negative ELBO.
   - HRC-P's realizer term is a level-reweighted bound with weight w(x) ≠ 1, and is not a bound on −log p. The
     training total is therefore not a variational bound, and minimizing it does not maximize a likelihood bound.
2. **The rate–distortion reading changes.** In E2, the A/B weight of 1 against the realizer term had the ELBO's
   meaning: one nat of rate traded for one nat of distortion. In HRC-P, one nat of KL trades against w-weighted
   distortion, which counts heavily masked reconstruction more. This is a different operating point, not a
   different unit: the units are still nats per video.
3. **Evaluation-time likelihoods remain valid.**
   - `hrc_lik` measures L^ARDM with uniform k for any trained model. The bound L^ARDM + KL₁ + KL₂ ≥ −log p_mix(v | c)
     holds for the HRC-P model whatever objective produced it.
   - The gains (rec_none − rec_full, true − shuffled) remain model-based information measures.
   - Bounds become comparable across E2 and HRC-P only as bounds. HRC-P is expected to have a looser uniform-k bound
     because it trains lightly masked levels less. That is not evidence of worse generation.
4. **Reported as such.** The protocol text will state that HRC-P's "bound" is an evaluation quantity only. It will
   not call HRC-P a variational model with an ELBO training objective.

### 4.4 Loss-scale control (so that the concept signal is not overwhelmed)

- **By construction**, the expected total reconstruction weight is the same (∫w = 1). The realizer's value changes
  only through CE(x). Its measured value, from the CPU check `results/hrc/audit12/loss_scale_HRCe2_s40.json` on the E2
  checkpoint and at initialization, is reported in §1.6.
- **Preregistered monitoring, with no mid-run adjustment.** At steps 1,500 / 3,750 / 7,059 / 14,118, `hrc_diag`'s
  gradient-flow block (already instrumented) reports four norms:
  - realizer → E_level1;
  - realizer → E_level2;
  - rate_B → E_level2;
  - prior_P → M_z.

  Each is compared with E2 at the same step. A flag is raised if (a) the ratio realizer-to-E over rate-to-E departs
  from E2's by more than a factor of 2, or (b) the T1 collapse test fires. Flags are reported; the run is not modified.
- **Not done: rescaling the realizer by a measured constant.**
  - A constant does not change the direction of any gradient, only its share against the KL terms.
  - The ∫w = 1 argument already matches the shares in expectation.
  - A constant chosen from E2's checkpoint would be a fitted hyperparameter.
  - If (a) fires, the honest next step is a reported, separately approved rescaled arm, not a silent fix.

### 4.5 Draft decision rules (to be preregistered before launch, same margins as §12)

- *Generation*: HRC-P PRIOR vs G-FLAT final, Δ ≥ −0.03 (point estimate) in LEGAL and VREF at both seeds ("matches").
  Also reported: Δ vs E2 (paired), and Δ vs G-HIER.
- *Representation*: the §12.9 four criteria (i)–(iv), unchanged. T1 / T3 / T4 as §4.
- *Did the change help*: HRC-P − E2 ≥ +0.03 with CI > 0 in LEGAL at both seeds.
- *Concepts retained*: the true − shuffled gains of both levels CI > 0, and gain2_given_1 CI > 0, at both seeds.
  A run whose generation improves while its concepts lose information is reported as a trade-off, not a success.

### 4.6 Compute-matched comparison

E2 and HRC-P use 25.3 training PFLOPs, against 12.7 for each baseline. Two options:

| option | what | GPU (union h, 2 seeds) | answers |
|---|---|---|---|
| CM-base | G-FLAT retrained to 25.3 PF (14,917 steps; same recipe and seeds) | ≈ 1.9 train + 0.2 eval | Is HRC-P better than a G-FLAT given the same training compute? (the stronger test) |
| CM-hrc | HRC-P with a 7,094-step schedule (12.7 PF, 120 k video rows) | ≈ 1.1 train + 0.4 eval | Is HRC-P competitive at the baselines' compute (with half their video exposure)? |

**Recommendation: CM-base for G-FLAT.**
- Run concurrently with HRC-P on the GPU (the ledger counts union hours).
- G-HIER-CM adds about 1.9 h and is deferred unless budget remains.
- The existing E3 plan (7,924 steps, matched to HRCv2x) is superseded by CM-base, because HRC's compute is now E2's.

## 5. Direction B: learned upward revision of concepts during generation

### 5.1 What the existing checkpoints can and cannot show

M is already an any-order masked model over [c | z¹ | z² | v]. Mechanically, it can be asked for p(z¹ | c, z²) by
hiding z¹ and showing z². But that conditional was **never trained**:
- role V (coarse-given-fine) has share 0 in every run;
- the R2 rows show z² with z¹ hidden, but put no loss on z¹.

So the existing checkpoints cannot perform learned upward revision. B1 evidence from them (§1.7) is limited to:
- **(a) oracle opportunity**: does replacing single coarse slots improve the outcome?
- **(b) whether fine concepts carry information about coarse errors**: what M's untrained conditional does, and the
  plan-space coupling in §2;
- **(c) what a training-free achievable proxy could do**, proposed in §5.6 as B-pilot.

### 5.2 Formulation: consequences, not posterior codes

- **Plan and outcome.** A plan is z = (z¹ ∈ [256]⁸, z² ∈ [256]¹⁶). Its outcome is the distribution
  p_θ(v | c, z) of the 4-pass realization.
- **Consequence functional.** Q(c, z) = E_{v ∼ p_θ(v|c,z)} [ s(v; c) ], with
  s = ½·1[legal] + ½·1[within ε of SOME valid future of c].
  - These are the LEGAL and VREF tests: the legal-trajectory graph, and the 64 reference futures (`ev.refs`).
  - Identity and trajectory error are reported, not optimized, so that they act as held-out checks against reward
    hacking.
- **Multiple valid futures.**
  - Q never compares with one observed future or with q(z | c, v_true). Two plans with different codes that both
    yield valid futures have equal Q.
  - Revision is rewarded only when it moves a plan from invalid toward valid outcomes. It is not rewarded for moving
    toward "the" posterior.
  - The single-future posterior is used only as a cheap, dense auxiliary signal (L_V0 below), and an arm without it
    is part of the design.
- **Natural imperfect plans.** Training plans are the model's own prior draws ẑ ∼ p_θ(z | c), not corrupted
  posterior codes. That is the input distribution revision meets at inference. It also exposes the "preservation
  bias" documented for token-level self-correction (SCOPE, 2026), here: z² generated from a wrong z¹ carries traces of
  that z¹.

### 5.3 Architecture HRC-R (same M; three additions)

**Sequence.** [c (320) | z¹ (8) | z² (16) | v (340) | REV (1)] = 685 tokens, width D = 320. Attention is full and
bidirectional, as in M. Visibility is expressed by [MASK] inputs, not by attention masks, exactly as now. The [REV]
token attends to and is attended by all tokens.

**Additions.**
1. **Revision-state embedding.** e_rev ∈ ℝ^{2×D}, added to the input of each z¹ slot (B, 8, D) and each z² slot
   (B, 16, D):
   - 0 = "first fill or kept";
   - 1 = "masked for revision: the visible lower level was generated under a different value of this slot".

   This lets M distinguish an initial fill (z² absent) from an upward revision (z² present but stale).
2. **[REV] token and heads.** A learned input vector r₀ ∈ ℝ^D at position 684. Its output h_rev (B, D) feeds:
   - the value head V(h_rev) ∈ ℝ, a prediction of Q(c, z);
   - the slot-inconsistency head u = U(h_z¹) ∈ ℝ^{B×8}, read from the z¹ slot outputs: the predicted gain of revising
     each coarse slot;
   - the dependency head d = Dp(h_z²) ∈ ℝ^{B×16}, read from the z² slot outputs: which fine slots must be regenerated
     after a coarse change.
3. **No new generator.** The upward proposal p_θ(z¹_S | c, z¹_{¬S}, z², rev = 1) is M's existing z¹ head under a new
   visibility pattern. Downward regeneration p_θ(z²_D | c, z¹′, z²_{¬D}) is M's existing z² head. Revision is the
   model's own conditional, not an attached repair network (B3).

**Output shapes per pass:**
- lv (B, 340, 1024);
- l1 (B, 8, 256), l2 (B, 16, 256);
- V (B,), u (B, 8), d (B, 16).

**Parameter overhead.** e_rev 640, r₀ 320, three linear heads ≈ 1k. Negligible against 12.97 M.

### 5.4 Training objectives and gradient paths

All terms are added to HRC-P's loss on a fine-tuning phase (§5.6). Plan inputs are detached everywhere in revision
terms (as in roles B and P), so **no revision gradient reaches E**. This preserves the gradient isolation: E is never
shaped to make plans easy to revise.

- **L_V0, dense posterior-anchored correction** (the existing role V, extended to natural errors). Take a training
  video (c, v), z* ∼ q(z | c, v) and a slot set S ⊆ [8] (|S| ∼ U{1..3}).
  - Construct a stale plan: replace z*¹_S by prior draws, and regenerate z² from the corrupted z¹ (2 M passes,
    no grad).
  - Loss: −Σ_{s∈S} log p_θ(z*¹_s | c, z̃¹_{¬S}, z̃², rev_S = 1, v visible at rate 1 − t).
  - This teaches "fine concepts generated from a wrong coarse value reveal it". It is posterior-anchored, so it can
    push toward one future's codes. That is why it is an ablation arm, not the whole method.
- **L_V1, consequence-weighted upward revision** (offline data, §5.6). On natural plans ẑ, a candidate revision
  z′ = (ẑ¹ with S resampled from the upward proposal, z²_D regenerated) has advantage
  A = Q̂(c, z′) − Q̂(c, ẑ), with Q̂ from K = 2 realizations scored by the automatic scorer.
  - Loss (advantage-weighted regression; Peng et al. 2019): −Σ w(A) Σ_{s∈S} log p_θ(z′¹_s | c, ẑ¹_{¬S}, ẑ², rev_S = 1),
    with w = exp(A/β) / mean exp(A/β), clipped at 20.
  - This needs no posterior. It is multi-future-correct because Q is validity-based.
- **L_val, value and inconsistency heads.**
  - (V(c, z) − Q̂(c, z))² on natural and revised plans.
  - Σ_s BCE(u_s, 1[A_s > ε]) on single-slot candidates.
  - Σ_j BCE(d_j, 1[KL(p(z²_j | c, z¹′) ‖ p(z²_j | c, ẑ¹)) > δ]). This target is computable from M without
    realization.
  - Gradient into the trunk is scaled by γ = 0.1, with an ablation γ = 0 (fully detached heads = an "external"
    verifier, the configuration B3 warns about). Whether γ > 0 helps is itself a result.
- **Unchanged.** HRC-P's generation and concept terms, at their weights, on every step. Revision fine-tuning must
  not cost generation quality; §5.7 lists the check.

### 5.5 Inference algorithm and pass accounting

```
z1 ~ p(z1|c)                      # 2 M passes
z2 ~ p(z2|c,z1)                   # 2 M passes
for r in 1..R_max:                # R_max = 2
    (V, u, d) = heads(c, z1, z2)  # 1 M pass (all plan visible, v hidden)
    S = {s : u_s > tau_u}  (top-k, k <= 2);  if S empty: break          # learned stop
    z1'_S ~ p(z1_S | c, z1_-S, z2, rev_S=1)                            # 1 M pass
    D = {j : d_j > tau_d}  (recomputed from heads on (z1', z2))       # 0 extra (fused with the next pass)
    z2'_D ~ p(z2_D | c, z1', z2_-D, rev_D=1)                           # 1 M pass
    (V', u', d') = heads(c, z1', z2')                                  # 1 M pass (reused as next round's scores)
    if V' >= V + eps: (z1, z2) = (z1', z2')                            # accept, else keep; reject counts as a pass spent
v ~ p(v|c,z1,z2)                  # 4 M passes
```

- **Passes:** 8 without revision. Each round adds 3 (score, propose, regenerate), with the verification pass reused
  as the next round's score. R_max = 2 gives ≤ 14 passes, about 1.75× the inference FLOPs.
- **Every pass is counted**, including rejected proposals and the scoring passes. Reported per sample: M calls,
  E calls (0 here), FLOPs (18.5 GFLOPs per HRC pass) and measured latency per 256-sample batch.
- **The stop decision** is learned (u below threshold) but deterministic given the heads. RL replaces it only under
  the §5.8 condition.

### 5.6 Smallest decisive experiments for B (in order; each gates the next)

**B-opp: is there a coarse-revision opportunity that compute-matched alternatives do not already capture?**
- Inference only, on existing E2 checkpoints, about 0.3 GPU-h for both seeds.
- For 256 contexts, take the ordinary prior plan ẑ and enumerate single-slot coarse edits: for each of the 8 slots,
  the most probable code of p_fac(z¹_s | c) other than ẑ¹_s (8 candidates). Regenerate z² (2 passes) and realize
  (4 passes).
- Score each with s(v; c), then **re-realize the selected best edit with fresh realization keys (4 keys)** and score
  again. Picking the best of 8 noisy realizations inflates Q by selection alone, and the fresh re-realization removes
  that bias.
- Compare at **equal realization budgets** against:
  - (i) the best of 8 whole-plan prior resamples, also re-realized;
  - (ii) the best of 8 fine-only resamples (z² regenerated, z¹ kept);
  - (iii) the best of 8 realizations of ẑ (realization noise only).
- Size: 256 contexts × 2 seeds × (1 + 4 × 8 candidates + 4 × 4 re-realizations) ≈ 25 k videos. That is about
  5 min GPU per seed, but about 50 min of CPU scoring per seed (the scorer handles about 4 videos/s per process).
  Two CPU processes run in parallel.
- **Three readouts, kept separate** (added 2026-12-31 at the user's request). Each answers a different question.
  1. **Opportunity in actual outcomes (scorer-selected).** The best edit is chosen with the scorer s(v; c), which
     uses the context's valid reference futures. It is evaluated only on the 4 fresh re-realizations, never on the
     draws used to select it. This shows that better coarse plans exist *and* that the model's own regeneration and
     realization turn them into better videos. It does **not** show that the model can find them, because selection
     used the scorer.
  2. **Findable without the scorer or the true future (model-selected).** The same 8 edit candidates per context are
     ranked by model-internal signals only, then re-realized with the same 4 fresh keys:
     - (a) the model's own plan likelihood of the edited plan (coarse plus regenerated fine);
     - (b) plan–outcome consistency: agreement of argmax q(z¹ | c, v̂) with the edited z¹, where v̂ is the
       candidate's first realization (analysis by synthesis, as in B-pilot);
     - (c) a uniformly random edit, the floor.
     The share of the oracle gain captured is (2 − 2c) / (1 − 2c).
  3. **Oracle score alone, for contrast.** The change in true-future likelihood of the posterior-anchored edit
     (§1.7). This is the "better concepts exist" evidence, and it is reported but never used as proof of
     improvement.
- **Extra cost of readout 2:** plan-likelihood scoring takes about 1 pass per candidate. The E pass is negligible.
  Re-realizing 2 more selected edits adds 256 × 4 × 2 videos per seed. In total, about +0.05 GPU-h and +10 min of CPU
  scoring per seed.
- **Decision:**
  - **Opportunity exists:** revision is worth learning (B-learn) only if readout 1 beats (ii) and (iii) at equal
    realization budgets, in LEGAL and VREF, with paired CIs at both seeds.
  - **Readout 2 does not gate B-learn.** A learned mechanism is meant to find what simple signals miss. But it is
    reported with B-learn's result:
    - if (a) or (b) already capture most of the oracle gain, the learned mechanism must beat that selector, not only
      the controls;
    - if neither beats the random floor, B-learn must show that its gain comes from learning, not from extra
      sampling.
  - B-opp uses no posterior anywhere in readouts 1–2, so it is a consequence oracle rather than a posterior oracle,
    and it respects multiple valid futures.
- **If readout 1 fails, B stops here.**

**B-opp outcome (2026-12-31; PROTOCOL_HRC.md §13.6): GO_B_learn = false. B-learn is not proposed.**
- Scorer-selected coarse edits beat the unedited plan (s41 LEGAL and VREF; s40 VREF only), but not fine-only
  regeneration (LEGAL −0.016 / +0.002) or whole-plan resampling.
- With the same keys, an edited coarse slot leaves 88–95% of the regenerated fine slots unchanged. The E2 checkpoints'
  top-down coupling is too weak for a coarse edit to matter on its own.
- The best achievable selector found is plan-likelihood reranking of whole plans: +0.065 / +0.102 LEGAL, at an
  identity cost and 5.5× the generator passes. That is a compute control any future revision method must beat, not
  revision.

**B-pilot: a training-free achievable proxy** (optional, about 0.1 GPU-h, run concurrently with B-opp). Analysis by
synthesis:
1. realize v̂ from ẑ;
2. compute z̃¹ = argmax q(z¹ | c, v̂) (1 E pass, 0.19 GFLOPs);
3. revise the slots where z̃¹ ≠ ẑ¹;
4. regenerate z² and v.

It shows whether plan–outcome inconsistency is a usable error signal without the true future. It is labelled as
partly "post-processing" because it uses a realized video, so it is a diagnostic, not the method.

**B-learn: the smallest learned-revision test.**
- Fine-tune the HRC-P final checkpoints (or E2's, if Direction A is not approved) for 2,000 steps at both seeds.
- Two arms with identical steps, batch, data stream and LR (constant 0.3 × peak, no warm-up):
  - (R) + L_V0 + L_V1 + L_val, with V1 data collected once offline from the starting checkpoint
    (4,096 contexts × 4 natural plans × 4 candidate revisions × 2 realizations, about 0.4 GPU-h, CPU scoring);
  - (C) the same fine-tune without revision terms. This control isolates the effect of extra training steps.
- Evaluation at 2,048 contexts:
  - R with revision (R_max = 2);
  - R without revision (did fine-tuning hurt generation?);
  - C with 14-pass controls: (a) 10 realization passes instead of 4; (b) best-of-2 plans selected by C's own
    plan-likelihood; (c) untargeted ReMDM-style remasking of random z¹ slots with the same pass count; (d) z²-only
    revision.
- **Decision:** R-with-revision − best compute-matched control ≥ +0.03 LEGAL with CI > 0 at both seeds, VREF not
  worse than −0.01, and COV / within-context diversity not lower by more than 5% relative.
- **Required ablations:**
  - revision with z² hidden during the upward proposal. The gain must shrink, or the "upward" claim fails.
  - random slot choice in place of u.
  - no dependency propagation (regenerate all of z², or none).

**B-RL (not proposed now).** See §5.8 for the condition under which it would be.

### 5.7 Failure modes and how each is detected

| failure | detection |
|---|---|
| preservation bias: the upward proposal re-emits the stale code | share of proposals equal to the old code; per-slot change rate; compare with the u-predicted gain |
| revision targets "the" posterior and collapses diversity | COV / within-context trajectory variance vs no-revision and vs compute-matched controls; plan entropy before / after |
| value-head exploitation (plans the scorer likes but that are degenerate) | held-out metrics not in Q: IDN, determined-frame trajectory error, sharpness; manual visual strips; s(v) on a second realization key |
| selection effects mistaken for revision | re-realization with fresh keys for every "best-of" condition; accepted-vs-rejected paired analysis |
| harmful revisions | per-sample paired outcome before / after an accepted revision (same realization keys): share harmful, magnitude |
| oscillation (z¹ flips back and forth) | code history per round; R_max cap; fraction of round-2 revisions that undo round 1 |
| fine-tuning damages generation or concepts | R without revision vs C vs the start checkpoint (LEGAL / VREF, T1 / T3 / T4, gains) |
| "upward" gain actually comes from extra passes | the compute-matched controls (a)–(d) and the z²-hidden ablation |
| cost hidden in accounting | every M / E call counted, rejected proposals included; latency measured |

### 5.8 Comparison of approaches, and when RL would be justified

| approach | needs | handles multiple valid futures | what it cannot do |
|---|---|---|---|
| learned correction conditional (L_V0, role V) | posterior codes only; no realization | no (anchored to one future's codes) | decide whether or where to revise |
| consequence-weighted conditional (L_V1, AWR) | offline realizations + scorer | yes | sequential decisions with delayed effects |
| learned verifier / value head (L_val) | same data | yes | propose replacements; only choose or accept |
| best-of-N with the verifier (no revision) | the value head | yes | improve a plan; only select (the key control) |
| RL controller (advance / revise S / refine D / stop; e.g. GRPO, reward Q − λ·passes + α·diversity) | many on-policy rollouts with realization + scoring | yes | cheap credit assignment; it is the most expensive and highest-variance option |

**RL solves one specific problem:** choosing among sequential actions whose value depends on later actions (revise
now vs refine later vs stop) under a compute cost. Greedy supervised heads choose each step myopically.

**RL is justified only if, offline on the B-learn data, the greedy-head policy leaves a measurable gap** (≥ 0.03 in Q
at equal passes) **to an oracle policy computed by enumerating short action sequences** (depth 2, about 20 candidates
per step), **and** the gap is not closed by a value-guided depth-2 search at equal compute.

Neither condition can be checked before B-learn exists. RL is therefore not proposed for the current budget.

### 5.9 Beyond 8 + 16 slots (B3, not in the current budget)

The fixed slot counts are a controlled first implementation. The same mechanism generalizes in three ways:
- **A variable number of active slots per level:** an "empty" code with a rate cost, so the model can decide that a
  level or slot is unnecessary. Q1 / Q3 would then measure per-video level use directly.
- **More than two levels**, with the upward proposal defined for any level given the levels below it.
- **A learned compute policy** that allocates revision rounds by u and V: adaptive computation in the sense of ACT
  (Graves 2016) or PonderNet (Banino et al. 2021), but over conceptual levels rather than layers.

None of these is proposed until B-learn shows that upward revision beats equal-compute alternatives at 8 + 16.

## 6. Experimental controls (separating the objective from revision)

| # | arm | training | inference passes | role |
|---|---|---|---|---|
| 1 | existing HRC (E2) | done | 8 | reference |
| 2 | HRC-P (Direction A) | 14,118 steps | 8 | objective effect: 2 − 1 |
| 3 | HRC-P + learned revision (B-learn R) | 2 + 2,000 fine-tune steps | ≤ 14 (counted) | revision effect: 3 − 4 |
| 4a | HRC-P + 2,000 control fine-tune steps (B-learn C), 10 realization passes | 2 + 2,000 | 14 | equal-compute refinement |
| 4b | C, best-of-2 plans by plan likelihood | 2 + 2,000 | 14 | equal-compute selection |
| 4c | C, untargeted remasking of random z¹ slots (ReMDM-style) | 2 + 2,000 | 14 | equal-compute generic revision |
| 4d | R, z²-only revision | as 3 | 14 | does the coarse level matter |
| 5 | G-FLAT, G-HIER final; G-FLAT-CM (25.3 PF) | existing / new | 8 (+14-pass variant of G-FLAT with 14 realization passes) | baselines |

**Reporting.** Every arm is placed on four axes: training PFLOPs, inference FLOPs, latency per 256-sample batch, and
M / E calls per sample.

**Metrics.**
- Generation: LEGAL, VREF, IDN, COV / ceiling, determined-frame trajectory error, distance to the nearest valid
  future.
- Concepts: gains true − shuffled (both levels), gain2_given_1, the T1 / T3 / T4 emergence tests.
- Revision: success rate (accepted and improved on a fresh realization key), harmful-revision rate, no-op rate,
  rounds used.

Paired bootstrap over contexts, 2,048 contexts, both seeds, same keyed randomness for every arm.

## 7. Literature and novelty

**Established techniques (not our contribution).**
- **Any-order / masked generation:**
  - ARDM (Hoogeboom et al. 2022), which HRC's L^ARDM uses;
  - MaskGIT (Chang et al. 2022), whose cosine schedule is G-FLAT's;
  - masked discrete diffusion (MDLM / MD4, 2024).
- **Token-level error correction during sampling:**
  - Token-Critic, a learned critic that chooses which tokens to remask (Lezama et al., ECCV 2022);
  - informed correctors (Zhao et al., NeurIPS 2025);
  - ReMDM, remasking samplers with inference-time scaling (Wang et al., NeurIPS 2025);
  - training on the model's own outputs to correct them: ProSeCo (Schiff et al. 2026), "Revise, Don't Freeze" /
    SCOPE (Yu et al. 2026), Liu et al. 2026;
  - and earlier, SUNDAE's unrolled denoising on its own samples (Savinov et al., ICLR 2022).
  Learning which tokens to revise, and training on self-generated errors, is therefore not new.
- **RL control of the decoding process:**
  - learned unmasking-order policies trained with GRPO, with a frozen base model (arXiv 2510.05725, Jazbec et al.
    2512.09106);
  - jointly with it (dUltra, 2512.21446).
  These control token order and position, not revision across abstraction levels.
- **Coarse-to-fine visual hierarchies:**
  - next-scale prediction (VAR; Tian et al., NeurIPS 2024), where earlier scales are fixed prefixes;
  - hierarchical token video generation (MilliVid 2026; HiTVideo);
  - nested hierarchical latent priors (Nested Diffusion Models, CVPR 2025);
  - joint multi-resolution denoising, where coarse and fine are denoised together so information can flow both ways
    implicitly (Matryoshka Diffusion, ICLR 2024);
  - tree-structured video latents in which coarse layers keep uncertain hypotheses before fine refinement (HDR,
    arXiv 2607.15278).
  In all of these the hierarchy is designed: resolution or scale.
- **Hierarchical latent-variable models** (VQ-VAE-2, NVAE, VDVAE, Ladder VAE): top-down generation with bottom-up
  inference, where the bottom-up path exists only in the posterior, not during generation.
- **Adaptive computation:** ACT (Graves 2016), PonderNet (Banino et al. 2021).

**What could be new here.**
1. **Upward revision between learned concept levels during generation.**
   - Fine concepts, generated from a coarse decision, are used to *re-infer* that coarse decision, with explicit
     downward propagation to dependent fine slots.
   - The levels are learned (no assigned semantics; §12.9 measures what they hold). They are not resolutions or
     token positions.
   - Matryoshka / HDR allow coarse–fine interaction, but through joint denoising of designed scales, without a learned
     decision about which coarse decision is wrong.
   - Token-Critic / ReMDM / ProSeCo revise tokens within one level.
2. **Consequence-based supervision that is correct under multiple valid futures.** Revision is rewarded through the
   validity of outcomes (legal, within ε of some valid future), not through agreement with one posterior or one
   ground-truth sequence.
3. **A strict equal-compute standard.** Revision must beat refinement, best-of-N, untargeted remasking and fine-only
   revision at the same counted passes.

**The novelty risk to address up front.** A reviewer can describe (1) as "ReMDM / Token-Critic applied to latent plan
tokens". The defence is empirical, not rhetorical. The claim survives only if:
- the hierarchy-specific ablations matter: z² hidden during the upward proposal; z²-only revision; no dependency
  propagation;
- revision beats untargeted plan remasking (4c) at equal compute.

## 8. Prioritized plan within the remaining 8.36 GPU-h (union hours; 16 h cap; ledger at 7.64)

| step | GPU (union h) | can overlap with | gate |
|---|---|---|---|
| 0. CPU audit (this document) | 0 | — | done |
| A. HRC-P, 2 seeds, 14,118 steps + §12 eval items (curve2 at 6 checkpoints only) | 2.2 train + 0.6 eval | B-opp, B-pilot, G-FLAT-CM | approval |
| A-CM. G-FLAT-CM (25.3 PF, 14,917 steps), 2 seeds + fwd2 eval | ≈ +0.9 extra when concurrent with A (≈ 2.1 alone) | A | approval |
| B-opp (+ B-pilot; readouts 1–3), inference on E2 checkpoints | 0.35 (≈ 0 extra when concurrent with A training) | A | approval |
| B-data (offline consequence data from the A checkpoint) | 0.4 | — | A done, B-opp positive |
| B-learn, R and C fine-tunes, 2 seeds × 2,000 steps + eval with all controls | 0.9 + 0.5 | — | B-data |
| optional: A factorial (cosine + per-row mean; uniform + pooled), 2 seeds | 2.8 each pair | — | only if A's result needs attribution |
| optional: G-HIER-CM | ≈ 1.9 | — | budget left |

- **Expected total** for A + A-CM + B-opp + B-data + B-learn: ≈ 2.8 + 0.9 + 0.1 + 0.4 + 1.4 ≈ **5.6 h**, leaving about
  2.7 h for a failure-restart margin and one optional item.
- **Recommended order:**
  1. **A, A-CM and B-opp concurrently** (one approval, about 3.7 union h).
  2. Then B-data and B-learn, only if B-opp shows an opportunity beyond compute-matched resampling.
- **Training time is from measurements:**
  - E2 trained at 2.14 union h for two concurrent seeds.
  - The G-FLAT network ran at 0.44 s per step for two concurrent seeds when the GPU was not shared with evaluations.
- **Evaluation time** is from the §12 runs with curve2 cut to six checkpoints.
- Inference costs are per seed: B-opp about 256 contexts × 49 realizations × 4 passes, with plan passes, at about
  5 min GPU per seed. CPU scoring, about 50 min per seed, dominates its wall time.

## 9. What would make a defensible ICML contribution

**Not sufficient on its own:**
- (a) Direction A succeeding. "Masking weight matters for generation vs likelihood" is a useful, mostly known insight
  (the MaskGIT vs ARDM weighting).
- (b) An HRC that matches G-FLAT with informative levels. A matched generator with interpretable concepts is a
  workshop-level result.

**Potentially sufficient:** learned upward revision that meets all four conditions below.
1. It beats every equal-compute control (§6, 4a–4d and the 14-pass G-FLAT) by ≥ 0.03 LEGAL with CIs, at 3 or more
   seeds.
2. Its hierarchy-specific ablations show that the gain needs upward information.
3. It reduces harmful outcomes without reducing diversity.
4. It does so on **at least one domain beyond two-digit SM-MNIST**. The current domain is small and synthetic.
   - Without downloads, the realistic route is a second in-house simulator with more objects, occlusion or
     interactions (dataset generation needs approval).
   - The revision story is most convincing where coarse decisions, for example which object collides first, are
     genuinely revisable from fine detail.

**Honest current position:**
- The generator is not yet competitive, and the learned hierarchy is not established (T3 fails at both seeds).
- The REGEN evidence (§2) is weaker than it first appeared. At s40, REGEN equals the ordinary prior plan, and at s41 it
  is +0.05 LEGAL above it. In true-future likelihood, a z² generated from z¹* is not better than a plausible z² not
  informed by z¹*, and about 60% of the coarse plan's effect is direct.
- Upward revision is plausible but unproven, and B-opp is designed to falsify it cheaply.

## 10. Approvals requested (nothing launched)

1. **Direction A** (HRC-P, 2 seeds) **with A-CM** (G-FLAT-CM, 2 seeds) **and B-opp / B-pilot**, run concurrently:
   about 3.7 union GPU-h. The rules in §4.5 and §5.6 would be preregistered in PROTOCOL_HRC.md §13 before launch.
2. **Conditional on B-opp:** B-data and B-learn, about 1.8 GPU-h.
3. **Small, independent of A and B:** the REGEN matched generation control (§2.2; Z1_Z2PRIOR and z¹* + random z²,
   512 contexts × 2 seeds), about 0.05 union GPU-h. It can run concurrently with item 1.
4. Not requested now: the RL controller (§5.8), G-HIER-CM, the A factorial, a second domain.

