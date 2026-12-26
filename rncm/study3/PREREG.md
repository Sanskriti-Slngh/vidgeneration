# Study 3 preregistration: 12 GPU-hour tier (S3-0, S3-1, S3-2)

This document is in force from the commit that adds it. That commit comes before any Study 3 GPU job. It replaces
PREREG_DRAFT.md for this tier; the draft stays in the repository unchanged, for comparison. The changes respond to the
second review, and each one is listed in [REVIEW2_RESPONSE.md](REVIEW2_RESPONSE.md).

**Approved scope (reviewer, second review):**
- Up to 12 union GPU-hours, all retries included, for S3-0, S3-1 and S3-2 only.
- No Phase 2 factorial, no 36 h or 72 h experiments, no downloads, no real video.
- The Study 1 final pool, confirm2 and confirm3 stay sealed for the whole tier.

**Central question.** Can hierarchical video generation separate the selection of a possible future from its detailed
realization, while preventing prediction errors from accumulating across representational levels?

**Objective of this tier.** To decide which mechanism to build next. The tier tests frozen-architecture properties only:
- coordination of the future by coarse tokens;
- information versus randomness;
- hierarchy versus a learned flat latent;
- robustness to wrong early decisions.

Trained bidirectional (upward) revision is **not** tested here and stays open. A negative result on frozen-model
resampling (Study 2's H9) is not evidence against trained hierarchical revision.

---------------------------------------------------------------------------------------------------------------------
## 0. Pools and seeds (fixed in `s3splits.py`; recorded before any training)

| pool | seed | use |
|---|---|---|
| dev3-ev | 7,782,618 | 512 event contexts. The Phase 3 items use contexts 0–255. |
| mcal3 | 5,100,594 (+1 corner, +2 rapid) | Readout calibration and validation only; never a result. |
| confirm3 | sealed in `s3splits._CONFIRM3` | **Not opened in this tier.** Every opening is logged to `results/s3/confirm3_openings.jsonl`. |
| dev2 | Study 2 | Standard metrics (ILL, IDN, DET, COV) and the masked family. |

- The seeds were drawn with `secrets` and checked unique by grep against the repository (plain and underscored forms).
  There were no hits.
- Training streams:
  - generators: `Source(1000 · seed)`;
  - tokenizers: `Source(10,000 + 1000 · seed)`;
  - torch seed = seed.
- All arms at generator seed 40 see the same videos in the same order. Seed 41 differs, and is shared across arms the
  same way.

## 1. Arms (code: `train_gen3.py`, `latent_gen.py`, `s3sampler.py`)

All arms share the following:
- the AOGen backbone: width 320, 8 layers; the new arms' parameters are initialized identically from the torch seed;
- Study 2's recipe: 240k videos, batch 32, AdamW 4e-4, cosine schedule, 10% visible-code corruption;
- the frozen A_ovr seed-0 tokenizer, except in S3-1;
- an 8-pass keyed sampler.

**Keyed noise.** S ("selection") and R ("realization") noise come from separate keyed streams. The keys are row ids,
derived from (context, S slot) and (context, R slot). Two rows with the same S id therefore share S exactly, and a row's
sample does not depend on the other rows in its batch. Both properties are tested.

| arm | S (selection) | R (realization) | seeds |
|---|---|---|---|
| G-HIER | coarse tokens G0 ∪ G1 (20) | G2 ∪ G3 (320) | 40 (Study 2's frozen A_ovr generator), 41 |
| G-LAT | 20 learned latent tokens, not decoded. Posterior encoder: 20 queries cross-attend to the 340 true codes, plus a pooled context summary. Cosine-VQ codebook of its own, after a 1,500-step continuous warm-up. Prior trained with the same masked CE. | all 340 codes | 40, 41 |
| G-NOISE | 20 iid uniform tokens ν, min-of-K (K = 4) training | all 340 codes | 40, 41 |
| G-NOISE-naive | ν, plain teacher forcing (negative control) | all 340 codes | 40 |
| G-MASK | as G-HIER, with 7% "G0/G1 hidden, G2 visible" and 5% upward masks added | as G-HIER | 40 (**exploratory**) |
| G-FLAT | the first 20 committed tokens at random positions, any-order masks only | the rest, in a random order | 40 (**exploratory**) |
| G-NOISE-EC | G-NOISE trained on 102,857 videos (= G-HIER's training compute) | | 40 (**exploratory**; only if budget remains) |

**Compute accounting.** One G-HIER step costs 3 forward-equivalents. One G-NOISE step costs K + 3 = 7: K no-grad
forwards to choose ν, then one forward and backward pass. G-NOISE at 240k videos therefore uses **2.33× G-HIER's
compute**.
- Every G-HIER vs G-NOISE claim in this tier is an **equal-step** claim and is labelled so.
- An equal-compute claim may only come from G-NOISE-EC. It is exploratory, with one seed.
- All candidates in min-of-K share the mask, the corrupted input and the targets; only ν differs (tested).

**S3-1 replication arms.**
- Tokenizers:
  - A_s1: the Study 1 A recipe at seed 1;
  - A_ovr_s1: the Study 2 A_ovr recipe at seed 1.
- Each tokenizer gets a generator at seed 41.
- Generator-seed replicates on the frozen seed-0 tokenizers:
  - Aref_s41: tokenizer A, generator seed 41;
  - G-HIER s41: tokenizer A_ovr, generator seed 41.
- Seed-0 references under the same protocol:
  - Aref_s40: Study 2's A_ref240;
  - G-HIER s40: Study 2's A_ovr generator.
  - Both are re-evaluated by `eval3.py`, so every arm in this tier is measured identically.

## 2. Gates (`gates.py`; thresholds unchanged unless stated)

**Every gate rejects** non-finite inputs, values out of range, empty measurements, mismatched lengths and undefined
quantities.
- A rejected input becomes a failed decision with the reason "invalid input" (`gates.decide`). It never passes.
- 37 invalid-input regression tests pass, including the reviewer's two reproductions.

| gate | rule | on failure |
|---|---|---|
| G1 usage (new tokenizers) | dev2 0–2,047, deterministic encoding; ≥ 8 V draws per level or the measurement is refused; live codes ≥ 512 and Miller–Madow perplexity ≥ 128 per level (**revised thresholds, approved**) | technical failure, reported; the arm stays in H3-0 with the label |
| G2 reconstruction (new tokenizers) | full PSNR ≥ 20 dB; each decodable prefix (A_ovr family) ≥ mean-video PSNR + 1 dB; full PSNR not more than 1.5 dB below the seed-0 parent (one-sided) (**revised, approved**) | as G1 |
| G3 near-chance | some level with CE > unigram entropy − 0.75 nats | **diagnostic flag only** (approved); never excludes |
| G4 resume | per-step data, RNG and mask hashes identical for an uninterrupted run and an interrupted-then-resumed run, for `train_tok3` and all six `train_gen3` arms | fix before training |
| G5 mask exposure | a probe mask is "trained" only if its exact training probability ≥ 10⁻³ | otherwise the probe is an **OOD diagnostic**, labelled so, and never a primary comparison |
| G6 pathway (technical) | swap KL between two S draws, measured on the first realization pass: ≥ 0.05 nats (G-HIER, G-LAT, G-NOISE, G-MASK, G-FLAT); G-LAT also posterior CE gain ≥ 0.05 nats/token; G-NOISE-naive < 0.01 | the arm **stays in every comparison**, labelled "pathway check failed". Any recovery attempt is reported separately, and never replaces the original arm. |
| G7 readout | glyph-fit readout v2.1: event accuracy ≥ 0.90 and identity ≥ 0.95 on held-out reconstructions (≥ 200 items each); degraded videos: false-valid ≤ 0.10 for each invalid kind, accuracy ≥ 0.80 for each legal kind | **stop**: no event metric is computed, and the failure is reported as a measurement problem |
| G8 pools | Study 1 final, confirm2, confirm3 sealed | — |

**G6 is now purely technical.** The between-S event share requirement (20%) was removed from G6, because it is the
scientific quantity itself. Weak coordination is a result.

## 3. Event readout (`simevents.py`; fixed before any generator is sampled)

**Event.**
- The target digit is the one whose first future wall contact falls at t* ∈ [6, 11]; contexts are restricted to
  non-corner contacts in the along-wall band [12, 19].
- The class is the decisive draw's outcome cell (36 cells). Cells with identical 3-frame window signatures are merged,
  and the simulator law over the merged classes is cells / 36.
- **The simulator event law matches the dev3-ev selection** (test `selection_procedure_leaves_the_law_uniform`):
  - 10⁵ selected contexts: χ² = 22.6, df 35, p = 0.95;
  - 21 stratified tests (wall, t*, position, digit): minimum p = 0.125;
  - 3,000 exact signature checks pass.

**Readout v2.1 (analysis by synthesis).**
1. The known glyphs are rendered at candidate positions, and the target path is fitted to frames 5 … t* + 3 plus the
   straight continuation up to the next contact.
2. The fitted path must match the pre-contact path, one class signature, and that class's continuation, each within
   1.5 px.
3. The output is the class, or "invalid" with a reason:
   - 1: wrong pre-contact path;
   - 2: no class fits;
   - 3: target absent;
   - 4: blend of two outcomes.
4. **Presence rule (prespecified).** ρ = the 0.5% quantile of presence on A_ovr-seed-0 reconstructions of mcal3 contexts
   0–1,023. It is computed by `readout_cal3.py` on the GPU in S3-0, before any generator is sampled.
5. **Blend rule:** a two-outcome explanation 25% better than one glyph marks a blend.

**Development history (mcal3 development contexts 1,024–1,215; reported, not used for G7).**
- v1 (locator-based) failed on true frames, with accuracy 0.88. It is preserved in
  `results/s3/review2/readout_calibration_v1_superseded.json`.
- v2 failed two degradation kinds: rebounce (false-valid 0.19, from 1-px deviations inside the window) and blend
  (0.125, because alternatives were measured from the midpoint fit).
- v2.1 adds the continuation check and class-anchored blend alternatives. Results on the development contexts, without
  ρ:

| condition | v2.1 result |
|---|---|
| true frames | accuracy 0.995 |
| blur | accuracy 0.979 |
| contrast / noise | accuracy 0.953 |
| missing target | false-valid 0.000 |
| teleport | false-valid 0.005 |
| early bounce | false-valid 0.000 |
| frozen | false-valid 0.000 |
| rebounce | false-valid 0.010 |
| blend | false-valid 0.010 |

**Held-out G7 (readout_cal3.py):**
- reconstructions of mcal3 1,280–2,047: event accuracy and identity accuracy;
- degradations of 1,536–2,047, with ρ applied;
- corner and rapid-bounce pools: reported.

**Invalid outcomes are never successes.**
- Every arm reports its valid-event rate and the reason breakdown separately.
- Invalid samples are excluded from agreement pairs and from calibration distances, but they count against coverage.
- An arm below the valid-rate floor (0.5) cannot support H3-1.

## 4. Statistics

**Unit.** The context (dev2 or dev3-ev). The same contexts and keyed noise are used in every arm.

**CIs.** Context bootstrap with 10,000 replicates, which accounts for the dependence between the samples, prefixes and
columns of one context. Pooled two-seed estimates are reported descriptively, next to the per-seed results.

**Classification** (Study 2's rule, `s3_analyze.classify`):
- supported: |Δ| ≥ MES and the Holm-level CI excludes 0 in the favourable direction, with a Holm rejection;
- harmful: the mirror case;
- equivalent: the Holm-level CI lies inside ±MES;
- inconclusive: otherwise.

**Min-over-seeds rule.** A principal claim holds only if its class is the same at both seeds; otherwise it is
inconclusive.

**MES.**

| metric | MES |
|---|---|
| ILL | 0.05 |
| precision (1 − ILL) | 0.05 |
| COV / ceiling | 0.05 |
| excess TV | 0.05 |
| coverage | 0.05 |
| κ | 0.15 |

### 4.1 Coordination statistic κ (replaces the MI share)
- κ = (A_w − A_b) / (1 − A_b), where:
  - A_w = P(two completions of the same S prefix give the same event);
  - A_b = P(two samples with different prefixes give the same event).
- Both are unbiased U-statistics over valid pairs. A_w and A_b are averaged over contexts, and κ is then formed from the
  averages.
- **Estimand:** the between-prefix share of the Gini–Simpson diversity of the event, i.e. a one-way ANOVA on one-hot
  outcomes. It is 1 when the prefix fixes the event, 0 when it is irrelevant, and ρ² in the mixture family.
- κ is a different estimand from the normalized mutual information. MI is reported as a descriptive number only (the
  Chao–Shen plug-in), never used for a decision.

**Calibration** (`tests/test_estimators.py`; 33 settings; 40 replicates × 256 contexts at P = 16, F = 8):

| estimator | maximum absolute bias |
|---|---|
| κ | 0.002 (adequate) |
| permutation-corrected MI | 0.33 |
| Miller–Madow MI | 0.34 |
| Chao–Shen MI | 0.12 |
| shrinkage MI | 0.28 |
| empirical-Bayes MI | 0.15 |

- The four MI estimators other than the permutation-corrected one (the estimator at commit 10b1c0a) are inadequate as
  well.
- The H3-1 rule (95% lower bound ≥ 0.5) has power 1.0 at κ ≥ 0.56 and gives P(supported) = 0 at κ ≤ 0.45.
- The reviewer's example (true MI share 0.604, estimate 0.448) is reproduced.

### 4.2 Marginal calibration, coverage and diversity (nested sampling is kept for coordination only)
- The nested array has 16 prefixes × 8 completions. Column f contains the 16 samples (p, f), p = 0…15. These are 16
  independent prefix draws, each with its own completion.
- Each of the 8 columns is scored against a matched simulator reference of 16 independent draws, and the 8 column
  scores are averaged per context:

| score | definition |
|---|---|
| excess TV | TV(valid outcomes, law) − E[TV] for the same number of independent law draws |
| coverage | distinct valid outcomes / E[distinct] for 16 law draws (invalid samples count against it) |
| conditional coverage | the same, given the number of valid samples |
| excess entropy | plug-in entropy of the valid outcomes − its null expectation |
| L2 | unbiased L2 calibration distance ‖q − law‖², from cross-prefix pairs |

- **Test:** with equal marginals, early and late event selection give equal column scores, equal L2 and equal validity.
  The old pooled score differed by more than 0.2.

### 4.3 Coupled change rates
- 16 key quadruples per context: (S_a, R_a), (S_a, R_b), (S_b, R_a), (S_b, R_b).
- R-only change = P(event differs | same S key, different R key). S-only change = P(event differs | same R key,
  different S key).
- Both rates are computed on pairs with both members valid. The share of pairs where both are valid is reported.

### 4.4 Variance shares (descriptive)
Between-prefix share of the unbiased one-way components (unfloored, then pooled over contexts) for:
- tracked trajectories, frames 5–14;
- appearance embeddings (8 × 8 pooled crops).

---------------------------------------------------------------------------------------------------------------------
## 5. Hypotheses and decision rules

### Family R: replication (S3-1)
**H3-0.** A_ovr_s1 − A_s1, both with generator seed 41, on dev2: ILL (lower is better) and COV / ceiling.
- Holm over the 2 tests.
- **Replicated** if both are supported in Study 2's direction.
- **Reading a non-replication.** The seed-0 effect is measured under the same protocol: G-HIER s40 − Aref_s40.
  - "Evidence that seed 0 overstated the effect" (seed luck): for some metric, the seed-1 95% CI upper bound is below
    half the seed-0 estimate.
  - Otherwise: "failure to replicate, not evidence of seed luck".
- The tokenizer-seed-0 / generator-seed-41 contrast (G-HIER s41 − Aref_s41) is reported descriptively as
  generator-seed variation.
- G1 and G2 for A_s1 and A_ovr_s1 are reported with the result.

### Family P3: coordination (S3-2). Contexts: dev3-ev 0–255; P = 16, F = 8, 16 coupled quadruples.

**H3-1: coordination by the coarse draw exists (G-HIER, absolute criteria).** Supported only if **all** of the
following hold at **both** seeds:
- valid-event rate ≥ 0.5;
- κ 95% lower bound ≥ 0.5;
- R-only change 95% upper bound ≤ 0.2;
- S-only change 95% lower bound ≥ 0.5.

**Confirmatory Holm family, per seed.** The tests are:
- **H3-2: G-HIER − G-NOISE at equal steps:** precision, excess TV and COV / ceiling.
- **H3-3: G-HIER − G-LAT:** COV / ceiling and excess TV.

Classes follow the min-over-seeds rule. Verdicts:
- H3-2:
  - G-NOISE equivalent on all three: "B: trained shared randomness suffices (equal steps)";
  - G-HIER supported on any, and harmful on none: "information in the coarse tokens matters";
  - harmful on any: "G-NOISE better";
  - otherwise: inconclusive.
- H3-3: the same rules, with "G-LAT".

**Exploratory, labelled so, never confirmatory:**
- H3-4: the masked − gen ΔCOV in G-MASK minus that in G-HIER.
  - G-HIER's masked pattern has training probability < 10⁻³, so under G5 it is an **OOD diagnostic** in G-HIER and a
    trained pattern in G-MASK.
  - One seed only.
- H3-5: masked_reenc − masked ΔCOV in G-HIER (decoder consistency); also an OOD diagnostic.
- H3-6: G-HIER − G-FLAT on COV / ceiling and precision; one seed.
- G-HIER − G-NOISE-EC (equal compute; one seed).
- G-HIER − G-NOISE-naive (the negative control, which validates the κ pipeline: naive κ should be near 0).
- κ differences between arms (MES 0.15), descriptive.

**Question 4: can finer levels compensate for incorrect early decisions?** These measures are prespecified
descriptives, not a hypothesis test:
- **validity κ:** κ on the valid / invalid indicator between versus within prefixes. High means the S draw decides
  legality and R does not rescue it.
- **rescue rate:** P(a completion is valid | another completion of the same prefix is invalid).
- **prefix validity profile:** the shares of prefixes whose completions are all invalid, mixed, or all valid.
- the masked-family deltas above.

## 6. Budget and order (union GPU-hours, Study 3 ledger `results/s3/gpu_ledger.json`, hard cap 12.0)

**Scheduler (`s3_sched.py`):**
- at most 3 GPU and 3 CPU jobs at once;
- a free-memory check before each launch;
- other users' processes are never touched;
- no launch once live ≥ 11.8;
- hard stop of its own jobs at 12.0;
- a GPU job is launched only if the projected union stays ≤ 11.85. The projection covers the ledger, every running
  job's interval extended to its wall limit, and the new job's wall limit.

**Priority:**
1. S3-0 smokes (resume, arm smokes, readout calibration / G7; in parallel);
2. tokenizers A_s1 and A_ovr_s1, and G-NOISE s40;
3. G-HIER s41, G-NOISE s41, G-LAT s40 and s41;
4. Phase 3 evaluations as soon as their generator exists;
5. Aref_s41, then the A_s1 and A_ovr_s1 generators, then their standard evaluations;
6. G-NOISE-naive, G-MASK, G-FLAT;
7. G-NOISE-EC, only when no other GPU job is pending.

Jobs that the cap prevents are reported as not run.

**Expected cost:** ≈ 27–29 job-hours, about 10.5 union hours at the packing Study 2 measured.

## 7. Phase 2 (not run in this tier): identification problem recorded
- The planned 16-run resolution V fraction with intercept, 5 main effects and 10 two-factor interactions is saturated:
  rank 16, 0 residual df (verified: `results/s3/review2/verify.json`).
- A PSNR covariate adds a 17th column to a rank-16 design, so PSNR-adjusted effects (H2-7) are **not identifiable**.
- Proposed fixes, for the 36 h request; none is used here:
  - (a) a reduced model: mains plus the F1 interactions (rank 10, 6 df) as the primary analysis, with the other
    interactions aliased and reported as such;
  - (b) PSNR handled as a mediator, not a covariate: the effect of F1 on PSNR, and the effect of PSNR on ILL within
    levels of F1;
  - (c) 4–6 extra configurations that vary PSNR at fixed factor levels (e.g. tokenizer training length);
  - (d) replicate runs for pure error.
- The design will be re-verified by rank computation before any 36 h request.

## 8. Final report (after the tier)
The report answers, in plain English:
1. Did A_ovr's advantage replicate?
2. Do coarse tokens determine future events?
3. Does hierarchy beat a learned non-hierarchical latent and trained shared randomness?
4. Can finer levels compensate for incorrect early decisions?
5. Which architecture should we build, and why?
6. What evidence would distinguish its contribution from published approaches?

Each answer cites the class and CI behind it, and states the equal-step vs equal-compute scope.
