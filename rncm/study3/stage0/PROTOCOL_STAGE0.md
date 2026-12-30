# Stage 0 protocol: training-free self-consistency revision on G-FLAT (preregistered before any GPU use)

**Approval (2026-12-29).** Stage 0 is approved with a cap of 1.5 GPU-hours, using existing checkpoints only. Both CPU tasks
are approved too. The user's corrections are built in below (§0).

**Unchanged.**
- No training.
- confirm3, confirm2 and the Study 1 pool stay sealed.
- The closed ledgers are never written: Study 3, F2, PPL-2/3/4 and CGC diagnostic.
- Every earlier result is preserved, and no earlier verdict changes.
- Other users' processes are never touched.

**Ledger.** `results/s3/stage0/gpu_ledger.json`, cap 1.5 h. Profile runs count toward it. `ledger.Job` stops the job if the
cap would be exceeded.

## 0. Corrections from the approval, and where each is handled

| correction | where |
|---|---|
| A failure is evidence against *training-free self-consistency revision on G-FLAT*, not against learned hierarchical revision | §6 scope |
| Harm is judged under both physical legality and valid-reference precision; substitutions come from the **nearest valid future**, not the observed one | §3 |
| Random-position revision is a control that separates error correction from extra sampling | §4 arm REV-R |
| Revision and best-of-N are matched by forward passes, estimated FLOPs and measured latency, with every masked scoring pass counted | §4.2 |
| The workload is profiled before the full evaluation, and the cap is never exceeded | §5 |

## 1. Terminology (fixed here, because earlier documents used "precision" for two things)

- **LEGAL**: the share of generated futures that pass the legality metric (windowed w = 2 minimax bottleneck ≤ 4.361 px,
  `tools/metrics.py`). This is **1 − ILL**, and it is what the Study 3 and PPL tables call "precision": G-FLAT
  0.519 / 0.504, G-HIER 0.536 / 0.532.
- **VREF**: valid-reference precision. A future passes if the RMSE of its identity-ordered track to the **nearest of the
  context's 64 evaluator references** is ≤ 4.361 px (`evalmetrics.score`, PREC). This is the CGC diagnostic's "precise".
- **COV / ceiling, IDN failure, DET px**: as in `evalmetrics.score`.

## 2. Models, pool, tokens

- **Models.** `runs/s3/gen_GFLAT_s40/gen.pt` and `gen_GFLAT_s41/gen.pt` (existing). Tokenizer A_ovr
  (`runs/s2/tok_A_ovr/tok.pt`). All frozen, eval mode, fp16 autocast as in `s3sampler`.
- **Pool.** dev2 only.
  - Part T uses contexts 0–255, which have 16 stored valid futures each in `runs/s3/f2/futures/futures_codes.pt`.
  - Part R uses contexts 0–511, with the profile fallback in §5.
- **Coarse tokens.** A_ovr groups 0 and 1, i.e. positions 0–19 (4 + 16 tokens). **Fine tokens** are positions 20–339.
- **Base samples.** 4 per context from G-FLAT's own sampler (`s3sampler.sample(gen, "flat", …)`, 8 passes). Key ids are
  4·context + b, with S seed 74_101 and R seed 74_102.
- **Score.** s_i(x) = log p(x_i | x₋ᵢ, c): a single pass with only position i masked, for each of the 20 coarse positions.
  That is 20 passes per scored state. The sample score is S(x) = Σ_i s_i(x), the coarse pseudo-log-likelihood (PLL).
- **Fine refit.** The 320 fine positions are regenerated in 4 passes (19 / 45 / 75 / 181, G-HIER's realization counts), in a
  keyed order. They are conditioned on the context and all 20 current coarse tokens.

## 3. Part T: do low-PLL coarse tokens identify harmful decisions? (contexts 0–255; 1,024 samples per seed)

1. **Nearest valid future.** Decode and detect each base sample x. f* is the one of the context's 16 stored valid futures
   that is nearest in an order-invariant trajectory distance:
   d = sqrt(mean over frames 5–14 of min(assignment A, assignment B) of the mean squared per-object distance),
   using raw detections.
2. **Intervention.** For each coarse position i with f*_i ≠ x_i, form x^(i) = x with x_i ← f*_i. Then refit the fine tokens
   under realization key e ∈ {0, 1, 2} (refit seed 74_301 + e).
   **Control:** the same refit of x without substitution, under the same keys. Interventions and controls share every random
   choice.
3. **Outcomes per realization:** the legality bottleneck `worst` (px) and the VREF distance (px).
4. **Effects:**
   - Δworst_i = mean_e [worst(x^(i), e) − worst(control, e)];
   - Δvref_i = mean_e [vref(x^(i), e) − vref(control, e)].
5. **Labels (the 1 px threshold of the proposal, preserved):**
   - **harmful_L**: Δworst_i < −1 px. Replacing the token with the nearest valid future's token makes the video more
     physically legal.
   - **harmful_V**: Δvref_i < −1 px. The video moves closer to the set of valid futures.
6. **Detection.** AUROC of −s_i for each label, over all (sample, i) pairs with a substitution. Pairs with f*_i = x_i are
   excluded and their share is reported.
   - The score has no fitted parameters.
   - **Held-out half, fixed now:** odd-indexed contexts. The even half is reported as a replication.
   - CIs come from a context bootstrap (10,000 resamples, seed 0).
7. **Descriptive measures:**
   - the base rates of each label;
   - the AUROC of the sample-level S(x) for base-sample LEGAL and VREF;
   - the AUROC of s_i for the continuous effects (Spearman).

## 4. Part R: revision vs best-of-N vs random revision (contexts 0–511; 2,048 samples per seed per arm)

### 4.1 Arms
All arms start from the same base samples.
- **BASE**: the base sample.
- **BoN-N**, N ∈ {2, 3, 4}: N candidates, the first of which is the base sample. Extra candidates use new keys
  (seeds 74_101 + 10j and 74_102 + 10j). The candidate with the highest S is kept.
- **REV-G-R**, R ∈ {1, 2} sweeps (guided). For the current state y:
  1. P = the k = 2 coarse positions with the lowest s_i(y).
  2. y' = y with P masked, resampled from the model's conditionals in one pass (keyed Gumbel, temperature 1, seed 74_201 + r).
  3. Fine refit (seed 74_311 + r).
  4. Score y' (20 passes).
  5. **Accept** y' if S(y') > S(y); otherwise keep y.
- **REV-R-R** (random-position control): identical to REV-G-R in every respect except that P is 2 coarse positions chosen
  uniformly at random (keyed, seed 74_401 + r). It shares REV-G's resample and refit keys and its acceptance rule.
  - REV-G vs BoN separates revision from selection among independent samples.
  - REV-G vs REV-R separates choosing *which* tokens to revise from simply resampling and filtering.

### 4.2 Compute accounting
- **Passes per final sample, counting every masked scoring pass:**
  - BASE: 8;
  - each BoN candidate: 8 + 20;
  - REV-R: 8 + 20 + R × (1 + 4 + 20), the old state's score being reused.
- **Pairings:** REV-G-1 and REV-R-1 (53 passes) with BoN-2 (56); REV-G-2 and REV-R-2 (78) with BoN-3 (84). BoN never gets
  fewer passes than the revision arm it is compared with.
- **FLOPs.** Every pass processes the same 660-token sequence, so FLOPs = passes × FLOPs per pass. FLOPs per pass are measured
  with `torch.utils.flop_counter` and reported.
- **Measured latency.** GPU time of each component (sampling, scoring pass block, resample, refit) is measured per chunk with
  CUDA synchronization, interleaved across arms. Arm latency is composed from these components, since every arm is exactly a
  sum of them.
- **Latency rule.** If, at a pairing, BoN's measured latency is below the revision arm's, the next larger BoN (up to BoN-4) is
  used for that pairing. A matched-compute claim needs BoN ≥ revision on all three measures.
- Decoding and detection of the one final sample per arm are identical across arms. They are reported separately.

### 4.3 Outcomes
- Per context: LEGAL, VREF, COV / ceiling (k = 4), IDN failure (sample 0), DET px.
- Paired context bootstrap: 10,000 resamples, seed 0.

## 5. Profile first, then the full run, all within 1.5 GPU-hours

1. **Profile:** contexts 0–15 for both parts and both seeds, writing to a separate profile directory. It measures time per
   generator pass, decode and detect, and projects the full cost.
2. **Fallback rules, fixed now, applied only on the projection and never on outcomes:**
   - if the projected full run exceeds 1.2 GPU-h (leaving margin under the 1.5 cap), Part R is reduced to contexts 0–255;
   - if it still exceeds 1.2 GPU-h, Part T's keys are reduced from 3 to 2;
   - if it still exceeds, Part T is reduced to contexts 0–127.
   The chosen configuration is recorded in the results before the full run starts.
3. **The legality and VREF scoring runs offline on CPU** from saved detections (GPU visible but not initialized; asserted).
   Only generation, decoding and detection are charged to the GPU ledger.

## 6. Decision rules (thresholds as proposed, preserved), and their scope

- **GO for revision**, at both seeds:
  - (a) the held-out token-level AUROC is ≥ 0.70 for **both** harmful_L and harmful_V; **and**
  - (b) REV-G-1 − BoN-2 is ≥ 0.03 with the 95% CI above 0, in **both** LEGAL and VREF.
- **PARTIAL-SAMPLING.** (b) holds, but REV-G-1 − REV-R-1 is < 0.03 or its CI includes 0, in either measure. The gain is then
  attributed to extra sampling plus acceptance, not to identifying errors. No GO for revision as error correction.
- **PARTIAL.** (a) holds but (b) fails. HRC proceeds without revision (rate hypothesis only), and revision is reported as not
  useful at this scale.
- **NO-GO for revision.** (a) fails.
- **Scope of a failure (fixed now).** A failure is evidence against **training-free self-consistency revision on G-FLAT**: an
  any-order model over A_ovr tokens, trained without revision in mind. It is **not** evidence against learned hierarchical
  revision in general, for example:
  - HRC's learned concept levels with a coarse-given-fine head trained for that purpose;
  - revision trained on the model's own errors.
- The REV-G-2 vs BoN-3 comparison, the BoN-4 latency fallback and all Part T descriptives are reported. They do not change the
  decision.

## 7. Outputs
- Code: `study3/stage0/stage0.py` (GPU stage) and `stage0_analyze.py` (CPU).
- Large intermediates: `runs/s3/stage0/`.
- Results: `results/s3/stage0/` (`stage0_analysis.json`, tables, logs, `gpu_ledger.json`, profile projection).
- Report: `study3/stage0/REPORT_STAGE0.md`.
