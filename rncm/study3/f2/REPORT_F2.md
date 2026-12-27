# Follow-up F2 report: training-free plan-sampling investigation of frozen G-LAT

**Date:** 2026-12-27. **Status:** exploratory, under the prospective protocol `PROTOCOL_F2.md`, committed (831d6bf) after the profile job and before any F2 outcome. It changes no previous result or preregistered verdict. Nothing was trained, no sealed pool was opened, nothing was downloaded.

**Results:**
- `results/s3/f2/f2_analysis.json` (all numbers below);
- `grad_flow_tests.json`;
- the ledger `results/s3/f2/gpu_ledger.json`.

**Code:** `study3/f2/f2_jobs.py`, `f2_analyze.py`, `study3/gradflow.py`, `study3/tests/test_grad_flow.py`.

**GPU:** **0.597 union GPU-hours** of the 1.0 h authorized, recorded separately; the Study 3 ledger stays at 11.526 h. The GPU was nearly idle throughout: four-pass sampling ran at 1.0 s per batch of 256, against 4.2 s in the F1 runs.

Every cell below gives seed 40 / seed 41. Intervals are 95% paired bootstrap over contexts (10,000 resamples). The margin is 0.05.

## Summary

1. **Sequential plan sampling does not help.**
   - Committing the 20 plan tokens one per pass (24 generator calls instead of 8) changes precision by **+0.002 / +0.009**, with both CIs spanning 0. It recovers 1% / 3% of the gap to the ORACLE plan.
   - At every temperature it is no better than four-pass sampling.
2. **Lower plan temperature helps a little, without collapse.**
   - At T 0.7 (four-pass), precision rises **+0.071 / +0.083** and COV / ceiling rises **+0.19 / +0.12**; the spread ratio *rises*.
   - That recovers only **20% / 24%** of the ORACLE − prior gap.
3. **Valid posterior plans are good.** The posterior plans of 16 *other* simulated valid futures of the same context give:
   - precision **0.49 / 0.50**, within 0.03 of the true-future ORACLE (0.52 / 0.53) and of G-HIER (0.51 / 0.53);
   - COV / ceiling **0.81 / 0.81**, *above* G-HIER (0.76 / 0.78).

   So the plan space is not the problem, and neither is realization at this quality level.
4. **The prior barely conditions on the observed frames:**
   - its plans are as far from their own context's valid plans as from another context's (conditioning gap **1% / 3%** of valid plans');
   - at a given position they match a token used by that context's valid plans only **1.2% / 1.7%** of the time (valid plans 22% / 20%; another context's valid plans 0.9% / 1.1%);
   - it also has none of the valid plans' joint structure (dependency gain 0.00 vs 1.09 / 0.98 positions).
5. **Per-context marginals are the first-order failure; dependencies the second.** Valid plans recombined position by position within a context keep the right per-context token sets and lose the joint structure. They:
   - recover **85% / 74%** of the precision gap (0.44 / 0.42 vs prior 0.16 / 0.18 and valid 0.49 / 0.50);
   - lose a third of the coverage (COV / ceiling 0.54 / 0.57 vs 0.81) and about half the spread (0.48 / 0.55 vs 0.91).
6. **The plateau is not parallel realization.**
   - With 16 realization passes instead of 4, G-HIER and ORACLE-G-LAT change by −0.02 to +0.02.
   - Realization at temperature 0.7 adds +0.03 to +0.04 precision (below the margin) and cuts identity failures by 0.09–0.12.
   - Most of the plateau therefore sits in the learned conditionals themselves.
7. **Recommendation (protocol §5): R2 holds at both seeds.** Prioritize representation learning with a predictability objective. The one ambiguity left: is the prior's failure to condition a property of the representation (a very high-rate plan) or of how the prior was trained (25% of rows, a shared network)? A dedicated prior trained on the frozen posterior distinguishes them (§6).

## 1. Reproduction and cost (profile)

`runs/s3/f2/profile_s4x/profile.json`, dev2 val batch 0:
- this module's (four-pass, T 1.0) plan sampler equals the stored F1 plan draws on 100% of rows, and `s3sampler.draw_S` exactly;
- with C1 realization, the codes equal the stored fwd2 codes on 100% of rows;
- the sequential sampler's first token equals the four-pass draw on 100% of rows (the same keys).

| measured cost (batch 256, seconds) | four-pass plan | sequential plan | realization C1 | decode + detect |
|---|---|---|---|---|
| s40 profile (GPU idle) | 1.02 | 5.05 | 1.06 | 0.82 |

**Generator calls per sample:**
- four-pass: 8 (4 plan + 4 realization), every batch;
- sequential: 24 (20 + 4), every batch.

The sequential plan step costs **5× the four-pass plan step** and **3× the whole sampler's calls**. During the runs, two or three of my processes shared the GPU, which inflated per-batch seconds roughly 1.6–2×; the 5× ratio held (four-pass ≈ 1.6–2.2 s, sequential ≈ 10.4–13.7 s).

## 2. Phase 2: plan schedule × temperature (full dev2 evaluation, both seeds)

| condition | precision | Δ vs existing [95% CI] | COV / ceiling | spread ratio | DET px | IDN fail | pos. error vs true future (px) | gap recovered |
|---|---|---|---|---|---|---|---|---|
| four-pass T 1.0 (existing) | 0.174 / 0.185 | — | 0.383 / 0.421 | 0.73 / 0.84 | 3.36 / 3.39 | 0.74 / 0.73 | 7.24 / 7.37 | — |
| four-pass T 0.85 | 0.211 / 0.215 | +0.037 [0.019, 0.054] / +0.030 [0.011, 0.048] | 0.486 / 0.480 | 0.82 / 0.90 | 3.30 / 3.37 | 0.71 / 0.71 | 7.34 / 7.49 | 0.10 / 0.09 |
| four-pass T 0.7 | **0.245 / 0.268** | **+0.071 [0.051, 0.091] / +0.083 [0.062, 0.104]** | **0.569 / 0.537** | 0.92 / 0.94 | 3.25 / 3.26 | 0.69 / 0.65 | 7.49 / 7.58 | 0.20 / 0.24 |
| sequential T 1.0 | 0.176 / 0.194 | +0.002 [−0.018, 0.021] / +0.009 [−0.011, 0.029] | 0.403 / 0.430 | 0.74 / 0.85 | 3.35 / 3.50 | 0.73 / 0.76 | 7.28 / 7.48 | 0.01 / 0.03 |
| sequential T 0.85 | 0.190 / 0.213 | +0.016 [−0.004, 0.036] / +0.028 [0.009, 0.049] | 0.499 / 0.489 | 0.84 / 0.91 | 3.32 / 3.46 | 0.72 / 0.72 | 7.38 / 7.55 | 0.04 / 0.08 |
| sequential T 0.7 | 0.230 / 0.263 | +0.056 [0.035, 0.078] / +0.078 [0.057, 0.100] | 0.555 / 0.523 | 0.94 / 0.97 | 3.29 / 3.32 | 0.70 / 0.67 | 7.56 / 7.69 | 0.16 / 0.23 |
| ORACLE (true-future plan; reference) | 0.532 / 0.525 | +0.357 / +0.340 | 0.309 / 0.298 † | 0.24 / 0.24 † | 2.19 / 2.20 | 0.59 / 0.57 | 3.29 / 3.27 | 1 |

† ORACLE's 16 COV samples share one fixed plan, so these are not quality comparisons.

**Readings (protocol §2.2):**
- **Schedule effect** (sequential − four-pass, same temperature): −0.021 to +0.009 at every temperature and seed. Dependency-aware plan sampling at 3× generator calls gives nothing.
- **Temperature main effect:** monotone in both schedules.
  - Precision gains ≥ 0.05 with LB > 0 at both seeds hold only at T 0.7. They pass every collapse check:
    - COV / ceiling rises (+0.19 / +0.12);
    - the spread ratio rises toward 1;
    - within-context plan diversity stays 19.9 of 20.
  - These are **accepted** gains, but small: at most 24% of the gap.
  - Lowering T does not narrow the futures here. The prior's T 1.0 draws are nearly uniform noise, which makes the realizer produce *less* varied motion (spread 0.73 / 0.84). Sharper draws carry more usable information.
- **Position error vs the true future** worsens slightly at lower T (7.2 → 7.5 px). The plans become more decisive but no more *correct* for this context, consistent with §3.
- **Not compute-matched:** the sequential rows cost 3× the generator calls of the existing sampler. Temperature changes nothing about cost.

**Plan statistics** (against the 2,048 true-future posterior plans; prior_hole's measures):

| condition | NN Hamming to posterior set (LOO posterior: 12.2 / 11.9) | per-position TV, half vs half (floor 0.47 / 0.44) | pooled entropy (nats) | same-context Hamming to own true-future plan |
|---|---|---|---|---|
| four-pass T 1.0 | 17.7 / 17.4 | 0.55 / 0.53 | 6.88 / 6.88 | 19.96 / 19.95 |
| four-pass T 0.7 | 15.1 / 14.7 | 0.53 / 0.50 | 6.77 / 6.78 | 19.91 / 19.90 |
| sequential T 1.0 | 17.7 / 17.4 | 0.55 / 0.53 | 6.86 / 6.86 | 19.97 / 19.95 |
| sequential T 0.7 | 14.8 / 14.2 | 0.54 / 0.51 | 6.74 / 6.74 | 19.92 / 19.91 |

**Reading:**
- Lower temperature moves plans toward the posterior set as a whole (17.7 → 15).
- No condition brings a plan closer to its own context's plan (≈ 19.9 of 20 positions differ).
- Diversity is preserved: within-context mean pairwise Hamming is 19.9–19.97 everywhere.

## 3. Phase 3: conditional plan diagnostic (256 contexts × 16 simulated valid futures)

**Reference sets** (protocol §3.3):
- references: the 8 half-B valid plans of the query's own context (R_same) and of context i + 2 (R_other);
- queries: 8 plans per context from each set;
- RECOMB is built within half A, so it never borrows from the references.

**Plan-space statistics:**

| set | NN Hamming to R_same | NN Hamming to R_other | conditioning gap | hit rate (token present at that position in R_same) | dependency gain D | pooled TV vs half B (floor 0.34 / 0.31) |
|---|---|---|---|---|---|---|
| VALID (held-out half A) | 16.0 / 16.3 | 19.8 / 19.8 | **3.77 / 3.45** | **0.220 / 0.201** | **1.09 / 0.98** | 0.34 / 0.31 |
| OTHER (another context's valid plans) | 19.8 / 19.8 | 19.8 / 19.8 | 0.00 / −0.03 | 0.009 / 0.011 | 0.01 / 0.01 | 0.34 / 0.31 |
| RECOMB (valid, recombined per position) | 17.1 / 17.3 | 19.8 / 19.8 | 2.68 / 2.46 | 0.220 / 0.201 | 0.01 / −0.01 | 0.34 / 0.31 |
| PRIOR (four-pass, T 1.0) | 19.8 / 19.7 | 19.8 / 19.8 | **0.04 / 0.10** | **0.012 / 0.017** | **0.00 / 0.00** | 0.45 / 0.44 |
| SEQ T 1.0 | 19.8 / 19.7 | 19.8 / 19.8 | 0.05 / 0.11 | 0.012 / 0.017 | 0.00 / 0.00 | 0.47 / 0.45 |
| SEQ T 0.7 | 19.6 / 19.5 | 19.8 / 19.8 | 0.23 / 0.27 | 0.024 / 0.028 | 0.01 / 0.02 | 0.46 / 0.43 |

**Ratios to VALID** (95% CI):

| set | r_ctx (conditioning) | hit-rate ratio (context-conditional marginal) | D ratio (dependencies) |
|---|---|---|---|
| PRIOR | 0.010 [0.001, 0.018] / 0.027 [0.016, 0.040] | 0.054 [0.045, 0.064] / 0.083 [0.069, 0.100] | 0.00 / 0.00 |
| SEQ T 0.7 | 0.061 / 0.078 | 0.109 / 0.141 | 0.01 / 0.02 |
| RECOMB | 0.71 / 0.71 | 1.00 (by construction) | 0.01 / −0.01 |

**Decoded quality** (C1, the same COV realization keys for every set; 256 contexts × 16):

| set | precision | COV / ceiling | spread ratio | DET px |
|---|---|---|---|---|
| VALID | **0.489 / 0.501** | **0.813 / 0.809** | 0.91 / 0.91 | 2.30 / 2.29 |
| RECOMB | 0.440 / 0.418 | 0.535 / 0.573 | 0.48 / 0.55 | 2.23 / 2.27 |
| PRIOR (four-pass T 1.0) | 0.161 / 0.182 | 0.383 / 0.421 | 0.73 / 0.84 | 3.54 / 3.59 |
| SEQ T 1.0 | 0.174 / 0.181 | 0.403 / 0.430 | 0.74 / 0.85 | 3.58 / 3.62 |
| four-pass T 0.7 | 0.245 / 0.248 | 0.569 / 0.537 | 0.92 / 0.94 | 3.36 / 3.45 |
| SEQ T 0.7 | 0.232 / 0.233 | 0.555 / 0.523 | 0.94 / 0.97 | 3.43 / 3.51 |
| OTHER | 0.127 / 0.126 | 0.240 / 0.215 | 0.85 / 0.85 | 4.84 / 4.95 |
| ORACLE (true-future plan, fixed) | 0.517 / 0.525 | 0.31 / 0.30 † | 0.24 / 0.24 † | 2.28 / 2.29 |
| G-HIER (its own COV samples) | 0.512 / 0.532 | 0.762 / 0.776 | 0.86 / 0.84 | 2.20 / 2.12 |

**Contrasts** (precision, paired over contexts):

| contrast | s40 | s41 |
|---|---|---|
| VALID − RECOMB | +0.049 [0.025, 0.073] | +0.083 [0.062, 0.105] |
| VALID − PRIOR | +0.328 [0.300, 0.357] | +0.320 [0.292, 0.347] |
| RECOMB − PRIOR | +0.280 [0.246, 0.313] | +0.237 [0.204, 0.269] |
| ORACLE − VALID | +0.028 [−0.005, 0.062] | +0.023 [−0.013, 0.060] |
| G-HIER − VALID | +0.023 [−0.004, 0.051] | +0.031 [0.001, 0.061] |
| PRIOR − OTHER | +0.034 [0.010, 0.057] | +0.056 [0.032, 0.079] |

**Distinguishability and prediction on held-out contexts.** The discriminator is trained on even contexts and tested on odd ones.

| AUC | s40 | s41 |
|---|---|---|
| prior vs valid, 4 features (logistic) | **0.835** | **0.847** |
| hit rate alone | 0.749 | 0.728 |
| nearest same-context distance alone | 0.750 | 0.728 |
| pooled (context-free) log-frequency alone | 0.690 | 0.731 |
| SEQ T 1.0 / T 0.7 vs valid | 0.84 / 0.76 | 0.84 / 0.72 |
| P(valid) → legality of *prior* samples | **0.526** | **0.526** |
| nearest same-context distance → prior legality | 0.529 | 0.536 |

**Readings (protocol §3.6, both seeds unless noted):**
- **Valid plans are good** (VALID ≥ ORACLE − 0.05): yes. **Valid plans are poor**: no.
- **Conditioning mismatch is substantial** (r_ctx < 0.5): yes, at r_ctx 0.01 / 0.03. The prior's plan is about as specific to its context as another context's valid plan, and its decoded precision is only 0.03–0.06 above OTHER's.
- **Context-conditional marginal mismatch is substantial** (hit-rate ratio < 0.5): yes, at 0.05 / 0.08.
  - This is not independent of the conditioning failure. A prior that ignores the frames gets each position's context-specific token set wrong.
  - The context-free marginal is also off: pooled TV 0.45 vs floor 0.34; a context-free log-frequency alone gives AUC 0.69 / 0.73.
- **Dependency mismatch in the prior**: yes. D(VALID) ≈ 1 position; D(PRIOR) ≈ 0.
- **Do dependencies matter for realization?** Precision falls between the prespecified readings: VALID − RECOMB = 0.049 (s40, just under the margin) and 0.083 (s41). Coverage and diversity are not ambiguous: recombination removes a third of the coverage and half the spread.
- **Attribution:**
  - Getting the *per-context, per-position* tokens right is worth most of the precision gap (RECOMB recovers 85% / 74%).
  - Getting their *joint* structure right is worth the remaining precision and most of the coverage.
  - The prior has neither, because it hardly uses the context.
- **Distinguishability:** prior plans are easily told from valid plans on held-out contexts (AUC 0.84). Within the prior's own samples, nearness to valid plans does not predict which video comes out legal (AUC 0.53). Almost every prior plan is off the valid set; the few legal outcomes are not the near-valid plans.

**What these statistics do not show:**
- No support statement: all are distances to 8 reference plans.
- Whether the prior's failure comes from its training or from the representation. The valid plans of one context share a token at only 22% of positions and differ in 16 of 20 positions from their nearest neighbour. The posterior is a very high-rate, future-specific code, and that is hard to predict from the frames. But nothing here shows that a better-trained prior could not learn it (§6).

## 4. Phase 4E probe: is the 0.53 plateau parallel realization or per-token sampling?

| arm, s40 / s41 (precision; Δ vs baseline [95% CI]) | baseline | 16 realization passes | realization T 0.7 |
|---|---|---|---|
| G-HIER | 0.536 / 0.532 | −0.001 [−0.022, 0.020] / +0.018 [−0.004, 0.039] | +0.027 [0.009, 0.046] / +0.042 [0.025, 0.061] |
| G-LAT with the ORACLE plan | 0.532 / 0.525 | −0.015 [−0.037, 0.006] / −0.024 [−0.045, −0.003] | +0.030 [0.012, 0.047] / +0.030 [0.013, 0.047] |

**Other measures:**

| measure | 16 realization passes | realization T 0.7 |
|---|---|---|
| IDN failure | unchanged | −0.086 / −0.112 (G-HIER), −0.120 / −0.125 (ORACLE G-LAT) |
| DET | unchanged | −0.06 to −0.09 px |
| G-HIER COV / ceiling | 0.756 / 0.760 (base 0.762 / 0.776) | 0.762 / 0.760 |
| G-HIER spread | unchanged | unchanged |

**Readings (protocol §4):**
- **Parallel realization sampling contributes:** no, for either arm at either seed. Four times the realization passes is equal or slightly worse.
- **Per-token sampling of low-probability mass contributes** (≥ 0.05): no; the gain is +0.03 to +0.04. It is consistent and positive, and is large for identity.
- **So the plateau sits mostly in the learned conditionals themselves:** capacity, training duration, or code prediction error. The probe cannot separate these without training. The existing evidence points at training duration as at least part of it:
  - Study 1's generators improved from 240k to 480k videos (ILL 0.83 → 0.66 and 0.48 → 0.36), with no sign of flattening;
  - Study 2's A_ovr generator reached precision 0.56 at 240k with the same tokenizer;
  - the tokenizer's reconstruction reaches 0.97.

## 5. Phase 5: conditional recommendation (protocol §5)

| rule | condition | holds? |
|---|---|---|
| R1 | a sequential condition recovers ≥ 50% of the gap without collapse | **no** (best: 16% / 23%) |
| R2 | no sequential condition recovers ≥ 25%, and conditioning or marginal mismatch is substantial | **yes** (both substantial) |
| R3 | valid posterior plans are poor | **no** (VALID ≈ ORACLE ≈ G-HIER) |

**Recommendation:** prioritize **representation learning with a predictability objective** over dependency-aware plan sampling. Realization is not the limit of G-LAT's gap.

**Qualifications the data force:**
1. **The binding failure is conditioning on the observed frames**, more than dependencies among plan tokens. The objective must make the plan predictable *from the context*. A sampler or an ordering inside the plan cannot supply context information the prior does not have.
2. **Dependencies matter second:** for coverage and diversity, and for part of precision.
3. **A plan-temperature of 0.7 is a free inference-time gain** (+0.07–0.08 precision, +0.12–0.19 coverage, no extra calls). It should be a fixed setting in future G-LAT-type evaluations, declared before outcomes. It does not change any previous verdict.

## 6. Remaining ambiguity, and the experiment that resolves it

**Is the prior's near-zero conditioning a property of the plan representation, or of how the prior was trained?**
- **Representation:** a high-rate code, near-uniform per position, whose valid plans for one context differ in 16 of 20 tokens.
- **Prior training:** 25% of training rows; the prior shares the generator; its loss is measured with part of the plan visible, so it can lean on other plan tokens rather than on the frames.

**Distinguishing experiment:** a **dedicated prior on the frozen G-LAT posterior** (two-stage; ≈ 2 GPU-h for both seeds), together with the **G-LAT-40%** arm of the revised design (`ARCHITECTURE_NEXT.md` rev. 2).
- If a well-trained dedicated prior reaches r_ctx ≥ 0.5 and recovers ≥ 50% of the precision gap, the problem is prior training. The predictability objective is then optional.
- If it stays near r_ctx ≈ 0, the high-rate representation is unpredictable from the frames, and the objective is required.

## 7. Phase 1 deliverables in this tier

- **Interpretation audit:** `REPORT_S3.md` §11; claims corrected in `REPORT_S3.md`, `paper/RESULTS_CLAIMS.md` and `paper/METHODS_DRAFT.md`.
- **Gradient-flow regression tests:** `study3/gradflow.py`, `study3/tests/test_grad_flow.py`; results in `results/s3/f2/grad_flow_tests.json`.
  - **What they check:** every arm, under the exact training wrapper (CUDA fp16 autocast, GradScaler, unscale, clipping, AdamW). Every intended parameter must receive a gradient **and** a gradient-driven update beyond AdamW's decoupled weight decay.
  - **Results:**
    - hier, mask, flat and lat (quantized) train 100% of parameters;
    - lat during warm-up trains everything except the prior head and S-mask, by design;
    - naive trains everything except the S-mask embedding, which is unused by design for noise / naive.
  - **G-NOISE:** as trained, its step **fails** the check on transformer weights (defect detected). Both fixes pass:
    - candidate forwards in a separate top-level autocast region;
    - candidates with `cache_enabled=False` inside the training region.
  - **Found while testing:** an autocast region entered with `enabled=False` still counts as nesting, so regions inside it never clear the cast cache. The separate-region fix is therefore fragile under any outer autocast; the `cache_enabled=False` form is the robust one.
  - `latent_gen.py` is unchanged; G-NOISE's results stand as recorded.

## 8. Incidents

- **Gradient-test runs that crashed:** two early runs of the gradient-flow test stopped on an assertion before closing their ledger job (entries "S3 F2 grad-flow regression tests" with `done: false`, length 0). Each ran about 30 s, while Phase 2 jobs already held the GPU, so the union is unaffected. The ledger was not edited.
  - The first stop was a correct finding: the unused `s_mask` in G-NAIVE / G-NOISE, now a documented exclusion.
  - The second was a test-harness defect: the `enabled=False` nesting above, fixed in `gradflow.py`.
- **Cost from my own concurrency:** the per-batch seconds of the Phase 2 runs are inflated by up to three of my processes sharing the GPU. The cost table reports the profile (one process) and run medians separately.
