# Follow-up F2: training-free plan-sampling investigation of frozen G-LAT (protocol)

**Date:** 2026-12-27 (written after the profile job and before any F2 outcome). **Status:** exploratory, not preregistered confirmatory evidence. It changes no previous result or verdict.

**Authorization:** the user's review of 2026-12-27 allows up to **1.0 additional union GPU-hour**, recorded separately from the closed Study 3 ledger (11.526 / 12 h). It allows no training, no downloads and no sealed pools; CPU analysis and regression tests are authorized.

**Ledger:** `results/s3/f2/gpu_ledger.json`, cap 1.0 h. It is routed by `f2common.py`; the Study 3 ledger is never written.

**Code:** `study3/f2/f2_jobs.py` (GPU and CPU stages) and `study3/f2/f2_analyze.py` (CPU).

**Outputs:** `runs/s3/f2/` (not committed: gitignored like every runs directory), `results/s3/f2/` (committed).

## 0. Profile (done before this protocol was written; it fixed the sizes)

`runs/s3/f2/profile_s40/profile.json`: dev2 val batch 0 (256 contexts), seed 40.
- **Reproduction:** this module's plan sampler at (four-pass, T 1.0) equals the stored S draws (F1 `S_c1.pt`) on 100% of rows, and `s3sampler.draw_S` exactly. With C1 realization, the codes equal the stored fwd2 codes on 100% of rows.
- **Cost per batch of 256** (shared GPU, idle at the time):
  - four-pass plan: 1.02 s;
  - 20-pass sequential plan: 5.05 s;
  - realization (C1): 1.06 s;
  - decode and detection: 0.82 s.
- **Projected per condition** (24 batches = 2,048 val + 256 × 16 COV): 0.019 h four-pass, 0.046 h sequential.

**Fixed from the profile:** every Phase 2 condition runs at the **full** existing evaluation size. Nothing is reduced.

## 1. What is held fixed

Everything except the plan sampler is held fixed:
- frozen G-LAT checkpoints `runs/s3/gen_GLAT_s40`, `gen_GLAT_s41`;
- tokenizer A_ovr;
- dev2 contexts, encoded as `eval3.std_stage` does (one call, batch 256);
- the S keys (SEED_VAL / SEED_COV, ids) and R keys (SEED_VAL + 500 / SEED_COV + 500) of the existing evaluation;
- realization C1, unchanged: 4 passes, random R-keyed order, cosine counts 26 / 74 / 110 / 130, T 1;
- batch 256, fp16 autocast.

**The S-keyed commit order is the same in every condition** (kd.perm(20, a = 7)), and so are the per-pass Gumbel noise tags (800, pass index). Consequences:
- (four-pass, T 1.0) is the existing sampler bit for bit;
- the sequential schedule commits the same order one token per pass, and its first token equals the four-pass draw at T 1.0 (profile: 100%).

## 2. Phase 2: plan schedule × temperature (2 × 3, both seeds)

| | T 1.0 | T 0.85 | T 0.7 |
|---|---|---|---|
| **four-pass** (1 + 3 + 5 + 11; 4 plan calls + 4 realization = 8 calls) | existing evaluation (not regenerated; plans from F1 `S_c1.pt`) | new | new |
| **sequential** (20 × 1; 20 + 4 = 24 calls) | new | new | new |

**Temperature** divides the plan logits before the keyed Gumbel draw. It applies to the plan only, never to realization.

**Order of jobs** (one process per seed, the seeds concurrent): seq T 1.0, four-pass T 0.85, four-pass T 0.7, seq T 0.85, seq T 0.7.

**Budget rule:** a condition does not start when live union + its profiled projection > 1.0 − 0.12 h. It is marked `SKIPPED_budget` and reported as not run; sizes are never reduced.

### 2.1 Measures (per seed, per condition)

**Quality** (eval3 scoring, unchanged):
- precision = 1 − ILL (2,048 val);
- COV / ceiling (256 COV contexts × 16);
- spread ratio (model / simulator, COV);
- DET px;
- IDN failure rate;
- position error vs the true future (px; as F1 Phase 3);
- PSNR vs the true future.

**Latent statistics:**
- **marginal:**
  - pooled code entropy and live codes;
  - per-position TV vs the true-future posterior plans (F1 ORACLE latents, 2,048 contexts), with the matched-halves floor;
- **set-level:** nearest-posterior Hamming distance (to the posterior plans of the *other* contexts) vs posterior leave-one-out;
- **same-context:** Hamming(plan_i, posterior_i), vs Hamming(posterior_{i+1}, posterior_i);
- **diversity:** within-context mean pairwise Hamming among the 16 COV plans of each context.

**Cost:**
- generator calls per sample (8 or 24);
- measured seconds per batch of 256 for plan and realization (cuda-synchronized; shared GPU);
- relative cost vs the existing sampler.

### 2.2 Contrasts and readings

**Statistics:** every contrast is vs (four-pass, T 1.0), paired over contexts, with 95% percentile intervals from 10,000 bootstrap resamples. Reported for both seeds.

**Gap recovered:** (precision − PRIOR) / (ORACLE − PRIOR), where PRIOR is (four-pass, T 1.0) and ORACLE is F1's true-future posterior with the same realization keys. ORACLE − PRIOR = +0.36 / +0.34.

**No coverage collapse:** a precision gain is **accepted** only if all three hold:
- COV / ceiling ≥ (four-pass, T 1.0) − 0.05 at both seeds;
- spread ratio ≥ 0.8 × its (four-pass, T 1.0) value at both seeds;
- within-context plan diversity ≥ 0.5 × its (four-pass, T 1.0) value.

Otherwise it is reported as **collapse-confounded**.

**Not compute-matched:** a gain of the sequential schedule costs 3× generator calls (24 vs 8). It is reported as an inference-time effect of additional dependency-aware passes, **never** as a compute-matched architectural improvement.

The temperature main effect is read within each schedule. The schedule effect is read at each temperature.

## 3. Phase 3: conditional plan diagnostic (multiple valid futures per context)

### 3.1 Data

**Futures:**
- 16 independent valid futures for each of the 256 COV contexts (dev2 contexts 0..255);
- simulated from the context's frame-4 state with fresh uniforms;
- these are Study 2's tokenizer-ceiling futures: `default_rng(splits.seed('dev2') + 99)`, the same draw as eval3's `recon_truth`;
- encoded by A_ovr in chunks of 256 videos, then by **each seed's** G-LAT posterior (hard codes).

The 16 futures of a context are split into **half A** (futures 0–7) and **half B** (futures 8–15).

### 3.2 Plan sets (per seed; 256 contexts × 16 plans unless noted)

| set | definition |
|---|---|
| **VALID** | posterior plans of the context's own valid futures |
| **OTHER** | VALID of context i + 1 used for context i: valid plans, wrong context |
| **PRIOR** | the existing four-pass T 1.0 prior plans of the COV evaluation (F1 `S_c1.pt` S_cov) |
| **SEQ** | sequential-schedule prior plans (Phase 2 COV plans, each temperature) |
| **RECOMB** | VALID with each position's tokens permuted independently *within each half* of the context's plans. Preserves every per-context, per-half, per-position token multiset exactly; breaks dependencies between positions |

### 3.3 Latent statistics (matched reference sets, leave-one-out)

**Reference set:** for every query plan of context i, the reference set R_i is the **8 half-B VALID plans** of context i, and R_other is the 8 half-B VALID plans of context i + 2. Every set therefore uses references of the same size (8), and half B is never a query. The queries are:
- VALID half A (the leave-one-out control: valid plans not in the reference set);
- OTHER half A;
- PRIOR plans 0–7;
- SEQ plans 0–7;
- RECOMB half A (built from half A only).

**Statistics per query:**

| statistic | definition | what it isolates |
|---|---|---|
| **same-context NN Hamming** | min over R_i | closeness to this context's valid plans |
| **other-context NN Hamming** | min over R_other | the same, for another context's valid plans |
| **conditioning gap** | other − same | how specific the plan is to its context. Its VALID value is the reference; ratio r_ctx = gap(set) / gap(VALID) |
| **marginal hit rate** | share of positions whose token occurs at that position in R_i | a per-position, context-conditional marginal statistic; joint structure plays no part |
| **dependency gain** D | NN_same(the set's own 8 plans of the context, recombined per position among themselves) − NN_same(the set) | recombining a set's own plans keeps its per-context, per-position marginal statistics (and hit rate) exactly and breaks its joint structure. D > 0 means its plans match valid plans *jointly*, beyond their per-position tokens. VALID's D is the reference; RECOMB's D is 0 by construction (up to noise) |

Pooled (context-free) marginal statistics are kept apart from the context-conditional ones (prior_hole.json's TV and entropy are pooled):
- pooled per-position TV vs VALID, with the matched-halves floor;
- pooled entropy.

**What these statistics can and cannot establish** (stated before the outcome):
- A finite reference set gives only an empirical *distance*, never a support statement. A large nearest-neighbour distance does **not** show that the posterior could not produce a combination.
- The claims are comparative:
  - set X is farther from or closer to this context's valid plans than held-out valid plans are, at matched reference size;
  - its excess is or is not explained by its per-position marginal statistics.

### 3.4 Decoded quality

**Realization:** VALID, OTHER and RECOMB are realized with C1 and the COV R keys of the existing evaluation (SEED_COV + 500, ids 0..4095), so all sets share R noise row for row. PRIOR and SEQ come from the existing / Phase 2 COV items.

**Per set:**
- per-context precision (1 − ILL);
- COV / ceiling;
- spread ratio;
- DET px;
- per-sample legality (the per-sample flag that ILL averages).

### 3.5 Distinguishability and prediction on held-out contexts

**Split:** contexts are split by parity: even contexts train, odd contexts test.

**Discriminator:**
- **model:** a logistic regression on 4 per-plan features: same-context NN Hamming, other-context NN Hamming, marginal hit rate, and its pooled code log-frequency under VALID;
- **training:** on the even contexts, to separate PRIOR plans 0–7 from VALID half-A plans;
- **reported on the odd contexts:**
  - AUC (prior vs valid);
  - AUC with the marginal hit rate alone;
  - AUC with the context-free features alone (pooled log-frequency).

**Prediction of quality:** on the odd contexts, AUC of the discriminator's P(valid) for predicting each PRIOR sample's legality; the same for the same-context NN Hamming alone. Samples undefined for ILL are excluded.

**Sizes:** all fixed (256 contexts, 16 futures, 8 / 8 halves, parity split). Bootstrap intervals are over contexts (10,000 resamples).

### 3.6 Readings (prespecified)

**Valid plans are good** (realization is not the binding limit at this quality level) if VALID precision ≥ ORACLE precision − 0.05 at both seeds. ORACLE is F1's true-future posterior on the val contexts. If VALID precision < G-HIER − 0.10 at both seeds, **valid plans are poor**.

**Dependencies matter for realization** if VALID − RECOMB precision ≥ 0.05 with LB > 0 at both seeds. If |VALID − RECOMB| < 0.05 at both seeds, dependencies do not measurably matter.

**Conditioning mismatch:**
- **substantial** if r_ctx(PRIOR) < 0.5 at both seeds: the prior's plans are less than half as context-specific as valid plans;
- **small** if r_ctx ≥ 0.8.

**Marginal mismatch:**
- **substantial** if PRIOR's marginal hit rate < 0.5 × VALID's at both seeds;
- **small** if ≥ 0.8 ×.

**Dependency mismatch in the prior** (a combination problem beyond its marginals) if D(VALID) ≥ 0.5 positions and D(PRIOR) < 0.5 × D(VALID), at both seeds.

## 4. Phase 4E probe: does realization sampling cap the 0.53 plateau? (runs only after Phases 2–3 complete and if ≥ 0.10 h remain)

Realization-only variations on frozen generators. The plan is unchanged.

| arm | plan | variations | items |
|---|---|---|---|
| G-HIER s40, s41 (s40 = Study 2 `gen_A_ovr`, as the existing evaluation) | the existing S draw (G0 ∪ G1, 2 passes per group, T 1) | R16: 8 passes per group for G2, G3 (16 realization passes vs 4); RT07: 2 passes per group at temperature 0.7 | dev2 fwd2 2,048 + COV 256 × 16 |
| G-LAT s40, s41 | the ORACLE latent (posterior of the true future, as F1) | R16: 16 cosine passes; RT07: 4 passes at T 0.7 | dev2 fwd2 2,048 |

**Baselines:** the existing G-HIER evaluation and F1's ORACLE (4 passes, T 1, the same keys).

**Readings:**
- **Parallel realization sampling contributes** if R16 − baseline precision ≥ 0.05 with LB > 0 at both seeds, for that arm.
- **Per-token sampling of low-probability mass contributes** if RT07 − baseline precision ≥ 0.05 at both seeds, with G-HIER's COV / ceiling not more than 0.05 below baseline.
- **Otherwise** the plateau is attributed to the learned conditionals themselves (capacity, training duration, or tokenizer-code prediction error). The probe cannot separate these without training. The existing evidence is reported instead:
  - Study 1 ILL at 120k / 240k / 480k videos;
  - Study 2 A_ovr at 240k (precision 0.56);
  - the 0.97 tokenizer-reconstruction ceiling.

## 5. Conditional recommendation (user's Phase 5, made operational before the outcome)

Each criterion must hold at both seeds.

| # | condition | recommendation |
|---|---|---|
| R1 | some sequential condition recovers ≥ 50% of the ORACLE − PRIOR precision gap with no collapse (§2.2) | prioritize efficient dependency-aware plan sampling (a learned order or few-pass dependency-aware sampler); PPL's predictability term becomes secondary |
| R2 | no sequential condition recovers ≥ 25%, and conditioning or marginal mismatch is substantial (§3.6) | prioritize representation learning with a predictability objective (revised PPL) |
| R3 | valid posterior plans are poor (§3.6) | prioritize realization |
| R4 | anything else (for example 25–50% recovered, or mismatch neither substantial nor small) | report which explanations remain, and the single experiment that would separate them |

Several may hold at once (for example R2 and a probe effect). All that hold are reported. R3 overrides.

## 6. Non-outcome work in the same tier (no GPU beyond seconds)

- **Phase 1:** interpretation audit (G-FLAT, plateau wording, prior-hole claims). G-NOISE gradient regression tests (`study3/tests/test_grad_flow.py`): every intended trainable parameter of every arm must receive a non-zero gradient and a gradient-driven update (beyond decoupled weight decay) under the exact training wrapper (CUDA fp16 autocast, GradScaler, clipping, AdamW). The test must also show that it *detects* G-NOISE's defect.
- **Phase 4:** the revised architecture document, `study3/ARCHITECTURE_NEXT.md` (revision 2).
