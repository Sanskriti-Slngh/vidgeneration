# PPL-2 protocol: dedicated prior (Stage I), 2 × 2 predictability × nested-dropout factorial (Stage II), architecture evaluation (Stage III)

**Status:** prospective. Written on 2026-12-27, after the workload profile, the gradient/leakage tests and two implementation smoke runs of C0 (§2.6), and **before any PPL-2 model outcome.** The committed version is the reference. A later change is an amendment with a date, a reason, and a statement of what had been observed.

**Authorization:** user approval of 2026-12-27.
- New tier with a hard cap of **15 union GPU-hours**, including profiling, failed runs, pilots, training, evaluation and retries.
- Separate ledger `results/s3/ppl2/gpu_ledger.json` (`p2common.py`). The closed Study 3 ledger (11.526 h) and the F2 ledger (0.597 h) are never written.

**Sealed:** confirm3, confirm2 and Study 1's final pool stay sealed. Nothing here opens them.

**Pools:**
- **Primary development evaluation:** dev2 (2,048 val contexts; COV contexts 0..255) and dev3t (256 trajectory contexts), exactly as every Study 3 arm.
- **Pilot selection:** a fresh pool, `pilot2` (`p2splits.py`, 1,024 contexts, new seed checked unique). It is used for β selection and pilot collapse checks only.

**Code:** `rncm/study3/ppl2/`
- `catgen.py`: models and losses;
- `train_p2.py`: training;
- `p2sample.py`: samplers;
- `eval_p2.py`: evaluation;
- `test_p2.py`: tests;
- `p2_jobs.py`, `p2_sched.py`: schedule and guards;
- `p2_analyze.py`: analysis.
  - The pilot-selection and Stage I parts are committed with this protocol. They were dry-run on stand-in data: G-LAT's existing results as "DP", which reproduce F2's r_ctx 0.010; plus synthetic pilot files.
  - The Stage II part (`p2_analyze_s2.py`) is committed before any Stage II evaluation output exists.

## 1. Questions and hypotheses

The original hypothesis is that a video generator should learn intermediate representations that:
- keep useful information about possible futures;
- are predictable from the available context;
- organize dependencies so that generation is easier.

PPL-2 tests the **predictability** and **learned-organization** parts on the G-LAT plan latent.

| id | question | primary measure | test |
|---|---|---|---|
| S1 | Does a dedicated prior, trained on the frozen G-LAT posterior, recover the original prior gap? | gap recovery + r_ctx + collapse checks (§6.1) | prespecified thresholds, both seeds |
| P1 | Does encoder-side predictability pressure (factor A) improve PRIOR precision? | A main effect on precision | one-sided, Holm (§1.2) |
| P2 | Does nested dropout (factor B) improve PRIOR precision? | B main effect on precision | one-sided, Holm |
| P3–P6 | Does PPL-2 (CAB) reach the no-plan and designed-plan baselines? | CAB − G-FLAT and CAB − G-HIER on precision and COV / ceiling | non-inferiority, margin 0.05, Holm |
| (sec.) | interaction, recipe (G-LAT-40 − G-LAT), posterior type (C0 − G-LAT-40), coordination, context use, information retention, ordering, latency | §4 | 95% CIs, descriptive |

### 1.1 Measures and margins

**Margins:**
- precision (1 − ILL on dev2 val 2,048 × 1): **0.05**;
- COV / ceiling (256 contexts × 16): **0.05**;
- κ_T (dev3t, `s3a_analyze.coordination`, cv tracker, all contexts, all samples): **0.05**.

The secondary measures use the definitions of Study 3 and F2:
- IDN, DET, PSNR, position error vs the true future;
- spread ratio, within-context diversity;
- r_ctx, hit-rate ratio, dependency gain D.

### 1.2 Statistics

**Pairing and bootstrap:**
- Every contrast is paired over contexts. All arms use the same contexts, S keys and R keys.
- 10,000 bootstrap resamples of contexts, the same index matrix for every arm of a seed (F2 convention).
- COV / ceiling is a ratio of sums over contexts.
- κ_T uses `s3a_analyze`'s paired index matrix (`boot_I(256, 12345)`).

**Primary family, per seed** (one-sided bootstrap p-values, minimum 1e-4; Holm at α = 0.05 over six tests):

| test | estimate | H1 | counts as a finding when |
|---|---|---|---|
| P1 | A = ½[(CA − C0) + (CAB − CB)] on PRIOR precision | A > 0 | Holm-rejected at **both** seeds and point estimate ≥ 0.05 at both seeds |
| P2 | B = ½[(CB − C0) + (CAB − CA)] on PRIOR precision | B > 0 | as P1 |
| P3 | CAB − G-FLAT, precision | Δ > −0.05 | Holm-rejected at both seeds |
| P4 | CAB − G-FLAT, COV / ceiling | Δ > −0.05 | as P3 |
| P5 | CAB − G-HIER, precision | Δ > −0.05 | as P3 |
| P6 | CAB − G-HIER, COV / ceiling | Δ > −0.05 | as P3 |

**Other rules:**
- **Seeds:** a finding requires both seeds. Seeds are never selected or pooled for a claim; the pooled mean is descriptive only.
- **Secondary measures:** two-sided 95% CIs, no multiplicity adjustment, labelled descriptive. Examples:
  - the interaction (CAB − CB) − (CA − C0);
  - recipe, posterior type, κ_T, IDN, the mechanism measures.

**Choice of CAB:** CAB (both components) is the prespecified PPL-2 arm for P3–P6. CA is reported with the same contrasts as secondary.

## 2. The loss, stop-gradient paths, and what each test establishes (user point 1)

### 2.1 Categorical arms (C0, CA, CB, CAB): `catgen.py`

The full specification is in the module docstring of `catgen.py`. In summary, for each batch:
- **Row types:** each of 32 rows is a *prior row* with probability 0.40, otherwise a *posterior row*.
- **Posterior:** G-LAT's encoder produces a normalized feature f_j for each of the 20 plan slots.
- **Plan code:** after the 1,500-step continuous warm-up (identical to G-LAT's), the code is sampled:
  k_j ~ q_j = 0.99 softmax(κ cos(f_j, cb)) + 0.01 / 1024.
  - The codebook cb uses G-LAT's EMA codebook and restart rules.
  - κ is learned.

**Loss terms:**

| term | definition | gradient reaches | coefficient |
|---|---|---|---|
| L_real | CE of the masked code tokens, posterior rows; plan input from_c(ST one-hot @ cb) | generator, from_c, encoder, κ (straight-through) | 1, all arms |
| L_commit | 0.25 ‖f_j − sg cb[k_j]‖² (G-LAT's) | encoder (not κ) | 1, all arms |
| **L_prior** (prior fitting) | mean over prior-row hidden slots of −Σ_k sg q_j(k) log p_j(k \| c, z_visible) = KL(sg q_j ‖ p_j) + const | generator (prior head, transformer), from_c. **Not the encoder:** visible posterior tokens in prior rows enter as hard from_c(cb[k_j]), with no straight-through | **1 in all four arms** |
| **L_enc** (factor A) | β · (20 / 340) · mean_j max(λ, mean over prior rows with slot j hidden of KL(q_j ‖ sg p_j)); λ = 1 nat | encoder and κ only | β = 0 in C0, CB; β* (§3.4) in CA, CAB |

**Consequences:**
- **Factor A** is exactly the encoder-side term. The prior-fitting objective, its coefficient, every forward and backward pass, and the compute are identical across the four arms. β multiplies only L_enc.
- **Scale of β:** 20 / 340 makes β = 1 the ELBO weighting: one nat of plan rate is charged like one nat of realization code length.

**Interaction with the existing masked CE:** L_prior *is* G-LAT's masked plan CE, with a soft target (the posterior distribution instead of its hard code). Both use the same mask distribution:
- prior rows: realization all hidden, a cosine share of the 20 slots hidden in a random order;
- posterior rows: plan visible, realization masks unchanged.

**Nested dropout (factor B):** half of the posterior rows are truncated.
- Slots m..19 are hidden, with m = min(G, 20), G ~ Geometric(0.114); E[m] = 7.99, P(m = 20) = 0.10.
- The other posterior rows see all 20 slots.
- Prior rows are unaffected.

### 2.2 G-LAT-40 (unchanged G-LAT, prior share 0.40)

The only change is `latent_gen.step_loss(prior_share=0.40)`. The default 0.25 leaves Study 3's computation unchanged.

**A documented difference:** in G-LAT and G-LAT-40, visible posterior tokens in prior rows enter through the VQ's straight-through estimator. **The prior-fitting CE therefore reaches the posterior encoder:** it pushes visible slots to predict the hidden ones. This is an implicit inter-slot predictability pressure, and test B demonstrates it. The categorical arms block this path, so in them factor A is the only encoder-side predictability pressure.

The comparison C0 − G-LAT-40 therefore changes three things at once:
- stochastic vs deterministic code;
- this gradient path;
- the soft vs hard target.

It is reported as "posterior type", not as one mechanism.

### 2.3 Masked conditional KL vs the joint KL

The joint rate of the plan is KL(q(z | x, c) ‖ p(z | c)). For a factorized q and an autoregressive factorization of p in a fixed order σ, the chain rule gives:

KL_joint = Σ_t E_q KL(q_{σ_t} ‖ p(· | c, z_{σ<t})).

**What L_enc averages instead:** single-slot conditional KLs. A slot is hidden together with a cosine-distributed number of other slots; the condition is the visible slots, sampled from the same posterior. Pooling over hidden slots weights the conditioning-set sizes by (number hidden) × (cosine schedule).

**It is therefore a reweighted surrogate, not the joint KL:**
- It would equal KL_joint / 20 only for a self-consistent p and uniform weights over the conditioning-set size.
- The any-order prior is not guaranteed self-consistent across orders, so no exact joint KL exists for it.
- The schedule over-weights large hidden sets. At the limit, all 20 hidden, the term is Σ_j KL(q_j ‖ p_j(· | c)): the per-slot marginal KL given the context alone. This rewards context-predictability more than inter-slot predictability.

**What the training logs report:**
- `rate_nats`: the batch mean of the per-slot surrogate KL;
- `rate_fb_share`: the share of slots below λ.

The evaluation reports the context-only rate (all slots hidden) separately (§4.2).

### 2.4 Free bits

max(λ, ·) removes the gradient of L_enc for any slot whose batch-averaged KL is below 1 nat. That **prevents the pressure from driving a slot below λ**. It **does not keep the slot informative.**
- A slot can sit at 1 nat of KL that carries no information about the future, for example noise the prior cannot predict.
- Information retention is therefore measured directly: posterior gain, ORACLE and VALID decoded quality, prefix CE gains (§4.3).

### 2.5 Tests (`test_p2.py`; all passed before this protocol)

Results are in `results/s3/ppl2/tests_p2.json`.

**A. Exact production wrapper, full-size models.** The wrapper is the production one: fp16 autocast, GradScaler, unscale, clip, AdamW.
- **Arms covered:** every new arm, in each phase:
  - C0, CA, CB and CAB, both warm-up and sampled;
  - G-LAT-40, warm-up and quantized;
  - the dedicated prior.
- **What passes:** every parameter receives a finite non-zero gradient and a gradient-driven update.
- **Documented warm-up exclusions:**
  - s_head (no prior loss during the warm-up);
  - log κ (not yet used);
  - s_mask, in arms without nested dropout.
- **Frozen G-LAT** under the dedicated prior: no gradient; parameters and buffers unchanged.

**B. Each pathway alone**, scaled backward as in production:
- L_real reaches all 57 encoder tensors and the generator, not the prior head;
- L_commit reaches the encoder only;
- L_prior reaches no encoder tensor, even though its batch has visible posterior tokens (from_c's gradient comes only from them);
- L_enc reaches the encoder and κ only, and nothing at β = 0;
- G-LAT's prior CE reaches its VQ encoder (the documented path).

**C. Sampler reproduction.** `p2sample` on G-LAT s40 reproduces `s3sampler.draw_S` / `draw_R` bit for bit. The eval3 hook reproduces the original, and draws are batch-invariant.

**D. No information from future frames.** Two inputs share frames 0..4 and differ in frames 5..14. For each of the G-LAT joint prior, an untrained CatGenS and an untrained DPrior, the following are identical:
- the context latents;
- plan draws (random order T 1, slot order T 0.7, 4-slot prefix);
- realized codes, including with hidden slots.

The posterior does differ, so the test can detect a dependence. ORACLE, VALID, SHUF and ORACLE-prefix use future information **by design**. They are reference conditions, never generation results.

**E.** The nested-dropout truncation mean (formula and 200k draws).

### 2.6 Implementation record before this protocol

**Smoke 1** (revision 1 of the categorical posterior: free logits head over 1,024 codes, no warm-up; C0, seed 40):
- **Result:** collapse within 300–500 steps. One code per slot for every video: max q 0.99, 11 live codes, batch MI 0.000, posterior gain 0.000 at step 500.
- **Record:** kept in `runs/s3/ppl2/gen_smoke_C0_r1/`.
- **Fix (revision 2, §2.1):** G-LAT's posterior and warm-up, made stochastic. This is the same failure G-LAT's own VQ showed in its CPU toy test.

**Smoke 2** (revision 2, C0, seed 40, the first 72k videos of the 240k schedule): result in §2.7, recorded before this protocol was committed. Its only use is the go / no-go below.

**Go / no-go:** go if, at the end of smoke 2, posterior gain > 0.02 nats per token and more than 64 live codes. Otherwise the posterior is revised again before any pilot.

### 2.7 Smoke 2 result (recorded before this protocol was committed)

C0 revision 2, seed 40. `runs/s3/ppl2/gen_smoke_C0/log.jsonl`; stopped at 72k videos (`gen_stop.pt`).

| step | phase | posterior gain (nats / token, 256 dev2 contexts) | live codes | batch MI (nats / slot) | q entropy (nats) | κ |
|---|---|---|---|---|---|---|
| 500 | continuous warm-up | 0.23 | — | — | — | 10.0 |
| 1,000 | continuous warm-up | 0.70 | — | — | — | 10.0 |
| 1,600 | sampled | — | 1,024 | 1.36 | 4.62 | 10.23 |
| 1,700 | sampled | — | 1,024 | 1.32 | 4.71 | 10.49 |
| 2,000 | sampled | **1.59** | 1,024 | — | — | — |

**Go:** posterior gain 1.59 > 0.02 and 1,024 > 64 live codes.

**Uses of this checkpoint:**
- The evaluation pipeline smoke (`eval_p2.py`, arm SMOKE_C0, p3 reduced to 8 contexts) runs on this checkpoint as an implementation check and as the evaluation-cost profile.
- **No smoke number enters any comparison.**

## 3. Arms and training

**Recipe** (`train_p2.py` = `train_gen3.py`'s, line for line):
- 7,500 steps × 32 = 240k videos;
- AdamW 4e-4, betas (0.9, 0.95), weight decay 0.01, 2% warm-up + cosine, clip 1;
- fp16;
- data stream Source(1000 · seed), torch seed = seed;
- seeds **40 and 41** for every main arm.

**Matching:** all categorical arms share the same data, compute, optimizer, prior share (0.40) and evaluation. A 2 × 2 cell differs only in β and the nested-dropout flag. Initial weights are identical per seed.

| arm | what | seeds | stage |
|---|---|---|---|
| DP | `catgen.DPrior` (D 320, 8 layers, 8 heads; context + 20 plan slots). Trained only on the frozen G-LAT posterior codes (VQ argmin, fp32) of the same seed's G-LAT, with cosine-masked plan CE; 240k videos, 100% prior rows. Sampling: G-LAT's four-pass sampler with the DP's logits; realization: the frozen G-LAT, C1 | 40, 41 | I |
| C0 / CA / CB / CAB | §2.1 | 40, 41 | II |
| G-LAT-40 | §2.2 | 40, 41 | II |
| G-FLAT | `train_gen3.py --arm flat` (identical to s40) | 41 (new); 40 exists | II |
| references (existing, frozen) | G-LAT (25%), G-HIER, G-FLAT s40, G-NAIVE (s40, secondary) | — | — |

### 3.1 Order

Stage I (DP training and its primary evaluation) runs first. The 2 × 2 and G-LAT-40 are launched only after the Stage I readout (§6.1) has been written by `p2_analyze.py --stage1`.

Stage II proceeds in every case.
- The Stage I rules decide what is reported and prioritized, not whether Stage II runs.
- Even a dedicated prior that met the full target would leave open the question Stage II asks: does learning the representation for predictability add a benefit over fitting a prior to a fixed representation?
- The pilot and G-FLAT s41 do not depend on Stage I's outcome. They may run alongside it.

### 3.2–3.3 Wall limits

- Each training exits cleanly at its wall limit: generator arms 2.1 h, DP 1.8 h, pilot 1.3 h.
- A training that exits at its wall limit is resumed from its checkpoint; it is never shortened.

### 3.4 β pilot (deterministic selection rule)

**Runs:** four categorical runs at pilot seed **39**, factor B off, β ∈ {**0**, **0.1**, **0.3**, **1.0**}. Each is the first **120k videos** of the 240k schedule, so the learning rate at the stop equals the main runs' at 120k. 60k videos would end only 375 steps after the 1,500-step warm-up.

**Measured on the pilot pool** (`eval_p2 --parts pilot`), at T 1.0, random order:
- PRIOR samples (1,024 × 1) → precision;
- posterior gain (nats per token, all codes hidden; own vs another context's posterior plan);
- ORACLE realization CE;
- live posterior codes;
- context-only rate;
- ΔCE_ctx at m = 0.

**Collapse checks** for β > 0, relative to the β = 0 pilot:
- (i) posterior gain ≥ 0.5 × that of β = 0, and ≥ 0.05;
- (ii) ORACLE CE ≤ that of β = 0 + 0.05 nats per token;
- (iii) live codes ≥ 0.5 × that of β = 0.

**Rule:**
1. β* is the passing β with the highest pilot PRIOR precision.
2. If another passing β is within 0.02 of it, the one with the larger posterior gain is chosen.
3. If none passes, β* = 0.1, and CA / CAB are labelled "collapse at pilot".
4. If the β = 0 pilot itself has posterior gain < 0.05, the categorical posterior is reported as non-functional. CA / CAB / C0 / CB are not trained, and the tier reports Stage I, G-LAT-40 and G-FLAT only.

**Locking:** the selection is written to `results/s3/ppl2/beta_selection.json`. CA / CAB jobs read β* from it, and β is never changed afterwards. Pilot outcomes on dev2 / dev3t are not computed.

## 4. Evaluation (Stage III)

Every evaluated arm, both seeds, the same contexts and keys (`eval_p2.py`):

| item | content | arms |
|---|---|---|
| std | dev2 fwd2 2,048 × 1 + COV 256 × 16; the arm's plan sampler (random order, T 1.0) | all |
| p3 | dev3t nested 256 × 16 × 8 + coupled 256 × 16 × 4 + pathway: κ_T, D_T | C*, G-LAT-40, G-FLAT s40 / s41 (DP: secondary) |
| swap | ORACLE and SHUF plans, dev2 val + COV, C1 | C*, G-LAT-40 (G-LAT: F1's) |
| cond | VALID / OTHER / RECOMB (16 valid futures × 256 COV contexts), C1 + per-sample legality; PRIOR = the std COV samples | C*, G-LAT-40; DP reuses F2's (frozen posterior and realizer) |
| ctxuse | §4.2 | G-LAT, DP, G-LAT-40, C* |
| slot | std with slot-order plan sampling (identical weights) | C* |
| T07 | std at plan temperature 0.7 (secondary, declared) | C*, G-LAT-40, DP |
| prefix | §4.4 | C* (CE gains also G-LAT, G-LAT-40) |
| latency | measured seconds per 256-sample batch: plan sampling, realization, decode (shared GPU; median of 3) | all |

### 4.1 Reporting that cannot credit oracle deterioration (user point 3)

**For every plan arm**, with 95% CIs:
- absolute PRIOR, ORACLE and VALID precision;
- absolute COV / ceiling for PRIOR and VALID;
- **reference gap closure:** (PRIOR_X − PRIOR_G-LAT) / (ORACLE_G-LAT − PRIOR_G-LAT), with the frozen G-LAT of the same seed as reference (ORACLE 0.532 / 0.525, PRIOR 0.174 / 0.185);
- **within-model gap:** ORACLE_X − PRIOR_X, and its ratio to G-LAT's;
- coverage, spread, diversity, IDN, DET, position error, κ_T.

**Gap-closure claims use only the reference gap closure.**

**Information-discard flag** (any of):
- ORACLE_X < ORACLE_G-LAT − 0.05;
- VALID COV / ceiling < G-LAT VALID's − 0.05;
- posterior gain < 0.5 × G-LAT's.

**Collapse rule** (prespecified in revision 2): posterior gain < 0.05 nats per token, or κ_T < G-LAT's − 0.05, at either seed.

### 4.2 Context use (user point 2)

**Valid-token CE:** for the VALID posterior plans (4,096 per arm), the prior's CE of each hidden token is computed with:
- (a) the correct context;
- (b) a shuffled context (context i + 1).

The plan tokens, the visible set and every key are held fixed. ΔCE_ctx = CE_shuffled − CE_correct, in nats per token. The KL and TV between the two predicted distributions are also reported.

**Visible set** (per order):
- **m:** all hidden (m = 0) or a visible prefix m ∈ {1, 2, 4, 8, 16};
- **orders:** the random S-keyed order, and the slot order.

**Reading** (descriptive):

| pattern | reading |
|---|---|
| ΔCE ≈ 0 and KL ≈ 0 at m = 0 | ignores the context |
| ΔCE > 0 at m = 0, falling with m while CE_correct falls | uses the context, then relies on the committed plan tokens |
| ΔCE ≤ 0 or CE_correct ≥ CE under the shuffled context | uses the context incorrectly |
| CE_correct at m = 0 near the marginal (shuffled) CE but much lower at m ≥ 1 | relies excessively on earlier plan tokens |

**Plan agreement under a context swap** (dev2 val 2,048, four-pass, T 1):
- the agreement of plans drawn with the correct vs the shuffled context, under identical keys;
- compared with the agreement under a key swap with fixed context.

Agreement near 1 under a context swap means the context does not move the plan.

### 4.3 Conditional diagnostic and information retention

- **F2 Phase 3 statistics,** as in F2: r_ctx, hit-rate ratio, D, RECOMB / VALID / OTHER / PRIOR decoded, discriminator.
- **Posterior gain** (G6).
- **Context-only rate:** KL(q ‖ p(· | c)), all slots hidden.
- **Aggregate perplexity and live codes.**
- **κ (the learned inverse temperature)** and posterior entropy.

### 4.4 Ordering (factor B; user Stage III)

- **Inference order** (identical weights, all C* arms): (B, slot) − (B, random) and (no B, slot) − (no B, random).
  - The training effect of B is (B, random) − (no B, random).
  - Without B, slot order is arbitrary and slot ≈ random is the control.
- **ORACLE prefixes** (dev2 val contexts 0..1023): the ORACLE plan with only m ∈ {1, 2, 4, 8} slots visible, either:
  - the **first m** slots;
  - a **keyed random m-subset**.

  The other slots are hidden; C1. The **learned-content-order** contrast is first-m − random-m within an arm, compared between B arms and non-B arms.
- **Caveat** (stated with every result):
  - B arms are trained on prefixes only, never on random subsets, so their random subsets are out of distribution.
  - Non-B arms are trained on neither.

  The B arms' first-m − random-m is therefore an upper bound on a learned content order. The B arms' first-m vs the non-B arms' first-m is the in-distribution comparison.
- **PRIOR prefixes:** a plan of only m slots drawn by the prior (slot order vs random order), C1.
- **Realization CE gain** (512 contexts, all codes hidden): CE(m = 0) − CE(m) for m ∈ {0, 1, 2, 4, 8, 20}, first vs random. Also computed for G-LAT and G-LAT-40 (exchangeable-slot references).
- **Realizer-free per-slot statistics** (from VALID): per slot, the number of distinct codes across the 16 futures of a context and ΔCE_ctx at m = 0. Do early slots vary with the future, and are they context-predictable?
- **Training-length caveat:** m = 20 truncation was seen in about 10% of the truncated rows, so 55% of posterior rows saw full plans.

### 4.5 Cost

- **Training:** compute units and wall seconds (logs); union GPU-hours (ledger).
- **Inference:** generator calls per sample (plan 4 + realization 4 = 8 for every plan arm and DP; DP's plan calls run a 340-token model instead of 680), and the latency item.

## 5. Budget, guards, priorities

**Scheduler:** `p2_sched.py`, adapted from `s3_sched.py`, with ledger cap **15.0**, MAX_GPU 3, MAX_CPU 3.
- **Launch rule:** a GPU job is launched only if the projected union is ≤ 15.0 − 0.15 h. The projection counts the ledger, running jobs extended to their wall limits, and the new job's wall limit.
- **Live stops:**
  - no launch at live ≥ 14.7 h;
  - at live ≥ 15.0 h the scheduler terminates **its own** jobs (process tree of the job it started) and exits.
- **Other processes:** other users' processes are never touched. Every supervised attempt (crashed or failed) enters the ledger.

**Priority order** (under contention, primary before secondary):
1. tests (done);
2. DP s40 / s41 training;
3. pilot (4 runs);
4. DP primary evaluation (std, ctxuse);
5. G-FLAT s41 training;
6. after the Stage I readout: G-LAT-40, C0 and CB at both seeds;
7. after β*: CA and CAB at both seeds;
8. primary evaluations as models finish (std + p3 + swap + cond + ctxuse for C*, G-LAT-40 and G-FLAT; G-FLAT s40's p3);
9. secondary (slot, prefix, T07, DP p3, G-LAT reference ctxuse / prefix CE).

Evaluation sizes are never reduced. A secondary item that cannot fit is reported as **not run**.

**Amendment A1 (2026-12-28 00:10; priority order only).**
- **Change:** the 2 × 2 trainings (C0, CB, CA, CAB at both seeds; the primary family P1–P6) are launched before G-LAT-40 (secondary).
- **Reason:** other users hold about 8 GB of GPU memory and the GPU is at about 90% utilization, so the memory guard admits two of this tier's jobs at a time. That makes the union-hour projection tight. The user's instruction is to prioritize the matched two-seed primary comparisons under contention.
- **What had been observed:** the pilot and β* (§3.4), and the Stage I readout. No Stage II training had started, and no Stage II outcome exists.
- **Extension (2026-12-28 03:08):** the primary evaluations of the 2 × 2 arms and G-FLAT also run before the G-LAT-40 trainings, for the same reason. At that time the seed-40 2 × 2 and C0 s41 were trained; no Stage II evaluation had run.
- **Unchanged:** every arm, criterion, test and evaluation size.

**Estimate** (profile, 3 concurrent):
- generator training 0.65 s per step (1.36 h per 240k);
- DP 0.52 s per step (1.08 h);
- trainings ≈ 6.6 union h;
- evaluations ≈ 4.5 h;
- total ≈ 11–12 h (cap 15).

## 6. Decision rules and readings (prespecified)

### 6.1 Stage I

Let g = (PRIOR_DP − PRIOR_G-LAT) / (ORACLE_G-LAT − PRIOR_G-LAT) and r_ctx = DP's r_ctx vs VALID (F2's definition).

**Collapse checks** (F2 §2.2), relative to G-LAT PRIOR:
- COV / ceiling ≥ G-LAT's − 0.05;
- spread ratio ≥ 0.8 × G-LAT's;
- within-context plan diversity ≥ 0.5 × G-LAT's.

**Rules:**

| condition (point estimates, both seeds; CIs reported) | report |
|---|---|
| g ≥ 0.5 **and** r_ctx ≥ 0.5 **and** collapse checks pass | "improved prior training is sufficient to explain a substantial part of the original failure" |
| the above **and** DP within 0.05 of G-HIER **and** G-FLAT on precision and COV / ceiling | additionally: "the priority becomes whether representation learning adds a benefit". The Stage IV reading of Stage II is then framed against DP |
| otherwise | "a dedicated prior on this representation does not recover the gap". This is not taken as proof that the representation is intrinsically unpredictable (one prior architecture, one training length) |

**G-FLAT comparison:** G-FLAT is compared per seed. G-FLAT s41 may finish after the readout, in which case its comparison is completed in the final report.

### 6.2 Stage II readings

| outcome | reading |
|---|---|
| P1 found, and P3–P6 hold | the architectural claim holds |
| P1 found, P3–P6 not all | partial: report the gap closed and the rate in nats |
| P1 not found; C0 or G-LAT-40 closes the gap | recipe or posterior type, not encoder-side predictability |
| P1 not found and nothing closes the gap | the rate objective is not sufficient; compare with DP (Stage I) |
| P2 found | inspect §4.4 for a learned order |
| P2 not found | ordering adds nothing at the level of precision; §4.4 still reported |

### 6.3 Stage IV (conditional interpretation)

The final report answers, from the evidence of §4:
- **If A works:** how much is context conditioning (ctxuse, r_ctx) and whether useful future information is retained (§4.1 flag, §4.3).
- **If B works:** whether a hierarchy emerged (prefix and per-slot) and whether shorter plans suffice (PRIOR prefixes).
- **If both work:** the interaction.
- **If neither works:** what the evidence attributes the failure to:
  - optimization (training curves);
  - posterior collapse (§4.1 rule);
  - the representation (DP vs C*);
  - the mechanism (rate achieved, but no context use).
- **If the architecture matches the baselines:** one concrete extra advantage, with its measure.
- **If it exceeds them:** the strongest alternative explanation and the most decisive confirmation (confirm3 is **not** opened in this tier).

### 6.4 Not done in this tier

No new architecture, RL, revision mechanism or further tier. No selection of seeds. No change to earlier preregistered verdicts. Nothing is downloaded.
