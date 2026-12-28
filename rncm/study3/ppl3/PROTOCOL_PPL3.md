# PPL-3 protocol: gradient-pathway isolation and compact-planning diagnostic

**Status:** preregistered 2026-12-28, before any PPL-3 training or evaluation output exists. The only outcomes already known are the PPL-2 results (`REPORT_PPL2.md`, `results/s3/ppl2/p2_analysis.json`), which PPL-3 reuses for the matched arms and leaves unchanged.

**Approval (user, 2026-12-28):**
- a conditional tier with a hard cap of **8 union GPU-hours** on a new ledger (`results/s3/ppl3/gpu_ledger.json`), covering profiling, training, evaluation and retries;
- Phase 2 and its two-seed comparisons take priority, then Phase 4;
- no architecture redesign, no new architecture, no expansion after seeing results;
- confirm3, confirm2 and the Study 1 pool stay sealed; previous verdicts are not changed;
- no downloads; other users' processes are not touched.

**Code:** `study3/ppl3/` (p3common, p3train, p3eval, p3_cost, p3_jobs, p3_sched, test_p3, p3_analyze). PPL-2's training and evaluation code runs unchanged in its default behavior.

## 1. Phase 1: corrections and audits of PPL-2 (no new training)

### 1.1 Generator-call accounting

**Claim under audit:** `REPORT_PPL2.md` §8 says G-FLAT uses 4 generator calls per sample and that the plan "doubles the generator calls". `s3sampler.py` suggests otherwise: G-FLAT's std sampler runs 4 passes in `draw_S` (S_COUNTS) and 4 in `draw_R` (R_COUNTS_HIER).

**Measurement:** `p3_cost.py` attaches forward hooks to every transformer that runs a sequence (`gen.tf`, the dedicated prior's `tf`, and the posterior encoder) and counts calls and sequence lengths. Samples are drawn through the same code path each evaluation used. Conditions:
- G-FLAT, G-HIER and G-LAT std;
- DP;
- the plan arms in random and slot order;
- ORACLE;
- PRIOR plans of m = 0, 1, 2, 4, 8, 20 slots in slot order, and m = 1, 2, 4, 8 in random order;
- G-FLAT at 4, 5, 6, 7, 8 calls (§5.3).

For each condition it also records FLOPs per sample (`FlopCounterMode`; matmul and attention) and generation latency per 256-sample batch (median of 3 interleaved repetitions on the shared GPU).

**Corrections:** the report, `METHODS_PPL2_DRAFT.md` and `RESULTS_CLAIMS.md` are corrected with the measured counts. Original sentences are kept, struck through, beside the correction. Every PPL-2 result and preregistered verdict is unchanged.

### 1.2 Ordering: separating four components

The analysis uses the PPL-2 outputs plus the Phase 4 conditions (§5). It reports four components separately:

1. **Contribution of the context alone:** quality with zero visible plan tokens (m = 0, `NONE`).
2. **Robustness to missing plan tokens:** quality with m random slots visible, relative to m = 0 and m = 20, per arm. In-distribution and out-of-distribution status is labeled per §5.2.
3. **Redundant information across slots:** from the realization CE gains with all codes hidden (`prefix/ce.json`, ORACLE plans):
   - single-slot share = gain(random m = 1) / gain(m = 20); with 20 equally informative independent slots it would be 0.05;
   - redundancy index = 1 − gain(20) / (20 · gain(random 1)).
4. **Genuinely ordered information:** first-m minus random-m at equal m (CE gain and decoded precision, ORACLE and PRIOR). For the B arms, first-m is in distribution and random-m is not, so the difference is an **upper bound** on ordered content. The non-B arms, where both are out of distribution, are the control.

**Corrections to `REPORT_PPL2.md`:**
- (a) The statement that the first slot carries most of the plan's effect is qualified with the PRIOR slot-1 vs random-1 comparison:
  - CAB s40: 0.431 vs 0.428;
  - CAB s41: 0.398 vs 0.375;
  - both paired CIs include 0.
- (b) The B-vs-non-B first-m comparison was called "in-distribution for both". That is wrong: the non-B realizers never saw truncated plans.

### 1.3 Context-specificity normalization

r_ctx = (PRIOR conditioning gap) / (VALID conditioning gap). Each gap is the nearest-neighbor Hamming distance of a plan to the other context's VALID plans minus that to the same context's, measured in slots (F2's definition).

**Reported per arm and seed:**
- the numerator and the denominator separately, with bootstrap CIs over the 256 contexts;
- the log decomposition against G-LAT-40 (the matched VQ arm): log(r_X / r_LAT40) = log(num_X / num_LAT40) − log(den_X / den_LAT40), and the share of the log ratio that comes from the numerator;
- direct context-swap measures with a common definition across arms (§3.2 `ctxdep`): CE with the correct vs the shuffled context, and KL(p(·|c, z_vis) ‖ p(·|c′, z_vis)) per hidden token, at m = 0, 1, 8.

At m = 0 the KL depends only on the contexts, not on the arm's plans, so it is the cleanest cross-family comparison.

## 2. Phase 2: gradient-pathway arms

### 2.1 Arms (both seeds 40 and 41; the matched arms already exist)

| condition | representation | prior-fitting gradient through visible plan tokens of prior rows | run |
|---|---|---|---|
| VQ-open | deterministic VQ (cosine EMA codebook, argmin) | enabled (STE into the encoder) | **existing G-LAT-40** (`runs/s3/ppl2/gen_LAT40_s*`) |
| VQ-blocked | same | **blocked** (prior rows' visible inputs `from_c(sg(zq))`) | **new LAT40SG_s40 / s41** |
| CAT-blocked | stochastic categorical (q = 0.99 softmax(κ cos) + 0.01/V, ST sample) | blocked (prior rows' visible inputs `from_c(cb[k])`) | **existing C0** (`runs/s3/ppl2/gen_C0_s*`) |
| CAT-open | same | **enabled** (prior rows' visible inputs `from_c(cb[k] + (a − sg a))`, a = ỹ @ cb: the posterior rows' straight-through gradient) | **new C0ST_s40 / s41** |

**Within each matched pair, everything else is identical:**
- `train_p2.py` recipe: 240k videos, batch 32, AdamW 4e-4 (0.9, 0.95), weight decay 0.01, 2% warm-up + cosine, clip 1, fp16 autocast with GradScaler;
- data stream `Source(1000 · seed)`, torch seed = seed (so identical initialization), 10% visible-code corruption;
- 40% prior rows, masks, continuous warm-up of 1,500 steps, codebook rules, commitment 0.25.

**Explicitly fixed:**
- no nested dropout, no rate objective (β = 0);
- the categorical targets stay sg(q);
- the generator, prior head and `from_c` receive the prior CE's gradient in every arm.

**What changes:** only the gradient through prior rows' visible plan inputs. Their forward values are identical (tested, §2.3).

**Implementation:**
- `latent_gen.step_loss(prior_grad=…)` and `catgen.step_loss_cat(prior_grad=…)`, whose defaults reproduce every existing run;
- `train_p2.py --prior_path {default, open, blocked}`;
- `study3/ppl3/p3train.py` (PPL-3 ledger; checkpoints `runs/s3/ppl3/gen_<name>/gen.pt`).

### 2.2 Audit: other VQ vs categorical differences, which these arms do NOT isolate

1. **Code selection:** argmin, deterministic (VQ) vs a sample from q, stochastic (CAT). argmax q equals the VQ code.
2. **Straight-through estimator:**
   - VQ passes the code vector's gradient to the continuous 32-d feature as the identity (z + sg(zq − z));
   - CAT passes it through the one-hot sample to q (ỹ = y + q − sg q), and so through the softmax over 1,024 codes of κ · cos(f, cb) to the feature and to κ.
3. **Codebook update timing:**
   - VQ updates the EMA codebook inside the forward pass, before reading `cb[idx]`, so a step uses the post-update code vectors, and the commitment target is post-update;
   - CAT snapshots the codebook before the forward pass and applies the EMA update after the loss, so a step uses pre-update vectors.
   - The EMA statistics are fed by argmin codes (VQ) vs sampled codes (CAT).
4. **Learned temperature κ:** CAT only (init 10).
5. **Prior target:**
   - hard id (VQ): CE against `idx`;
   - soft distribution (CAT): −Σ sg(q) log p;
   - CAT also has the 1% uniform mixture in q.
6. **Evaluation posterior plan:** argmin in fp32 (VQ) vs a keyed sample (CAT).
7. **Identical in both:** the encoder architecture and initialization (T7), warm-up, dead-code restart rule, commitment, masks, prior share and the generator.

The two new arms isolate the pathway within each family. The remaining representation difference (items 1–6, bundled) is estimated only as the representation main effect of the 2 × 2 (§4.2). It is not decomposed in this tier.

### 2.3 Pre-training tests (`test_p3.py`; all must pass; `TESTS_PASSED` gates every GPU job)

| test | what it checks |
|---|---|
| T1 | bitwise-identical loss, loss terms and statistics with the pathway open vs blocked, from identical weights, inputs, codebook state and RNG (both families; quantized/sampled and warm-up phases) |
| T2 | prior term alone: encoder gradient only in the open settings, `log_kappa` included for CAT; prior head and `from_c` trained in both; generator gradients of that term equal across settings |
| T3 | realization and commitment terms: every parameter's gradient equal across settings (≤ max(1e-6, 2 × the same-setting replay difference), relative) |
| T4 | production wrapper (fp16 autocast, GradScaler, clip, AdamW; `gradflow.check`): every parameter is trained by the new arms' step (warm-up exclusions as `test_p2`); one production step from identical states updates the encoder differently between the settings |
| T5 | sampler and evaluation modules unchanged since 7813dd8; only the two loss functions and `train_p2` changed; the eval spec of each new arm equals its matched arm's except the checkpoint |
| T6 | no target path: with every prior-row slot hidden, the prior term gives no encoder gradient even when open; visible inputs carry only the code (T1) |
| T7 | audit: C0 and G-LAT-40 start from identical shared weights at a seed |

### 2.4 Evaluation of the new arms (identical code, sizes, contexts and keys to PPL-2's primary set)

`p3eval.py gen --parts std,p3,swap,cond,ctxuse,ctxdep,prefixce,latency`, then eval3 scoring and `p3eval score`:
- dev2 val PRIOR 2,048 × 1, plus COV 256 × 16;
- dev3t p3 (nested and coupled; κ_T);
- ORACLE and SHUF;
- the F2 conditional-diagnostic sets (VALID, OTHER, RECOMB);
- context use;
- realization CE gains (`prefixce`);
- latency.

`ctxdep` also runs for the matched arms and every PPL-2 prior arm (G-LAT, DP, G-LAT-40, C0, CA, CB, CAB). It uses only prior forward passes.

## 3. Phase 2 outcomes

### 3.1 Primary outcomes (per seed; dev2; PRIOR samples at T 1.0, random order)

1. **Precision** (2,048 val contexts).
2. **COV / ceiling** (256 COV contexts).
3. **Identity failure** (val).
4. **Direct context dependence (`ctxdep`):** mean over hidden slots of KL(p(·|c, z_vis) ‖ p(·|c′, z_vis)), with c′ the next context's latents, on the arm's VALID posterior plans (256 contexts × 16 futures), random order (ctxuse keys), at **m = 0, 1, 8** visible plan tokens. Per-context means; bootstrap over the 256 contexts.

### 3.2 Secondary outcomes (descriptive, with CIs where defined)

- κ_T (coordination; S3-A definition, cv tracker, all contexts);
- ORACLE precision and decoded VALID precision;
- reference gap closure and within-model gap (ORACLE − PRIOR);
- posterior gain;
- plan entropy and diversity:
  - pooled prior and VALID entropy;
  - within-context diversity;
  - posterior entropy H(q) and maxp;
  - live codes;
- conditional token dependencies:
  - F2's dependency gain D;
  - prior CE on VALID tokens at m = 0, 1, 2, 4, 8, 16 (reliance on earlier plan tokens = CE(m 0) − CE(m 1));
  - plan agreement under a context swap vs a key swap;
- r_ctx with its numerator and denominator;
- realization CE gains by prefix;
- training curves: realization loss, prior loss, posterior gain and forward-pattern CE every 500 steps, live codes, κ;
- PPL-2's information-discard flag and collapse rule (§4.1 of `PROTOCOL_PPL2.md`), applied unchanged.

## 4. Phase 2 statistics and decision rules

### 4.1 Contrasts

Sign: blocked minus open. A positive value means blocking is better for precision, COV and context dependence, and worse for identity failure. Paired bootstrap over contexts: the same contexts and keys in every arm, 10,000 resamples, 95% percentile CIs.

- **Δ_VQ** = LAT40SG − G-LAT-40.
- **Δ_CAT** = C0 − C0ST.
- **I** = Δ_CAT − Δ_VQ (representation × pathway interaction).
- **Descriptive:** representation effect at each pathway setting, R_open = C0ST − G-LAT-40 and R_blocked = C0 − LAT40SG. There are two decompositions of the PPL-2 posterior-type gap G = C0 − G-LAT-40:
  - G = Δ_VQ + R_blocked;
  - G = Δ_CAT + R_open.
  - Each is reported with the share Δ / G.

### 4.2 Multiple comparisons

**Family:** per seed, Holm over the 6 primary measures (precision, COV / ceiling, identity failure, KL at m = 0, 1, 8) × 3 contrasts (Δ_VQ, Δ_CAT, I) = 18 two-sided tests at α = 0.05, each tested against 0.

**Margins (prespecified):**
- 0.05 absolute for precision, COV / ceiling and identity failure;
- 0.20 nats per hidden token for KL.

KL values are on each family's own code distribution. Within-family contrasts are comparable; I on KL mixes scales and is reported but not interpreted as a magnitude.

**Status of a contrast on a measure:**
- **S+ / S− (substantial):** Holm-rejected at both seeds, with the point estimate beyond the margin in the same direction at both seeds.
- **L (little effect):** the 95% CI lies inside (−margin, +margin) at both seeds.
- **U (unresolved):** otherwise.

### 4.3 Phase 3 branch: precision is the deciding measure; the rest is reported

| branch | rule | consequence |
|---|---|---|
| **1. pathway harms prediction in both families** | Δ_VQ = S+ and Δ_CAT = S+ | Shortcut investigation, prespecified, on existing outputs only. Within each family, open vs blocked: (i) reliance on earlier plan tokens, CE(m 0) − CE(m 1); (ii) KL at m = 8; (iii) dependency gain D; (iv) plan agreement under a context swap. **Shortcut supported** if, in both families at both seeds, the open arm has a larger m 0 → m 1 CE drop and a smaller m = 8 KL than its blocked partner. |
| **2. pathway has little effect** | Δ_VQ = L and Δ_CAT = L | The categorical gain is not attributed to the pathway, and **not attributed solely to stochasticity** either. The report designs (does not run) the smallest experiment separating stochastic sampling, soft prior targets and the straight-through estimator. |
| **3. family-dependent** | I = S (either sign), or one family S and the other L | Report the interaction; no universal gradient-path claim. |
| **4. mixed** | anything else | Report each family's estimate, share of G and CIs; no branch claim. |

The branch is computed mechanically by `p3_analyze.py`, committed before the Phase 2 outputs exist.

## 5. Phase 4: compact-planning diagnostic (frozen C0, CB, CAB; both seeds)

### 5.1 Conditions

dev2 val contexts 0..1023, with the keys of PPL-2's `prefix` item (realization `SEED_VAL + 500`, row ids 0..1023).

| condition | plan tokens visible to the realizer | source |
|---|---|---|
| NONE (m = 0) | none (all 20 slots hidden) | **new** (`compact`), with COV |
| PRIOR slot m (1, 2, 4, 8) | the prior's first m slots, drawn in slot order | PPL-2 `prefix` (val); **new** with COV (`compact` PRIORCOV) |
| PRIOR random m (1, 2, 4, 8) | m slots drawn in the prior's random order | PPL-2 `prefix` |
| PRIOR m = 20 | full plan (random order / slot order) | PPL-2 `std` / `slot` (rows 0..1023, same keys) |
| ORACLE first m / random m (1, 2, 4, 8) | the posterior plan of the true future, m slots | PPL-2 `prefix` |
| ORACLE m = 20 | full posterior plan | PPL-2 `swap` ORACLE (rows 0..1023) |
| SHUF first m / random m (1, 2, 4, 8) | context i + 1's posterior plan, m slots | **new** (`compact`) |
| SHUF m = 20 | context i + 1's full posterior plan | PPL-2 `swap` SHUF |
| G-FLAT n calls (4, 5, 6, 7, 8) | no plan; all 340 positions in n passes, cosine schedule, R-keyed order | **new** (`flatcalls`), val + COV, G-FLAT s40 / s41 |
| 1-slot coordination | PRIOR slot m = 1, nested and coupled p3 items (dev3t) | **new** (`p3short`), CB and CAB (in distribution) and C0; lowest priority |

### 5.2 Distribution labels (training masks)

- B arms' realizers saw full plans and first-m truncations with m ≥ 1. Non-B realizers saw only full plans.

| | first-m, 1 ≤ m < 20 | random-m, m < 20 | m = 0 | m = 20 | SHUF (any m) |
|---|---|---|---|---|---|
| **CB, CAB** | in distribution | **OOD** | **OOD** | in distribution | mismatched plan (OOD by construction) |
| **C0** | **OOD** | **OOD** | **OOD** | in distribution | mismatched plan (OOD by construction) |

- PRIOR random-m: the plan sampler's random order is in distribution for every prior; the realizer's visibility pattern is OOD as in the table.

### 5.3 Measures

**Quality:**
- precision, identity failure (val 1,024; paired bootstrap over contexts);
- COV / ceiling and spread (where COV exists: NONE, PRIOR slot m, m = 20, G-FLAT n);
- within-context plan diversity (PRIOR COV plans).

**Retained fraction:** f(m) = (Q(m) − Q(0)) / (Q(20) − Q(0)), for Q = precision, by condition family. It is reported only where the denominator is meaningful: Q(20) − Q(0) ≥ 0.05 with its 95% CI excluding 0. Otherwise it is marked "denominator not meaningful".

**Plan control:**
- (i) same vs shuffled plan at equal m: Q(ORACLE m) − Q(SHUF m);
- (ii) realization CE gains (existing `ce.json`);
- (iii) future-fidelity error FE: mean over frames 5–14 of the per-frame minimum, over the two object assignments, of the mean Euclidean distance (pixels) between detected and true object positions:
  - plan pull = FE(NONE) − FE(ORACLE m);
  - mismatch push = FE(SHUF m) − FE(NONE);
- (iv) κ_T of the 1-slot plan (`p3short`) vs the full plan (PPL-2) and vs G-FLAT / G-HIER.

**"The realizer mainly relies on the context"** if, at both seeds, Q(NONE) ≥ Q(PRIOR m = 20) − 0.05, and the plan pull of the full ORACLE plan is small relative to the context (reported: Q(NONE) vs Q(ORACLE 20)).

**Matched generator-call budgets** (calls from `cost.json`):
- PRIOR slot m uses 4 + (plan passes of m) calls: m = 0 → 4, m = 1 → 5, m = 2 and m = 4 → 6, m = 8 → 7, m = 20 → 8;
- each is compared with G-FLAT at the same count, with paired differences (same contexts and keys);
- FLOPs and measured latency are reported alongside (plan-arm calls run 680 tokens, G-FLAT's 660).

**Efficiency rule:** an efficiency or control advantage is claimed only if a shortened plan setting is non-inferior to G-FLAT at matched calls on precision and COV (95% CI lower bound of the difference > −0.05) at both seeds. Fewer plan tokens alone is not an efficiency claim.

## 6. Budget and order (8.0 union GPU-hours; `p3_sched.py` stops launching at a live 7.7 h)

1. Tests.
2. Profile (one categorical-open arm, 60 steps).
3. The four Phase 2 trainings, concurrent.
4. Phase 2 evaluations, then the matched / PPL-2 arms' `ctxdep`, then `cost`.
5. Phase 4, in order: `compact` (CB, CAB, C0) and `flatcalls`, then `p3short` last.

Items that do not fit are reported as not run. The job list is fixed by this protocol; nothing is added after outcomes.
