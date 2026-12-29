# Methods and experimental setup: PPL-2 (draft, written during training; no PPL-2 outcome seen)

Draft text for the paper's PPL-2 section. The reference specification is `study3/ppl2/PROTOCOL_PPL2.md` (committed 9aaf0a8 before any outcome). Numbers below are settings, not results.

## 1. Question

Study 3 and its follow-ups found that a learned plan latent (G-LAT) carries useful information about the future: realizing from the posterior plan (ORACLE) gives precision 0.53 vs 0.17–0.19 from the learned prior's plan (PRIOR). The prior barely uses the context (F2: r_ctx ≈ 0.01). PPL-2 asks two questions:

1. Is the gap a property of **prior fitting**, which a dedicated prior trained on the fixed representation would close (Stage I)?
2. Or must the **representation** be learned to be predictable (factor A), or to be organized coarse-to-fine (factor B, nested dropout) (Stage II)?

## 2. Models

All generators share the Study 3 backbone: the AOGen transformer (D 320, 8 layers, 8 heads), 320 context tokens from frames 0–4, and 340 code tokens (4/16/64/256 levels, vocabulary 1,024). Each also has 20 plan slots between context and codes. Realization uses the same four-pass masked sampler (C1) everywhere.

**G-LAT (reference, frozen).** Deterministic VQ posterior: a cosine EMA codebook over 1,024 codes and a 1,500-step continuous warm-up. A joint any-order prior is trained by masked plan CE on 25% of rows ("prior rows").

**Dedicated prior (DP, Stage I).** A separate transformer of the same size over context and the 20 plan slots. It is trained on the frozen G-LAT posterior codes of the same seed (VQ argmin, fp32), with cosine-masked plan CE on every row. Sampling uses G-LAT's four-pass plan sampler with DP's logits; realization uses the frozen G-LAT. DP therefore changes only the prior, not the representation or the realizer.

**Categorical plan arms (C0, CA, CB, CAB, Stage II).** G-LAT's posterior encoder and warm-up, made stochastic after the warm-up:

q_j = 0.99 · softmax(κ · cos(f_j, codebook)) + 0.01 / 1024, with κ learned.

Codes are sampled with a straight-through estimator into the realizer. All four arms share three things, each with coefficient 1:
- the realization CE;
- a commitment term (0.25);
- **the same prior-fitting loss**: soft-target CE of the posterior under the joint prior, on 40% prior rows.

In prior rows, visible posterior tokens enter as hard embeddings, so the prior-fitting loss cannot reach the encoder.

**Factor A** is a single encoder-side term with prior gradients stopped:

β · (20/340) · mean_j max(1 nat, KL(q_j ‖ sg p_j)).

β = 0 in C0 and CB. In CA and CAB, β = β* from the pilot (§4).

**Factor B** truncates half of the posterior rows after a geometric prefix length m = min(Geom(0.114), 20) (E[m] ≈ 8).

Within a seed, the four cells differ only in β and the truncation flag. Data, initial weights, compute and evaluation are identical.

**G-LAT-40.** Unchanged G-LAT with a 40% prior-row share, isolating the recipe change. In G-LAT, unlike the categorical arms, the prior CE reaches the encoder through the VQ straight-through path; tests documented this. C0 − G-LAT-40 therefore contrasts "posterior type" as a bundle of three changes, not one mechanism.

**Baselines.** G-FLAT, with no plan (seed 40 existing, seed 41 trained in PPL-2 with the identical recipe), and G-HIER, with the designed plan (both seeds existing).

## 3. Training

Every arm uses the Study 3 recipe: 240k videos (7,500 steps × 32), AdamW 4e-4, 2% warm-up then cosine, fp16, and seeds 40 and 41. Before any training, every new architecture passed checks under the exact production wrapper:
- every parameter receives a finite gradient and an update;
- each loss term's gradient reaches only its intended parameters, tested one term at a time;
- samplers reproduce bit for bit;
- no future-frame leakage for any inference condition. Two inputs that differ only in frames 5–14 give identical plans and codes.

Two implementation smokes preceded the protocol. The first posterior design collapsed (one code per slot, posterior gain 0) and was replaced. That smoke is retained and reported.

## 4. β selection (pilot)

Four C0-type runs (β ∈ {0, 0.1, 0.3, 1}) were trained at a separate pilot seed (39) for the first 120k videos. They were evaluated on a fresh pilot pool of 1,024 contexts, disjoint from all evaluation pools.

A β > 0 passes the collapse checks only if, relative to β = 0:
- its posterior gain is at least half and ≥ 0.05 nats/token;
- its ORACLE CE is within 0.05;
- it keeps at least half the live codes.

β* is the passing value with the highest pilot PRIOR precision, with ties within 0.02 broken by posterior gain. This rule was committed before the pilots ran, and β* is written to file before CA and CAB launch.

## 5. Evaluation

All arms are evaluated on the same contexts and random keys:
- dev2: 2,048 validation contexts × 1 sample, plus 256 coverage contexts × 16;
- dev3t: 256 trajectory contexts for coordination.

Sealed pools stay closed.

**Quality measures.**
- precision (1 − illegal rate);
- coverage over the simulator's ceiling, and spread ratio;
- identity failure, detection error, position error;
- coordination κ_T (Study 3 amendment definition).

**Plan conditions.**
- PRIOR: the model's own plan sampler;
- ORACLE: the posterior plan of the true future;
- SHUF: another context's posterior plan;
- VALID: posterior plans of 16 other valid futures of the same context;
- RECOMB: slot-wise recombinations of VALID plans;
- OTHER: VALID plans of another context.

**Gap reporting.** For each plan arm we report:
- absolute PRIOR, ORACLE and VALID values;
- *reference gap closure*, (PRIOR_X − PRIOR_G-LAT) / (ORACLE_G-LAT − PRIOR_G-LAT), the only quantity used for gap claims;
- the within-model gap, ORACLE_X − PRIOR_X.

An arm is flagged as having *discarded information* if any of the following holds:
- its ORACLE falls 0.05 below G-LAT's;
- its VALID coverage falls 0.05 below G-LAT's;
- its posterior gain is less than half of G-LAT's.

**Context use.** On VALID plans with keys and the visible set held fixed, we compare the prior's token CE, KL and TV under the correct vs a shuffled context. The visible prefix sizes are m ∈ {0, 1, 2, 4, 8, 16}, in random and slot order. We also report:
- plan agreement under a context swap vs a key swap;
- the context-only rate;
- the F2 conditional statistics (r_ctx, hit-rate ratio, dependency gain).

**Ordering (factor B).** With identical weights, we compare slot-order and random-order plan sampling. We also measure:
- ORACLE prefixes of the first m vs a random m slots;
- PRIOR prefixes;
- realization-CE gains vs m;
- per-slot variability across valid futures.

Because B arms are trained on prefixes only, their first-m minus random-m is an upper bound on a learned order. ~~The in-distribution comparison is the B arms' first-m against the non-B arms' first-m.~~ **[Erratum, PPL-3 E2]** The B arms' first-m against the non-B arms' first-m is *not* in distribution for both: the non-B realizers were never trained on truncated plans, so that contrast mixes the learned allocation with training-distribution match. Generator calls: every plan arm and G-FLAT use 8 generator calls per sample (G-FLAT 4 + 4 at 660 tokens, plan arms 4 + 4 at 680; +3.8% FLOPs; `results/s3/ppl3/cost.json`).

**Cost.** We report training compute units, union GPU-hours, and measured plan/realization/decode latency.

## 6. Statistics

Every contrast is paired over contexts, with 10,000 bootstrap resamples that share one index matrix per seed across arms.

**Primary family per seed** (Holm, α = 0.05, one-sided):
- P1, the A main effect on PRIOR precision;
- P2, the B main effect on PRIOR precision;
- P3–P6, non-inferiority of CAB to G-FLAT and G-HIER, each on precision and on coverage/ceiling, with margin 0.05.

A finding requires both seeds. For P1 and P2 the point estimate must also be ≥ 0.05. Secondary contrasts are descriptive 95% CIs: the interaction, recipe, posterior type, DP vs G-LAT, κ_T and the mechanism measures. No seed is selected or pooled for a claim.

## 7. Budget

PPL-2 has its own GPU ledger with a hard cap of 15 union GPU-hours. The cap covers profiling, failed runs, pilots, training, evaluation and retries. A scheduler refuses any launch whose projected total exceeds the cap minus 0.15 h. Evaluation sizes are fixed; any item that does not fit is reported as *not run*.
