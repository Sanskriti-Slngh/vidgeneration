# Study 3 follow-up F1: can a learned latent benefit from hierarchical visual realization?

**Status: exploratory, prospective.** Written and committed on 2026-12-27 before any F1 generation outcome existed.
Nothing here is a preregistered confirmatory test. No Study 3 verdict, gate or amendment is changed.
The jobs launch only after this commit (`runs/s3/followup/F1_PROTOCOL_COMMITTED`).

**Data in hand when this was written:**
- all Study 3 S3-2 primary results;
- the G-NOISE gradient check (`results/s3/followup/gnoise_grad_check.json`);
- the shared-token validation losses (`results/s3/followup/s_arm_val.json`; teacher-forced CE only).

No sample of any F1 condition other than C1 (the existing G-LAT evaluation) had been generated.

## 1. Question and confound

G-HIER draws its coordinating variable S = G0 ∪ G1 (20 visual tokens) and then realizes G2 and G3 coarse to fine.
G-LAT draws 20 learned latent tokens and then realizes all 340 visual tokens in a random order with the cosine
commitment counts (26, 74, 110, 130). So G-HIER vs G-LAT changes two things at once:
- the representation that coordinates the future;
- the way the video is realized.

F1 holds G-LAT's latent fixed and changes only the realization, in a 2 × 2 design:

| | cosine counts (26, 74, 110, 130) | group-aligned counts (4, 16, 64, 256) |
|---|---|---|
| **random order** (existing R-keyed permutation) | **C1**: the existing G-LAT sampler | **C3**: controls for the commitment counts |
| **coarse-to-fine order** (G0 → G1 → G2 → G3; the same permutation within each group) | **C2**: passes may cross group boundaries | **C4**: one visual level per pass |

Within-group ordering:
- In the coarse-to-fine conditions, positions within a group are committed in their order in the R-keyed random permutation. So C1 / C2 and C3 / C4 share their within-group randomness.
- C2's per-pass group commits are G0 + G1 + 6 of G2 | 58 of G2 + 16 of G3 | 110 of G3 | 130 of G3.

## 2. Held fixed (verified by `study3/followup/tests/test_lat_order.py`, all pass)

- frozen checkpoints `runs/s3/gen_GLAT_s40|s41/gen.pt`; tokenizer A_ovr; decoder;
- contexts: dev2 std (2,048 validation contexts × 1; 256 coverage contexts × 16) and dev3t contexts 0–63 (§3);
- the sampled latent S: the same `s3sampler.draw_S` call (same keys and seed, 4 passes). The tests verify it is identical in all four conditions; on the GPU, the S of every dev2 row is logged and compared with C1's;
- 4 realization passes; 8 generator calls in total (counted on CPU and again on the GPU);
- temperature 1;
- the keyed Gumbel draws (tag 902, pass index): the same per-pass noise field in every condition. A position committed in a different pass gets that pass's draw, so coupling is exact for S and for the order, and partial for the token noise;
- batch 256, fp16 autocast, `eval3`'s std stage, Phase 3 items and score stage, unchanged.

**Reproduction before any change:**
- C1 equals `s3sampler.sample(lat)` bit for bit (CPU test).
- On the GPU, the `repro` job regenerates dev2 validation contexts 0–255 and dev3t nested contexts 0–1. It compares them with the stored G-LAT outputs (codes and detections) and records the match rate.
- C1's outcomes are the existing G-LAT evaluation, not a rerun.

## 3. Training-mask support audit (before outcomes)

G-LAT's realization loss is computed only on posterior rows (75% of examples, S visible). Its masks are:
- all 340 hidden: 50%;
- forward pattern (coarse groups visible, current group partly hidden, finer groups hidden): 25%;
- random any-order subset: 17.5%;
- single group: 7.5%.

Within a group, hidden positions are uniform given the counts in both training and sampling, so a state is
characterized by its per-group hidden-count vector. The table gives the expected number of the 180k realization-loss
training examples (240k videos × 0.75) that saw each sampler state before passes 2, 3 and 4 (pass 1 is the all-hidden
state in every condition: about 96.7k examples). Two measures:
- **exact:** the exact count vector;
- **similar:** the same mask family, with the hidden fraction within ±0.05.

The full values are in `lat_order.support_report()` and are written into the analysis JSON.

| condition | pass 2 state: exact / similar | pass 3 | pass 4 | family |
|---|---|---|---|---|
| C1 random + cosine | 3.7 / 5,571 | 0.35 / 2,841 | 0.21 / 2,169 | any-order |
| C2 c2f + cosine | 255 / 1,856 | 103 / 2,174 | 42 / 812 | forward |
| C3 random + group | 84 / 7,085 | 6.0 / 6,493 | 0.44 / 2,963 | any-order |
| C4 c2f + group | 2,546 / 2,546 | 1,268 / 2,546 | 823 / 2,292 | forward (k = whole group) |

**Reading:**
- Every state of every condition has non-zero training probability.
- No condition is clearly "more in distribution". Random-order states are individually rare but belong to a family seen about 2,000–7,000 times near each hidden fraction. Coarse-to-fine states were seen about 800–2,500 times.
- So C2 and C4 are not favoured by mask frequency, and C1 is not off-support.

**Remaining shifts, common to all conditions:**
- Training corrupts 10% of visible codes; sampling does not.
- Training's visible codes are true codes; sampling uses generated ones.

**G-HIER differs in three ways** (so it is a reference only):
- it was trained with forward masks for 50% of all examples;
- it realizes each group in 2 passes;
- its coordinating variable is the visual G0 ∪ G1.

## 4. Measures (existing definitions; known limitations)

**Priority order** (from the request), with each measure's known limitation:

| # | measure | source | known limitation |
|---|---|---|---|
| 1 | precision = 1 − ILL | dev2, 2,048 contexts | legality from locator detections at a 4.361 px windowed-minimax tolerance: blurred or merged digits can be mis-detected |
| 2 | COV / ceiling | 256 contexts × 16 | the ceiling depends on the tokenizer |
| 3 | DET px | determined frames only | — |
| 4 | IDN failure rate | determinable contexts only | the glyph-fit identity test |
| 5 | unmeasured (> 6 px) rate | dev3t | — |
| 6 | diversity: COV spread ratio (model / simulator); D_T (dev3t) | — | — |
| 7 | coordination κ_T (all samples primary; measured-only also reported) | dev3t | — |

**Scope of the dev3t trajectory items (5–7):**
- They use contexts 0–63 only. Profiling: G-LAT's 256-context Phase 3 items took about 0.55 h on the shared GPU, so 64 contexts ≈ 0.14 h per condition and seed.
- The separated subset (about 29% ≈ 19 contexts) is too small at n = 64 and is not interpreted.
- C1's 64-context items are sliced from the existing evaluation (the same keys and batches).

## 5. Analysis and the Phase 3 branch rule

**Analysis (`lat_factorial_analyze.py`), per seed (40 and 41) separately:**
- **Contrasts:** C2 − C1, C3 − C1, C4 − C1, the order main effect ((C2 − C1) + (C4 − C3)) / 2, the schedule main effect ((C3 − C1) + (C4 − C2)) / 2, and the interaction (C4 − C3) − (C2 − C1).
- **Intervals:** 95% percentile intervals from 10,000 paired bootstrap resamples over contexts.
- **Same-latent check:** discordant legal / illegal pairs under the same latent draw.
- **Reference:** G-HIER s40 / s41 on the same contexts and keys, labelled reference (not controlled).
- No Holm correction (exploratory), no pooling over seeds, and no post-hoc winner. Conditions are not re-ranked after the results are seen.

**Branch rule (fixed now):**
- **Branch A** if, for X ∈ {C4 − C1, C2 − C1} and metric m ∈ {precision, COV / ceiling}, both of the following hold at both seeds:
  - X on m is ≥ +0.05 with its 95% lower bound > 0;
  - X on the other metric is > −0.05.
- **Branch B** otherwise (negative or inconclusive).
- The first decision is recorded in `runs/s3/followup/f1/BRANCH_A|B` and never rewritten.

**Branch A work (CPU, from saved samples):** report where the improvement occurs:
- position error and pre-contact error;
- the frequency of physical failures;
- same-latent discordance;
- diversity (spread, D_T);
- the gap to G-HIER (the C4 − C1 share of G-HIER − C1);
- order vs schedule vs interaction.

## 6. Phase 3 branch B diagnostic (training-free; only if branch B)

Per seed, on dev2 (2,048 × 1 and 256 × 16), the realization is held at C1 with the same R keys, and only the latent changes:
- **PRIOR:** the normally sampled latent (= C1);
- **ORACLE:** the posterior latent of the true future (`gen.post(ctx, true codes)`). It sees the future and may encode fine detail. This is a diagnostic of where information is lost, not a fair generation comparison;
- **SHUF:** the posterior latent of another context (i takes i + 1).

**Measures:**
- precision, DET, IDN, COV / ceiling and spread. With a fixed latent, the coverage set's diversity comes from R alone, so its labels change;
- diagnostics: PSNR against the true future, the all-frame position error against the true future (unordered digits, raw detections), and sharpness.

**Interpretation rule (fixed now):**

| condition | reading |
|---|---|
| ORACLE − PRIOR precision ≥ 0.05 with LB > 0 at both seeds, **and** ORACLE precision ≥ G-HIER − 0.05 at both seeds | the limitation is latent prediction / prior–posterior mismatch |
| the gain holds but ORACLE stays below G-HIER − 0.05 | both prior mismatch and representation / realization limits |
| no gain | the limitation is the representation and realization architecture |

SHUF tests whether any ORACLE gain needs the latent of this context.

## 7. Budget and order (Branch C rule)

**Launch rules:**
- The jobs launch only through the Study 3 scheduler, after every approved S3-2 job.
- Each launch is subject to its guards: at most 3 GPU jobs, the free-memory check, and the projected union ≤ 12.0 − 0.15 h with running jobs extended to 1.1 × their wall limits. The hard stop at 12.0 h applies.

**Priority and sizes:**

| order | job | wall limit |
|---|---|---|
| 1 | reproduction (2 × ≈ 5 min) | 0.25 h |
| 2 | Phase 2 std, C2–C4 × 2 seeds (6 × ≈ 4–6 min) | 0.4 h |
| 3 | Phase 3 B diagnostic, branch B only (2 × ≈ 8 min) | 0.4 h |
| 4 | Phase 2 dev3t trajectory items, C2–C4 × 2 seeds (6 × ≈ 8 min) | 0.4 h |

**Branch C:**
- Sample sizes are fixed above from profiling, not from outcomes.
- A job the projected budget does not admit is not run and is reported as not run. Sizes are not reduced after any outcome.
- If even step 2 cannot run, the deliverable is the implementation and tests plus the remaining compute required.

**Estimated total:** about 0.5–0.7 union GPU-hours. The ledger was at 9.13 h when this was written, and the approved exploratory S3-2 arms are expected to end at about 10.4–10.9 h.

**Constraints:** nothing is trained; confirm2, confirm3 and the Study 1 final pool stay sealed; no prior result is modified. All outputs go to `runs/s3/followup/` and `results/s3/followup/`.

## Addendum A1 (2026-12-27 03:55; written after the reproduction job, before any Phase 2 or Phase 3 outcome)

**Reproduction result (`runs/s3/followup/f1/GLAT_s4x_repro/repro.json`):**
- dev2 validation contexts 0–255: C1 equals `s3sampler.sample` and equals the stored codes on 100% of rows and tokens, at both seeds.
- 8 generator calls per batch in all four conditions. Latency medians are 4.21–4.31 s per batch of 256 for every condition (shared GPU).
- dev3t nested contexts 0–1: only 79% (s40) / 74% (s41) of detection rows equal the stored ones.

**Diagnosis:** the check encoded 2 context videos, whereas the existing evaluation encoded the 256 dev3t contexts in one call. A different batch shape can flip near-tied fp16 tokenizer codes, so the check's contexts were not exactly the stored ones. The dev2 contexts are encoded identically (the same 2,048 videos in the same 256-video chunks), which is why that check is exact.

**Consequences:**
- Phase 2 dev2 metrics (the branch rule) are unaffected.
- The Phase 3 trajectory stage (`p3`) as first written would encode only 64 contexts, so C2–C4 could see slightly different contexts from the stored C1.
- **Change:** `stage_p3` now encodes the same 256 contexts in one call and slices to 64. It also records, in the same job, C1 on contexts 0–1 against the stored nested detections (`p3_context_check.json`).
- If that check is not exact, the trajectory contrasts against C1 are reported as rerun-affected, and C2–C4 are compared among themselves (the order / schedule contrasts that do not involve C1 are unaffected). No size, metric, threshold or rule changes.
