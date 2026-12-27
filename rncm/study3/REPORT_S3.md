# Study 3 final report (12 GPU-hour tier) and follow-up F1

Date: 2026-12-27. Status: Study 3 complete within the approved tier.

**Sources:**
- results: `results/s3/analysis.json` (original preregistered families), `results/s3/s3a_analysis.json` (amendment S3-A, revision 2), `results/s3/followup/` (Phase 1 diagnostics and F1);
- protocols: `PREREG.md`, `AMENDMENT_S3A.md`, `followup/PROTOCOL_F1.md`.

No preregistered verdict, gate or amendment was changed. The sealed pools (confirm2, confirm3, the Study 1 final pool) were never opened.

> **Update 2026-12-27 (evening):** the training-free follow-up F2 (`f2/REPORT_F2.md`) and the interpretation audit (§11) supersede parts of the reading below.
> - Sequential plan sampling does not help.
> - G-LAT's prior barely conditions on the observed frames, while valid posterior plans of alternative futures work.
> - The 0.53 plateau is an observed level, not parallel realization.
>
> The next-architecture proposal is now revision 2 (`ARCHITECTURE_NEXT.md`; revision 1 kept as `ARCHITECTURE_NEXT_r1.md`).

## Morning summary (seven questions)

**1. What have we actually established?**
- **Coordination works with either plan variable.**
  - Coarse visual codes coordinate the future (G-HIER; H3-T1 supported at both seeds).
  - A learned, never-decoded latent also coordinates: κ_T 0.26 / 0.33, equal to G-HIER's at seed 41. H3-T3 is inconclusive.
- **Coordination is not quality.** G-LAT selects a lawful future far less often than G-HIER (precision 0.17–0.19 vs 0.53) and realizes it worse (3.4 vs 2.0 px).
- **G-LAT's deficit is latent prediction, not realization order** (follow-up F1, both seeds):
  - Coarse-to-fine order and group-aligned commitment change precision and coverage by at most 0.026, well below the 0.05 margin.
  - The posterior latent of the true future (ORACLE) raises precision to 0.53 / 0.53 (= G-HIER) and lowers DET to 2.2 px.
  - Another context's latent (SHUF) is as bad as the prior (0.15).
  - Prior draws are farther from the sampled posterior plans than posterior plans are from each other (§7). This shows that the context-pooled joint distributions differ; it does not show which combinations the posterior can produce (audit, §11).
- **The same quality is reached without a learned plan or a coarse-first generation order.** G-NAIVE (G-LAT's realization recipe, no usable latent) reaches precision 0.55. G-FLAT (the same hierarchical A_ovr tokenizer, any-order generation, no coarse-first order) reaches 0.52 with COV / ceiling 0.74. G-FLAT tests the generation order while keeping the multiscale representation; it says nothing about whether a hierarchical *representation* is needed. Both are seed 40, exploratory, dev2 only.
- **All working arms show a common observed plateau:** precision ≈ 0.53 at 240k training videos, against 0.97 for the tokenizer reconstructing the true future. It is an observation, not a proven architectural ceiling. Study 1 found that more passes do not move it, and that its generators were still improving at 480k videos.
- **G-NOISE's failure is a training-implementation defect** (§4), not evidence about shared randomness.

**2. Can the learned latent benefit from hierarchical realization?** Not measurably, in the tested form.
- The preregistered 2 × 2 (order × schedule, frozen G-LAT, 8 calls) gives no main effect or interaction ≥ 0.03 on precision or coverage at either seed. Branch A did not trigger.
- **Caveats:**
  - The model was trained with only 25% forward-pattern realization masks.
  - The trajectory items (κ_T) for C2–C4 did not complete within the budget (§7).

**3. Is the limitation planning, representation or realization?**
- **For G-LAT: planning (latent prediction).** The prior–posterior mismatch accounts for nearly all of the 0.35 precision gap.
- **The representation is adequate as a plan:**
  - with the oracle latent, the generated video tracks the *true* future to 3.3 px (prior latent 7.2 / 7.4, G-HIER 6.7);
  - a fixed latent leaves only 0.24 of the simulator's spread to realization.
- **Every working arm plateaus at about the same precision** (0.53 vs 0.97 reconstructed). Its cause (training length, capacity, token prediction error, parallel sampling, or the realization mechanism) is untested here; follow-up F2 probes the sampling part. Identity is also realized worse by G-LAT than by G-HIER, even with the oracle (IDN 0.58 vs 0.46).

**4. What should we build next?** A **predictable, self-ordered plan latent** (`ARCHITECTURE_NEXT.md`), which is G-LAT with:
- **(a)** the prior's cross-entropy on posterior codes back-propagated into the posterior encoder, with a free-bits floor, so the posterior learns latents the prior can reach;
- **(b)** nested-dropout ordering of the plan tokens, so the hierarchy inside the plan is learned rather than assigned.

**Ordering of work:**
- **First:** a training-free check on the S sampler (one token per pass), which can show the gap is a sampling problem.
- **Fallback:** a two-stage dedicated prior trained on the frozen G-LAT posterior.
- **Out of scope:** cross-level revision stays a longer-term objective. The evidence so far is against it (Study 1 H-R; low recovery rates here).

**5. Strongest potential research contribution:**
- **Empirical, already in hand:** a decomposition separating coordination, selection and realization, with a causal latent-swap diagnostic. It shows that a learned plan coordinates as well as hand-designed coarse codes, and that a perfect plan (the true future's posterior) closes its quality gap. Which part of the prior fails (marginals, dependencies or conditioning) is the subject of follow-up F2.
- **Architectural, potential:** a plan whose hierarchy and predictability are learned. Its novelty over LARP / CRT / FlexTok-style precedents is modest, and it holds only if it matches G-HIER without designed scales and both ablations matter.

**6. Compute and calendar:**
- **Training-free check:** ≈ 0.2 GPU-h.
- **Primary design:** primary + 2 ablations × 2 seeds, reusing G-HIER and G-LAT. That is ≈ 9 h of training plus ≈ 4 h of evaluation, about 13 union GPU-h.
- **Fallback:** ≈ 2 GPU-h.
- **Calendar:** about 2 days to implement and test, 3–4 days to run on the shared GPU (evaluations ran up to 20× slower tonight under contention), 1–2 days of analysis. Results around January 5–7, before the January 12 abstract.
- **Total including Steps 0–1:** ≈ 14–18 union GPU-h (`ARCHITECTURE_NEXT.md` §4).
- **This needs a new budget approval:** the 12 h tier ended at 11.53 h.

**7. What remains uncertain?**
- Whether a learned plan can *exceed* G-HIER: the oracle ties it, so the upside shown so far is "learned, not designed", not quality.
- What causes the common 0.53 plateau (training length, capacity, token prediction error, parallel sampling or realization).
- The trajectory-level (κ_T) effect of realization order.
- The single-seed, dev2-only exploratory arms.
- Measurement limits: 10–22% unmeasured, strict validity < 2%.
- Whether trained shared noise can coordinate.
- Transfer to real video.


---------------------------------------------------------------------------------------------------------------------
## 1. Three properties, kept apart

The request asked that three properties be judged separately. Study 3 measures each with its own instruments:

| property | question | measures (dev3t unless stated) |
|---|---|---|
| **P1 coordinate** | does an early, shared variable fix a future that the rest of the generation follows? | κ_T (between-S share of trajectory variance against the simulator law), D_T, S-only change dS vs R-only change dR |
| **P2 select a plausible future** | is the chosen future physically lawful, and are the lawful futures covered? | precision = 1 − ILL (dev2), COV / ceiling (dev2), pre-contact legal rate, strict v2.1 validity, excess TV (measurement-limited) |
| **P3 realize it accurately** | does the video render the chosen future cleanly? | position error DET (dev2), identity failure IDN (dev2), untrackable (> 6 px) rate, pre-contact error, appearance |

A high P1 statistic alone is not evidence of better video generation. The S3-2 results show this directly (§3).

---------------------------------------------------------------------------------------------------------------------
## 2. S3-1: replication (preregistered family R)

**H3-0 replicated** with a new tokenizer seed and a new generator seed: the full-latent tokenizer A_ovr beats the
residual tokenizer A at matched everything.

| comparison | ILL | COV / ceiling |
|---|---|---|
| A_ovr_s1 vs A_s1 (tokenizer seed 1, generator 41) | 0.436 vs 0.831; Δ −0.395, Holm CI [−0.424, −0.366] | 0.772 vs 0.461; Δ +0.311 [0.277, 0.345] |
| G-HIER_s40 vs Aref_s40 (tokenizer seed 0, generator 40) | Δ −0.406 | Δ +0.369 |
| G-HIER_s41 vs Aref_s41 (tokenizer seed 0, generator 41) | Δ −0.419 | Δ +0.446 |

All tokenizer gates pass. The seed-luck rule was not triggered.

---------------------------------------------------------------------------------------------------------------------
## 3. S3-2: G-HIER vs G-LAT vs G-NOISE (dev3t, amendment S3-A rev. 2; two generator seeds)

**Arms:**
- **G-HIER:** the coarse visual codes G0 ∪ G1 coordinate the future.
- **G-LAT:** 20 learned latent tokens (not decoded) coordinate it, then a random-order realization.
- **G-NOISE:** 20 shared uniform noise tokens trained by min-of-K.

All arms use 8 generator passes. Each cell below gives seed 40 / seed 41.

| | G-HIER | G-LAT | G-NOISE |
|---|---|---|---|
| **P1** κ_T (95% CI) | 0.378 [0.358, 0.398] / 0.332 [0.313, 0.351] | 0.256 [0.244, 0.268] / 0.332 [0.315, 0.349] | 0.001 / −0.002 |
| P1 D_T | 0.58 / 0.52 | 0.45 / 0.56 | 2.57 / 2.58 (incoherent) |
| P1 dS / dR (÷ 2 × law) | 0.56 / 0.20; 0.53 / 0.20 | 0.44 / 0.20; 0.55 / 0.22 | 1.11 / 2.59; 1.02 / 2.57 |
| **P2** precision (1 − ILL) | 0.536 / 0.532 | 0.174 / 0.185 | 0.000 / 0.000 |
| P2 COV / ceiling | 0.762 / 0.776 | 0.383 / 0.421 | 0.000 / 0.000 |
| P2 pre-contact legal (2.5 px) | 0.54 / 0.55 | 0.38 / 0.39 | 0.00 / 0.00 |
| P2 legal after an S change, given legal | 0.79 / 0.82 | 0.72 / 0.71 | undefined (no legal sample) |
| **P3** DET px | 2.05 / 2.00 | 3.36 / 3.39 | 14.0 / 14.2 |
| P3 IDN failure | 0.46 / 0.49 | 0.75 / 0.74 | 0.84 / 0.84 |
| P3 untrackable (> 6 px) | 9.9% / 9.5% | 21.4% / 21.7% | 99.5% / 99.6% |
| P3 pre-contact error px | 2.05 / 2.03 | 2.66 / 2.68 | 15.3 / 15.3 |
| recovery: P(sibling legal \| one illegal) vs marginal | 0.23 vs 0.55 / 0.23 vs 0.56 | 0.16 vs 0.38 / 0.16 vs 0.39 | — |
| shared-S design check | pass | pass | pass |

**Verdicts (amendment S3-A, as preregistered):**
- **H3-T1 (G-HIER coordinates; κ_T LB ≥ 0.25, D_T LB ≥ 0.30, dS LB > dR UB):** supported at both seeds. Seed 41 (prospective) is supported; seed 40 on dev3t is supported (exploratory status, amendment §4.5).
- **H3-T3:**
  - G-HIER − G-LAT on κ_T: seed 40 +0.122, Holm CI [0.098, 0.146], supported; seed 41 +0.000 [−0.021, 0.022], equivalent. Min over seeds: **inconclusive**.
  - G-HIER − G-NOISE: +0.38 / +0.33, **supported**. G-NOISE did not learn (§4), so this verdict says nothing about shared randomness.

**Original families (`analysis.json`, preregistered rules unchanged):**
- **H3-1 not supported** (strict v2.1 valid rate 1.2–1.7%; the event readout rarely applies).
- **H3-2 (G-HIER vs G-NOISE, equal steps):** G-HIER better on precision and COV. Excess TV is inconclusive: the comparator has no valid samples. The analysis file writes that cell as NaN, a known serialization defect of the original script, left unchanged (§9).
- **H3-3 (G-HIER vs G-LAT):** G-HIER better on COV. Excess TV is equivalent, but labelled measurement-limited (valid rate < 0.5 for every arm).

**Reading:**
- G-LAT at seed 41 coordinates exactly as much as G-HIER (κ_T 0.332 both).
- But it selects a lawful future far less often: precision 0.19 vs 0.53, COV / ceiling 0.42 vs 0.78.
- And it realizes it worse: position error 3.4 vs 2.0 px, identity failures 0.74 vs 0.49, untrackable 22% vs 10%.
- **Coordination is therefore not sufficient for quality.** P1 is the same; P2 and P3 differ by large margins.
- Under the same S, early errors are rarely repaired in any arm. A sibling's legality is far below the marginal (0.16–0.23 vs 0.38–0.56), so an S that leads to an illegal future tends to do so for every R.

**Compute:**
- G-HIER vs G-NOISE is an **equal-step** comparison. G-NOISE's nominal training compute is 2.33× G-HIER's (K = 4 candidate forwards). Measured wall-hours on the shared GPU: G-NOISE 2.0–2.1 h, G-LAT 1.46–1.48 h, G-HIER_s41 1.50 h (wall-hours with up to 3 jobs sharing one GPU, not FLOPs).
- **Seed status:** G-HIER_s40 is exploratory, because the amendment was designed after its dev3ev outputs had been seen. G-HIER_s41 is the prospective seed and is reported separately throughout.

---------------------------------------------------------------------------------------------------------------------
## 4. G-NOISE: an implementation defect in the training step, not evidence about shared randomness

**Observation:**
- G-NOISE's precision and coverage are 0.
- 99.5% of its samples are untrackable.
- Its G6 pathway KL is 0.003 / 0.002 nats, failing the 0.05 threshold (the arm stays in every comparison, as preregistered).

**Which number was 6.4?** The training objective itself, not the diagnostic. `train_gen3.val_ce` does score the shared-token arms with the 20 shared tokens hidden (an untrained condition for both arms). But the same weights evaluated under the conditions actually used give the same value (`results/s3/followup/s_arm_val.json`, 512 dev2 videos, forward pattern G0 / G1 / G2 / G3; all-hidden is the 340-token CE of realization pass 1):

| G-NOISE s40 / s41 | G0 | G1 | G2 | G3 | all-hidden |
|---|---|---|---|---|---|
| training loss (min-of-K objective, final) | 6.42 / 6.40 (one number over the training mask mix) | | | | |
| validation, ν visible, 1 draw (the sampling condition) | 6.90 / 6.88 | 6.62 / 6.64 | 6.36 / 6.35 | 6.36 / 6.35 | 6.38 / 6.37 |
| validation, ν visible, best of 4 (the objective's selection) | 6.89 / 6.88 | 6.62 / 6.64 | 6.36 / 6.34 | 6.35 / 6.34 | 6.37 / 6.37 |
| existing diagnostic (`val_ce`, S hidden) | 6.90 / 6.88 | 6.62 / 6.64 | 6.36 / 6.35 | 6.36 / 6.35 | 6.38 / 6.37 |
| unigram entropy of the codes | 6.34 | 6.63 | 6.72 | 6.73 | |
| G-HIER_s41 (reference, level CE) | 4.36 | 3.36 | 3.02 | 3.13 | |

So G-NOISE sits at or above the unigram entropy under every conditioning. It learned almost nothing.

**Cause, found by reading the code and confirmed by a direct test (`results/s3/followup/gnoise_grad_check.json`):**
- `latent_gen.step_loss` (kind noise, K = 4) scores the K candidate draws with K forwards under `torch.no_grad()`. Then it runs the gradient forward with the best draw.
- All of this runs inside the single `torch.autocast("cuda", float16)` region of `train_gen3.py`.
- Autocast caches the fp16 cast of every fp32 leaf weight for the whole region. The casts made in the first no-grad forward carry no autograd history, and the gradient forward reuses them.
- So no Linear / attention / MLP / output-head weight receives a gradient. Only embeddings, LayerNorms and added position parameters learn.
- One actual training step of the real model, measured:
  - **13.6%** of G-NOISE's weights receive a non-zero gradient;
  - **100%** for G-NAIVE (the same masks and architecture, no no-grad forwards);
  - **100%** for the same G-NOISE step with the candidate forwards in their own autocast region.
- G-NAIVE's training curve confirms it. With the same masks it falls to 4.0 by 112k videos, where G-NOISE is still at 6.7.

**Consequences:**
- G-NOISE's failure is a property of the tested training implementation, not of shared randomness.
- Every G-NOISE number (H3-T3 G-HIER − G-NOISE, H3-2, G6) stands as recorded. Each must be read as "against a generator whose transformer weights were never trained".
- They are **not** evidence that trained shared noise cannot coordinate futures. That question remains open.
- G-NOISE was not retrained (as instructed). The fix is one line: run the candidate scoring outside the autocast region, or with `torch.autocast(..., cache_enabled=False)`.
- Only G-NOISE (and the never-run G-NOISE-EC) used this pattern. G-LAT, G-NAIVE, G-MASK, G-FLAT, G-HIER and the tokenizers have no no-grad forward inside a gradient autocast region. The codebook updates under no_grad touch buffers only.
- The pre-run smoke tests checked that training ran and resumed, not that every weight received gradient. That gap is now a named check for future arms.

---------------------------------------------------------------------------------------------------------------------
## 5. Exploratory arms G-NAIVE, G-MASK, G-FLAT (seed 40; dev2 only; exploratory)

**What ran:**
- The three arms trained to completion (01:02–02:25).
- Their evaluations (`evalT_*`) then ran three at a time on a GPU shared with about 26 other processes. Generation of the dev3t items ran at ≈ 90 s per context, against ≈ 4 s for G-LAT's evaluation the night before. All three hit the scheduler's wall limit (1.33 h) and are marked failed; they were not relaunched.
- Each had completed its dev2 `fwd2` item (2,048 validation contexts + COV 256 × 16), which `eval3` writes in one piece. That item was scored on CPU under its own marker (`DONE_score_fwd2only`).
- There are **no dev3t trajectory, pathway (G6) or masked-family results** for these arms. H3-4 and H3-5 are not available.

`results/s3/followup/explore_arms_fwd2only.json`; differences vs G-HIER_s40 with 95% paired bootstrap intervals:

| arm (s40) | precision | COV / ceiling | DET px | IDN failure | spread ratio |
|---|---|---|---|---|---|
| G-HIER | 0.536 | 0.762 | 2.05 | 0.44 | 0.86 |
| G-MASK | 0.554 (+0.018 [−0.006, 0.043]) | 0.753 (−0.010 [−0.031, 0.012]) | 2.06 | 0.42 | 0.87 |
| G-FLAT | 0.519 (−0.017 [−0.042, 0.009]) | 0.739 (−0.024 [−0.050, 0.002]) | 2.12 (+0.07 [0.02, 0.12]) | 0.37 (−0.07 [−0.10, −0.04]) | 0.84 |
| G-NAIVE | 0.546 (+0.011 [−0.015, 0.037]) | 0.641 (−0.121 [−0.151, −0.091]) | 1.81 (−0.24 [−0.28, −0.19]) | 0.55 (+0.11 [0.08, 0.14]) | 0.63 |
| G-LAT (reference) | 0.174 | 0.383 | 3.36 | 0.74 | 0.73 |

**Reading:**
- **H3-6 (G-HIER − G-FLAT, one seed):** no detectable difference on precision or coverage. A random commitment order without a coarse-first order is as good here, within ≈ 0.05. G-FLAT keeps the hierarchical (multiscale) A_ovr tokenizer, so this concerns generation order only.
- **G-NAIVE** is G-LAT's realization recipe (the same `r_masks` and the same 340-token sampler) with ν uniform noise that teacher forcing teaches it to ignore (its G6 was not measured). It is as precise as G-HIER but less diverse: COV −0.12, spread 0.63. Its gap to G-LAT (0.55 vs 0.17 precision) locates G-LAT's deficit in the latent pathway, not in the realization recipe. §7 confirms this directly.

---------------------------------------------------------------------------------------------------------------------
## 6. Follow-up F1, Phase 2: G-LAT realization order × commitment schedule (exploratory, prospective protocol)

**Protocol:**
- `followup/PROTOCOL_F1.md`, committed and pushed (a8c25ac) before any F1 job ran.
- Addendum A1 (a417823) was written after the reproduction job and before any F1 outcome (see the reproduction bullets below).

**Fixed:** frozen G-LAT s40 / s41, tokenizer, contexts, the S draw (identical across conditions, verified per row), 4 S passes + 4 realization passes = 8 generator calls (verified by counting calls), temperature, keyed draws, batch 256, fp16.

**Conditions:**

| | cosine counts (26, 74, 110, 130) | group-aligned (4, 16, 64, 256) |
|---|---|---|
| random order | C1 (the existing sampler) | C3 |
| coarse-to-fine | C2 | C4 |

**Reproduction:**
- C1 equals the existing sampler bit for bit on CPU.
- On GPU, 100% of rows and tokens of dev2 contexts 0–255 equal the stored codes, at both seeds.
- Every token is committed exactly once.
- Latency medians are 4.21–4.31 s per batch of 256 for all four conditions.
- The dev3t check first matched 79% / 74% of rows. The cause: the check encoded 2 contexts, the original evaluation 256, and fp16 near-ties differ between batch shapes. After the A1 fix (encode the same 256), C1 matches **100%** inside each trajectory job.

**Mask support (audit before outcomes):**
- Every condition's partial states are in G-LAT's training support.
- Expected exact-state training exposures over ≈ 180k examples:
  - C1: 3.7 / 0.35 / 0.21;
  - C4: 2,546 / 1,268 / 823 (passes 2–4).
- So the c2f conditions are, if anything, *more* in-distribution than the existing sampler.

**Results (`results/s3/followup/f1_analysis.json`; estimate [95% paired bootstrap over contexts]; s40 / s41):**

| contrast | precision | COV / ceiling | DET px | IDN failure |
|---|---|---|---|---|
| C2 − C1 (order, cosine) | −0.004 [−0.018, 0.010] / +0.012 [−0.002, 0.027] | +0.005 / +0.006 | −0.05 / −0.01 | −0.010 / −0.012 |
| C3 − C1 (schedule, random) | −0.003 / +0.026 [0.011, 0.041] | −0.003 / +0.007 | −0.02 / −0.03 | −0.008 / −0.005 |
| C4 − C1 (both) | +0.004 [−0.012, 0.020] / +0.022 [0.007, 0.039] | +0.005 [−0.008, 0.018] / +0.016 [0.003, 0.028] | −0.04 / −0.02 | −0.013 / −0.010 |
| order main effect | +0.001 / +0.004 | +0.007 / +0.007 | −0.036 / −0.000 | −0.008 / −0.008 |
| schedule main effect | +0.002 / +0.018 | −0.001 / +0.009 | −0.004 / −0.020 | −0.005 / −0.002 |
| interaction | +0.011 / −0.016 | +0.003 / +0.002 | +0.03 / +0.02 | +0.004 / +0.008 |
| G-HIER − C4 (reference, not controlled) | +0.357 / +0.324 | +0.375 / +0.340 | −1.28 / −1.37 | −0.28 / −0.25 |

**Per-arm levels:**
- C1–C4 precision: 0.170–0.178 (s40), 0.185–0.211 (s41).
- COV / ceiling: 0.380–0.388 (s40), 0.421–0.436 (s41).

**Same-latent discordance:** with the same S, changing the realization flips legality in 5–8% of contexts each way, roughly symmetrically. 74–77% are illegal under both, so legality is mostly decided before realization.

**Branch rule (§5):** a ≥ 0.05 gain with LB > 0 at both seeds was not met by any contrast → **branch B** (recorded 04:05:58; never rewritten).

**Trajectory items (dev3t, 64 contexts):**
- C1 is available from the existing evaluation: κ_T 0.253 (s40) / 0.313 (s41) on these 64 contexts.
- The C2–C4 jobs for s40 ran at the same slow rate as §5 and hit their 0.44 h wall limit. The s41 jobs could not pass the launch projection (ledger 11.53 + 0.44 > 11.85).
- Per the committed Branch C rule, sizes were not reduced after outcomes, so **the κ_T / D_T / unmeasured contrasts for order and schedule were not run**. About 1.3 union GPU-h on an uncontended GPU would complete them; the profiled ≈ 8 min each did not hold under contention.

**Conclusion:**
- Within ±0.03, realization order and commitment schedule do not affect G-LAT's precision, coverage, position error or identity at either seed.
- The 0.32–0.36 gap to G-HIER is not a realization-order effect.

---------------------------------------------------------------------------------------------------------------------
## 7. Follow-up F1, Phase 3 branch B: prior vs ORACLE vs shuffled latent (training-free)

**Design:**
- Same G-LAT weights, same dev2 contexts, the same R keys, realization C1.
- The 20 latent tokens come from one of three sources:
  - **PRIOR:** the existing sampled S;
  - **ORACLE:** the posterior encoder applied to the *true* future;
  - **SHUF:** the posterior of context i + 1, given to context i.

| s40 / s41 | PRIOR (G-LAT) | ORACLE | SHUF | G-HIER |
|---|---|---|---|---|
| precision | 0.174 / 0.185 | **0.532 / 0.525** | 0.150 / 0.149 | 0.536 / 0.532 |
| ORACLE − PRIOR precision | | +0.357 [0.333, 0.382] / +0.340 [0.315, 0.365] | | |
| DET px | 3.36 / 3.39 | **2.19 / 2.20** | 4.53 / 4.72 | 2.05 / 2.00 |
| IDN failure | 0.74 / 0.73 | 0.59 / 0.57 | 0.73 / 0.72 | 0.45 / 0.47 |
| error vs the TRUE future (px, all frames) | 7.24 / 7.37 | **3.29 / 3.27** | 8.98 / 9.15 | 6.74 / 6.71 |
| PSNR vs the true future (dB) | 13.7 / 13.6 | 15.3 / 15.3 | 13.2 / 13.2 | 14.2 / 14.2 |
| sharpness ratio | 0.62 / 0.63 | 0.62 / 0.62 | 0.62 / 0.62 | 0.63 / 0.63 |
| COV / ceiling | 0.38 / 0.42 | 0.31 / 0.30 † | 0.07 / 0.06 † | 0.76 / 0.78 |
| spread ratio | 0.73 / 0.84 | 0.24 / 0.24 † | 0.28 / 0.27 † | 0.86 / 0.84 |

† **By construction:** all 16 COV samples of a context share one fixed latent (ORACLE or SHUF). The spread ratio therefore measures what realization alone varies: **0.24 of the simulator's spread**. The latent decides most of the future. These two columns are not quality comparisons.

**Interpretation rule (protocol §6, prospective):** ORACLE gains ≥ 0.05 at both seeds, and it is within 0.05 of G-HIER at both seeds → **"oracle strong, prior weak: prioritize latent prediction / prior–posterior mismatch"**.

**Supplement: where do prior draws lie?** (`results/s3/followup/prior_hole.json`, CPU, no new generation)

| s40 / s41 | value |
|---|---|
| nearest posterior latent (Hamming, of 20): prior draw → posterior set | 17.7 / 17.4 |
| the same for a posterior latent → the other posteriors (leave-one-out) | 12.2 / 11.9 |
| per-position code distribution TV, prior half vs posterior half | 0.55 / 0.53 |
| the same, posterior half vs posterior half (finite-sample floor) | 0.47 / 0.44 |
| latent code entropy (nats; codebook 1,024) | prior 6.88, posterior 6.84 (both near uniform) |

**Reading:**
- Prior draws are farther from the 2,048 sampled posterior plans (17.6 Hamming) than posterior plans are from each other (12.1). That is a difference between the two *context-pooled joint* distributions, measured on a finite sample.
- **Corrected (audit, §11):** the original reading, "combinations the posterior never produces", is withdrawn. A nearest-neighbour distance to 2,048 samples of a space of 1,024^20 plans cannot show that the posterior cannot produce a combination. Nor can this diagnostic separate marginal from dependency or conditioning mismatch: with one posterior plan per context, the within-context spread of valid plans is unknown. The pooled per-position TV (0.55 vs a floor of 0.47) shows a marginal difference above sampling noise but small next to the floor. Follow-up F2 Phase 3 measures the three components separately.
- Realization conditioned on such a draw fails roughly as it does with another context's latent.
- The posterior uses its 1,024-code book almost uniformly at every one of the 20 positions. It is a very high-rate code, harder to predict than a plan needs to be.

**What this does and does not show:**
- **Does:** G-LAT's realizer, given the right latent, reaches G-HIER's precision and position error. The representation is usable as a plan.
- **Does not:** the oracle uses the true future, so "ORACLE ≈ G-HIER" is an upper bound for a perfect prior, not a G-LAT result.
- **Identity:** stays worse than G-HIER even with the oracle (IDN 0.58 vs 0.46). That fits G-LAT's weaker fine-code realization (G3 CE 3.50 with the oracle latent and true coarse codes, vs G-HIER's 3.13; G-LAT trains only 18.75% of rows on forward-pattern masks).
- **Shared plateau:** every working arm sits near precision 0.53 at 240k training videos, against **0.97** for the tokenizer reconstructing the true future (A_ovr_s1; DET 1.05 px, IDN 0.01). The plateau is common to all arms and is not explained by any coordination choice. It is an observed level, not a demonstrated architectural ceiling: Study 1's generators improved from 240k to 480k videos (ILL 0.83 → 0.66 and 0.48 → 0.36).

---------------------------------------------------------------------------------------------------------------------
## 8. What is established and what is not

**Established (two seeds unless stated):**
1. Coarse visual codes coordinate the future (H3-T1).
2. A learned latent can coordinate as much as coarse codes (seed 41), but coordination is not quality.
3. G-LAT's quality deficit is in latent prediction (a perfect plan closes it), not in realization order or schedule.
4. Given the right latent, G-LAT's realizer reaches G-HIER's precision.
5. Quality near G-HIER's needs neither a coarse-first generation order nor a learned latent (G-FLAT, G-NAIVE; one seed, exploratory). Both still use the hierarchical A_ovr tokenizer, so neither tests a non-hierarchical representation. G-NAIVE loses diversity.
6. Every working arm plateaus at a similar precision far below reconstruction (observed at 240k videos; cause untested).
7. G-NOISE's result is a training defect.

**Not established:**
- that any plan variable *improves* quality over an uncoordinated realizer;
- the trajectory-level effect of order;
- whether a learned plan can beat coarse codes;
- the cause of the 0.53 plateau;
- anything about shared randomness;
- real video.

---------------------------------------------------------------------------------------------------------------------
## 9. Incidents and deviations (all preserved)

**Scheduler crash.** The scheduler crashed at 02:06 on a Windows sharing violation when writing its status file (`sched_state.json`), while I ran git commands.
- The three trainings it supervised ran to completion.
- I made the status write non-fatal (no guard changed). The scheduler restarted automatically at 02:26 after the trainings exited.

**Wall-limit terminations** (GPU contention from other users' processes):
- `evalT_GNAIVE/GMASK/GFLAT_s40` (1.33 h each, concurrent);
- `f1_p3_s40_C2..C4` (0.44 h each).

None were relaunched. What they completed is reported, labelled. The scheduler was stopped by me at 04:43 once no remaining job could pass the launch projection.

**Mislabelled commit.** 02412dc carries the F1 title but holds the S3-2 primary results. The next commit (a8c25ac) explains the mix-up; history was not rewritten.

**Reproduction-harness mismatch on dev3t.** Diagnosed and fixed before outcomes (addendum A1). The fix was verified at 100%.

**Known unfixed defects, left as they are:**
- `s3_analyze.py` serializes an excess-TV cell with n = 0 as NaN in `analysis.json`.
- `ledger.live_total()` over-counts because of stale open entries from interrupted smoke and repro jobs and one OOM diagnostic. The scheduler uses recorded intervals and is unaffected.

**Not re-run.** `analysis.json` and `s3a_analysis.json` were not re-run. The exploratory arms have no outputs those scripts can use, and re-running would rewrite prior result files. The exploratory summaries are in `results/s3/followup/`.

---------------------------------------------------------------------------------------------------------------------
## 10. Compute (Study 3 ledger, union GPU-hours; hard cap 12.0)

| block | union h (approx.) |
|---|---|
| S3-1, S3-2 primary arms, amendment evaluations, Phase 1 diagnostics (through 01:03) | ≈ 8.1 |
| exploratory trainings G-NAIVE / G-MASK / G-FLAT (concurrent, 01:02–02:26; the G-NOISE gradient check and S-arm validation ran inside this window) | ≈ 1.4 |
| exploratory evaluations (wall-limited, concurrent) | 1.33 |
| F1: reproduction, 6 std, 2 oracle, 3 wall-limited p3 | 0.70 |
| **total** | **11.526** |

**Notes:**
- No training was started for the follow-up.
- confirm2, confirm3 and the Study 1 final pool were never opened.
- The remaining 0.47 h was not used; no launch fit the projection rule.

---------------------------------------------------------------------------------------------------------------------
## 11. Interpretation audit (2026-12-27, after the user's review of this report)

No preregistered verdict, number or result changed. Only interpretive wording changed; each change is listed here.

| # | original wording | correction | reason |
|---|---|---|---|
| A1 | "G-FLAT (no hierarchy)"; "needs neither a coarse-scale order …" | G-FLAT removes the **coarse-first generation order** (any-order masks and sampling) and keeps the hierarchical A_ovr tokenizer (4 / 16 / 64 / 256 multiscale codes) | G-FLAT tests generation order with the multiscale representation intact. It is not evidence that hierarchical representations are unnecessary |
| A2 | "common ceiling", "realization is the shared ceiling" | "observed plateau (≈ 0.53 at 240k videos)" | No experiment shows that 0.53 is an architectural limit. Study 1's generators kept improving from 240k to 480k videos; capacity, training length, token prediction error, parallel sampling and realization are all untested causes (F2 §4 probes sampling) |
| A3 | "prior draws are combinations the posterior never produces (prior holes)"; "fails only through prior holes" | prior draws are farther from the sampled posterior plans than posterior plans are from each other; a perfect plan closes the gap | See below |
| A4 | G-NOISE | unchanged (§4) and preserved. Regression tests added: `study3/gradflow.py`, `study3/tests/test_grad_flow.py`, results `results/s3/f2/grad_flow_tests.json` | Required before any future training |

**What the F1 prior-hole diagnostic establishes (A3), precisely.**

The data are one prior draw per dev2 val context (2,048) and one posterior plan per context, the posterior of that context's *true* future.

**It establishes:**
- **A difference between the context-pooled joint distributions.** Prior draws are farther from the nearest of the 2,048 posterior plans (17.6 of 20 positions) than posterior plans are from the nearest other posterior plan (12.1, leave-one-out). The prior's query set even includes its own context's posterior, which favours the prior.
- **A small pooled marginal difference.** Per-position TV between prior and posterior halves is 0.55 / 0.53, against 0.47 / 0.44 between two posterior halves. That is above the finite-sample floor, but the floor is large: 1,024 codes estimated from 1,024 samples.

**It does not establish:**
- **That any combination lies outside the posterior's support.** 2,048 samples of a 1,024^20 space give an empirical distance, not a support statement.
- **Conditional mismatch for a given context.** The right target for the prior at context i is the *distribution* of posterior plans over that context's valid futures. One true-future plan per context says nothing about its spread, so "prior_i is far from posterior_i" cannot be read as conditional mismatch.
- **Which component fails.** The nearest-neighbour distance mixes marginal mismatch (a too-broad per-position distribution also raises distances) with dependency mismatch (correct marginals, wrong combinations) and with conditioning on the observed frames.

**Follow-up F2 Phase 3** (`study3/f2/PROTOCOL_F2.md` §3) separates the three:
- 16 valid futures per context;
- matched reference sets with a held-out half;
- per-position recombination controls;
- decoded quality of each plan set.
