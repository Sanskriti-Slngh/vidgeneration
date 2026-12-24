# R-NCM v3: experiment roadmap

2026-12-23. **Status: awaiting approval of E0 + study 1 (cap 16 GPU-h). No GPU work has been launched.**

- **Supersedes v2** (commit b3113a0); the changes are in REVIEW_RESPONSE.md.
- **Related documents:** ARCHITECTURE.md (design and hypotheses), DECISION_TREE.md (branches), COMPUTE.md (costs, from `compute.py`), RISKS.md.

**Experiment types:**
- **CONFIRMATORY:** preregistered criteria, decided once, never re-run to pass.
- **EXPLORATORY:** one seed or an open question. It can promote an arm to confirmation but cannot support a headline claim.
- **MEASUREMENT:** an estimate with no pass/fail rule.

**Order of work.** Study 1, the first substantial experiment, tests the architectural contribution directly: arms A/B/C/D, one seed. Baselines, extra seeds and ablations come later, only for arms that show promise.

---

## 0. Protocol

### 0.1 Pools and data

- **Pools** (`tools/splits.py`; fresh seeds that appear nowhere else in the repository):
  - `metric_cal` 7,103,557: metric thresholds, simulator videos only;
  - `dev` 3,142,271: all comparisons;
  - `final`: sealed.
- **The final pool** is never generated, rendered, encoded or featurized (I3D included) before the stage's decisions are recorded and pushed. `open_final(stage)` requires `RNCM_OPEN_FINAL=<stage>:<commit>` and appends to `results/final_openings.jsonl`. A test checks that no other code calls it.
- **E0's FVD check uses the dev pool only.**
- **Training data:** the coupled simulator (ARCHITECTURE.md §B2), on the fly, with the 5 held-out digit-class pairs excluded for every arm.
- **Dev evaluation set:**
  - 2,048 contexts for ILL, IDN, DET and FVD;
  - 256 of them for coverage (K = 16 samples, M = 64 simulator futures);
  - a held-out-pair subset of 512 contexts drawn with the same seed, conditioned on a held-out class pair.

### 0.2 Metrics

The implementations are in `tools/metrics.py`. They are *not* `probe.score`'s `illegal` and `identity`, which measure other things (REVIEW_RESPONSE.md #6). Detection limits were measured on CPU and are quoted with each metric.

| name | definition | measured limits |
|---|---|---|
| **ILL** | share of videos for which, for some digit, no legal trajectory stays within tol of the detections, with per-frame distances averaged over 2 consecutive frames along the path (minimax over the simulator's state graph) | tol = 4.36 px, false alarms 1.2%; faults 4.4–8.7 px from every legal path detected 88–96%, beyond that 100%; smaller faults invisible |
| **IDN** | share of determinable videos with an identity swap or loss on ≥ 2 consecutive frames, from the whole-frame fit of both glyph assignments at physics-ordered tracks | swaps 92.7% detected, 0.8% false alarms, 97% determinable; **morphs only 29%** (open limitation) |
| **DET** | position error (px) on determined frames, tracked by `track_legal` | ordering errors 0.64% of frames |
| **COV / ceiling** | coverage of M = 64 simulator futures by K = 16 samples at ε = 4.36 px (= the ILL tolerance), divided by the simulator-vs-simulator ceiling at the same K, M and ε (0.72 overall). Fully determined contexts are excluded (COV = 1 trivially) | ceiling at K = 16: 0.72 at 4 px, 0.91 at 6 px. 95% raw COV is unreachable at ε ≤ 6 px |
| **PREC** | share of samples within ε of some simulator future (M = 64) | ceiling 0.88 at 4 px |
| FVD (secondary) | local I3D, dev pool | |
| edit metrics (M7) | coupled Gumbel tables; EFF, LOC-o, LOC-t as in v2 | |

**Thresholds.** These were all fixed on `metric_cal` before any model exists, and are frozen in `prereg/E0.md`:
- ILL tol;
- the identity thresholds (m_swap −0.062; f_lost 0.538 relative residual);
- ε.

**Undeterminable videos.** Videos where the tracker or the fit cannot decide are counted per arm. An arm with more than 10% undeterminable videos is flagged, and its metrics are reported with and without them.

### 0.3 Matched compute

An arm comparison is matched when all of the following hold:
- tokenizer training FLOPs are equal (±5%);
- generator training videos are equal;
- generator parameters are equal (±10%);
- every sampler comparison uses equal generator passes per video;
- all arms use 340 tokens × 10 bits.

Paired arms (C, D) therefore see fewer distinct videos than B. They are matched to *each other* in FLOPs, steps and videos.

### 0.4 Statistics and outcome classes

**Unit and intervals.**
- The unit is the context, paired across arms (same contexts, same Gumbel tables where the sampler allows).
- 95% intervals: bootstrap over contexts (10,000 resamples). With several seeds, a two-level bootstrap: seeds, then contexts.

**Minimum effect sizes (MES), fixed now:**

| metric | MES |
|---|---|
| ILL | 10% relative |
| IDN | 10% relative |
| COV / ceiling | +0.03 absolute |
| DET | 10% relative |
| FVD | 5% relative |
| reconstruction non-inferiority margin | 0.5 dB PSNR |

The equivalence margin is Δ_eq = MES / 2.

**Four outcome classes for confirmatory comparisons:**

| class | rule |
|---|---|
| **supported** | 95% CI excludes 0 in the predicted direction, the point estimate ≥ MES, and (with several seeds) the sign agrees in every seed |
| **practically equivalent** | the 90% CI (TOST at α = 0.05) lies inside (−Δ_eq, +Δ_eq) |
| **harmful** | 95% CI excludes 0 in the wrong direction |
| **inconclusive** | everything else. This includes "CI excludes 0 but the effect is below MES", which is reported as a *small effect* |

**What each class allows.**
- **Inconclusive never triggers abandonment.** It leads to a user review with the options of more contexts, more seeds, or deferral.
- **Abandonment of a mechanism** requires "practically equivalent" or "harmful" in a confirmatory comparison.
- **Holm correction** applies across the primary metrics within each comparison.

**One-seed exploratory study (study 1).**
- Seed variance is unmeasured: earlier NCM FVD seeds spread 66 / 60 / 62, MaskGIT 57 / 73. A one-seed difference can therefore only **promote** an arm to confirmation. It can never establish a claim, equivalence or abandonment.
- **Promote** if the context-bootstrap 95% CI excludes 0 in the favourable direction with a point estimate ≥ MES, on at least one primary metric. There must also be no harmful result beyond Δ_eq on another primary metric.
- Arms not promoted are **not dropped**; they are "not prioritized" and stay available.

### 0.5 Preregistration and integrity

- **Before each study:** `prereg/<study>.md` copies its criteria, plus every number earlier steps fixed (thresholds, measured throughput, budgets).
- **The hash** is recorded in PROGRESS.md, and committed and pushed before training.
- **Criterion changes** after that point need the user's approval; the original verdict is still reported.
- **No sweeps.** Optimizer settings: AdamW 4e-4, cosine decay, 2% warm-up; batch 32 for generators and 16 for tokenizers.
- **A failed confirmatory test is never re-run with changes.** A redesign is a new, labelled experiment.

### 0.6 Execution rules

- **Other people's work.** I never stop or touch processes I did not start.
- **Memory.** Every job is capped at 20 GiB, and it waits if another program holds the memory.
- **Technical failures stop the chain:** a non-finite loss, a failed leakage test, OOM, or broken determinism.
- **Ledger** in `results/gpu_ledger.json`. The chain stops at the approved cap.
- **CPU parts of evaluation** (legality search, identity fit) run in separate processes with batch caching, because torch CPU convolutions crash intermittently on this VM. The locator and classifier run on the GPU, and their time is counted.
- **Persistence.** Checkpoints are local and gitignored; JSON and reports go to git. Every step is pushed.

---

## E0. Technical gate and profiling. Type: CONFIRMATORY (technical). CPU plus ≤ 1 GPU-h

**Already done on CPU** (REVIEW_RESPONSE.md):
- the exact sampler tests;
- the information-term tests;
- the swap-selection tests;
- the metric implementations, validated on the metric-calibration pool;
- the coverage ceiling;
- the sealed splits.

**Remaining.**

1. **`simcoupled.py`.**
   - χ² equivalence with `make_batch`: post-bounce (dx, dy), bounce counts and first-bounce times; 200k videos; Holm-corrected p > 0.01.
   - Coupling exactness on 10,000 pairs.
   - Held-out class pairs absent from 10⁶ training draws.
2. **Leakage tests.**
   - AO logits are invariant to the masked inputs: zero gradient, and bit-identical outputs under a swap of masked codes.
   - The decoder depends on codes only.
   - Coupled Gumbel tables are reproducible.
3. **Overfit checks** on 64 videos or pairs, for every tokenizer arm and the AO generator:

   | model | criterion |
   |---|---|
   | tokenizers | PSNR > 30 dB |
   | AO generator | ≥ 99% of codes recovered at r = 0.5 |
   | swap loss | below the reconstruction floor + 1 px |

4. **Metric re-check on GPU** with the frozen thresholds, on 1,024 `metric_cal` contexts. The false-alarm rate must be ≤ 2.5% for ILL and IDN. If not, the thresholds are re-calibrated on `metric_cal` (allowed: it is instrument repair, not model tuning) and the change is logged.
5. **FVD sanity on dev only.** Real vs real (two dev halves) must lie below the copy-last-frame baseline. The old checkpoint `gen_ncm_10k` is evaluated on dev for continuity; its old number on the used test pool is not reproduced.
6. **End-to-end profiling.** Measure seconds per unit (single tokenizer step, pair step, generator step, sampler pass, decode, probe step, and the evaluation pipeline including CPU tracking) under the real data generation. Write `results/throughput.json`; `compute.py` then reports measured hours.
7. **Budget rule** (fixed now):

   | measured projection of study 1 | action |
   |---|---|
   | ≤ 16 GPU-h | run as planned. Optional arm A0 is added only if the projection *with* A0 stays ≤ 16 |
   | > 16 GPU-h | scale the tokenizer FLOP budget and the generator video budget by the same factor f = 15 / projection |
   | f < 0.6 needed | stop and ask the user |

**Criteria.** Everything passes → study 1. Any failure → fix the bug and repeat, and log it. A design-level problem goes to the user.

---

## Study 1 (E1). Architecture arms A / B / C / D. Type: EXPLORATORY (one seed), with a technical gate

**Question.** Does interventional event alignment (C) give a better generation representation than a learned coarse plan without it (B), than pair supervision without single-event coupling (D), and than a fair residual hierarchy (A)? Through which mechanisms (M1–M7)?

**Arms** (one seed; identical generator recipe):

| arm | tokenizer | what it isolates |
|---|---|---|
| A | residual A* with stochastic quantizer depth | the residual hierarchy (reference) |
| B | learned queries Q with nested dropout | a learned coarse plan (an RMDM-like reference) |
| C | Q-swap: 50% of FLOPs on single-intervention coupled pairs | **H-EF** |
| D | Q-randpair: same as C, partner's whole noise table redrawn | pairing without single-event coupling |
| A0 (optional) | NCM-forward generator on A's tokens | does any-order training hurt forward prediction (the G3 failure)? Added only under the E0 budget rule |

### S1a: tokenizers and diagnostics (estimate 5.6 GPU-h, plus E0)

Four tokenizers at 400k single-video FLOP equivalents each. Then, per tokenizer:
- reconstruction (dev PSNR, rFVD, code usage, reconstruction from groups ≤ g);
- swap diagnostics on held-out coupled pairs (\|Ŝ\| distribution, n_eff, leak, overlap, dump token, swap accuracy, composition);
- influence maps;
- information probes (I_within, I_up, TC_g, R_g, with the null calibration).

**Technical gate.** If more than 50% of C's held-out pairs are degenerate → node D-TECH (user).

**Rule for S1b (auto):** generators are trained on A, B and C.
- D's generator is trained too, unless D is *indistinguishable* from C at the tokenizer level. That means all of these hold:
  - median \|Ŝ\| within ±2;
  - n_eff within ±10%;
  - R_1 and TC_1 differences with CIs inside ±5% of C's value;
  - swap-accuracy difference CI inside ±0.5 px.
- In that case D's generator would only duplicate C's, and C's result stands for both. The skip is reported.

### S1b: generators and evaluation (estimate 6.7 GPU-h)

- AO generator per trained tokenizer, 480k videos; checkpoints at 120k and 240k (M3).
- Evaluation on dev at matched passes:
  - forward s = 1, 2, 4;
  - f2c, blind and rand revision at 16 passes;
  - f2c at 8 + 8 after forward s = 2;
  - the distribution-preservation checks of ARCHITECTURE.md §B5;
  - corrective information (M6);
  - the coupled-edit protocol (M7);
  - the held-out-pair subset (M4);
  - checkpoints at 120k and 240k with forward s = 2 only (M3).

### Primary comparisons and promotion

| comparison | promoted if (one seed, §0.4) |
|---|---|
| **C vs D** (the H-EF test) and **C vs B** | C better on ≥ 1 primary metric (ILL, IDN, COV / ceiling, DET) at forward s = 2, with no harm beyond Δ_eq elsewhere, **and** C's R_1 or TC_1 is lower than D's with a CI excluding 0 (the mechanism signature) |
| B vs A (H-Q) | B better on ≥ 1 primary metric |
| f2c vs blind (H-R) | f2c better at 16 passes **and** corrective information > 0 (CI) |
| AO vs A0 (if run) | AO's forward-pattern CE within 2% of A0's at every group (forward safety) |

**Secondary readouts**, reported for every arm and not gating:
- M1 step curve (gain at s = 1 minus gain at s = 4);
- M3 the gap at 120k vs 480k;
- M4 held-out minus in-distribution gap;
- M5 IDN through crossings;
- M7 LOC-o and LOC-t;
- FVD;
- spread ratio.

**What it teaches.** Whether interventional supervision changes the representation in the predicted way (S1a), and whether that change shows in generation quality and through which mechanism (S1b). The test is set against the two strongest alternative explanations: a coarse plan alone (B) and pairing alone (D).

**Compute.** About 13.2 GPU-h with E0, from FLOPs. **Requested cap: 16 GPU-h**, re-sized by measured throughput after E0.

**Next.** See DECISION_TREE.md. Every route out of study 1 goes through a user checkpoint (AP1), because the next spend (confirmation) is a new budget.

---

## Later studies (conditional; not requested now; each needs its own approval)

| study | content | estimate | entry condition |
|---|---|---|---|
| **S2 confirmation** | promoted arms (≤ 2) × 3 seeds, with their tokenizers. Baselines on the winner's tokens: NCM-forward and MaskGIT, × 3 seeds. Full evaluation, CONFIRMATORY with the §0.4 outcome classes | 27.8 GPU-h (`compute.py`) | AP1 |
| S2-rev | if H-R is promoted: revision study at 8 and 16 passes, with SAR-style and greedy negative controls | about 5 GPU-h | AP1 |
| FB1 | AO with 70% forward patterns, if AO harms forward CE (vs A0) | 1.2 GPU-h | AP1 |
| FB2 | C with top-k selection (information budget), if C's selection is diffuse (median \|Ŝ\| or n_eff > 85) | 2.4 GPU-h | AP1 |
| S3 interacting objects | 3 opaque digits, elastic collisions, coupled restitution draws; descendant-set locality. Promoted mechanisms + A + B; 3 seeds | about 29 GPU-h (v1 estimate, to be redone) | S2 supported |
| S4 real video | BAIR-64 first, then CLEVRER-64. Residual vs the winning token type, NCM and MaskGIT baselines. Swap training only as the exploratory temporal-pair variant | about 90 GPU-h per dataset (v1 estimate). Dataset downloads need approval | S3 replicates |

---

## Summary

| step | type | GPU-h | checkpoint after |
|---|---|---|---|
| E0 | technical gate + profiling | ≤ 1 | only on failure, or if the budget rule needs f < 0.6 |
| S1a | exploratory (tokenizers, diagnostics) | about 5.6 | D-TECH on technical failure |
| S1b | exploratory (generators, evaluation) | about 6.7 | **AP1** (always) |
| S2 and beyond | confirmatory | 27.8 + | separate approval |

**Request now: E0 + study 1, capped at 16 GPU-h.**
