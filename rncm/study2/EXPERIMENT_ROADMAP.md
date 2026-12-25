# Study 2: conditional experiment roadmap

> **Amendment 1 (2026-12-25).** The reviewer approved a *modified* 12 GPU-h plan (36 h and 72 h plans not approved).
> `rncm/prereg/S2.md` supersedes this file where they differ: new stage D1 (coarse-information dependence on existing
> checkpoints, prereg §3), arms B_flat, B_fine (no coarse generation), A_att, A_T, A_ovr, B_res, B_ctxA, references
> A_ref240 / B_ref240 and a second B generator seed; S2-1 is reduced to H9 + CI_fine (repair curve folded into D1,
> best-of-N kept as a headroom readout); S2-3b is last in priority and conditional; simulator v2, adaptive depth and M2 are
> deferred. confirm2 stays sealed in this stage. New tokenizers use Study 1's training stream (identical data to A and B).

This roadmap is for review. **Nothing in it has been run.** The GPU times are planning estimates derived from Study 1's measured throughput (COMPUTE.md). The three plans are scenarios, not approved budgets.

## 0. Standards that apply to every stage

### 0.1 Seeds and pipelines

**A pipeline** is one tokenizer seed plus one generator seed.

**Principal comparisons:**
- ≥ 3 independent pipelines per arm. Study 1's seed-0 checkpoints are reused as the first pipeline wherever the recipe is identical.
- If the 12-h plan's generator-seed replicate shows a seed SD above half the MES on ILL, raise principal comparisons to 5 pipelines in the 72-h plan.

**Screening comparisons:** 1 pipeline. Screens decide only what runs next; they are never reported as findings.

### 0.2 Statistics

- **Paired design.** All arms use identical contexts, identical simulator futures for COV, and identical sampler seeds per context.
- **Hierarchical bootstrap** for principal comparisons: resample pipelines with replacement, then contexts within each. 10,000 resamples.
- Each seed's paired-bootstrap result is also reported on its own.
- "Supported" requires the same sign in every seed.
- **Multiplicity.** Holm correction across each stage's primary family (the comparisons listed as primary × {ILL, IDN, DET, COV}). Secondary metrics (FVD, sharpness, motion, PSNR, latency) are reported unadjusted and labelled.
- **MES and the four classes** as in HYPOTHESES.md.
- Inconclusive results are reported with their CI width and the number of pipelines that would be needed (from the observed SD).

### 0.3 Data pools

New seeds, checked absent from the repository on 2026-12-25:
- **dev2 = 5_550_917**: development and every Study 2 decision.
- **confirm2 = 8_812_043**: opened **once per stage**, after that stage's decision record is committed and pushed; every opening logged.
- **det2 = 6_021_337**: ≥ 512 contexts with a fully determined future (rejection sampling), for oracle and equivalence-class analyses.
- **mcal2 = 4_407_719**: degraded-video metric validation (simulator only).

These are added to `tools/splits.py` through a new `open_confirm(stage)` that works like `open_final`.

**Study 1's dev pool** is retained only for continuity checks of Study 1 checkpoints.

**Study 1's final pool stays sealed.** Study 2 neither builds nor opens it. Whether it is ever used is a separate reviewer decision.

**Training data:** fresh `Source` streams with seeds disjoint from Study 1's (30_000 + 1000·seed for tokenizers, 40_000 + 1000·seed for generators), using MNIST train glyphs. Evaluation uses MNIST test glyphs, as in Study 1.

### 0.4 Claim gates: what must hold before a statement goes in a paper

1. ≥ 3 pipelines.
2. confirm2, opened once.
3. Holm-adjusted CIs.
4. The strongest residual baseline (A_T or A_ovr, chosen by the screen) and the strongest published-style learned-query baseline (B_flex or B_flat) at equal tokens. Compute is matched, or the difference in compute is reported.
5. Measured latency.
6. H0 metric validity in the relevant range.
7. Generalization beyond two digits (simulator v2) for any claim about video in general.

### 0.5 Accounting and safeguards

These carry over from Study 1 and are extended in ARCHITECTURE.md §7:
- **Ledger:** the union of job intervals; failed and crashed attempts count (`SUPERVISE_GPU=1`).
- **Plan cap:** the 12 / 36 / 72 h plan is a hard cap, enforced by `BudgetExceeded`.
- **Per-job limits:** wall clock 1.5× the estimate, with a clean exit at the next checkpoint; memory cap 0.30 for training, 0.35 for evaluation; free-memory check before launch.
- **At most 3 concurrent GPU jobs, and other users' processes are never touched.**
- Resumable checkpoints every 1,000 steps with RNG and simulator state. The resume-equivalence test is re-run for every new training script.
- **Push after every change**, as in Study 1.

**Stop conditions** that halt the scheduler and wait for the reviewer:
- the plan cap is reached;
- a stage's technical gate fails twice;
- an unexpected pool access;
- any result that would require changing a preregistered threshold.

### 0.6 Reporting

Every stage writes `results/s2/<stage>.json`, and its decision is recorded in `study2/PROGRESS_S2.md` before the next dependent stage starts. Results are reported in five separate sections: supported, equivalent, harmful, inconclusive, and technical failures.

## 1. Stages, ordered by information per GPU-hour

Timings are union GPU-hours with up to 3 jobs packed. "Peak memory" is a per-process estimate; S2-0b measures it.

### S2-0. Technical sanity (CPU first; GPU ≈ 0.35 h)

| part | what | GPU |
|---|---|---|
| 0a metric validity (H0) | degrade mcal2 simulator videos (Gaussian blur σ ∈ {0.5, 1, 1.5, 2, 3}, ghosting, glyph interpolation towards another digit α ∈ {0.2…0.8}, position jitter, frozen frames, erasure); with known positions, measure locator error and ILL / IDN false-alarm and miss rates per type and strength; calibrate each degradation's strength against the A3 sharpness / motion ratios | CPU (under supervise, resumable) |
| 0b profiling | latency at batch 1 / 16 / 256 and peak memory for encode, decode, decode with dropped slots skipped, generator pass (full and truncated sequence), each sampler, each tokenizer arm (untrained weights suffice for timing) | 0.15 h |
| 0c pools | build dev2, det2, mcal2 (CPU); assert that final and confirm2 are not built | CPU |
| 0d code | `tok2.py` reproduces A and B (identical outputs for Study 1 weights); `samplers2.py` controlled pair (hash-identical seeds, positions, calls); resume tests for the new scripts; 200-step smoke runs of every new arm with a ledger entry | 0.2 h |
| 0e simulator v2 | build `simcoupled2.py` + tests (collision legality, occlusion, appearance events, chi² checks as in Study 1); not used until S2-6 | CPU |

- **Success:** all tests pass, and every metric has a documented valid range.
- **Failure:** fix and re-test. If a metric is invalid in the range generators occupy, the reviewer decides whether to replace it before S2-2.
- **Dependencies:** none. Everything else depends on 0c and 0d; claims depend on 0a.

### S2-1. Checkpoint-reuse tests: revision, repair capability, headroom (GPU ≈ 0.75 h)

Uses Study 1's A and B tokenizers and generators; no training.

- **Questions.**
  - (i) Does upward feedback help when everything else is equal (H9)?
  - (ii) Do finer levels carry corrective information about wrong coarse codes, by a valid test (ARCHITECTURE.md §4.3)?
  - (iii) How well do the existing generators repair corrupted coarse plans (§4.4; zero-training H8 precursor)?
  - (iv) What is the best-of-N validity headroom (N = 2, 4, 16), and what is the depth oracle against its noise control on dev2 (H10)?
- **Implementation.** The controlled pair with R ∈ {4, 8} and fine sets "full" and "eighth"; CI_fine with equivalence-class targets on det2; repair curve with ρ ∈ {0, 0.1, 0.25, 0.5} × {self-generated, random} coarse errors; best-of-N from 16 samples per context (contexts 0–255).
- **Baselines.** fwd1, fwd2 and blind16 as in Study 1 (continuity).
- **Data.** dev2 (2,048 contexts; 256 × 16 for COV) and det2.
- **Metrics.** ILL, IDN, DET, COV, FVD; per-round changes; CI_fine with CI; repair-curve slopes.
- **Expected.** (i) equivalent; (ii) CI_fine ≈ 0; (iii) B flatter than A; (iv) best-of-2 ≈ −0.19 ILL; depth oracle below the noise control.
- **Alternative explanations to check.** Mask out-of-distribution effects: report the training frequency of each mask family. The fine set "eighth" leaves fine codes inconsistent with revised coarse codes, and "full" fixes that.
- **Success and failure.** By HYPOTHESES.md H9 and H10. The repair curve is descriptive here.
- **Peak memory:** ≤ 5 GB.
- **Dependencies:** 0b, 0c, 0d.
- **Next.**
  - H9 supported, or CI_fine > 0 on wrong codes → schedule S2-5 (72-h plan only).
  - Otherwise upward revision is closed for Study 2, and the S2-5 budget goes to S2-6.
  - The repair curve sets the ρ range for S2-4.

### S2-3a. Natural-error characterization at scale (GPU ≈ 0.1 h, + 0.02 h per new arm)

- **Question.** H6: do coarse errors accumulate in additive hierarchies and not in override ones? Which levels hold the consequential errors? How do natural errors differ from random ones?
- **Implementation.** A2 on det2 (≥ 512 contexts). Added for each level:
  - ILL and IDN;
  - spatial / temporal error correlation (co-error ratio of grid neighbours for A; of initialization cells for B);
  - cross-level co-occurrence;
  - top-k confusion analysis: whether the generator's top-5 alternatives decode within tolerance of each other.
- **Data.** det2.
- **Metrics.** As in AUDIT F7, plus the above.
- **Expected.** Replicates F7.
- **Success:** H6.
- **Failure:** if F7 does not replicate, revise C1's premise and prioritize C2 and T1.
- **Peak memory:** ≤ 4 GB.
- **Dependencies:** 0c.
- **Next.** Feeds the error model for S2-3b (rates per level) and S2-4.

### S2-3b. Consequence-aligned decoder adaptation, M1 (GPU ≈ 1.3 h)

- **Question.** H7.
- **Implementation.** ARCHITECTURE.md §3.1: six variants on B (clean, rand, nbr, paired, unpaired, set) and two on A (clean, set). Codes and generators are frozen (Study 1). 5,000 steps each. Generated code sets are cached once per generator.
- **Baselines.** D_0 (Study 1 decoder) and the five controls.
- **Data.** Training contexts from a fresh stream (seed 41_000) with K = 8 valid futures each; evaluation on dev2.
- **Metrics.** Primary ILL, IDN, DET, COV. Secondary: FVD, clean-reconstruction PSNR, distinguishability, edit EFF on held-out pairs, sharpness. A second generator seed (from S2-2's B_ref240) is used for the transfer check.
- **Expected.** M1-set > M1-clean on ILL; uncertain against M1-paired; M1-rand roughly equal to M1-clean.
- **Alternative explanations.** Compute: covered by M1-clean. Snapping: the guards in §3.1.
- **Success and failure.** H7.
- **Peak memory:** ≤ 5 GB.
- **Dependencies:** 0c, 0d (uses a second generator seed from S2-2 when available).
- **Next.**
  - Supported → in the 36-h plan, apply M1-set to the confirmed T1 arms (cheap). In the 72-h plan, M3 + decoder swap (S2-8).
  - Rejected → C2 is dropped as a contribution, and the best M1 variant is kept only as a practical decoder.

### S2-2. Attribution screen (GPU ≈ 7.95 h)

- **Questions.** H1 (2×2 composition × aggregation), H2 (temporal handicap), H3 (hierarchy itself), H4 (context encoder), plus a generator-seed variance estimate.
- **Implementation.** Arms A_T, A_ovr, B_res and B_flat (ARCHITECTURE.md §2.2): tokenizer 400k videos each (B_res 1.25× steps' FLOPs, reported). Generators use a 240k-video schedule (cosine ending at 240k); Study 1's ordering held at 240k. Reference generators A_ref240 and B_ref240 are trained on Study 1's tokenizers with a new generator seed. Plus B_ctxA240. Each gets the fwd-core evaluation (fwd1, fwd2, 84-token prefix, ceilings, COV, FVD, sharpness, motion, S2-3a substitution).
- **Baselines.** A_ref240 and B_ref240 (same schedule).
- **Data.** Training streams 30_000+; dev2.
- **Metrics.** All of ARCHITECTURE.md §2.3.
- **Expected.** Composition and temporal grid carry most of the gap; B_flat is worse at 84 tokens and uncertain at full; the context effect is small.
- **Alternative explanations.** A shortened schedule changes the ordering: check that the Study 1 A-vs-B ordering is reproduced by A_ref240 vs B_ref240. Tokenizer collapse in new arms is a technical failure; it is retried once with the Study 1 E0 fixes, then recorded.
- **Success and failure.** Per H1–H4 as screens.
- **Peak memory:** ≤ 6 GB per job.
- **Dependencies:** 0d.
- **Next.** Selects the two arms for S2-2C:
  - (a) the strongest residual baseline (A_T if H2 is supported, else A_ovr or A);
  - (b) the most informative ablation (B_res if H1 is supported, else B_flat).
  - If H4 is rejected, every later generator uses a shared context encoder.

### S2-2C. Attribution confirmation (GPU ≈ 17.8 h; 36-h and 72-h plans)

- **Question.** Principal H1 / H3 and B vs the strongest residual baseline, with 3 pipelines at the full recipe (tokenizer 400k, generator 480k).
- **Arms.**
  - A and B: Study 1 seed 0 plus 2 new pipelines each.
  - Two arms selected by S2-2: their screen tokenizer gets a new 480k generator, plus 2 new pipelines each.
- **Data.** dev2 for analysis; **confirm2 opened once** after the decision record.
- **Metrics.** All of ARCHITECTURE.md §2.3, plus the full sampler set for the seed-0 pipelines.
- **Success and failure.** H1 / H3 as principal hypotheses.
- **Peak memory:** ≤ 6 GB.
- **Dependencies:** S2-2.
- **Next.** Defines the representation for S2-4C and S2-6.

### S2-4. Repair training, M2 (GPU ≈ 6.25 h; 36-h plan)

- **Question.** H8.
- **Arms**, on Study 1's tokenizers, 1 pipeline each, 480k + 15% compute:
  - B+rep (p_rep 0.15);
  - B+rep (p_rep 0.3);
  - B compute control (552k videos, Study 1 recipe);
  - A+BSC (p_rep 0.3, re-quantized targets);
  - A compute control.
- **Data.** Training streams; dev2.
- **Metrics.** Primary ILL, IDN, DET, COV. Also the repair curve (S2-1 protocol), coarse reliance, the 84-token prefix, and FVD.
- **Expected.** B+rep > B compute control on ILL or IDN; A+BSC improves A less, and its repair curve is steeper.
- **Alternative explanations.** Compute (controls). Lagged-model sampling acts as data augmentation rather than repair: checked by a random-corruption repair variant if the budget allows (72-h plan).
- **Success and failure.** H8 (screen level here).
- **Peak memory:** ≤ 5 GB.
- **Dependencies:** S2-1 (ρ range), 0d.
- **Next.**
  - Supported → S2-4C. Apply repair to the override arm confirmed in S2-2C.
  - Rejected → C1 falls back to an analysis contribution (H1 / H6).

### S2-4C. Repair confirmation (GPU ≈ 6.25 h; 72-h plan)

The best B+rep, A+BSC (or A_T+BSC), and the override arm from S2-2C with repair, on the S2-2C tokenizer seeds: 3 pipelines each, compute controls included. confirm2 is opened once.

### S2-5. Outcome-trained upward revision (GPU ≈ 4 h; 72-h plan, conditional)

- **Gated** by S2-1 (H9 supported, or CI_fine > 0 on wrong codes) **and** by critic AUROC ≥ 0.7 on held-out dev2 drafts (critic training ≈ 0.3 h counts against this stage).
- **Design:** ARCHITECTURE.md §4.6.
- **Baselines:** best-of-N and blind resampling at equal calls.
- **If not gated in,** the 4 h go to S2-6.

### S2-6. Generalization to simulator v2 (GPU ≈ 11.7 h; 72-h plan)

- **Question.** H11.
- **Arms.** The strongest residual baseline, B (or the S2-2C override winner), and B+repair (with the M1-set decoder, if H7 was supported): 2 pipelines each, full recipe.
- **Data.** v2 train / dev3 / confirm3; held-out digit counts (4).
- **Metrics.** As before, plus occlusion-identity persistence and appearance-event legality.
- **Success and failure.** H11. If H11 is supported, a BAIR proposal (dataset approval needed) is prepared, not run.

### S2-7. Long training (GPU ≈ 5.8 h; 72-h plan)

H12: A and B at 1.44M videos, 1 pipeline each, with an end-of-schedule evaluation and the 480k / 960k intermediate checkpoints. If the gap closes (H12 rejected), the paper's claim becomes sample efficiency.

### S2-8. Representation-level consequence training, M3, plus the decoder-swap test (GPU ≈ 4.5 h; 72-h plan, conditional on H7)

ARCHITECTURE.md §3.2: one variant (set targets, Gumbel-relaxed level-3 errors), its EOSTok-APR-style and LARP-style controls at reduced scope (1 pipeline), and the decoder-swap test. This is the only stage that can show C2 to be *representational*.

## 2. The three compute plans

Stage costs and contingency are in COMPUTE.md.

### Plan 12 (≈ 12 GPU-h): overnight

1. S2-0 (CPU parts first, then 0.35 h GPU).
2. S2-1 (0.75 h).
3. S2-3a (0.1 h).
4. S2-3b (1.3 h).
5. S2-2 screen (7.95 h).
6. Contingency 1.55 h.

**Answers:** H0, H2, H4, H6, H7 (screen level), H9 and H10, the H1 / H3 screens, and the generator-seed variance.

**Packing.** The S2-2 tokenizers (4 long jobs) start first, at most 3 at a time. The short S2-1 / S2-3a / S2-3b jobs fill the free slot.

**Stop point.** The plan cap, then a report for the reviewer.

### Plan 36 (≈ 36 GPU-h)

Plan 12 plus S2-2C (17.8 h) and S2-4 (6.25 h).

**Answers:** principal H1 / H3 with 3 pipelines on confirm2; H8 at screen level; H7 transfer to the confirmed arms.

**This is the minimum plan that supports a paper claim** about attribution. It does not support claims about repair or generalization.

### Plan 72 (≈ 72 GPU-h)

Plan 36 plus:
- S2-4C (6.25 h);
- S2-7 (5.8 h);
- S2-5 or its reallocation (4 h);
- S2-8 (4.5 h, conditional on H7);
- S2-6 (11.7 h);
- contingency (about 5.25 h, including plan 12's 1.55 h).

**Answers:** principal H8, H11, H12; C2 representational or not; C3 gated.

**This plan supports** the full paper outline in NOVELTY.md §4 except BAIR. BAIR needs a dataset approval and is proposed as the next study.

## 3. What each experiment changes

| experiment | if positive | if negative |
|---|---|---|
| S2-0a | metrics usable as primary | restrict the metrics; possibly reviewer decision before S2-2 |
| S2-1 controlled revision | build S2-5 | close upward revision for Study 2 (not rejected in general) |
| S2-1 repair curve | ρ range for S2-4; B repairs without training → C1 premise | if A and B are equally fragile, C1's premise is weak |
| S2-3a | mechanism for C1 | C1 premise revised; C2 and T1 prioritized |
| S2-3b | C2 alive → S2-8 | C2 dropped as a contribution |
| S2-2 / S2-2C | which differences matter → the representation used from here on | if B's gain is capacity or temporal grid, the "hierarchy" claim is dropped |
| S2-4 / S2-4C | C1 central | C1 reduced to analysis |
| S2-6 | BAIR proposal | scope limited to non-interacting dynamics |
| S2-7 | asymptotic claim | sample-efficiency claim |
