# Study 3, Phase 5: experimental rigor and generalization

## 5.1 Independent seeds
- **A seed is the full independent replicate:** tokenizer initialization **and** tokenizer data stream
  (Source(10_000 + s)), generator initialization **and** generator stream (Source(1000 · (40 + s))), and mask draws.
  Study 2 varied none of these.
- **Every principal claim needs ≥ 2 independent seeds per arm.** The A vs A_ovr replication and the DRP primary
  comparison use 3.
- A claim supported on one seed and not the other is reported as **not replicated**, never averaged into support.
- Seed variance is reported as its own result: per-arm SD across seeds, next to within-run CIs.

## 5.2 The tokenizer-gate ambiguity, resolved prospectively (implemented in `gates.py`, tested in `tests/test_gates.py`)

**G1, codebook usage.**
- **Draw protocol:** dev2 videos 0–2,047; deterministic argmin encoding; every token position counted. That is
  8,192 / 32,768 / 131,072 / 524,288 draws per level 0–3.
- The gate refuses (as a protocol error) any measurement with fewer than 8 V = 8,192 draws per level. That would have
  refused Study 2's 256-video training-eval protocol.
- **Thresholds:** live codes ≥ V/2 = 512 **and** Miller–Madow perplexity ≥ V/8 = 128 per level.
- **Finite-sample justification** (`occupancy_table()`, exact expectations):

| usage law (V = 1,024) | E[distinct] at 1,024 draws | at 8,192 | at 32,768 | perplexity |
|---|---|---|---|---|
| uniform | 647.5 ± 10.0 | 1,023.7 ± 0.6 | 1,024.0 | 1,024 |
| Zipf 0.5 | 577.6 ± 10.9 | 1,018.9 ± 2.2 | 1,024.0 | 805 |
| Zipf 1.0 (healthy, heavy-tailed) | 341.1 ± 11.2 | 885.7 ± 10.0 | 1,021.6 | 182 |
| Zipf 1.5 (concentrated) | 120.3 | 384.5 ± 12.0 | 702.9 | 18.6 |
| half collapsed (512 live, uniform) | 442.8 | 512.0 | 512.0 | 512 |

**Why these thresholds:**
- At ≥ 8 V draws, the distinct count estimates the number of live codes to within about 1% for any code with
  p ≥ 1/(8 V).
- "≥ V/2 live" detects collapse of half the codebook or more. "Perplexity ≥ V/8" detects concentration (Zipf 1.5 fails
  and Zipf 1.0 passes).
- Study 2's literal "≥ 900 at 256 videos" was unreachable even for a perfectly uniform codebook (647.5).
- G1 is a **collapse detector, not a usage grade.** Usage is otherwise reported descriptively.

**G2, reconstruction is two different requirements, kept apart:**
1. **Minimum-quality gate (validity):**
   - full-code PSNR ≥ 20.0 dB on dev2 (2.0 dB below the weakest Study 1 / 2 tokenizer, A, 21.99);
   - every prefix the arm claims to decode beats the mean-video PSNR by ≥ 1 dB;
   - **one-sided** "not worse than the parent by more than 1.5 dB". Being *better* than the parent is never a failure,
     which resolves Study 2 §3.5's reading.
2. **Reconstruction matching (comparability) is not a gate.**
   - Arms differ in PSNR by design (Study 2: −0.0 to +3.0 dB).
   - Comparisons report ΔPSNR and the PSNR-adjusted effect (MECHANISM.md §2.4). Matched-PSNR sensitivity analyses use
     the 60k / 120k checkpoints where they bracket the comparator.

**G3, near-chance generator flag.**
- Calibrated on Study 2: the margin of 0.75 nats flags B_res only.
- Not an exclusion. Flagged runs are retried once and then kept as a property of the arm.

**G5, mask exposure.**
- Every probe mask has exact training probability ≥ 10⁻³, or is listed as explicitly trained.
- The D1 "masked" pass 2 (10⁻⁷³) would be refused.

**G6, latent usage.**
- For latent-control generators: swap KL ≥ 0.05 nats and between-S event share ≥ 0.2.
- The naive-noise negative control must give < 0.01 nats.

**G7, readout validity.** Bounce-outcome readout ≥ 0.90 and identity ≥ 0.95 on tokenizer reconstructions.

**Before training, every gate is implemented and unit-tested:** 12 tests pass. Results:
[gate_tests.json](../results/s3/phase0/gate_tests.json).

**Gate failures are reported as technical failures with the run's numbers, never as evidence.**

The remaining Study 2 machinery is reused unchanged:
- resume equivalence (`tests/test_resume_repro.py` method), GPU ledger, crash supervisor;
- sealed pools (`tools/splits.py`).

## 5.3 Pools
- **Sealed and untouched:** Study 1 final, Study 2 confirm2.
- **New sealed pool confirm3:**
  - seed drawn at approval, recorded in `tools/splits.py` behind an `open_confirm3(stage)` guard with an opening log;
  - opened **once per principal claim** after the claim's decision record is committed and pushed.
- **dev2 / det2:** development and every decision.
- **dev3-ev:** a new development pool with bounce annotations (MECHANISM.md §3.4.1).
- **mcal2:** metric validation only.

## 5.4 Conditional generalization stage A: harder interacting-object simulator (`simcoupled3`, to be written)
- **Entered only if** the primary branch of the decision tree is reached: H3-1 supported, and DRP or A_ovr supported
  in Phase 4.
- **World:** 3 objects (MNIST glyphs, 24 × 24, on 64 × 64), walls as now, plus **object–object elastic collisions**.
  - The collision outcome has a stochastic component drawn from the per-video noise table: a tangential impulse from a
    uniform law over 5 values, and restitution from {0.8, 1.0}.
  - A video is still a deterministic function of (context, U), so event variables are known exactly.
  - Occlusion by fixed depth order.
  - Events: wall bounces (as now) and pairwise collisions (pair identity, outcome class).
- **What it tests:**
  - whether "decision in D, realization in R" holds when events **interact**: one collision changes another object's
    later events;
  - whether the variance decomposition separates the collision decision from appearance.
- **Arms:** A_ovr, R-pub, DRP (best Phase 4 configuration), G-LAT. One tokenizer seed + two generator seeds in the 72 h
  tier; a second tokenizer seed only in a later approved budget.
- **New gate G7-3:** collision-event readout ≥ 0.85 on reconstructions.

## 5.5 Conditional generalization stage B: real video (**requires separate approval before any download**)
Nothing is downloaded, and no dataset is chosen, until the reviewer approves.

**Candidates (licences and sizes to be checked at approval time):**
1. **CLEVRER** (rendered, real-physics-like; collision-event annotations). The intermediate step: event labels exist,
   so the variance decomposition and calibration remain partly measurable.
2. **BAIR robot pushing** (real; 64 × 64; the standard stochastic video-prediction benchmark). No event labels.
3. **Something-Something v2 / Kinetics-600 subset**: larger and more varied. Only if 1–2 succeed. Licence review needed.

**Protocol:**
- The same token budget per clip is scaled to the dataset's frame size.
- Tokenizers: A_ovr, R-pub, DRP.
- Metrics:
  - FVD, and best-of-K and mean-of-K distance to ground truth (the SVG convention);
  - diversity, per-context sample spread;
  - for CLEVRER, event calibration.
- Without event labels, the "decision" analysis uses a proxy: k-means clusters of tracked object or gripper
  trajectories as event classes. It is validated on CLEVRER, where true labels exist, before it is used on BAIR.

**Budget:** a separate request. This stage is not inside the 12 / 36 / 72 h plans.

## 5.6 Statistics (applies to every stage)
- **Paired designs:** identical contexts and keyed noise across arms.
- **Hierarchical bootstrap:** resample seeds, then contexts, 10,000 draws.
- **Holm step-down within each preregistered family.**
- **Classification:** supported / equivalent / harmful / inconclusive with MES and equivalence margins fixed in
  PREREG_DRAFT.md before any Study 3 training.
- **Missingness:** every metric reports n, the contexts excluded and why (e.g., undeterminable IDN). No imputation.
- **Crash safety:** CPU scoring stays chunked and resumable (Study 2's `score_chunked`), with a completeness audit
  (array lengths, NaN counts, spot re-scores) before analysis.
- **Exploratory analyses** are labelled post hoc, and no preregistered verdict is changed after results are seen.
