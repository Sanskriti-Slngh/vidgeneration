# Pilot settings, recorded before training (2026-12-21)

The design is `../DESIGN.md` (v2, approved). Every numeric setting is in `../config.py`. Code and file hashes are in `SETTINGS_hashes.txt`. Technical validation results are in `p0_validation.json` and `p1_profile.json`, both written before training.

## 1. Your decisions and amendment, as applied
- **Concept:** the explicit 12-value concept. One revision point, after L2.
- **Stop rule:** stop if the layout fails to follow a revised concept (G5 fails). No full re-noising without your approval.
- **Paired correction outcomes:** recovering the original concept is kept separate from producing a physically valid alternative. Each edited or naturally incorrect slot ends in exactly one class:

| class | meaning |
|---|---|
| **recovered** | passes K1–K5 and is within tolerance of the pre-edit concept (injected cases only) |
| **valid alternative** | passes K1–K5 but differs from the original beyond tolerance. Not counted as an error |
| **still injected** | within tolerance of the edited concept (injected cases only) |
| **invalid** | fails K1–K5 |

  For slots that were correct at the decision point:
  - **corrupted** means the slot ends invalid;
  - **changed to a valid alternative** is reported separately, not as corruption.

  For natural errors there is no original, so **corrected** means the slot ends valid.
- **The main experiment uses only model-generated states.**
  - The natural paired test uses the model's own state D.
  - The injected and reverse tests edit model-generated states.
  - No method ever sees ground truth.
- **Diagnostics are reported separately and use generator data:**
  - the oracle-L3 schedule, with a generator-sampled valid concept;
  - G4, which uses validation layouts.

## 2. Changes from the DESIGN v2 text, made before training (all found by P0 tests)

| # | change | reason |
|---|---|---|
| 1 | Condition tokens never attend to L2/L1, in either mode | The unit test found a leak: condition tokens read L2/L1 and passed that information to L3 in the next layer, so `L3_BLIND` was not blind. After the fix, the L3 output is bit-identical (CPU fp32, CPU math kernel, GPU fp16) when L2/L1 and their noise levels change |
| 2 | Blocks rendered with exact analytic coverage (product of 1-D overlaps); balls keep 4x4 supersampling | Supersampling put block positions on a 0.25 px grid, which made gravity unidentifiable for 2–3-frame falls. Clean blocks failed the free-fall check |
| 3 | Readability R = (R1) re-render residual ≤ τ_R in ≥ 15/16 frames; (R2) every detected object's area within 0.6–1.4× nominal; (R3) ≤ 3 unexplained palette pixels per frame. "Each object detected in ≥ 15/16 frames" is **not** part of R | Keeping it would label a vanished object "unreadable" instead of a physics failure. That contradicts the design's own corruption table, where disappearance is caught by P |
| 4 | τ_R rule: τ_R = √(q99(clean + mild residuals) × q01(severe-corruption residuals)) on seed A. Result: **τ_R = 0.001943** | A fixed rule, not a sweep |
| 5 | Tracker rules fixed during development on seed A and development seeds 11/12, before seed B was run | |
| | – impact / bounce: first frame from which the object rises again (h ≤ 3 px) or touches the floor; bounce = later maximum ≥ 1.2 px | the first rule missed impacts between frames |
| | – hover: 3 consecutive frames with h > 2 px and \|Δh\| < 0.2 after motion starts | 1 px wrongly flagged two small bounces straddling an impact |
| | – trajectory fit grid: t_r step 0.125, g step 0.1, e step 0.05, top 16, 2 refinements | |
| 6 | P is **undetermined** if a requested object never appears in full and nothing else fails (C fails in that case) | |
| 7 | Condition = 7 fields + a constant 1 (8 dims). Slot = lane (slot 0 left, slot 1 right) | |
| 8 | Oracle diagnostic = 18 calls (no L3 generation). Sampling uses EMA weights. G1 uses the raw model's validation loss | |

## 3. Technical validation before training

**P0 (`p0_validation.json`): PASS.**
- **Unit tests:**
  - patchify / unpatchify are exact inverses;
  - the simulator matches an independent event-driven reference (max error 1.8e-6 px);
  - renderer areas are correct (ball 28.31, block 36.00);
  - all 2,000 generator concepts pass K1–K5;
  - blind isolation is bit-identical.
- **Tracker, held-out seed B:**
  - clean 1,000/1,000 pass all checks;
  - each of the 14 corruption types is detected by its intended check in ≥ 95% of clips;
  - each mild degradation type is flagged in ≤ 5% of clips;
  - position error is at most 0.07 px;
  - event-time errors are within 0.5 frame.

**P1 (`p1_profile.json`).**
- Training at batch 64: 0.146 s per step, peak 2.9 GiB. The blind mask adds 0.07% time. No non-finite values.
- One sampling call at batch 256 takes 0.146 s.
- **Planned training steps: 10,247** (25 min). Hard stop at 28 min.
- Model size: 2,339,116 parameters.

**GPU time so far:** about 5 min (P0 development and validation runs, P1).

## 4. Pilot evaluation protocol (P3)

**Data and weights**
- 512 test conditions (seed 2002), one noise set per condition, shared by all schedules.
- EMA weights of the final checkpoint.

**Schedules**
- Ordinary generation: cascade, revise, blind, joint, as specified in DESIGN §7.2.
- Diagnostic: oracle-L3.
- Cascade, revise and blind share calls 1–12, so they branch from the identical state D.

**Reported per schedule**
- R, C, P (valid / false / undetermined), E (and its parts), success = R ∧ C ∧ P ∧ E, and failure reasons.
- K-validity of the final concept.
- Level agreement over the fields pres, cat, x, h0, t_r, e, t_imp, t_rest, using the §3 tolerances (x 0.5 px, h0 1 px, t_r 0.5, e 0.05, times 0.5 frame):
  - final L3 vs the L2 fit;
  - final L3 vs the video fit.

**Paired test, natural (from D)**
- Methods: cascade, revise, blind, and joint from D (L3 and L2 re-noised to 0.5 with ε3′ and ε2′, then 12 joint calls).
- **Groups:**
  - (a) slots incorrect by K1–K5 at D;
  - (b) slots correct by K but disagreeing with the L2 fit at D.
- **Measures:** corrected, corrupted, changed to a valid alternative, and paired final success against the cascade.

**Paired test, injected** (100 states each, base = D slots that are K-correct and agree with the L2 fit)
- **I3:** h0 ± 3 px, staying in [8, 16].
- **I4:** t_r ± 1.5 frames, staying in [0, 2].
- **I5:** ball restitution moved to the other end of [0.40, 0.55].
- t_impact and t_rest are recomputed, so the edited concept stays internally valid.
- Outcome classes as in §1. Unedited slots are checked for corruption.

**Reverse injection** (100 ball slots: 50 teleports of +3 px in frames 6–8, 50 bounce removals)
- Bounce removal sets the L2 frames from the fitted impact onward to the last frame's mask.
- Concept outcome: unchanged / valid alternative / invalid (= corrupted). Plus final success.

**Statistics**
- Paired bootstrap 95% intervals (10,000 resamples) for the success differences: revise − cascade, revise − blind, joint − cascade.
- Pilot only. H1 and H2 need 3 seeds and 2,000 conditions and are **not** tested here.

## 5. Go / no-go checks (as approved)

| check | requirement |
|---|---|
| G1 | final raw validation loss ≤ 50% of step 0, for each of L3, L2 and L1 |
| G2 | ≥ 80% of cascade samples readable |
| G3 | cascade success ≤ 90% |
| G4 | diagnostic, on validation scenes with ground-truth L2, at σ3 = 0.5, σ2 = 0, σ1 = 1, EMA weights: L3 x0-prediction MSE with `FULL` ≤ 0.5 × with `L3_BLIND`; and `L3_BLIND` within 10% of `FULL` with L2 at σ2 = 1 |
| G5 | injected I3–I5 after revise: final L2 fit agrees with final L3 on ≥ 80% of fields of present slots. **If this fails, stop.** Blind is reported alongside |
| G6 | origin of cascade failures: (a) concept incorrect at D; (b) concept correct but D's L2 disagrees with it or its fit fails the physics checks (rms > 0.35 or g outside ±20%); (c) otherwise. Reported, no threshold |
