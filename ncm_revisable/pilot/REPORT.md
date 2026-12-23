# Drop-world pilot (P0–P3): result is NO-GO

Run 2026-12-21: one training seed, 512 test conditions. Settings were recorded and hashed before training (`SETTINGS.md`, `SETTINGS_hashes.txt`). Raw results are in `p3_results.json`, `train_log.jsonl` and `p0_validation.json`. All checkpoints are in `checkpoints/`.

## 1. Summary
- **The technical pipeline validated.**
  - Tracker: passed on clean and corrupted videos (held-out seed B).
  - Blind isolation: bit-identical.
  - Call counts: exactly as specified.
  - No non-finite values; peak memory 3.2 GiB.
- **The trained model did not learn the dependence between levels:**
  - **Pixels (L1) ignore the layout (L2).** Generating pixels from the true layout or from an empty layout changes them by 0.007 on average (range −1 to 1). Generated objects cover about 3 px per frame, against about 32 px in the data.
  - **The layout (L2) largely ignores the concept (L3).** At the decision point D, the layout's fitted concept agrees with L3 on only 34% of fields.
- **As a result, 0 of 512 videos are readable in every schedule, including the oracle diagnostic.** Physical validity is therefore undetermined everywhere, and success is 0% everywhere. **The pilot cannot say anything about revision.**
- **The stop rule (your decision 4) applies.** The layout does not follow the concept even in ordinary generation, and G5 could not be measured: no decision-point state had a layout that agreed with its concept, so the injected and reverse tests had no eligible states.
- **Nothing was tuned or retrained after seeing these results.**

## 2. Go / no-go checks

| check | requirement | result | |
|---|---|---|---|
| G1 learning | final validation loss ≤ 50% of step 0, per level | L3 6.8%, L2 3.3%, L1 3.7% | pass, but misleading (§4) |
| G2 readability | ≥ 80% of cascade videos readable | **0 / 512** | **fail** |
| G3 headroom | cascade success ≤ 90% | 0 / 512 | pass (trivially) |
| G4 feedback information | L3 error with feedback ≤ 0.5 × blind; blind ≈ L2-as-noise within 10% | 0.0236 vs 0.0376 (ratio **0.63**); blind 0.0376 vs L2-as-noise 0.0377 (0.4%) | **fail** (the mask itself works) |
| G5 layout follows concept | ≥ 80% field agreement after injected edits | **not measurable**: 0 eligible base states. Ordinary generation: 34–38% agreement | **fail → stop** |
| G6 origin of cascade failures | reported | 7 concept incorrect at D; 505 concept correct but the layout inconsistent with it; 0 at L1 only | |

## 3. Results per schedule (512 test conditions, 24 calls each; oracle 18 calls)

| schedule | readable | matches prompt | physically valid / invalid / undetermined | events complete (fall · impact · bounce · rest) | success | final concepts valid (slots) | concept ↔ layout field agreement |
|---|---|---|---|---|---|---|---|
| cascade | 0 | 0 | 0 / 0 / 512 | 0 (0 · 0 · 0 · 0) | 0 | 1016 / 1024 | 0.34 |
| revise | 0 | 0 | 0 / 0 / 512 | 0 | 0 | 1019 / 1024 | 0.38 |
| blind revise | 0 | 0 | 0 / 0 / 512 | 0 | 0 | 1020 / 1024 | 0.35 |
| joint | 0 | 0 | 0 / 0 / 512 | 0 | 0 | 995 / 1024 | 0.37 |
| joint from D | 0 | 0 | 0 / 0 / 512 | 0 | 0 | 997 / 1024 | 0.37 |
| oracle-L3 (diagnostic) | 0 | 0 | 0 / 0 / 512 | 0 | 0 | — | — |

- **Why readability fails:** every clip has more than 3 stray palette-coloured pixels per frame, and 60–98% also fail the re-render residual check.
- **Physics is undetermined because of R:** P is only judged on readable clips. The object-level checks that ran anyway still flagged disappearance and appearance in 52–221 clips per schedule.
- **Events:** no object is tracked in enough frames to show a fall.
- **Paired success differences** (revise − cascade, revise − blind, joint − cascade): all 0.0, interval [0, 0]. This is uninformative because success is 0 everywhere.

## 4. Paired correction (natural errors, from the shared state D)

**State D.** 8 of 1,024 concept slots were incorrect (K5 internal inconsistency: 7; support: 1). 754 slots were concept-correct but disagreed with their own layout.

| from D (12 calls) | incorrect concepts corrected | correct concepts corrupted | correct concepts changed to a valid alternative | unchanged |
|---|---|---|---|---|
| cascade (no change) | 0 / 8 | 0 / 1016 | 0 | 1016 |
| revise | 7 / 8 | 4 / 1016 | 688 | 324 |
| blind revise | 7 / 8 | 3 / 1016 | 676 | 337 |
| joint from D | 6 / 8 | 25 / 1016 | 676 | 315 |

**Reading this table, with a caution:**
- **Revise and blind behave almost identically.** That fits G4: the concept level gains little from the layout, and the layout carries little concept information anyway.
- **The 7 corrected concepts are fixed by re-noising and denoising again, not by feedback.** Blind revision fixes the same 7.
- **About two thirds of correct concepts are replaced by a different valid concept** in both cases. Per your amendment, this is not counted as an error. But it shows that re-noising to 0.5 mostly re-samples the free concept variables (h0, t_r, e).
- **Final motion improvement cannot be judged:** success is 0 in every case.

**Injected and reverse injections: not run (0 eligible states).** Both use base states whose layout agrees with their concept, and there were none.

## 5. Why the model failed (diagnosis after seeing results; nothing was changed)
- **The loss rewarded the background.**
  - The L1 loss is a mean over pixels, and objects cover about 6% of them.
  - On the noisy-pixel input at σ = 0.5, the model reconstructs object pixels only partly (error 0.120, against 0.471 for predicting the background), and background pixels almost exactly (0.0026).
  - From pure noise, nothing tells it where the objects are, because it does not read L2.
  - So the 3–4% loss ratios in G1 reflect background reconstruction, not a model that generates scenes.
- **The diagnostic sheet** (`eval/diag_gt_vs_cascade_vs_oracle.png`) shows the generated frames are scattered multicoloured 4x4 fragments.
  - The fragments are unrelated to the concept, and successive frames have no motion that connects them.
  - Cascade and oracle look almost the same, although their concepts and layouts differ. They share the same starting pixel noise, which is consistent with pixels that ignore the levels above them.
- **The design's own risk materialised.** DESIGN §13 lists "the model ignores L3 / lower levels drawn from c alone", and it happened at both level boundaries.
- **Likely contributing causes. These are untested hypotheses:**
  - too little training: 10k steps, 26 minutes;
  - weighting that averages over elements, so small objects get tiny gradients;
  - cross-level information has to pass through zero-initialised attention and modulation paths.

## 6. Cost and validation
- **GPU time: about 32 of the 45 minutes.**

| item | time |
|---|---|
| P0 development and validation | ≈ 3 min |
| P1 profiling | 1.2 min |
| training | 26.1 min |
| evaluation dry runs | ≈ 0.3 min |
| P3 | 1.0 min |
| two short diagnostic checks | ≈ 0.5 min |

- Peak memory 3.2 GiB, against the 20 GiB cap.
- The pre-training fixes are listed in `SETTINGS.md` §2. All were found by P0 tests before any model output existed. The most important was a leak through the condition tokens that made "blind" revision not blind.
- The only change after the hashes were recorded: `p3_eval.py` was fixed to handle empty selections and gained a dry-run mode. It was re-hashed before the real P3 run.

## 7. What this does and does not show
- **It does not test hierarchical revision.** No schedule produced readable video, so H1, H2 and H-corr are untested. It is not evidence against revision.
- **It does show that this model and training recipe, at this budget, do not produce a usable three-level generator.** Fixing that requires one of:
  - changes to the training objective or architecture (for example, loss weighting on object pixels, or stronger level-to-level conditioning);
  - more training.

  Both are outside what you approved, so I have not tried either.
- Files:
  - `eval/video_*.npy`: all generated videos;
  - `eval/sheet_first8.png`: a contact sheet;
  - `eval/diag_gt_vs_cascade_vs_oracle.png`: generator render, then cascade, then oracle, for 4 clips.
