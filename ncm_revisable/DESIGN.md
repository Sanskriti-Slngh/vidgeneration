# Revisable hierarchical NCM (Next Concept Modeling): design v2, for review

Written 2026-12-21. Nothing has been trained or built. The first version is kept unchanged as `DESIGN_v1.md`.

## 0. What changed from v1

| your request | where in this version |
|---|---|
| 1. 1–3M parameters, 32x32, 12–16 frames, 1–2 objects, fall / impact / bounce only | §2 world (32x32, 16 frames, no collisions, no occlusion); §5 model (about 2.4M parameters) |
| 2. Keep cascade, joint, revise, blind revise | §7 |
| 3. Define a concept; explain how lower levels correct it | §3, §4 |
| 4. Paired correction experiment, natural and injected errors, no ground-truth future information | §9 |
| 5. Blind control differs only in feedback; both conditions trained | §4.3, §6.3, §7.3 |
| 6. Exact per-level noise schedules and update counts; consistent regeneration | §7 |
| 7. Readability, physical validity, event completion kept separate; tracker validated on clean and corrupted video | §8 |
| 8. Separate pixel-only comparison (H3) deferred | §1 |
| 9. Profile first; pilot well under 90 minutes | §11 (≤ 5 min profiling, ≤ 45 min pilot in total) |

The earlier Moving MNIST / multiscale VQ-VAE implementation is not reused, as you said. Pixels and masks are continuous here, with no tokenizer, so a tokenizer cannot be a source of error.

## 1. Question and hypotheses

**Question.** In a generator with a concept level, a layout level and a pixel level, does letting the concept be revised after it sees the lower levels reduce physical errors? The comparison is against committing to the concept once, with the same trained weights and the same number of model calls.

- **H1:** revisable generation succeeds more often than the fixed cascade (§10 defines success and thresholds).
- **H2:** the gain needs the feedback. Revision beats blind revision, which has the same calls, the same re-noising and the same lower-level state, but cannot see the lower levels.
- **H-corr (paired correction):** from the same incorrect concept state, revision corrects more concepts than blind revision, and corrupts few concepts that were already correct.
- **H3 (deferred):** efficiency against a pixel-only model. It is run only if H1 and H2 hold.

## 2. World and data ("drop world 32")

**Image**
- 32x32 RGB, 16 frames, one time unit per frame, side view.
- Background flat grey 0.45. Floor is rows 28–31, white 0.95; the floor surface is at y = 28.

**Objects**
- 1 object in 50% of clips, 2 in the other 50%.
- Category: ball (disc, radius 3 px) or block (6x6 square).
- Colour, one of 4: red, blue, green, yellow. Two objects in a clip always differ in colour.
- **Lanes:** left (centre x ∈ [8, 12]) or right (x ∈ [20, 24]). Two objects use different lanes.
- Motion is purely vertical, so objects cannot touch. There is no occluder.

**Physics** (exact, event-driven, computed per clip on the CPU)
- The object is held still until release time t_r ∈ [0, 2] frames (continuous).
- It then falls from bottom-edge height h0 ∈ [8, 16] px above the floor, with g = 2.0 px/frame².
- Balls bounce with restitution e ∈ [0.40, 0.55]. Blocks have e = 0 and stop on impact.
- An object is at rest once its rebound speed is below 1.2 px/frame (the next apex would be under 0.4 px).
- **Rejection rules:** every clip reaches rest by frame 13 (at least 2 resting frames are visible), and every ball's first bounce apex is ≥ 2 px. The parameter distribution that results is reported.

**Rendering**
- 4x supersampled coverage, which gives anti-aliased sub-pixel positions.
- Rendered on the GPU inside the training loop from the parameters, with no dataset files.
- Validation and test sets are fixed by seed (2,000 conditions each) and saved.

**Ground truth per clip**
- The concept (§3).
- Per-frame, per-object coverage masks.
- Per-frame positions, contact flags and event times.

## 3. What a concept is

**Definition.** A concept is one object's complete symbolic description. Together with the known world rules (gravity, floor, restitution law, rendering), it fixes that object's appearance and its whole trajectory. It is time-invariant: one vector per object, not per frame.

**L3 (concept level)**
- Shape `[B, S=2, 12]`, one slot per possible object.
- All fields are scaled to [−1, 1]. Categorical fields are encoded as ±1 bits (analog bits), so flow matching treats them like any other value.

| field | dims | meaning |
|---|---|---|
| presence | 1 | +1 object present, −1 empty slot (the other fields of an empty slot are 0) |
| category | 1 | +1 ball, −1 block |
| colour | 4 | one-hot, written as ±1 |
| x | 1 | lane centre |
| h0 | 1 | drop height |
| t_r | 1 | release time |
| e | 1 | restitution (−1 for a block) |
| t_impact | 1 | first floor contact |
| t_rest | 1 | time at which the object comes to rest |

- **t_impact and t_rest are redundant on purpose.** They follow from (h0, t_r, e), but they are the variables most directly visible in the lower levels.
- The redundancy also makes a concept able to be **internally inconsistent**. That is a natural, checkable error that needs no ground truth.

**Condition c** (the "prompt")
- Shape `[B, 2, 8]`: presence, category, colour (4), lane side.
- h0, t_r, e and the event times are **not** in c. The model must choose them, so many different concepts are correct for one c.

**L2 (layout level)**
- Per-object coverage masks, shape `[B, S=2, T=16, 32, 32]`, scaled to [−1, 1].
- Slot k of L2 belongs to slot k of L3. This binding is what makes object identity explicit.

**L1 (appearance level)**
- RGB frames, shape `[B, 3, T=16, 32, 32]`, in [−1, 1].

**When a concept counts as correct.** The rules use only c and the concept itself, never ground truth or the future. They are applied per slot.

| rule | check |
|---|---|
| K1 | presence matches c |
| K2 | category and colour match c, decoded by sign / argmax with a margin of at least 0.3 (otherwise the value is ambiguous and counts as incorrect) |
| K3 | x lies on c's lane side and within the lane interval ± 0.5 px |
| K4 | h0, t_r and e lie within their support ± 5% of the range; a block has e < −0.8 |
| K5 | internal consistency: t_impact and t_rest are within 0.5 frame of the values the exact simulator computes from (h0, t_r, e) |

A concept is **correct** when K1–K5 all pass.

In the injected-error tests (§9.2), correctness is stricter: the concept must also lie within a tolerance of the concept before the injection:
- h0 within 1 px;
- t_r within 0.5 frame;
- e within 0.05;
- categorical fields exactly equal.

## 4. How lower levels can correct a concept

### 4.1 What information flows upward
- **A clean L2 determines the concept almost exactly.** Each L3 field can be read off the masks:
  - x from the mask's column;
  - category from its shape (a disc fills 79% of its box, a square 100%);
  - h0 from the start height;
  - t_r from the last frame before it moves;
  - t_impact from the first contact;
  - e from the ratio of bounce apex to drop height;
  - t_rest from when it stops.
- **So recovering L3 from L2 is a perception problem with a nearly unique answer.** Generating L3 from c alone is a sampling problem with a broad answer. The model learns the perception direction whenever it denoises L3 while L2 is visible (§6).

### 4.2 Why this can repair errors
There are two mechanisms. Both are hypotheses that the experiment measures.

1. **Concept errors corrected from the draft.** L3 is generated first, with few calls. It can come out invalid (K1–K5 fail), for example:
   - an ambiguous category;
   - a block with e > 0;
   - a phantom object in an empty slot;
   - event times that contradict h0.

   The L2 denoiser is trained only on valid trajectories, and it also sees c. So it tends to draw a valid trajectory near what L3 asked for. Re-noising L3 and denoising it again while it sees that draft moves the concept to the draft's valid concept.
2. **Layout errors removed through the concept.** Every in-support concept describes only physically valid motion. Taking the draft L2 through a revised concept and regenerating L2 from it removes defects in the draft that no concept can describe:
   - teleports;
   - hovering;
   - wrong gravity;
   - a mask that switches shape.

   Feedback matters here because the revised concept keeps whatever was right in the draft. A blind re-sample picks a new concept that the draft contradicts.

### 4.3 The opposite risk
- If the draft L2 is wrong and the concept was right, feedback can **copy the error upward** and corrupt the concept.
- §9 measures this directly, with states where the concept is right and L2 has been deliberately corrupted.

## 5. Model

**Tokens**

| stream | input shape | patch (t, h, w) | tokens | patch dim |
|---|---|---|---|---|
| condition c | [B, 2, 8] | per slot | 2 | 8 |
| L3 | [B, 2, 12] | per slot | 2 | 12 |
| L2 | [B, 2, 16, 32, 32] | (2, 8, 8) per slot | 2 × 8 × 4 × 4 = 256 | 128 |
| L1 | [B, 3, 16, 32, 32] | (2, 4, 4) | 8 × 8 × 8 = 512 | 96 |
| **total** | | | **772** | |

- A 2-frame tubelet patch is a linear embedding of both frames. It loses no timing information.

**Embeddings**
- Each stream has its own linear projection to width d = 160.
- Added to each token:
  - a level embedding (c, L3, L2, L1);
  - a slot embedding, shared by c, L3 and L2, so a slot's tokens are tied across levels;
  - factorised learned position embeddings (t, y, x).

**Noise conditioning**
- Each token is conditioned on **its own level's noise level** σ_ℓ by per-token adaLN-zero.
- σ goes through a sinusoidal encoding and a 64-wide MLP, giving 6 modulation vectors per layer.
- Condition tokens use σ = 0.
- Three levels can therefore sit at three different noise levels in one call.

**Transformer**
- 6 layers, 5 heads of 32, MLP width 640, pre-LayerNorm.
- About 2.2M parameters in the blocks and 0.2M in embeddings and heads, **≈ 2.4M in total**. The exact count is printed by the code.

**Output heads**
- One linear head per level predicts the velocity for that level's patches.
- Patches are then put back into the shapes above.

**Attention masks** (boolean, per example, applied in every layer)
- `FULL`: every token attends to every token.
- `L3_BLIND`: L3 query tokens attend only to c and L3 keys. Everything else stays as in FULL, so L2 and L1 still see L3.
- **No information leak in `L3_BLIND`.**
  - LayerNorm and adaLN act per token.
  - Under this mask an L3 token's residual stream only ever mixes in c and L3.
  - So the L3 output does not depend on L2 or L1 at all.
- A unit test checks this: changing L2 and L1 must leave the L3 output **bit-identical**.

**Cost per call**
- Every call processes all 772 tokens in every schedule, so equal calls mean equal FLOPs.
- `L3_BLIND` removes 2 × 768 of about 596,000 attention entries.
- Estimated about 5 GFLOP per sample per forward pass. §11 replaces this with measured numbers.

## 6. Training objective

### 6.1 Flow matching, as Wan uses it, independently per level
- For level ℓ: x_ℓ,σ = (1 − σ_ℓ)·x_ℓ,0 + σ_ℓ·ε_ℓ, with ε ~ N(0, I). The target is v_ℓ = ε_ℓ − x_ℓ,0.
- Loss: L = Σ_ℓ w_ℓ · mean over the elements of level ℓ of ‖v̂_ℓ − v_ℓ‖², summed over the levels with σ_ℓ > 0.
- w_ℓ = 1/3 each. Each level's loss is already a mean over its own elements, so the large L1 does not dominate. These weights are fixed now.

### 6.2 Noise-level mixture
This mixture covers every state the schedules in §7 visit:

| share | how (σ3, σ2, σ1) is drawn | covers |
|---|---|---|
| 25% | independent, each U(0, 1) | general |
| 25% | equal: σ3 = σ2 = σ1 ~ U(0, 1) | joint |
| 50% | staged: one active level gets σ ~ U(0, 1); each other level is independently 0 (clean) or 1 (pure noise), with probability ½ each | cascade stages, revision (L3 active, L2 clean, L1 noise), regeneration (L2 active, L3 clean, L1 noise) |

### 6.3 Feedback mixture
- **25% of examples use `L3_BLIND` and 75% use `FULL`,** drawn independently of the noise mixture.
- The model therefore learns both:
  - p(L3 | c), the blind condition;
  - p(L3 | c, L2, L1), the feedback condition;

  at every noise state, including the exact revision state.

### 6.4 Optimisation (fixed now, no sweep)
- AdamW: learning rate 3e-4, betas (0.9, 0.99), weight decay 0.01.
- 500 warm-up steps, then cosine decay to 10% of the peak.
- Batch 64, gradient clipping at 1.0.
- FP16 autocast with GradScaler (the TITAN RTX has no BF16).
- An EMA of the weights (0.999) is used for sampling.
- Data comes only from the on-the-fly generator. A training seed fixes the model initialisation and the data stream.

## 7. Inference schedules (same weights; N = 24 calls)

### 7.1 Sampler
- Deterministic Euler: x ← x + (σ_next − σ_cur)·v̂.
- A level marked "held" is fed its current state at its current σ, and its output is ignored.
- Starting noise ε3, ε2, ε1 and re-noise draws ε3′, ε2′ come from a CPU generator seeded by the test-condition index. They are shared by all schedules.
- σ grids are uniform, with no shift.

### 7.2 Exact schedules

| calls | S-cascade | S-revise | S-revise-blind | S-joint |
|---|---|---|---|---|
| 1–6 | L3 1 → 0 (steps of 1/6); L2, L1 held at 1 | same | same | all three levels move together 1 → 0 in steps of 1/24 over calls 1–24 |
| 7–12 | L2 1 → 0 (steps of 1/6); L3 held at 0; L1 held at 1 | same | same | ″ |
| — | **decision state D**: L3 clean, L2 clean, L1 noise | D | D | — |
| 13–14 | L1 1 → 5/6 → 4/6 | **revise L3:** re-noise to 0.5 with ε3′, then 0.5 → 0.25 → 0, attention `FULL`; L2 held at 0; L1 held at 1 | same as revise, but attention `L3_BLIND` | ″ |
| 15–16 | L1 4/6 → 3/6 → 2/6 | **regenerate L2:** re-noise to 0.5 with ε2′, then 0.5 → 0.25 → 0, seeing the revised L3; attention `FULL` | same | ″ |
| 17–24 | L1 continues to 0 (steps of 1/12 over calls 13–24) | L1 1 → 0 (steps of 1/8); L3, L2 held at 0 | same | ″ |

**Updates per level (L3 / L2 / L1)**

| schedule | updates |
|---|---|
| cascade | 6 / 6 / 12 |
| revise | 8 / 8 / 8 |
| blind | 8 / 8 / 8 |
| joint | 24 / 24 / 24 |

**Total calls:** 24 for every schedule.

### 7.3 Why the blind control is matched
Revise and blind revise are identical except for the attention mask in calls 13–14:
- calls 1–12, and therefore state D;
- the re-noise draws;
- the σ values;
- the number of calls;
- the regeneration;
- the L1 steps.

**Their lower-level state at the moment of revision is the same tensor.** D is computed once and the two methods branch from it. The cascade passes through the same D, so all three are naturally paired.

### 7.4 Consistent regeneration
- After the concept is revised, L2 is re-noised to 0.5 and denoised under the new concept (calls 15–16).
- L1 has not been generated yet, so it is produced entirely from the revised L3 and L2.
- Consistency is **measured, not assumed.** Level agreement compares three concept estimates field by field:
  - the final L3;
  - the concept fitted exactly to the final L2;
  - the concept the tracker fits to the final video.
- This is checked in the pilot (§11, check G5).
- If 0.5 is too little noise for L2 to follow a changed concept, there is **one** pre-declared alternative: σ = 1.0 for regeneration.

  I would not switch to it myself. The pilot stops and you decide, because it changes the method.

### 7.5 Diagnostics (not methods)
- **S-oracle-L3:** L3 is a valid concept for c, sampled by the data generator, followed by calls 7–24 of the cascade.
  - This is not future information: any valid concept is a correct answer for c.
  - It shows how often L2 and L1 fail even when the concept is right.

## 8. Evaluation from the pixels

### 8.1 Tracker
- Not learned; works on L1 only.
- Steps:
  1. Classify each pixel by nearest palette colour, with a distance threshold.
  2. Per frame and colour: coverage-weighted centroid (sub-pixel), area, bounding box, fill ratio (ball < 0.9 ≤ block).
  3. Fit the exact physics model per object by grid search plus least squares over (x, h0, t_r, e). This gives a concept estimate, event times and a residual.
- The same fit applied to L2 masks gives the "concept from L2" used in §7.4 and §9.

### 8.2 Four separate judgements per clip
They are reported separately. **Success requires all four.**

**R, readability**
- Every object in c is detected in ≥ 15 of 16 frames, with area within 0.6–1.4× nominal.
- No unexplained palette pixels: at most 3 per frame.
- Re-rendering the tracked states reproduces the frame with MSE below τ_R.
- An unreadable clip fails R. Its physical validity is recorded as **undetermined**, not valid.

**C, adherence to the condition**
- Object count, category, colour and lane side match c.

**P, physical validity** (judged only on readable clips)
- No appearance or disappearance.
- No change of category or colour.
- Free fall:
  - quadratic fit residual ≤ 0.35 px RMS between release and impact;
  - fitted g within ±20% of 2.0. g is a fixed world constant, not information about the future.
- No horizontal drift > 1 px.
- No floor penetration > 1 px.
- No hovering: stationary and unsupported for ≥ 2 frames after release.
- Rebound consistent with the category: a ball's fitted e within [0.35, 0.60]; a block's first rebound apex < 0.5 px.

**E, event completion**
- For each object:
  - it falls: descends ≥ 5 px, with motion starting by frame 3;
  - it impacts: floor contact is detected;
  - a ball bounces: first apex ≥ 1.5 px;
  - it rests: on the floor with |v| < 0.3 px/frame in the last 2 frames.
- **A motionless video fails E** even if it is physically valid.

**Success = R ∧ C ∧ P ∧ E.** Also reported: per-check failure counts, level agreement (§7.4), and FLOPs and wall-clock time per schedule.

### 8.3 Tracker validation, before any model output is seen
Both data sets below are built with seed A to set the thresholds τ, then rebuilt with seed B for the pass/fail test.

**Clean data**
- 1,000 renders. All must pass R, C, P and E.
- Position error ≤ 0.25 px RMS; event times within ±0.5 frame.

**Corrupted data** (200 clips each, every label known)

| corruption | must be caught by |
|---|---|
| object removed for 2 frames | P (disappearance) |
| extra blob for ≥ 3 frames | P (appearance) or R |
| shape switches ball ↔ block mid-clip | P (identity) |
| colour switches mid-clip | P (identity) |
| g × 0.6 or × 1.5 | P (free fall) |
| 3 px teleport in one frame | P (free fall / residual) |
| 3 px floor penetration | P |
| frozen in mid-air for 3 frames | P (hover) |
| ball with e = 0 | E (no bounce) |
| block with e = 0.5 | P |
| never released (stationary) | E |
| noise σ = 0.3, blur, or blank frames | R |
| **mild only:** noise σ = 0.03, 0.5 px blur, 5% colour shift | **must not** be flagged |

**Pass condition**
- Each corruption is detected by its intended check in ≥ 95% of clips.
- The mild set is flagged in ≤ 5%.

If the tracker fails, nothing else runs. The thresholds and the validation report are then frozen and hashed, as in the earlier experiments.

## 9. Paired correction experiment

All methods start from **the same state D′** and spend the same **12 calls** after it:

| method | continuation from D′ |
|---|---|
| cascade | calls 13–24 as in §7.2 (L3 and L2 never change) |
| revise | as in §7.2 |
| blind | as in §7.2 |
| joint from D′ | L3 and L2 re-noised to 0.5 with the same ε3′ and ε2′, then L3, L2 and L1 all updated in each of 12 calls (L3, L2: 0.5 → 0; L1: 1 → 0); attention `FULL` |

The methods see only the state. Ground truth, if used, only builds the state (§9.2) and scores it afterwards.

### 9.1 Natural errors (primary)
- D′ = the natural D from ordinary generation on the test conditions, wherever the D concept fails K1–K5.
- No ground truth is used at all.
- **Pool size**
  - If fewer than 30 such states occur among the 2,000 test conditions, the pool is extended to up to 10,000 further conditions. Only calls 1–12 are run for them, which is cheap.
  - If there are still fewer than 30, the result is "natural concept errors are too rare to test". That is itself a finding: it says errors arise below the concept level.
- A second natural group: **D where L3 passes K1–K5 but disagrees with the concept fitted from L2**, by more than the §3 tolerances. These are disagreements between levels.

### 9.2 Injected errors (additional diagnostic)
- **The base state is model-generated, not ground truth.** Take a natural D from the cascade whose concept passes K1–K5 and agrees with the concept fitted from L2.
- Then edit one slot of L3:

| edit | type | recoverable from |
|---|---|---|
| I1 | category flipped | c and L2 |
| I2 | phantom object switched on in an empty slot | c and L2 |
| I3 | h0 ± 3 px, within support | **L2 only** |
| I4 | t_r ± 1.5 frames | **L2 only** |
| I5 | e moved to the other end of its range | **L2 only** |
| I6 | t_impact ± 2 frames, so the concept is internally inconsistent | the concept itself and L2 |

- **Reverse injection (harm test):** the concept is left correct and one L2 slot is corrupted. Either a 3 px teleport for frames 6–8, or the bounce removed by freezing the mask at rest after impact.
- 300 states per edit type.

### 9.3 Measures per method (paired by state)

| measure | definition |
|---|---|
| **corrected** | among fields incorrect at D′, the share correct in the final L3. For natural errors, correct means K1–K5; for injected errors it is also within tolerance of the pre-edit concept |
| **corrupted** | among fields correct at D′, the share incorrect in the final L3; reported per field, with the reverse-injection set as its main test |
| **net** | (corrected − corrupted) per state |
| **final motion** | success (R ∧ C ∧ P ∧ E) and each part, compared with the cascade from the same D′; paired difference and McNemar test |
| **consistency** | agreement of final L3, the L2 fit and the video fit |

## 10. Statistics and decision rules (fixed before training)

**Test data and seeds**
- Test set: 2,000 conditions, one noise seed each, shared by all schedules.
- 3 training seeds in the full run; 1 in the pilot.
- Intervals: paired bootstrap over conditions, 10,000 resamples, 95%.

**H1 is supported if**
- success(revise) − success(cascade) ≥ +5 points;
- the interval lies above 0;
- the sign is the same in all 3 training seeds.

**H2 is supported if**
- success(revise) − success(blind) ≥ +3 points;
- the interval lies above 0;
- the sign is the same in all 3 training seeds.

**H-corr is supported if**, on injected edits I3–I5:
- revise corrects ≥ 50%;
- it corrects ≥ blind + 30 points;
- on the reverse injection, its corruption rate is ≤ 25%.

Natural-error results are reported with their intervals, whatever their sample size.

**Anything else is reported as negative or inconclusive.**
- That includes a revise gain that is not larger than blind's, which would mean re-noising rather than feedback.
- Joint is a reported comparison with no pass/fail threshold.

## 11. Profiling and pilot (each step stops on failure)

| step | GPU budget | what | stop if |
|---|---|---|---|
| P0 | none (CPU) | generator, renderer, tracker; the §8.3 tracker validation; unit tests: mask isolation is bit-identical, patchify ∘ unpatchify = identity, the simulator's event times match analytic values | any test fails |
| P1 | ≤ 5 min | **profiling:** 50 training steps each at batch 32 / 64 / 128 with FP16 autocast, with and without the blind mask; peak memory; GPU renderer cost per batch; sampling throughput at batch 256 | peak memory > 20 GiB; NaN; blind-mask steps > 5% slower |
| P2 | ≤ 30 min | **training pilot**, 1 seed; the number of steps is computed from P1 to fit 25 min | NaN; loss diverges |
| P3 | ≤ 10 min | evaluation on 512 test conditions × 4 schedules + oracle; injected edits I3–I5 and the reverse injection, 100 states each | — |

**Total GPU ≤ 45 min**, about 50% of the 90-minute limit.

**Pilot go / no-go checks**, reported to you whichever way they come out:

| check | requirement |
|---|---|
| G1, learning | validation loss falls to ≤ 50% of its step-0 value on each of L3, L2 and L1 |
| G2, readability | ≥ 80% of cascade samples are readable |
| G3, headroom | cascade success ≤ 90% (else the world is too easy and there is nothing to improve) |
| G4, feedback information | at the revision state (σ3 = 0.5, L2 clean, L1 noise), L3 denoising error with `FULL` ≤ 0.5 × the error with `L3_BLIND`, and `L3_BLIND` matches the "L2 = pure noise" error within 10%; confirms that L2 carries the concept and the mask removes it |
| G5, regeneration consistency | after an injected I3–I5 edit and its revision, the L2 fit agrees with the final L3 on ≥ 80% of fields |
| G6, where failures originate | share of cascade failures with an incorrect concept at D vs a correct concept but invalid L2 vs a valid L2 but failing L1; no threshold, but it decides whether concept revision can matter at all |

**Rough throughput estimate**, to be replaced by P1:
- about 1 TFLOP per training step at batch 64;
- likely 0.07–0.15 s per step on the TITAN RTX;
- about 10–20k steps in the pilot.

That may be too few for a good model. The pilot decides whether the full run is worth doing; it is not the result.

## 12. Full run (only after you review the pilot)
- 3 training seeds, with the step count set from the pilot's learning curve and P1's throughput.
- Evaluation: 2,000 conditions × 4 schedules + oracle, the paired experiment (§9) and all reports.
- I will ask for that budget with measured numbers. I currently estimate 3–6 GPU hours.

**Deferred**
- H3 (pixel-only efficiency comparison).
- Collisions and occlusion.
- A held-out composition test.
- A second revision round after L1.
- Transfer to Wan 2.1 (the v1 §2.6 plan).

## 13. Risks

| risk | consequence | handling |
|---|---|---|
| Concept errors are rare in natural generation | H1 cannot come from concept repair | G6 and the natural-error pool size report it; injected tests still measure the mechanism |
| The model ignores L3 (L2 and L1 drawn from c alone) | revision has nothing to act on | level agreement; oracle-L3 must beat the cascade; G5 |
| Feedback copies L2 errors into the concept | revision harms | reverse injection; corrupted rate |
| Gain from re-noising, not feedback | false H1 | blind control (H2) with an identical state and budget |
| 0.5 re-noise too small to regenerate L2 | stale inconsistent layouts | G5; one pre-declared alternative, chosen by you |
| Tracker errors | wrong scores | §8.3 on clean and corrupted video, thresholds frozen before model output |
| The world is too easy or too hard | no signal | G2, G3 |
| Pilot too short to learn | misleading no-go | G1 reported against steps; I will not retune; you decide |

## 14. Decisions for you
1. **Concept definition** (§3): do the 12 fields, including the redundant event times, match what you mean by a concept in NCM? Or should a concept be closer to the multiscale-VQ notion of coarse tokens?
2. **Revision point:** approve the single revision point after L2. A second one after L1 is deferred.
3. **Pilot:** approve the P0–P3 plan, ≤ 45 min GPU in total, with the G1–G6 go/no-go checks. Nothing runs before then.
4. **Regeneration fallback:** if G5 fails, may I use σ = 1.0 for L2 regeneration, or should I stop? (Default: stop.)

**Environment.** The existing `errorsource/venv` (Python 3.10, PyTorch with CUDA) is used. No downloads, no previous results modified.
