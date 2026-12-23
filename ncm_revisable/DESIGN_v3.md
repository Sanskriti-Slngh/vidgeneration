# Revisable hierarchical NCM, design v3: two-level state proof of concept (for review; nothing built or run)

Written 2026-12-21 after the v2 pilot (`pilot/REPORT.md`). That pilot was technically valid but inconclusive: pixels ignored the layout and the layout ignored the concept. `DESIGN.md` (v2) and everything in `pilot/` stay unchanged; their hashes are recorded. v3 work goes in a new folder, `states_poc/`.

## 0. What changes, and why

| v2 pilot | v3 |
|---|---|
| L3 concept → L2 raster masks (2×16×32×32) → L1 pixels, all generated | **L3 concept → L2 compact per-frame object states**, both generated. **L1 is not generated**: the existing renderer only draws the predicted states |
| 2.34M parameters, 772 tokens; the loss was 94% background pixels, so ignoring other levels cost little | **≈ 0.45M parameters, 36 tokens.** Every L2 value describes an object, so ignoring L3 is expensive in the loss (§4.3) |
| Cross-level use checked only after training (G4) | **Four independent checks before any revision test** (V1–V4, §6). The revision experiments run only if all pass |
| Four schedules | Five: **adds layout-only revision with the concept frozen** |

The goal is to test the correction mechanism without the difficulty of pixel generation, which is a separate problem.

## 1. Levels

**Condition c** (unchanged): `[B, 2, 8]`, giving per slot presence, category, colour, lane side and a constant. Slot 0 is the left lane, slot 1 the right.

**L3, concept** (unchanged): `[B, 2, 12]`, giving per slot presence, category, colour (4), x, h0, t_r, e, t_impact and t_rest. The definition, encoding and the validity rules K1–K5 (DESIGN v2 §3) are reused as they are, from `world.encode_concept` and `world.k_checks`.

**L2, per-frame object states** (new): `[B, 2, 16, 8]`, one 8-value state per slot per frame:

| field | dims | encoding |
|---|---|---|
| presence | 1 | ±1 |
| x (centre) | 1 | (x − 16)/8 |
| h (bottom height above floor) | 1 | (h − 8)/8, so h ∈ [0, 16] maps to [−1, 1]; values outside are allowed (penetration, leaving the frame) |
| category | 1 | ±1 (ball / block) |
| colour | 4 | one-hot ±1 |

- **Every field can vary from frame to frame.** The model can therefore produce every error we test for:
  - objects appearing or vanishing (presence);
  - identity changes (category or colour);
  - drift (x);
  - wrong gravity, teleports, hovering or penetration (h).
- An empty slot is encoded as presence −1 and all other fields 0.
- **Ground truth** comes from the existing simulator (`world.simulate`): presence, category, colour and x are constant per object, and h(t) is the exact trajectory.

**L1, visualisation only.**
- `world.render` draws each frame from the decoded predicted states, frame by frame:
  - presence by sign;
  - category by sign;
  - colour by argmax;
  - x and h exactly as predicted.
- There is no physics, no smoothing, no clamping and no use of the concept.
- A unit test (§6, T0-5) checks that rendering arbitrary non-physical states (teleports, flicker, penetration) gives videos in which the validated tracker recovers exactly those states (≤ 0.07 px, as validated in P0).
- **Decoding could hide ambiguity**, for example by turning a colour vector halfway between red and blue into one colour. So any decoded field with a small margin counts as **unreadable** (§5.1).

## 2. Model (new file `model_states.py`; blocks reused from `model.py`)

**Tokens**

| stream | tokens | input dims |
|---|---|---|
| c | 2 | 8 |
| L3 | 2 | 12 |
| L2 | 32 (slot × frame) | 8 |
| **total** | **36** | |

**Embeddings**
- A level embedding.
- A slot embedding, shared by c, L3 and L2.
- A frame embedding for L2.

**Noise conditioning**
- Each token is conditioned on its own level's noise level σ_ℓ by per-token adaLN-zero.
- The sinusoidal encoding and the MLP are reused, at width 32.

**Size**
- Width 96, 4 layers, 4 heads, MLP width 384: **≈ 0.45M parameters**. The code prints the exact count.

**Attention masks** (reused, with the leak fix from the pilot)
- Condition tokens never read L2.
- `FULL`: everything else attends to everything.
- `L3_BLIND`: L3 tokens read only c and L3.
- The bit-identical isolation test is repeated.

**Output**
- One velocity head per level (L3: 12, L2: 8 per token), zero-initialised.

## 3. Data
- `world.sample_scenes` is reused unchanged: same physics, constants, rejection rules and lanes.
- **Training pool:** 400,000 scenes generated once on the CPU (seed 0, about 30 s, about 250 MB in memory). Batches are drawn from the pool, so the GPU never waits for data.
- **Held-out sets:**
  - validation: 2,000 scenes (seed 1001);
  - test: 2,000 conditions (seed 2002);
  - overfitting set: 64 scenes (seed 7007).

## 4. Training objective (cross-level)

### 4.1 Flow matching per level, independent noise levels (as in v2)
- For level ℓ: x_ℓ,σ = (1 − σ_ℓ)·x_ℓ,0 + σ_ℓ·ε_ℓ. The target is v_ℓ = ε_ℓ − x_ℓ,0.
- Loss: L = ½·MSE_L3 + ½·MSE_L2. Each is a mean over that level's elements, and only levels with σ_ℓ > 0 count.
- **No auxiliary physics or consistency loss.** Any cross-level behaviour must come from the data, so a gain can be attributed to the schedule.

### 4.2 Noise-level mixture
Fixed, and chosen to train both directions of conditioning explicitly:

| share | (σ3, σ2) | teaches |
|---|---|---|
| 20% | σ3 = 0, σ2 ~ U(0, 1) | **concept → trajectory** (cascade, regeneration) |
| 20% | σ2 = 0, σ3 ~ U(0, 1) | **trajectory → concept** (revision, perception) |
| 20% | both independent ~ U(0, 1) | partially noisy pairs (joint, revision in progress) |
| 20% | equal, σ3 = σ2 ~ U(0, 1) | joint schedule |
| 20% | one level at σ = 1 (pure noise), the other ~ U(0, 1) | the unconditional marginal (first steps of the cascade; the blind state) |

**Feedback mixture:** 25% of examples use `L3_BLIND`, independently of the noise mixture. So L3 denoising is learned both with feedback, p(L3 | c, L2), and without it, p(L3 | c).

### 4.3 Why the model cannot cheaply ignore the other level here
- Given a clean concept, the trajectory is fully determined: the exact simulator maps (h0, t_r, e) to h(t). Without the concept it is broad: drop height alone spans 8 px.
- So at high σ2, the L2 loss with a clean L3 is near zero if the model uses L3, and large if it does not.
- In the reverse direction, a clean L2 fully determines h0, t_r, e and the event times.
- **V3 checks that this actually happened**, instead of assuming it.

### 4.4 Optimisation (fixed now; no sweep)
- AdamW: learning rate 1e-3, betas (0.9, 0.99), weight decay 0.01.
- 1,000 warm-up steps, then cosine decay to 10%.
- Batch 256, gradient clipping at 1.0, FP32. The model is small enough that mixed precision is unnecessary.
- An EMA of the weights (0.999) is used for sampling.
- **Training length:**
  - the step count is set from profiling to fit a 15-minute target;
  - **hard stop at 30 minutes**;
  - one training seed, as in the pilot. More seeds need your approval.

## 5. Evaluation (reused tracker and judgements)

### 5.1 Readability, two layers
- **State readability (new):** every decoded field has a margin. Presence and category need |value| ≥ 0.3; colour needs top-1 minus top-2 ≥ 0.6. These are the K2 margins from v2.
- **Render readability:** the tracker's R on the rendered video (`tracker.judge`, τ_R = 0.001943 from P0).
- A clip is readable only if both pass.

### 5.2 Other judgements
- **C, P and E** are exactly the validated `tracker.judge` checks, applied to the rendered video.
- **Success = R ∧ C ∧ P ∧ E.** A motionless trajectory fails E; an ambiguous one fails R.
- **Cross-check:** P and E computed directly from the decoded states must agree with the render-based verdict on ≥ 99% of clips. Otherwise the renderer or tracker step is hiding something.

### 5.3 Concept ↔ trajectory consistency
- **Concept implied by a trajectory:** `tracker.fit_traj` on the decoded h(t) (exact physics fit, validated in P0), plus x mean, majority category and majority colour.
- **Consistency:** the existing field agreement (pres, cat, x, h0, t_r, e, t_impact, t_rest), with the v2 tolerances:
  - x 0.5 px, h0 1 px, t_r 0.5 frame, e 0.05, times 0.5 frame.

### 5.4 Outcome classes
**Concepts** (unchanged from the pilot settings)

| slot state at the decision point D | final class |
|---|---|
| incorrect | **corrected** (now passes K1–K5) / **still invalid** |
| correct | **unchanged** / **valid alternative** (passes K, differs beyond tolerance; not an error) / **corrupted** (fails K) |
| injected edit | **recovered** / **still injected** / **valid alternative** / **invalid** |

**Trajectories** (new, as you asked: valid alternatives are kept separate from errors)

| trajectory at D | final class |
|---|---|
| invalid | **repaired** (now valid) / **still incorrect** |
| valid | **unchanged** (per-frame RMS ≤ 0.5 px, same decoded presence and identity) / **valid alternative** (valid, but changed) / **harmed** (now invalid) |

- "Valid" means R ∧ C ∧ P ∧ E. Consistency with the final concept is reported separately.

## 6. Checks before any revision test (each stops the work if it fails)

**T0. Technical (CPU)**
1. State encode / decode round trip.
2. `render(GT states)` is bit-identical to `world.render_scenes` for the same scenes.
3. The P0 tracker clean check passes again on 1,000 renders of ground-truth states.
4. **Exact-velocity sampler test:** for a single data point, the exact field v(x, σ) = (x − x0)/σ under the Euler schedules used here must return x0 (error < 1e-5), for every schedule. This tests the sampler without any training.
5. **No-correction test:** renders of deliberately non-physical states are tracked back to exactly those states.
6. Blind-mask isolation is bit-identical.

**V4. Overfitting sanity**
- A separate run on the 64-scene overfitting set: 2,000 steps, ≤ 3 min. The model is discarded afterwards.
- **Pass if all three hold:**
  - final training loss ≤ 5% of step 0, on each level;
  - given each training scene's true concept, the sampled trajectory matches its true trajectory (median RMS ≤ 0.2 px);
  - full cascade samples from the training conditions lie within 0.5 px RMS of one of the 64 training trajectories in ≥ 90% of cases.

**P1. Profiling** (≤ 2 min): seconds per step, peak memory, sampling time. Sets the step count.

**Main training** (≤ 30 min, target 15).

**V1. Concept → trajectory** (main model, 2,000 validation scenes)
- Given the true concept (σ3 = 0), generate L2 in 10 calls.
- **Pass if all three hold:**
  - ≥ 90% of present slots: the fitted concept agrees with the true concept on all fields;
  - ≥ 90% of clips succeed;
  - median per-frame RMS to the true trajectory ≤ 0.3 px.

**V2. Trajectory → concept**
- Given the true L2 (σ2 = 0), generate L3 in 6 calls with `FULL`.
- **Pass:** ≥ 90% of present slots within tolerance of the true concept on all fields.
- The same with `L3_BLIND` is reported. It should match only the fields the condition determines.

**V3. Uses information across levels** (all three must pass)
- (a) L2 x0-prediction error at σ2 = 0.9 with the true clean L3 ≤ 0.5 × the error with L3 at σ3 = 1.
- (b) L3 x0-prediction error at σ3 = 0.5 with the true L2 and `FULL` ≤ 0.5 × with `L3_BLIND`. And `L3_BLIND` within 10% of "L2 at σ2 = 1" (the mask removes the information).
- (c) **Counterfactual swap:** give each scene the clean concept of another scene with the same condition. The generated trajectory must agree with the swapped concept on all fields in ≥ 80% of slots, and with the scene's own concept in ≤ 20% of slots where the two differ.

**Rule:** if any of T0, V1–V4 fails, I stop and report. I will not adjust the model or the objective to make a check pass.

## 7. Revision experiments (only if all of §6 passes)

### 7.1 Schedules: N = 16 calls (pre-registered); the same at N = 32 as a robustness check (all phase lengths doubled)

| schedule | calls 1–6 | calls 7–12 | calls 13–14 | calls 15–16 | updates (L3 / L2) |
|---|---|---|---|---|---|
| **frozen cascade** | L3 1 → 0 | L2 1 → 0 in 10 steps over calls 7–16 | | | 6 / 10 |
| **joint** | both levels 1 → 0 together in 16 steps | | | | 16 / 16 |
| **revise (feedback)** | L3 1 → 0 | L2 1 → 0 (6) → **state D** | L3 re-noised to 0.5 (ε3′), 0.5 → 0, `FULL` | L2 re-noised to 0.5 (ε2′), 0.5 → 0 under the new L3 | 8 / 8 |
| **blind revise** | same | same | same, but `L3_BLIND` | same | 8 / 8 |
| **layout-only revise** | same | same | L2 re-noised to 0.5 (ε2′), then 4 steps 0.5 → 0; the concept stays frozen | | 6 / 10 |

- The step grids are uniform. The sampler is deterministic Euler, as in v2.
- Revise, blind and layout-only share calls 1–12, so the state D is identical, and they share the re-noise draws.
- **The frozen cascade gets its full 16 calls of first-pass L2 refinement.** That is its natural best use of the budget; it is not weakened to create headroom.
- Every call processes all 36 tokens, so equal calls mean equal FLOPs.
- **The three revision variants each isolate one ingredient:**
  - blind isolates feedback;
  - layout-only isolates whether revising the **concept** matters beyond regenerating the layout;
  - frozen isolates whether any revision matters.

### 7.2 E1, ordinary generation (2,000 test conditions, one noise set each)
- **Per schedule:**
  - R (both layers), C, P (valid / invalid / undetermined), E and its parts, success;
  - validity of the final concept;
  - concept ↔ trajectory consistency;
  - how often a physically valid trajectory contradicts its own concept.
- **Paired success differences with bootstrap 95% intervals:**
  - revise − frozen;
  - revise − blind;
  - revise − layout-only;
  - joint − frozen.
- **These count as indicative only,** because there is one training seed. A confirmatory test needs 3 seeds and your approval.
- The thresholds are fixed now and match v2:
  - revise − frozen ≥ +5 points;
  - revise − blind ≥ +3 points;
  - revise − layout-only ≥ +3 points;
  - each with the interval above 0.

### 7.3 E2, paired correction from natural errors (primary; no ground truth)
- **Start state:** D, from the model's own calls 1–12.
- **Continuations, each from D:**
  - frozen (D unchanged; 0 extra calls, the "no correction" reference);
  - revise, blind and layout-only (4 calls each);
  - joint from D: L3 and L2 re-noised to 0.5 with the same ε, then 4 joint calls.
- **Groups at D:**

| group | slots |
|---|---|
| A | concept invalid (K1–K5) |
| B | concept valid, trajectory inconsistent with it |
| C | trajectory physically invalid (render fails P or E) |

- **Measures:** the concept and trajectory classes in §5.4, and paired final success against frozen.
- **If group A has fewer than 30 slots** in the 2,000 conditions, the result is reported as "naturally incorrect concepts are rare" and is not inflated. The generation from D is then run on up to 10,000 more conditions only to count them (12 calls each, about 1 min).

### 7.4 E3, controlled concept corruption (separate diagnostic)
- **Base states:** model-generated D whose concept is valid and whose trajectory is consistent with it and valid.
- **One slot of L3 edited, 200 states per type:**

| edit | change |
|---|---|
| I1 | category flip |
| I2 | phantom object in an empty slot |
| I3 | h0 ± 3 px |
| I4 | t_r ± 1.5 frames |
| I5 | restitution moved to the other end of its range |

- Event times are recomputed after the edit, so I3–I5 stay internally valid.
- The same five continuations run from each state.
- Reported **separately** from E1 and E2, never pooled.

### 7.5 E4, harm test (concept correct, trajectory corrupted)
- **Edits to one slot of L2, 100 states per type:**
  - teleport of +3 px in frames 6–8;
  - ball bounce removed: frames from the impact onward set to the resting state;
  - identity flip: category changed from frame 8 onward;
  - a flicker: presence off for 2 frames.
- **Measured:**
  - concept corrupted (feedback copying the error upward) vs unchanged vs valid alternative;
  - trajectory repaired vs still incorrect vs harmed;
  - final success.

### 7.6 Oracle diagnostics (separate)
- **Oracle concept:** a valid generator concept, then the L2 phase. This is the same measurement as V1, at 10 calls.
- Reported as an upper bound for what a correct concept gives, never mixed with E1–E4.

## 8. Budget

| step | GPU |
|---|---|
| T0 | CPU, plus ≤ 1 min |
| V4 overfitting | ≤ 3 min |
| P1 profiling | ≤ 2 min |
| **main training** | **≤ 30 min (target 15)** |
| V1–V3 | ≤ 3 min |
| E1–E4 at N = 16 and N = 32 | ≤ 8 min |
| **total** | **≤ 47 min** (well under the 90-minute limit; 20 GiB cap) |

- No new downloads.
- The same venv as before.
- All settings and T0/V4/P1 results are recorded and hashed before main training. V1–V3 results are recorded before E1.

## 9. Reuse

| reused unchanged | from |
|---|---|
| physics, scene sampler, concept encoding, K1–K5, renderer | `world.py` |
| tracker, judgements R/C/P/E, exact trajectory fit, field agreement, τ_R | `tracker.py`, `pilot/p0_validation.json` |
| transformer block, adaLN, σ features, mask logic (with the leak fix) | `model.py` (imported) |
| Euler sampler, `State`, re-noising | `sampler.py` (generalised to 2 levels, in a new file) |
| paired-outcome logic, bootstrap, reporting | `p3_eval.py` (adapted copy) |

New code:
- the state encoding;
- `model_states.py` (token layout only);
- training on a pre-generated pool;
- V1–V4;
- the five schedules.

## 10. Risks

| risk | handling |
|---|---|
| Natural errors are rare (concept and trajectory both easy) | Reported as found. E3 and E4 measure the mechanism as diagnostics. The baseline is not weakened |
| The concept → trajectory map is learned well but revision has nothing to fix | That is itself the answer to "does revision help when the lower level is right" |
| Decoding hides ambiguity | State-readability margins; the state vs render cross-check |
| One training seed | E1 is labelled indicative; a confirmatory run needs your approval |
| A check fails | Stop and report; no adjustment without your review |

## 11. Decisions for you
1. **Approve the two-level state design and the cross-level mixture** (§1, §4). This includes no auxiliary physics loss.
2. **Approve the V1–V4 thresholds as the gate** for running any revision test.
3. **Approve N = 16** (with N = 32 as robustness) and the five schedules, including layout-only revision with its 4-call regeneration.
4. **Approve the budget:** training ≤ 30 min (target 15), total ≤ 47 min GPU.
