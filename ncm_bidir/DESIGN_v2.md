# NCM cross-scale revision, design v2 (approved direction, with the requested changes)

2026-12-22. This document replaces Part 2 of `DESIGN.md` (v1). The review of the original architecture in Part 1 of v1 still holds. Nothing in `ncm_mac/` is modified; the new code imports it.
Settings are fixed here **before any training**. They will not be tuned after results are seen.

## 1. What is being tested
**Question:** can one learned pass, in which coarse NCM levels see the finer levels drafted so far, improve motion and identity consistency?
The improvement has to come from the revision itself, not from the extra training, and not from collapsing the alternative futures.

**Fixed throughout:**
- the frozen multiscale tokenizer `ncm_mac/runs/tok_joint` (not retrained);
- the NCM architecture and the starting weights, `runs/gen_ncm_10k`;
- the SM-MNIST data, splits and seeds of `ncm_mac`;
- the decoding rule: levels 0–2 drawn at T = 1, the rest as soft decisions;
- one revision pass after level 4.

## 2. Arms
Every arm is generated with **matched seeds**: the same random numbers per batch, so arms built on the same weights start from **identical drafts**.

| arm | weights | passes | what it isolates |
|---|---|---|---|
| A0 original | `gen_ncm_10k` | 8 | reference, previous results |
| **A1 fine-tuned, no revision** (change 1) | `gen_ncm_10k` + the same fine-tune with the revision loss switched off | 8 | the effect of extra training alone |
| **A2 revision** | `gen_ncm_10k` + fine-tune with the revision loss | 9 | the proposal |
| A2-off | A2's weights, revision pass skipped | 8 | the same drafts as A2, without the pass |
| A3 blind revision | A2's weights, blind pass | 9 | an extra pass with no fine-to-coarse information |
| A4 re-encoding | A2's weights; the draft is re-quantized by the tokenizer instead of revised | 8 + quantizer | a free, non-learned fine-to-coarse projection |
| A5 oracle | `gen_ncm_10k`, true levels 0–4 given | 3 | the headroom from better coarse codes |

**A1 against A2.** The two fine-tunes use the same steps, learning-rate schedule, seed and training videos.
- A1 applies the normal NCM loss to all 16 videos of each batch.
- A2 applies the normal NCM loss to 8 of them and the revision loss to the other 8.

So the baseline gets *more* forward-mode training than A2. That is the conservative choice: if A2 still wins, the extra training is not the explanation.

## 3. The revision pass (unchanged from v1 except the output rule)
1. **Draft:** levels 0–4, 5 passes, as in normal NCM decoding.
2. **Revise:** one pass with the 225 tokens of levels 0–4, attending to the 320 cached prefix tokens.
   - Each token of level k gets `Linear(area_down(Z_k, grid_k)) + level_emb[k] + pos_k + rev_emb`.
   - **Full mode:** Z_k is the whole draft ẑ (levels 0–4), and every token attends to all 225 tokens.
   - **Blind mode:** Z_k is the draft truncated after level k, and level k attends only to levels 0…k (block-causal). Blind tokens therefore see their own level's draft and the coarser ones, nothing finer.
3. **Output rule, a change from v1.** Each level is revised with the same kind of decision the draft used, with sampling replaced by the most likely code:
   - levels 0–2, which were drawn as discrete codes, become **the most likely code** (discrete, not averaged);
   - levels 3–4 stay soft.

   *Why:* v1 made every revised level soft. Averaging the coarse levels can blend two futures into one blurry compromise, which is exactly the collapse you asked me to measure. A discrete choice can't blend. The collapse is still measured (section 6).
4. **Continue:** levels 5–7 are generated from the revised ẑ, in 3 passes.

**New parameters:** one 256-number vector, `rev_emb`, initialised to zero. The heads, input projection and embeddings are all shared with the forward passes.

## 4. Training treatment of ambiguous futures (change 2)
**The problem.** In SM-MNIST, a digit gets a random new velocity at every wall hit. From the context, a whole set of futures is possible. Suppose the frozen model's draft follows one of these valid futures, and revision is trained to turn it into the *recorded* one. Then revision learns to overwrite valid alternatives, which pulls every sample toward a single future and loses diversity.

**The treatment: each revise example is aimed at the valid future that is closest to its own draft, not at the recorded future.**
1. **The simulator state is kept for every training video.** That is the positions and velocities just before the last context frame's wall check, plus the two glyphs.
2. **Candidate futures:** the recorded one, plus 15 more drawn by re-running the simulator from that state. This uses `concept_study/sim.py` `futures()`, which also redraws a bounce hidden in the last context frame. Every candidate is consistent with the 5 context frames, uses the same two glyphs, and is rendered and encoded by the frozen tokenizer.
3. **Target for an on-policy draft:** the codes of levels 0–4 of the candidate whose level-0–4 reconstruction is nearest the draft's (mean squared distance in latent space).
   - A draft that follows a valid alternative is therefore trained to stay on it.
   - Only what no candidate supports gets corrected: a changed digit, an impossible motion, a smeared shape.
   - How often the target differs from the recorded future is logged.
4. **Target for a corrupted draft:** the recorded future. These drafts are true codes with some replaced by uniformly random codes, at a rate ρ ~ U(0, 1) per video. The uncorrupted codes still carry the recorded future's choices, and random codes are not a valid alternative, so the recorded future is the right target.
5. **The forward NCM loss is unchanged:** maximum likelihood on the recorded futures. That trains the distribution over futures, not a single answer.

**Limits.** 16 candidates may not include the valid future nearest the draft. The target is then a valid future near the draft, not the nearest one. The candidate count is fixed in advance at 16, and its cost is part of the profile.

**Mix of revise examples in each batch of 16 (fixed):**
- 6 full-mode: 3 on-policy, 3 corrupted;
- 2 blind: 1 on-policy, 1 corrupted.

The blind examples train the A3 control on the same weights.

## 5. Blind isolation (change 3): every path, and how it is checked
| path | how blind mode closes it | check (CPU and GPU, bit-identical outputs) |
|---|---|---|
| pooled reconstruction input | Z_k is the cumulative draft of levels ≤ k only | perturb the draft contributions of levels > k: the blind logits of levels ≤ k don't change |
| direct attention | level k's queries see keys of the prefix and of levels ≤ k only | the dense mask built from the segments equals the block-causal reference |
| indirect attention over several layers | level i < k attends only to levels ≤ i, so no chain of layers reaches a finer level | covered by the perturbation test, which runs the whole 6-layer network |
| prefix tokens | prefix keys and values are computed from the context alone, before any draft exists; in training, prefix queries attend only to the prefix | prefix outputs are identical when the revise tokens change, in the training path too |
| per-token operations | LayerNorm, MLP and qk-norm act on one token at a time; there is no batch norm | covered by the perturbation test |
| sensitivity control | the same perturbation **must** change full-mode logits at level 0 | otherwise the test would be vacuous |

## 6. Measurements (change 4: accuracy against collapse)
All on the `ncm_mac` test split.

**What is "determined":** a digit's position in a future frame is determined if no random draw can have affected it yet. This uses the fixed definition from `concept_study/sim.py`, which includes the bounce hidden in the last context frame. Digit identity is always determined, because digits never change.

**Quality** (A0–A5):
- FVD on 2,048 videos;
- SSIM and PSNR, best of 10 and mean.

**Strict accuracy, only where there is one right answer:**
- identity kept, on all frames;
- position error on determined digit-frames (256 contexts × 10 samples);
- **code-level corrections:** for each level 0–4, the share of codes the pass changes, and how many changes move to the recorded code ("corrected") against away from it ("corrupted"). This is measured **only on videos whose whole future is determined**. These are about 1% of videos, so a separate pool of 40,000 test-split contexts (MNIST test digits, seed 9999) is filtered down to about 400. On all other videos, changes are only counted, never called corrections.

**Validity and collapse, where several futures are possible:**
- **Legality:** the distance from each sample's trajectory on the undetermined frames to the nearest trajectory the simulator could produce. This is an exact search over all bounces, starting from the state *before* the last context frame's wall check.
- **Spread:** spread across the 10 samples on undetermined frames, against the true spread.
- **Distribution match:** the energy distance between the samples' positions and those of 50 true futures, on undetermined frames.
- **Correlation:** between the model's spread and the true spread, per video.
- **Collapse test, on identical drafts (A2 against A2-off):** on undetermined frames, the change in spread, in distance to the recorded future, and in energy distance.

**Collapse flag (fixed now):** A2's undetermined-frame spread is more than 20% below A2-off's, **and** its energy distance there is higher. If the flag is raised, any accuracy gain is reported as **"gained by collapsing alternatives"**, not as an improvement.

**Cost:** passes, ms per video for each arm, training seconds per step, and the GPU minutes of everything.

**Intervals:** 95% paired bootstrap over contexts. FVD differences under 10 are treated as noise, as in `ncm_mac`.

**Reading the results (fixed now):**
- *Revision helps:* A2 beats **both** A1 and A3 on identity kept or on determined position error, with intervals that exclude 0; FVD is no worse by more than 10; and there is no collapse flag.
- *Fine-to-coarse information matters:* A2 beats A3.
- *Not just extra training:* A2 beats A1.
- Anything else is reported as no effect, or as mixed with the specifics.

## 7. Validation gates. Stop at the first failure and report.
- **G0, technical (before any training):**
  1. RevNCM loads `gen_ncm_10k`; the only missing key is `rev_emb`.
  2. With the revision pass off, generation is bit-identical to the original `NCMGenerator.generate` with the same seed.
  3. The segment masks equal the dense references.
  4. All the blind-isolation checks in section 5 pass.
  5. The training path (prefix in the sequence) and the generation path (prefix cached) give the same revise logits.
  6. The simulator copy is bit-identical to `data.make_batch`; candidate 0 renders the recorded future exactly; candidates agree with the recorded future on every determined frame.
  7. A draft equal to the true codes picks a target identical to them.
  8. *Needs the assets:* the test videos match `eval_set`; the validation cross-entropy of `gen_ncm_10k` is within 0.03 nats of its `final_val.json` at every level; the I3D features of the real test videos match the cached `results/real_i3d_test2048.npy`.
- **G1, profile:** seconds per step for both fine-tunes (including the frozen model's draft passes and the candidate encoding), memory below 20 GiB, and the chosen precision. These fix the step count so that the overfit check plus both fine-tunes take **at most 30 GPU minutes**. Recorded in `results/SETTINGS.md` before training.
- **G2, overfit:**
  - setup: start from `overfit_ncm`, use its 128 videos, and train the revision objective for at most 300 steps;
  - pass if full-mode revision of corrupted drafts (ρ = 0.5) recovers at least 95% of the true codes at every level 0–4.
- **G3, forward mode intact:** A2's per-level validation cross-entropy in forward mode is within 2% of A1's.
- **G4, revision does something useful:**
  - test, on held-out validation contexts (on-policy drafts, targets chosen as in section 4): A2's full-mode revised codes match the target more often than the draft does, at levels 0–2;
  - also reported: the same for the blind mode.

## 8. Budget
- **Training:** at most 30 GPU minutes, for the overfit check plus both fine-tunes, split equally between A1 and A2.
- **Total:** the whole run (checks, profile, training, evaluation) is estimated at 60–80 GPU minutes, within the standing 90-minute limit and 20 GiB of memory.
- **Logging:** every GPU job is recorded in `results/gpu_ledger.json`.
- **Preserved:** all checkpoints are kept (every 500 steps and the final one). Nothing in `ncm_mac/` or in earlier experiments is changed.

## 9. Assets needed from the Mac (copy into `vidgeneration/ncm_mac/`, keeping these paths)
- `assets/i3d_rgb_imagenet_k400.pt`: FVD network, 49 MB;
- `assets/probe_nets.pt`: identity classifier and digit locator;
- `data/MNIST/raw/`: the four MNIST files (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`, or their `.gz` versions).

`torchvision` is not installed in the venv here, and nothing is installed. A 30-line reader in `ncm_bidir/shim/` reads the raw MNIST files for the three places that use `torchvision.datasets.MNIST`. G0 item 8 confirms that it gives the same videos, through the cached real I3D features.
