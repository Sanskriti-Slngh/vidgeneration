# Correctness audit of the ncm_bidir experiment, before any evaluation results

2026-12-23. Done while A1 (the no-revision fine-tune) was still training.

**Status when this was written:**
- A2 had finished; no evaluation of any trained model had been run.
- The only model outputs seen so far: training logs, the G2 overfit gate, and the code test of the evaluation on untrained stand-ins (`eval_quick`).
- `DESIGN_v2.md`, `results/SETTINGS.json` and every result and checkpoint are kept unchanged. Any amendment below is added *next to* the preregistered rule, never in place of it.

| # | issue | confirmed? | fix needs |
|---|---|---|---|
| 1 | The verdict doesn't require A2 > A2-off | **yes** | evaluation only |
| 2 | Full revision got 3× the training examples of blind revision | **yes** | documentation now; retraining for a definitive test |
| 3 | No control for replacing sampled coarse codes by argmax | **yes**, partly covered by A3 | evaluation only (new arms) |
| 4 | The identity metric can't see digits exchanging trajectories | **yes**, shown with a control | evaluation only (new metric) |
| 5a | The oracle's transformer calls are misreported | **yes**: 8 calls run, not 3 | evaluation only |
| 5b | The GPU budget is recorded but not enforced | **yes** | code guard; no retraining |

## 1. A2 against A2-off
**What the code does:** `eval_bidir.py` sets `revision_helps` = beats A1 **and** beats A3 **and** FVD not worse by more than 10 **and** no collapse flag. A2 against A2-off is bootstrapped and printed, but it isn't part of the verdict.

**The problem:** A2-off has exactly the same weights and the same drafts. It is the cleanest test of the pass itself.

**Fix (evaluation only):** keep the preregistered verdict as it is. Add an `amended_verdict` that additionally requires A2 to beat A2-off, and A6 (item 3), on identity or determined position error, with paired 95% intervals that exclude 0.

## 2. Training examples: full against blind
Revise examples per step, from `CFG` in `train_bidir.py`:

| mode | on-policy | corrupted | total per step | over 2,300 steps |
|---|---|---|---|---|
| full | 3 | 3 | 6 | 13,800 |
| blind | 1 | 1 | 2 | 4,600 |

So full mode got 3× the examples. A3 is therefore weaker than A2 for two reasons at once: less information and less training. **The A2-against-A3 comparison is exploratory, not causal evidence about fine-to-coarse information.**

Also documented:
- A2's forward passes got 8 videos per step against A1's 16 (as designed: the conservative direction for the A1 comparison).
- A2's training drafts came from the frozen `gen_ncm_10k`, but at test time A2 drafts with its own fine-tuned forward passes. That is a small mismatch.

**A definitive blind control needs retraining**, for example a blind-only fine-tune with the same number of revise examples (6 per step, same steps and data), or equal full/blind shares in one run. **Not started; needs approval.**

## 3. Argmax against backward information
**The problem:** A2's output rule turns levels 0–2 from *sampled* codes into the *most likely* code. Part of any gain could come from that alone, since greedy coarse codes are known to change FVD and diversity in `ncm_mac`. A3 uses the same argmax rule, but it is also weaker (item 2), so it doesn't isolate this.

**Fix: two new arms, evaluation only.**
- **A6, argmax re-decision without new information.** A2's weights and A2's exact draft (matched seeds). Levels 0–2 are replaced by the argmax of *the draft's own forward logits*, levels 3–4 are unchanged, and levels 5–7 continue from there. It is A2's output rule with no information from finer levels, at 8 transformer calls.
- **A7, greedy coarse decoding of the no-revision baseline.** A1's weights; levels 0–2 decoded by argmax from the start, the rest soft, at 8 calls.

If A2 doesn't beat A6, the gain is from greedy coarse codes, not from revision.

**Implementation:** one added method in `revise.py`. Existing paths are unchanged; the G0 bit-identity checks will be rerun.

## 4. Can the identity metric see two digits exchanging trajectories?
**What the code does:** `probe.identity` classifies each frame into an *unordered* pair of digit classes and counts how many of the two true classes it finds. Two digits that swap paths keep the same pair.

**Control** (`audit_identity_swap.py`, CPU, 48 test contexts, recorded future, `results/audit_identity_swap.json`):

| video | identity | swap detector: frames before / after the swap point |
|---|---|---|
| true futures | 0.974 | 0.0% / 6.6% |
| glyphs exchange paths from future frame 3 on | **0.981** | 0.0% / **95.3%** |
| one glyph on both paths | 0.547 | 50% / 55% |
| wrong digits | 0.156 | 66% / 58% |

**Confirmed:** the identity metric does not detect swaps; it scores the swapped videos slightly higher.

**Proposed swap metric (evaluation only):**
- How it works: fit each *true* glyph's position by template matching (`probe.fit_positions`). A frame is "swapped" when glyph 0 sits on tracked trajectory 1 and glyph 1 on trajectory 0. Only frames whose trajectories are at least 8 px apart are scored.
- Calibration: true futures give a 6.6% floor; real swaps give 95%.
- Limits: the template fit is meaningless once a digit's shape has changed (duplicated or wrong digits give 50–66%). So the swap rate is reported **only on frames where the identity classifier finds both digits**, next to the floor measured on true futures.

## 5. Transformer calls, and the GPU budget
**a. The oracle (A5) runs 8 transformer calls, not 3.** `NCMGenerator.generate` runs the network at every level, including oracle levels, and then discards the output. The reported "3 passes" was what is *necessary*, not what was *executed*. Its measured ms per video includes all 8.

Every arm also runs one prefix pass before the levels; the original NCM count of 8 excludes it.

**Fix (evaluation only):** report calls as executed, with the prefix pass listed separately:

| arm | calls |
|---|---|
| A0, A1, A2-off, A6, A7 | 8 |
| A2, A3 | 9 |
| A4 | 8 + quantizer |
| A5 | 8 executed (3 necessary) |

**b. The budget is recorded, not enforced.** The step counts were set from the profile to fit 30 training minutes, and `gpu_ledger.json` records every job. But no job checks the remaining budget before starting, and the training loop has no hard time limit. A2 took 15.8 minutes against an estimate of 15.2.

**Fix (no retraining):**
- `gates.py` and `eval_bidir.py` refuse to start when ledger + estimate > 90 minutes;
- future training gets a wall-clock stop at its budget.

The running A1 job is part of the approved plan and is left to finish (estimate 11.1 minutes). That puts training at about 29 of 30 minutes.

**Unplanned spending:** retraining the probe took 15.2 minutes and its controls 2.4. With those, the estimate is:
- about 48 minutes used when training ends;
- plus about 1 minute for the gates and about 20 for the evaluation with the new arms and the swap metric;
- about **69 of 90 minutes** in total.

## Other points found while auditing
- **G2 is weak by construction.** It starts from a model that memorised the 128 videos, so codes can be recovered from the context alone. It shows the revision path trains and runs, not that the draft is used.
- **Strict code-level correction counts** rest on about 1.7% of videos (fully determined futures). The 40,000-context pool gives about 680 of them.

## Approved addendum (2026-12-23, fixed before any evaluation of the trained models)
`eval_bidir.py` and the preregistered verdict are kept. `eval_bidir_v2.py` reproduces that verdict exactly as `verdict_preregistered` and reports the amendments separately.

**New arms, all 8 transformer calls plus 1 prefix pass, matched seeds:**
- **A6:** A2's weights and its exact draft; levels 0–2 replaced *post hoc* by the argmax of the draft's own forward logits (no information from finer levels), levels 3–4 unchanged.
- **A7:** A1's weights; a *coherent greedy cascade*: levels 0–2 decoded by argmax while drafting, so each later level is generated from the greedy decisions.
- **A8:** the same cascade with A2's weights.

**Amended verdict, `verdict_amended`.** Revision helps only if all of these hold:
- A2 beats **A2-off**, **A6** and **A8** on identity or on determined position error, with paired 95% intervals that exclude 0;
- A2's FVD is no worse than A2-off's by more than 10;
- there is no collapse flag;
- on fully determined futures, A2's revision corrects more codes than it corrupts (summed over levels 0–4).

Reported as exploratory: A2 against A3 (blind, 3× less training exposure), A2 against A1, and A2 against A7.

**Swap metric:**
- Validated first, on 256 test contexts, against these controls: true futures; true futures through the multiscale tokenizer; glyphs exchanging paths from future frame 3; one glyph on both paths; wrong digits.
- **Valid if:** true futures ≤ 0.10, through the tokenizer ≤ 0.15, exchanged ≥ 0.85.
- If it isn't valid, it is reported but not interpreted. It doesn't enter any verdict.

**Budget guard:** `gates.py` and `eval_bidir_v2.py` refuse to start when ledger + estimate exceeds 90 GPU minutes. The evaluation also stops between arms when it comes within 3 minutes of the limit.

**Code change:** `revise.py` gains `draft2`, the `greedy` argument and the `argmax_redecide` / `greedy` modes. Existing paths are unchanged; G0 is rerun to confirm this.

**Correction found in the code test (before any evaluation of trained models).** The swap-control rule "exchanged ≥ 0.85" came from the audit control, which scored only frames *after* the exchange (95.3%). `eval_bidir_v2.py` scored all 10 frames, which caps the exchanged control at about 0.67, because nothing is exchanged in frames 0–2. The script now scores that control on frames 3–9 only, as the audit did. The thresholds are unchanged, and the metric still enters no verdict.
