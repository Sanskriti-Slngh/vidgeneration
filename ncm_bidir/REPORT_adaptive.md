# Adaptive hierarchical revision on a frozen NCM: phased report (written overnight; consolidated at the end)

Context: the self-correction pilot's **P1 stays FAIL**. Its binary latent-distance labels did not separate harmless codes from fixable ones (`results/selfcorr_gates.json`). All earlier results and verdicts are unchanged.
GPU allowance for this work: min(28, 90 − 56.3) = **28 min**, counting the candidate-edit diagnostic. The running account is kept in each phase section.

## Phase 1: candidate-edit diagnostic (`diag_utility.py`, results `results/diag_util*.json`, raw data `results/diag_util_raw.npz`)

**Setup.**
- New dev pool `util`: MNIST test digits, seed 271,828, fully determined futures. It is not the final pool, the P1 pool or the diag_indep pool.
- 192 contexts, one natural NCM draft each.
- 8 coarse positions per context, sampled independently of any label: L0 1, L1 3, L2 4.
- Candidates per position: the 4 most probable NCM codes other than the drawn one, plus the oracle target (the tokenizer residual code of the true latent given the drawn parents).
- Each edit changes one code. Levels 3–7 are regenerated and the video is decoded.
- The result is 6,957 single edits at 1,536 positions, plus 812 combined edits.
- The classes were fixed before the run. **Beneficial:** Δmotion ≤ −0.10 px and Δidentity ≥ 0. **Harmful:** Δmotion ≥ +0.10 px or Δidentity ≤ −0.05.
- Validity is the distance to the nearest simulator-legal trajectory from the *observed* last context position, at any velocity. It uses no truth.
- GPU: profile 7.2 s, run 57.2 s, total 1.07 min; peak 6.8 GiB. The analysis ran on CPU.

**Controls.**
- A no-op rerun reproduces the draft exactly (asserted).
- Validity: true positions 0.00 px; tracked true future 1.14 px (the locator/tracker noise floor); another context's future 5.05 px; drafts 2.64 px.
- Motion: tracked true future 1.60 px; another context 13.5 px; drafts 4.87 px.

**Single edits (means with context-bootstrap 95% intervals).**

| candidate | n | beneficial | harmful | Δmotion px | Δidentity |
|---|---|---|---|---|---|
| NCM top-4 (realistic) | 6144 | 19.5% | 31.4% | −0.030 [−0.072, +0.007] | +0.003 [−0.001, +0.006] |
| NCM argmax | 1223 | 20.8% | 29.3% | −0.027 [−0.070, +0.017] | +0.004 |
| NCM ranks 2–4 | 4921 | 19.2% | 31.9% | −0.031 | +0.002 |
| oracle target | 1368 | 27.9% | 25.8% | −0.071 [−0.116, −0.026] | +0.004 |

- By level, realistic candidates show the clearest motion effect at L1 (−0.063 [−0.119, −0.014]). L2 edits mostly change identity (+0.004 [+0.001, +0.008]).
- Even single **oracle** edits are harmful 26% of the time.
- Edits at positions labelled "error" are beneficial 25% of the time; edits at positions labelled "correct" are beneficial 14% of the time.

**How the binary label and measured utility disagree.**
- 36% of beneficial realistic edits sit at positions labelled *correct*.
- 67% of oracle edits at positions labelled *error* are not beneficial.
- This explains P1c: latent distance is a weak proxy for value.

**Can the useful edits be identified? (AUROC for "beneficial" among realistic candidates)**

| feature | AUROC | Spearman with utility |
|---|---|---|
| latent-error change after the edit (oracle proxy, uses truth) | 0.698 | 0.38 |
| edit size D(cand, drawn) | 0.637 | 0.09 |
| latent-distance improvement towards the target (oracle) | 0.610 | 0.20 |
| binary error label (oracle) | 0.593 | 0.10 |
| entropy at the cell | 0.574 | 0.03 |
| 1 − p(drawn) | 0.560 | 0.03 |
| log p(cand)/p(drawn) | 0.548 | 0.04 |
| NCM rank | 0.510 | 0.03 |
| NCM p(cand) | 0.454 | 0.00 |

**Availability.**
- At 37.6% of positions at least one realistic candidate is beneficial. At 9.5% of positions every candidate is harmful.
- Picking the best candidate per position in hindsight, or keeping the drawn code, gives −0.227 px per position [−0.283, −0.180].
- Per position, the argmax gives −0.022 px [−0.056, +0.013] and a random candidate −0.030 px.

**Interactions (joint effect of edits applied together, per context).**

| combination | members | joint Δmotion | sum of singles | best single | joint beneficial / harmful |
|---|---|---|---|---|---|
| C_best: hindsight-best realistic per position | 3.6 | **−0.91 [−1.06, −0.79]** | −1.52 | −0.67 | 85% / 10% |
| C_rand: random realistic, same positions | 3.6 | −0.57 [−0.67, −0.47] | −0.73 | −0.47 | 69% / 21% |
| C_argmax: argmax at every sampled position, no selection | 6.4 | −0.26 [−0.37, −0.15] | −0.17 | −0.45 | 44% / 42% |
| C_orcb: beneficial oracle edits | 2.9 | −0.94 [−1.09, −0.81] | −1.16 | −0.58 | 89% / 8% |
| C_orc: all oracle edits | 7.1 | −0.77 [−0.91, −0.63] | −0.51 | −0.51 | 56% / 35% |

- C_best also gains identity +0.037 [+0.026, +0.047] and validity −0.24 px [−0.32, −0.17].
- Individually beneficial edits stay beneficial together. They are **sub-additive**: joint minus sum = +0.61 px [+0.37, +0.93]. They still beat the best single edit by −0.24 px.
- Caveats on C_best and C_rand:
  - Both are hindsight selections: best-of-4 on a noisy measured quantity is biased optimistically.
  - C_rand's positions were themselves chosen in hindsight, which is why it looks good.
  - The no-selection C_argmax gain (−0.26 px) mixes sharpening (draw → argmax) with correction, and 42% of contexts are harmed.

**Phase 1 conclusion.**
- Realistic NCM candidates *do* contain useful corrections. Hindsight selection among them reaches roughly the effect of the beneficial oracle edits, and it also improves identity and validity.
- So the stop condition ("useful corrections generally unavailable") is not met.
- But the corrections are **not identifiable** from the NCM's own confidence or probability, or from the binary label (AUROC ≤ 0.64).
- Measured utility is a different signal from the binary label, and more direct. Whether a learned model can predict it from inference-time information is the open question, and Phase 3 tests it directly.
- Compute: 1.19 GPU min (Phase 1 total; profile included). Remaining: 26.8 min.

## Phase 2: adaptive framework and transition validation (`ad_core.py`, `ad_run.py --stage p2`, `test_ad_cpu.py`, `test_ad_run_cpu.py`)

**What was built** (preregistered in `DESIGN_adaptive.md`).
- **State:** the observed-context NCM prefix states; the coarse tokens (code, NCM statistics, hidden state); the regenerated fine-level states (levels 3–5); and the remaining edit budget.
- **Actions:** EDIT a coarse cell to one of its 4 NCM alternatives, then regenerate the dependents (L1/L2 logits recomputed with their codes kept; levels 3–7 regenerated); or STOP.

**What is narrower than the full hypothesis, and why.**
- With the frozen NCM, levels 3–7 are deterministic soft functions of the coarse codes and the context. Rerunning them unchanged is an exact no-op (tested), so no fine-level revision action exists.
- "Advance to a finer level" is not a decision: the policy acts after a complete native draft.
- This is therefore a **coarse-revision scheduling** pilot with fine-to-coarse feedback, meaning the policy reads the regenerated fine states. It does not validate the full adaptive-generation architecture.

**Validation (all passed).**
- **CPU:**
  - The teacher-forced state is bit-identical to the native draft.
  - An edit equals `rerun` on the edited codes; STOP is a no-op; edits are path-independent.
  - Fine regeneration with unchanged inputs is a no-op.
  - An L0 edit changes the L1 logits (max 1.74) and the fine states (max 1.14) while keeping the codes.
  - The blind value net is exactly invariant to the fine states.
  - Candidates are distinct and differ from the current code.
  - Every eval arm makes exactly its number of distinct-cell edits.
- **GPU** (16 Phase-1 contexts):
  - The same exactness checks pass.
  - The 579 Phase 1 single edits are reproduced through the adaptive transition (max |Δmotion| 1.7e-5 px, identity identical).
  - Cost per video: transition 3.54 ms, rerun of levels 3–7 3.38 ms, native draft 4.11 ms, value forward over all 144 actions 1.10 ms, decode 1.18 ms.
- **Gate P2: passed.** GPU 13.2 s.

**Design amendments made before any learning result** (recorded in `DESIGN_adaptive.md`):
1. A cell may be edited at most once per video in every sequential arm. The CPU dry run showed A→B→A cycling.
2. Profile attempt 1 failed its sizing rule: the minimum 1,000 steps did not fit 2.5 min. Its result is kept. The training-time limit was raised to 4 min with the same step choices, and the profile was rerun: 1,536 collection contexts, 1,000 steps.
