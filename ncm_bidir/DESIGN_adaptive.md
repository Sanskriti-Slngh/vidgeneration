# Adaptive coarse-revision scheduling on a frozen NCM: preregistration for Phases 2–4

This file was written before any Phase 2–4 GPU run. Its criteria are not changed after results are seen.

## Scope: a narrower experiment than the full hypothesis
The full hypothesis is learned, adaptive, bidirectional computation across the hierarchy that beats fixed coarse-to-fine generation at matched cost. This pilot tests a **narrower** version, and a positive result here would not validate the full architecture.

**Which actions are meaningful with the frozen NCM:**
- Levels 3–7 are deterministic soft predictions given the coarse codes and the context: rerunning them with unchanged inputs reproduces them exactly (tested). So "revise a fine level" is a no-op, and no such action is offered.
- "Advance to a finer level" is not a decision here. The initial state is the complete native draft, levels 0→7.
- The policy therefore acts **after** the draft:
  - **EDIT(c, j):** replace coarse cell c (one of the 36 cells of levels 0–2) by its j-th NCM alternative. The alternatives are the 4 most probable codes other than the current one, from the NCM's teacher-forced logits given the current coarser codes.
  - **Regenerate dependents:** the teacher-forced pass recomputes the NCM's logits for later coarse cells (their codes are kept) and regenerates levels 3–7.
  - **STOP:** retain the current representation.
- **Fine-to-coarse feedback** means the policy reads the regenerated fine-level states (levels 3–5) when valuing coarse edits. The "blind" variant cannot read them; it uses the same network and FLOPs, masked as in `sc_core.Corrector`.

**State** = observed-context NCM prefix states; coarse tokens (code vector, NCM statistics, hidden state); fine tokens (levels 3–5 states of the current regeneration); remaining budget. The remaining budget does not enter the network: the greedy policy uses it only as a stopping bound.

## Phase 2: action-transition validation (no training)
**CPU tests** (`test_ad_cpu.py`):
1. A teacher-forced state of the drawn codes is bit-identical to the native draft.
2. EDIT changes exactly one code. The new latent equals `rerun` on the edited codes. The budget decreases by 1.
3. STOP is an exact no-op.
4. Two sequential edits equal one teacher-forced pass with both edits (path independence).
5. Fine regeneration with unchanged inputs is an exact no-op.
6. An edit at L0 changes the L1/L2 logits and the fine states while keeping the L1/L2 codes.
7. The blind value output is invariant to the fine tokens; the cross output is not.
8. Candidates exclude the current code and are distinct.

**GPU diagnostic** (16 contexts of the Phase 1 `util` pool, ≤ 1 min):
- Tests 1–2 and 4 are repeated on GPU.
- Consistency with Phase 1: the same draft seeds give the same drafts, and the same single edits reproduce Phase 1's measured motion and identity (max abs difference ≤ 1e-4).
- Measured transition and value-forward cost.
- **Gate P2:** all exactness checks pass and the Phase 1 numbers are reproduced; otherwise stop.

## Phase 3: learned action-value (supervised from measured rollout outcomes)
**Data:**
- Training pool `sc_data` 'train' (MNIST training digits). The eval pool is untouched.
- Groups of 8 contexts; draft seed 8,000,000 + first index.
- In odd-numbered groups, 2 random realistic edits are first applied to every context (seed 8,500,000 + index). This puts post-edit states into the training data.
- 8 cells per context are sampled (L0 1, L1 3, L2 4; seed 9,000,000 + index), with 4 candidates each. Every one is measured: edit, regenerate, decode, score.

**Reward** (fixed now; relative to the state before the edit):
r = −Δmotion(px) + 5·Δidentity − 0.5·Δvalidity(px)
- Motion uses context-anchored tracking. Identity is the probe identity, which is blind to swaps.
- Validity is the legal distance from the observed last-context position at any velocity (as in Phase 1).
- Ground truth enters only the reward, never the policy input.

**Size:**
- n_contexts = the largest of 2048, 1536, 1024, 768 or 512 whose profile-projected collection time is ≤ 6.0 min.
- The last 1/8 of the groups is held out for validation.

**Models:**
- Two value networks, **cross** and **blind**: `sc_core.Corrector` backbone, 3 layers, W = 256, fine levels 3–5, identical initialization.
- A value head per (cell, candidate): MLP([h_cell, W_v·cb(candidate), log p(cand), log p(cand) − log p(current), rank]) → r̂.
- Huber loss (δ = 1) on measured r. AdamW, lr 3e-4, warmup 100, cosine to 0.1×, batch 32 contexts.
- Steps: the largest of 3000, 2000, 1500 or 1000 that fits 2.5 min for both models (profiled).

**Gate V** (held-out groups; fixed now):
- At least one model must have AUROC(r̂, beneficial) ≥ 0.68.
- That AUROC must also be ≥ 0.03 above the best inference-available univariate feature on the same held-out edits. The features are entropy, 1 − p(current), log p(cand)/p(current), p(cand), −rank and edit size; the edit size D(cand, current) uses the tokenizer only.
- Beneficial is defined as in Phase 1: Δmotion ≤ −0.10 and Δidentity ≥ 0.
- Spearman correlations are reported.
- If neither model passes, **stop**: no Phase 4.

## Phase 4: evaluation
**Pool:** new `adeval` pool, MNIST test digits, seed 314,159, 256 determined contexts, used only here.

**Drafts:** one native draft per context (drafted in batches of 32, seed 31,415,000 + first index), shared by every arm.

**Budget:** B = 4 edits per video.

| arm | policy |
|---|---|
| A0 | original NCM (no revision) |
| A1 fixed schedule | B edits: argmax at cells in fixed order (L0, L1 cells 0–7, L2 cells 0–26), skipping cells whose argmax equals the current code |
| A2 random | B edits: uniformly random cell, random one of its 4 candidates |
| A3 confidence | B edits: the cell with the lowest p(current), its argmax; recomputed after every edit |
| A4 learned blind | greedy: best predicted action while r̂ > 0, at most B edits |
| A5 learned cross | the same, with fine-to-coarse feedback |
| A5f learned cross, forced | exactly B edits; separates stopping from selection |
| A6 sharpening control | argmax at all 36 coarse cells after the draft |
| A7 extra-compute control | best-of-N native drafts by NCM coarse log-likelihood, N = the smallest of 2, 3, 4, 6 whose measured time ≥ A5's |

- All arms except A6 and A7 use the same teacher-forced transition after every edit.
- **Amendment (made after the CPU dry run, before any Phase 3/4 GPU run):** in every sequential arm (A1–A5f), a cell may be edited at most once per video. The dry run showed the greedy learned policy re-editing the same cell (A→B→A cycling).
- Measured ms per video and edits used are reported.

**Criteria** (paired 95% context bootstrap; fixed now):
- **F1:** A5 − A0: motion upper bound < 0; identity lower bound ≥ −0.01; validity upper bound ≤ +0.10 px.
- **F2:** A5 beats A1, A2, A3 and A6 on motion (each interval excludes 0).
- **F3:** A5 beats A7 on motion (interval excludes 0). This is the matched-compute comparison.
- **F4:** A5 beats A4 on motion (interval excludes 0). Fine-to-coarse feedback contributes.

**Verdicts:**
- "Learned coarse-revision scheduling beats fixed generation at matched compute (narrow pilot)" requires F1–F3.
- "Fine-to-coarse feedback contributes" additionally requires F4.
- Anything else is reported as failed.

**Attribution:**
- A7 − A0 is the effect of additional compute.
- A6 and A3 measure candidate sharpening.
- A5 vs A3/A2 measures learned action selection.
- A5 vs A4 measures cross-scale feedback.

**Stochastic check:** only if F1–F3 pass and ≥ 2 GPU min remain. Diversity of free frames on stochastic contexts, vs A0. Without it there is no claim about stochastic generation.

## Budget (GPU minutes; external `timeout -s KILL` on every run; ledger + heartbeat markers)

| stage | cap |
|---|---|
| Phase 1 diagnostic (done) | 1.19 used |
| Phase 2 GPU diagnostic | 1.0 |
| Phase 3 profile | 0.75 |
| Phase 3 collection | 6.5 |
| Phase 3 training | 4.5 (amendment 2) |
| Phase 4 evaluation | 3.5 |
| Stochastic check | ≤ 2 if reached |
| Hard total | 28 (enforced in code over the `diag_util*` and `adaptive*` ledger entries) |

## Amendments (made before any value-learning result)
1. Edit-once rule for the sequential arms (see Phase 4). Reason: the CPU dry run showed the greedy policy re-editing the same cell.
2. Phase 3 profile attempt 1 (`results/adaptive_profile.json`, kept, status gate_failed) measured 0.222 s per training step for the two models together. Even the minimum 1,000 steps exceeded the preregistered 2.5 min.
   - The training-time limit is raised to 4.0 min and the train stage cap to 4.5 min. The step choices are unchanged.
   - The profile was rerun as `profile2`.
   - This is a resource-sizing change only. It depends on no outcome.
3. Collection attempt 1 was stopped by me at group 20 of 192. The GPU is shared with other users' programs, and it ran at 2.3 s/group against the profiled 1.79, so it would have hit its deadline without saving anything. Its 41 s are charged through its heartbeat marker.
   - Collection now stops 45 s before its deadline and saves the complete groups. Training uses all complete groups.
   - Fewer than 512 contexts counts as a failure.
   - The held-out split stays the last 1/8 of the groups. No outcome had been seen.
