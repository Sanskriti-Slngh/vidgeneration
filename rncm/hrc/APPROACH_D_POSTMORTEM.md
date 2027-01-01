# Approach D: post-experiment audit and postmortem

- **Written:** 2027-01-01, after D1 was complete, on branch `sd-approach-d`.
- **Scope:** every Approach D result, code path and document.
- **What this document does not change:** the preregistration, the thresholds, the committed results, and the decision in
  `results/hrc/sd_d/d1.json`.
- **Companions:**
  - `APPROACH_D_PREREGISTRATION.md` (binding; post-result record in §10);
  - `APPROACH_D_DESIGN.md`;
  - `PROTOCOL_HRC.md` §16.5 (outcome);
  - `CONTEXT_DEPENDENT_DEPENDENCIES_DESIGN.md` (the proposed next direction).

## 1. Outcome in one paragraph

After identical fine-tuning with a frozen concept encoder, the plan prior restricted to the measured dependency graph
(MEAS, 110 of 552 edges) predicts held-out concepts better than the same model restricted to a block-matched random graph
(RANDB). The gap is +1.71 nats per context [1.51, 1.90] at seed 40 and +2.10 [1.86, 2.36] at seed 41: **A PASS**.

Sampling videos through MEAS loses no quality relative to the dense graph: **C1 PASS**. It also does not make videos
better than sampling through RANDB or through no graph at all: **C2 FAIL**. The preregistered reading is therefore **R2,
"predictive structure without generative benefit"**.

The following were not established:
- MEAS keeps 0.72 and 0.81 of the EMPTY-to-DENSE gap, against a threshold of 0.75 at both seeds: **A-SUFFICIENT not met**.
- **D3 (adaptive gates) was not run**, because it was not authorized. H-B is untested.
- **No generative improvement from any dependency structure has been established.**

The sample-versus-argmax code agreement was 0.71 and 0.60. It fell below the 0.9 the design set in advance, so the C
results carry the label "confounded by code mismatch" (§5.2).

## 2. What was run

| item | value |
|---|---|
| arms × seeds | MEAS, RANDB, DENSE, EMPTY × 40, 41 (8 fine-tunes of 1,000 steps, from SDd_s<seed>) |
| run 1 (2027-01-01) | all 8 arms hit the original step-250 decoder-damage stop (+29 to +40 nats, graph-independent); no evaluation; preserved in `results/hrc/sd_d/run1_safety_stop/`; 0.28 union GPU-h |
| amendment 1 | user-approved after run 1 and before any arm comparison: the damage rule is decided once, at the final step (PREREGISTRATION §0) |
| run 2 | 8/8 arms DONE; the final-step damage was −2.1 to −3.1 nats (better than step 0) for every arm; RM-CE evaluation; then, after a separate approval, generation, scoring and analysis |
| union GPU-h | Approach D total 1.1886 h of the 2.20 h allowance: ledger 9.3672 → 10.5558 h. The 16 h HRC cap leaves 5.44 h |
| not run | D3 / ADAPT (marker `SD_D3_APPROVED` absent); RANDU (option B, not approved); S4; ρ = 0.10 / 0.40 CPU masking of DENSE (exploratory; not done) |

## 3. Implementation audit

### 3.1 Method

- **Audit script:** `hrc/audit_sd_d.py` (CPU only; CUDA never initialized), report
  `results/hrc/sd_d/audit/audit_d1.json`. It reads the trained checkpoints, the evaluation files and the committed
  `d1.json`, and writes only its own report. 12 checks, all passing. Runtime 95 s.
- **Existing CPU tests re-run, because they cover the audited properties** (11 of them, all PASS, about 7 minutes):
  - `sd_closed_edge_no_leak_cpu`, `sd_gradient_paths_cpu`;
  - `sd_d_graphs_cpu`, `sd_d_discovery_only_cpu`, `sd_d_encoder_frozen_cpu`;
  - `sd_d_rmce_objective_cpu`, `sd_d_identical_budget_cpu`, `sd_d_trunk_shared_cpu`;
  - `sd_d_xdec_cpu`, `sd_d_decide_cpu`, `sd_d_no_sealed_cpu`.
- **Existing tests reused, not re-run.** Their code is unchanged since their last PASS at 11:31 on 2027-01-01, and they
  test orchestration, not the audited properties:
  - `sd_d_budget_runner_cpu`, `sd_d_resume_cpu`, `sd_d_damage_rule_final_step_cpu`;
  - `sd_d_eval_split_cpu`, `sd_d_midjob_cap_train_cpu`, `sd_d_midjob_cap_eval_cpu`.
- `sd_d_adapt_constraint_cpu` still FAILS, as recorded before any result (PREREGISTRATION §0, clarification 2). It is D3
  only.

### 3.2 Findings by question

| question | finding | evidence |
|---|---|---|
| Graph construction and block matching | **Correct.** Recomputed graphs match the registered hashes in config.json and DONE.json. MEAS and RANDB: 110 edges, no diagonal, identical block counts (s40 24/18/8/60; s41 50/2/0/58). DENSE 552, EMPTY 0. MEAS∩RANDB overlap is 32 (expected 28.3 under within-block randomness) and 56 (expected 58.7), so RANDB is a typical draw. `block_random` is uniform within blocks: over 4,000 seeds the maximum per-cell \|z\| is 3.2 across 552 cells. | audit `graphs`; test `sd_d_graphs_cpu` |
| Encoder freezing and optimizer groups | **Correct.** In all 8 trained checkpoints, the 107 `post.*` tensors are bit-identical to SDd's. The 6 `gate.*` tensors are bit-identical: they are unused in fixed mode, and AdamW skips parameters whose gradient is None. All 142 other float tensors changed. The step-750 optimizer state has two groups: trunk, 142 parameters, LR 1.2e-4, weight decay 0.01, betas (0.9, 0.95); gate, 6 parameters, LR 3e-3, weight decay 0, with **no** optimizer state. No `post.*` parameter is in the optimizer. The SDd files are unchanged (sha1 34ef3d05ca1b / 8ac84a5fab10). | audit `checkpoints`, `optimizer`; test `sd_d_encoder_frozen_cpu` |
| Does the graph control concept-to-concept communication? | **Yes, exactly.** On the trained MEAS_s40 model and 8 primary contexts: changing a visible source i of a hidden target j with G[i, j] = 0 left log p(z_j \| ·) bit-identical in 2,555 of 2,555 pairs; with G[i, j] = 1 it changed the output in 626 of 626. Changing a hidden source never changes anything (4,662 of 4,662), because hidden slots show only the mask embedding. The plan forward is single-hop and relay-free: context queries read only context keys, and concept queries read the context, their own token and constant layer-0 value tokens. | audit `communication`; test `sd_closed_edge_no_leak_cpu` |
| Is the video reconstruction pathway unchanged? | **The code path is unchanged; the weights are not.** `forward_hrc` never reads the graph: its output is bit-identical when the `fixed_graph` buffer is swapped for DENSE or EMPTY. The trunk is shared, so every arm's video decoder was fine-tuned too (known confound F7), but the drift is arm-independent: primary-set video rec_full is 783.05–783.27 (s40) and 815.86–815.98 (s41) across the four arms, and the final validation is −2 to −3 nats versus step 0 for every arm. | audit `communication`; `d1.json` rec_full; training logs |
| RM-CE estimation | **Correct, with a device-level fragility.** The GPU evaluation's per-mask RM-CE equals `lik_batch`'s plan_rmce (asserted at run time). Recomputing in fp32 on the CPU (32 contexts, MEAS and RANDB s40) reproduces RM-CE within 0.011 nats per context wherever z* is identical. But z* itself differs between CPU and GPU in 0.65% of slots (4 of 32 contexts). Every disagreement is a near-tie: top-2 logit margin ≤ 0.027, against a median of 1.57 where they agree. Δ(RANDB − MEAS) is 1.5925 on the CPU and 1.5927 on the GPU over the 28 contexts with identical z*. Within one device every arm uses the same z* (agreement with SDd = 1.0 in all arms), so comparisons stay paired on identical targets. | audit `rmce_repro` (criterion revised after a first failing run; §3.3) |
| Generation evaluation | **Correct.** Every arm and every item (k0..k2, r2, xdec) uses the identical primary context ids in the same order. Realization keys are 80_501..3, 80_511 and 80_601, as preregistered. The real detector was used (GPU smoke and full run). Scoring reuses S1's `hrc_eval.score_det` unchanged. | audit `pairing`; `gen_gpu_smoke.json` |
| Paired bootstrap | **Correct.** Differences are formed per context (after averaging over keys), then resampled over contexts: 2,000 resamples, percentile 95% CI. With 5 other bootstrap seeds and a normal approximation, no gating contrast changes its pass/fail status. The closest call is C1 at s41: the LEGAL(MEAS − DENSE) lower bound ranges over −0.0260 to −0.0239 across variants, against the −0.03 threshold. | audit `bootstrap` |
| Cross-decoding and consistency | **Correct.** xdec and gen_k0_r2 realize exactly the gen_k0 plans (bit-identical z) with the common untouched SDd decoder and the second realization key respectively. Consistency is the mean tracked-position distance between the two realizations of one plan. | audit `pairing`; test `sd_d_xdec_cpu` |
| Do the committed JSON results reproduce the decision rules? | **Yes.** Re-running `analyze` on the stored files reproduces `d1.json` exactly (max difference 0.0, no structural mismatch). An independent re-implementation of PREREGISTRATION §6 from its text gives A PASS, A-SUFFICIENT false, C1 PASS, C2 FAIL, R2, identical to `decide()`. | audit `analysis_repro`, `decision_repro` |

### 3.3 Bugs, discrepancies and limitations

**Bugs affecting committed results: none found.**

Bugs found and fixed before run 2 are already disclosed in PREREGISTRATION §0:
- the resume path skipped a validation;
- the CPU tests ran the detector on the GPU;
- the mid-job cap checks were untested.

In this audit, the only failing check was my own first reproduction criterion, not the pipeline. `rmce_repro` initially
required bit-identical z* on CPU and GPU. Near-tie argmaxes made that impossible, and the failure was a true
observation. The criterion was changed, after seeing that failure, to "disagreements only at near-ties, RM-CE equal on
identical targets, same Δ". This is a software-audit criterion; no scientific threshold was involved.

**Discrepancies (reporting and documentation; none changes a decision):**

1. **Pre-specified label not applied.**
   - `APPROACH_D_DESIGN.md` §7 row 10: "if agreement < 0.9, C is labelled 'confounded by code mismatch'".
   - Agreement was 0.708 (s40) and 0.600 (s41), identical across arms because the encoder is frozen and the validation
     set and keys are fixed.
   - `decide()` and `d1.json` do not apply this label. It is applied here and in PREREGISTRATION §10.
2. **Secondary metrics without CIs.**
   - PREREGISTRATION §5 says the secondary metrics are "reported with CIs". `d1.json` gives point estimates only for
     DET_px, VREF_dist, IDN and COV/ceiling.
   - The CIs were added afterwards by `hrc/hrc_sd_d_secondary_ci.py`: same files, same bootstrap; estimates match
     `d1.json` to 4e-16. Output `results/hrc/sd_d/d1_secondary_ci.json`. Not gating.
3. **Secondary items not reported:**
   - training and inference FLOPs: identical across arms by construction, because gating is masking, not pruning
     (implementation plan F12), and so not informative;
   - sample-versus-argmax agreement: training validation logs only;
   - ρ = 0.10 / 0.40 CPU masking of DENSE: not done.
4. **`B: null` in `d1.json`.** The rule code returns None when ADAPT is absent. The correct reading is **"not run (D3
   not authorized)"**. This is not "NOT_RUN (conditional on A)", because A passed.
5. **Stale text.** Corrected in this commit, with the originals kept:
   - status lines saying "proposed / not approved / not launched" in PROTOCOL §16, DESIGN and the implementation plan;
   - the §16.3 stop-rule summary and the `DAMAGE_NATS` comment, which still described the step-250/500 damage stop
     that amendment 1 replaced;
   - the 1.90 h cap where 2.20 h applies.
6. **Row count.** PREREGISTRATION §3 and DESIGN §5 say "14 rows"; the implemented rule gives 15. Clarification 1
   already records this.
7. **IDN row count.** IDN is averaged over keys before contexts, so a context drops out if any of its three keys is
   undeterminable. n = 692–708 of 768. This is a minor selection, identical in rule across arms; not gating.

**Scientific limitations (not bugs):**

1. **One random graph per seed.**
   - RANDB is a single preregistered draw per seed. All CIs resample contexts only, so they capture uncertainty over
     contexts, not over random-graph draws.
   - A claim against "block-matched random graphs in general" rests on one draw per seed.
   - Untrained evidence suggests draw-to-draw variation is small relative to the gap. In the D0b pilot, three
     block-matched draws spanned 0.17 nats (s40) and 0.32 nats (s41), against measured-versus-block gaps of 1.60 and
     2.36.
   - The RANDB overlap with MEAS was typical (above).
   - Trained draw-to-draw variance was not measured.
2. **Two seeds.** Each seed changes the whole pipeline: the SDd model, the measured graph, RANDB and the data stream.
   The result is two replications, not a population estimate.
3. **RANDB matches blocks, not degrees.**
   - At s40 the measured graph has hub sources: out-degree SD 3.76, against 1.38 for RANDB. This matches the coarse-slot
     hubs in the exploratory dependency map.
   - Part of the MEAS advantage may therefore be which slots broadcast, not which pairs are connected.
   - The D0b pilot suggests degree alone explains little (degree-preserving random graphs without block matching
     were close to uniform), but block-and-degree-matched controls were never tested.
4. **Measured graph aligned with the initialization.**
   - MEAS was measured on SDd, and every arm starts from SDd, so MEAS starts aligned with its model. A asks whether
     the advantage survives 1,000 identical steps; it did.
   - Exploratory swap: the RANDB-trained model does better with the MEAS graph than with its own (14.78 versus 15.68
     at s40; 16.20 versus 17.78 at s41), although it was trained on RANDB.
   - Training does adapt a model to its graph: the MEAS-trained model under RANDB's graph is 1.4–2.1 nats worse than
     the RANDB-trained model.
   - But that adaptation is smaller than the structural gap. This supports "the measured edges are better for this
     concept representation", not "the task requires these edges".
5. **Training on the metric.** Every arm was trained on RM-CE itself. Comparisons between arms are fair, but RM-CE gains
   are the least informative possible success.
   - The f22-schedule conditional CE, which is closer to generation, shows the same ordering: MEAS 17.15 versus RANDB
     18.72 (s40); 20.25 versus 21.97 (s41).
6. **Code mismatch.**
   - The plan prior is trained on argmax codes z*. The decoder is trained on posterior samples, which differ from z*
     in 29% (s40) and 40% (s41) of slots.
   - RM-CE targets are therefore not what the decoder consumes, and z* flips under tiny numerical changes at near-ties
     (§3.2).
   - This limits what RM-CE says about generation and is the main reason C carries the "confounded" label.
7. **Only one-third of open edges carry information at any moment.**
   - Under the RM masks, an open edge i → j into a hidden target j carries information only if source i is visible.
     That is true for 34% of such edges, for MEAS, RANDB and DENSE alike, so about 19 of MEAS's 110 edges per mask.
   - A fixed graph spends most of its budget on hidden sources. This is a property of fixed graphs under random
     visibility, and it motivates the state-dependent variants in the next design.
8. **Graph selection under one visibility state, evaluation under another.**
   - MEAS was selected by leave-one-out dependence I, which hides only i and j and keeps everything else visible.
   - RM-CE averages over |H| ~ U{1..24}.
   - Redundant predictors have low leave-one-out I (each covers for the other) but matter when their partner is hidden.
     That is the same mechanism as S1's collapse.
9. **Generation is insensitive to the plan graph in this domain.**
   - EMPTY, whose plan slots are independent given the context, generates videos as legal and as close to references
     as DENSE. This holds in S1 and again here.
   - The 12–17-nat RM-CE spread between DENSE and EMPTY maps to at most 0.04 in LEGAL or VREF, and that difference
     favours EMPTY.
   - C2 was therefore close to untestable in this domain, as `APPROACH_D_DESIGN.md` §8 predicted.
10. **Power.** The half-width of the generation CIs is about 0.02, as the design estimated. Smaller effects are not
    detectable. See §4 for what the intervals do exclude.
11. **dev2 reuse.** dev2 is a development set. Its four context ranges now have all been used by D0, D0b or D.
    No Approach D result is confirmatory in the sealed-set sense, and a new experiment needs a fresh pool.

## 4. Results

### 4.1 Plan prediction (RM-CE, primary set dev2 1280..2047, n = 768; nats per context, lower is better)

| seed | MEAS | RANDB | DENSE | EMPTY | Δ RANDB − MEAS [95% CI] | retention MEAS / RANDB |
|---|---|---|---|---|---|---|
| 40 | 13.97 | 15.68 | 10.54 | 22.70 | +1.71 [1.51, 1.90] | 0.72 / 0.58 |
| 41 | 15.68 | 17.78 | 12.49 | 29.07 | +2.10 [1.86, 2.36] | 0.81 / 0.68 |

- **Supporting numbers** (exploratory and secondary, from `d1.json`):
  - secondary set (dev2 256..1279): MEAS 14.14 versus RANDB 16.04 (s40); 15.69 versus 17.94 (s41);
  - f22-schedule CE: as in §3.3 limitation 5;
  - with every slot hidden (|H| = 24) all arms are within 1 nat of each other (no visible parents), as they must be;
  - at |H| = 1: MEAS 7.4 versus RANDB 10.3 (s40).
- **DENSE after training:** its own top-110 dependence edges overlap MEAS with Jaccard 0.47 (s40) and 0.57 (s41). MEAS
  edges carry 56% and 67% of DENSE's dependence mass.

### 4.2 Generation (self-decoding, 3 keys, n = 768)

- Intervals are 95% CIs.
- The gating contrasts are in `d1.json`. The per-arm values with CIs and all secondary contrasts are in
  `d1_secondary_ci.json`.

| contrast (MEAS − X) | s40 LEGAL | s40 VREF | s41 LEGAL | s41 VREF |
|---|---|---|---|---|
| − DENSE (C1: lower bound ≥ −0.03) | +0.020 [−0.001, 0.040] | +0.023 [0.004, 0.040] | −0.003 [−0.025, 0.017] | +0.024 [0.007, 0.042] |
| − RANDB (C2: ≥ 0.02, lower bound > 0) | −0.020 [−0.041, 0.000] | −0.006 [−0.025, 0.013] | −0.013 [−0.033, 0.005] | +0.003 [−0.012, 0.020] |
| − EMPTY (C2) | −0.021 [−0.042, −0.000] | −0.012 [−0.031, 0.007] | −0.011 [−0.032, 0.010] | −0.010 [−0.028, 0.008] |

- **Cross-decoding:** no LEGAL or VREF contrast excludes 0.
- **Post hoc reading (not a preregistered equivalence test):** all eight upper bounds of the C2 self-decoding contrasts
  lie below the 0.02 benefit margin (largest 0.0195). At 95% confidence, a MEAS benefit of the preregistered size over
  RANDB or EMPTY is excluded for both metrics at both seeds. So the C2 failure is not only "not detected".
- **Secondary (not gating):**
  - trajectory error orders EMPTY < RANDB ≈ MEAS < DENSE at both seeds. The differences are below 0.1 px on an error
    of about 2 px;
  - coverage: MEAS > EMPTY at both seeds (+0.065 and +0.026 of ceiling), with no difference from RANDB or DENSE;
  - identity failure: no difference between arms;
  - realization consistency: no difference except MEAS versus EMPTY at s41 (−0.12 px [−0.24, −0.004]).
  - None of these changes the reading.

## 5. Interpretation

### 5.1 What is established, and what it licenses

- **Licensed (R2):**
  - the measured selective dependencies are real predictive structure for this concept representation;
  - it survives identical training against a block-matched random control at both seeds;
  - sparse plan priors at 20% density lose no video quality relative to dense.
- **Not licensed:**
  - any generative benefit of selective dependencies;
  - "hierarchical" or "coarse-to-fine" structure: the graphs are mostly within-level, and no block ablation was done;
  - any claim about random graphs in general beyond the one draw per seed;
  - anything about adaptive or learned gates (D3 not run);
  - sealed-set results.
- **Sufficiency:** the measured graph is not a sufficient summary of the dense model's plan dependence by the
  preregistered standard (0.72 at s40 < 0.75).

### 5.2 Label applied now (pre-specified, not applied by the code)

The C results (C1 PASS, C2 FAIL) are **"confounded by code mismatch"** (`APPROACH_D_DESIGN.md` §7 row 10; agreement 0.71
and 0.60 < 0.9). This weakens C1 as evidence that sparse plans are harmless for the *intended* codes. It does not rescue
C2: no generative benefit appeared under either decoder.

### 5.3 Status of D3 and of the generative question

- **D3 (ADAPT):** not run.
  - Its preregistered Lagrangian controller failed its CPU test before any result (PREREGISTRATION §0, clarification 2).
  - Running it would need a reviewed controller fix and the `SD_D3_APPROVED` marker.
  - The D allowance has 1.01 h left.
  - Recommendation: **close D3 as not run**. Its question, whether a learned graph beats the measured one at fixed
    density, is asked more cleanly by the budget-by-construction arms of the next design, without a Lagrangian.
- **Generative benefit:** untested beyond C2, and untestable in this domain while generation ignores plan structure. A
  generative claim needs a domain where plan dependencies change outcomes (S4, not approved) or a demonstration that
  the decoder is plan-sensitive here.

## 6. Files

- **Results (unchanged):**
  - `results/hrc/sd_d/d1_rmce.json`, `d1.json`;
  - `results/hrc/sd_d/gen_gpu_smoke.json`;
  - `results/hrc/sd_d/run2/` and `results/hrc/sd_d/run1_safety_stop/`.
- **Added after the result (reporting and audit only):**
  - `results/hrc/sd_d/d1_secondary_ci.json` (`hrc/hrc_sd_d_secondary_ci.py`);
  - `results/hrc/sd_d/audit/audit_d1.json` (`hrc/audit_sd_d.py`);
  - `results/hrc/cd_design/bounce_precheck.json` (`hrc/cd_bounce_precheck.py`, exploratory, for the next design).
