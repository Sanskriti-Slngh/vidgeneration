# Learned selective self-correction for multiscale NCM: pilot design, revision 3 (implemented and CPU-tested; gates stage next)

Status: revision 3. Revision 2 fixed label validation, residual dependencies, loss consistency, P2, controls, compute and pools. Revision 3 adds shared feasible edit budgets, per-arm compute, bounded evaluation batches, stopping on a P1 failure, charging for runs killed from outside, and the metric disclosures (§7a). The code is `sc_core.py`, `sc_data.py` and `sc_run.py`; the CPU tests are `test_sc_cpu.py` and `test_sc_run_cpu.py`. The A2 revision line (G3 FAIL) and the independent-generator diagnostics are closed and their results are kept.
Budget: pilot ≤ 20 GPU minutes (56.0 of 90 used so far). No new downloads, no pretraining, no RL.

## 1. Literature findings that shape the design

**ProSeCo** (arXiv:2602.11590, read from the HTML v4; Sec. 5.2–7 and App. A–C were only available as a summary and are unverified).
- MDMs never learn to change unmasked tokens. A model trained only with the standard objective "does not learn to produce meaningful predictions at already unmasked token locations". Table 8: vanilla SFT plus correction sampling collapses, e.g. HumanEval 1.8 vs 72.6. **Correction must be trained, not just invoked.**
- Training examples come from the model's own predictions, not random corruption. The corrector input is the stop-gradient argmax of one denoiser pass on a noised sequence; the target is the clean token at **every** position (Alg. 1, Eq. 6). The correction loss is trained jointly with the usual loss and reuses its time weight. Two forward passes per step.
- Inference corrects the **whole** sequence every ω steps for S passes, with no confidence threshold. NFEs are reported: the best accuracy costs more compute than baseline, the fast setting less.
- What transfers: on-policy errors, stop-gradient drafts, explicit correction training, and reporting compute. What does not: tying weights to the generator, because our NCM must stay frozen.
- Where we differ deliberately: we correct **selectively** with an explicit detector, where ProSeCo re-predicts everything. diag_repr showed re-predicting everything loses most correct codes (retention 30–66%).

**SCoRe** (arXiv:2409.12917 v2).
- Fine-tuning on self-generated correction traces fails in two ways:
  1. Distribution shift: traces from fixed first attempts don't match the learner's own attempts.
  2. Behaviour collapse: the model learns to make no edits.
- The paper's own summary: "Training on on-policy data can fix (1), but not (2)."
- Its metrics are the ones to report: Δ(t1,t2), Δ^{i→c} (wrong→right) and Δ^{c→i} (right→wrong).
- Stage I keeps the first attempt fixed with a strong KL penalty to decouple the two attempts. Stage II adds a bonus α·(r2 − r1), with α = 10, which rewards flips and heavily penalizes right→wrong.
- SCoRe compares against parallel sampling (self-consistency) at matched compute.
- What transfers:
  - **A frozen NCM is Stage I in its strongest form:** the first attempt can't drift, so first-attempt distribution shift disappears.
  - Train on the frozen model's own drafts.
  - Counter collapse explicitly, and penalize right→wrong more than wrong→right.
  - Report the i→c / c→i transitions and the edit rate.
  - Compare at matched compute.
- RL is out of scope; the transition-weighted objective (section 4) is a supervised analogue of the shaped reward.

## 2. What the existing code and checkpoints give us

- **Frozen generator:** `ncm_mac/runs/gen_ncm_10k` (original NCM, 6.89M parameters) and tokenizer `tok_joint`. Neither changes, and normal generation stays bit-identical (checked in P0).
- **Draft:** the original decoding. Levels 0–2 are sampled at T = 1 and levels 3–7 are soft expected vectors. So the only stochastic decisions are the 36 coarse codes (1 + 8 + 27). Levels 3–7 are deterministic given those codes and the context. **The correction targets levels 0–2.**
- **Hidden states:** `RevNCM._forward_level` computes each level's last-layer states and discards them. A wrapper (new file, original code untouched) will return them, and must reproduce the drafts exactly.
- **Measured on the determined pool** (diag_indep), original NCM's draft codes match the truth exactly at L0 0.33, L1 0.09, L2 0.07. Argmax raises this to about 0.46 / 0.24 / 0.19.
  - **Exact mismatch is therefore unusable as an error label** (over 90% "errors" at levels 1–2, many of them near-equivalent codes).
  - Re-residualized true fine levels (an oracle) improved identity by +15 points and motion by −1.9 px, so coarse and fine content does carry semantics.
- **Reusable pieces:** the simulator (`sim.simulate`, `determined`), the probe (`locate`, `track`, `identity`), `reresidual`, the matched-seed machinery, the budget and ledger guard, and the incomplete-run handling.

## 3. Mechanism: a lightweight corrector beside the frozen NCM (`sc_core.Corrector`)

The corrector is a separate transformer: 3 layers, width 256, 4 heads. The 2-layer CPU-test instance has 2.9M parameters; the 3-layer one is about 3.7M, including 0.8M for the zero-initialized replacer heads and 0.46M for positions.

Input sequence, all built from the free-running draft and never from the truth:

| block | tokens | per-token input |
|---|---|---|
| P: context | 320 | NCM's last-layer prefix states |
| C: coarse | 36 (L0–L2) | Linear(NCM state) + Linear(codebook vector of the **drawn** code) + Linear([entropy, max p, p(drawn), log rank]) + type and position embeddings |
| F: fine | 1,437 (L3–7), or 405 (L3–5) if the profile requires | Linear(NCM state) + Linear(soft code vector used) + Linear([entropy, max p, 0, 0]) + embeddings |

Each coarse token has two outputs:
- **detector** g = σ(·);
- **replacer** = NCM's own draft logits + a learned delta, initialized to zero, so it starts exactly at NCM's argmax.

**Attention masks** (`Corrector._allow`):
- P → P only.
- Cross-scale: C → P, C, F.
- Blind: C → P, C only.
- F → everything.
- Same parameters and FLOPs in both variants. P never attends to F, so blind coarse outputs have no path from F. Tested: perturbing F changes blind outputs by exactly 0.0, and cross outputs by 0.058.

**Inference:**
1. Frozen NCM draft.
2. One corrector pass.
3. Flag where g > 0.5 (fixed in advance) and use the replacer's argmax at flagged positions.
4. Regenerate levels 3–7 with the frozen NCM from the corrected coarse codes (`sc_core.rerun`).

**Exactness, tested on CPU and checked again on GPU in P0:**
- `draft_feats` reproduces `RevNCM.generate_rev(mode='off')` bit for bit.
- `rerun` with the drawn codes reproduces the draft bit for bit.

## 4. Labels, targets and residual dependencies

**Code distance (`Equiv`).**
- `embed_level` is affine (linear upsampling + Phi convolution). So the latent change caused by changing one level-k cell from code a to code b is J_kᵀ(cb_a − cb_b).
- D_k(a, b) = ‖J_kᵀ(cb_a − cb_b)‖ is that change measured in the latent the decoder reads, not raw codebook distance.
- Tested: the table equals a directly computed one-cell latent change to within 1e-5.

**Thresholds τ_k** (gates stage, training pool only):
- For 1,024 training futures, compare each true code with the code of the same future shifted by 1 px (half in x, half in y). The shifted latent is re-residualized against the ORIGINAL parent codes, the same construction the labels use.
- τ_k = the 90th percentile of D_k.
- Reported for each level:
  - τ_k itself;
  - the share of zero shift distances;
  - the shift-distance quantiles;
  - random-pair distance quantiles, for scale;
  - the mean equivalence-class size.

**Limitations of the distance:**
- It is a latent distance at one cell, ignoring the decoder's nonlinearity.
- Phi spreads a cell's change to its neighbours, so the cell boundary is soft.
- Level 0 is one code for the whole clip.
- "1 px" is a physical but arbitrary tolerance.
- The class of a code depends only on its own level.
- P1 tests empirically whether these labels have decoded meaning.

**Residual dependency (`targets_chain`, mode `rr`).** Fine codes are residuals of their parents, so a level-k target is meaningful only relative to the codes actually used at levels < k. Targets are defined along the trajectory of **ideal selective correction**:
- t_0 = the true level-0 code.
- e_0 = D_0(drawn_0, t_0) > τ_0.
- parent_0 = t_0 where e_0, otherwise drawn_0.
- t_1 = the tokenizer residual code of the true latent given parent_0; and so on for level 2.
- Tested: with all codes wrong, the chain reproduces the true codes exactly. A wrong level-0 parent changes 31% of level-1 targets, so the dependency is real.
- The alternative, mode `true` (targets = true codes, ignoring parents), is compared in P1 (O1_rr vs O1_true). It is reported, not gated; `rr` stays the target by preregistration.

**Remaining approximation.** The corrector decides all levels in one pass. If it misses a level-0 error that the ideal chain would fix, its level-1 targets assumed the fixed parent. The rerun of levels 3–7 is always consistent with whatever coarse codes result, and decoded metrics are the final judge.

## 5. Training (`sc_run.train_step`)

**Data**
- Training-split MNIST digits; seed 20,261,224 + chunk.
- 12,000 fully determined contexts, filtered by simulator state before rendering. `sc_data.state_simulate` reproduces `sim.simulate` exactly, and rendering reproduces its frames (tested).
- On-policy: each step, the frozen NCM drafts a fresh sample for each of 32 contexts (no gradient, seeded per step).
- Both variants train on the same drafts in the same step, from identical initial weights.

**Loss.** Correctness is defined by one set everywhere: E(t), the equivalence class of the target. The four outcomes:

| case | condition |
|---|---|
| c→c | drawn ∈ E(t), and the final code ∈ E(t) |
| c→i | drawn ∈ E(t), flagged, and the replacement ∉ E(t) |
| i→c | drawn ∉ E(t), flagged, and the replacement ∈ E(t) |
| i→i | otherwise |

e = 1 ⇔ drawn ∉ E(t) ⇔ D(drawn, t) > τ. With qE = Σ_{c∈E(t)} q(c):
- L_rep = −log qE, on e = 1 positions.
- L_det = binary cross-entropy of g against e, positives and negatives averaged separately.
- L_out = (1 − g)·e + g·(1 − qE)·(e + α(1 − e)), with α = 2: the expected error after editing, right→wrong weighted α.
- The total is weighted over levels with the forward loss's weights (√l_k), normalized.

Evaluation uses the same E(t) (`transitions`). The earlier draft's E(drawn) is gone.

**CPU tests of the loss** (`test_sc_cpu.t6`):
- Each case has exact loss values: c→c kept 0; c→c replaced within the class 0; c→i α; i→c 0; i→i 1.
- Gradient directions at g = 0.5 are right: close the gate for a correct code with a bad replacement; open it for a wrong code with a good replacement.
- `transitions` classifies every case.
- Flagged-but-unchanged, and changed-but-not-semantically-changed, are told apart.
- The replacement loss still trains with the gate closed, so the model can't escape it by never editing.

**Settings:**
- AdamW: lr 3e-4, betas (0.9, 0.95), warmup 100, cosine to 10%, weight decay 0.05, clip 1, batch 32.
- Steps = min(3000, ⌊10 min / measured s per step⌋), from the profile.
- If fewer than 1,000 steps fit, F = levels 3–5; if even that fails, stop.

## 6. Shortcuts, distribution mismatch, diversity, leakage

**Shortcuts:**
- Confidence-only detection: E1, and AUROC against NCM confidence.
- Per-level base rates: AUROC is computed within level.
- Replacer equal to argmax: E5 and E6.
- Capacity instead of cross-scale information: the blind variant, at identical FLOPs, plus E3m at matched edits.

**Information content:**
- In a draft, levels 3–7 are deterministic functions of the coarse codes and context. The cross-scale variant tests reasoning over existing information, not new information.

**Distribution mismatch:**
- Rerunning levels 3–7 on corrected codes gives NCM true-like coarse codes it was trained teacher-forced on.
- Training only on determined futures teaches "assume determinism".
- Determined videos are mostly bounce-free.

**Leakage:**
- The truth is used only for labels, targets, τ (training pool) and scoring.
- Features come only from free-running drafts.
- Fixed threshold.
- Pools: **train** (training digits), **dev** (test digits, seed 86,420, 64 contexts: P1 only), **final** (test digits, seed 13,579, 256 contexts).
  - The final pool is loaded only in the eval stage.
  - The eval stage refuses to run until gates, P2 and training are complete.
  - The diag_indep pool (seed 97,531) is not reused.

**Diversity:** not testable on determined futures (section 9).

## 7. Arms (eval stage: final pool, 256 contexts × 4 matched-seed drafts)

| arm | which codes change | replacement |
|---|---|---|
| E0 | none | none (original NCM) |
| E1 | lowest NCM confidence, among positions where argmax ≠ drawn; **m\* actual changes** (shared budget, below) | NCM argmax |
| E2 | all coarse positions | NCM argmax |
| E3 | blind detector g > 0.5 | blind replacer |
| E3m | blind detector top-m\* among positions where its replacer ≠ drawn | blind replacer |
| E4m | cross detector top-m\* among positions where its replacer ≠ drawn | cross-scale replacer |
| E4 | cross-scale detector g > 0.5 | cross-scale replacer |
| E5 | cross-scale detector g > 0.5 | NCM argmax (is the learned replacer needed?) |
| E6 | lowest confidence among positions where the cross replacer ≠ drawn, m\* changes | cross-scale replacer (is the learned detector needed?) |
| E7 / E7c | 2 / 3 NCM drafts; keep the one with the highest NCM coarse log-likelihood | no oracle |
| O1 | ORACLE: labelled errors | re-residualized targets |
| O2 | ORACLE: all coarse | true codes |

- Every corrected arm regenerates levels 3–7.
- Each arm reports flagged, **changed** (code differs from the drawn one) and **semantically changed** (outside the drawn code's class) rates separately.
- Edit budgets are matched on actual changes, not flags.
- **Shared feasible budget.** For each video and level, m\* = min(m4, candidates of E1, E6, E3m and E4m), where m4 is E4's actual change count. Without the cap, an arm with fewer candidates than m4 would make fewer edits.
  - E1, E3m, E4m and E6 then each make exactly m\* changes. The code asserts this and the CPU test checks it.
  - The shortfall (Σ m4 − Σ m\*, and the share of video-levels with m\* < m4) is reported.
  - So matched comparisons never reward an arm for editing more.
- **P1 random control.** R_rand uses the same budget rule. Its candidates are positions where target ≠ drawn and its budget is O1's edit count, which is always feasible; the shortfall is reported and is 0 by construction.

## 7a. Metric disclosures and evaluation batching
- **Identity misses swaps.** The probe identity metric scores each frame against the label set, so it does not detect identity *swaps*. In the audit it scored 0.974 on true futures and 0.981 on swapped videos. Identity therefore cannot show swap errors.
- **Motion is anchored to observed context.** Earlier tracking was initialised from the true future positions. It is now anchored to the **observed** last context frame: digits are located in frame 5 and the tracker starts from that frame's state, which the model saw. That frame is then dropped and the error is measured against the true futures. This is the primary `motion`. The ground-truth-initialised version is reported as `motion_gtinit` (secondary).
- **Bounded batches.** Evaluation runs in chunks of B contexts. Every arm of a context uses the same draft, so per-context arrays are concatenated before the paired bootstrap. Detection bootstraps resample contexts by index.
  - B is fixed in the gates stage, from one 32-context chunk with untrained correctors.
  - Rule (preregistered): B is the largest of 256, 128, 64 and 32 whose linear projection of peak memory is ≤ 16 GiB.

**Metrics:**
- Probe identity, tracked motion error, share of digit-frames within 2 px, PSNR.
- Transition rates per level and pooled; right→wrong as a share of correct codes; wrong→right as a share of incorrect codes; replacement accuracy on flagged errors.
- Net i→c − c→i per video.
- Detection, per level: AUROC (cross, blind, 1 − p(drawn), entropy), precision and recall at 0.5, and context-bootstrap intervals for AUROC(cross) − AUROC(conf) and AUROC(cross) − AUROC(blind).

**Compute (`measure_compute`):**
- Measured GPU ms per video, end to end, for E0–E4, E7 and E7c. Each arm runs **only what it needs**:
  - E0: native `generate` + decode.
  - E1/E2: coarse-only draft (prefix + 3 level passes) + argmax/selection + regeneration of 5 levels + decode.
  - E3/E4: full draft keeping states + corrector + regeneration + decode.
  - E7/E7c: 2 or 3 native drafts with their coarse log-likelihood + pick + decode.
  - Every arm includes tok_joint context encoding. Baselines do no corrector feature extraction.
- The pass counts are recorded alongside.
- E7/E7c counts as compute-matched only if its **measured** time ≥ E4's. S4 uses the cheapest E7 variant that satisfies this; if neither does, S4 is reported as not testable.

## 8. Preregistered gates and criteria

**Gates stage** (stop on failure):
- **P0:** draft and regeneration exactness on GPU, blind isolation (exactly 0), distance tables finite.
- **P1** (dev pool, 64 contexts × 2 drafts; arms E0, O1_rr, O1_true, R_correct, R_rand, O1_L0–L2, O2):
  - **P1a:** base error rate per level in [0.05, 0.95].
  - **P1b:** O1_rr − E0 improves motion by ≥ 0.5 px, or identity by ≥ 3 points, with the interval excluding 0.
  - **P1c:** replacing the codes labelled **correct** (R_correct) recovers ≤ 25% of O1_rr's motion gain and ≤ 25% of its identity gain. Correct-labelled codes need no change.
  - **P1d:** O1_rr beats count-matched random positions (R_rand) on motion, with the interval excluding 0. The labels pick the positions that matter.
  - Also reported: O1_rr − O1_true (residual-dependency test) and per-level oracles.
- **Profile:** fixes the step count, the F block and the evaluation batch size.
- **A P1 failure** saves the full results as `selfcorr_gates.json` with status `gate_failed` and stops before the profile.

**P2** (overfit stage; 300 steps on 64 training contexts, tested on fresh drafts of the same contexts). **Both** variants must meet all of:
- detection AUROC ≥ 0.9 at every level;
- replacement accuracy on flagged true errors ≥ 0.8;
- i→c > c→i;
- decoded motion gain > 0 and ≥ 50% of O1's gain on the same drafts;
- identity not worse than E0 by more than 1 point.

**Final** (E4 = cross-scale; paired 95% bootstrap over contexts):
- **S1 selectivity:** net (i→c − c→i) per video > 0 with the interval excluding 0; c→i ≤ 5% of correct codes; AUROC ≥ 0.70 and ≥ AUROC(conf) + 0.03 at every level, with the interval excluding 0.
- **S2 semantics:** E4 has lower motion error than **E0 and E2**, and E4m than **E1** at the same edit count (intervals exclude 0), and identity is non-inferior to E0 and E2 (lower bound ≥ −1 point).
- **S3 cross-scale:** must hold at the **same actual edit count**. E4m − E3m has lower motion error (interval excludes 0) with identity ≥ −0.5 points, or higher identity (interval excludes 0) with motion ≤ +0.05 px. In addition, unmatched E4 − E3 must not be worse (motion ≤ +0.05 px, identity ≥ −0.5 points). Cross-scale value cannot come from making more edits.
- **S4 compute:** E4's motion error ≤ the matched E7 variant's + 0.1 px (upper bound).
- **S5 components** (sub-verdict): the learned detector contributes if E4m beats E6 on motion (same replacer, same m\*; interval excludes 0); the learned replacer contributes if E4 beats E5.

**Verdict:**
- **supported:** S1–S4 pass;
- **selective correction works, cross-scale value not shown:** S1, S2 and S4 pass, S3 fails;
- **not supported:** S1 or S2 fails;
- otherwise **inconclusive**.

Exact-code numbers are reported, but no criterion depends on them.

## 9. Path to stochastic futures (not in this pilot)

- **Errors relative to the set of valid futures:** e = 1 only if the draft code is outside every valid future's class, using candidates from `sim.futures`.
- **Target:** the nearest valid future's code.
- Valid alternatives are then never labelled errors, and gating changes only flagged codes.
- **To preregister then:**
  - free-frame spread ≥ 0.9× the uncorrected NCM's;
  - free-frame energy distance not worse than the uncorrected NCM's;
  - illegal-trajectory rate lower than the uncorrected NCM's.

## 10. Budget (GPU minutes; enforced in code and by an external kill)

| stage | cap | expected |
|---|---|---|
| gates (P0, τ, P1, profile) | 3.0 | ~2 |
| overfit (P2) | 2.5 | ~1.5–2 |
| train | 11.5 (steps sized for 10) | ≤ 10.5 |
| eval | 3.5, and whatever of 20 remains | ~2–3 |
| **total** | **20 (all `selfcorr_*` ledger entries)** | **~17** |

- A stage that stops writes `results/selfcorr_<stage>_partial_<time>.json`, labelled incomplete, never the final file.
- **Runs killed from outside are charged.** A running stage keeps a heartbeat marker, `results/selfcorr_running_<stage>_<t>.json`, updated at every deadline check.
  - If an external kill prevents the ledger write, the marker remains.
  - The next stage enters it in the ledger as `selfcorr_<stage>_killed` (last heartbeat − start + 30 s); an unreadable marker is charged the stage cap.
- Every stage refuses to overwrite existing results.
- Today 56.0 of 90 GPU minutes are used.
