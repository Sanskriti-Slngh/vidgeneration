# Learned selective self-correction for multiscale NCM: pilot design (for review; nothing implemented or run)

Status: proposal. The A2 revision line (G3 FAIL) and the independent-generator diagnostics are closed and their results are kept.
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

## 3. Mechanism: a lightweight corrector beside the frozen NCM

The corrector is a separate small transformer: 3 layers, width 256, 4 heads, about 2.5M parameters. Its input sequence is built from the draft:

| block | tokens | per-token input (all from the free-running draft; nothing from the truth) |
|---|---|---|
| P: context | 320 | NCM's last-layer prefix states (frozen, already computed for the draft) |
| C: coarse | 36 (L0–L2) | Linear(NCM state at that position) + Linear(codebook vector of the **drawn** code) + Linear([entropy, max p, p(drawn), rank of drawn]) + level and position embeddings |
| F: fine | 1,437 (L3–L7) | Linear(NCM state) + Linear(soft code vector that was used) + Linear([entropy, max p]) + embeddings |

Each coarse token has two outputs:
- **detector** g = σ(w·h), the probability that this code needs revision;
- **replacer** logits = NCM's own draft logits at that position + a learned per-level correction head, initialized to zero. At the start, the replacer therefore equals NCM's argmax (the A6 behaviour), which makes "better than argmax" measurable.

**Attention masks** (identical parameters and FLOPs in both variants):
- P queries attend only to P.
- **Cross-scale variant:** C and F queries attend to P, C and F.
- **Blind variant:** C queries attend to P and C only; F tokens are present but no coarse query can read them. There is no indirect path, because P never attends to F. An isolation test (perturb F, coarse outputs unchanged) is part of P0.

**Inference:**
1. Draft with the frozen NCM.
2. Run the corrector once.
3. At each coarse position with g > 0.5 (fixed in advance, not tuned), replace the code with the replacer's argmax.
4. Regenerate levels 3–7 with the frozen NCM from the corrected coarse codes. Fine codes are residuals of their coarse codes, so stale fine levels are never reused.

## 4. Training: inputs, labels, targets, losses

**Data**
- Training-split MNIST digits only, with a new simulator seed.
- Only fully determined futures, selected by simulator state (about 2.3% of draws).
- About 12k contexts, pre-simulated on CPU as positions plus glyph ids and rendered per batch.
- Evaluation uses the held-out test-digit pool already used in diag_indep (seed 97531), never seen in training.

**On-policy drafts**
- Every step, the frozen NCM drafts a fresh sample for each of 32 contexts (no gradient, step-seeded). This is ProSeCo's two-pass scheme with the generator frozen.
- These are exactly the drafts seen at inference, so the corrector sees no first-attempt distribution shift (SCoRe failure 1).

**Equivalence scale, fixed before training from training videos only**
- For each level k, compute the distance between the true code's codebook vector and that of the same future shifted by 1 px:
  - d(c, c') = ‖cb_k[c] − cb_k[c']‖;
  - τ_k = the 90th percentile of these distances.
- A difference smaller than what a 1-px shift typically causes counts as "the same".

**Labels and targets**
- **Error label** e_p = 1 if d(drawn code, true code) > τ_k.
- **Replacement target** = the true code. Its equivalence set E(t) = the codes within τ_k of the true code; the 1024×1024 distance table per level is precomputed.
- Targets are the true codes jointly (levels 0–2 together). If a lower level is kept because it is equivalent, the higher-level residual targets are only approximately right. Decoded identity and motion, not codes, are the final judge (section 6).

**Loss** (all weights fixed, no sweeps), averaged over levels with the forward loss's level weights:
- L_rep = −log Σ_{c∈E(t)} q(c), on error positions only: the replacer learns to fix, and near-equivalent codes aren't penalized.
- L_det = class-balanced binary cross-entropy of g against e.
- L_out = expected error after editing:
  - Σ_p [ (1 − g)·e_p + g·( α·(1 − e_p)·(1 − q(E(drawn))) + e_p·(1 − q(E(t))) ) ], with α = 2.
  - This is the supervised analogue of SCoRe's shaped reward. Flagging a correct code costs α × the probability of moving it outside its equivalence class (right→wrong). Flagging an error pays off only if the replacement is likely right.
  - It makes the detector flag only where the replacer can actually fix the code.
- **Total** L = L_rep + L_det + L_out.
- **Anti-collapse:** L_det and L_rep train regardless of the gate, so "never edit" can't satisfy the loss. The edit rate is logged every 50 steps.

**Settings, copied from the existing fine-tuning conventions:** AdamW, lr 3e-4 (fresh small module), warmup 100, cosine to 10%, weight decay 0.05, clip 1, batch 32. Both variants train **on the same drafts in the same step**, so draft compute is shared and the comparison is paired.

**Steps:** fixed by a rule set before profiling: steps = min(3000, ⌊11 min / measured seconds per step⌋).
- If that gives fewer than 1000 steps, the F block is reduced to levels 3–5 (405 tokens) for both variants before training.

## 5. Shortcuts, distribution mismatch, diversity, leakage

**Shortcut learning**
- (a) The detector could just learn "low NCM confidence ⇒ error". The confidence controls measure that; the learned detector must beat them.
- (b) It could learn per-level base rates. AUROC is reported **within level**, against a constant-prior baseline.
- (c) The replacer could stay equal to NCM's argmax. The 2×2 factorization below (detector × replacer) separates the two.
- (d) Cross-scale gains could come from extra capacity, not information. The blind variant has the same parameters and FLOPs.

**Information content**
- In a draft, levels 3–7 are deterministic functions of the coarse codes and the context. The cross-scale variant gets no new information, only NCM's computed consequences of its coarse decisions. That is the "reasoning over existing information" hypothesis.
- diag_repr found such natural fine levels add little when read by the A2 revision. The pilot tests whether a learned detector over NCM's states makes better use of them.

**Distribution mismatch**
- Rerunning levels 3–7 from corrected coarse codes gives NCM mixtures of its own draws and corrections. NCM was trained teacher-forced on (corrupted) true codes, so true-like codes are within its training distribution.
- Training only on determined futures teaches "assume determinism". That limits transfer to stochastic futures (section 8).
- Determined videos are mostly bounce-free, easy motion.

**Leakage**
- The truth is used only for labels, targets, τ and evaluation.
- Features come only from free-running drafts, never from teacher-forced passes.
- The prefix sees only the 5 context frames.
- Training uses training digits with a new seed; evaluation uses the held-out test-digit pool.
- The g > 0.5 threshold is fixed in advance.
- Selecting determined examples uses simulator state the model never sees.

**Diversity:** not testable on determined futures (there is one valid future). Section 8 handles the stochastic case.

## 6. Evaluation (held-out pool: 256 fully determined contexts × 4 matched-seed drafts)

| arm | detector | replacement | notes |
|---|---|---|---|
| E0 | none | none | original NCM, no correction |
| E1 | NCM confidence (lowest p(drawn)), **same edit count per video and level as E4** | NCM argmax | required confidence control, matched edit budget |
| E2 | all coarse positions | NCM argmax | the "sharpening" baseline that explained A2's gains |
| E3 | learned, blind | learned, blind | corrector that cannot see finer levels |
| E4 | learned, cross-scale | learned, cross-scale | main arm |
| E5 | learned, cross-scale | NCM argmax | 2×2: is the learned replacer needed? |
| E6 | NCM confidence (matched to E4) | learned, cross-scale | 2×2: is the learned detector needed? |
| E7 | two NCM drafts, pick by NCM's own coarse log-likelihood | — | compute-matched parallel-sampling control (≥ E4's compute) |
| O1 | ORACLE: true error labels | true codes | ceiling of selective correction (labelled oracle) |
| O2 | ORACLE: all coarse positions | true codes | ceiling of full coarse correction |

All corrected arms rerun levels 3–7.

**Metrics**
- **Detection:** within-level AUROC, precision and recall at g > 0.5, for the learned detectors and for confidence scores (1 − p(drawn), entropy).
- **Transitions:** i→c and c→i rates under the equivalence relation and exactly, edit rate, net per video.
- **Video:** probe identity against true labels, tracked motion error and share within 2 px, PSNR.
- **Compute:** NCM level passes, corrector passes and measured GPU ms per video.
  - E0: 8 passes.
  - E4: 8 + corrector + 5 rerun.
  - E7: 16.
- All compared with paired 95% bootstrap intervals over contexts.

## 7. Preregistered gates and success criteria

**Before training** (stop on failure):
- **P0 technical:** the wrapper reproduces NCM drafts exactly; blind isolation holds; the τ computation and the equivalence tables are finite.
- **P1 labels mean something:** base error rate per level between 5% and 95%. O1 must improve on E0 by at least +3 identity points or −0.5 px motion error; otherwise code-level correction doesn't matter semantically and we stop.
- **P2 learnability:** a 200-step overfit on 64 fixed contexts reaches within-level detection AUROC ≥ 0.9 on those contexts.

**Pilot success, held-out** (E4 = cross-scale corrector):
- **S1 selectivity:** for E4, i→c exceeds c→i with the interval of the difference excluding 0, and c→i ≤ 5% of correct codes. E4's within-level AUROC ≥ 0.70, and above NCM confidence by ≥ 0.03 at every level, with intervals excluding 0.
- **S2 semantics:** E4 has lower motion error than both E0 and E1 (intervals exclude 0), and identity is non-inferior to E0 (lower bound ≥ −1 point).
- **S3 cross-scale value (the hypothesis):** E4 − E3 has lower motion error or higher identity with the interval excluding 0, and is not worse on the other.
- **S4 compute:** E4's motion error ≤ E7's (non-inferior within 0.1 px) at no more than E7's measured compute.

**Verdicts:**
- **supported:** S1–S4 all pass;
- **selective correction works, cross-scale not shown:** S1, S2 and S4 pass, S3 fails;
- **not supported:** S1 or S2 fails.

Exact-code numbers are reported but no criterion relies on them alone.

## 8. Path to stochastic futures (not in this pilot)

- **Error relative to the set of valid futures:** e_p = 1 only if the draft code is outside every valid future's equivalence set. The candidate futures come from `sim.futures`, as in the A2 targets.
- **Replacement target:** the nearest valid future's code.
- A valid alternative draw is then never labelled an error, so the detector learns "physically inconsistent", not "different from the recording". Gating means only flagged codes change.
- **Criteria to preregister then:**
  - spread in the free frames ≥ 0.9× the uncorrected NCM's;
  - free-frame energy distance not worse than the uncorrected NCM's;
  - illegal-trajectory rate lower than the uncorrected NCM's.
- **Remaining risk:** on ambiguous positions the nearest-valid target can still pull toward common modes. That is why diversity must be measured directly.

## 9. Cost estimate (from earlier measurements; confirmed by a profile before training)

| item | GPU min |
|---|---|
| profile (20 steps) + P0 checks | ~1 |
| τ statistics + P1 oracle evaluation (E0, O1, O2 on the held-out pool) | ~1 |
| P2 overfit (200 steps) | ~1 |
| training (both variants, shared drafts; ≈ 0.25–0.35 s/step) | ≤ 11 (hard stop) |
| evaluation (10 arms, 1,024 videos each) | ~2 |
| **total** | **≈ 16, hard limit 20** |

The hard limit is enforced inside the script and by an external kill. Partial results are kept, and an incomplete run is labelled incomplete.

## 10. Files (to be written after approval)

- `ncm_bidir/selfcorr/`: corrector module, draft-with-features wrapper, data pool, training, evaluation, and CPU unit tests (masks, isolation, the loss on hand-made cases).
- No existing file changes.
