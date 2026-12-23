# R-NCM v2: experiment roadmap

2026-12-23. **Status: awaiting approval. No GPU work has been launched.**

Related documents:
- architecture: `ARCHITECTURE.md`;
- branch logic: `DECISION_TREE.md`;
- costs: `COMPUTE.md` (numbers from `compute.py`);
- risks: `RISKS.md`.

Every experiment is labelled with one of three types:
- **CONFIRMATORY**: preregistered criteria, decided once, never re-run to pass.
- **MEASUREMENT**: an estimate with no pass/fail criterion. It feeds a later decision.
- **EXPLORATORY**: a redesign or an open question. Its results are labelled and cannot support a headline claim until a later confirmatory experiment repeats them.

---

## 0. Protocol common to all experiments

### 0.1 Data and splits (stages S and I)

| split | source | use |
|---|---|---|
| train | MNIST train digits; coupled simulator, seed 0 onwards, generated on the fly | training only |
| val | MNIST test digits, seed 1234, 2,048 contexts | early stopping is **not** used; training-curve monitoring only |
| dev-test | MNIST test digits, seed 2468, 2,048 contexts | every preregistered decision |
| **final test** | MNIST test digits, seed 4321, 2,048 contexts | **opened once per stage**, after all of that stage's decisions are recorded. Its numbers are reported and never used to choose anything |

Stage R uses each dataset's official train/test split. A dev split is cut from train (5%, by fixed video IDs) for decisions.

### 0.2 Metrics

All metrics are computed with the existing probe (`ncm_mac/src/probe.py`): tracking, legality and identity.

**Primary validity metrics.** These never penalize a valid alternative future.

| name | definition |
|---|---|
| **ILL** | fraction of generated videos with at least one illegal transition (`probe.score` → illegal; legality from the per-context state graph) |
| **IDN** | identity error: 1 − the probe's identity agreement across frames (digit classifier on tracked crops) |
| **DET** | position error in px on *determined* frames, where the future is unique (before any possible bounce). These are the only frames where a comparison with the recorded future is legitimate |
| **COV** | recall over valid futures. For each of 256 dev contexts: K = 16 model samples and M = 64 simulator futures (`diversity.true_futures`). A simulator future is covered if some model sample's tracked trajectory is within ε of it (RMS px over generated frames). COV is the mean covered fraction |
| **PREC** | fraction of model samples that are legal and lie within ε of some simulator future in a larger set (M = 1,024) |

ε is fixed in E0 as the 99th percentile of the probe's tracking error on simulator videos, before any model is evaluated.

**Secondary metrics.**
- FVD-2048 with the local I3D (`ncm_mac/src/fvd.py`; features `real_i3d_test2048.npy` for test, recomputed for dev);
- per-frame PSNR and LPIPS-free SSIM, best of 16 (for comparability with SVG-style papers only);
- the spread ratio `free_spread / true_free_spread`;
- energy (`probe.score`).

**Tokenizer metrics.**
- val PSNR and rFVD;
- code usage per group;
- D_g, the influence map, swap accuracy and composition (ARCHITECTURE.md §B4).

**Edit metrics** (noise-coupled; Twin Rollouts Definition 2, made exact in a discrete sampler).
- Every sampling draw comes from a Gumbel table keyed on (context, token position, step). The factual and edited runs share the table, so they differ only by the intervention.
- **EFF:** the edited object's post-event trajectory is legal and differs from the factual one by more than ε. Rate.
- **LOC-o:** mean tracked state change of the non-edited objects, in px. 0 is ideal in SM-MNIST, and stage I uses the simulator's descendant set.
- **LOC-t:** change in frames before the event time t_k, in px. Should be 0.

**Efficiency.** Generator forward passes per video, analytic FLOPs, and measured wall-clock per 1,024 videos.

### 0.3 Matched compute

An arm comparison is **matched** if all four hold:
1. training FLOPs (from `compute.py`, updated with E0's measured counts) are within ±5%;
2. generator block parameters are within ±10%;
3. inference uses the same number of generator forward passes per video;
4. tokenizers have the same number of bits (340 tokens × 10 bits in stages S and I).

Paired tokenizer arms therefore see fewer distinct videos. This is intended, and Q-unpaired controls for it.

### 0.4 Statistics

- The unit is the context, nested in the training seed. Arms are compared **paired** on the same contexts, with the same Gumbel tables where the sampler allows it.
- 95% CI: two-level bootstrap (seeds with replacement, then contexts within each seed), 10,000 resamples.
- **Supported** requires all of:
  - (a) the CI excludes 0 in the predicted direction;
  - (b) the sign agrees in every training seed;
  - (c) the relative effect is at least the preregistered minimum effect size (MES).
- Holm correction across the primary metrics *within* each experiment.
- **Non-inferior:** the upper CI bound of the degradation is at most the margin.
- **Power rule.** After E2, the seed standard deviation of each primary metric is known. If the CI half-width expected with 3 seeds exceeds 0.8 × MES for a confirmatory comparison, I will **propose** 5 seeds. That is a budget increase, so it needs the user's approval. Otherwise the experiment runs with 3 seeds and may end "inconclusive".

### 0.5 Preregistration and integrity

- Before each confirmatory experiment, `rncm/prereg/E<n>.md` copies that experiment's criteria from this file. It adds any numbers that earlier experiments fix (ε, MES after the power rule, training budgets).
- The file is hashed (SHA-256), the hash recorded in `PROGRESS.md`, and both committed and pushed **before** training starts.
- Changing a criterion after that point is a protocol change and needs the user's approval. The original verdict is still reported.
- No hyperparameter sweeps. Every loss weight, learning rate and schedule is fixed here or copied from the cited method. Learning rate: 4e-4, AdamW, cosine decay, 2% warm-up, batch 32 for generators and 16 for tokenizers (the settings of `ncm_mac`).
- A failed experiment is never re-run with changes until it passes. A redesign is a new, separately labelled experiment.

### 0.6 Execution rules

- **GPU sharing.** The GPU is shared with other people's programs. I never stop or touch a process I did not start.
- **Memory.** Every job sets `torch.cuda.set_per_process_memory_fraction` to the 20 GiB cap and checks free memory before launch. If another program holds the memory, the job waits rather than competing.
- **Technical failures stop the chain.** Non-finite loss, a failed leakage test, an OOM, or a determinism check off by more than tolerance all stop the run. They are reported, not patched silently.
- **Ledger.** GPU time is logged per job in `rncm/results/gpu_ledger.json`. The chain stops if a stage reaches 110% of its approved budget.
- Results, checkpoints and logs are kept. Checkpoints stay local (`rncm/runs/`, gitignored); summaries and JSON go to git. Every step is pushed.

---

## E0. Infrastructure and technical validation (gate). Type: CONFIRMATORY (technical)

**Question.** Do the new data, models, metrics and samplers do what they claim, with no leakage?

**Why it matters.** Every later result depends on the coupled simulator, the validity metrics and the masking. The ncm_revisable pilot and the states proof of concept both failed for reasons a gate like this would have caught earlier.

**Implementation.** Mostly CPU, plus at most 1 GPU-h of smoke and overfit runs.

1. **`simcoupled.py`.**
   - (a) Marginal equivalence with `make_batch`: χ² tests on post-bounce (dx, dy), bounce counts per video and first-bounce times, on 200k videos each; all p > 0.01, with Holm correction.
   - (b) Coupling: in 10,000 pairs, frames before t_k are identical, the other digit is identical in every frame, and exactly one noise entry differs.
   - (c) Factorial quadruples: D equals the composition of B's and C's changes, exactly, in state space.
2. **Metrics.**
   - (a) ε is fixed from probe tracking error on 4,096 simulator videos.
   - (b) Simulator futures as "model": ILL = 0, PREC ≥ 0.99, COV ≥ 0.95. If not, the metric is broken.
   - (c) Known-bad videos (teleports, swapped identity, frozen digit), injected and labelled: ILL and IDN must flag ≥ 95%.
   - (d) FVD: real vs real (dev vs test) is below the value for a trivially bad model (copying the last frame), and it reproduces gen_ncm_10k's test FVD 66 within ±5.
3. **Leakage tests** (unit tests, `rncm/tests/`).
   - In AO, the logits at masked positions are invariant to the masked input codes: the gradient is exactly 0, and swapping a masked code leaves the output bit-identical.
   - In tokenizers, decoder output depends only on quantized tokens. A perturbation of pre-quantization activations that leaves the codes unchanged changes the output by 0.
   - Q-m masks are computed from codes only.
   - Coupled Gumbel tables: the factual sampler run twice gives bit-identical videos.
4. **Overfit checks** (GPU, 64 videos).
   - Each tokenizer: val PSNR on those videos > 30 dB within 3k steps.
   - AO: ≥ 99% of masked codes recovered at r = 0.5.
   - Swap loss: on 64 pairs, swap error below the recon-limited floor + 1 px.
5. **FLOP counts.** Each model's FLOPs are measured with `FlopCounterMode`. `compute.py` is updated with the measured counts, and if any stage estimate moves by more than 20%, COMPUTE.md is re-issued for approval.

**Criteria.** All of the above pass → E1. Any failure → fix the code and repeat E0. Code fixes are allowed in E0 because they are bugs, not tuning. Each failure is logged in PROGRESS.md.

**Compute.** About 1 GPU-h. **What it teaches:** whether the instruments can be trusted. **Next:** E1.

---

## E1. Tokenizers: residual A* vs learned-query Q. Type: CONFIRMATORY (with a MEASUREMENT pilot)

**Question.** At equal bits and FLOPs, does a learned-query tokenizer give tokens with **more localized influence** than a fair residual tokenizer, without losing reconstruction?

**Hypothesis.** Q is non-inferior on reconstruction (margin 0.5 dB val PSNR; rFVD margin +10%). Its influence concentration (the fraction of a token's pixel change inside the most affected object's track) is higher by ≥ 0.10 absolute.

**Why it matters.** The proposal's diagnosis (residual codes are not independently meaningful) is testable here, directly and cheaply. If Q is not more local, a central premise fails.

**Components.** The A* and Q tokenizers (ARCHITECTURE.md §B3). A* includes stochastic quantizer depth, so the comparison is fair.

**Training.**
- **Convergence pilot** (MEASUREMENT): A* and Q, 1 seed each, up to 600k videos. Val PSNR is logged every 25k.
- **Budget rule** (fixed now): the budget is the first multiple of 50k videos at which val PSNR gained less than 0.1 dB over the previous 100k. Take the larger of the two tokenizers' values, cap 600k. The same budget applies to every stage-S tokenizer in E1, E3 and E6.
- **Main runs:** 2 seeds × {A*, Q} at that budget.

**Baselines and controls.**
- A*.
- The existing `tok_joint` (1,473 codes) as an anchor for reconstruction only. Its bits differ, so no comparison is claimed.

**Primary metrics.** Val/dev PSNR, rFVD, influence concentration.

**Secondary metrics.**
- code usage per group;
- reconstruction from groups ≤ g alone (does the coarse part mean something?);
- temporal extent of influence;
- D_g, via the probe AO, 0.3 GPU-h per tokenizer (included in the E3 cost).

**Criteria.**
- **Supported:** Q is non-inferior on PSNR and rFVD, and its concentration gain is ≥ 0.10 with a CI above 0, in both seeds.
- **Inconclusive:** non-inferior, but the gain is between 0 and 0.10, or the seeds disagree.
- **Failed (locality):** the concentration gain is ≤ 0 (CI).
- **Failed (reconstruction):** Q is worse by more than 0.5 dB.

**Compute.** 8.0 GPU-h.

**What it teaches.** Whether "learned query groups" are worth their complexity in this setting.

**Next.**

| outcome | next step |
|---|---|
| supported or inconclusive | E2 on A*, then E3 on Q |
| reconstruction failure ≤ 1.5 dB | continue, flagged; E3's non-inferiority comparison is then made against Q, not A* |
| reconstruction failure > 1.5 dB | one pre-declared fallback, run as EXPLORATORY: a 4-layer query transformer (about +15% FLOPs, matched by giving A* the same FLOPs via a wider Φ). If that fails too → node D1 (user review: drop Q and continue with A* only) |
| locality failure | still run E2, which does not depend on Q. Flag H3 as weakened. E3 still runs, because swap training might create locality that plain Q lacks |

---

## E2. Generator baselines, the factorization gap, and gate F. Type: MEASUREMENT + CONFIRMATORY (gate F)

**Questions.**
- (a) How much quality does parallel decoding within a level cost? This is the headroom for H1 and for any revision.
- (b) Does training one any-order (AO) model harm forward next-level prediction? This is gate F, which guards against a repeat of G3.
- (c) Seed variance, for the power rule.
- (d) Where do current models fail (ILL vs IDN vs DET vs COV)?

**Hypothesis** (for gate F only). The AO model's forward-pattern validation cross-entropy is within 2% of NCM-forward's at every group. AO sampled forward with s = 1 is non-inferior to NCM-forward on ILL and IDN (margin 5% relative).

**Why it matters.**
- If the step curve is flat, neither better token factorization (H1) nor Gibbs revision (H2) can raise quality on this data. Learning that early saves most of stage S.
- Our earlier NCM (one pass per level) vs MaskGIT (8 global steps) gap was within seed noise, so the headroom may well be small.

**Components.** On A* tokens:
- NCM-forward;
- MaskGIT;
- AO;
- continuous flow;
- and, as a continuity anchor needing inference only, the existing `ncm_mac/runs/gen_ncm_10k` and `gen_maskgit` on `tok_joint`.

**Training.** 4 arms × 3 seeds × 480k videos (3× the earlier 160k, whose FVD was still falling), with the settings of §0.5.

**Evaluation.**
- Step curves for AO and MaskGIT: s ∈ {1, 2, 4, 8} steps per group, plus global 16 and 32 steps.
- Flow at 8 and 16 Euler steps.
- D_g of the A* codes.

**Primary metrics.**
- Headroom Δ_ILL and Δ_IDN = metric(AO, s = 1) − metric(AO, s = 4), relative.
- Gate F cross-entropy ratios.

**Classification** (fixed now):

| class | rule |
|---|---|
| **H_big** | Δ_ILL or Δ_IDN ≥ 15% relative, with CI excluding 0 |
| **H_none** | both < 5%, with CIs including 0 |
| **H_small** | anything else |

**Compute.** 17.4 GPU-h.

**What it teaches.** Whether the bottleneck of discrete video generation on this data is within-level factorization, the tokenizer, or something else (long-horizon dynamics, identity). It also gives the baseline table.

**Next.**

| outcome | next step |
|---|---|
| H_big and gate F passes | E3 → E4 with H1 as the primary generation claim; E5 well motivated |
| H_small | continue; E4's MES for generation becomes 5% instead of 10%, subject to the power rule |
| H_none | node D2 (user review). H1 cannot be the generation mechanism here. E3 continues for H3 (control). Generation in E4 becomes secondary. Before E3, propose a pivot candidate, chosen by the failure profile in (d): for example, if IDN dominates, identity-anchored concept tokens as in C-JEPA's φ(z_{t0}) anchor |
| gate F fails | AO harms forward prediction, as G3 did. One pre-declared EXPLORATORY fallback: forward-pattern share 70% instead of 50%, 1 seed, then 3 seeds if it passes. If that fails too, revision uses a separate head with forward weights frozen, which needs user review (D2F) |

---

## E3. Intervention (swap) tokenizers. Type: CONFIRMATORY

**Question.** Does adaptive swap training on noise-coupled pairs make tokens that change one at a time under single interventions, beyond what the same videos without pairing give?

**Hypotheses.** Q-swap vs Q-unpaired:
- (H3a) swap error −30%;
- (H3b) unintended change LOC-o −30%;
- (H1a) D_g −10%.
- In all three: reconstruction non-inferior (0.5 dB) and code usage ≥ 80% of Q's per group.

**Why it matters.** This is the proposal's core new training signal, isolated from data quantity (Q-unpaired) and from pairing without coupling (Q-randpair).

**Components.** Q-swap, Q-unpaired, Q-randpair and Q-m. Q is reused from E1.

**Training.** 2 seeds each at the E1 budget, in matched FLOPs. Pairs make up 50% of the examples in Q-swap and Q-randpair.

**Primary metrics.**
- swap error of the changed digit after t_k (px);
- LOC-o;
- LOC-t;
- D_g;
- recon (non-inferiority).

**Secondary metrics.**
- composition error on held-out quadruples;
- fraction of degenerate selections (|Ŝ| ∈ {0, 340});
- influence concentration.

**Criteria.**
- **Supported:** H3a and H3b (Holm) both hold, with sign agreement in both seeds, and recon non-inferior.
- **H1-precondition met:** H1a holds as well.
- **Environment too easy:** Q-unpaired's swap error is already ≤ 1.5 × the recon-limited floor (the swap error of an oracle that decodes x^b's own codes).
- **Failed:** neither H3a nor H3b, and not "too easy".
- **Technical failure:** more than 50% degenerate selections.
- **Q-m kept** only if its influence concentration is ≥ 0.05 above Q and it is non-inferior on recon. Otherwise it is dropped, because the simpler model wins.

**Compute.** 9.1 GPU-h, plus the D_g probes (≈1.5 GPU-h, inside the 20% contingency).

**What it teaches.** Whether interventional pairing shapes discrete video tokens, and whether that shaping shows up as lower within-level dependence, which is what links it to generation.

**Next.**

| outcome | next step |
|---|---|
| supported and H1a | E4 with H1 as the primary claim |
| supported without H1a | E4, with the generation hypothesis demoted. Prediction: a controllability-only outcome |
| environment too easy | skip E4's swap arms. Move E7 (interacting world) earlier for the intervention question; E4 runs only Q vs A*. Node D3e |
| failed | node D3f. Drop swap training from the architecture (simpler wins). Continue with Q or A* into E4 and E5, where H2 does not depend on swap training. Report the negative result |
| technical failure | stop and report. A redesign (for example top-k selection with k = 1) is a new EXPLORATORY experiment and needs approval |

---

## E4. Generation with factorized tokens (H1). Type: CONFIRMATORY

**Question.** At matched compute, do swap-trained tokens improve generation validity, and does the improvement have H1's signature?

**Hypothesis.** AO on Q-swap vs AO on Q-unpaired:
- ILL or IDN improves by at least the MES (10%, or 5% after H_small) at 8 passes (s = 2);
- COV and FVD are non-inferior (5% relative);
- **signature:** the improvement at s = 1 minus the improvement at s = 8 is > 0 (CI).

**Why it matters.** This is the generation claim. Without the signature, a gain could come from anything that changes the tokenizer.

**Components.** AO on Q, Q-m (if kept), Q-swap and Q-unpaired. AO on A* is reused from E2.

**Training.** 3 seeds × 4 tokenizers × 480k videos.

**Primary comparisons.**
- Q-swap vs Q-unpaired (isolates the pairing);
- Q vs A* (isolates the query structure; secondary).

**Edit protocol** (H3 at the generation level).
- Q-swap: swap the Ŝ tokens of a coupled counterfactual encoding into the draft, then Gibbs-resample the descendants with the coupled tables.
- Baselines (A*, MaskGIT-style): **region re-mask**. Re-mask the k tokens with the highest influence on the target object's track, where k equals Q-swap's |Ŝ|, and resample with coupled tables.
- Metrics: EFF, LOC-o and LOC-t.

**Criteria.**
- **Supported:** the primary hypothesis passes with the signature.
- **Supported without signature:** the gain exists but is flat in s. That is a generation improvement whose cause is unexplained, so H1 is not supported. Report it honestly.
- **Controllability-only:** no generation gain, but EFF, LOC-o and LOC-t are better than region re-mask by ≥ 30% (CI).
- **Failed:** neither.

**Compute.** 18.2 GPU-h.

**Next.**

| outcome | next step |
|---|---|
| supported | E5 on the Q-swap tokenizer |
| supported without signature | E5 on Q-swap, plus an EXPLORATORY analysis of where the gain arises (per metric, per frame, near bounces vs elsewhere) |
| controllability-only | node D4c. E5 on the best generation tokenizer. The paper direction becomes control plus evaluation (RESEARCH_CONTRIBUTIONS.md, option B). Ask the user before stage I |
| failed | node D4f. Use A* or Q (the simpler one, if equal) for E5, and drop the intervention component |

---

## E5. Distribution-preserving revision (H2). Type: CONFIRMATORY

**Question.** At matched inference compute, does Gibbs re-sampling of drafted concepts improve validity without reducing coverage? Does fine-to-coarse feedback matter?

**Hypotheses.** At 16 passes:
- (H2a) R1 or R2 vs R0: ILL or IDN better by ≥ 10% relative, COV non-inferior (5%);
- (H2b) R1 vs R3: ≥ 5% better on the same metric (upward feedback);
- (H2c) R4 and R5 reduce COV by ≥ 10% relative vs R0. This is the negative control and documents diversity collapse.

**Why it matters.** It separates "revision helps" from "more compute helps" and from "re-masking helps", which is known prior work (ReMDM).

**Arms.** On the E4 winner's AO generator, without retraining unless noted. Two compute levels, 8 and 16 passes.

| arm | sampler |
|---|---|
| R0 | forward with s chosen to use all passes |
| R1 | forward (half the passes) + Gibbs `rand-g` (half) |
| R2 | forward + Gibbs `lowp` |
| R3 | forward + blind |
| R4 | forward + greedy argmax |
| R5 | forward + learned-target greedy revision (separately trained; ncm_bidir style) |
| R6 | SAR-style student-forced fine-tune (+10% training), sampled forward |
| R7 | MaskGIT at the same passes (from E2 or E4) |

**Primary metrics.** ILL, IDN, COV. **Secondary.** PREC, FVD, DET, spread ratio, wall-clock.

**Criteria.**
- **Supported:** H2a (Holm over ILL and IDN).
- **Feedback supported:** H2a and H2b.
- **Revision equals more steps:** R1/R2 vs R0 has a CI that includes 0 and the upper bound of the gain is < 5%.
- **Selection matters:** R2 beats R1 by ≥ 10% (CI).

**Compute.** 10.1 GPU-h.

**Next.**

| outcome | next step |
|---|---|
| H2a and H2b | E6, with the full model as candidate |
| H2a without H2b | keep revision as re-masking. Drop the cross-scale feedback claim from the paper; the model is simpler (blind regeneration is enough) |
| revision equals more steps | remove revision. Node D5r |
| selection matters | node D5, user review: reopen a cheap learned selection (not RL) as an EXPLORATORY experiment |
| R6 ≥ R1 | SAR-style training is the better fix. Adopt it, and report that revision is unnecessary |

---

## E6. Combination and simplification. Type: CONFIRMATORY (a, c) and EXPLORATORY (b)

**(a) Is training with upward patterns needed?**
- AO trained with forward and same-group patterns only (no coarse-masked/fine-visible patterns), 3 seeds, vs the full AO from E4.
- Both are sampled with the E5 winner sampler.
- **Supported** if the full model beats the blocked one on the E5 primary metric by ≥ 5% (CI).
- Otherwise the blocked (simpler) training is adopted.

**(b) Predictive regularizer on the tokenizer.** EXPLORATORY.
- A LARP-style prior loss from a small frozen-weight AR probe, with stop-gradient into the probe and a fixed weight of 0.06 (LARP's α).
- 2 tokenizer seeds and 3 generator seeds.
- Collapse monitor: code usage below 70% of Q-swap's in any group ⇒ report "collapse", as in EOSTok.

**(c) Full vs simplest-equal.**
- The full model (winner tokenizer + winner training + winner sampler) vs each single-component model.
- If the full model is not better than the best single-component model by the MES (CI), the paper's architecture is the simpler model.

**Compute.** 10.4 GPU-h.

**Next.** Stage S report (`results/STAGE_S_REPORT.md`), with the final-test numbers opened. Then **approval checkpoint AP2**.

---

## E7. Interacting-object world (stage I). Type: CONFIRMATORY replication, with an EXPLORATORY world-building step

**Question.** Do the stage-S winners hold when objects interact? Interactions make events dependent and make swap training non-trivial.

**World** (`simcoupled_int.py`, built and validated in an E0-style gate of its own, ≤ 1 GPU-h).
- 3 MNIST digits, rendered **opaque** in a depth order, so occlusion tests identity.
- Each digit has a circular collision radius of 12 px. Digit–digit collisions are elastic.
- Wall bounces are stochastic as in SM-MNIST.
- Each collision draws a coupled, indexed restitution r ∈ {0.6, 1.0}.
- 20 frames: 5 context and 15 generated.

**Validity checker.** Rule-based and independent of the noise:
- wall rule;
- conservation of momentum at collisions within the restitution set;
- no interpenetration;
- identity is preserved through occlusion.

**Coverage.** COV uses Monte-Carlo future sets (M = 256 per context).

**Locality.** LOC-o uses the simulator's **descendant set**: the objects whose trajectory changes in the coupled counterfactual, as in Twin Rollouts' D_t. Only non-descendants must stay unchanged.

**Arms.** 3 seeds each:
- MaskGIT;
- NCM-forward on A*;
- the stage-S winner;
- the winner minus its mechanism (Q-unpaired if swap won; R0 if revision won).

**Criteria.** As in E4 and E5 for the mechanisms that survived, with the same MES. Composition tests are **not** used: interactions break additivity.

**Compute.** 28.8 GPU-h.

**Next.**

| outcome | next step |
|---|---|
| replicates | AP3: approval for stage R |
| fails to replicate | report the stage-S claim as specific to non-interacting worlds. Node D7f, user review: pivot or stop |
| swap now helps where SM-MNIST was "too easy" | H1/H3 supported in the regime that matters; AP3 |

---

## E8. Real video (stage R). Type: CONFIRMATORY (E8a, E8c) and EXPLORATORY (E8b)

Before E8 starts, the user must approve the downloads of BAIR (and CLEVRER). These are datasets, not models, but the standing rules do not cover them.

### E8a. BAIR-64, 1 → 15 frames

**Protocol.**
- The standard FVD protocol as specified by MaskViT and MAGVIT. E0-R checks and records the exact sample count and conditioning before any model runs.
- E0-R also reproduces the real-vs-real FVD.

**Tokenizers.** Residual vs the winner tokenizer *type*: Q or Q-m. There are no simulator pairs, so swap training is unavailable.

**Arms.** MaskGIT, NCM-forward and the winner (with the E5 sampler if supported). 3 seeds each.

**Primary metric.** FVD at matched compute. **Secondary.** Step-curve signature, best-of-16 PSNR/SSIM, wall-clock.

**External anchors** (reported, not claimed): MaskViT 93.7 (189M); MAGVIT-B 76 (128M); MAGVIT-L 62 (464M).

**Criteria.**
- **Supported:** the winner beats both matched baselines by ≥ 5% relative FVD (CI over seeds × bootstrap of samples).
- **Non-inferior:** within 5%.
- **Failed:** worse by more than 5%.

### E8b. EXPLORATORY: swap training without a simulator

Q-tswap is trained on temporal sparse-change pairs: two 10-frame windows offset by 2 frames, with Locatello's selection unchanged. Generator, metrics and seeds are as in E8a.

### E8c. CLEVRER-64

Runs only if E8a is not "failed". The setup is as in E8a.

**Validity.** CLEVRER objects are flat-coloured, so they can be tracked by colour segmentation (validated in E0-R against the annotations; tracking error recorded). On generated videos:
- object permanence, from object counts per frame;
- collision plausibility, from velocity changes only at contact.

**Compute.** 89.9 GPU-h for BAIR; 89.9 GPU-h for CLEVRER.

**Next.** Paper decision (RESEARCH_CONTRIBUTIONS.md). Anything larger (Kinetics-600, higher resolution, more than 100M parameters) is outside the current resources and constraints and would need a new proposal.

---

## Summary table

| exp | type | depends on | GPU-h | user checkpoint after |
|---|---|---|---|---|
| E0 | technical gate | approval AP0 | 1.0 | only on failure |
| E1 | confirmatory + pilot | E0 | 8.0 | D1 on recon failure |
| E2 | measurement + gate F | E1 (A*) | 17.4 | **D2 if H_none or gate F fails** |
| E3 | confirmatory | E1 (Q) | 9.1 | D3 on technical failure |
| E4 | confirmatory | E2, E3 | 18.2 | **D4c if controllability-only** |
| E5 | confirmatory | E4 | 10.1 | D5 if selection matters |
| E6 | confirmatory / exploratory | E5 | 10.4 | **AP2: stage S report** |
| E7 | replication | AP2 | 28.8 | **AP3** |
| E8 | real video | AP3 + dataset approval | 89.9 per dataset | paper decision |

Stage S totals 74.2 GPU-h. Including a 20% contingency for D_g probes, re-runs of technical failures and contention, the approval request is **89 GPU-h for stage S**. See COMPUTE.md.
