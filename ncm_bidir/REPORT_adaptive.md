# Adaptive hierarchical revision on a frozen NCM: consolidated report (Phase 1 done; Phase 2 passed; Phase 3 gate V FAILED; Phase 4 not run; post-gate-V exploratory CPU diagnostic; frozen-NCM line CLOSED)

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

## Phase 3: learned action-value from measured rollout outcomes: **gate V FAILED, stopped**

**Data** (`ad_run.py --stage collect`, then `collect_cpu`; `results/adaptive_collect*.json`, `adaptive_collect_raw.npz`, `adaptive_rewards.npz`).
- 1,536 training-pool contexts (MNIST training digits) × 8 sampled cells × 4 NCM candidates = **49,152 measured single edits**. Each edit was regenerated, decoded and scored.
- Half of the groups started from states already edited twice at random.
- The reward was fixed in advance: r = −Δmotion + 5·Δidentity − 0.5·Δvalidity. Ground truth enters only the reward.
- The edits replicate Phase 1 on a different pool: 19.8% beneficial and 33.1% harmful. The reward has mean +0.027 and 5–95% range [−0.62, +0.73]. Mean Δmotion is −0.023 px.
- Draft states and pre-edited states behave the same: 19.9% and 19.8% beneficial.

**Models** (`results/adaptive_train.json`).
- Two value networks, cross (reads the regenerated fine states) and blind. Identical initialization; 1,000 steps each (profiled); Huber loss.
- Trained on 1,344 contexts, validated on the 192 held-out contexts (the last 1/8 of the groups).

| held-out (192 contexts, 6,144 edits; 20.5% beneficial) | AUROC beneficial | Spearman with reward | Huber |
|---|---|---|---|
| value net, cross (fine-to-coarse feedback) | 0.520 | 0.052 | 0.138 |
| value net, blind | 0.526 | 0.054 | 0.138 |
| constant (training median) | — | — | 0.117 |
| best univariate feature: edit size D(cand, current) | 0.648 | — | — |
| entropy / 1 − p(current) / log ratio / p(cand) / −rank | 0.571 / 0.567 / 0.555 / 0.457 / 0.498 | — | — |

- Gate V required AUROC ≥ 0.68 and ≥ the best univariate feature + 0.03. **Neither model passes; the gate fails.** As preregistered, Phase 4 was not run.

**Bug or genuine failure?** A post-hoc diagnosis, which is not a criterion, is in `results/adaptive_gateV_diagnosis.txt`.
- On 192 of their *training* contexts, the models reach AUROC 0.78–0.79 and Spearman 0.64–0.67. The labels and features are aligned and the networks learn.
- On held-out contexts they drop to chance. Their held-out loss is *worse than a constant*.
- So this is memorization of per-context noise, not a pipeline fault: what makes one candidate useful in one context did not transfer to new contexts at this data scale.
- Cross and blind are indistinguishable, so there is no evidence that fine-to-coarse feedback carries usable information.
- Regularization, more data and architecture changes were **not** tried: that would be an unplanned search after a failed gate.

## Consolidated conclusion

**Demonstrated.**
1. Binary latent-distance error labels are a poor proxy for edit value. P1 FAIL is kept. 36% of beneficial edits sit at "correct" positions, and 67% of oracle fixes at "error" positions are not beneficial.
2. Coarse-code correction has real potential.
   - Oracle selective correction (P1): −1.33 px motion, +4.5 identity points.
   - Among the NCM's own top-4 alternatives, a beneficial edit exists at 38% of positions. Picking the best per position in hindsight and combining them gives −0.91 px per context, comparable to the beneficial oracle edits, and also improves identity (+3.7 points) and physical validity (−0.24 px).
   - Edits interact sub-additively, but combining them still beats the best single edit.
3. A clean, tested adaptive-revision framework on the frozen NCM: exact transitions, path independence, no-op checks, exact blind isolation, and Phase 1 reproduced to 1.7e-5 px.

**Failed.**
1. *Identifying* the useful edits at inference.
   - No NCM-internal signal predicts edit value: confidence, entropy, rank and probability all give AUROC ≤ 0.57.
   - The best is the tokenizer edit size, at AUROC 0.65.
   - A learned value network trained on 43k measured outcomes does not generalize to new contexts (held-out AUROC 0.52), with or without fine-to-coarse feedback.
2. Hence no learned policy was trained (Phase 3 RL) and none was evaluated (Phase 4).

**Not shown, and not to be claimed.**
- That adaptive or bidirectional computation beats fixed coarse-to-fine generation at matched cost.
- That fine-to-coarse feedback helps.
- Anything about stochastic futures.
- The pilot was also narrower than the full hypothesis: with a frozen NCM, fine levels cannot be revised meaningfully.

**Is adaptive hierarchical generation worth pursuing?** Not in this form. With the frozen NCM, the useful actions exist, but which one is useful looks largely context-specific and invisible to the model's own states. Simple value learning on this data does not recover it. A future attempt would need at least one of:
- (a) a generator whose coarse predictions can actually be conditioned on fine-level evidence, i.e. trained bidirectionally, not frozen;
- (b) a lookahead signal at inference (e.g. scoring candidate edits by regenerated fine-level likelihood), which needs its own compute-matched test against best-of-N;
- (c) much more outcome data with proper regularization, preregistered as a new experiment.

Given the earlier closed lines (A2 G3 FAIL, independent-generator diagnostics, P1 FAIL), the evidence so far does not favour learned cross-scale revision on this setup.

## Compute and artefacts

| run | GPU s |
|---|---|
| diag_util profile + run | 7.2 + 57.2 |
| adaptive p2 | 13.2 |
| profile (attempt 1, sizing fail) + profile2 | 12.6 + 12.4 |
| collect, stopped by me (charged from its heartbeat) | 71.0 |
| collect | 330.3 |
| train | 202.7 |
| **total this work** | **706.6 s = 11.8 min of the 28 allowed** |

- Ledger total is now 68.1 of the original 90 min. Peak memory ≤ 6.8 GiB. Every run had an external `timeout -s KILL`.
- Code: `diag_utility.py`, `ad_core.py`, `ad_run.py`. Tests: `test_diag_util_cpu.py`, `test_ad_cpu.py`, `test_ad_run_cpu.py`.
- Preregistration: `DESIGN_adaptive.md`, with 3 amendments. All were made before the outcomes they could affect, and all concern a loop rule or resource sizing.
- Results: `results/diag_util*.json`/`.npz`, `results/adaptive_*.json`/`.npz`, and the gate V diagnosis.
- Value checkpoints (`runs/adaptive_value_{cross,blind}.pt`, 11 MB each) and cached features (`runs/adaptive_collect_feats.pt`, 0.69 GB) are kept locally. `runs/` is git-ignored, as for all earlier checkpoints.

**Limitations.**
- One frozen generator and tokenizer; SM-MNIST with determined futures only.
- The identity metric is blind to identity swaps.
- The validity metric has a tracker noise floor of 1.1 px on true futures.
- Motion uses context-anchored tracking.
- Single-edit utilities were measured at 8 of the 36 cells per context.
- The reward weights were chosen a priori, not tuned.
- The value network used one architecture and one training length; failing to generalize does not rule out a better model or far more data.

## Post-gate-V exploratory CPU diagnostic (`diag_lite.py`, plan `DESIGN_lite.md`, results `results/diag_lite.json`)

**Status: exploratory.**
- Gate V stays **FAIL**, and no earlier verdict is changed.
- Neither value transformer was retrained, and no rollouts were collected. The data is the existing 1,536 contexts and 49,152
  measured single edits.
- No GPU: everything ran on CPU, with the GPU hidden. The analysis plan and the interpretation rule were committed (`50e3de6`)
  before any number was computed. The execution notes in `DESIGN_lite.md` list the deviations.
- **Validation:** grouped 8-fold cross-validation (all edits of a video in the same fold). On the gate V split (1,344 training and
  192 held-out contexts), the CPU forward of the saved transformers reproduces gate V's AUROC exactly (0.5203 / 0.526).
- **Features:** edit size, candidate probability, log ratio to the current code, candidate rank, entropy, max p, p(current), rank of
  the current code, level, and cell.

### 1. Is the Huber objective aligned with gate V?
Partly. It isn't the main problem.

| quantity | value |
|---|---|
| AUROC for "beneficial" of the **true** reward r | 0.919 |
| the same after removing each context's mean | 0.843 |
| share of r variance: between contexts / between positions in a context / between candidates at a position | 30% / 39% / 31% |
| share of edits with \|r\| > 1 (Huber's linear regime) | 5% |
| share of r > 0 edits that are *not* "beneficial" | 62% |
| std of the reward terms: −dmotion / 5·didentity / 0.5·dvalidity | 0.64 / 0.25 / 0.11 |

- **The Huber loss behaves like MSE.** With δ = 1 and only 5% of residuals above 1, the transformers were effectively regressing r
  by MSE.
- **A perfect regressor would still pass gate V.** The true r reaches AUROC 0.92 for "beneficial", so the target isn't misaligned
  in principle.
- **Two real mismatches:**
  - Gate V scores a thresholded label (dmotion ≤ −0.1 and didentity ≥ 0) that is narrower than r > 0.
  - Both the pooled loss and the pooled AUROC include the 30% of variance that lies *between* contexts. That variance is irrelevant
    to choosing an edit within a context.
- **Changing the objective changes almost nothing** (table below). This is decisive:
  - Logistic regression directly on "beneficial" reaches pooled AUROC 0.65, the same as edit size alone (0.63–0.65).
  - The ranking objectives do no better.
  - Every regressor has held-out MSE within 0.3% of a constant (for example, ridge 0.5627 vs 0.5629). That is R² ≈ 0.
- The bottleneck is information, not the loss: these inference-time features barely predict edit outcome.

### 2. Lightweight predictors (grouped 8-fold CV, out-of-fold)

| model | objective | pooled AUROC (ben) | within-context Spearman (32 edits) | within-position Spearman (4 cands) | within-context AUROC | top-1 is beneficial (base 19.8%) |
|---|---|---|---|---|---|---|
| edit size | none | 0.631 | 0.068 [0.054, 0.082] | 0.014 | 0.634 | 32.9% |
| ridge | MSE on r | 0.596 | 0.063 | 0.018 | 0.601 | 32.2% |
| linear | Huber on r | 0.617 | 0.074 | 0.018 | 0.620 | 32.7% |
| logistic | beneficial | **0.651** | 0.074 | 0.016 | **0.655** | 33.0% |
| linear RankNet | within-context pairs | 0.616 | **0.077** [0.063, 0.091] | 0.016 | 0.620 | **33.9%** |
| trees | MSE on r | 0.583 | 0.057 | 0.016 | 0.589 | 31.1% |
| trees | beneficial | 0.650 | 0.071 | 0.014 | 0.654 | 33.7% |
| trees | context-demeaned r | 0.588 | 0.062 | 0.012 | 0.592 | 30.8% |

- **Nothing reaches gate V's 0.68.** The best lightweight model (logistic) reaches 0.651 pooled AUROC under CV, against 0.631 for edit
  size alone. On the gate V split it reaches 0.662 against 0.648 for edit size, still short of gate V's 0.68 and of its "+0.03 over
  the best single feature" requirement. The transformers got 0.52.
- **Within a context, ranking is weakly above chance.** Spearman is 0.06–0.08, and the top-1 edit is beneficial 31–34% of the
  time against a 20% base rate.
- **Within a position, candidates can't be ranked at all.** Spearman is 0.01–0.02 over the 4 candidates.
- **What little signal exists is about *where* and *how big* to edit, not *which* alternative to take.**

### 3. Realized reward when choosing one action among the measured alternatives (or no edit)
These are the measured outcomes of the chosen action: mean r per context with a 95% context-bootstrap interval, out of fold. The
gated threshold was chosen on the training folds only. The hindsight oracle is an upper bound, biased upward because it takes the
maximum of 32 outcomes.

**S1: one action per context, out of 32 edits or no edit**

| policy | r | dmotion (px) | edit rate | contexts made worse |
|---|---|---|---|---|
| no edit | 0 | 0 | 0 | 0 |
| random edit | 0.027 [0.008, 0.049] | −0.023 | 1.00 | 45% |
| NCM argmax (most confident switch) | 0.076 [0.032, 0.121] | −0.067 | 1.00 | 46% |
| edit size alone | 0.078 [0.027, 0.129] | −0.059 | 1.00 | 44% |
| ridge, gated | 0.075 [0.031, 0.122] | −0.063 | 0.90 | 38% |
| linear Huber, gated | 0.090 [0.043, 0.140] | −0.066 | 0.99 | 42% |
| logistic, gated | 0.083 [0.036, 0.127] | −0.063 | 0.95 | 41% |
| **linear RankNet, gated** | **0.098 [0.051, 0.144]** | **−0.074** | 0.99 | 40% |
| trees (MSE), gated | 0.079 [0.039, 0.121] | −0.062 | 0.94 | 42% |
| trees (beneficial), gated | 0.088 [0.046, 0.130] | −0.065 | 0.99 | 41% |
| trees (demeaned), gated | 0.093 [0.053, 0.133] | −0.076 | 1.00 | 42% |
| hindsight oracle | 0.903 [0.853, 0.961] | −0.543 | 1.00 | 0 |

**S2: one action per sampled position, out of 4 candidates or no edit (mean over positions)**
- Random edit: 0.027
- Argmax: 0.028
- Edit size: 0.028
- Lightweight models, gated: 0.021–0.028 (each difference from random has an interval that includes 0)
- Oracle: 0.339

**The preregistered rule.** It asked for a gated S1 or S2 interval entirely above 0, with a point estimate above edit size alone
under CV.
- **S1:** six of the seven models meet it. The margins over edit size are +0.002 to +0.020, and **every interval for the
  difference from edit size includes 0** (RankNet: +0.020 [−0.019, +0.058]).
- **S2:** none meets it.
- **The rule was weak.** It compared point estimates, not intervals. I'm reporting it as written, not tightening it after the fact.
- **The substantive reading:**
  - The best lightweight policy captures about **11% of the hindsight-oracle value** in S1: −0.074 px motion against −0.543 px.
  - It is statistically indistinguishable from the NCM's own argmax switch and from edit size alone.
  - **The no-edit option is almost never chosen** (edit rate 0.90–1.00), and no predictor reduces the share of contexts that get
    worse (38–46% for every policy, 45% for random).
  - The predictors can't tell when *not* to edit.

### 4. Do the existing transformers rank candidates within a context, despite their poor pooled AUROC?
No. On the gate V held-out split (192 contexts):

| scorer | within-context Spearman | within-position Spearman | top-1 is beneficial (base 20.5%) | S1 realized r (always edit) |
|---|---|---|---|---|
| transformer, cross | 0.050 [0.012, 0.089] | 0.038 | 30.2% | 0.111 |
| transformer, blind | 0.070 [0.032, 0.109] | 0.034 | **24.0%** | 0.105 |
| edit size alone | 0.113 [0.071, 0.154] | 0.051 | 37.0% | 0.162 |
| logistic | 0.110 | 0.046 | 38.0% | 0.165 |
| linear RankNet | 0.103 | 0.035 | 33.9% | 0.159 |
| ridge | 0.098 | 0.050 | 37.0% | 0.227 |
| random edit | n/a | n/a | n/a | 0.062 |

- **On their training contexts the transformers rank well:** within-context Spearman 0.51 and 0.54, and their top-1 is beneficial
  49% and 51% of the time.
- **On held-out contexts they rank *worse* than edit size alone,** and their S1 selections realize about two thirds of edit size's
  reward.
- Their poor pooled AUROC is therefore not hiding a good within-context ranking. They memorized per-context outcomes and learned no
  transferable ranking.

### Verdict of the diagnostic (exploratory)
- The inference-time signal about which coarse edit helps is real but tiny. In S1 it is worth about a tenth of the hindsight oracle,
  and no model beats edit size alone or the NCM argmax by a margin its interval excludes from 0.
- Neither the objective (Huber, MSE, logistic, pairwise ranking) nor the model class (linear, trees, transformer) changes this.
- Nothing here reopens gate V or justifies Phase 4.

## Closing the frozen-NCM line
This experimental line is **closed**. Over P1, Phases 1–3 and the diagnostic above, the evidence is consistent:
- Useful coarse revisions exist.
- The frozen NCM gives no usable way to find them: its own confidence doesn't, cheap features barely do, and a learned critic over
  its states, with or without fine-level information, doesn't either.

No further work on revision policies over this generator is proposed.

## What would need to change in the generator itself (design notes only, not implemented)
Each point below is tied to an observed failure of the frozen NCM.

1. **True coarse-given-fine conditionals.**
   - *Observed:* the NCM computes coarse logits only from the context and coarser levels, so fine-level evidence can reach a coarse
     decision only through an external critic. The cross and blind critics were indistinguishable.
   - *Needed:* a generator trained to predict any subset of the multi-scale tokens from any other subset, at every level. That
     includes masking coarse cells while fine cells stay observed (masked or any-order training over the full token hierarchy).
     Then p(coarse cell | all fine tokens, context) is a model output rather than something to learn afterwards. Resampling any
     level becomes a principled Gibbs or MaskGIT-style step.
2. **Stochastic, discrete fine levels.**
   - *Observed:* levels 3–7 are deterministic soft decisions given the coarse codes. "Revising" them is a no-op, so the pilot had to
     shrink to coarse scheduling.
   - *Needed:* fine levels that are sampled with explicit probabilities. Then fine revision is a real action, and a complete
     hierarchical state has a likelihood.
3. **Self-assessment after commitment.**
   - *Observed:* the NCM's probabilities are *prior* to the sample (computed before it is drawn) and say nothing about whether a
     committed code was a good choice. Pooled AUROC was at most 0.57, and lightweight features give R² ≈ 0.
   - *Needed:* a score for each committed token given *everything else*, either the pseudo-likelihood p(x_i | x_−i) from the masked
     model in (1), or a replaced-token-detection head trained on the generator's own samples against ground truth. Revision targets
     tokens the full state disagrees with, not tokens that were uncertain beforehand.
4. **Training on its own errors.**
   - *Observed:* the NCM was trained only with teacher forcing on ground truth. It has never seen its own error distribution.
   - *Needed:* corruption-and-repair training in which the corruptions are the generator's own samples (on-policy, in the spirit of
     scheduled sampling and self-conditioning), so that repairs learned in training match errors met at inference.
5. **Less entangled scales.**
   - *Observed:* the tokenizer is residual (ẑ = Σ_k level contributions). Changing one coarse cell changes the meaning of every finer
     residual below it, so each revision regenerates all dependents. Phase 1 also found that edits interact sub-additively.
   - *Needed:* either a representation whose levels stay valid after a coarser change (band-separated or pyramid-style levels
     rather than pure residuals), or an explicit learned "re-fit fine codes to the new coarse code" step. Either way, fine evidence
     should survive a coarse edit instead of being discarded.
6. **An intrinsic acceptance and stopping signal.**
   - *Observed:* without a likelihood for the whole state, deciding to keep a revision or to stop needed an external reward model,
     and that model didn't generalize.
   - *Needed:* a joint score from the generator itself, such as the masked model's pseudo-likelihood or a Metropolis–Hastings
     acceptance ratio. Accept or reject and halt on that score; adaptive compute is then the number of resampling sweeps.
7. **A built-in limitation to test first.**
   - Self-consistency can only fix errors that appear as *inconsistencies* between scales or neighbours. A coherent but wrong
     future (for example a consistent wrong velocity) would look correct to any bidirectional generator.
   - Before building one, a cheap preregistered go/no-go test: on SM-MNIST, train a small masked hierarchical model on the existing
     tokenizer codes. Then test whether its p(coarse cell | everything else) flags harmful committed NCM coarse codes with held-out
     AUROC ≥ 0.70, against the NCM's 0.57.
   - If it doesn't, bidirectional revision has nothing to work with on this data, and the architecture shouldn't be built.
   - If it does, the next test is one resampling sweep against best-of-N at matched compute, with ground truth used only for
     evaluation.

## Post-gate-V diagnostic: compute and artefacts
- **GPU:** 0 s. Every run had the GPU hidden. The GPU ledger is unchanged at 68.1 of 90 min.
- **CPU time:** prep 41 s; analysis 144 s; three crashed analysis attempts, from which nothing was kept (see the execution notes in
  `DESIGN_lite.md`).
- **Code:** `diag_lite.py`. Tests: `test_diag_lite_cpu.py`, 7 synthetic tests including a leakage check and a check that the analyze
  stage never imports torch.
- **Results:**
  - `results/diag_lite.json`: everything above, including references, intervals and per-fold thresholds
  - `results/diag_lite_inputs.npz`: the cached per-cell statistics and the transformer predictions
  - `results/diag_lite_log.txt`
- **Limitations:**
  - Single-edit outcomes only, at 8 of 36 cells.
  - Model hyperparameters were fixed and not tuned.
  - The S1 oracle is optimistically biased.
  - The gated thresholds come from in-sample training-fold predictions.
  - The gate V split has 192 contexts, so its intervals are wide.
