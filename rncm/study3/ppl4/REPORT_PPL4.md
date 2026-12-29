# PPL-4 report: code selection × prior target on the blocked-path VQ plan

**Status:** final (2026-12-29). This document is closed.

**Analysis:** `results/s3/ppl4/p4_analysis.json`, computed mechanically by `study3/ppl4/p4_analyze.py`. The analysis script was committed with the protocol (ec6415b) before any PPL-4 output existed. Tables: `results/s3/ppl4/p4_tables.md`.

**Protocol:** `PROTOCOL_PPL4.md`. Every threshold, margin, sample size, seed, bootstrap index and evaluation setting was applied unchanged.
- The only amendment is §6.4, the budget raise (8 → 10.5 GPU-h).
- The user approved it in writing after the trainings and before any evaluation.

**Exploratory, post hoc:** `results/s3/ppl4/p4_exploratory.json` (`study3/ppl4/p4_explore.py`). It holds paired deltas of each cell against C0, CAB, G-FLAT and G-HIER. Its draws are the ones `quality()` uses. It is descriptive only, and no level reads it.

**Budget:** 8.947 of 10.5 union GPU-h (`results/s3/ppl4/gpu_ledger.json`).
- The trainings, including all incident losses, ended at 7.942 h.
- The six evaluations took 1.005 h.
- Scoring ran on the CPU.

**Pools:** dev2 and dev3t only. confirm3, confirm2 and the Study 1 pool stay sealed. No earlier verdict was changed.

## 0. Summary

**Question.** In PPL-3, the blocked-path VQ plan (LAT40SG, here **AH**) was the most informative plan of any arm: ORACLE 0.672 / 0.686. Its prior, however, was 0.13 / 0.10 less precise than the categorical C0's. Two things differ between them that this design can test:
- code selection: argmin (AH) vs sampling from q;
- the prior's target: the hard selected code vs the soft distribution sg(q).

PPL-4 crossed these two factors at both seeds, holding everything else fixed.

1. **Level A, mechanistic: not met (preregistered rule).**
   - Both main effects on PRIOR precision are positive and Holm-significant at both seeds:
     - selection: +0.070 [0.051, 0.089] / +0.047 [0.028, 0.064];
     - target: +0.056 [0.037, 0.074] / +0.027 [0.009, 0.045].
   - Neither reaches the preregistered 0.05 margin at seed 41, so both have status **U**.
   - The interaction (+0.068 / +0.028) is U.
   - Under §4.2 the gap R = C0 − AH is therefore **formally unresolved at the preregistered magnitude**. The analysis script's fixed wording, "neither factor explains the gap", is the protocol's default label for this outcome. The precise reading is: both factors help, consistently, but below the margin at one seed.
   - Nothing is attributed to the straight-through estimator (STE) form or the codebook timing; neither was tested.
2. **The combination, SS (sample + soft), is S+ on PRIOR precision.**
   - SS − AH: +0.125 [0.099, 0.152] / +0.073 [0.048, 0.099].
   - That is 95% / 73% of R.
   - COV is S+ (+0.055 / +0.053). IDN failure is lower (−0.071 / −0.041, U).
3. **Level B, representation: not met by any cell.**
   - SS meets every condition except ORACLE non-inferiority at seed 41: ORACLE_SS − ORACLE_AH = −0.000 [−0.021, 0.021] at s40 and −0.037 [−0.058, −0.015] at s41.
   - SH loses ORACLE at both seeds (−0.019, −0.078).
   - AS raises ORACLE (+0.026 / +0.027), but its PRIOR gain is only L (+0.021 / +0.013).
4. **Level C, architectural: not met by any cell.**
   - SS is 0.084–0.144 below G-FLAT and G-HIER in precision and 0.048–0.107 below them in COV.
   - Its identity failure is 0.094–0.164 higher.
   - `c0_level_with_oracle_0_60` is false for every cell, a reported quantity that never counts as Level C. For SS: precision vs C0 is −0.006 [−0.033, 0.020] / −0.027 [−0.052, −0.001], with ORACLE 0.672 / 0.649.
   - **No superiority claim is made.**
5. **Direct answer to the approval question: partly.** Did PPL-4 combine the VQ plan's informativeness with the categorical plan's predictability?
   - At the representation level, mostly yes. SS's sampled-plan precision reaches C0's within −0.006 / −0.027 (exploratory paired CIs). Its plan stays at least as informative as C0's: ORACLE 0.672 / 0.649 vs C0's 0.642 / 0.639 from PPL-3, a cross-tier point comparison.
   - By the preregistered criteria, no. SS gives up 0.037 ORACLE at seed 41 (Level B fails). All learned-plan arms, SS included, remain clearly below the no-plan and designed-plan baselines (Level C fails).
6. **Mechanism (exploratory).** These are the main observations; details in §4.
   - Sampling destroys exact-code identity: VALID hit rate 0.07–0.08 vs 0.45–0.47 under argmin. The plan's information then lives in code neighborhoods, not exact indices.
   - With a hard target, sampling weakens the prior's use of context: KL at m = 0 is 1.27 / 1.13 vs 1.80 / 1.87 for AH. The soft target restores it (1.85 / 1.58). This matches the positive interaction.
7. **Engineering.** About 4 GPU-h were lost to contention incidents (§6).
   - The largest was an undetected hang. Four workers hit their validation memory peak together, and WDDM paged video memory to host RAM.
   - Fixes: hang detection, and a concurrency revision from 4 to 3 workers, which cost no throughput.
   - No incident touched another user's process.

## 1. Design (as preregistered)

| cell | code selection | prior target | runs |
|---|---|---|---|
| AH | argmin | hard (CE to the selected code) | LAT40SG_s40 / s41 (PPL-3; reuse audited, T5–T7) |
| AS | argmin | soft (−Σ sg(q) log p) | SGAS_s40 / s41 |
| SH | keyed categorical sample from q | hard | SGSH_s40 / s41 |
| SS | keyed categorical sample from q | soft | SGSS_s40 / s41 |

What is held fixed in every cell:
- **q:** q = 0.99·softmax(−½κ‖h − e‖²) + 0.01/V, with κ = 18.6 fixed by rule (the mean of C0's learned κ).
- **Unchanged from LAT40SG:**
  - EMA codebook update on the argmin;
  - commitment to the argmin;
  - identity STE;
  - blocked prior-gradient path;
  - architecture;
  - data order and RNG streams;
  - 7,500 steps;
  - the generation sampler.
- Generation always samples the plan from the prior; selection and target change training only.
- Differences D1–D9 are documented in the protocol §2.

## 2. Absolute results (PRIOR sampled-plan generation, dev3t; ORACLE = posterior plan of the true future)

| arm | precision s40 / s41 | COV / ceiling | IDN failure | spread ratio | ORACLE |
|---|---|---|---|---|---|
| CAB | 0.478 / 0.460 | 0.756 / 0.717 | 0.638 / 0.584 | 0.821 / 0.832 | — |
| C0 | 0.441 / 0.415 | 0.705 / 0.690 | 0.539 / 0.558 | 0.843 / 0.878 | 0.642 / 0.639 (PPL-3) |
| AH = LAT40SG | 0.310 / 0.314 | 0.635 / 0.616 | 0.633 / 0.621 | 0.876 / 0.895 | 0.672 / 0.686 |
| AS | 0.331 / 0.327 | 0.662 / 0.652 | 0.579 / 0.577 | 0.895 / 0.907 | 0.699 / 0.712 |
| SH | 0.345 / 0.347 | 0.653 / 0.664 | 0.600 / 0.598 | 0.861 / 0.851 | 0.653 / 0.607 |
| **SS** | **0.435 / 0.388** | **0.690 / 0.670** | **0.563 / 0.580** | 0.870 / 0.874 | **0.672 / 0.649** |
| G-FLAT | 0.519 / 0.504 | 0.739 / 0.726 | 0.399 / 0.471 | 0.836 / 0.841 | — |
| G-HIER | 0.536 / 0.532 | 0.762 / 0.776 | 0.461 / 0.486 | 0.863 / 0.841 | — |

Higher is better except IDN failure. Values for CAB, C0, G-FLAT and G-HIER come from the same dev3t scoring files and bootstrap draws as PPL-3.

**Exploratory paired deltas** (95% CI, `p4_exploratory.json`):

| comparison | precision s40 | precision s41 | COV s40 | COV s41 | IDN s40 | IDN s41 |
|---|---|---|---|---|---|---|
| SS − C0 | −0.006 [−0.033, 0.020] | −0.027 [−0.052, −0.001] | −0.015 [−0.035, 0.006] | −0.021 [−0.044, 0.002] | +0.024 [−0.002, 0.050] | +0.022 [−0.005, 0.048] |
| SS − CAB | −0.042 [−0.070, −0.016] | −0.072 [−0.098, −0.047] | −0.066 | −0.048 | −0.075 | −0.004 |
| SS − G-FLAT | −0.084 [−0.111, −0.057] | −0.117 [−0.144, −0.090] | −0.048 | −0.056 | +0.164 | +0.109 |
| SS − G-HIER | −0.101 [−0.128, −0.074] | −0.144 [−0.171, −0.118] | −0.072 | −0.107 | +0.102 | +0.094 |
| AH − C0 (= −R) | −0.132 [−0.158, −0.105] | −0.100 [−0.126, −0.073] | −0.070 | −0.074 | +0.095 | +0.063 |

## 3. Preregistered analysis

### 3.1 Factorial (primary family; Holm within seed; margin 0.05)

| measure | contrast | s40 | s41 | status |
|---|---|---|---|---|
| precision | selection | +0.070 [+0.051, +0.089] H | +0.047 [+0.028, +0.064] H | U (s41 below margin) |
| precision | target | +0.056 [+0.037, +0.074] H | +0.027 [+0.009, +0.045] H | U (s41 below margin) |
| precision | interaction | +0.068 [+0.031, +0.105] H | +0.028 [−0.008, +0.065] | U |
| COV / ceiling | selection | +0.023 H | +0.033 H | U |
| COV / ceiling | target | +0.032 H | +0.021 H | L |
| COV / ceiling | interaction | +0.010 | −0.030 | U |
| IDN failure | selection | −0.025 H | −0.010 | L |
| IDN failure | target | −0.046 H | −0.031 H | U |
| IDN failure | interaction | +0.018 | +0.027 | U |

No main effect is S− on any measure: neither factor harms.

### 3.2 Simple effects vs AH (simple family)

| measure | AS − AH | SH − AH | SS − AH |
|---|---|---|---|
| precision | +0.021 / +0.013 (**L**) | +0.036 H / +0.033 H (U) | **+0.125 H / +0.073 H (S+)** |
| COV / ceiling | +0.027 / +0.036 H (U) | +0.019 / +0.048 H (U) | **+0.055 H / +0.053 H (S+)** |
| IDN failure | −0.055 H / −0.045 H (U) | −0.034 / −0.024 (U) | −0.071 H / −0.041 H (U) |

### 3.3 Shares of R = C0 − AH (0.132 / 0.100)

| effect | s40 share [95% CI] | s41 share |
|---|---|---|
| selection main effect | 0.53 [0.40, 0.69] | 0.47 [0.30, 0.67] |
| target main effect | 0.42 [0.29, 0.57] | 0.27 [0.09, 0.44] |
| interaction | 0.52 [0.22, 0.90] | 0.28 [−0.08, 0.75] |
| AS alone | 0.16 [−0.04, 0.34] | 0.13 [−0.15, 0.36] |
| SH alone | 0.27 [0.07, 0.45] | 0.33 [0.08, 0.55] |
| **SS (both)** | **0.95 [0.77, 1.17]** | **0.73 [0.51, 0.99]** |

### 3.4 Levels (verbatim from `p4_analysis.json`)

**Level A: false.**
- Statuses: selection U, target U, interaction U.
- Simple effects: AS L, SH U, SS S+.
- No harms.

**Level B: false for every cell.**

| cell | PRIOR gain | ORACLE non-inferior (LB > −0.03) | gap reduced | COV not worse | IDN not worse | Level B |
|---|---|---|---|---|---|---|
| AS | L | yes (+0.026 / +0.027) | no (+0.005 / +0.014) | yes | yes | **no** |
| SH | U | no (−0.019 [−0.040, 0.002] / −0.078 [−0.100, −0.056]) | yes (−0.055 / −0.111) | yes | yes | **no** |
| SS | S+ | **no at s41** (−0.000 [−0.021, 0.021] / −0.037 [−0.058, −0.015]) | yes (−0.126 / −0.110) | yes | yes | **no** |

**Level C: false for every cell**, including "exceeds" and the PPL-2 0.05 secondary standard.
- SS against G-FLAT and G-HIER (97.5% CIs) fails precision, COV and IDN at both seeds; it passes only spread.
- `c0_level_with_oracle_0_60` is false for every cell. For SS the precision lower bound vs C0 is −0.033 / −0.052, which does not clear −0.03.

## 4. Mechanism measures (descriptive; required by the approval)

| cell | s | ORACLE − PRIOR gap | ce_prior_own (nats) | KL(q‖p) | H(q) | P(sel = argmin) | KL ctx m0 / m1 / m8 | posterior gain | VALID hit rate | VALID NN Hamming (of 20) |
|---|---|---|---|---|---|---|---|---|---|---|
| AH | 40 | 0.363 | 3.80 | 2.27 | 3.06 | 1.00 | 1.80 / 1.49 / 0.56 | 4.11 | 0.47 | 13.6 |
| AS | 40 | 0.368 | 4.09 | 1.80 | 3.12 | 1.00 | 1.65 / 1.36 / 0.54 | 4.25 | 0.45 | 13.8 |
| SH | 40 | 0.308 | 6.04 | 2.36 | 3.68 | 0.13 | 1.27 / 1.04 / 0.35 | 3.65 | 0.08 | 19.1 |
| SS | 40 | 0.237 | 5.85 | 2.24 | 3.61 | 0.14 | 1.85 / 1.55 / 0.60 | 3.57 | 0.08 | 19.0 |
| AH | 41 | 0.371 | 3.74 | 2.22 | 3.30 | 1.00 | 1.87 / 1.54 / 0.64 | 4.26 | 0.47 | 13.7 |
| AS | 41 | 0.385 | 4.39 | 1.79 | 3.42 | 1.00 | 1.57 / 1.33 / 0.64 | 4.41 | 0.42 | 14.3 |
| SH | 41 | 0.260 | 5.99 | 2.15 | 3.84 | 0.10 | 1.13 / 0.91 / 0.37 | 3.24 | 0.07 | 19.2 |
| SS | 41 | 0.261 | 5.89 | 2.21 | 3.69 | 0.13 | 1.58 / 1.31 / 0.52 | 3.41 | 0.07 | 19.1 |

### 4.1 Utilization and collapse

There is no collapse in any cell:
- 1,024 of 1,024 codes are live, both in pooled PRIOR plans and in the EMA codebook;
- pooled plan entropy is 6.86–6.91 nats, against a maximum of ln 1024 = 6.93;
- all three PPL-2 collapse flags are false for every new cell at both seeds;
- within-context diversity is 19.2 (AH) and 19.7–19.9 (AS, SH, SS) differing slots out of 20.

### 4.2 Exploratory reading (hypotheses, not established)

1. **Sampling moves the plan's information from exact codes to code neighborhoods.**
   - In the sample cells, two posterior plans of the same true future share almost no exact codes:
     - VALID hit rate 0.07–0.08;
     - nearest-neighbor Hamming distance about 19 of 20 slots.
   - Yet ORACLE remains 0.61–0.67. The realizer has evidently learned to read nearby codes as equivalent.
   - The F2 code-identity statistics (r_ctx, hit rate, D) therefore are not comparable across selection modes and are not interpreted across them. For example, the higher r_ctx of the sample cells (0.42–0.46 vs 0.23–0.24) comes with a much smaller denominator.
2. **The interaction looks like a train/test match between what the prior emits and what the realizer was trained on.**
   - AS: the prior learns the soft q, which is better calibrated (KL(q‖p) drops 2.27 → 1.80). But in AS the realizer was trained only on argmin codes, so prior samples spread over neighbors are partly off its training distribution. ORACLE rises; PRIOR barely moves.
   - SH: the realizer is trained on sampled codes, but the prior is trained to hit one noisy sample per slot. Its context use falls: KL at m = 0 is 1.27 / 1.13, the lowest of all cells.
   - SS: the prior learns q and the realizer learns sampled codes. Context use returns to AH's level, and PRIOR precision rises by 0.07–0.13.
   - This account fits all four cells, but PPL-4 did not test it directly.
3. **The plan is still much better than its prior.** SS's within-model gap is 0.24 / 0.26: ORACLE 0.672 / 0.649 vs PRIOR 0.435 / 0.388. This is now close to C0's gap (0.20 / 0.22). The prior remains the bottleneck. SS's posterior plan, if it could be sampled, would beat G-FLAT (0.52 / 0.50) by about 0.15.

### 4.3 Training curves

- Logged every 100 steps, with eval rows every 500 steps (`results/s3/ppl4/train_logs/`).
- Step-200 losses equal LAT40SG's at both seeds (6.5751, 6.6215), confirming matched starts.
- At step 7,500, SS has the lowest forward CE of the cells at both seeds (mean 4.77 / 4.83 vs AH 5.12 / 4.97). The sample cells have a lower training-time posterior gain (3.30–3.67 vs 4.23–4.50).
- Resumed runs continue their curves without discontinuity (T8 resume test; relaunches from step-1000 checkpoints).

### 4.4 Inference cost

- The architecture and sampler are identical to LAT40SG's in every cell: 8 generator calls and 146.8 GFLOPs per sample (PPL-3 E1). Selection and target change training only.
- Measured latencies (1.1–3.3 s per stage) were taken on a shared GPU while other users' jobs ran. They vary up to 3× between runs of identical architecture, so they are not interpreted as cell differences.

## 5. What this licenses (for the paper)

**Established** (preregistered, both seeds):
- Combining sampled code selection with a soft prior target raises the blocked VQ plan's sampled-plan precision by 0.07–0.13 and COV by 0.05, without harming identity. This recovers 73–95% of the gap to the categorical plan (SS simple effect S+).
- Neither factor alone does so at the preregistered magnitude: AS L; SH U, positive but < 0.05.

**Not established:**
- That either factor alone "explains" the gap (Level A not met; R formally unresolved);
- that SS preserves the plan's information (Level B fails on ORACLE at s41);
- any architectural improvement over G-FLAT or G-HIER (Level C fails; no superiority claim).

**Exploratory:** the neighborhood account (§4.2.1) and the train/test-match account of the interaction (§4.2.2).

**Unchanged:** the categorical-vs-VQ residual outside these two factors (STE form, codebook timing, learned κ) was not tested. It is not attributed to them.

## 6. Execution record and incidents

| time (2026-12-28/29) | event | handling | ledger effect |
|---|---|---|---|
| 23:27–23:52 | tests T0–T9 pass on the final code; protocol and analysis committed (ec6415b) and marked PREREGISTERED | — | 0.15 h |
| 00:17–00:37 | **pause #1**: other users' CPU load slowed training 12×; resumed at CPU 0.63 | pause controller | paused time not charged |
| 00:44 | **display-driver TDR** (nvlddmkm reset); 4 trainings died | relaunched from step-1000 checkpoints | lost steps charged |
| 01:11–02:39 | **pause #2**: CPU 0.998 | pause controller | not charged |
| 02:47–06:24 | **hang 1**: 4 workers stalled at 100% utilization with no progress; undetected until the wall limit | 3.74 h hold charged conservatively; hang detector added (15 min, 3 strikes) | +3.74 h |
| 06:37–06:52 | **hang 2**: caught by the detector | relaunch from checkpoint | ≈ +0.25 h |
| 06:55 | **root cause**: 4 workers reached their validation step together (relaunched from round-numbered checkpoints); device memory reached 23.6 / 24.6 GB, and WDDM paged video memory to host RAM (free RAM fell 17 GB). The pre-launch profile had measured peak memory without validation | `concurrency_revision.json`: 3 workers by the profile's own ≥ 4 GiB-free rule; throughput unchanged (4.631 vs 4.632 steps/s) | — |
| 07:00–09:22 | all six trainings finish at 7,500 steps, with no further incidents | — | 7.942 h total |
| 09:22 | launches stop at 7.7 h; cap raised to 10.5 h by user approval (protocol §6.4) | — | — |
| 12:39–13:40 | six primary evaluations (2 rounds × 3, 0.48–0.52 h each) | — | +1.005 h |
| 13:08–13:49 | CPU scoring (dev3t, scoreX) | — | CPU only |

**Disclosures:**
- **CPU-starvation label.** The pause controller's attribution label read "gpu / other" during pause #1 although the cause was CPU starvation. The label rule (CPU ≥ 0.85 and data fraction ≥ 2× profile) missed it. It was diagnostic only, and the pause itself worked.
- **D9 (pre-existing, every lat40 arm, kept for matching).** The training-time validation forward runs in training mode, so 256 dev2 validation features enter the EMA codebook 15 times per run.
- **Other users' processes were never touched.** Every stop used our own task or PID.

**Files:**
- results and logs: `results/s3/ppl4/`;
- evaluation data: `data_snapshot/`, every file under 5 MB;
- not committed: the raw 86 MB generated-sample tensors `fwd2.pt`, which stay on disk under `runs/`;
- checkpoints and final weights: `runs/s3/ppl4/gen_SG*/`, preserved.

## 7. Plain-English summary

**The setup.** Our generator first draws a short "plan" of the future, then paints the video to follow it. We have two kinds of plan:
- **VQ plan:** carries more information about the future. If we hand the generator the right plan, its videos are the best we have measured.
- **Categorical plan:** easier for the model to guess from the past.

At generation time the model must guess the plan itself, so guessability matters. The guessed VQ plans gave clearly worse videos than the guessed categorical ones.

**What we tested.** The two plans were trained differently in two ways:
- whether training picks the single closest code or samples one at random among close codes;
- whether the plan-guesser learns from one "right answer" or from the full spread of plausible answers.

We tried all four combinations, twice each.

**What we found.**
- **Both changes together help a lot.** The guessed VQ plan gets as good as the categorical one, closing three quarters to all of the difference, and the videos cover more of the possible futures.
- **Each change alone helps only a little**, too little to pass the bar we set in advance at both seeds. So we cannot say which one "is" the reason. They work as a pair.
- **There is a cost.** With both changes the plan carries slightly less information at one of the two seeds, which our rules count as a failure for the "best of both worlds" test.
- **The bigger point:** every learned-plan model, the new best one included, still makes worse videos than the simple model with no plan and the model with a hand-designed hierarchy, by about 8–14 points of precision. So we have not yet improved actual video quality over those baselines.

**What it means.** We now know how to make a VQ plan that the model can guess as well as a categorical one. The remaining weakness is still the guessing. If the plan could be guessed perfectly, the videos would beat every baseline by about 15 points. The guesser falls well short of that.

## 8. Recommendation: the single next experiment for ICML

**Recommended:** open confirm3 once, for a preregistered, evaluation-only confirmation of the paper's claims on existing checkpoints.
- **Claims to confirm:**
  - override composition (E1);
  - coarse-draw coordination (E2);
  - the prior, not the realization, as G-LAT's deficit (E3);
  - the gradient-path interaction (E5);
  - the SS combination (E6);
  - the honest gap to G-FLAT and G-HIER.
- **No new training.** The cost is to be sized in its protocol; at PPL-4's measured rate (about 0.5 h per evaluation, three at a time), about 2–3 GPU-h.

**Why this one:**
- The deadlines are close: abstract January 12 / 14, paper January 22 (ROUTE).
- Every established finding so far rests on dev pools and two seeds. An ICML reviewer will weigh a sealed-pool confirmation of an analysis-driven story more than one more dev-pool result.
- confirm3 can be opened only once. So it should be opened on a frozen claim set, which PPL-4 now completes.

**Why not the alternatives now:**
- **Architectural improvement (the runner-up).**
  - The data point to the prior as the bottleneck: SS's ORACLE 0.65–0.67 vs its PRIOR 0.39–0.44 and G-FLAT's 0.50–0.52.
  - Three tiers (PPL-2/3/4) each closed part of a gap. None reached G-FLAT, and no tested idea predicts closing 0.08–0.14 within two weeks.
  - A dedicated prior on a fixed plan already recovered ≤ 0.10 of G-LAT's gap (PPL-2 Stage I), which argues against a quick prior-only fix.
  - If you would rather aim for a quality-improvement claim, this experiment must come before confirm3, because the pool opens once.
- **Second dataset:** the most valuable for external validity, but it needs a new data pipeline, tokenizer and validated readouts. Not feasible before January 22 at this compute scale. Better stated as a limitation.
- **Compact planning:** its premise, a plan the prior samples well, is still not met (§4.2.3). It has no evidence yet (H3).

No further experiment has been started. confirm3 remains sealed.
