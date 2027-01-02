# Generated-state dependence (GD): results of Experiments 0–3 and the S3 audit

Written 2027-01-01. Protocol: `GENERATED_DEPENDENCE_REVIEW_AND_PROTOCOL.md` (frozen rules §3.7; amendments A1–A6 §6,
committed b98568a before any full output).
- **Results:** `results/hrc/gd/gd_results.json`, `gd_s3_audit*.json`, `cd1_repair_*.json`.
- **Earlier verdicts, unchanged:** CD0 STOP, CD1 NO-GO, D3 NOT RUN.
- **Sealed pools:** none opened.

## 0. Compute

| job | device | cost |
|---|---|---|
| E1–2, both seeds, one ledger job | TITAN RTX | **0.244 GPU-h** of the 0.3 h allowance, peak **5.11 GiB**, all phases complete. HRC ledger 10.64 → 10.88 h |
| CPU replay of the first 8 contexts per seed | CPU | samples, z*, z*alt and completions identical; maps ≤ 5.5e-6; 0 top-d swaps; RM-CE ≤ 1.5e-5 |
| E0, analysis, S3 audit | CPU | minutes each; the audit used only saved states |
| E3, 4 runs | CPU | see §4 |

## 1. The frozen verdicts (unchanged by anything below)

| rule | status | numbers (seed 40 / 41) |
|---|---|---|
| E1 (S2): PDI_U ≥ 0.2 and R²_sys CI lower bound > 0 | **PASS** | PDI 0.83 [0.78, 0.87] / 0.56 [0.51, 0.61]; R²_sys 0.43 [0.35, 0.49] / 0.32 [0.29, 0.36] |
| E2 (S2, posterior): BEST − PLAN ≥ 0.5 and PLAN-SHUF − PLAN ≥ 0.25 | **FAIL** | d1: +0.10 [−0.16, 0.40] / +0.05 [−0.10, 0.19]; d2: −0.23 / −0.10 |
| H-GD in this representation | **FAIL** (F3) | — |

**E0 (representation audit).**
- No slot is attributed to one digit, at either seed.
- The mixing index is 0.73–0.99 (median about 0.95).
- The joint gain is only about 1.45× the best single slot (0.16 vs 0.11), against the 3× criterion, so the label
  "distributed" is **false** at both seeds.
- The code is *mixed and redundant* rather than combinatorially distributed. §3 makes this concrete for the fine
  level.

## 2. The four questions

**(a) Do generated values change dependencies?** Yes (E1).
- At S2, 83% / 56% of the variance of the usable-edge map across states lies between partial plans of the same
  context. The removal measure M2 gives 92% / 82%, and S3 gives 94% / 96%.
- **The CD0 link (E1-M1, independent draws).** The context's share of the full-plan map variance is 5–18% in every
  block.
  - Visible↔visible variation is plan-driven (84% / 93%).
  - Hidden↔hidden variation is completion-driven (90% / 92%).
  - So CD0's low agreement reflected generated content, not the context and not estimation noise.
- **Estimators.** The coupled-draw secondary with the crossed estimator agrees (ratio 0.94–1.05 outside the
  near-zero H×H share). The nested estimator applied to coupled draws is badly biased (ratio down to −15), as
  amendment A2 predicted.
- **E1-M3 (interactions among not-yet-generated concepts).** The Monte-Carlo-corrected PDI is 0.29 / 0.21, but Monte
  Carlo noise is 63–80% of the plan variance, and shuffled-value maps sit as close to the context mean as real ones.
  This is weak evidence.

**(b) Are those changes predictable?** Yes.
- Held-out R² of the plan-level map deviations from the generated values is 0.43 / 0.32, with CIs above 0.
- Ridge on the model's code embeddings; folds by context.

**(c) Do they improve held-out prediction?**
- **Primary (S2, posterior plans): no** (E2 FAIL).
- **S2 completions:** PLAN beats the best comparator by 0.86 / 0.42 (d1) and 0.46 / 0.37 (d2), with CIs above 0.
- **Secondary S3** (z1 plus 5 fine slots visible): gains of 0.13 nats per target on posterior plans and 0.46–0.54 on
  generated plans (§3). *Revised 2027-01-01:* an earlier version said redundant encoding largely explained them. The
  discrepancy audit (§3b) does not support that. PLAN and VIS-M2 copy the target's code equally often, and about 40%
  of PLAN's posterior gain comes from targets where neither selector's source holds the target's code.

**(d) Does the learning mechanism work?** In its repaired form, yes, in the CD1 toy (§4): a separate gate regressing measured removal utility passes the original CD1 rule at both seeds (3b GO). Straight-through fails (3c NO-GO), and the shared-trunk supervised control failed to optimise (3a NO-GO).

## 3. The S3 audit (post hoc, exploratory; saved states only; no verdict changes)

All numbers are nats per state on the 24/|H| scale (11 hidden fine targets at S3). The state score is 24 × the mean
target loss, so **divide by 24 for mean nats per target**. (Corrected 2027-01-01: an earlier version of this report
said "divide by about 2.2", which was wrong.)

**Item 1: PLAN-U against the strongest comparators** (paired, Δ = X − PLAN-U; > 0 means PLAN is better):

| S3 | VIS-M2 | CTX-M2 | PLAN-M2 |
|---|---|---|---|
| posterior, d1 | +3.21 [2.29, 4.14] / +3.03 [1.89, 4.17] | +5.11 / +4.54 (CIs > 0) | +3.86 / +2.46 |
| posterior, d2 | +0.82 [0.01, 1.70] / +0.53 [−0.53, 1.60] | +2.22 [1.25, 3.27] / +0.98 [−0.08, 2.06] | +0.63 / −0.52 (CIs include 0) |
| completions, d1 | +11.1 / +13.0 | +11.9 / +13.3 | +8.2 / +8.4 |
| completions, d2 | +5.2 / +6.2 | +5.6 / +6.9 | +2.4 / +1.2 |

- VIS-M2 is far stronger than the preregistered comparator (VIS-U), which mostly picked coarse sources (22% / 44%
  fine).
- Against VIS-M2, the **real-data (posterior)** S3 advantage is about 3 nats at d1 (3.21 / 3.03 ÷ 24 = **0.13 nats per target**).
  At d2 it is not established.
- At S2 every comparator ties PLAN on posterior plans. VIS-M2 is even better at d2 for seed 41
  (−0.20 [−0.40, −0.00]).
- The completion numbers are in-model: the targets are the model's own samples, so they are an optimistic upper
  reading.

**Item 2: which edges.**
- At S3, 38.5% of usable sources are fine.
- PLAN routes 93% / 95% of posterior edges fine→fine (79% / 87% on completions).
- VIS-M2 routes 100%, CTX-M2 98–100%, PLAN-M2 96–100%, CTX-U 69% / 83%, PLAN-SHUF 79% / 87%. VIS-U routes 22% / 44%,
  and RANDOM 39%.
- Every strong policy reads fine sources. What distinguishes PLAN is *which* fine source.

**Item 3: per-target routing versus one informative source** (three S3 state sets pooled, d1). *These numbers pool
posterior and generated states and were not bootstrapped by context. They are descriptive only. §3b supersedes them
for inference.*

| policy | RM-CE on the 11 targets (40 / 41) |
|---|---|
| DENSE (all usable edges) | 14.9 / 14.7 |
| PLAN | 17.7 / 16.8 |
| ONE-PLAN (the state's single best source, read by every target) | 20.2 / 20.3 |
| PERM-PLAN (PLAN's sources reassigned to other targets; 64–77% of targets changed) | 24.3 / 24.8 |
| VIS-M2 | 26.2 / 26.5 |
| EMPTY | 31.7 / 30.9 |

- PLAN uses about 3.8 distinct sources for 11 targets; its modal source feeds 43–51% of them.
- PLAN's advantage over VIS-M2 is 8.5 / 9.7 here:
  - about **70% comes from identifying the state's informative source** (ONE-PLAN beats VIS-M2 by 6.0 / 6.3);
  - about **30% comes from target-specific routing** (PLAN beats ONE-PLAN by 2.5 / 3.4).
- The assignment matters: PERM loses 6.6 / 7.9.

**Item 4: redundancy.** *(Revised 2027-01-01: an earlier heading said "This largely explains the S3 result". §3b shows
it does not.)*
- **The fine level is collapsed.** Across all plans the 16 fine slots use only **6–7 of 256 codes**. One plan's 16
  fine slots hold about **3 distinct codes** (2.7–3.0 on posterior plans, about 4 on prior completions). The modal
  code fills 63–67% of a posterior plan's fine slots.
- **The modal code varies.** No single code is modal in more than 27–30% of plans.
- **Copies are common.** 87–88% of hidden fine targets have an **exact copy** among the 5 visible fine slots.
- **PLAN finds them.** PLAN's fine source holds the target's own code 72% / 77% of the time on posterior plans, against
  50% / 56% for a random visible fine slot and 70% / 73% for VIS-M2. On completions the figures are 66% / 69%, 32% / 34%
  and 50%.
- **One source nearly suffices.** It recovers a median 96–97% of the dense gain per target (fine sources), against
  28–50% for coarse sources.

**Reading (revised 2027-01-01; the earlier reading is withdrawn).**
- *Withdrawn:* "the S3 effect is mostly copy routing". PLAN's copy rate equals VIS-M2's on posterior plans
  (0.670 / 0.734 vs 0.696 / 0.733), yet PLAN is better by 0.13 nats per target. A copy-rate story cannot explain a
  gain at equal copy rates. §3b decomposes it.
- *Still supported:* which slots share a code is decided by the generated values. PLAN-SHUF, POSTMATCH and S2 cannot
  anticipate it, so the routing is generated-state dependence.
- *Still supported:* E0's distributed-code criterion failed. Single slots carry most of the probe information.
- Real posterior plans are *more* redundant than the model's own samples (about 3 vs about 4 distinct codes), so the
  prior over-disperses the fine level.

**Item 5: decomposition** (the same 11 targets throughout; three state sets pooled; 40 / 41). *Descriptive only, as
item 3.*

| condition | RM-CE |
|---|---|
| S2 state (fine values hidden): DENSE | 27.4 / 27.3 |
| S3, fine→H edges closed (coarse only): DENSE | 27.6 / 27.3 |
| S3, fine sources only: DENSE | 16.8 / 15.6 |
| S3, all sources: DENSE | 14.9 / 14.7 |
| S3 PLAN, coarse sources only, d1 | 25.8 / 27.4 |
| S3 PLAN, fine sources only, d1 | 18.2 / 17.0 |
| S3 PLAN, all sources, d1 | 17.7 / 16.8 |

- The change of visibility pattern and target set, with the fine values unread, contributes about 0 (27.6 vs 27.4).
- Reading the 5 generated fine values contributes **12.5–12.7**. The coarse sources add 0.9–2.0 on top.
- Source count is not the driver. Five fine sources beat eight coarse ones by 7.6 / 10.4 under PLAN.
- **Caveat.** The D1 model was trained with dense graphs, so every sparse graph is off its training distribution.
  For example, S3 coarse-only PLAN (25.8) beats coarse-only DENSE (27.6). Absolute levels of sparse conditions
  should be read with care.

## 3b. Discrepancy audit: PLAN versus VIS-M2 at equal copy rates (post hoc; CPU; saved states)

`hrc/gd_s3_discrepancy.py` → `results/hrc/gd/gd_s3_discrepancy.json`.
- **Units:** mean nats **per target**.
- **States:** S3, d = 1. Posterior plans (128 contexts, 1,408 targets) and the two generated completions per context
  (2,816 targets) are reported **separately**.
- **CIs:** a bootstrap over contexts (2,000 draws) that keeps all of a context's states together.
- "Copy" means the selected source holds the target's true code.

**1. The arithmetic is verified.**

| posterior (40 / 41) | PLAN | VIS-M2 |
|---|---|---|
| fine-source rate | 0.925 / 0.952 | 1.000 / 1.000 |
| copy rate given a fine source | 0.724 / 0.771 | 0.696 / 0.733 |
| **copy rate** | **0.670 / 0.734** | **0.696 / 0.733** |
| VIS-M2 − PLAN per target | **+0.134 [0.095, 0.172] / +0.126 [0.079, 0.174]** (= 3.21 / 24, 3.03 / 24) | |

**2. Where the gain comes from** (posterior; gain = VIS-M2 − PLAN per target; share of targets; share of total gain):

| case | targets (40 / 41) | gain per target | share of total gain |
|---|---|---|---|
| both copy, same source | 27% / 25% | 0 | 0 |
| both copy, different sources | 32% / 40% | +0.00 / +0.02 (CIs include 0) | 0% / 7% |
| **neither copies** (PLAN's source fine) | 18% / 17% | **+0.29 [0.20, 0.38] / +0.34 [0.20, 0.48]** | **40% / 44%** |
| only PLAN copies | 7.6% / 7.8% | +1.48 / +1.53 | 84% / 94% |
| only VIS-M2 copies | 7.1% / 5.3% | −0.65 / −0.91 | −34% / −38% |
| PLAN reads a coarse source | 7.5% / 4.8% | +0.19 [0.00, 0.37] / −0.18 [−0.48, 0.13] | 11% / −7% |

- At equal copy rates, PLAN and VIS-M2 copy on *different* targets. The copy-related cases net about 50% / 63% of
  the gain.
- About 40% comes from targets where **neither** source holds the target's code.

**3. No visible fine slot holds the target's code** (12% / 13% of posterior targets):

| posterior (40 / 41) | X − PLAN per target |
|---|---|
| VIS-M2 | +0.31 [0.19, 0.42] / +0.37 [0.20, 0.55] |
| PRED-COPY | +0.39 / +0.14 |
| EMPTY | −0.11 [−0.31, 0.08] / −0.03 [−0.18, 0.12] |
| DENSE | +0.02 / −0.02 (CIs include 0) |

- PLAN still beats VIS-M2 here, but it only ties EMPTY and DENSE.
- So PLAN's gain on these targets is **avoiding a misleading source**. VIS-M2's source costs about 0.4 nats against
  reading nothing. PLAN does not add information that EMPTY lacks.

**4. Controls** (X − PLAN per target, all targets):

| | posterior (40 / 41) | generated (40 / 41) |
|---|---|---|
| PRED-COPY (copy rate 0.775 / 0.784 posterior) | +0.20 [0.16, 0.25] / +0.12 [0.08, 0.16] | +0.22 / +0.14 |
| VALUE-GROUP | +0.32 / +0.29 | +0.42 / +0.45 |
| MATCH-PLAN: PLAN's source swapped for another visible fine slot with the **same code** | +0.18 [0.14, 0.22] / +0.15 [0.11, 0.19] | +0.11 / +0.12 |
| DENSE | −0.11 / −0.07 | −0.12 / −0.10 |
| EMPTY | +0.78 / +0.71 | +0.49 / +0.52 |

- PRED-COPY copies **more often** than PLAN (0.78 vs 0.67–0.73) and is **worse**. The utility map prefers sources
  whose predictive distribution is better in expectation, not the most likely copy.
- VALUE-GROUP, the pure redundancy selector, is the weakest informed control.

**5. Slot identity beyond the code value.**
- Where a same-code alternative exists (80–84% of posterior targets), swapping PLAN's source for it costs
  **0.23 [0.18, 0.27] / 0.18 [0.13, 0.22]** per target.
- On targets where PLAN copies, it costs 0.25 / 0.19.
- So, for the plan predictor F, the *position* of a source carries information beyond its code.
- It is not proximity: PLAN's sources are slightly farther from their targets than VIS-M2's (mean slot distance
  5.4–5.5 vs 5.1–5.2).
- For VIS-M2 the same swap costs 0.14 / 0.08 on posterior plans. On generated plans it *helps* (−0.08 / −0.21):
  VIS-M2's choice is worse than a random same-code slot there.

**6. Generated plans** (reported separately, as asked):
- The gain is larger: 0.46 [0.41, 0.52] / 0.54 [0.48, 0.61] per target.
- PLAN copies more than VIS-M2 (0.53 / 0.60 vs 0.51 / 0.50), and it reads coarse sources more often (21% / 13% of
  targets, gaining 0.6 there).
- "Neither copies" still contributes 23% / 30% of the gain.
- The completion targets are the model's own samples, so these remain in-model numbers.

**Reading.**
- Redundancy does not explain most of the S3 advantage.
- At the same copy rate, PLAN gains by:
  - copying on the right targets (about half, net);
  - reading a non-copy source that helps, or at least does not mislead, when no good copy is available (about 40%);
  - using source positions (MATCH-PLAN).
- The last is a relationship between specific slots, not code identity.
- What PLAN's source position buys is small in absolute terms: 0.13 nats per target on posterior plans.

## 3c. Fine-code diversity and decoder sensitivity (post hoc; CPU)

`hrc/gd_fine_code_audit.py` → `results/hrc/gd/gd_fine_code_audit.json`.
- D1 DENSE z* on dev2 0–2047 (the E0 contexts).
- The decoder rows use GD evaluation contexts 1024–1151, one state per context, with a context bootstrap.

**Codebook under-use versus information collapse (item 6).**

| (40 / 41) | value |
|---|---|
| fine codes used (per slot and in total) | 7 / 6 of 256 |
| per-slot entropy | 2.0–2.6 bits (the maximum for 7 codes is 2.81) |
| distinct full fine tuples among 2,048 plans | 1,320 / 1,231 |
| collision (Rényi-2) entropy, fine tuple | 8.1 / 7.4 bits |
| collision entropy, fine *arrangement* (codes relabelled by first appearance) | 6.7 / 5.5 bits |
| collision entropy, coarse tuple | 1.5 / 3.6 bits |
| distinct codes per plan | 2.9 / 2.7 |

- The fine level is **codebook under-use, not information collapse**. It uses only 7 codes, but its joint state is
  diverse: at least 7–8 bits of collision entropy over 2,048 plans, more than the coarse level.
- The plug-in entropies (9.4–9.6 bits) are sample-limited (log₂ 2048 = 11), so the collision values are lower bounds
  on diversity that is not resolved at this sample size.

**What is predictable from it** (held-out R² gain over E0's linear baseline, digit 0 / digit 1 future positions):

| features | seed 40 | seed 41 |
|---|---|---|
| fine, real | 0.142 / 0.143 | 0.130 / 0.145 |
| fine, arrangement shuffled within the plan (code frequencies kept) | 0.137 / 0.136 | 0.115 / 0.120 |
| fine, codes relabelled (arrangement kept) | −0.04 / −0.06 | −0.04 / −0.05 |
| arrangement only (120 equality indicators) | 0.05 / 0.05 | −0.01 / 0.00 |
| coarse | 0.08 / 0.07 | 0.08 / 0.08 |
| all 24 | 0.16 / 0.16 | 0.16 / 0.17 |

- The linearly predictable information is in **which codes a plan uses, and how often**. Shuffling positions keeps
  85–96% of it. Relabelling codes with the arrangement intact destroys it.
- A linear probe can miss nonlinear arrangement information. This is a lower bound on what the arrangement carries.

**Decoder sensitivity to the plan itself, not to the graph (item 7).**
- Measure: ARDM reconstruction NLL of the recorded future tokens, in nats per video. Own plan: 784.6 / 818.2.
- The rows are decoder − own:

| plan given to the decoder | seed 40 | seed 41 |
|---|---|---|
| fine level hidden | +7.0 [3.8, 10.5] | +8.0 [5.1, 11.4] |
| all hidden | +10.9 [6.5, 15.9] | +11.7 [6.9, 17.6] |
| z* of an independent valid future of the same context | +25.8 [14.3, 38.4] | +28.8 [16.5, 44.2] |
| a prior (S2-completion) plan of the same context | +20.8 [12.4, 30.2] | +25.5 [15.1, 37.2] |
| another context's z* | +43.3 [28.2, 59.5] | +56.1 [35.5, 78.4] |
| another context's fine level (own coarse) | +29.1 [17.9, 40.9] | +36.0 [21.9, 52.5] |
| fine codes relabelled (arrangement kept) | +30.0 [16.8, 45.6] | +21.8 [12.9, 31.6] |
| **fine arrangement shuffled (code frequencies kept)** | **+0.27 [−0.09, 0.67]** | **+0.24 [0.07, 0.43]** |

- **The decoder is sensitive to the plan.** A wrong plan, even one that is valid for the same context, costs 21–56
  nats per video. That is more than hiding the plan (7–12).
- EMPTY ≈ DENSE in generation (S1, D1) therefore shows insensitivity to the **graph used to generate the plan**, not
  to the plan.
- **The decoder treats the fine level as a bag of codes.** Shuffling the fine arrangement changes about half of the
  fine slots' values, yet costs 0.24–0.27 nats per video. Changing which codes appear costs 22–36.
- **Consequence for §3b.** The slot-position information that gives PLAN part of its advantage (MATCH-PLAN) lives in
  the plan model's own statistics. The decoder does not use it. An S3 routing gain, confirmed or not, can matter for
  video only through the code multiset.

## 4. Experiment 3 (CD1 learning mechanism repair; CPU; CD1 rule unchanged)

**Runs.** Four runs (positive and null toy × seeds 40 / 41), each about 1.45 h on 2 threads; decided by
`cd1_repair_decide.py` (CD1 constants imported unchanged) → `results/hrc/gd/cd1_repair_results.json`.

**The rule.** AUROC ≥ 0.9, and LCD beats LCI with CI lower bound > 0. In the null toy, |Δ| and |swap| must be ≤ 10%
of the positive toy's values.

| family (reported separately) | AUROC, positive (40 / 41) | Δ(LCI − LCD), positive | null Δ / swap | verdict |
|---|---|---|---|---|
| 3a SUP, CD1's shared-trunk arms + BCE (preregistered positive control) | 0.63 / 0.73 | −4.77 / −4.77 (LCD worse) | — | **NO-GO** |
| 3a SUP-SEP, separate gate, BCE only (secondary positive control) | 0.999 / 0.998 | +3.15 / +3.15 | −0.01, 0.00 / 0 | **GO** |
| 3b U, separate gate regressing the measured removal utility of the frozen F | 0.972 / 0.983 | +2.40 / +2.39 | 0.00 / 0 | **GO** |
| 3c ST-SEP, the same separate gate and F, straight-through top-k | 0.874 / 0.840 | +1.60 / +1.39 | −0.33 / +0.39 (> 10%) | **NO-GO** |

**The frozen predictor F (positive toy).**
- RM-CE: DENSE 15.93 / 16.13, ORACLE graph 15.61 / 15.66, EMPTY 22.76 / 22.77.
- U-LCD reaches 15.77 / 15.84: within 0.16 / 0.18 nats of ORACLE and better than DENSE.
- ST-SEP-LCD is 2.1 / 2.4 nats worse than U-LCD.
- Unlike CD1, where ORACLE ≈ DENSE, an F trained under random graphs makes the true graph beat DENSE, so the
  specificity controls are now informative.

**Training traces (the A6 qualification of F5).**
- **3a SUP (shared trunk):** the supervision BCE *rose* from about 0.6 (first 50 steps) to 91 / 3.8 (last 100 steps),
  and 15 / 14 on the null toy. RM-CE stayed at about 24, worse than F-EMPTY.
  - This is an **optimisation failure of the joint objective**: the straight-through RM-CE gradient drives the shared
    scores to large magnitudes. It is not a failure of representation.
- **SUP-SEP:** BCE fell to 0.006 / 0.007.
- **U gate:** MSE fell from 0.207 to 0.18 against a target variance of 0.22, with score–utility correlation 0.42. The
  utility target is noisy per batch, but its context-conditional mean is learnable.

**Reading (the §3.4 table; 3a read through its separate-gate form, with the shared-trunk failure reported beside
it).**
- **3b GO with 3c NO-GO, at the same separation and F:** *the straight-through estimator was the failure; the
  measured-utility estimator is viable.*
- **The shared trunk also failed,** even under direct supervision.
- So CD1's failure had two causes:
  - the estimator (3c vs 3b);
  - coupling the gate to the trunk it gates (3a shared vs SUP-SEP).
- A separate dependency network trained on measured removal utility recovers a context-dependent graph (AUROC
  0.97–0.98) with no edge labels.
- **Limit:** this is in the CD1 toy, where the regime is set by the context. Whether it learns *state*-dependent
  structure is E4B's question.

## 5. Prospective S3 confirmation (design only; nothing launched)

**Contexts.**
- dev2 has no unused range:
  - 0–255: D1 discovery;
  - 256–767: CD0;
  - 768–1279: GD;
  - 1280–2047: D1 primary.
- A confirmation needs a **new development pool**: a fresh seed registered in `tools/splits.py`, about 1,024
  contexts from the same simulator. It is not a sealed pool.
- Creating it is a protocol change, so it is listed for approval.

**Primary.**
- **State:** S3, with k = 5 fine slots committed.
- **Evaluation:** posterior plans.
- **Comparator:** the better of **VIS-M2 and CTX-M2**, the strongest comparators found.
- **Thresholds unchanged:**
  - Δ(BEST − PLAN) ≥ 0.5 with CI lower bound > 0 at both seeds and the same d;
  - Δ(PLAN-SHUF − PLAN) ≥ 0.25 with CI lower bound > 0.
- **Also reported:** per-target nats.

**Redundancy controls.**
- **PRED-COPY** (one dense pass): for target j, read the visible fine slot whose *value* has the highest dense
  predicted probability for j. This is a copy heuristic that needs no dependence map.
- **VALUE-GROUP:** targets read a representative of the largest visible same-code group.
- **ONE-PLAN** and **PERM-PLAN**.
- **Reading.** If PRED-COPY matches PLAN, "dependence discovery" reduces to copy detection in a collapsed code.

**When the effect emerges (secondary curves).**
- The number of committed fine slots k ∈ {1, 3, 5, 8}.
- Three generation orders, so no fixed hierarchy is assumed:
  - **f22** (coarse level complete, then fine);
  - **interleaved** (fine slots committed while the coarse level is incomplete: 2 coarse + k fine);
  - **fine-first** (k fine, no coarse).
- Each curve reports Δ(BEST − PLAN) and the copy statistics against k.

**Projected cost.** About 9 configurations × 256 contexts × 4 plans: about 0.2–0.3 GPU-h at the measured 690 rows/s
(FP32, keyed CPU sampling). **Not requested yet.**

## 6. Can a cheap selector reproduce the measured policy, and does it help generation?

**Cost.** The measured selection costs 2 + 2|V| plan passes per state: 28 at S3.

**Cheap candidates, in order of cost:**
1. **PRED-COPY / VALUE-GROUP.** One pass or none. *Measured in §3b:* they do **not** capture PLAN's gain.
   PRED-COPY is 0.12–0.22 nats per target worse, and VALUE-GROUP is 0.29–0.45 worse.
2. **A learned scorer.**
   - A small attention scorer over (c, V, z_V) → the edge-score map.
   - Trained by regression on measured U / M2 maps, the E3b estimator. The saved GD maps provide about 3k S3 and about
     3k S2 training states.
   - Evaluated on held-out contexts with the §5 policies.
   - E3's result (§4) is the direct evidence on whether utility regression learns state-dependent structure.

**Testing on generated videos.**
- The selector must change *generation*, not only prediction: choose which fine slots are committed together, and
  which visible sources each reads, at a matched number of passes.
- **First, plan-level measures:**
  - posterior-plan NLL under the parallel sampler;
  - fine-level code statistics, which item 4 shows are over-dispersed in the prior.
- **Then videos,** with the existing validity and coverage metrics.
- **Caveat (revised 2027-01-01).** The D1 decoder *is* sensitive to the plan (§3c). It is insensitive to the graph
  used to generate the plan, and to the fine *arrangement*. A selector that changes only the arrangement cannot change
  the video. The video test must measure the plans' code multisets first.

## 7. What the evidence says about the broader hypothesis (organization discovered during generation)

**Within a level: supported, with a major qualification.**
- Once fine values are generated, the fine slots organize into value-sharing groups that depend on the generated
  values.
- A state-specific sparse reading then recovers about 96% of the dense information per target.
- That organization could not be read from the context (CTX-SHUF ≈ CTX at S3) or from the coarse level (S2).
- **Qualification (revised 2027-01-01).**
  - The earlier "largely copies" reading is withdrawn (§3b). About half of PLAN's gain is copying on the right
    targets. About 40% comes from non-copy sources, often by avoiding a misleading one. Part is slot-specific.
  - The code is **under-used, not collapsed** (§3c): 7 codes, 7–8 bits of joint collision entropy.
  - The organization lives in the fine **arrangement**, which the decoder ignores (§3c). So it is organization of the
    plan model's representation, not yet of anything the video depends on.

**Across levels: not supported in this model.**
- Coarse→fine dependence is essentially static: at S2, PLAN ties VIS and CTX.
- Coarse sources recover only 28–50% of a target's dense gain.
- Whether a different order organizes better (fine before the coarse level completes) is untested; see §5's curves.

**For parallel development and selective revision.**
- If fine slots form value groups, committing one slot per group in parallel, then copying within groups, would be
  both parallel and consistent. Committing same-group slots independently would not.
- That is the E4 question, now motivated by observed structure. E4's revision and its review remain pending.

**Not established.**
- Any generative payoff.
- Whether the arrangement structure reflects video content. The decoder ignores it (§3c), which points to a
  property of the representation.
- Whether a model trained with sparse, state-dependent graphs would organize the same way (the D1 model was trained
  dense).
