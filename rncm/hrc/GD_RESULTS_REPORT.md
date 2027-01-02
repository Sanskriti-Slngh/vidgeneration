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
- **Secondary S3** (z1 plus 5 fine slots visible): large gains (§3). They are largely explained by redundant
  encoding of the fine level (§3, item 4).

**(d) Does the learning mechanism work?** In its repaired form, yes, in the CD1 toy (§4): a separate gate regressing measured removal utility passes the original CD1 rule at both seeds (3b GO). Straight-through fails (3c NO-GO), and the shared-trunk supervised control failed to optimise (3a NO-GO).

## 3. The S3 audit (post hoc, exploratory; saved states only; no verdict changes)

All numbers are nats per state on the 24/|H| scale (11 hidden fine targets at S3). **Divide by about 2.2 for nats per
target.**

**Item 1: PLAN-U against the strongest comparators** (paired, Δ = X − PLAN-U; > 0 means PLAN is better):

| S3 | VIS-M2 | CTX-M2 | PLAN-M2 |
|---|---|---|---|
| posterior, d1 | +3.21 [2.29, 4.14] / +3.03 [1.89, 4.17] | +5.11 / +4.54 (CIs > 0) | +3.86 / +2.46 |
| posterior, d2 | +0.82 [0.01, 1.70] / +0.53 [−0.53, 1.60] | +2.22 [1.25, 3.27] / +0.98 [−0.08, 2.06] | +0.63 / −0.52 (CIs include 0) |
| completions, d1 | +11.1 / +13.0 | +11.9 / +13.3 | +8.2 / +8.4 |
| completions, d2 | +5.2 / +6.2 | +5.6 / +6.9 | +2.4 / +1.2 |

- VIS-M2 is far stronger than the preregistered comparator (VIS-U), which mostly picked coarse sources (22% / 44%
  fine).
- Against VIS-M2, the **real-data (posterior)** S3 advantage is about 3 nats at d1 (about 0.14 nats per target).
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

**Item 3: per-target routing versus one informative source** (three S3 state sets, d1):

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

**Item 4: redundancy.** This largely explains the S3 result.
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

**Reading.**
- The S3 effect is mostly **copy routing**: send each hidden fine slot to a visible fine slot that holds the same code.
- *Which* slots share a code is decided by the generated values. PLAN-SHUF, POSTMATCH and S2 cannot anticipate it,
  so this is genuinely generated-state dependence.
- It is dependence within a low-entropy, redundant code (slots grouped by a shared value), not interaction between
  distinct concepts.
- It is consistent with E0's failed distributed-code criterion: single slots already carry most of the probe
  information.
- Real posterior plans are *more* redundant than the model's own samples (about 3 vs about 4 distinct codes), so the
  prior over-disperses the fine level.

**Item 5: decomposition** (the same 11 targets throughout; three state sets; 40 / 41):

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
1. **PRED-COPY / VALUE-GROUP.** One pass or none. Given item 4, these may capture most of PLAN's gain.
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
- **Caveat.** The D1 decoder is insensitive to the plan (EMPTY generates as well as DENSE; S1, D1). A null video
  result would be uninformative until a plan-sensitive decoder exists.

## 7. What the evidence says about the broader hypothesis (organization discovered during generation)

**Within a level: supported, with a major qualification.**
- Once fine values are generated, the fine slots organize into value-sharing groups that depend on the generated
  values.
- A state-specific sparse reading then recovers about 96% of the dense information per target.
- That organization could not be read from the context (CTX-SHUF ≈ CTX at S3) or from the coarse level (S2).
- **Qualification:** it is largely an organization of *copies* in a collapsed code (6–7 codes in use), not of
  independent concepts.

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
- Whether the copy structure reflects video content or tokenizer / code collapse.
- Whether a model trained with sparse, state-dependent graphs would organize the same way (the D1 model was trained
  dense).
