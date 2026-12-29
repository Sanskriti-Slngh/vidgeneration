# PPL-2 report: dedicated prior (Stage I), 2 × 2 predictability × nested dropout (Stage II), evaluation (Stage III), interpretation (Stage IV)

**Status:** final (2026-12-28). **Errata added 2026-12-28 by PPL-3 Phase 1 (§9 at the end):** generator-call counts (E1), the "first slot carries most" and "in-distribution" statements (E2), r_ctx normalization (E3). Every corrected statement is kept below, struck through, with the correction next to it. No result, verdict or criterion changed.
- **Budget:** 12.77 of 15 union GPU-hours (`results/s3/ppl2/gpu_ledger.json`).
- **Analyses:** `results/s3/ppl2/{stage1_readout,beta_selection,p2_analysis}.json`, computed mechanically by `p2_analyze.py` / `p2_analyze_s2.py`. Both were committed before the outputs existed.
- **Pools and seeds:** dev2 and dev3t only; confirm3, confirm2 and the Study 1 pool stay sealed. Every main arm was trained at seeds 40 and 41; no seed was selected or pooled.

## 0. Plain-English summary

1. **Did we improve video generation?**
   - **Relative to the learned-plan generator G-LAT: yes, substantially.**
     - Precision (the share of sampled futures that are legal) rose from 0.17 / 0.19 to 0.48 / 0.46 for the PPL-2 arm CAB at seeds 40 / 41, and to 0.49 / 0.46 for CB.
     - Coverage of the valid futures nearly doubled: COV / ceiling 0.38 / 0.42 → 0.76 / 0.72.
     - Coordination of future motion by the plan, κ_T, rose above G-LAT at both seeds. For C0 it exceeds the designed hierarchy G-HIER at seed 41 (0.43 vs 0.33).
   - **Relative to the best baselines: no.**
     - CAB is 0.04 below G-FLAT and 0.06–0.07 below G-HIER in precision, so precision non-inferiority is **not** shown.
     - Its coverage is non-inferior to G-FLAT at both seeds.
2. **Did the predictability objective cause it? No.**
   - **Factor A** (the encoder-side rate penalty, β\* = 0.1) changes precision by −0.009 / +0.005, with CIs around 0.
   - It lowered the rate mainly by making the posterior noisier (higher posterior entropy, lower posterior gain), not by making the plan more context-predictable.
   - **The improvement comes from the change of posterior type:** C0, with no rate penalty, is +0.22 / +0.20 above G-LAT-40.
     - "Posterior type" bundles three changes: a stochastic categorical code instead of a deterministic VQ code; no prior-fitting gradient into the encoder; and a soft prior target.
   - **Other components are small:**
     - the training recipe (40% prior rows) gives +0.045 / +0.028;
     - a dedicated prior on the old representation gives +0.035 / +0.011.
3. **Did the model learn a useful ordering? Partly.**
   - **Factor B (nested dropout) learns a coarse-to-fine allocation.** ~~The first plan slot alone carries most of the plan's effect:~~ **[E2]** A single plan slot carries a large share of the plan's effect in the B arms, but which slot matters is only partly ordered: under ORACLE the first slot beats a random slot in 3 of 4 arm × seed cases, while under PRIOR the first-slot advantage is not significant at either seed (CIs include 0). Part of the gap to C0 is training-distribution match, not allocation (E2).
     - ORACLE precision with only slot 1 visible is 0.51 / 0.42 in CB, vs 0.26 / 0.29 in C0 (C0's realizer never saw truncated plans: out of distribution for C0, E2);
     - a 1-slot PRIOR plan reaches 0.42 / 0.39, against 0.49 / 0.46 for the full plan; a 1-slot PRIOR plan of a RANDOM slot reaches 0.40 / 0.36 (CB) and 0.43 / 0.38 (CAB).
   - **Its effect on full-plan PRIOR precision is small:** +0.045 / +0.040. That is Holm-significant at both seeds but below the prespecified 0.05 margin for a finding.
   - **The sampling order at inference does not matter:** slot vs random order, |Δ| ≤ 0.026.
4. **Were diversity and validity preserved? Mostly yes.**
   - No categorical arm triggered the information-discard flag or the collapse rule.
   - Within-context plan diversity, spread and coverage equal the baselines'.
   - ORACLE and VALID decoded quality are above G-LAT's.
   - **The exception is identity:** nested dropout increases identity failures (+0.09 / +0.03). CAB has IDN failure 0.64 / 0.58, vs G-FLAT 0.40 / 0.47.
5. **Which components are responsible?** Posterior type: about +0.21 precision. Nested dropout: about +0.04. Training recipe: about +0.03. Rate penalty: about 0. Dedicated prior on the old representation: about +0.02.
6. **What is the legitimate contribution?** A learned plan latent can be made sampleable.
   - With the categorical posterior, the learned prior conditions on the context (r_ctx 0.50–0.71 vs 0.01–0.04 for every VQ-posterior arm, including the dedicated prior). **[E3]** r_ctx is a ratio; most of its contrast comes from the denominator (the VALID plans' own conditioning gap is ~0.3–0.5 slots for categorical arms vs ~3.5–4.1 for VQ arms). The absolute PRIOR conditioning gap is still 2.2–4.5 × larger for categorical arms (0.19–0.25 vs 0.04–0.15 slots). It closes 67–89% of G-LAT's prior gap while keeping coverage and the plan's control over motion.
   - Explicit predictability pressure is not needed for this.
   - ~~Nested dropout makes the first slot carry most of the plan.~~ **[E2]** Nested dropout makes single slots (first or random) carry a large share of the plan; a first-slot-specific advantage is clear under ORACLE at s40 and weaker / seed-dependent elsewhere.
   - The architecture does **not** beat a no-plan generator in precision.
7. **Most important remaining experiment:** decompose "posterior type" (§7).

## 1. Protocol adherence

- **Committed before outcomes:** the protocol (9aaf0a8), the pilot rule and the Stage I rule; the Stage II analysis was committed before any Stage II output existed. All were applied as committed.
- **Amendment A1** changed only the priority order, under GPU contention from other users. The primary 2 × 2 and its evaluations went before the secondary G-LAT-40.
- **Implementation incidents (all recorded):**
  - the revision-1 categorical posterior collapsed in a smoke run (§2.6 of the protocol);
  - the four pilot evaluations crashed on a leftover revision-1 call after about 60 s each, with no outputs written; they were fixed and rerun unchanged (f7e9e07);
  - the scheduler's training-memory requirement was set from the measured profile (3.5 GiB peak; the +2 GB margin is unchanged).
- **Not run:** nothing. Every primary and secondary item ran, at full size.


Protocol: `PROTOCOL_PPL2.md` (committed 9aaf0a8 before any outcome; amendment A1 = priority order only). Ledger: `results/s3/ppl2/gpu_ledger.json` (cap 15 union GPU-hours).

## 2. Stage I: dedicated prior on the frozen G-LAT posterior (`results/s3/ppl2/stage1_readout.json`)

**Setup:** DP is trained on the frozen G-LAT codes. Sampling uses G-LAT's four-pass plan sampler and the frozen G-LAT realizer.

dev2 val (2,048 contexts) and COV (256 × 16); paired bootstrap 95% CIs:

| seed | arm | precision | COV / ceiling | spread ratio | IDN failure |
|---|---|---|---|---|---|
| 40 | G-LAT PRIOR | 0.174 [0.158, 0.191] | 0.383 [0.344, 0.424] | 0.729 | 0.746 |
| 40 | G-LAT ORACLE | 0.532 [0.510, 0.554] | 0.309 | 0.240 | 0.606 |
| 40 | **DP PRIOR** | **0.209 [0.192, 0.228]** | **0.454 [0.413, 0.496]** | 0.793 | 0.732 |
| 40 | G-HIER | 0.536 | 0.762 | 0.863 | 0.461 |
| 40 | G-FLAT | 0.519 | 0.739 | 0.836 | 0.399 |
| 41 | G-LAT PRIOR | 0.185 [0.168, 0.202] | 0.421 [0.381, 0.461] | 0.839 | 0.741 |
| 41 | G-LAT ORACLE | 0.525 [0.504, 0.547] | 0.298 | 0.238 | 0.588 |
| 41 | **DP PRIOR** | **0.196 [0.180, 0.214]** | **0.471 [0.429, 0.512]** | 0.896 | 0.711 |
| 41 | G-HIER | 0.532 | 0.776 | 0.841 | 0.486 |

**Prespecified criteria (§6.1):**

| | seed 40 | seed 41 | threshold |
|---|---|---|---|
| gap recovery (DP − G-LAT) / (ORACLE − G-LAT) | 0.098 [0.044, 0.151] | 0.033 [−0.027, 0.091] | ≥ 0.5 |
| r_ctx (DP; G-LAT for reference) | 0.022 [0.015, 0.031] (G-LAT 0.010) | 0.042 [0.026, 0.061] (G-LAT 0.027) | ≥ 0.5 |
| collapse checks (COV, spread, diversity) | pass | pass | pass |

**Reading (prespecified):** a dedicated prior on this representation does not recover the gap. Point by point:
- **Effect size:** DP improves precision slightly at seed 40 (+0.035 [0.016, 0.055]); at seed 41 the change is +0.011 and the CI includes 0.
- **Coverage:** COV / ceiling improves by about 0.05–0.07.
- **Baselines:** DP remains about 0.31–0.34 below G-HIER and G-FLAT in precision.
- **Caveat (per the protocol):** this is not proof that the representation is intrinsically unpredictable. Only one prior architecture and one training length were tested.

**Context use (`ctxuse.json`).** Prior CE per hidden plan token on the VALID posterior plans, correct vs shuffled context:

| | seed 40, m = 0 | seed 40, m = 1 | seed 40, m = 8 | seed 41, m = 0 |
|---|---|---|---|---|
| G-LAT joint prior: CE (ΔCE_ctx) | 6.38 (+0.73) | 4.31 (+0.27) | 3.27 (+0.08) | 6.29 (+0.77) |
| DP: CE (ΔCE_ctx) | 6.32 (+0.84) | 4.58 (+0.37) | 3.47 (+0.08) | 6.11 (+0.87) |

Here m = 0 means all 20 slots are hidden. Uniform over 1,024 codes is 6.93 nats.

**What the table shows:**
- **Context use:** both priors use the context; ΔCE_ctx > 0 at m = 0.
- **Strength:** the information is weak. CE with all slots hidden is only 0.6–0.8 nats below uniform.
- **Reliance on committed tokens:** once a single plan token is visible, CE falls by about 2 nats and the context effect shrinks by about 3×. The priors rely mostly on the plan tokens already committed: the "relies excessively on earlier plan tokens" pattern of §4.2.

**Plan agreement under a context swap** (dev2 val, identical keys): G-LAT 0.49 / 0.46 and DP 0.37 / 0.32 (s40 / s41). Under a key swap with a fixed context, agreement is 0.001–0.003. Sampled plans are therefore determined mainly by the sampling keys and earlier tokens, and much less by the context.

## 3. β pilot (`results/s3/ppl2/beta_selection.json`; seed 39, 120k videos, pilot pool 1,024 contexts)

| β | PRIOR precision | posterior gain (nats / token) | ORACLE CE | context-only rate (nats / slot) | ΔCE_ctx at m = 0 | live codes |
|---|---|---|---|---|---|---|
| 0 | 0.262 [0.235, 0.289] | 2.621 | 3.601 | 1.708 | 1.071 | 1,024 |
| 0.1 | 0.264 [0.237, 0.290] | 2.527 | 3.609 | 1.563 | 1.005 | 1,024 |
| 0.3 | 0.282 [0.255, 0.311] | 2.462 | 3.614 | 1.379 | 0.961 | 1,024 |
| 1 | 0.257 [0.230, 0.284] | 2.337 | 3.630 | 1.194 | 0.898 | 1,024 |

- **Collapse checks:** all β > 0 pass.
- **Rule (§3.4):** the highest precision is at β = 0.3. β = 0.1 is within 0.02 and has the larger posterior gain, so **β\* = 0.1**, applied as committed.
- **Pilot observation** (not a test): the rate falls with β (1.71 → 1.19 nats), while ΔCE_ctx also falls slightly. In the pilot, the predictability pressure lowers the rate by making the posterior less informative, not by making it more context-dependent.

## 4. Stage II primary results

### 4.1 Absolute quality (dev2, PRIOR samples, T 1.0, random order; 95% paired-bootstrap CIs)

| arm | s40 precision | s40 COV / ceiling | s41 precision | s41 COV / ceiling |
|---|---|---|---|---|
| G-LAT (frozen reference) | 0.174 [0.158, 0.191] | 0.383 [0.344, 0.424] | 0.185 [0.168, 0.202] | 0.421 [0.381, 0.461] |
| DP (Stage I) | 0.209 [0.192, 0.228] | 0.454 [0.413, 0.496] | 0.196 [0.180, 0.214] | 0.471 [0.429, 0.512] |
| G-LAT-40 (recipe) | 0.220 [0.202, 0.238] | 0.471 [0.433, 0.512] | 0.213 [0.195, 0.231] | 0.420 [0.378, 0.462] |
| C0 (categorical) | 0.441 [0.420, 0.463] | 0.705 [0.668, 0.741] | 0.415 [0.393, 0.436] | 0.690 [0.653, 0.725] |
| CA (+ rate) | 0.438 [0.417, 0.460] | 0.709 [0.673, 0.743] | 0.423 [0.402, 0.445] | 0.733 [0.697, 0.767] |
| CB (+ nested dropout) | 0.493 [0.472, 0.514] | 0.744 [0.706, 0.780] | 0.458 [0.437, 0.480] | 0.713 [0.676, 0.749] |
| **CAB (PPL-2)** | **0.478 [0.456, 0.500]** | **0.756 [0.720, 0.790]** | **0.460 [0.438, 0.481]** | **0.717 [0.681, 0.752]** |
| G-FLAT (no plan) | 0.519 [0.498, 0.541] | 0.739 [0.704, 0.772] | 0.504 [0.482, 0.526] | 0.726 [0.690, 0.759] |
| G-HIER (designed plan) | 0.536 [0.514, 0.557] | 0.762 [0.727, 0.796] | 0.532 [0.510, 0.553] | 0.776 [0.742, 0.808] |

### 4.2 Primary family (Holm over 6 tests per seed; a finding needs both seeds)

| test | s40 estimate [CI], Holm | s41 estimate [CI], Holm | result |
|---|---|---|---|
| P1: A main effect, precision | −0.009 [−0.027, 0.009], no | +0.005 [−0.014, 0.024], no | **not found** |
| P2: B main effect, precision | +0.045 [0.026, 0.064], **rejected** | +0.040 [0.022, 0.059], **rejected** | **not found**: Holm-significant at both seeds, but the point estimates are below the prespecified 0.05 |
| P3: CAB − G-FLAT, precision (> −0.05) | −0.042 [−0.069, −0.015], no | −0.044 [−0.072, −0.018], no | not shown |
| P4: CAB − G-FLAT, COV / ceiling (> −0.05) | +0.017 [−0.005, 0.040], **rejected** | −0.009 [−0.033, 0.015], **rejected** | **holds** |
| P5: CAB − G-HIER, precision (> −0.05) | −0.058 [−0.085, −0.031], no | −0.072 [−0.099, −0.045], no | not shown |
| P6: CAB − G-HIER, COV / ceiling (> −0.05) | −0.007 [−0.031, 0.018], **rejected** | −0.059 [−0.082, −0.035], no | not shown (s40 only) |

**§6.2 reading (automatic):** P1 is not found, and C0 closes the gap at both seeds. The reading is therefore **recipe or posterior type, not encoder-side predictability**. The recipe alone (G-LAT-40) closes only 8–13%, so the attribution is **posterior type**. P2 is not found, so ordering adds nothing at the level of precision. The ordering block (§6) is still reported.

### 4.3 Secondary contrasts (descriptive)

| contrast (precision) | s40 | s41 |
|---|---|---|
| posterior type: C0 − G-LAT-40 | +0.222 [0.197, 0.247] | +0.202 [0.177, 0.226] |
| recipe: G-LAT-40 − G-LAT | +0.045 [0.024, 0.066] | +0.028 [0.007, 0.049] |
| dedicated prior: DP − G-LAT | +0.035 [0.016, 0.055] | +0.011 [−0.009, 0.032] |
| interaction A × B | −0.012 [−0.049, 0.024] | −0.007 [−0.044, 0.030] |
| CAB − DP | +0.268 [0.243, 0.293] | +0.264 [0.239, 0.288] |
| A main effect, COV / ceiling | +0.008 [−0.006, 0.021] | +0.023 [0.008, 0.039] |
| B main effect, COV / ceiling | +0.043 [0.026, 0.062] | +0.003 [−0.016, 0.023] |
| B main effect, identity failure (higher is worse) | +0.089 [0.070, 0.107] | +0.031 [0.013, 0.049] |

## 5. Gap closure, information retention and context use (user points 2 and 3)

### 5.1 Gap closure

Reference gap closure = (PRIOR_X − PRIOR_G-LAT) / (ORACLE_G-LAT − PRIOR_G-LAT), against the frozen G-LAT of the same seed. Gap claims use only this quantity.

| arm | reference gap closure s40 / s41 | ORACLE_X s40 / s41 | within-model gap (ORACLE − PRIOR) s40 / s41 | posterior gain (nats / token) s40 / s41 | information-discard flag | collapse rule |
|---|---|---|---|---|---|---|
| DP | 0.10 [0.04, 0.15] / 0.03 [−0.03, 0.09] | 0.532 / 0.525 (G-LAT's) | 0.32 / 0.33 | 2.69 / 2.78 (G-LAT's) | no | — |
| G-LAT-40 | 0.13 [0.07, 0.18] / 0.08 [0.02, 0.14] | 0.461 / 0.459 | 0.24 / 0.25 | 2.02 / 1.88 | **yes** (ORACLE < G-LAT − 0.05) | no |
| C0 | 0.75 [0.68, 0.82] / 0.67 [0.60, 0.75] | 0.642 / 0.639 | 0.20 / 0.23 | 3.32 / 3.34 | no | no |
| CA | 0.74 [0.67, 0.81] / 0.70 [0.63, 0.77] | 0.642 / 0.605 | 0.20 / 0.18 | 3.22 / 3.05 | no | no |
| CB | 0.89 [0.82, 0.96] / 0.80 [0.73, 0.88] | 0.569 / 0.592 | 0.08 / 0.13 | 2.16 / 2.50 | no | no |
| CAB | 0.85 [0.78, 0.92] / 0.81 [0.74, 0.88] | 0.590 / 0.591 | 0.11 / 0.13 | 2.03 / 2.50 | no | no |

**Reading:**
- **The categorical arms' gap closure is not oracle deterioration.** Their ORACLE is above G-LAT's (0.57–0.64 vs 0.53), and their within-model gap is 1.6–4.5× smaller than G-LAT's (0.36 / 0.34).
- **Nested dropout narrows the within-model gap from both sides.** PRIOR rises and ORACLE falls: B lowers the posterior gain by about 1 nat per token. So B removes some future information from the plan, while still staying above G-LAT's ORACLE.

### 5.2 Conditional diagnostic (F2 statistics; VALID = posterior plans of 16 simulated valid futures per COV context)

| arm | r_ctx s40 / s41 | hit-rate ratio s40 / s41 | decoded VALID precision s40 / s41 | VALID COV / ceiling | RECOMB precision | decoded PRIOR precision (COV set) |
|---|---|---|---|---|---|---|
| G-LAT | 0.010 / 0.027 | 0.05 / 0.08 | 0.489 / 0.501 | 0.81 / 0.81 | 0.44 / 0.42 | 0.16 / 0.18 |
| DP | 0.022 / 0.042 | 0.06 / 0.11 | (G-LAT's) | (G-LAT's) | (G-LAT's) | 0.19 / 0.19 |
| G-LAT-40 | 0.015 / 0.023 | 0.06 / 0.06 | 0.443 / 0.438 | 0.76 / 0.74 | 0.40 / 0.39 | 0.21 / 0.19 |
| C0 | **0.57 / 0.50** | 0.63 / 0.52 | 0.616 / 0.636 | 0.87 / 0.87 | 0.53 / 0.53 | 0.41 / 0.38 |
| CA | **0.62 / 0.71** | 0.67 / 0.75 | 0.626 / 0.590 | 0.88 / 0.87 | 0.53 / 0.49 | 0.42 / 0.42 |
| CB | **0.55 / 0.59** | 0.61 / 0.71 | 0.551 / 0.572 | 0.83 / 0.86 | 0.50 / 0.52 | 0.45 / 0.44 |
| CAB | **0.52 / 0.65** | 0.65 / 0.71 | 0.553 / 0.579 | 0.82 / 0.84 | 0.50 / 0.50 | 0.46 / 0.43 |

**Reading:**
- **VQ-posterior priors barely condition on the context.** Every VQ-posterior prior (G-LAT, its dedicated prior, G-LAT-40) has r_ctx ≤ 0.04.
- **Categorical-posterior priors reach r_ctx ≥ 0.5 at both seeds.**
- **Factor A raises r_ctx somewhat** (CA − C0 +0.04 / +0.21; CAB − CB −0.03 / +0.06), with no effect on precision.

### 5.3 Context use of the prior (valid-token CE, correct vs shuffled context, keys fixed; nats per hidden token; uniform = 6.93)

| arm | CE, m = 0 (all hidden) | ΔCE_ctx, m = 0 | CE, m = 1 | CE, m = 8 | ΔCE_ctx, m = 8 | plan agreement under a context swap | context-only rate (nats / slot) | posterior entropy H(q) |
|---|---|---|---|---|---|---|---|---|
| G-LAT s40 / s41 | 6.38 / 6.29 | 0.73 / 0.77 | 4.31 / 3.98 | 3.27 / 3.03 | 0.08 / 0.10 | 0.49 / 0.46 | (deterministic) | 0 |
| DP | 6.32 / 6.11 | 0.84 / 0.87 | 4.58 / 3.76 | 3.47 / 2.57 | 0.08 / 0.07 | 0.37 / 0.32 | — | 0 |
| G-LAT-40 | 6.36 / 6.38 | 0.71 / 0.70 | 3.56 / 3.43 | 2.57 / 2.31 | 0.02 / 0.04 | 0.47 / 0.47 | — | 0 |
| C0 | 6.09 / 6.12 | **1.56 / 1.61** | 5.85 / 5.84 | 5.26 / 5.10 | 0.58 / 0.44 | 0.27 / 0.25 | 1.96 / 2.07 | 4.12 / 4.05 |
| CA | 6.09 / 6.17 | 1.46 / 1.36 | 5.88 / 5.97 | 5.35 / 5.46 | 0.51 / 0.47 | 0.29 / 0.32 | 1.69 / 1.53 | 4.40 / 4.64 |
| CB | 6.17 / 6.27 | 1.54 / 1.42 | 5.66 / 6.01 | 5.05 / 5.38 | 0.27 / 0.41 | 0.27 / 0.30 | 1.78 / 1.68 | 4.39 / 4.59 |
| CAB | 6.23 / 6.31 | 1.46 / 1.38 | 5.68 / 6.09 | 5.15 / 5.52 | 0.14 / 0.44 | 0.28 / 0.31 | 1.58 / 1.55 | 4.65 / 4.76 |

**Reading (the mechanism, descriptive):**
- **VQ-posterior priors rely on earlier plan tokens.** With one plan token visible, their CE drops by 2–3 nats, and the context effect nearly vanishes by m = 8. Their plans are predictable *from each other* rather than *from the context*: the "relies excessively on earlier plan tokens" pattern of §4.2.
- **This matches the documented gradient path.** In G-LAT and G-LAT-40, the prior CE reaches the encoder through the VQ straight-through estimator: an inter-slot predictability pressure. The categorical arms block that path.
- **Categorical-posterior priors use the context about twice as much** (ΔCE 1.4–1.6 nats at m = 0), and they keep using it as plan tokens are revealed.
- **What factor A does:** it lowers the context-only rate (C0 → CA: −0.27 / −0.54 nats per slot) mainly by raising the posterior entropy (+0.28 / +0.59 nats), not by lowering the CE of the prior. This is rate reduction by information discard, within the free-bits floor. It is consistent with the pilot.

### 5.4 Coordination (κ_T, dev3t, cv tracker, all contexts; S3-A definition)

| arm | κ_T s40 | κ_T s41 |
|---|---|---|
| G-LAT | 0.256 [0.244, 0.268] | 0.332 [0.315, 0.349] |
| G-HIER | 0.378 [0.358, 0.398] | 0.332 [0.313, 0.351] |
| G-FLAT | 0.339 [0.321, 0.358] | 0.325 [0.307, 0.342] |
| DP (secondary) | 0.290 | 0.388 |
| G-LAT-40 | 0.323 [0.306, 0.340] | 0.284 [0.268, 0.300] |
| C0 | 0.389 [0.368, 0.411] | 0.431 [0.409, 0.454] |
| CA | 0.392 [0.371, 0.415] | 0.399 [0.376, 0.422] |
| CB | 0.364 [0.342, 0.387] | 0.366 [0.344, 0.388] |
| CAB | 0.350 [0.329, 0.371] | 0.371 [0.350, 0.392] |

**Reading:**
- Every categorical arm exceeds G-LAT by 0.03–0.14 (paired CIs exclude 0), and none meets the collapse rule.
- C0 and CA are at or above G-HIER. Nested dropout lowers κ_T slightly.

## 6. Ordering (factor B; secondary items, all run)

### 6.1 ORACLE precision with only the first m slots visible (dev2 val, contexts 0..1023)

| m | C0 s40 / s41 | CB s40 / s41 | CA s40 / s41 | CAB s40 / s41 |
|---|---|---|---|---|
| 1 | 0.26 / 0.29 | **0.51 / 0.42** | 0.24 / 0.29 | **0.50 / 0.43** |
| 2 | 0.29 / 0.36 | 0.55 / 0.47 | 0.27 / 0.36 | 0.52 / 0.48 |
| 4 | 0.44 / 0.44 | 0.56 / 0.54 | 0.39 / 0.44 | 0.54 / 0.55 |
| 8 | 0.52 / 0.48 | 0.57 / 0.58 | 0.55 / 0.55 | 0.58 / 0.57 |
| 20 (full ORACLE) | 0.64 / 0.64 | 0.57 / 0.59 | 0.64 / 0.61 | 0.59 / 0.59 |

~~**In-distribution comparison:**~~ **[E2] Not in distribution for the non-B arms:** their realizers were never trained on truncated plans, so this contrast mixes allocation with training-distribution match. B arms' first-m minus the non-B partners' first-m, ORACLE.
- **CB − C0:** m = 1: +0.25 [0.21, 0.28] / +0.12 [0.09, 0.16]; m = 4: +0.13 / +0.10; m = 8: +0.06 / +0.10.
- **CAB − CA:** m = 1: +0.26 / +0.14.

**PRIOR plans of only m slots** (slot order):
- B arms at m = 1 reach 0.42–0.43 / 0.39–0.40, against 0.23 / 0.27–0.28 for the non-B arms.
- Their full-plan PRIOR precision is 0.46–0.49.

**Within-arm first-m − random-m** (ORACLE; an upper bound on a learned content order, because B arms never saw random subsets in training):
- B arms: +0.01 to +0.075.
- Non-B arms: −0.06 to +0.04 (the control).

**Realization CE gain:**
- B arms gain 0.45–0.62 nats per code token from the first slot alone, of 0.87–0.99 for all 20 slots.
- C0 / CA gain 0.32–0.48 of 1.52–1.90.

**Inference order (identical weights):** slot − random PRIOR precision is −0.016 / −0.011 (C0), +0.003 / +0.002 (CA), −0.026 / +0.015 (CB) and −0.021 / +0.001 (CAB). All |Δ| ≤ 0.026 and all CIs include or touch 0.

**Reading:**
- **A coarse-to-fine allocation emerged:** ~~under nested dropout, the first one or two slots carry most of what the plan contributes.~~ **[E2]** under nested dropout one or two slots carry a large share of what the (smaller) full plan contributes: first slot 49–67% of the full-plan CE gain, a random slot 26–53% (C0: 24–26% either way). The ordered part (first − random) is 0.12–0.23 nats at m = 1.
- **The total information in the plan falls:** the full-plan CE gain is about halved, and ORACLE drops.
- **The sampling order at inference does not matter.**
- **The learned order buys a small full-plan precision gain** (+0.04), and much shorter plans: a 1-slot plan is within about 0.06 of the 20-slot plan. **[E2]** A 1-slot plan of a random slot is within about 0.05–0.10; plan calls still cost generator passes (E1), and the context-alone (0-slot) reference was not measured in PPL-2.

### 6.2 Plan temperature 0.7 (declared secondary)

- C0: +0.035 / +0.057.
- CA: +0.04 / +0.05.
- CB: +0.02 / +0.03.
- CAB: +0.015 / +0.045, reaching 0.493 / 0.505 (G-FLAT 0.519 / 0.504). COV / ceiling changes −0.015 / −0.019.
- G-LAT-40 and DP at T 0.7: 0.29 / 0.29 and 0.27 / 0.25.

This is not a primary claim (secondary, declared, one temperature).

## 7. Stage IV interpretation (§6.3)

**A did not work.** The rate term was active:
- 25–75% of slots sat at the free-bits floor in the A arms at the end of training, against 6–40% without A;
- the training rate fell by 0.08–0.38 nats per slot;
- the evaluated context-only rate fell by 0.27 / 0.54 nats per slot (C0 → CA).
- How the rate fell: through higher posterior entropy and lower posterior gain.
- Context use did not improve: ΔCE_ctx did not rise.
- Precision did not improve.

By the §6.3 classification, the failure is the mechanism: the rate fell without more context use. It is not optimization (training curves normal), not collapse (no flag) and not the representation: the categorical representation is context-predictable even at β = 0.

**B worked weakly at the level of precision and strongly at the level of organization:**
- a hierarchy emerged (§6.1);
- shorter plans suffice (a 1-slot PRIOR plan reaches 85–90% of full-plan precision; **[E2]** a random 1-slot plan 79–89%; without the 0-slot reference this is not a share of the plan's benefit);
- the A × B interaction is ≈ 0.

**The architecture approaches but does not match the baselines in precision.** Its concrete extra advantage, with its measure:
- the learned plan controls future motion at least as much as the designed hierarchy (κ_T C0 0.39 / 0.43 vs G-HIER 0.38 / 0.33);
- ~~a one-slot plan suffices for most of the effect.~~ **[E2]** a one-slot plan keeps most of the full-plan precision level (the plan's incremental benefit over context alone is not measured here).

**What caused the large gain over G-LAT: "posterior type", a bundle of three changes:**
1. stochastic categorical vs deterministic VQ codes;
2. no prior-CE gradient into the encoder, where G-LAT's straight-through path created inter-slot predictability pressure;
3. a soft vs hard prior target.

The context-use profile (§5.3) points to (2), or to (1) and (2) together: VQ priors rely on earlier plan tokens, categorical priors on the context. That attribution is not isolated.

**Strongest alternative explanation:** stochasticity alone. A noisy posterior (H(q) ≈ 4–4.8 nats of 6.93) may simply make the prior's targets smoother and easier to fit, whatever the gradient path.

**Most decisive next experiment** (not run; no new tier without approval): two arms at both seeds, separating the bundle:
- **(i)** G-LAT with the straight-through path of visible prior-row tokens blocked (stop-gradient; a one-line change, still deterministic VQ);
- **(ii)** the categorical posterior with that path opened.

If (i) closes most of the gap, the cause of G-LAT's failure is the implicit inter-slot predictability pressure, and the method contribution is "do not let prior fitting shape the plan encoder". If only (ii)'s counterpart works, the cause is stochasticity. A confirmation on confirm3 would follow only after that and with approval.

## 8. Cost

- **Ledger:** 12.77 union GPU-hours of the 15 h cap, including tests, profiling, two smokes, the four failed pilot-evaluation attempts, all trainings and all evaluations.
- **Training wall time per arm** (240k videos, shared GPU, up to 3 concurrent):
  - categorical arms 1.42–1.48 h;
  - G-LAT-40 1.59–1.73 h;
  - DP 1.24 h;
  - G-FLAT s41 1.25 h.
- **Compute units:** identical across the 2 × 2 (22,500). DP: 11,250.
- **Inference:** every plan arm uses 8 generator calls per sample (4 plan + 4 realization), ~~against G-FLAT's 4 realization passes. Measured latency on the shared GPU is noisy (1.5–3.3 s per 256-sample batch per stage; `latency.json`) and is not interpreted beyond "the plan doubles the generator calls".~~ **[E1]** and so does G-FLAT (4 in `draw_S` + 4 in `draw_R`, 660 tokens vs 680). Measured with forward hooks (`results/s3/ppl3/cost.json`): 146.8 vs 141.4 GFLOPs per sample (+3.8%, from the 20 plan positions), latency 2.17 vs 2.16 s per 256 samples. The plan does not double the generator calls.

## 9. Errata (PPL-3 Phase 1, 2026-12-28)

Corrections the user requested in the PPL-3 approval. The original statements stay above, struck through, with the corrections next to them. The preregistered results and verdicts are unchanged.

**E1. Generator calls.** Counted with forward hooks on every transformer module, for every arm and prefix length (`study3/ppl3/p3_cost.py` → `results/s3/ppl3/cost.json`; latency is the median of 3 interleaved repetitions per 256-sample batch on the shared GPU):

| condition | generator calls (tokens) | GFLOPs / sample | latency s / 256 |
|---|---|---|---|
| G-FLAT std | 8 (4 S + 4 R; 660) | 141.4 | 2.16 |
| G-HIER std | 8 (660) | 141.4 | 2.20 |
| G-LAT / every plan arm, std | 8 (4 plan + 4 realization; 680) | 146.8 | 2.17 |
| DP | 4 dp.tf (340) + 4 gen.tf (680) | 105.0 | 1.62 |
| PRIOR plan of m slots, m = 0 / 1 / 2 / 4 / 8 / 20 | 4 / 5 / 6 / 6 / 7 / 8 (680) | 73.4 / 91.8 / 110.1 / 110.1 / 128.5 / 146.8 | 1.11 / 1.37 / 1.63 / 1.63 / 1.89 / 2.15 |
| G-FLAT with n = 4 … 8 calls | n (660) | 70.7 / 88.4 / 106.0 / 123.7 / 141.4 | 1.08 / 1.34 / 1.60 / 1.87 / 2.14 |

At matched generator calls, the plan arms cost 3.8% more FLOPs. The earlier sentence "against G-FLAT's 4 realization passes … the plan doubles the generator calls" was wrong.

**E2. Ordering.** Paired bootstrap estimates with 95% CIs, s40 / s41 (`results/s3/ppl2/p2_analysis.json`, `ordering`):

| | CB s40 | CB s41 | CAB s40 | CAB s41 | C0 s40 | C0 s41 |
|---|---|---|---|---|---|---|
| ORACLE first − random, m = 1 | +0.064 [+0.031, +0.098] | +0.015 [−0.017, +0.047] | +0.057 [+0.022, +0.090] | +0.032 [+0.001, +0.062] | +0.006 [−0.026, +0.037] | −0.028 [−0.058, +0.003] |
| PRIOR slot − random, m = 1 | +0.024 [−0.011, +0.060] | +0.024 [−0.009, +0.058] | +0.003 [−0.030, +0.036] | +0.023 [−0.009, +0.057] | −0.020 [−0.048, +0.009] | −0.020 [−0.051, +0.012] |
| PRIOR slot − random, m = 2 | −0.003 [−0.038, +0.033] | +0.048 [+0.014, +0.082] | +0.031 [−0.005, +0.067] | +0.052 [+0.016, +0.087] | −0.020 | +0.019 |
| realization CE gain, first 1 / random 1 / all 20 (nats) | 0.62 / 0.47 / 0.93 | 0.53 / 0.30 / 0.99 | 0.58 / 0.46 / 0.87 | 0.45 / 0.24 / 0.92 | 0.48 / 0.47 / 1.84 | 0.38 / 0.41 / 1.57 |

What these show, separated as the user asked:
- **Robustness to missing plan tokens:** a single random slot still gives 0.24–0.47 nats in the B arms. Random-m subsets were never seen in B training, so these conditions are out of distribution for B.
- **Redundancy across slots:** in the B arms, one random slot recovers 26–53% of the full-plan CE gain; in C0 it recovers 26%. In the B arms the full plan also carries less in total (0.87–0.99 vs 1.57–1.84 nats).
- **Genuinely ordered information:** first − random at m = 1 is 0.12–0.23 nats of CE in the B arms vs −0.03 to +0.01 in C0. For precision it is significant under ORACLE in 3 of 4 B arm × seed cases (not CB s41). Under PRIOR it is not significant at m = 1 at either seed, and is significant at m = 2 only at s41.
- **The context's own contribution** (0 visible plan tokens) was not measured in PPL-2. It is the PPL-3 Phase 4 NONE condition; see REPORT_PPL3.md for whether it ran.
- **"In distribution for both" was wrong:** the non-B realizers (C0, CA) were never trained on truncated plans. Their first-m conditions are out of distribution, so B − non-B prefix contrasts mix allocation with training-distribution match.

**E3. r_ctx normalization.** r_ctx = PRIOR conditioning gap / VALID conditioning gap. Each gap is the mean nearest-neighbour Hamming distance, in slots, to the other context's VALID plans minus that to the same context's. The two parts reported separately (`study3/ppl3/p3_analyze.py`, `rctx_normalization`):

| arm | s40 PRIOR gap | s40 VALID gap | s40 r_ctx | s41 PRIOR gap | s41 VALID gap | s41 r_ctx |
|---|---|---|---|---|---|---|
| G-LAT-40 | 0.053 | 3.613 | 0.015 | 0.095 | 4.069 | 0.023 |
| G-LAT | 0.036 | 3.766 | 0.010 | 0.095 | 3.453 | 0.027 |
| DP | 0.084 | 3.766 | 0.022 | 0.146 | 3.453 | 0.042 |
| C0 | 0.238 | 0.416 | 0.572 | 0.249 | 0.502 | 0.495 |
| CA | 0.236 | 0.384 | 0.616 | 0.227 | 0.321 | 0.707 |
| CB | 0.238 | 0.435 | 0.548 | 0.212 | 0.363 | 0.585 |
| CAB | 0.191 | 0.368 | 0.520 | 0.214 | 0.330 | 0.649 |

On the log scale, the numerator accounts for 0.36–0.41 (s40) and 0.24–0.32 (s41) of the categorical vs G-LAT-40 r_ctx contrast, so most of it comes from the smaller denominator. The absolute PRIOR conditioning gap is still 2.2–4.5 × larger for the categorical priors. Direct context-swap CE and KL, per row and at 0 / 1 / 8 visible tokens, are in PPL-3 (`ctxdep`; REPORT_PPL3.md).
