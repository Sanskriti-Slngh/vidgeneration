# REPORT_CGCDIAG: does CGC have a reliable learning signal? (training-free diagnostic)

**Preregistration:** `PROTOCOL_CGCDIAG.md` (commit 9dd19c5), pushed before the full run.

**Results:**
- `results/s3/cgcdiag/cgcdiag_analysis.json`
- `results/s3/cgcdiag/cgcdiag_tables.md`, generated from the JSON by `cgc_tables.py`
- `results/s3/cgcdiag/data_snapshot/`

**GPU:** 0.4085 of the 1.0 GPU-h cap (profiling 0.046 h, six full runs 0.363 h). Existing checkpoints only. No training.
confirm3 is sealed and was not read.

## 0. Answer

**No. CGC does not have a sufficiently reliable learning signal to justify full training.**

The preregistered verdict is **V-C** (§6 of the protocol). The same gate pattern holds in all four gated cases (C0 and
SGSS at seeds 40 and 41):

| gate | result | key number |
|---|---|---|
| G2: the realizer uses the plan | **pass** | a random plan costs +2.4 to +2.5 nats per token at f = 0; a masked plan +1.6 to +1.9 |
| G1: the consequence score of the observed future beats code, posterior and confidence baselines at predicting plan quality | **fail** | ρ(s0_obs) = 0.12–0.15, below the context-only prior log-probability (ρ = 0.19–0.24, worse with CI excluding 0 in 3 of 4 cases), embedding distance and posterior probability |
| G3: exact importance weights give prior plans credit | **fail** | prior credit ≥ 0.1 in 0.0–0.4% of contexts; ESS = 1.0 (median); log R separates posterior from prior candidates by 650–740 nats |

V-C reads: "the realizer uses the plan, but the consequence score of the observed future does not predict quality better
than baselines. No reliable signal." G3 also failed. So even if the score were informative, the exact estimator would
reduce to posterior imitation. The only weighting that does credit prior plans (mean CE, as in the original proposal)
gives them all the credit regardless of their consequences (§3.3).

## 1. What was run

Six existing models:
- C0 (categorical plan, soft target);
- SGSS (VQ plan, sampled code, soft target);
- LAT40SG (VQ argmin, hard target; reported, not gated);
- each at seeds 40 and 41.

All on the 256 dev2 COV contexts. Every part was run as preregistered:
- **G (gate):** 16 fresh prior plans per context, 3 controlled realizations each, so 12,288 scored videos per model.
- **U (plan use).**
- **W (candidate weights).**
- **E (equivalence):** 13 plan variants × 2 realization keys, plus 20 single-slot substitutions on 64 contexts.

**Primary outcome** of a plan: the share of its 3 realizations that are precise (within 4.36 px of a valid simulator
future). The split-half noise ceiling of this outcome is ρ = 0.82–0.85, so plan quality is measurable and the low
correlations below are not caused by a noisy outcome.

## 2. The concerns raised, answered with measurements

### 2.1 "Separate exact-code mismatch, embedding distance, posterior probability and downstream utility" (loss audit, protocol §7 L)

"Good" plans are those whose 3 realizations are all precise (44–56% of prior plans); "bad" plans have none precise.

| measure | C0 (s40 / s41) | SGSS (s40 / s41) | LAT40SG (s40 / s41) |
|---|---|---|---|
| exact-code mismatch of good plans with the posterior plan (Hamming) | 0.995 / 0.995 | 0.993 / 0.993 | 0.941 / 0.941 |
| good − bad Hamming | −0.002 / −0.002 | −0.003 / −0.001 | −0.020 / −0.018 |
| good − bad embedding distance | −0.075 / −0.079 | −0.095 / −0.073 | −0.063 / −0.095 |
| good − bad posterior log-probability (nats) | +9.6 / +10.1 | +12.0 / +8.4 | +13.0 / +16.6 |
| **share of good plans the actual prior loss pushes down** | **0.84 / 0.88** | **0.84 / 0.85** | **0.78 / 0.73** |
| share of bad plans pushed down | 0.92 / 0.96 | 0.94 / 0.93 | 0.90 / 0.85 |

All good − bad differences have 95% CIs excluding 0 (`cgcdiag_tables.md`).

**Correction to the earlier proposal.** The objective does **not** penalize useful plans "as heavily as" unsuccessful
ones:
- The actual loss (soft or hard CE) treats good plans measurably better than bad ones.
- It gives them higher posterior probability and pushes fewer of them down.
- Exact-code agreement is nearly blind to the difference (Hamming separates good from bad by 0.1–2% of slots).
- Embedding distance and posterior probability are not blind.

**What remains true.** The loss still pushes down **73–88% of the plans that work**. It does so only slightly less often
than for plans that fail.

### 2.2 The estimator's mathematical correctness (`proposal/CGC_ESTIMATOR.md`)

These were measured, not assumed:
- **Proposal distribution.** The exact extended-space weights use the sampler's true path log-probability log Q(z | c, σ).
  The script asserted bit-exact agreement of its sampler with the evaluation sampler on every model. The weights also use
  the posterior q, under the mixture proposal.
- **Scale.**
  - −log R (summed over 340 tokens) has a median of 1,250–1,265 nats.
  - −log Q (20 slots) has a median of 101–108 nats.
  - The log R gap between posterior and prior candidates is 650–740 nats (median; 10th percentile 210–270).
  - The log Q gap is 1–2 nats.
  - So the exact weight is decided entirely by log R, and the posterior candidates win: ESS = 1.0.
- **The mean-CE surrogate** (log R / 340, the proposal's original form) shrinks the log R gap to about 2 nats.
  - The proposal-density term then dominates: posterior candidates have log q about 100 nats higher, so the mixture
    density divides them down.
  - The result: prior candidates receive essentially all the weight (credit 0.998–1.000).
  - This is not consequence-grounded credit. It is an artefact of the denominator.
- **No weighting tested is both non-degenerate and driven by consequences:** exact, s0-sum, mean-CE and §5.2 forms
  (`cgcdiag_tables.md`, W).

### 2.3 Does the consequence score predict generation quality? (G1)

Mean within-context Spearman with the precision rate (higher = better predictor):

| predictor | C0 s40 / s41 | SGSS s40 / s41 | LAT40SG s40 / s41 |
|---|---|---|---|
| **s0_obs**: realizer log-lik of the single observed future (matches training) | 0.153 / 0.151 | 0.153 / 0.117 | 0.161 / 0.214 |
| lr_path_obs: the same, 4-pass teacher-forced | 0.153 / 0.152 | 0.157 / 0.120 | 0.164 / 0.214 |
| lp0: context-only prior log-prob (best comparator in every case) | 0.192 / 0.241 | 0.232 / 0.210 | 0.249 / 0.287 |
| lq_post: posterior probability | 0.186 / 0.188 | 0.184 / 0.146 | 0.182 / 0.249 |
| emb_exp: expected embedding distance to the posterior plan | 0.183 / 0.185 | 0.182 / 0.155 | 0.176 / 0.253 |
| ent: realizer confidence | 0.154 / 0.167 | 0.181 / 0.154 | 0.179 / 0.206 |
| ham: exact-code mismatch | 0.073 / 0.054 | 0.075 / 0.029 | 0.139 / 0.138 |
| s0_best: best of the 16 valid futures (separate diagnostic) | 0.328 / 0.341 | 0.346 / 0.348 | 0.413 / 0.426 |

**How s0_obs compares (pooled over seeds, Δ = ρ(s0_obs) − ρ(X), 95% CI):**
- It beats exact-code mismatch: C0 +0.086 [+0.041, +0.131]; SGSS +0.094 [+0.053, +0.135].
- It loses to the context-only prior: C0 −0.065 [−0.103, −0.025]; SGSS −0.085 [−0.122, −0.046].
- It loses to embedding distance and to posterior probability, with CIs excluding 0.

**Why.** s0_obs is an excellent predictor of something else: closeness to the observed future (ρ = 0.74–0.76). Plan
quality means producing any valid future. A plan that realizes a different valid future is penalized by the
single-future score as heavily as a plan that fails.

The single-future consequence score is also largely redundant with the posterior: the within-context Spearman of s0_obs
with log q(z | x_obs) is 0.72–0.80. So under one observed future, CGC's signal is about the posterior's signal again.

**Best of 16 valid futures (exploratory, not gated).**
- Δ against the best comparator: +0.10 to +0.16, with all 6 CIs above 0.
- So consequence information does exist, but only when a plan is scored against the set of valid futures.
- That set is available in a simulator, never in real training data.

### 2.4 Does the realizer use the plan, and can the score win by copying? (U)

Per-token CE of hidden tokens, variant minus correct plan, at visible fractions f = 0 and f = 0.75:

| plan | C0 | SGSS | LAT40SG |
|---|---|---|---|
| shuffled (another context's plan), f = 0 → 0.75 | +3.4 → +3.0–3.1 | +3.5–3.7 → +3.2 | +4.2–4.3 → +3.8–4.1 |
| random codes | +2.4–2.5 → +2.1–2.2 | +2.4–2.5 → +2.1–2.2 | +3.2 → +2.8–3.0 |
| masked (no plan) | +1.6–1.9 → +1.5–1.7 | +1.8 → +1.5–1.6 | +2.1–2.3 → +2.0 |

- All CIs exclude 0.
- The plan matters strongly and keeps 85–96% of its effect even when 75% of the true future is visible. So visible
  tokens do not replace the plan.
- The gate's score s0 hides all 340 tokens, so it cannot succeed by reconstructing visible portions.
- The teacher-forced path score lr_path_obs, where earlier passes are visible, ranks plans the same as s0
  (ρ 0.12–0.21 vs 0.12–0.21).

### 2.5 Representation equivalence (E)

The two realization keys are shared by all variants. The noise floor (same plan, different realization key) is
2.33–2.58 px of trajectory RMSE.

| variant | Hamming to REF | embedding distance | trajectory change vs REF (same key) | precise |
|---|---|---|---|---|
| REF (posterior plan) | 0 | 0 | 0 | 0.75–0.80 |
| POST1–3: independent posterior draws (C0, SGSS) | 0.94–0.98 | 0.15–0.21 | 2.37–2.57 (= noise floor) | 0.74–0.78 |
| NEAR20: all 20 slots → nearest other code | 1.00 | 0.01–0.10 | 0.99–2.53 (**below** noise) | 0.74–0.80 |
| RAND5: 5 slots random | 0.25 | 0.23–0.24 | 3.1–3.7 | 0.69–0.76 |
| RAND20: all slots random | 1.00 | 0.91–0.98 | 9.9–10.8 | 0.13–0.26 |
| SHUF (another context's plan) | 0.98–1.00 | 0.68–0.95 | 12.6–13.4 | 0.07–0.17 |
| MASK (no plan) | n/a | n/a | 8.2–9.0 | 0.47–0.59 |

The legality and identity results follow the same ordering (`cgcdiag_tables.md`, E).

**Why different codes preserve meaning:**
- **Embedding similarity (the main mechanism).**
  - Replacing every slot with its nearest codebook neighbour changes the video less than re-drawing the realization
    noise does.
  - Independent posterior plans differ in 94–98% of codes but are close in embedding (0.15–0.21, against 0.91–0.98 for
    random codes). They produce videos as different from each other as two realizations of the same plan.
  - Both codebooks contain near-duplicate codes: the nearest-neighbour cosine distance is 0.01 for C0.
  - Code identity is therefore the wrong unit; the realizer reads embeddings.
- **Not ignored slots.**
  - A single random substitution changes the trajectory by 1.1–2.0 px, similar for all 20 slots.
  - The 3 most influential slots carry 27% of the summed effect, against 15% if all were equal.
  - No slot is inert. 82–91% of single substitutions stay at or below the noise floor because each slot's effect is
    small, not because some slots are unused.
- **A distributed, partly redundant code.** The single-slot effects sum to 27–31 px, but replacing all 20 slots changes
  the trajectory by only about 10 px. The effects overlap rather than add.

### 2.6 Framing

These items are kept as stated in the errata of `proposal/CONSEQUENCE_GROUNDED_CONCEPTS.md`:
- The training principle is not novel: marginal-likelihood credit for latents, as in RWS, TRICE/STaR, GFlowNet-EM and
  value equivalence.
- Adaptive hierarchies and revision are future hypotheses only.

What this diagnostic contributes beyond prior work is empirical, specific to two-level visual plan/realizer models, and
measured against known laws:
1. In such models, exact importance weights over plans are computable. They degenerate by hundreds of nats, because the
   video likelihood dwarfs the plan likelihood. The standard tempering surrogate then credits candidates by proposal
   density, not by consequence.
2. With a single observed future, the consequence score mostly re-expresses the posterior (ρ 0.72–0.80). It predicts
   plan quality worse than the context-only prior's own log-probability. Scoring against the set of valid futures
   recovers a strong signal.
3. Plan equivalence in these models is embedding-level. Near-duplicate codes and posterior re-draws are functionally
   interchangeable, while the actual losses still push down most useful plans.

## 3. Deviations and incidents (none changes a threshold or a measurement)

1. **CPU-stage crash, not a method change.**
   - With `CUDA_VISIBLE_DEVICES=-1`, this torch 2.9.1 build crashed with access violations at random points: in `cdist`
     inside the frozen `metrics.track_legal`, in numpy inside `illegal_videos`, and once in `torch.load`.
   - Diagnosis:
     - the same code ran cleanly with the GPU visible but never initialized;
     - single-threaded runs varied;
     - a contiguity workaround did not help and was removed.
   - The analysis ran with the GPU visible. It asserts that CUDA was never initialized (`gpu_used_by_cpu_stage: false`
     in the JSON).
   - Metric code, thresholds and thread count (2) are unchanged.
2. **Profile peek.** As disclosed in the protocol before the full run, the debugging run of the analysis printed gate
   flags on 8 contexts. Nothing was changed after it.
3. **Exploratory addition.** The paired CI of s0_best against the best comparator
   (`exploratory_s0best_vs_best_comparator.json`) was computed after the results. It is labelled exploratory and is
   not part of the verdict.
4. **Definition difference.** "Good" here means all 3 realizations are precise (44–56% of prior plans). The earlier
   exploratory `equiv_analysis` used a stricter, nearest-future definition (7–20%). The two are not comparable.
5. **Approximations, as preregistered:**
   - `push` uses draw-time probabilities, not the training-time visible-slot conditioning;
   - LAT40SG's "posterior probability" is the κ-softmax of `SV.posterior_q`.

## 4. Plain-English summary

We wanted to know whether a new training rule (CGC) would teach the planner better. CGC would reward a plan by how well
it explains the future that actually happened, instead of rewarding it for copying the encoder's code. We tested the
rule on models we already had, without training anything.

**What we found:**
1. **The video generator really does follow the plans.** Give it a wrong or random plan and its output gets much worse.
2. **Many very different-looking plans mean the same thing.** Plans that share almost no code symbols make
   indistinguishable videos, because their codes sit close together in the model's internal space. Today's training
   still marks most of these working plans as wrong.
3. **But CGC's reward doesn't fix this.** Scoring a plan by how well it explains the one future that happened mostly
   tells you whether the plan matches that particular future. It does not tell you whether the plan is a good plan.
   Other valid futures were possible, and a plan that produces one of them scores as badly as a broken plan. The reward
   ends up mostly repeating what the encoder already says. It predicts which plans work less well than the planner's
   own confidence does.
4. **The maths also breaks in practice.** The exact version of CGC gives all the credit to the encoder's plans, so it
   collapses back into today's training. The simplified version gives all the credit to the planner's own guesses,
   whether they work or not.
5. **Scoring a plan against many possible futures would work well.** That needs many futures for the same starting
   point, which only a simulator can provide, not real video.

**Conclusion:** CGC is not worth training. The useful lesson is that plan equivalence lives in the codes' internal
geometry, not in code identity.

## 5. Recommendation

- **Do not run full CGC training.** Its training signal, under the data any real video model would have (one future per
  context), is weaker than the baselines. Its exact estimator degenerates, and its surrogate credits plans for the wrong
  reason.
- **A possible later option, not run and not requested here.** If the plan objective is revisited, the measured
  mechanism points to an **embedding-level target**: credit codes by codebook similarity, not identity. The data
  suggest this would stop penalizing equivalent plans without any realizer-likelihood weighting. Testing it would be a
  change to the training recipe and needs your approval. Given your earlier instruction against incremental VQ-recipe
  modifications, I am not proposing to run it now.
- **For the paper:** the diagnostic itself is reportable as a negative and mechanistic result (§2.6). The
  branching-intent environment (`branchintent/DESIGN.md`) is developed and validated on CPU (13 of 14 checks; the
  goal-readout ceiling is documented). It is ready for a generalization test of whichever architecture you settle on.

**Stopping here for review.**
