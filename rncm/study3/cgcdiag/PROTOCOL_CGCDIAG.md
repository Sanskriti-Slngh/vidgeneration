# PROTOCOL_CGCDIAG: training-free diagnostic of the CGC learning signal (preregistration)

Approved 2026-12-29: "I approve the training-free CGC diagnostic ... Use existing checkpoints only, with a maximum of 1
GPU-hour for these diagnostics, including profiling ... No new training. Keep confirm3 sealed. Preregister the diagnostic
after addressing the issues, then run it, commit and push the results, and stop for review."

Background and the corrected estimator: `proposal/CGC_ESTIMATOR.md` (audit of proposal §5.2) and the errata in
`proposal/CONSEQUENCE_GROUNDED_CONCEPTS.md`. This file fixes the question, the measurements, the statistics and the
gate before any full output exists. The code is `cgc_diag.py` (GPU stage) and `cgc_analyze.py` (CPU stage). Both are
committed with this file before the full run.

Profile runs were used only to debug the code:
- C0_s40 on 32 contexts, then 8 contexts each of C0_s40/41, SGSS_s40 and LAT40SG_s40 (0.046 GPU-h).
- The debugging run of `cgc_analyze.py --profile` printed gate flags on 8 contexts. Those are not results and are not
  used.
- Every threshold below was written before that run, and none changed after it.

## 1. Question

Does CGC have a sufficiently reliable learning signal to justify full training? Concretely, using existing checkpoints
and no training:

- **(G)** Does the consequence score of a prior-sampled plan predict the generation quality of that plan better than
  code-agreement, posterior and confidence baselines?
- **(U)** Does the realizer use the plan at all?
- **(W)** Under the exact extended-space importance weights, do prior-generated candidates ever receive credit?

The diagnostic also measures, without gating:

- **(L)** how the actual prior training losses treat useful vs unsuccessful plans;
- **(E)** why different codes can produce equivalent futures.

## 2. Models, data and budget

- **Arms (existing checkpoints, `p4eval.load`):**
  - C0 (categorical, soft target);
  - SGSS (VQ, sampled code, soft target);
  - LAT40SG (VQ, argmin, hard target).
  - Each at seeds 40 and 41: 6 models.
- **Where LAT40SG is reported:**
  - It has no proper posterior proposal (CGC_ESTIMATOR.md §6), so it is excluded from W and from the gate.
  - It is reported in G, L, U and E.
- **Data:**
  - dev2 COV contexts 0..255 (`C.dev2()`; `ev.refs` is the precision reference set).
  - The observed future x_obs is the dev2 future of each context.
  - The 16 F2 valid futures per context come from `runs/s3/f2/futures/futures_codes.pt`, indices 16·i + k.
- **Sealed sets:** confirm3, confirm2 and the Study 1 pool stay sealed and are never read.
- **GPU budget:**
  - New ledger `results/s3/cgcdiag/gpu_ledger.json`, cap 1.0 GPU-h, which includes profiling (0.046 h at registration).
  - If the ledger reaches 0.9 h, no further model is started and the partial result is reported as partial.
  - The PPL-2, PPL-3 and PPL-4 ledgers are closed and never written.
- **No training of any kind:**
  - no hyperparameter search;
  - no change to any earlier preregistered verdict.

## 3. Measurements (GPU stage, `cgc_diag.py`; keys fixed in the module constants)

### 3.1 Part G: gate plans

For each context, 16 fresh prior plans z are drawn.

**Sampler:**
- the evaluation sampler (`p2sample.draw_plan`, random keyed slot order, passes 1/3/5/11, T = 1), key 71_001;
- the script asserts that its log-probability-recording copy reproduces `draw_plan` exactly.

**Realizations:**
- each plan is realized R_G = 3 times, with keys 71_010 + r (realizer `p2sample.realize`), then decoded and detected.

**Per plan, the script records:**
- `s0`: the all-hidden realizer log-likelihood Σ_t log r_t(x_t | z, c), all 340 tokens hidden (one forward).
  - It is computed for x_obs (`s0_obs`) and for each of the 16 valid futures.
  - It cannot copy visible tokens because none are visible.
- `lr_path_obs`: log R(x_obs | z, c, ρ), teacher-forced in the realizer's 4-pass structure (26/74/110/130), ρ keyed
  71_402. Here earlier passes' tokens are visible.
- `ent`: mean token entropy of the all-hidden realizer (confidence baseline).
- `lq_path`: log Q(z | c, σ), the sampler's own path log-probability.
- `lp0`: log p₀(z | c) = Σ_j log π_j(z_j | c, no slot visible). This is the factorized score used in proposal §5.2.
- `lq_post`: log q(z | x_obs, c), the posterior's probability of the plan (VQ arms: the κ-softmax q of `SV.posterior_q`).
- Code distances to the observed future's posterior plan z_ref (C0 and SGSS: posterior draw with key 71_100; LAT40SG:
  argmin):
  - `ham`: exact-code mismatch fraction;
  - `ham_exp`: E_q mismatch, mean_j (1 − q_j(z_j));
  - `emb`: cosine distance in the plan codebook, mean over slots;
  - `emb_exp`: its expectation under q.
- `push`: Σ_j (T_j(z_j) − p_j(z_j)), the net push the arm's actual prior loss gives the sampled codes.
  - T is the arm's target: soft q for C0 and SGSS, one-hot argmin for LAT40SG.
  - p_j is the draw-time probability.
  - The CE gradient on the logit of z_j is p_j(z_j) − T_j(z_j), so push > 0 means training raises the plan's
    probability.
  - Approximation (stated): training conditions on visible target slots, not on the plan's own earlier draws.

### 3.2 Part U: plan use

For each context, the script measures the per-token CE of x_obs's hidden tokens under four plans:
- correct: z_ref;
- shuffled: z_ref of context i − 1;
- random: uniform keyed codes, key 71_502;
- masked: all 20 slots hidden, the trained mask state.

This is done at visible fractions f ∈ {0, 0.25, 0.5, 0.75}, with keyed visible sets (key 71_301, a = 100f).

### 3.3 Part W: candidate weights (C0 and SGSS)

There are 4 candidates per context:
- 2 posterior candidates z ~ q(· | x_obs, c), keys 71_101 and 71_102;
- the first 2 part-G prior plans.

**Per candidate, the script records:**
- log Q(z | c, σ):
  - teacher-forced in the sampler's pass structure;
  - for posterior candidates, σ is drawn independently with key 71_401 + k;
  - for prior candidates, it is the draw's own path.
- log q(z | x_obs, c);
- log p₀(z | c);
- log R(x_obs | z, c, ρ) (4-pass path, ρ shared);
- s0.

### 3.4 Part E: equivalence

**Variants of z_ref, each realized under the 2 fixed realization keys 71_201 and 71_202 (shared by all variants):**
- REF;
- POST1–3: independent posterior draws (C0 and SGSS only);
- NEAR5/10/20: m keyed slots replaced by the nearest other code (cosine);
- RAND5/10/20: the same slots replaced by uniform random codes;
- SHUF: z_ref of context i − 1;
- MASK: all slots hidden.

On contexts 0..63 there are also 20 single-slot random substitutions (SLOT0–19).

**The script saves:** detections, generated frames (uint8), the pixel L1 to REF under the same key, the codes, and the
plan codebook.

## 4. Outcomes and scoring (CPU stage, `cgc_analyze.py`; existing metric code, frozen thresholds)

Per realization, with detections prefixed by the true frame-4 positions (`evalmetrics.with_frame4`):

- **precise:** the tracked trajectory (`M.track_legal`) has RMSE ≤ EPS_COV 4.361 px to some reference in `ev.refs`.
  This is the per-sample rule of `evalmetrics.score(cov=True)`.
- **legal:** not flagged by `M.illegal_videos` (TOL_ILL 4.361, unordered, w = 2).
- **traj_obs:** order-invariant RMSE between the detected trajectory and x_obs's true positions, frames 5–14.
- **identity (part E only):** `M.identity_failures_fit` on the generated frames (ID_SWAP −0.0618, ID_LOST 0.5378);
  failure is counted where determinable.

The **primary outcome** of a gate plan is y = the fraction of its 3 realizations that are precise.

The analysis uses contexts with at least one free frame, the same as for precision in `score()`. A context enters G only
if y varies across its 16 plans. The number of contexts used is reported.

## 5. Statistics

**Within-context Spearman.** For each context: ρ_c(X) = Spearman(X, y) over its 16 plans, with average ranks. Every
predictor is oriented a priori so that higher means "predicted better":

| Predictor | Orientation |
|---|---|
| s0_obs, lr_path_obs, lq_path, lp0, lq_post, push | as recorded |
| ham, ham_exp, emb, emb_exp, ent | negated |

The arm-seed statistic is the mean of ρ_c over contexts.

**Paired comparison.**
- Δ(X) = mean_c [ρ_c(s0_obs) − ρ_c(X)].
- 95% percentile CI from 10,000 bootstrap resamples of contexts, seed 0.
- Reported per arm and seed, and pooled over seeds (contexts resampled jointly; the two seeds paired by context).

**Noise ceiling.**
- Within-context Spearman between realization 0's outcome and the mean of realizations 1–2, with the Spearman–Brown
  correction.
- Reported, not gated.

**Best-of-16 diagnostic (reported, not gated).**
- `s0_best` = max over the 16 valid futures of s0.
- `s0_meanexp` = log mean exp of s0 over the 16 valid futures.
- These ask whether the plan explains *some* valid future, against the training-matched single observed future.

**Secondary outcomes (reported).** The same Spearman analysis with legality and with −traj_obs as outcomes.

## 6. The gate (C0 and SGSS; each of seeds 40 and 41 separately)

**G1 (consequence information).**
- Comparators: ham, ham_exp, emb, emb_exp, lq_post, lq_path, lp0, ent, push.
- For every comparator X, the 95% CI lower bound of Δ(X) is > 0.
- The point estimate of Δ against the best comparator (the one with the largest mean ρ) is ≥ 0.05.

**G2 (plan use).**
- At f = 0, for each of shuffled, random and masked: the 95% CI lower bound of mean_c [CE(variant) − CE(correct)] is
  > 0 (per-token CE of the hidden tokens).

**G3 (non-degenerate exact weights).**
- Exact extended-space weights over the 4 W candidates (CGC_ESTIMATOR.md §2, α = ½):
  log w_k = log Q(z_k | c, σ_k) + log R(x_obs | z_k, c, ρ) − log[α q(z_k | x_obs, c) + (1 − α) Q(z_k | c, σ_k)].
- The weights are self-normalized per context.
- Prior credit = the total normalized weight on the 2 prior candidates.
- G3 holds if prior credit ≥ 0.1 in ≥ 10% of contexts.

**Verdict ("reliable learning signal") iff G1 ∧ G2 ∧ G3 hold for all four (arm, seed) cases.** The named outcomes:

| Outcome | Condition | Meaning |
|---|---|---|
| V-A | all hold | Reliable signal. Full CGC training is justified, still subject to approval. |
| V-B | G1 ∧ G2 hold, G3 fails | The plan-to-consequence information exists, but the exact estimator degenerates to posterior imitation. Any training would rest on a heuristic surrogate (tempering or mean CE), so full training is not justified as CGC. |
| V-C | G2 holds, G1 fails | The realizer uses the plan, but the consequence score of the observed future does not predict quality better than baselines. No reliable signal. |
| V-D | G2 fails | The realizer ignores the plan, so no consequence signal can reach it. |
| (mixed) | gates differ across arms or seeds | Not reliable. Reported as such with the per-case pattern. |

## 7. Reported without gating

**W, surrogate weights.** ESS = 1 / Σ w̃² and prior credit for:
- the exact weights;
- s0-based weights (s0 in place of log R);
- mean-CE weights (log R / 340: the power-likelihood surrogate);
- proposal §5.2's original form (p₀ and mean CE).

Also reported:
- the distribution of log R differences between posterior and prior candidates, against the log Q and log q terms;
- the reason, with numbers: the scale of log R (summed over 340 tokens) against log Q (20 slots).

**U, plan use at each f.** CE(variant) − CE(correct) at every visible fraction. This shows how much of the plan's
effect remains once true-future tokens are visible, which is the copying concern. s0 (f = 0) is the gate's consequence
score, so G1 cannot be met by reconstructing visible tokens.

**L (loss audit, answering "does the loss penalize useful plans as heavily as unsuccessful ones").** Per arm and seed:
- mean push, mean ham and ham_exp, mean emb, and mean lq_post for good plans (y = 1) vs bad plans (y = 0), paired within
  contexts that have both, with bootstrap CIs;
- the fraction of good plans with push < 0;
- Spearman correlations between ham, emb, lq_post, push and s0_obs, separating exact-code mismatch, embedding
  distance, posterior probability and downstream utility.

**E (equivalence).** Per variant:
- traj_obs, the trajectory RMSE to REF's realization under the same key, legality, precision, identity failure, pixel
  L1 to REF, and code distance (ham, emb) to z_ref;
- noise floor = REF key 0 vs REF key 1.

The three explanations are read as follows:
- **embedding similarity:** NEAR changes the output less than RAND at equal m;
- **distributed representation:** POST draws differ in most slots yet stay near the noise floor;
- **ignored slots:** in the single-slot ablation, the fraction of slots whose effect stays at the noise floor, and the
  concentration of effect across slots.

## 8. Outputs

| What | Where |
|---|---|
| GPU-stage tensors (git-ignored, large) | `runs/s3/cgcdiag/full/<arm>/{gate,usage,weights,equiv}.pt` |
| Analysis results | `results/s3/cgcdiag/cgcdiag_analysis.json` and `cgcdiag_tables.md` |
| Small per-context arrays | `results/s3/cgcdiag/data_snapshot/` |
| Ledger | `results/s3/cgcdiag/gpu_ledger.json` |
| Report | `study3/cgcdiag/REPORT_CGCDIAG.md` |

All of these are committed and pushed. Then the work stops for review.
