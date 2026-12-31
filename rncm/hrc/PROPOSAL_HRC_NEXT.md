# HRC: audit of §12, and proposal for Direction A (generation objective) and Direction B (learned upward revision)

Written 2026-12-31, after commit 5769a9f. **Status: analysis and proposal only.** No GPU job, training run, large
inference run or dataset generation was started for this document. Every number in §1–§3 comes from CPU analyses of
saved evaluation files and existing checkpoints (`hrc_audit12.py`, `hrc_audit_lik.py`, `hrc_traj_probe.py`,
`hrc_loss_scale_cpu.py`). Results files are in `results/hrc/audit12/`.

The analyses are post hoc and exploratory. They change no preregistered verdict:
- The §4 / §11 failures stand.
- The §12.7 / §12.9 verdicts (A narrowed, B objective hurts, C mixed, D yes, both dimensions not established) stand
  as computed.
- `results/hrc/exp12_analysis.json` is unmodified.
- confirm2, confirm3 and the Study 1 pool remain sealed.

Every GPU experiment in §4–§8 needs approval before launch.

<!-- RESULTS_SECTIONS -->

## 4. Direction A: HRC with G-FLAT's reconstruction weighting (HRC-P)

### 4.1 What changes and what is fixed

| component | E2 (HRC v2 recipe) | HRC-P (proposed) |
|---|---|---|
| architecture | M (684 tokens, D = 320, 8 layers) + E (2 layers, d = 160), 8 + 16 slots × 256 codes | unchanged |
| roles and shares (SHARES_V2) | R .25, R1 .10, R2 .05, R0 .05, A/B/P .15 each, RH .10 | unchanged |
| role weights | R 1, R1 .25, R2 .10, R0 .10, A/B/P 1, RH .25 | unchanged |
| direct video rows per step | 17 (R 8, R1 3, R2 2, R0 1, RH 3) | unchanged |
| steps, schedule | 14,118 steps, warm-up 282 (2%), cosine, lr / optimizer / clip as E2 | unchanged |
| mask of R / R1 / R2 / R0 rows | k ~ U{1..340} (ARDM) | **k = ⌈340 cos(πu/2)⌉, u ~ U(0,1) (G-FLAT's `flat_masks`)** |
| per-role reconstruction estimator | mean over the role's rows of 340 · mean_hidden CE | **340 · (Σ_rows Σ_hidden CE) / (Σ_rows k), pooled within the role** |
| RH rows | v fully hidden (k = 340) | unchanged (pooling within RH equals the per-row mean) |
| 10% visible-code corruption | R-type rows | unchanged |
| concept objectives A (KL z¹), B (KL z²), P (within-level prior) | free bits λ = 0.5, split gradients | unchanged |
| gradient isolation (detached inputs in B / P / V; E's rate gradient only through q) | as `hrc_loss` | unchanged |
| relaxed Gumbel warm-up (1,500 steps, τ 1.0 → 0.3), RH anti-collapse | on | unchanged |
| revision (role V) | share 0 | share 0 (no revision in this experiment) |
| evaluation | §12 protocol (fwd2 2,048 contexts, cond, fixc, post, lik, curve2) | unchanged |

Only two things change, both inside the realizer term of the four R-type roles: the mask distribution and the
pooling of cross-entropy. Pooling is **within each role**, so the role weights, and therefore the balance between
the realizer and the concept terms, keep their meaning. Pooling across roles, as G-FLAT does over its single role,
would silently re-weight R1 / R2 / R0 by their hidden-token counts.

**E1 did not isolate anything.** Relative to G-FLAT, E1 changed four things at once:
- the mask distribution (cosine → uniform k);
- the normalization (pooled → per-row mean);
- the role weighting (one role → R / R1 / R2 / R0 / RH with weights);
- the share of fully masked rows (0 → 6 of 32 RH rows).

Its "objective hurts" verdict refers to that bundle. HRC-P changes only the first two, inside HRC, and keeps HRC's
roles and RH rows. If HRC-P closes the gap, the cause is still not uniquely the masks or uniquely the pooling. A 2 × 2
factorial (cosine masks with per-row mean; uniform masks with pooling) would separate them; §8 costs it as optional.

### 4.2 Objective

For a role r with rows I_r, hidden sets H_i (|H_i| = k_i) and per-token cross-entropies ℓ_it
= −log p_M(v_t | c, z_vis(r), v_{¬H_i}):

- E2: L_r^ARDM = (1/|I_r|) Σ_{i∈I_r} N · (1/k_i) Σ_{t∈H_i} ℓ_it, with k_i ~ U{1..N}.
- HRC-P: L_r^P = N · (Σ_{i∈I_r} Σ_{t∈H_i} ℓ_it) / (Σ_{i∈I_r} k_i), with k_i = ⌈N cos(πu_i/2)⌉.

The total loss is unchanged otherwise: (1/N) Σ_r W_r L_r + A + B + P terms, exactly as `hrc_loss.step_loss`.

**Weight over mask levels.** Write x = k/N and CE(x) for the expected per-token cross-entropy at mask level x.
- E2: E[L^ARDM] = N ∫ CE(x) dx. Every level gets weight 1.
- HRC-P, for large batches: E[L^P] → N ∫ w(x) CE(x) dx, with w(x) = x p_cos(x) / E[x], p_cos(x) = (2/π)/√(1−x²) and
  E[x] = 2/π. So w(x) = x / √(1−x²).
- Both weightings integrate to 1 over (0, 1]. In expectation the two estimators put the **same total weight** on
  reconstruction and differ only in how it is spread:
  - pooled cosine moves weight toward heavily masked states (w → ∞ as x → 1);
  - it removes weight from lightly masked ones (w → 0 as x → 0).

Heavily masked states are where an any-order sampler spends its first, plan-committing passes. This gives a concrete,
testable explanation of why G-FLAT's recipe generates better while ARDM is the better likelihood estimator.

### 4.3 Consequences for the likelihood-bound interpretation (explicit)

1. **The training objective is no longer an ELBO.**
   - E2's realizer term is an unbiased estimate of the any-order autoregressive bound, E[L^ARDM] ≥ −log p_mix(v | c, z).
   - E2's training total, L^ARDM + KL₁ + KL₂ (with λ = 0 and without the auxiliary roles), is the negative ELBO.
   - HRC-P's realizer term is a level-reweighted bound with weight w(x) ≠ 1, and is not a bound on −log p. The
     training total is therefore not a variational bound, and minimizing it does not maximize a likelihood bound.
2. **The rate–distortion reading changes.** In E2, the A/B weight of 1 against the realizer term had the ELBO's
   meaning: one nat of rate traded for one nat of distortion. In HRC-P, one nat of KL trades against w-weighted
   distortion, which counts heavily masked reconstruction more. This is a different operating point, not a
   different unit: the units are still nats per video.
3. **Evaluation-time likelihoods remain valid.**
   - `hrc_lik` measures L^ARDM with uniform k for any trained model. The bound L^ARDM + KL₁ + KL₂ ≥ −log p_mix(v | c)
     holds for the HRC-P model whatever objective produced it.
   - The gains (rec_none − rec_full, true − shuffled) remain model-based information measures.
   - Bounds become comparable across E2 and HRC-P only as bounds. HRC-P is expected to have a looser uniform-k bound
     because it trains lightly masked levels less. That is not evidence of worse generation.
4. **Reported as such.** The protocol text will state that HRC-P's "bound" is an evaluation quantity only. It will
   not call HRC-P a variational model with an ELBO training objective.

### 4.4 Loss-scale control (so that the concept signal is not overwhelmed)

- **By construction**, the expected total reconstruction weight is the same (∫w = 1). The realizer's value changes
  only through CE(x). Its measured value, from the CPU check `results/hrc/audit12/loss_scale_HRCe2_s40.json` on the E2
  checkpoint and at initialization, is reported in §1.6.
- **Preregistered monitoring, with no mid-run adjustment.** At steps 1,500 / 3,750 / 7,059 / 14,118, `hrc_diag`'s
  gradient-flow block (already instrumented) reports four norms:
  - realizer → E_level1;
  - realizer → E_level2;
  - rate_B → E_level2;
  - prior_P → M_z.

  Each is compared with E2 at the same step. A flag is raised if (a) the ratio realizer-to-E over rate-to-E departs
  from E2's by more than a factor of 2, or (b) the T1 collapse test fires. Flags are reported; the run is not modified.
- **Not done: rescaling the realizer by a measured constant.**
  - A constant does not change the direction of any gradient, only its share against the KL terms.
  - The ∫w = 1 argument already matches the shares in expectation.
  - A constant chosen from E2's checkpoint would be a fitted hyperparameter.
  - If (a) fires, the honest next step is a reported, separately approved rescaled arm, not a silent fix.

### 4.5 Draft decision rules (to be preregistered before launch, same margins as §12)

- *Generation*: HRC-P PRIOR vs G-FLAT final, Δ ≥ −0.03 (point estimate) in LEGAL and VREF at both seeds ("matches").
  Also reported: Δ vs E2 (paired), and Δ vs G-HIER.
- *Representation*: the §12.9 four criteria (i)–(iv), unchanged. T1 / T3 / T4 as §4.
- *Did the change help*: HRC-P − E2 ≥ +0.03 with CI > 0 in LEGAL at both seeds.
- *Concepts retained*: the true − shuffled gains of both levels CI > 0, and gain2_given_1 CI > 0, at both seeds.
  A run whose generation improves while its concepts lose information is reported as a trade-off, not a success.

### 4.6 Compute-matched comparison

E2 and HRC-P use 25.3 training PFLOPs, against 12.7 for each baseline. Two options:

| option | what | GPU (union h, 2 seeds) | answers |
|---|---|---|---|
| CM-base | G-FLAT retrained to 25.3 PF (14,917 steps; same recipe and seeds) | ≈ 1.9 train + 0.2 eval | Is HRC-P better than a G-FLAT given the same training compute? (the stronger test) |
| CM-hrc | HRC-P with a 7,094-step schedule (12.7 PF, 120 k video rows) | ≈ 1.1 train + 0.4 eval | Is HRC-P competitive at the baselines' compute (with half their video exposure)? |

**Recommendation: CM-base for G-FLAT.**
- Run concurrently with HRC-P on the GPU (the ledger counts union hours).
- G-HIER-CM adds about 1.9 h and is deferred unless budget remains.
- The existing E3 plan (7,924 steps, matched to HRCv2x) is superseded by CM-base, because HRC's compute is now E2's.

## 5. Direction B: learned upward revision of concepts during generation

### 5.1 What the existing checkpoints can and cannot show

M is already an any-order masked model over [c | z¹ | z² | v]. Mechanically, it can be asked for p(z¹ | c, z²) by
hiding z¹ and showing z². But that conditional was **never trained**:
- role V (coarse-given-fine) has share 0 in every run;
- the R2 rows show z² with z¹ hidden, but put no loss on z¹.

So the existing checkpoints cannot perform learned upward revision. B1 evidence from them (§1.7) is limited to:
- **(a) oracle opportunity**: does replacing single coarse slots improve the outcome?
- **(b) whether fine concepts carry information about coarse errors**: what M's untrained conditional does, and the
  plan-space coupling in §2;
- **(c) what a training-free achievable proxy could do**, proposed in §5.6 as B-pilot.

### 5.2 Formulation: consequences, not posterior codes

- **Plan and outcome.** A plan is z = (z¹ ∈ [256]⁸, z² ∈ [256]¹⁶). Its outcome is the distribution
  p_θ(v | c, z) of the 4-pass realization.
- **Consequence functional.** Q(c, z) = E_{v ∼ p_θ(v|c,z)} [ s(v; c) ], with
  s = ½·1[legal] + ½·1[within ε of SOME valid future of c].
  - These are the LEGAL and VREF tests: the legal-trajectory graph, and the 64 reference futures (`ev.refs`).
  - Identity and trajectory error are reported, not optimized, so that they act as held-out checks against reward
    hacking.
- **Multiple valid futures.**
  - Q never compares with one observed future or with q(z | c, v_true). Two plans with different codes that both
    yield valid futures have equal Q.
  - Revision is rewarded only when it moves a plan from invalid toward valid outcomes. It is not rewarded for moving
    toward "the" posterior.
  - The single-future posterior is used only as a cheap, dense auxiliary signal (L_V0 below), and an arm without it
    is part of the design.
- **Natural imperfect plans.** Training plans are the model's own prior draws ẑ ∼ p_θ(z | c), not corrupted
  posterior codes. That is the input distribution revision meets at inference. It also exposes the "preservation
  bias" documented for token-level self-correction (SCOPE, 2026), here: z² generated from a wrong z¹ carries traces of
  that z¹.

### 5.3 Architecture HRC-R (same M; three additions)

**Sequence.** [c (320) | z¹ (8) | z² (16) | v (340) | REV (1)] = 685 tokens, width D = 320. Attention is full and
bidirectional, as in M. Visibility is expressed by [MASK] inputs, not by attention masks, exactly as now. The [REV]
token attends to and is attended by all tokens.

**Additions.**
1. **Revision-state embedding.** e_rev ∈ ℝ^{2×D}, added to the input of each z¹ slot (B, 8, D) and each z² slot
   (B, 16, D):
   - 0 = "first fill or kept";
   - 1 = "masked for revision: the visible lower level was generated under a different value of this slot".

   This lets M distinguish an initial fill (z² absent) from an upward revision (z² present but stale).
2. **[REV] token and heads.** A learned input vector r₀ ∈ ℝ^D at position 684. Its output h_rev (B, D) feeds:
   - the value head V(h_rev) ∈ ℝ, a prediction of Q(c, z);
   - the slot-inconsistency head u = U(h_z¹) ∈ ℝ^{B×8}, read from the z¹ slot outputs: the predicted gain of revising
     each coarse slot;
   - the dependency head d = Dp(h_z²) ∈ ℝ^{B×16}, read from the z² slot outputs: which fine slots must be regenerated
     after a coarse change.
3. **No new generator.** The upward proposal p_θ(z¹_S | c, z¹_{¬S}, z², rev = 1) is M's existing z¹ head under a new
   visibility pattern. Downward regeneration p_θ(z²_D | c, z¹′, z²_{¬D}) is M's existing z² head. Revision is the
   model's own conditional, not an attached repair network (B3).

**Output shapes per pass:**
- lv (B, 340, 1024);
- l1 (B, 8, 256), l2 (B, 16, 256);
- V (B,), u (B, 8), d (B, 16).

**Parameter overhead.** e_rev 640, r₀ 320, three linear heads ≈ 1k. Negligible against 12.97 M.

### 5.4 Training objectives and gradient paths

All terms are added to HRC-P's loss on a fine-tuning phase (§5.6). Plan inputs are detached everywhere in revision
terms (as in roles B and P), so **no revision gradient reaches E**. This preserves the gradient isolation: E is never
shaped to make plans easy to revise.

- **L_V0, dense posterior-anchored correction** (the existing role V, extended to natural errors). Take a training
  video (c, v), z* ∼ q(z | c, v) and a slot set S ⊆ [8] (|S| ∼ U{1..3}).
  - Construct a stale plan: replace z*¹_S by prior draws, and regenerate z² from the corrupted z¹ (2 M passes,
    no grad).
  - Loss: −Σ_{s∈S} log p_θ(z*¹_s | c, z̃¹_{¬S}, z̃², rev_S = 1, v visible at rate 1 − t).
  - This teaches "fine concepts generated from a wrong coarse value reveal it". It is posterior-anchored, so it can
    push toward one future's codes. That is why it is an ablation arm, not the whole method.
- **L_V1, consequence-weighted upward revision** (offline data, §5.6). On natural plans ẑ, a candidate revision
  z′ = (ẑ¹ with S resampled from the upward proposal, z²_D regenerated) has advantage
  A = Q̂(c, z′) − Q̂(c, ẑ), with Q̂ from K = 2 realizations scored by the automatic scorer.
  - Loss (advantage-weighted regression; Peng et al. 2019): −Σ w(A) Σ_{s∈S} log p_θ(z′¹_s | c, ẑ¹_{¬S}, ẑ², rev_S = 1),
    with w = exp(A/β) / mean exp(A/β), clipped at 20.
  - This needs no posterior. It is multi-future-correct because Q is validity-based.
- **L_val, value and inconsistency heads.**
  - (V(c, z) − Q̂(c, z))² on natural and revised plans.
  - Σ_s BCE(u_s, 1[A_s > ε]) on single-slot candidates.
  - Σ_j BCE(d_j, 1[KL(p(z²_j | c, z¹′) ‖ p(z²_j | c, ẑ¹)) > δ]). This target is computable from M without
    realization.
  - Gradient into the trunk is scaled by γ = 0.1, with an ablation γ = 0 (fully detached heads = an "external"
    verifier, the configuration B3 warns about). Whether γ > 0 helps is itself a result.
- **Unchanged.** HRC-P's generation and concept terms, at their weights, on every step. Revision fine-tuning must
  not cost generation quality; §5.7 lists the check.

### 5.5 Inference algorithm and pass accounting

```
z1 ~ p(z1|c)                      # 2 M passes
z2 ~ p(z2|c,z1)                   # 2 M passes
for r in 1..R_max:                # R_max = 2
    (V, u, d) = heads(c, z1, z2)  # 1 M pass (all plan visible, v hidden)
    S = {s : u_s > tau_u}  (top-k, k <= 2);  if S empty: break          # learned stop
    z1'_S ~ p(z1_S | c, z1_-S, z2, rev_S=1)                            # 1 M pass
    D = {j : d_j > tau_d}  (recomputed from heads on (z1', z2))       # 0 extra (fused with the next pass)
    z2'_D ~ p(z2_D | c, z1', z2_-D, rev_D=1)                           # 1 M pass
    (V', u', d') = heads(c, z1', z2')                                  # 1 M pass (reused as next round's scores)
    if V' >= V + eps: (z1, z2) = (z1', z2')                            # accept, else keep; reject counts as a pass spent
v ~ p(v|c,z1,z2)                  # 4 M passes
```

- **Passes:** 8 without revision. Each round adds 3 (score, propose, regenerate), with the verification pass reused
  as the next round's score. R_max = 2 gives ≤ 14 passes, about 1.75× the inference FLOPs.
- **Every pass is counted**, including rejected proposals and the scoring passes. Reported per sample: M calls,
  E calls (0 here), FLOPs (18.5 GFLOPs per HRC pass) and measured latency per 256-sample batch.
- **The stop decision** is learned (u below threshold) but deterministic given the heads. RL replaces it only under
  the §5.8 condition.

### 5.6 Smallest decisive experiments for B (in order; each gates the next)

**B-opp: is there a coarse-revision opportunity that compute-matched alternatives do not already capture?**
- Inference only, on existing E2 checkpoints, about 0.3 GPU-h for both seeds.
- For 256 contexts, take the ordinary prior plan ẑ and enumerate single-slot coarse edits: for each of the 8 slots,
  the most probable code of p_fac(z¹_s | c) other than ẑ¹_s (8 candidates). Regenerate z² (2 passes) and realize
  (4 passes).
- Score each with s(v; c), then **re-realize the selected best edit with fresh realization keys (4 keys)** and score
  again. Picking the best of 8 noisy realizations inflates Q by selection alone, and the fresh re-realization removes
  that bias.
- Compare at **equal realization budgets** against:
  - (i) the best of 8 whole-plan prior resamples, also re-realized;
  - (ii) the best of 8 fine-only resamples (z² regenerated, z¹ kept);
  - (iii) the best of 8 realizations of ẑ (realization noise only).
- Size: 256 contexts × 2 seeds × (1 + 4 × 8 candidates + 4 × 4 re-realizations) ≈ 25 k videos. That is about
  5 min GPU per seed, but about 50 min of CPU scoring per seed (the scorer handles about 4 videos/s per process).
  Two CPU processes run in parallel.
- **Decision:** revision is worth learning only if coarse single-slot edits beat (ii) and (iii) after re-realization,
  in LEGAL and VREF, with paired CIs at both seeds. This uses no posterior, so it is a consequence oracle rather than a
  posterior oracle, and it respects multiple valid futures.
- **If B-opp fails, B stops here.**

**B-pilot: a training-free achievable proxy** (optional, about 0.1 GPU-h, run concurrently with B-opp). Analysis by
synthesis:
1. realize v̂ from ẑ;
2. compute z̃¹ = argmax q(z¹ | c, v̂) (1 E pass, 0.19 GFLOPs);
3. revise the slots where z̃¹ ≠ ẑ¹;
4. regenerate z² and v.

It shows whether plan–outcome inconsistency is a usable error signal without the true future. It is labelled as
partly "post-processing" because it uses a realized video, so it is a diagnostic, not the method.

**B-learn: the smallest learned-revision test.**
- Fine-tune the HRC-P final checkpoints (or E2's, if Direction A is not approved) for 2,000 steps at both seeds.
- Two arms with identical steps, batch, data stream and LR (constant 0.3 × peak, no warm-up):
  - (R) + L_V0 + L_V1 + L_val, with V1 data collected once offline from the starting checkpoint
    (4,096 contexts × 4 natural plans × 4 candidate revisions × 2 realizations, about 0.4 GPU-h, CPU scoring);
  - (C) the same fine-tune without revision terms. This control isolates the effect of extra training steps.
- Evaluation at 2,048 contexts:
  - R with revision (R_max = 2);
  - R without revision (did fine-tuning hurt generation?);
  - C with 14-pass controls: (a) 10 realization passes instead of 4; (b) best-of-2 plans selected by C's own
    plan-likelihood; (c) untargeted ReMDM-style remasking of random z¹ slots with the same pass count; (d) z²-only
    revision.
- **Decision:** R-with-revision − best compute-matched control ≥ +0.03 LEGAL with CI > 0 at both seeds, VREF not
  worse than −0.01, and COV / within-context diversity not lower by more than 5% relative.
- **Required ablations:**
  - revision with z² hidden during the upward proposal. The gain must shrink, or the "upward" claim fails.
  - random slot choice in place of u.
  - no dependency propagation (regenerate all of z², or none).

**B-RL (not proposed now).** See §5.8 for the condition under which it would be.

### 5.7 Failure modes and how each is detected

| failure | detection |
|---|---|
| preservation bias: the upward proposal re-emits the stale code | share of proposals equal to the old code; per-slot change rate; compare with the u-predicted gain |
| revision targets "the" posterior and collapses diversity | COV / within-context trajectory variance vs no-revision and vs compute-matched controls; plan entropy before / after |
| value-head exploitation (plans the scorer likes but that are degenerate) | held-out metrics not in Q: IDN, determined-frame trajectory error, sharpness; manual visual strips; s(v) on a second realization key |
| selection effects mistaken for revision | re-realization with fresh keys for every "best-of" condition; accepted-vs-rejected paired analysis |
| harmful revisions | per-sample paired outcome before / after an accepted revision (same realization keys): share harmful, magnitude |
| oscillation (z¹ flips back and forth) | code history per round; R_max cap; fraction of round-2 revisions that undo round 1 |
| fine-tuning damages generation or concepts | R without revision vs C vs the start checkpoint (LEGAL / VREF, T1 / T3 / T4, gains) |
| "upward" gain actually comes from extra passes | the compute-matched controls (a)–(d) and the z²-hidden ablation |
| cost hidden in accounting | every M / E call counted, rejected proposals included; latency measured |

### 5.8 Comparison of approaches, and when RL would be justified

| approach | needs | handles multiple valid futures | what it cannot do |
|---|---|---|---|
| learned correction conditional (L_V0, role V) | posterior codes only; no realization | no (anchored to one future's codes) | decide whether or where to revise |
| consequence-weighted conditional (L_V1, AWR) | offline realizations + scorer | yes | sequential decisions with delayed effects |
| learned verifier / value head (L_val) | same data | yes | propose replacements; only choose or accept |
| best-of-N with the verifier (no revision) | the value head | yes | improve a plan; only select (the key control) |
| RL controller (advance / revise S / refine D / stop; e.g. GRPO, reward Q − λ·passes + α·diversity) | many on-policy rollouts with realization + scoring | yes | cheap credit assignment; it is the most expensive and highest-variance option |

**RL solves one specific problem:** choosing among sequential actions whose value depends on later actions (revise
now vs refine later vs stop) under a compute cost. Greedy supervised heads choose each step myopically.

**RL is justified only if, offline on the B-learn data, the greedy-head policy leaves a measurable gap** (≥ 0.03 in Q
at equal passes) **to an oracle policy computed by enumerating short action sequences** (depth 2, about 20 candidates
per step), **and** the gap is not closed by a value-guided depth-2 search at equal compute.

Neither condition can be checked before B-learn exists. RL is therefore not proposed for the current budget.

### 5.9 Beyond 8 + 16 slots (B3, not in the current budget)

The fixed slot counts are a controlled first implementation. The same mechanism generalizes in three ways:
- **A variable number of active slots per level:** an "empty" code with a rate cost, so the model can decide that a
  level or slot is unnecessary. Q1 / Q3 would then measure per-video level use directly.
- **More than two levels**, with the upward proposal defined for any level given the levels below it.
- **A learned compute policy** that allocates revision rounds by u and V: adaptive computation in the sense of ACT
  (Graves 2016) or PonderNet (Banino et al. 2021), but over conceptual levels rather than layers.

None of these is proposed until B-learn shows that upward revision beats equal-compute alternatives at 8 + 16.

## 6. Experimental controls (separating the objective from revision)

| # | arm | training | inference passes | role |
|---|---|---|---|---|
| 1 | existing HRC (E2) | done | 8 | reference |
| 2 | HRC-P (Direction A) | 14,118 steps | 8 | objective effect: 2 − 1 |
| 3 | HRC-P + learned revision (B-learn R) | 2 + 2,000 fine-tune steps | ≤ 14 (counted) | revision effect: 3 − 4 |
| 4a | HRC-P + 2,000 control fine-tune steps (B-learn C), 10 realization passes | 2 + 2,000 | 14 | equal-compute refinement |
| 4b | C, best-of-2 plans by plan likelihood | 2 + 2,000 | 14 | equal-compute selection |
| 4c | C, untargeted remasking of random z¹ slots (ReMDM-style) | 2 + 2,000 | 14 | equal-compute generic revision |
| 4d | R, z²-only revision | as 3 | 14 | does the coarse level matter |
| 5 | G-FLAT, G-HIER final; G-FLAT-CM (25.3 PF) | existing / new | 8 (+14-pass variant of G-FLAT with 14 realization passes) | baselines |

**Reporting.** Every arm is placed on four axes: training PFLOPs, inference FLOPs, latency per 256-sample batch, and
M / E calls per sample.

**Metrics.**
- Generation: LEGAL, VREF, IDN, COV / ceiling, determined-frame trajectory error, distance to the nearest valid
  future.
- Concepts: gains true − shuffled (both levels), gain2_given_1, the T1 / T3 / T4 emergence tests.
- Revision: success rate (accepted and improved on a fresh realization key), harmful-revision rate, no-op rate,
  rounds used.

Paired bootstrap over contexts, 2,048 contexts, both seeds, same keyed randomness for every arm.

## 7. Literature and novelty

**Established techniques (not our contribution).**
- **Any-order / masked generation:**
  - ARDM (Hoogeboom et al. 2022), which HRC's L^ARDM uses;
  - MaskGIT (Chang et al. 2022), whose cosine schedule is G-FLAT's;
  - masked discrete diffusion (MDLM / MD4, 2024).
- **Token-level error correction during sampling:**
  - Token-Critic, a learned critic that chooses which tokens to remask (Lezama et al., ECCV 2022);
  - informed correctors (Zhao et al., NeurIPS 2025);
  - ReMDM, remasking samplers with inference-time scaling (Wang et al., NeurIPS 2025);
  - training on the model's own outputs to correct them: ProSeCo (Schiff et al. 2026), "Revise, Don't Freeze" /
    SCOPE (Yu et al. 2026), Liu et al. 2026;
  - and earlier, SUNDAE's unrolled denoising on its own samples (Savinov et al., ICLR 2022).
  Learning which tokens to revise, and training on self-generated errors, is therefore not new.
- **RL control of the decoding process:**
  - learned unmasking-order policies trained with GRPO, with a frozen base model (arXiv 2510.05725, Jazbec et al.
    2512.09106);
  - jointly with it (dUltra, 2512.21446).
  These control token order and position, not revision across abstraction levels.
- **Coarse-to-fine visual hierarchies:**
  - next-scale prediction (VAR; Tian et al., NeurIPS 2024), where earlier scales are fixed prefixes;
  - hierarchical token video generation (MilliVid 2026; HiTVideo);
  - nested hierarchical latent priors (Nested Diffusion Models, CVPR 2025);
  - joint multi-resolution denoising, where coarse and fine are denoised together so information can flow both ways
    implicitly (Matryoshka Diffusion, ICLR 2024);
  - tree-structured video latents in which coarse layers keep uncertain hypotheses before fine refinement (HDR,
    arXiv 2607.15278).
  In all of these the hierarchy is designed: resolution or scale.
- **Hierarchical latent-variable models** (VQ-VAE-2, NVAE, VDVAE, Ladder VAE): top-down generation with bottom-up
  inference, where the bottom-up path exists only in the posterior, not during generation.
- **Adaptive computation:** ACT (Graves 2016), PonderNet (Banino et al. 2021).

**What could be new here.**
1. **Upward revision between learned concept levels during generation.**
   - Fine concepts, generated from a coarse decision, are used to *re-infer* that coarse decision, with explicit
     downward propagation to dependent fine slots.
   - The levels are learned (no assigned semantics; §12.9 measures what they hold). They are not resolutions or
     token positions.
   - Matryoshka / HDR allow coarse–fine interaction, but through joint denoising of designed scales, without a learned
     decision about which coarse decision is wrong.
   - Token-Critic / ReMDM / ProSeCo revise tokens within one level.
2. **Consequence-based supervision that is correct under multiple valid futures.** Revision is rewarded through the
   validity of outcomes (legal, within ε of some valid future), not through agreement with one posterior or one
   ground-truth sequence.
3. **A strict equal-compute standard.** Revision must beat refinement, best-of-N, untargeted remasking and fine-only
   revision at the same counted passes.

**The novelty risk to address up front.** A reviewer can describe (1) as "ReMDM / Token-Critic applied to latent plan
tokens". The defence is empirical, not rhetorical. The claim survives only if:
- the hierarchy-specific ablations matter: z² hidden during the upward proposal; z²-only revision; no dependency
  propagation;
- revision beats untargeted plan remasking (4c) at equal compute.

## 8. Prioritized plan within the remaining 8.36 GPU-h (union hours; 16 h cap; ledger at 7.64)

| step | GPU (union h) | can overlap with | gate |
|---|---|---|---|
| 0. CPU audit (this document) | 0 | — | done |
| A. HRC-P, 2 seeds, 14,118 steps + §12 eval items (curve2 at 6 checkpoints only) | 2.2 train + 0.6 eval | B-opp, B-pilot, G-FLAT-CM | approval |
| A-CM. G-FLAT-CM (25.3 PF, 14,917 steps), 2 seeds + fwd2 eval | ≈ +0.9 extra when concurrent with A (≈ 2.1 alone) | A | approval |
| B-opp (+ B-pilot), inference on E2 checkpoints | 0.3 (≈ 0 extra when concurrent with A training) | A | approval |
| B-data (offline consequence data from the A checkpoint) | 0.4 | — | A done, B-opp positive |
| B-learn, R and C fine-tunes, 2 seeds × 2,000 steps + eval with all controls | 0.9 + 0.5 | — | B-data |
| optional: A factorial (cosine + per-row mean; uniform + pooled), 2 seeds | 2.8 each pair | — | only if A's result needs attribution |
| optional: G-HIER-CM | ≈ 1.9 | — | budget left |

- **Expected total** for A + A-CM + B-opp + B-data + B-learn: ≈ 2.8 + 0.9 + 0.1 + 0.4 + 1.4 ≈ **5.6 h**, leaving about
  2.7 h for a failure-restart margin and one optional item.
- **Recommended order:**
  1. **A, A-CM and B-opp concurrently** (one approval, about 3.7 union h).
  2. Then B-data and B-learn, only if B-opp shows an opportunity beyond compute-matched resampling.
- **Training time is from measurements:**
  - E2 trained at 2.14 union h for two concurrent seeds.
  - The G-FLAT network ran at 0.44 s per step for two concurrent seeds when the GPU was not shared with evaluations.
- **Evaluation time** is from the §12 runs with curve2 cut to six checkpoints.
- Inference costs are per seed: B-opp about 256 contexts × 49 realizations × 4 passes, with plan passes, at about
  5 min GPU per seed. CPU scoring, about 50 min per seed, dominates its wall time.

## 9. What would make a defensible ICML contribution

**Not sufficient on its own:**
- (a) Direction A succeeding. "Masking weight matters for generation vs likelihood" is a useful, mostly known insight
  (the MaskGIT vs ARDM weighting).
- (b) An HRC that matches G-FLAT with informative levels. A matched generator with interpretable concepts is a
  workshop-level result.

**Potentially sufficient:** learned upward revision that meets all four conditions below.
1. It beats every equal-compute control (§6, 4a–4d and the 14-pass G-FLAT) by ≥ 0.03 LEGAL with CIs, at 3 or more
   seeds.
2. Its hierarchy-specific ablations show that the gain needs upward information.
3. It reduces harmful outcomes without reducing diversity.
4. It does so on **at least one domain beyond two-digit SM-MNIST**. The current domain is small and synthetic.
   - Without downloads, the realistic route is a second in-house simulator with more objects, occlusion or
     interactions (dataset generation needs approval).
   - The revision story is most convincing where coarse decisions, for example which object collides first, are
     genuinely revisable from fine detail.

**Honest current position:**
- The generator is not yet competitive, and the learned hierarchy is not established (T3 fails at both seeds).
- The REGEN evidence (§2) is weaker than it first appeared: most of REGEN's gain is available from the ordinary prior
  plan.
- Upward revision is plausible but unproven, and B-opp is designed to falsify it cheaply.

## 10. Approvals requested (nothing launched)

1. **Direction A** (HRC-P, 2 seeds) **with A-CM** (G-FLAT-CM, 2 seeds) **and B-opp / B-pilot**, run concurrently:
   about 3.7 union GPU-h. The rules in §4.5 and §5.6 would be preregistered in PROTOCOL_HRC.md §13 before launch.
2. **Conditional on B-opp:** B-data and B-learn, about 1.8 GPU-h.
3. Not requested now: the RL controller (§5.8), G-HIER-CM, the A factorial, a second domain.

