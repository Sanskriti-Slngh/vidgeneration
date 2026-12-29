# Are we training the concept prior on the wrong objective? Evidence, literature, and one proposed architecture

**Status:** proposal (2026-12-29). Nothing was trained, no GPU was used, and confirm3 stays sealed.

**Evidence:**
- `results/s3/equiv/equiv_analysis.json`, from `study3/equiv/equiv_analysis.py`.
- This is a CPU-only exploratory analysis of existing evaluation outputs: 10 plan arms × 2 seeds, 256 dev2 contexts × 16 samples per plan set.
- It is not preregistered, and no earlier verdict changes.

## Errata and corrections (2026-12-29, after review). These override the text below where they conflict.

1. **The evidence in §1 is about exact-code agreement, not about the loss.**
   - `equiv_analysis.py` measures Hamming (and embedding) distance between sampled codes.
   - The actual prior objectives are cross-entropies:
     - the categorical and VQ-sample arms use soft targets −Σ q log p;
     - the VQ-argmin arms use a hard target.
   - What §1 supports: exact-code agreement weakly predicts generation quality, and successful prior plans rarely match the posterior's code.
   - What §1 does **not** show: that the loss penalizes useful plans as heavily as unsuccessful ones. A soft target can give a useful plan's codes substantial probability even when it disagrees with a sampled code.
   - The statement in §0 and the Q3 heading ("penalizes valid alternatives as heavily as failures") is withdrawn.
   - The loss-level question is measured directly in the preregistered diagnostic (`study3/cgcdiag/PROTOCOL_CGCDIAG.md`, §7 L). It separates exact-code mismatch, embedding distance, posterior probability, the actual loss's push and downstream utility.
2. **The estimator in §5.2 was wrong.** The audit is `proposal/CGC_ESTIMATOR.md`:
   - The weighting prior p₀ (context only, factorized) is not the distribution of the multi-pass sampler, so the weights did not target p(x|c).
   - Mean token CE is not log R: the marginal needs the sum over 340 tokens, about 10³ nats, against tens of nats for the 20 plan slots.
   - The resampling step was described as "unbiased" without saying what it was unbiased for. It estimates the self-normalized gradient, which is itself biased.
   - The corrected, exact extended-space estimator (over plan, sampler order and realizer order) is derived there. Exact weights are expected to degenerate to posterior imitation, and any tempering or mean-CE weighting is a heuristic surrogate. The diagnostic measures this (gate G3).
3. **The gate in §6 is replaced** by `PROTOCOL_CGCDIAG.md`: 6 existing checkpoints, at most 1 GPU-hour, preregistered gates G1 to G3.
4. **Novelty (replaces §0 item 2 and the novelty assessment in §4).** The training principle is not claimed as novel:
   - It is prior work to credit any latent that explains the observed outcome by the marginal likelihood, with importance-weighted EM over discrete latents (RWS, TRICE/STaR, GFlowNet-EM), and to learn models for usefulness rather than reconstruction (value equivalence).
   - What this project could contribute beyond prior work:
     - (a) a measured diagnosis, in a visual environment with known laws, of how plan-code targets relate to law-based generation quality, across VQ-argmin, VQ-sample and categorical plan representations;
     - (b) whether the exact weights are computable and usable for a two-level visual plan/realizer model with multi-pass masked samplers, where video likelihoods are three orders of magnitude larger than plan log-probabilities (the diagnostic answers this);
     - (c) if training is later approved and succeeds, an empirical result against compute-matched controls and G-FLAT/G-HIER.
   - Adaptive hierarchies and revision (§5.4) are **future hypotheses only**, not claims.

## 0. Bottom line

1. **Yes: imitating posterior codes is misaligned with generation quality, and the existing data show it directly.**
   - Plans that differ in 88–99% of their slots produce the same lawful future.
   - Code distance barely predicts whether a sampled plan generates a lawful future: within-context AUC 0.51–0.61, where chance is 0.50.
   - The code objective scores good and bad prior samples almost identically.
2. **The ideas are known separately; the combination is a real opening.** Known pieces:
   - learning a model for its usefulness rather than for reconstruction (value equivalence);
   - training latent rationales by the marginal likelihood of the answer (STaR, TRICE);
   - importance-weighted training of discrete latent variables (RWS);
   - co-adapting a token policy and its decoder (RankE, 2026).

   To my knowledge, no one has used these to train **visual concept plans** whose targets are defined by their **consequences for the realized video**, with the realizer trained on the prior's own plans.
3. **One proposal: Consequence-Grounded Concepts (CGC)** (§5).
   - The prior is trained on whichever plans actually realize the observed future, weighted by the realizer's likelihood of that future. The posterior's code gets no special status.
   - The realizer is trained on those same plans, including the prior's own samples.
   - The posterior becomes an importance-sampling proposal, not a teacher.
   - A training-free gate (0.3 GPU-h) runs first. Then one experiment with compute-matched controls (about 7 GPU-h), then the second dataset.
4. **Second dataset:** a procedurally generated "branching-intent" environment, built locally with no download (§7).
   - Its futures branch on discrete goals, and its ground-truth concepts have many equivalent realizations. That suits this research question better than another bounce simulator.
   - A small real-video set (BAIR robot pushing at 64×64) is the external check, if you approve a download.

## 1. What the existing results show (questions 1–3)

**Setup:**
- Each plan arm's evaluation stored the following, all at the same keys:
  - per-sample plans: PRIOR samples; VALID, the posterior plans of 16 simulated valid futures per context; RECOMB, VALID recombined slot by slot;
  - per-sample lawfulness, which is the precision readout;
  - the detected object trajectories of every generated video.
- F2 stored the 16 simulated futures' true trajectories.
- **Code error:** Hamming or codebook-embedding distance of a plan to the nearest valid posterior plan.
- **Generation error:** lawfulness, and distance from the generated trajectory to the nearest valid future. Trajectory distances ignore object order, because the detector and the simulator order objects differently.
- **Arm families:**
  - **VQ-argmin:** G-LAT-40, LAT40SG and AS. The posterior is a deterministic function of the future.
  - **VQ-sample:** SH and SS.
  - **Categorical:** C0, CA, CB, CAB and C0ST.

### Q1. Do code-level prediction errors track generation errors? Barely.

Within-context AUC for predicting that a sample is **unlawful** (0.50 = no information), and within-context Spearman correlations. Ranges cover both seeds.

| measure (PRIOR samples) | VQ-argmin | VQ-sample | categorical |
|---|---|---|---|
| AUC of code Hamming distance | 0.56–0.61 | 0.54–0.55 | 0.51–0.56 |
| AUC of codebook-embedding distance | 0.64–0.69 | 0.64–0.66 | 0.61–0.65 |
| AUC of trajectory distance to the nearest valid future (future-space reference) | 0.69–0.71 | 0.66–0.70 | 0.67–0.70 |
| RECOMB plans: AUC of code Hamming distance | 0.49–0.54 | 0.48–0.51 | 0.49–0.52 |
| Spearman of code Hamming vs trajectory error | 0.12–0.26 | 0.09–0.13 | 0.02–0.13 |
| Spearman of embedding distance vs trajectory error | 0.29–0.43 | 0.37–0.40 | 0.26–0.40 |

What this shows:
- Exact code identity carries almost no information about whether a sample will be lawful.
- RECOMB is the cleanest test, because every code in a RECOMB plan comes from a valid plan. There, code distance is at chance.
- Code geometry carries more (AUC 0.61–0.69), but still less than a future-space measure.

### Q2. Can substantially different plans produce equivalent futures? Yes, routinely.

| measure | VQ-argmin (blocked) | VQ-argmin (open, G-LAT-40) | VQ-sample | categorical |
|---|---|---|---|---|
| Spearman of plan distance vs true-future distance, over 120 VALID pairs per context | 0.47–0.55 | 0.16–0.17 | 0.11–0.13 | 0.05–0.09 |
| Plan Hamming between near-identical simulated futures (RMSE < 1 px; 1,359 pairs) | 0.07–0.10 | 0.09–0.10 | 0.95–0.96 | 0.96–0.99 |
| Generated lawful pairs with near-identical trajectories (< 2 px): share whose plans differ in ≥ 10 of 20 slots | 0.30–0.35 | 0.61–0.64 | 1.00 | 1.00 |

How to read it:
- **Categorical and sampled VQ posteriors** give two almost identical futures nearly disjoint codes. Their codes behave like a random hash within a neighborhood.
- **Argmin VQ** is nearly a function of the future. This is why it is the most informative plan (ORACLE 0.67–0.69). Even so, a third of its near-identical generated futures come from plans that differ in half their slots.
- **A unifying reading (hypothesis):**
  - argmin VQ is *identifiable but unpredictable*;
  - categorical is *predictable because its targets are already randomized*.
  - Neither code type defines plans by what they do.

### Q3. Do successful prior plans agree with the posterior's code? Rarely (exact-code agreement only; see Errata 1: this is not a measurement of the loss)

A **good** PRIOR sample is one that is lawful and whose video is at least as close to some valid future k* as the arm's own posterior-plan realizations are to theirs (the median, about 4 px). 7–20% of prior samples are good.

| measure | VQ-argmin | VQ-sample | categorical |
|---|---|---|---|
| Good PRIOR samples: Hamming to the posterior plan of the future they realize (k*) | 0.88–0.99 | 0.99 | 0.99 |
| … share differing from that plan in ≥ 10 of 20 slots | 1.00 | 1.00 | 1.00 |
| Code error of good minus bad PRIOR samples (Hamming) | −0.01 to −0.04 | −0.00 to −0.01 | −0.00 to −0.01 |
| VALID realizations that land on a *different* valid future: Hamming to that future's plan | 0.45–0.83 | 0.96–0.98 | 0.98–0.99 |

**What this means:**
- Our prior is trained with cross-entropy to the posterior's code for the one observed future.
- Every successful prior sample in our data would have been scored by that loss as almost entirely wrong.
- The loss separates the prior's good samples from its bad ones by 0.00–0.04 of the slots.
- The objective therefore spends its capacity reproducing arbitrary code choices, not plans that work.

**Caveats:**
- The realizer is stochastic: a VALID plan's realization lands nearest its own future only 36–62% of the time, against 6% by chance. So part of the equivalence comes from plan slots the realizer only partly uses. That is still the point: those slots are outcome-irrelevant, and the cross-entropy still penalizes them.
- 16 simulated futures sample the future distribution coarsely.
- This analysis is exploratory and post hoc.

## 2. Why this happens (the formal view)

- **The standard objective.** Latent-plan models, ours and SVG-LP (Denton & Fergus 2018) included, train the prior by fitting it to a posterior: KL(q(z|x,c) ‖ p(z|c)), or cross-entropy to q's code. That fit is only as meaningful as q's choice among the plans that realize x.
- **What the true objective requires.** Generation needs the marginal p(x|c) = Σ_z p(z|c) p(x|z,c) to be right. Any plan in x's **consequence-equivalence class** (the plans that realize x equally well) is an equally good target.
- **The ELBO could fix it, but not in our setup.** With a flexible q that adapts to the prior, q would spread over the equivalence class in the prior's favor. In our setup q cannot do that:
  - q is fixed by encoder geometry, and the prior's gradient into q is blocked;
  - PPL-3 showed that opening that path creates a visible-token shortcut.
- **The two families fail in opposite ways.**
  - VQ-argmin: q picks one arbitrary member of the class.
  - Categorical: q picks a random member.
  - In both, the prior is asked to reproduce a choice that has nothing to do with consequence.
- **This is the mismatch value equivalence describes.** Grimm et al. (2020) argue that a model should be trained to agree with the environment on what matters for its use, not to reproduce everything.

## 3. Options for training the prior on usefulness (question 4)

| option | what it optimizes | for | against | verdict |
|---|---|---|---|---|
| **(a) RL on generation quality** (REINFORCE / GRPO with the law-based precision as reward) | the downstream metric directly | targets exactly what we report | uses the evaluator as the training signal, which contaminates evaluation and invites reward hacking. With a frozen realizer it causes latent covariate shift (RankE 2026; our AS cell is a small instance). High variance over 20 × 1024 discrete choices. Unavailable on real video, which has no law readout | not first; at most a final-stage fine-tune with a held-out reward |
| **(b) representation equivalence** (merge codes with equal consequences; bisimulation-style metrics) | invariance of codes to outcome-irrelevant differences | directly targets the Q2 finding | needs an equivalence oracle; ours (trajectories, laws) is the evaluator again; a learned one is a project in itself | subsumed: CGC's weights define equivalence implicitly through consequences |
| **(c) differentiable realization** (Gumbel-softmax / straight-through prior samples through the realizer) | the realizer loss on prior samples | dense gradients | Gumbel gradients are biased at the high q entropy we have (H(q) ≈ 3.6 nats per slot); the realizer is a 4-pass masked sampler, so backpropagating through sampling is expensive; a straight-through path into the encoder already proved harmful (PPL-3) | no |
| **(d) marginal likelihood with a consequence-weighted candidate set** (RWS / IWAE-style; the latent-rationale view) | log p(x\|c) = log Σ_z p(z\|c) p(x\|z,c) | proper and evaluator-free; credits every plan that realizes x; works for any code type and for real video; trains the realizer on the prior's own plans (removes covariate shift) | importance weights degenerate with few candidates; risk of the prior collapsing to its own modes or the realizer ignoring plans (guards in §5) | **chosen** |
| (e) proper scoring rule on future features (energy score on trajectories or embeddings) | distributional match in an outcome space | sample-only, mass-covering, built-in diversity term | needs a differentiable outcome-feature map; ours is the evaluator's detector | a candidate later for continuous concepts |

## 4. Related work and novelty (question 5)

| line | closest work | what it does | how CGC differs |
|---|---|---|---|
| learning for usefulness | value equivalence (Grimm et al. NeurIPS 2020; proper VE 2021); MuZero | models trained to agree on values, not states | our "value" is the realizer's likelihood of the observed future, and the trained object is a generative concept prior |
| latent plans as rationales | STaR (2022); TRICE (Phan, Hoffman et al. 2023) | chains of thought treated as latent variables, trained by answer likelihood; different rationales for the same answer all get credit | the same principle for visual concept plans, where the "answer" is a high-dimensional future and the realizer must co-adapt |
| discrete latent EM | RWS (Bornschein & Bengio 2015; Le et al. 2019); GFlowNet-EM (Hu et al. ICML 2023) | importance-weighted / amortized EM for discrete latents | the estimator is standard. New here: a mixed proposal including the prior's own samples, a context-only weighting prior against the PPL-3 shortcut, and an evaluation of whether it closes a measured gap |
| prior/tokenizer mismatch | "Is the discrete VAE's power stuck in its prior?" (Jones & Moore 2020); Prologue (2026: ELBO mismatch of two-stage VQ, tokens trained only by the AR loss); AliTok (2025); REPA-E (2025, end-to-end VAE + diffusion) | make latents easier to predict, or train tokenizer and generator jointly | they change the *representation* to suit the prior. CGC changes *what counts as a correct prediction* |
| policy-decoder co-adaptation | RankE (2026); VA-π (2025) | RL on token generators with a co-trained decoder | they optimize a reward on images; CGC uses the likelihood of the true future, with no evaluator in the loop |
| learned video priors | SVG-LP (Denton & Fergus 2018) | prior trained by KL to the posterior | this is the objective CGC replaces |
| concept-space prediction | Large Concept Models (Meta 2024); V-JEPA 2 (2025) | predict in a continuous concept space, then decode | CGC is representation-agnostic and could later train a continuous concept prior the same way |
| revision and hierarchy | Token-Critic (Lezama et al. ECCV 2022); ReMDM; HDR (2026); MilliVid (2026) | critic-guided resampling; coarse-to-fine hierarchical latents with revision | CGC supplies the training signal revision needs: a consequence score for alternative concepts (§5.4) |

**Honest novelty assessment:**
- The estimator is not new.
- What is new:
  1. **The diagnosis (most defensible).** In a known-law environment, we measure that code-reproduction targets are uninformative about outcome quality and penalize valid alternatives. I have not found this measured for visual latent plans.
  2. **The architecture.** Consequence-grounded concept learning, with on-policy prior candidates, a co-adapting realizer and a context-only weighting prior. As far as I can tell this combination is new for hierarchical video generation. Its value is empirical: it counts only if it closes the gap to G-FLAT / G-HIER.
- An ICML claim would be "the right target for concept prediction is consequence, not code identity". It would be supported by (1) and tested by (2), on two environments.

## 5. Proposed architecture: Consequence-Grounded Concepts (CGC)

### 5.1 Components

The same backbone as every plan arm, so comparisons stay matched:
- the context encoder;
- the concept prior p(z | c) over 20 slots;
- the realizer p(x | z, c) over the 340 future tokens;
- a concept posterior q(z | x, c).

Changes:
- q is categorical, softmax(κ·sim) over the codebook, so its probabilities are explicit.
- The prior's gradient into the encoder stays blocked (PPL-3).
- Generation is unchanged: prior → plan → realizer. **Inference cost is identical.**

### 5.2 Training step (per example: context c, future x)

1. **Candidates** (no gradient), drawn with the keyed samplers:
   - K_q = 2 plans from q(z | x, c);
   - K_p = 2 plans from p(z | c), using the generation sampler.
2. **Consequence score** of each candidate (no gradient): s_k = −CE of the realizer on x given z_k. This is a teacher-forced masked pass at fixed keyed masks: one forward pass per candidate, the realizer's own training loss used as a likelihood proxy.
3. **Weights:** w̃_k = softmax_k( s_k + log p₀(z_k | c) − log r(z_k) ).
   - r = ½ q + ½ p₀ is the mixture proposal.
   - p₀ is the prior's **context-only** factorized distribution (no visible plan tokens), which is exactly computable.
   - Using p₀ rewards plans that are predictable *from the context*. This guards against the PPL-3 shortcut, where plan tokens predict each other.
   - No temperature is tuned.
4. **Losses.** [Superseded: see Errata 2 and `proposal/CGC_ESTIMATOR.md`.] One candidate is resampled from w̃, an unbiased estimate of the weighted sum, so the gradient pass costs one ordinary step:
   - **prior:** −log p(z_k̂ | c, visible-mask), the current masked prior loss with the target replaced by the consequence-chosen plan. Any plan that realizes x can be the target.
   - **realizer:** CE(x | z_k̂, c). The realizer learns to realize the plans the prior actually emits, which removes the covariate shift.
   - **posterior:** −log q(z_k̂ | x, c), the RWS wake-q update. q learns to propose plans the prior can predict and the realizer can use. It is pulled toward the prior's "language" through distillation, not through a gradient path.
   - **posterior anchor:** C0's own straight-through realizer loss on one posterior sample. This keeps plans informative from step 0, since RWS alone cannot bootstrap an informative q.
5. **Cost:** about 2.3–2.5× a baseline step: 4 no-grad scoring passes, 2 prior samples and one ordinary training step. All controls are compute-matched (§6).

### 5.3 What makes it different from what we have run

Every arm so far (PPL-2/3/4) trains the prior to reproduce q's code for the observed future. CGC changes that:
- the target is any plan whose consequence matches the future;
- the realizer trains on the prior's plans;
- q is shaped by usefulness to the prior and the realizer, not only by reconstruction.

It is a change of learning principle, not a new code type, selection rule or loss weight.

### 5.4 How it serves the NCM vision

- **Concepts that improve generation quality.** A concept is good when it leads to good futures. CGC trains exactly that, while code imitation trains agreement with an encoder.
- **Reconsidering earlier concepts.** Revision needs a target: which alternative concept is better? Under code imitation, the only target is the posterior's arbitrary code. Under CGC, the consequence score s(z) ranks alternatives directly. A later stage can then:
  - add "revised" candidates (a prior sample with some slots resampled) to the candidate set, so the weights train a reviser;
  - at inference, reconsider slots whose consequence under partial realization is poor, like Token-Critic but grounded in the realizer.
- **Adaptive computation.** The marginal consequence gain of each additional concept slot measures how many concepts a sample needs. With nested slots (the CB arms), this gives a stopping rule.
- All three are later stages. CGC supplies the training signal they all need, which the current objective does not.

### 5.5 Risks and guards (each measured, not tuned)

| risk | sign | guard / reading |
|---|---|---|
| weight degeneracy (one candidate always wins) | effective sample size ≈ 1; the winner is always a q sample | log ESS and the q-vs-p win rate. If p samples never win, CGC is just C0 plus noise: report it as a negative result |
| the prior collapses to its own modes | COV and spread fall | preregistered COV non-inferiority vs C0 |
| the realizer ignores the plan (all candidates score the same) | ORACLE ≈ SHUF; posterior gain → 0 | PPL-2 collapse flags; the posterior anchor |
| the shortcut returns through the masked prior | CE drop m 0 → 1 rises; context KL falls | PPL-3 shortcut measures; the context-only weighting prior |
| gains come from compute | — | compute-matched C0-long and G-FLAT-long controls |

## 6. Proposed experiment (one architecture, decisive controls)

**Phase 0: training-free gate** (about 0.3 GPU-h, existing C0 and SS checkpoints).
- **Question:** does the consequence score rank plans by outcome quality better than code distance does?
- **Method:** for the stored PRIOR plans, take each plan's best consequence score over the 16 true futures. Measure the within-context AUC for lawfulness of its realization. Compare it with the code-distance AUC from §1 (0.51–0.61) on the same samples.
- **Gate:** the consequence AUC beats the code AUC by ≥ 0.05, with the paired-CI lower bound > 0, at both seeds.
- **If the gate fails:** the realizer's likelihood carries no usable consequence signal, CGC cannot work as designed, and we stop. No training.

**Phase 1: dataset 1 (SM-MNIST coupled; dev pools only).**

| arm | seeds | steps | purpose |
|---|---|---|---|
| CGC | 40, 41 | 7,500 (about 2.4× step cost) | the architecture |
| C0-long | 40, 41 | about 18,000 (compute-matched) | is it just more compute for the best categorical recipe? |
| G-FLAT-long | 40, 41 | about 18,000 (compute-matched) | is it just more compute for the no-plan baseline? |
| existing: C0, SS, CAB, G-FLAT, G-HIER (7,500) | 40, 41 | — | references, scored with the same samples and indices |

- **Primary outcome (to be preregistered):** PPL-4's Level C bounds, CGC vs G-FLAT-long and G-HIER (precision, COV, IDN, spread). This is the claim the paper needs.
- **Secondary:**
  - CGC vs C0-long, a precision simple effect with margin 0.05;
  - the ORACLE − PRIOR gap;
  - the §1 Q1–Q3 measures recomputed: whether CGC's prior samples realize futures whose plans its own posterior would also propose;
  - ESS and p-win rate;
  - collapse and shortcut flags.
- **Compute:** about 5.5 union GPU-h of training (6 runs × about 2.7 h each, three at a time) plus about 1 h of evaluation and 0.3 h for the gate, so **about 7 GPU-h**. The wall time is about 1.5 days.

**Phase 2: dataset 2** (only after Phase 1 is read; §7).
- CGC, C0 and G-FLAT, one tokenizer and 2 generator seeds.
- About 2.2 h for the tokenizer plus about 4–5 h for the arms and evaluation, so **about 7 GPU-h**.

**Phase 3: confirm3.** One opening, on the final architecture and claims, as you specified.

**Timing against the deadlines** (abstract January 12 / 14, paper January 22):
- Phase 0 and Phase 1 fit before January 3.
- Phase 2 fits before January 12 if Phase 1 is positive.
- If Phase 1 is negative, the paper becomes the diagnosis (§1–2) plus PPL-2/3/4. That is still a coherent ICML story ("why learned visual concepts are hard to sample, and why code imitation is the wrong target"), with CGC as a reported negative.

## 7. Second dataset: computationally feasible options

| option | what it adds | download? | readout | GPU cost (64×64, our pipeline) | fit to this question |
|---|---|---|---|---|---|
| **A. Branching-intent sprites (new, procedural; recommended)** | 2–3 agents each pursue one of 3–4 landmark goals, with stochastic goal choice and switching, obstacles, and path noise. Futures branch on discrete decisions; many paths reach the same goal | no (numpy generator written here; CPU generation) | law readout (speed limits, no wall-crossing, goal consistency) **plus ground-truth concept labels** (goal sequence) | about 2.2 h tokenizer + about 1.1 h per generator arm | **highest**: equivalence classes are known, so Q1–Q3 can be measured against true concepts, not trajectory proximity |
| B. Multi-object physics (procedural) | 3–4 objects, elastic collisions, occlusion, gravity variants | no | law readout | same | medium: harder dynamics, but concepts and equivalence are implicit |
| C. BAIR robot pushing (real) | real stochastic video; the standard companion of SM-MNIST in SVG / SAVP | **yes** (one-time; needs your approval) | no law readout: best-of-N PSNR/SSIM (no weights needed), model-internal plan diagnostics; FVD needs the I3D weights on the Mac | about 2.5 h tokenizer + about 1.2 h per arm | external validity reviewers expect; weak for the equivalence question |
| D. CLEVRER (rendered physics, collision events) | event annotations allow an event-consistency readout | yes (several GB; download size to verify) | event consistency | downsampling plus tokenizer; about the same as C | good, but download and preprocessing cost |
| E. KTH actions (real, small) | cheap real video | yes | best-of-N PSNR/SSIM | low | weak stochasticity; low value |

**Recommendation:** A as the generalization test. It needs no download, it is cheap, and it was built to test whether consequence-grounded concepts recover true concepts. Add C as the real-video check once you approve the download.
- Generalization testing is not dismissed for cost: at 64×64, both A and C cost about the same as one more PPL tier.

## 8. Decisions needed from you

1. Approve the Phase 0 gate: training-free, about 0.3 GPU-h on existing checkpoints.
2. If the gate passes, approve Phase 1 at about 7 GPU-h. I would write and commit its preregistration first.
3. Approve building dataset A: CPU only. A design note and generator code to review before any GPU use.
4. Optionally, approve downloading BAIR robot pushing for the real-video check.

confirm3 stays sealed until the architecture and claims are final.

## Sources

- Value equivalence: https://arxiv.org/abs/2011.03506 ; proper VE: https://arxiv.org/pdf/2106.10316v2
- Reweighted wake-sleep: https://arxiv.org/abs/1406.2751v3 ; revisited: https://arxiv.org/pdf/1805.10469 ; massively parallel: https://arxiv.org/pdf/2305.11022
- GFlowNet-EM: https://arxiv.org/abs/2302.06576
- REPA-E: https://arxiv.org/abs/2504.10483 ; AliTok: https://arxiv.org/html/2506.05289v1 ; Prologue: https://arxiv.org/html/2605.06137
- "Is the discrete VAE's power stuck in its prior?": https://mlanthology.org/neuripsw/2020/jones2020neuripsw-discrete ; relaxed-responsibility hierarchical discrete VAEs: https://arxiv.org/pdf/2007.07307
- RankE (latent covariate shift): https://arxiv.org/html/2605.21195 ; VA-π: https://arxiv.org/pdf/2512.19680v1
- Large Concept Models: https://arxiv.org/abs/2412.08821 ; V-JEPA 2: https://arxiv.org/abs/2506.09985
- Token-Critic: https://arxiv.org/pdf/2209.04439 ; HDR / MilliVid: https://arxiv.org/pdf/2606.09056 , https://neurips.cc/virtual/2026/poster/155135
- Energy-score training: https://arxiv.org/pdf/2206.06672v1 ; decision-aware scoring rules: https://arxiv.org/abs/2607.01171
- GRPO for autoregressive video: https://arxiv.org/html/2510.08131v1 , https://arxiv.org/pdf/2505.17574
- Moving Symbols (controllable synthetic video): https://arxiv.org/abs/1802.08936 ; stochastic video prediction: https://arxiv.org/pdf/1710.11252
- Kubric / MOVi: https://research.google/pubs/kubric-a-scalable-dataset-generator/
- Also cited from memory (standard references, not re-fetched this session): SVG-LP (Denton & Fergus, ICML 2018); STaR (Zelikman et al. 2022); TRICE (Phan, Hoffman et al., NeurIPS 2023); MuZero (Schrittwieser et al. 2020).
