# Results, limitations and supported claims (living table for the ICML draft)

*Updated 2026-12-28 late (PPL-3: `study3/ppl3/REPORT_PPL3.md`, rows 29–35, errata to rows 23 and 26); 2026-12-28 (PPL-2: `study3/ppl2/REPORT_PPL2.md`, rows 22–28); earlier: 2026-12-27 05:00 (Study 3 final report and follow-up F1: `study3/REPORT_S3.md`).*

**Status codes:**
- **S**: supported by a preregistered rule.
- **O**: observation (descriptive, or one seed).
- **X**: exploratory (post hoc, or outputs already seen).
- **N**: not supported.
- **P**: pending.

## A. Results

| # | claim | status | evidence (file) | key numbers | limitation |
|---|---|---|---|---|---|
| 1 | Override composition (A_ovr) gives a much better generator than residual composition (A), at about +0.3% params | O (Study 2, seed 0) | `study2/REPORT_S2.md` §3.1, 3.6 | ILL 0.437 vs 0.867; COV / ceiling 0.76 vs 0.39; FVD 219 vs 394 | Bundle of 6 changes. **Replicated in S3-1 (row 2).** |
| 2 | A_ovr's advantage replicates with an independent tokenizer seed and generator seed (H3-0) | O (preregistered, supported) | `results/s3/analysis.json` (H3-0) | tok seed 1 / gen seed 41: ILL 0.436 vs 0.831 (diff 0.395, Holm CI [0.366, 0.424]); COV / ceiling 0.772 vs 0.461 (diff 0.311 [0.277, 0.345]); seed-luck rule not triggered. Also tok seed 0 / gen 40 and gen 41: ILL diff 0.406 / 0.419, COV diff 0.369 / 0.446. All tokenizer gates G1–G3 pass | dev2 only; confirm3 sealed; the 6-change bundle is still not isolated |
| 3 | Masking coarse codes narrows coverage and spread, with precision unchanged, in every working hierarchical arm | X (Study 2 post hoc) | REPORT_S2 §2.4 | A_ovr masked: COV −0.18, spread −0.29, precision +0.01 | Off-distribution masks |
| 4 | Coarse tokens determine **discrete events** (36-class bounce outcome; H3-1) | **N: validity floor** (not evidence against) | `results/s3/analysis.json`, STOP_REPORT_S3.md | valid-event rate 0.017 < 0.5 | Outcome classes are below generator precision |
| 5 | Coarse tokens determine **continuous future motion** (κ_T) | **S** (S3-A H3-T1, both seeds; s41 prospective) | `results/s3/s3a_analysis.json` | κ_T 0.378 [0.358, 0.398] (s40) / 0.332 [0.313, 0.351] (s41); D_T 0.58 / 0.52; dS 0.56 / 0.53 vs dR 0.20 | dev3t; s40 exploratory status (amendment §4.5); under-dispersed futures |
| 6 | The coarse draw does not act through errors in the deterministic part | X | same | coupled pre-contact change, S-only vs R-only: 7.86 vs 7.73 px² per frame | Locator weak under heavy digit overlap |
| 7 | The coarse draw also changes appearance | X | same | appearance between-S share 0.41 (rev. 2; rev. 1 0.42); coupled share 0.60 | Appearance features are position-sensitive |
| 8 | Hierarchy coordinates more than a learned non-hierarchical latent (G-LAT) | **inconclusive** (S3-A H3-T3; min over seeds) | `results/s3/s3a_analysis.json` | κ_T G-HIER − G-LAT: s40 +0.122 [0.098, 0.146]; s41 +0.000 [−0.021, 0.022] (equivalent) | G-LAT coordinates as much at s41 |
| 9 | Hierarchy coordinates more than trained shared randomness (G-NOISE) | S as recorded, **but uninformative** | `s3a_analysis.json`; `results/s3/followup/gnoise_grad_check.json` | +0.38 / +0.33 | G-NOISE's training step gave gradient to only 13.6% of weights (autocast cache defect); not evidence about shared randomness |
| 10 | Hierarchy gives a more valid future than G-LAT (precision, COV) | O (two seeds; H3-3 COV better, excess TV equivalent, measurement-limited) | `analysis.json`, REPORT_S3 §3 | precision 0.53 vs 0.17–0.19; COV / ceiling 0.76–0.78 vs 0.38–0.42 | Not a property of coordination: see 13–15 |
| 11 | Finer levels compensate for incorrect early decisions | **N (descriptive)** | REPORT_S3 §3, F1 discordance | P(sibling legal \| one illegal) vs marginal: G-HIER 0.23 vs 0.55 (both seeds), G-LAT 0.16 vs 0.38; with the same S, 74–77% of G-LAT contexts are illegal under both C1 and any one alternative realization order | Descriptives only; strict validity rare |
| 12a | The shared S is identical across completions at the evaluation batch layout | S | `results/s3/amend/s_identity_precheck.json`; stored G-HIER s40 codes | 4,096 / 4,096 nested and 8,192 / 8,192 coupled groups; all 6 arms in the GPU precheck | Checked again on every dev3t output |
| 12 | The S3-0 technical gates hold (resume equivalence, readout G7, pathway G6) | S | `results/s3/resume_repro.json`, `readout_calibration.json` | G7 accuracy 0.952; G6 KL 1.21 | — |
| 13 | Realization order and commitment schedule do not affect G-LAT's quality (2 × 2, frozen weights, 8 calls) | X (prospective follow-up protocol F1) | `results/s3/followup/f1_analysis.json` | all main effects and the interaction on precision / COV within ±0.03 at both seeds (margin 0.05); branch A not triggered | Trajectory (κ_T) contrasts not run (budget); model trained with 25% forward-pattern masks |
| 14 | G-LAT's deficit is latent prediction: with the posterior latent of the true future, precision equals G-HIER's | X (F1 branch B, prospective rule) | `f1_analysis.json`, `results/s3/followup/prior_hole.json` | ORACLE 0.532 / 0.525 vs PRIOR 0.174 / 0.185 vs SHUF 0.150 / 0.149 vs G-HIER 0.536 / 0.532; DET 2.2 vs 3.4 px; prior draws 17.6 vs 12.1 Hamming from the posterior set | The oracle uses the true future: an upper bound for a perfect prior. The Hamming gap shows a difference of the context-pooled joint distributions only; no support claim, and no marginal / dependency / conditioning attribution (REPORT_S3 §11; F2 Phase 3) |
| 15 | Quality near G-HIER's needs neither a coarse-first generation order nor a learned plan (G-FLAT keeps the hierarchical A_ovr tokenizer: it tests generation order, not the representation) | O (one seed, exploratory, dev2 only) | `results/s3/followup/explore_arms_fwd2only.json` | G-FLAT − G-HIER: precision −0.017 [−0.042, 0.009], COV −0.024 [−0.050, 0.002]; G-NAIVE precision 0.546 but COV −0.12, spread 0.63 | Evaluations wall-limited; no κ_T, G6 or masked family |
| 16 | All working arms show a similar observed plateau far below reconstruction (not a demonstrated ceiling) | O | REPORT_S3 §7, §11 | precision ≈ 0.52–0.55 for G-HIER, G-MASK, G-FLAT, G-NAIVE and ORACLE G-LAT vs 0.97 for the tokenizer's reconstruction | Observed at 240k videos; Study 1 generators still improved 240k → 480k; cause untested (F2 §4 probes sampling) |
| 17 | Dependency-aware (sequential, 20-pass) plan sampling does not reduce G-LAT's gap | X (F2, prospective protocol, both seeds) | `results/s3/f2/f2_analysis.json`, `study3/f2/REPORT_F2.md` §2 | sequential − four-pass precision +0.002 [−0.018, 0.021] / +0.009 [−0.011, 0.029] at T 1.0 (3x generator calls); ≤ +0.009 at every temperature | Inference-time result on frozen weights; not compute-matched |
| 18 | G-LAT's prior barely conditions on the observed frames; valid posterior plans of alternative futures realize as well as the true-future plan | X (F2, both seeds) | REPORT_F2 §3 | conditioning gap 1% / 3% of valid plans'; per-position hit rate 1.2% / 1.7% vs 22% / 20%; VALID precision 0.49 / 0.50, COV / ceiling 0.81 / 0.81 vs G-HIER 0.51–0.53 / 0.76–0.78 | Distances to 8 reference plans: no support claim |
| 19 | Correct per-context plan tokens without joint structure recover most precision but not coverage | X (F2, both seeds) | REPORT_F2 §3 | RECOMB 0.44 / 0.42 (74–85% of the gap); COV / ceiling 0.54 / 0.57 vs 0.81; spread 0.48 / 0.55 vs 0.91 | VALID − RECOMB precision 0.049 / 0.083 (between the prespecified readings) |
| 20 | The ≈ 0.53 plateau is not parallel realization; low-probability token draws contribute a little | X (F2 probe, both seeds, G-HIER and ORACLE G-LAT) | REPORT_F2 §4 | 16 vs 4 realization passes −0.024 to +0.018; realization T 0.7 +0.027 to +0.042 precision, −0.09 to −0.13 identity failure | Capacity / training length not separable without training |
| 21 | Plan temperature 0.7 is a free gain for G-LAT (no collapse) | X (F2, both seeds) | REPORT_F2 §2 | precision +0.071 / +0.083, COV / ceiling +0.19 / +0.12, spread up | 20–24% of the ORACLE gap only |
| 22 | A dedicated prior trained on the frozen G-LAT posterior does not recover G-LAT's prior gap | S (PPL-2 Stage I rule, both seeds) | `results/s3/ppl2/stage1_readout.json`, REPORT_PPL2 §2 | gap recovery 0.10 [0.04, 0.15] / 0.03 [−0.03, 0.09] (≥ 0.5 required); r_ctx 0.02 / 0.04 | One prior architecture and one training length; not proof of intrinsic unpredictability |
| 23 | A stochastic categorical plan posterior (no prior-CE gradient into the encoder) makes the learned plan sampleable: PRIOR precision 0.44 / 0.42 vs G-LAT 0.17 / 0.19, without information discard | X (PPL-2 secondary contrast, prospective protocol, both seeds) | `results/s3/ppl2/p2_analysis.json`, REPORT_PPL2 §4–5 | C0 − G-LAT-40 +0.22 [0.20, 0.25] / +0.20 [0.18, 0.23]; reference gap closure 0.75 / 0.67 (CB 0.89 / 0.80); r_ctx 0.50–0.71 vs ≤ 0.04 for every VQ arm (**[E3]** mostly from the smaller VALID-gap denominator; the absolute PRIOR conditioning gap is 2.2–4.5 × larger); ORACLE 0.64 vs 0.53 | "Posterior type" bundles stochastic code, blocked straight-through path and soft target; not isolated |
| 24 | The encoder-side predictability (rate) objective does not improve PRIOR precision | N (PPL-2 P1, both seeds) | same, §4.2 | A main effect −0.009 [−0.027, 0.009] / +0.005 [−0.014, 0.024]; lowers the rate by raising posterior entropy (+0.28 / +0.59 nats) | β* = 0.1 by the pilot rule; larger β only in the 120k-video pilot |
| 25 | Nested dropout gives a small PRIOR precision gain, below the prespecified finding margin | N as a finding (P2 Holm-significant both seeds, estimate < 0.05) | same, §4.2 | B main effect +0.045 [0.026, 0.064] / +0.040 [0.022, 0.059]; identity failure +0.09 / +0.03 | Margin 0.05 prespecified |
| 26 | Nested dropout learns a coarse-to-fine plan: ~~the first slot carries most of the plan's effect~~ **[PPL-3 E2] single slots carry a large share of the (smaller) plan; a first-slot-specific advantage is clear under ORACLE (3 of 4 arm × seed cases) but not under PRIOR (m = 1 CIs include 0 at both seeds)**; inference order does not matter | X (PPL-2 secondary, both seeds) | same, §6 | ORACLE with slot 1 only: CB 0.51 / 0.42 vs C0 0.26 / 0.29; 1-slot PRIOR plan 85–90% of full-plan precision (random slot 79–89%); first − random CE gain at m = 1: 0.12–0.23 nats (C0 ≈ 0); slot − random inference within ±0.026 | B arms never trained on random subsets (first − random is an upper bound); B lowers the total plan information; **[E2]** non-B realizers never saw truncated plans, so B − non-B prefix contrasts are not in distribution for both; the context-alone (0-slot) reference was not in PPL-2 |
| 27 | PPL-2 (CAB) is non-inferior to G-FLAT in coverage but not in precision; not non-inferior to G-HIER | S for P4 (both seeds); N for P3, P5, P6 | same, §4.2 | CAB − G-FLAT precision −0.042 / −0.044; COV +0.017 / −0.009; CAB − G-HIER precision −0.058 / −0.072, COV −0.007 / −0.059 | dev2 only; confirm3 sealed |
| 28 | Categorical-plan generators coordinate future motion through the plan at least as much as the designed hierarchy | X (PPL-2, both seeds) | same, §5.4 | κ_T C0 0.389 / 0.431, CAB 0.350 / 0.371 vs G-HIER 0.378 / 0.332, G-LAT 0.256 / 0.332 | Descriptive; dev3t |
| 29 | The prior-fitting gradient through visible plan tokens into the encoder (straight-through) harms a deterministic VQ plan latent | **S** (PPL-3 Phase 2, preregistered, Holm over 18 per seed, both seeds) | `results/s3/ppl3/p3_analysis.json`, `study3/ppl3/REPORT_PPL3.md` §3 | blocked − open (LAT40SG − G-LAT-40): precision +0.090 [0.066, 0.113] / +0.102 [0.078, 0.125]; COV / ceiling +0.16 / +0.20; identity failure −0.15 / −0.18; context KL at m = 0 +1.32 / +1.40 nats | dev pools; 240k-video scale; one recipe (40% prior rows) |
| 30 | The same pathway has little effect on a stochastic categorical plan's sampled-plan precision and coverage | **S** (L status: CIs inside ±0.05 at both seeds) | same | C0 − C0ST: precision +0.003 [−0.022, 0.029] / −0.016 [−0.042, 0.010]; COV −0.006 / −0.023 | Opening still raises identity failure (+0.11 / +0.10) and weakens the posterior plan (ORACLE −0.10 / −0.12) |
| 31 | The pathway effect depends on the representation family (interaction) | **S** (I = S− on precision and COV; branch 3) | same | I precision −0.086 / −0.117; COV −0.17 / −0.22 | No universal gradient-path claim |
| 32 | The open pathway produces an inter-token shortcut in both families: more reliance on visible plan tokens, less on the context | X (prespecified branch-1 check, reported descriptively under branch 3; both seeds) | same, §3.3 | CE drop m 0 → 1, open − blocked: VQ +2.45 / +2.71, categorical +0.61 / +0.53 nats; KL at m = 8: −0.52 / −0.60 and −0.52 / −0.39 | Mechanism not intervened on beyond the path itself |
| 33 | PPL-2's posterior-type gain is only partly the gradient path: with the path blocked in both families the categorical arm still leads by 0.10–0.13 | X (decomposition, both seeds) | same, §3.2 | G = Δ_VQ + R_blocked: Δ_VQ 41% / 50% of G; G = Δ_CAT + R_open: Δ_CAT 2% / −8% | Residual bundles code sampling, ST form, codebook timing, κ, soft target (audit §2.2); not decomposed |
| 34 | Blocking the path gives the VQ family the most informative plan of any arm, but its prior lags further behind | O (both seeds, secondary) | same, §3.3 | LAT40SG ORACLE 0.672 / 0.686 (C0 0.64; G-FLAT 0.52 / 0.50 PRIOR); posterior gain 4.1–4.3 nats; within-model gap 0.36 / 0.37; VALID-plan dependency gain D 1.2–1.4 (categorical ≈ 0) | The D-based account of the remaining gap is a hypothesis |
| 35 | Compact planning: does a short plan control motion or does the realizer rely on the context; short plans vs G-FLAT at matched calls | **P** (PPL-3 Phase 4 not run: budget) | `REPORT_PPL3.md` §6 | — | ≈ 1.5–2.3 GPU-h (compact + flatcalls) + 1.0–1.5 (short-plan coordination) to complete |
| 36 | On the blocked VQ plan, sampled code selection combined with a soft prior target raises sampled-plan precision and coverage | **S** (PPL-4 simple effect SS − AH S+, Holm within seed, both seeds) | `results/s3/ppl4/p4_analysis.json`, `study3/ppl4/REPORT_PPL4.md` §3 | precision +0.125 [0.099, 0.152] / +0.073 [0.048, 0.099]; COV / ceiling +0.055 / +0.053; identity failure −0.071 / −0.041 (U); 95% / 73% of R = C0 − AH | dev pools; κ fixed at 18.6; 7,500 steps |
| 37 | Either factor alone (code selection or soft target) explains the categorical-vs-VQ gap | **N at the preregistered magnitude** (Level A not met: main effects U, s41 below the 0.05 margin) | same, §3.1 | selection +0.070 / +0.047; target +0.056 / +0.027 (both Holm-significant at both seeds); interaction +0.068 / +0.028 (U) | R stays formally unresolved; not attributed to the STE or codebook timing |
| 38 | SS preserves the VQ plan's information (representation success) | **N** (Level B: ORACLE non-inferiority fails at s41) | same, §3.4 | ORACLE SS − AH −0.000 [−0.021, 0.021] / −0.037 [−0.058, −0.015]; within-model gap −0.126 / −0.110 | SS ORACLE 0.672 / 0.649 still ≥ C0's 0.642 / 0.639 (cross-tier, descriptive) |
| 39 | Any PPL-4 cell matches or exceeds G-FLAT and G-HIER | **N** (Level C not met for any cell) | same, §3.4 | SS − G-FLAT precision −0.084 / −0.117; SS − G-HIER −0.101 / −0.144; IDN +0.09–0.16 | No superiority claim |
| 40 | Under sampled selection the plan's information is carried by code neighborhoods; the soft target restores the prior's context use lost under a hard target | X (descriptive, both seeds) | same, §4 | VALID hit rate 0.07–0.08 vs 0.45–0.47; ORACLE 0.61–0.67; KL m0 SH 1.27 / 1.13, SS 1.85 / 1.58, AH 1.80 / 1.87 | Hypothesis-level mechanism; F2 code-identity statistics not comparable across selection modes |

## B. Limitations to state in the paper
1. **Synthetic, low-resolution domain:** two digits in 64×64, and the event law is known by construction. These are
   mechanism claims, not benchmark claims.
2. **Measurement:**
   - the strict event readout failed on generated samples;
   - the amended readout is continuous;
   - legality relies on ILL, precision and the strict readout;
   - the locator fails on low-contrast, noisy frames (validation: broad-class accuracy 0.23);
   - overlapping digits make position ill-defined.
3. **Post hoc design:** G-HIER s40 informed the amended measurement. The prospective evidence is G-HIER s41 and the
   comparators on fresh contexts.
4. **Seeds:** two generator seeds per arm; the exploratory arms (G-MASK, G-FLAT, G-NAIVE) have one seed and only dev2
   standard metrics (their evaluations hit the wall limit after the dev2 item).
5. **The A_ovr bundle is not isolated:** composition vs nested dropout vs per-level losses.
6. **Equal-step G-NOISE:** equal compute is not tested if G-NOISE-EC does not fit.
7. **Compute:** 12 GPU-hours per study, so effects are at small scale (5M-param tokenizers, a 240k-video generator).

## C. Claims we can currently make (draft wording)
- "A learned plan latent fails to be sampleable when its prior barely conditions on the context. Neither a dedicated prior
  on the fixed representation nor an explicit predictability (rate) penalty fixes this. A stochastic categorical posterior
  trained without prior-fitting gradients does: it closes 67–89% of the prior gap, the prior uses the context, and the plan
  controls future motion at least as much as a designed hierarchy. Nested dropout additionally ~~concentrates the plan in its
  first slot~~ **[E2] lets one or two slots carry a large share of a smaller plan, with an ordered first-slot advantage under the
  posterior plan**." (PPL-2, two seeds, dev pools; the causal ingredient within the posterior change is not yet isolated;
  PPL-3 Phase 2 tests the gradient-path part of it)
- "For a deterministic VQ plan latent, letting the prior-fitting loss reach the encoder through the straight-through
  path of visible plan tokens is harmful: blocking it raises sampled-plan precision by 0.09–0.10 and coverage by
  0.16–0.20, and doubles the plan's information about the future. A stochastic categorical plan is robust to the same
  path for precision and coverage, although it develops the same shortcut on visible plan tokens. The effect depends on
  the representation; about half of the categorical advantage remains with the path blocked." (PPL-3, two seeds,
  preregistered rule, dev pools)
- "The learned-plan generator remains 0.04–0.07 below no-plan and designed-plan baselines in precision; it matches the
  no-plan baseline in coverage." (PPL-2 P3–P6)
- "In a controlled environment with known future laws, replacing residual with override composition in a multiscale
  discrete tokenizer markedly improves coarse-to-fine generation (Study 2, replicated at an independent tokenizer seed and generator seed in Study 3)."
- "A strict discrete-event readout, though validated on reconstructions, cannot resolve generated futures. We report
  this failure and replace it with a continuous trajectory measure validated on synthetic generators of known
  coordination."
- "The coarse draw of a hierarchical generator determines 33–38% of the between-sample variance of future motion
  (κ_T, two seeds); a learned latent determines 26–33%."
- "Coordinating a future is not sufficient for generating a lawful one: a learned plan latent that coordinates as much
  as coarse codes is 0.35 less precise, and a latent-swap diagnostic shows that a perfect plan closes the gap, while realization order
  does not affect it." (exploratory follow-up; two seeds)
- "On a deterministic VQ plan latent with the prior-fitting path blocked, training with sampled code selection and a soft
  prior target raises sampled-plan precision by 0.07–0.13 and coverage by 0.05, recovering 73–95% of the gap to a
  stochastic categorical plan. Neither change alone does so at the prespecified magnitude, and the combination costs some
  posterior-plan information at one of two seeds. All learned-plan generators remain below the no-plan and designed-plan
  baselines (precision −0.08 to −0.14)." (PPL-4, two seeds, preregistered rule, dev pools)
