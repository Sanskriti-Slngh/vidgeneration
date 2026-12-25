# Study 1 report: hierarchical learned-query tokens for next-concept video generation

Exploratory, one seed, dev pool only (the final evaluation pool stays sealed). Preregistration: `prereg/S1.md` (sha256 in PROGRESS.md; §7–§9 record the reviewer decisions). All numbers: `results/s1/summary.json`, `results/s1/tokdiag_<arm>.json`, `results/s1/probes_<arm>.json`, `results/s1/posthoc_decoder_robustness.json`. GPU ledger: `results/gpu_ledger.json`.

## 0. Status of the preregistered stages and gates

| item | outcome |
|---|---|
| E0 overfit gate | **FAIL** (C 29.68 dB on pair members vs 30 dB); reviewer-approved exploratory continuation (§7) |
| S1a tokenizers A, B, C, D | trained, 400k single-video FLOP equivalents each |
| D-TECH technical gate | **FAIL**: 86.2% of C's held-out single-intervention pairs degenerate (> 50%). Reviewer decision: continue as exploratory, no retraining or redesign (§9) |
| S1b generators A, B, C, D | trained, 480k videos each; checkpoints 120k / 240k / 480k |
| S1b evaluation | complete for all arms, all samplers, checkpoints, held-out pairs, edits, corrective information, plus the requested ceiling / budget items |
| probes (information terms) | complete for A, B, C, D (§8); the H-EF signature rule is met mechanically but is an estimator artifact; H-EF not promoted |
| A0 (forward-only generator) | not run: the reviewer excluded new training arms (§9) |
| GPU ledger | **13.93 h of 16** (union of all study-1 job intervals, E0 included; crashed / failed / redone attempts and the reorder included) |

## 1. Headline results

1. **The learned-query tokenizer (B) organizes information progressively and reconstructs far better than the residual multiscale tokenizer (A) at the same 340 codes**: 26.3 vs 22.0 dB; B's first 84 tokens (levels 0–2) reach 22.1 dB, A's full 340 tokens 22.0 dB.
2. **This translates into better generation.** B vs A at forward s = 2 meets the preregistered promotion rule (H-Q): illegal-motion rate 0.36 vs 0.66, coverage / ceiling 0.86 vs 0.68, determined-frame error 1.64 vs 2.74 px, FVD 139 vs 223; identity failures inconclusive (0.47 vs 0.49). **B generating only its first 84 tokens (6 passes) beats A generating all 340** on ILL, COV, DET and FVD (worse on IDN).
3. **B's generation advantage is larger than its reconstruction advantage.** The gap between each generator and its own tokenizer's reconstruction ceiling is significantly smaller for B (ILL gap 0.34 vs 0.61; DET gap 0.69 vs 1.50 px; CIs exclude 0), although B's codes are *harder* to predict per token (1,359 vs 1,207 nats per video).
4. **The swap / pair objective (C, D) failed at the tokenizer level (D-TECH) and is catastrophic for generation.** C and D reconstruct nearly as well as B (25.4 / 25.1 dB) but their generators produce illegal motion in 97–98% of videos. A post-hoc test locates the cause in the decoder: the pair objective made it turn inconsistent token sets into blur (5% random code errors: ILL 0.54 C / 0.74 D vs 0.04 B / 0.07 A).
5. **Upward revision (finer → coarser feedback) gives no benefit over compute-matched blind revision** in any arm, and corrective information is negative in every arm (H-R not supported).
6. **More decoding passes do not help** (fwd s = 1, 2, 4 equal within noise in every arm); the generators were still improving at 480k videos.

## 2. Tokenizers (S1a)

| | A residual | B learned queries | C = B + swap (single interventions) | D = B + swap (redrawn partners) |
|---|---|---|---|---|
| parameters | 5.18 M | 7.43 M | 7.43 M | 7.43 M |
| PSNR from L0 / L0–1 / L0–2 / all (dev) | 15.2 / 15.9 / 18.7 / 22.0 | 16.1 / 18.4 / 22.1 / **26.3** | 15.9 / 17.9 / 20.8 / 25.4 | 15.9 / 17.8 / 20.7 / 25.1 |
| all levels, held-out digit-class pairs | 21.9 | 26.1 | 25.2 | 24.9 |
| held-out pair members | 21.97 | 26.28 | 25.40 | — |
| rFVD (reconstructions, dev) | 118.9 | **64.7** | 74.4 | 75.2 |
| codes used per level (of 1,024) | 908 / 996 / 1,024 / 1,024 | 1,023 / 1,024 / 1,024 / 1,024 | 1,021 / 1,024 / 1,024 / 1,024 | similar |
| swap: changed-object accuracy / unaffected preserved / joint | — | 0.42 / 0.82 / 0.38 | **0.08 / 0.79 / 0.06** | 0.10 / 0.52 / 0.06 |
| share of held-out pairs degenerate | — | 0.72 | **0.86** (gate 0.5) | 0.81 |
| composition error (px; no edit / floor) | — | 3.21 (5.81 / 0.94) | 6.26 (5.88 / 1.02) | 6.11 |

Figures: `fig_partial_<arm>.png`, `fig_partial_cross_arm_{0,3}.png` (L0, L0–1, L0–2, all, under the original), `fig_swap_<arm>.png`; curves `curve_tok_*.png` (PSNR per level, usage per level, perplexity, held-out pairs).

- **Progressive organization (B).** Every level adds 2.2–4.2 dB; L0 decodes to positioned blobs, L0–1 to rough digits, L0–2 to sharp digits. A's first two levels add almost nothing (+0.7 dB) and its quality arrives in levels 2–3.
- **C's reconstruction deficit persists on held-out data** (−0.9 dB vs B on dev, held-out classes and held-out pairs alike): it is a cost of the pair objective, not a held-out effect.
- **Swap training made swaps worse than none.** The untrained B swap moves the changed digit correctly in 42% of pairs; C's in 8%. C's swapped videos keep the frames before the redrawn bounce and the other digit, then blur the changed digit between a's and b's paths. The training loss reached BCE ≈ 0.07, which corresponds to ≈ 21 dB: the objective plateaued at a hedged blur. Train/eval mismatch was ruled out (`results/s1/dtech_swap_gap.json`).
- **Where interventions land.** In B, 79% of a single intervention's representation change is in level 3 and ~5% in levels 0–1. The coarse levels do not carry events; they carry layout.

### Spatial initialization (reviewer question)

Area-pooled features on A's grid enter every forward pass of B, C and D. Influence of one replaced code (32 dev videos × 340 tokens × 4 replacements):

| share of a token's influence inside its initialization cell (chance = cell volume) | L0 (25%) | L1 (6.3%) | L2 (1.6%) | L3 (0.39%) |
|---|---|---|---|---|
| A | 0.35 | 0.13 | 0.069 | 0.019 |
| B | 0.43 | 0.13 | 0.087 | 0.044 |
| C | 0.37 | 0.11 | 0.095 | 0.044 |

Inside the cell's frames (chance 25% for L2–3): B 0.61 / 0.67. **The queries stay partly local** (L3 influence 11× above chance in space, 2.7× in time) **but most influence lies outside the initialization cell**, so they are not strictly spatial tokens. In C and D the pair objective concentrated the representation change of an intervention in tokens covering the changed pixels (82% / 89% vs B 52%), i.e. **more** spatial, not more event-like. In C and D an individual coarse code has almost no effect under full decoding (L0–1 influence area ≈ 0): fine tokens override them.

## 3. Generation (S1b): reconstruction versus generation

Forward sampler s = 2 (8 passes), 2,048 dev contexts (COV: 256 contexts × 16 samples). Ceiling = the arm's tokenizer reconstructing the true future (and 16 simulator futures for COV); floor = simulator videos through the same detector.

| | ILL ↓ | IDN ↓ | DET px ↓ | COV / ceiling ↑ | FVD ↓ |
|---|---|---|---|---|---|
| simulator (metric floor) | 0.018 | 0.008 | 0.85 | 0.97 | 0 |
| A ceiling / **generator** | 0.057 / **0.664** | 0.017 / **0.493** | 1.25 / **2.74** | 0.944 / **0.676** | 119 / **223** |
| B ceiling / **generator** | 0.023 / **0.360** | 0.007 / **0.473** | 0.95 / **1.64** | 0.965 / **0.861** | 65 / **139** |
| C ceiling / **generator** | 0.028 / **0.966** | 0.012 / **0.702** | 0.97 / **3.34** | 0.952 / **0.149** | 74 / **342** |
| D ceiling / **generator** | 0.034 / **0.981** | 0.012 / **0.858** | 0.99 / **4.68** | 0.952 / **0.105** | 75 / **386** |

Preregistered comparisons (paired context bootstrap, 10,000 resamples; improvement oriented so positive = first arm better; ILL / IDN / DET relative, COV/ceiling absolute):

| comparison | ILL | IDN | COV/c | DET | promotion rule |
|---|---|---|---|---|---|
| **B vs A (H-Q)** | +0.46 [0.42, 0.50] supported | +0.05 [−0.01, 0.10] inconclusive | +0.19 [0.16, 0.21] supported | +0.40 [0.37, 0.43] supported | **met** |
| C vs B (H-EF) | −1.68 harmful | −0.46 harmful | −0.71 harmful | −1.04 harmful | not met |
| C vs D (H-EF) | +0.016 equivalent | +0.18 supported | +0.044 supported | +0.29 supported | met on the rule; signature §8; **not promotable** (D-TECH FAIL; both arms fail generation) |
| C vs A | harmful on all four | | | | not met |
| D vs B | harmful on all four | | | | not met |

**Tokenizer-adjusted comparison** (per-context generator − own ceiling; secondary). B vs A: the gap is smaller for B on ILL (0.34 vs 0.61; difference 0.27 [0.24, 0.30]), COV (−0.07 vs −0.18) and DET (0.69 vs 1.50 px); IDN equal. So **B's generative advantage is not just its better reconstruction**: even relative to its own ceiling, B's generator loses less. C and D lose far more than B relative to nearly the same ceiling.

## 4. Token budget and decoding passes

Generation at budget g = the fwd2 samples decoded from levels ≤ g (the forward sampler never shows finer levels to coarser ones, so this is a generation with 4 / 20 / 84 tokens and 2 / 4 / 6 passes), next to the tokenizer's reconstruction at the same budget.

| tokens | A gen ILL / DET / COVc / FVD | A recon ILL / FVD | B gen ILL / DET / COVc / FVD | B recon ILL / FVD |
|---|---|---|---|---|
| 4 | 1.00 / 11.2 / 0.00 / 1377 | 1.00 / 1382 | 1.00 / 11.3 / 0.01 / 940 | 1.00 / 955 |
| 20 | 1.00 / 10.8 / 0.00 / 1095 | 1.00 / 1008 | 0.99 / 8.5 / 0.09 / 413 | 0.91 / 371 |
| 84 | 0.98 / 7.7 / 0.09 / 424 | 0.86 / 334 | **0.52 / 2.13 / 0.80 / 137** | 0.04 / 127 |
| 340 | 0.66 / 2.74 / 0.68 / 223 | 0.06 / 119 | 0.36 / 1.64 / 0.86 / 139 | 0.02 / 65 |

| tokens | C gen ILL / COVc / FVD | D gen ILL / COVc / FVD |
|---|---|---|
| 84 | 0.68 / 0.68 / 203 | 0.67 / 0.65 / 206 |
| 340 | 0.97 / 0.15 / 342 | 0.98 / 0.11 / 386 |

- **B at 84 tokens vs A at 340 tokens**: ILL +0.22 [0.18, 0.26], COV/c +0.12, DET +0.22 (supported), IDN −0.09 (harmful), FVD 137 vs 223. B at 84 tokens is close to B at 340 on FVD (137 vs 139): its fourth level adds detail the detector-based metrics value (ILL 0.52 → 0.36) but not FVD.
- At every budget B ≥ A (equivalent at 4 tokens, better from 20 tokens on).
- **C and D generate better at 84 tokens than at 340** (ILL 0.68 vs 0.97): generating their fine level destroys the video. At 84 tokens they match A at 340 on ILL and COV, i.e. the pair objective's damage is concentrated in the fine level (where the swap change mass also sits).
- **Passes**: fwd1 / fwd2 / fwd4 (4 / 8 / 16 passes): ILL A 0.660 / 0.664 / 0.674, B 0.341 / 0.360 / 0.371; COV/c flat. More within-level passes do not help (the opposite trend is within noise). Parallel generation of a whole level in one pass costs nothing measurable here.

## 5. Predictability of the representations

| | validation CE per token, levels 0 / 1 / 2 / 3 (nats; uniform = 6.93) | any-order CE (r = 0.5) | forward nats per video |
|---|---|---|---|
| A | 4.30 / 3.51 / 3.30 / 3.60 | 3.51 | 1,207 |
| B | 5.16 / 3.94 / 3.97 / 3.99 | 4.14 | 1,359 |
| C | 4.97 / 4.04 / 3.86 / 4.36 | 4.34 | 1,447 |
| D | 4.93 / 4.04 / 3.81 / 4.06 | 4.07 | 1,367 |

**B's codes are harder to predict** (+152 nats per video, largest at level 0), yet B generates far better and loses less relative to its ceiling. Per-token cross-entropy is therefore not the right measure of "easy to generate from": what matters is how much a prediction error costs after decoding. The post-hoc robustness test (§6) supports this: B's decoder degrades least under random code errors (5%: ILL 0.04, A 0.07), C/D's most. D's codes are about as predictable as B's (any-order CE 4.07 vs 4.14), and D still fails: predictability did not decide generation quality.

## 6. Why C and D fail at generation (post-hoc, not preregistered)

`runs/s1/decoder_robustness.py` → `results/s1/posthoc_decoder_robustness.json`: dev videos 0–511, a share r of the true codes replaced by random codes (same positions for every arm), decoded.

| r | A ILL / sharpness | B ILL / sharpness | C ILL / sharpness | D ILL / sharpness |
|---|---|---|---|---|
| 0 | 0.06 / 1.00 | 0.02 / 1.00 | 0.04 / 1.00 | 0.05 / 1.00 |
| 5% | 0.07 / 0.98 | 0.04 / 0.99 | **0.54 / 0.83** | **0.74 / 0.67** |
| 10% | 0.09 / 0.96 | 0.07 / 0.97 | 0.85 / 0.68 | 0.94 / 0.51 |
| 20% | 0.19 / 0.92 | 0.12 / 0.94 | 0.98 / 0.47 | 0.99 / 0.36 |

The pair objective trains the decoder on token sets mixed from two videos (midpoints and swaps). It learned to answer such inconsistent sets with blurred digits (as in its swaps), and any generator sample is somewhat inconsistent. This is a **training-objective** effect (B, C and D share the architecture). C (single-intervention partners) is less fragile than D (redrawn partners), which is why C beats D on IDN, COV and DET; neither is usable.

**Does C improve any generation outcome?** Only relative to D. Against B or A it is harmful on every primary metric, at 340 tokens and at 84 tokens (C 84 tokens ILL 0.68 vs B 0.52), held-out pairs included; in the coupled edits (M7) C's EFF is 0.05 vs B 0.57.

## 7. Upward feedback (H-R) and coupled edits

f2c16 (fine-to-coarse revision) vs blind16 (the same 16 passes, revision without upward information), per arm:

| arm | ILL | IDN | COV/c | DET | corrective information (nats, 95% CI) |
|---|---|---|---|---|---|
| A | equivalent | inconclusive | inconclusive | equivalent | −0.14 [−0.26, −0.05] |
| B | inconclusive | **harmful** (−0.11) | equivalent | **harmful** (−0.05) | −0.11 [−0.17, −0.05] |
| C | equivalent | harmful | harmful | harmful | −0.19 [−0.24, −0.13] |
| D | equivalent | harmful | harmful | harmful | −0.19 [−0.26, −0.11] |

**H-R is not supported in any arm.** Revising coarse codes after seeing the finer draft does not beat blind revision at equal compute, and the corrective information is negative everywhere: with the finer draft visible, the generator's coarse revisions move *away* from the oracle codes (on contexts whose future is determined). rand16 and f2cb1_16 behave like f2c16; fwd2_f2c8 (8 forward + 8 revision passes) is slightly worse than plain fwd2 (B: IDN 0.494 vs 0.473, FVD 156 vs 139). FVD agrees (B: f2c16 160 vs blind16 133).

Coupled edits (512 single-intervention pairs, Gumbel-coupled sampling; EFF = edited sample follows b after the draw): A 0.47, **B 0.57**, C 0.05, D 0.02 (oracle 0.90); LOC-o (change of the other digit) A 3.74, **B 2.59**, C 5.54, D 6.09 px.

## 8. Information probes and the H-EF signature

Probes (`results/s1/probes_<arm>.json`; one 2-layer probe per arm trained on 200k videos of its codes, plus a null probe on position-permuted codes; estimates in nats, evaluated on dev contexts 0–255):

| arm | TC per level 0 / 1 / 2 / 3 | R_g (nats per video of finer levels given levels ≤ g), g = 0 / 1 / 2 | I_within − null, levels 1–3 | I_up − null, levels 1–3 |
|---|---|---|---|---|
| A | 0.00 / 0.18 / 1.74 / 5.26 | 1,747 / 1,656 / 1,314 | 0.03 / 0.04 / −0.20 | −0.07 / −0.15 / 0.00 |
| B | 0.00 / −0.01 / −0.26 / 3.40 | 1,937 / 1,831 / 1,424 | 0.00 / −0.01 / 0.01 | −0.04 / 0.00 / 0.00 |
| C | 0.00 / −0.31 / −0.53 / −0.85 | 2,003 / 1,906 / 1,525 | −0.10 / −0.04 / −0.03 | 0.01 / −0.01 / 0.00 |
| D | 0.00 / 0.00 / −0.26 / −1.74 | 1,920 / 1,816 / 1,435 | 0.00 / −0.05 / −0.25 | −0.06 / 0.02 / 0.00 |

**H-EF mechanism signature (preregistered: C's R_1 or TC_1 lower than D's with a CI excluding 0).** C − D: R_1 +90.1 [86.2, 93.9] (higher, not lower); TC_1 −0.315 [−0.396, −0.235] (lower). The rule is therefore met mechanically through TC_1, and with it `promote_with_signature` for C vs D. **It is not a valid signature:** total correlation is non-negative by definition, and C's and D's TC estimates are negative at levels 1–3, so the C − D difference measures the small probe's estimation bias, not structure in the codes. Together with D-TECH FAIL (preserved) and both arms' generation failure (§3, §6), **H-EF is not promoted**. C vs B: same pattern (TC_1 −0.31, R_1 +75), and C vs B fails the promotion rule anyway (harmful on all four metrics).

Other probe readouts: I_within and I_up are within ±0.25 nats of the null in every arm, i.e. the small probe finds no measurable within-level or upward dependence beyond what the null probe produces; only A shows clearly positive TC at the fine levels (1.74 / 5.26). R_g is lowest for A and highest for C, in line with the per-token CE of the full generators (§5). Given the negative TC estimates, the probe numbers should be read as weak evidence only.

## 9. Architecture versus training objective

- **B vs A is an architecture comparison with several simultaneous differences**: convolutional residual quantizer (codes refine a shared latent; stochastic depth 0.5 on finer levels) vs a transformer tokenizer with learned queries cross-attending to the encoder (separate tokens per level, causal across levels), cosine-normalized group codebooks with dead-code restarts, nested dropout, spatially initialized queries; and 7.43 M vs 5.18 M tokenizer parameters (+43%). Generator, code count (340), vocabulary (1,024), training budget, data and evaluation are identical. **Study 1 cannot attribute B's advantage to any single one of these differences**; the decoder-robustness result suggests the decoder's tolerance to code errors is part of it.
- **B vs C vs D is a training-objective comparison** (identical architecture, compute-matched tokenizer training; C and D spend half of it on pairs). Here the effect is unambiguous and negative: the swap / pair objective costs ~1 dB of reconstruction, fails the localization gate, and makes the decoder fragile, which destroys generation.
- **Revision vs blind revision** is a sampler comparison on fixed models: no benefit from upward information.

## 10. Limitations

- One seed, dev pool only, exploratory; promotion means "worth confirming", not established. The final pool is sealed and untouched.
- E0 overfit gate and D-TECH both FAIL as preregistered; study 1 continued by reviewer decision.
- Generators were still improving at 480k videos (ILL 120k → 240k → 480k: A 0.97 → 0.83 → 0.66, B 0.69 → 0.48 → 0.36): absolute levels are far from converged; the B–A ordering held at every checkpoint.
- Metric floor on dev: the detector flags 2.9% of true dev videos as illegal (1.56% on metric_cal); `sim_truth` gives 1.8% on contexts 0–2047 at the summary level.
- `swap_select` collapse_flag fires spuriously when both typical sets are empty (Jaccard of two empty sets = 1); no dump token exists (max load 0.20).
- Probe estimates are from a small probe and are noisy (I_up / I_within near the null); only between-arm differences would be interpretable.
- §6 (decoder robustness) and the budget / predictability readouts are post-hoc or secondary, not preregistered criteria.
- A0 not run (no AO-vs-forward-only training comparison).

## 11. Novelty of the complete architecture (assessment)

From prior knowledge, without a fresh literature search in this session; it should be checked against current work before any claim.

| component of this pipeline | closest prior pipelines | status after study 1 |
|---|---|---|
| learned-query 1D tokens for video, ordered coarse-to-fine by nested dropout | TiTok-style 1D learned-query tokenizers; FlexTok / One-D-Piece-style nested (tail-drop) ordering for images; learned-query video tokenizers (e.g. LARP) | close precedents exist for each ingredient. What study 1 adds is a controlled comparison against a residual multiscale (VAR / MAGVIT-style) tokenizer **inside the same video generator**, showing a large generative gain and that B's first 84 tokens beat the residual tokenizer's 340. The specific combination (level-causal learned queries with spatial initialization on a multiscale grid, group codebooks) appears new in its details, not in kind |
| parallel next-level ("next-concept") generation, coarse to fine, any-order masked generator | VAR (next-scale prediction), MaskGIT / MAGVIT (parallel masked decoding) | the generation scheme is a known family; study 1 shows that within-level parallelism costs nothing here (1 vs 4 passes per level equal) |
| internal bidirectional interaction between levels (upward revision) | token-revision / critic samplers (e.g. Token-Critic), predictor-corrector discrete samplers | **not supported**: no gain over blind revision, negative corrective information. This component currently contributes nothing that would distinguish the pipeline |
| intervention-localized tokens via swap consistency | weakly supervised disentanglement with paired data (Locatello et al. 2020) applied to video tokens | **failed** (D-TECH) and harmful to generation |
| adaptive depth / compute | tail-drop / adaptive-length tokenizers (FlexTok, ElasticTok-style) | not built; the budget result (84 tokens ≈ 340 on FVD for B) supports it as the next stage |

**Assessment.** The complete architecture as specified (hierarchical learned discrete tokens + parallel next-level generation + upward revision + intervention-localized tokens) is not established as a novel *working* pipeline: two of its four distinguishing components failed. What study 1 supports is narrower and solid within its limits: **a hierarchical learned-query video tokenizer makes coarse-to-fine parallel generation substantially better than a residual multiscale tokenizer at equal tokens, and lets generation stop at a quarter of the tokens**, with decoder robustness to code errors as a plausible mechanism. The contribution should not be reduced to intervention training or revision, and on this evidence it cannot rest on them either.

## 12. Recommended next architectural stage (not launched)

1. **Keep B's tokenizer as the representational foundation** and find out which of its differences from A carries the gain, with single-difference ablations (residual vs separate tokens, nested dropout vs stochastic depth, spatial initialization on/off, parameter-matched). This turns H-Q from an architecture bundle into an attributable result.
2. **Make decoder robustness an explicit design target**: the generation gap tracks the decoder's tolerance to inconsistent codes. Candidates: train the decoder on generator-like code noise (or on generator samples), or a code-consistency correction step before decoding. Measure with the robustness curve of §6.
3. **Drop the swap / pair objective in its current form.** Intervention localization should be pursued, if at all, without training the decoder on mixed token sets (for example, as a probe-level or generator-level objective that leaves the decoder untouched).
4. **Upward revision as implemented does not help**; before investing in bidirectional level interaction, test it where the coarse draft is demonstrably wrong and the fine draft carries the evidence (corrective information must first become positive).
5. **Adaptive depth is supported by the budget results**: B's 84-token generations match its 340-token FVD and beat A's 340-token generations, so stopping after level 2 for many contexts is a realistic compute saving; a learned stopping rule is a natural follow-on once (1) and (2) are settled.
6. Longer generator training (the curves had not flattened) before any confirmatory run.
