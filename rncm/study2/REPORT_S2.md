# R-NCM Study 2: exploratory 12 GPU-hour stage, final report

**Provenance.**
- Preregistration: `rncm/prereg/S2.md`, commit 892bd6e, committed before any Study 2 experiment.
- Every preregistered verdict is produced by `study2/s2_analyze.py` → `results/s2/analysis.json`, which applies the
  written rules mechanically. No threshold was changed after a result was seen.
- Sections marked **POST HOC** were added at the reviewer's request after the interim results. They come from
  `study2/audit/posthoc_s2.py` → `results/s2/posthoc.json`, use only saved measurements and revise no preregistered
  verdict.
- Study 1's final pool and Study 2's confirm2 pool stayed sealed.

**How to read this report.**
- §§1–7 are observed results.
- §8 is interpretation.
- §9 answers the ten questions.
- §10 lists what is missing.
- Numbers are paired context-bootstrap estimates (10,000 resamples). [a, b] is a 95% CI; "Holm CI" means the
  Holm-adjusted interval of a preregistered family.
- Unless stated otherwise, legality (ILL) and identity (IDN) are failure rates (lower is better). DET is the position
  error in px on det2 contexts, whose future is unique. COV is coverage of simulator futures divided by the tokenizer
  ceiling.

Figures: `results/s2/figs/` (§11).

---------------------------------------------------------------------------------------------------------------------
## 0. What was run

| item (prereg priority) | status |
|---|---|
| 1 S2-0 tests, resume checks, profiling, smoke runs; H0 metric validity | done |
| 2 D1 full on Study 1 A and B; D1-core on every 240k generator | done |
| 3 B_flat tokenizer + generator; B_fine generator; references A_ref240, B_ref240 | done |
| 4 A_att (parameter-matched residual) tokenizer + generator | done; the **generator failed** (§3.4) |
| 5 A_T tokenizer + generator | done |
| 6 A_ovr and B_res tokenizers + generators | done; the **B_res generator failed** (§3.4) |
| 7 H9 pair and CI_fine on Study 1 A and B; H6 | done |
| 8 B_ctxA (context-encoder control) | done |
| §1.1 B_ref240 seed 41 | **not run**: the budget gate (fixed at 00:40 before its decision point) showed it could not finish under the cap |
| 9 decoder adaptation | **not run**: requires ≥ 1.0 h left after seed 41 |

Compute: §7.

---------------------------------------------------------------------------------------------------------------------
## 1. Metric validity (H0)

Result on mcal2, 512 videos, with the criteria of prereg §6:
- **False alarms: pass.** ILL and IDN false alarms stay within 10% for every appearance-only degradation with sharpness
  ratio ≥ 0.35. The largest is +1.6 pp (ILL, blur σ 1.0).
- **Outside the valid range.** Blur σ ≥ 1.5 has sharpness ≤ 0.30 and saturates both metrics.
- **Detection fails on three faults:**
  - ILL misses 59% of single-frame 8 px jumps and 97% of frozen frames;
  - IDN detects swaps (92%) but misses 84% of α = 0.8 glyph morphs.
- **Consequence:** ILL measures *sustained* motion legality, not isolated single-frame faults, and IDN equivalence does
  not exclude gradual morphing. DET and jerk are reported alongside them.

Every sample set in this report has sharpness ≥ 0.35, except the 84-token prefix readouts of A_ref240, A_T and A_att
(0.30, 0.41, 0.48). The 0.30 one is uninterpretable on ILL / IDN.

---------------------------------------------------------------------------------------------------------------------
## 2. Coarse-level dependence (D1)

### 2.1 Design
- **Intervention.** Levels ≤ k of the controlled draft are replaced *before* the dependent levels are generated.
  Context, Gumbel noise, mask order and weights are held fixed.
- **Cases:**
  - C1: replace the coarse levels after the fine levels exist; no regeneration.
  - C2: regenerate level k + 1 only.
  - C3: regenerate every dependent level.
  - C3g: C3, then decode with the draft's own coarse codes.
- **Pools:**
  - det2: 512 contexts with a unique future.
  - dev2: 2,048 contexts.
    - Plan following uses the 2,002 free contexts against an alternative valid future drawn by the simulator
      (**ORACLE-sim**).
    - COV uses contexts 0–255 × 16 samples.

### 2.2 Preregistered primary family
Holm over {U, M, Rnd} × {A, B}, at k = 1, on det2 DET, in px. MES = 10% of DET_gen.

| arm | DET_gen | U = gen − oracle | M = masked − gen | Rnd = random − gen |
|---|---|---|---|---|
| Study 1 A | 2.59 | **+0.66** [0.54, 0.79] supported | −0.18 [−0.25, −0.11] equivalent | **+1.29** [1.11, 1.47] supported |
| Study 1 B | 1.70 | **+0.21** [0.14, 0.30] supported | −0.09 [−0.14, −0.04] equivalent | **+0.63** [0.53, 0.74] supported |

D1-core on the 240k generators (each its own family; MES as above):

| arm | DET_gen | U | M | Rnd | PFR (C3) | CF | H label | mechanism label |
|---|---|---|---|---|---|---|---|---|
| A_ref240 | 3.52 | +1.01 supported | −0.10 equivalent | +1.52 supported | 0.31 | 0.40 | mixed | USE-NO-COMPENSATE |
| B_ref240 | 2.05 | +0.16 inconclusive | −0.06 equivalent | +0.20 inconclusive | 0.23 | 0.95 | **H-C** influential but redundant | MIXED |
| B_flat | 2.91 | equivalent | equivalent | supported | 0.08 | 0.88 | **H-B** fine ignores coarse | IGNORE |
| A_ovr | 2.21 | +0.39 [0.31, 0.49] supported | −0.17 [−0.23, −0.11] inconclusive | +0.49 supported | 0.65 | 0.70 | mixed | MIXED |
| B_ctxA | 2.41 | +0.15 equivalent | −0.02 equivalent | +0.16 equivalent | 0.14 | 0.96 | **H-B** fine ignores coarse | IGNORE |
| A_T † | 7.04 | +4.57 supported | −0.04 equivalent | +4.22 supported | 0.60 | 0.08 | mixed | USE-NO-COMPENSATE |
| A_att † | 9.80 | +7.20 supported | −0.03 equivalent | +3.63 supported | 0.81 | 0.00 | mixed | USE-NO-COMPENSATE |
| B_res † | 6.00 | +4.06 supported | −0.01 equivalent | +3.52 supported | 0.78 | 0.18 | mixed | USE-NO-COMPENSATE |

† These generators are near failure (DET_gen 6–10 px against ≈ 2 px for working arms; §3.4). Their large U and Rnd mean that
the oracle coarse codes rescue a generator whose own samples are poor. That is not evidence of useful planning.

**Labels for the Study 1 checkpoints:**
- A: H "mixed" (U and Rnd supported, M equivalent, so neither H-A, H-B nor H-C); mechanism **USE-NO-COMPENSATE**.
- B: H "mixed"; mechanism **USE-AND-COMPENSATE**.

**H-D** (B only): M equivalent for B_ref240 ∧ B_ref240 better than B_fine → **supported by rule**. See the null-plan caveat
in §3.3.

These verdicts are final and are not revised below.

### 2.3 Plan following (verification requested by the reviewer)
Study 1 B, dev2 free contexts (n = 2,002). The share of samples within ε = 4.361 px of the alternative future:

| condition | share | meaning |
|---|---|---|
| PF_gen (own coarse, no intervention) | 0.164 | chance agreement of B's own samples with the alternative future |
| altvalid C1 (coarse swapped after the fine levels exist, no regeneration) | 0.176 | decoding is essentially unchanged by the coarse codes |
| altvalid C3 (fine levels regenerated under the alternative coarse codes) | 0.828 | the fine levels follow the supplied plan |
| altvalid C3g (as C3, decoded with the draft's *own* coarse codes) | 0.813 | the plan's effect is carried by the regenerated fine codes |
| PF_ceil (tokenizer reconstruction of the alternative future) | 0.982 | ceiling |

PFR(C3) = (0.828 − 0.164) / (0.982 − 0.164) = 0.81 [0.79, 0.83]. The 1,646 contexts whose alternative future is > ε from
the recorded one give 0.80. All values were verified against `analysis.json`.

**Explanation.**
- B's decoder is almost insensitive to the coarse codes once the fine level is fixed.
  - C1 changes nothing.
  - In the H6 substitution table, random G0–G2 codes leave the decode at 30–40 dB PSNR to the clean decode.
  - Random G3 codes drop it to 14 dB.
- The coarse codes act **during generation**: the fine level written after them follows them (C3), and keeps following
  them even when decoded with different coarse codes (C3g).
- Study 1 A follows the plan less: PFR C3 0.64, C3g 0.42, C1 0.06. Its residual decoder also adds the coarse codes
  directly, so decoding with the draft's coarse codes (C3g) pulls the trajectory back.

**Three separate questions (post hoc framing; numbers from the preregistered measurements):**

| question | evidence | Study 1 B | Study 1 A |
|---|---|---|---|
| (i) Can it follow a supplied plan? | PFR C3 | strongly (0.81) | moderately (0.64) |
| (ii) Does it generate a useful plan itself? | Oracle coarse lowers DET by U; own-plan COV is high | U = 0.21 px (12% of DET_gen); COV 0.85 | U = 0.66 px (25% of DET_gen) |
| (iii) Is a plan necessary? | M (deterministic position) | no: equivalent, −0.09 px | no: equivalent, −0.18 px |

For (iii), §2.4 shows the answer differs for stochastic coverage.

The 240k references follow plans much less (PFR: A_ref240 0.31, B_ref240 0.23). Plan following therefore grows with
training, or differs with seed / data stream; the two are confounded (Study 1 generators: 480k videos, another seed and
stream).

### 2.4 POST HOC, EXPLORATORY: coarse levels and uncertainty
The reviewer noted that masking the coarse prefix leaves deterministic accuracy unchanged but lowers coverage. All
reviewer-quoted values are verified. COV / ceiling for gen vs masked:
- Study 1 A: 0.624 vs 0.397.
- Study 1 B: 0.852 vs 0.640.
- A_ref240: 0.391 vs 0.273.
- B_ref240: 0.697 vs 0.560.
- B's spread ratio drops from 0.872 to 0.537.

Paired intervals are over contexts. COV readouts use contexts 0–255 × 16 samples (n = 249 with a defined ceiling). Single
samples use dev2 (n = 2,048; IDN on the determinable subset). DET uses det2 (n = 512). Differences are condition − gen.

**Deterministic accuracy vs stochastic quality, k = 1, case C3:**

| arm | condition | ΔDET (det2) | ΔCOV/ceiling | Δspread ratio | Δprecision | ΔILL (16 samples) | ΔILL (single) | ΔIDN (single) | Δmotion | Δsharpness |
|---|---|---|---|---|---|---|---|---|---|---|
| Study 1 B | masked | −0.09 [−0.14, −0.04] | **−0.21** [−0.24, −0.19] | **−0.34** [−0.35, −0.32] | −0.01 [−0.03, 0.01] | +0.06 [0.03, 0.08] | +0.06 [0.04, 0.09] | **+0.14** [0.11, 0.16] | −0.067 [−0.073, −0.061] | −0.038 |
| Study 1 B | random | +0.63 | −0.14 [−0.16, −0.12] | −0.00 [−0.02, 0.02] | **−0.13** [−0.15, −0.11] | +0.19 | +0.19 | +0.17 | +0.009 | +0.012 |
| Study 1 B | other | +0.74 | −0.26 | −0.04 | −0.21 | +0.23 | +0.24 | +0.11 | +0.012 | +0.005 |
| Study 1 A | masked | −0.18 [−0.23, −0.12] | **−0.23** [−0.25, −0.20] | **−0.22** [−0.23, −0.20] | **−0.11** [−0.13, −0.09] | +0.12 [0.10, 0.14] | +0.11 [0.09, 0.13] | +0.05 [0.02, 0.08] | −0.015 | −0.026 |
| Study 1 A | random | +1.29 | −0.25 | +0.09 | −0.29 | +0.22 | +0.22 | +0.29 | +0.060 | +0.025 |
| B_ref240 | masked | −0.06 [−0.10, −0.03] | **−0.14** [−0.16, −0.12] | **−0.17** [−0.19, −0.16] | −0.02 [−0.04, −0.01] | +0.03 [0.01, 0.05] | +0.04 [0.01, 0.06] | −0.01 [−0.03, 0.01] | −0.019 | −0.017 |
| B_ref240 | random | +0.20 | −0.04 | −0.01 | −0.04 | +0.06 | +0.07 | +0.07 | +0.004 | +0.005 |
| A_ref240 | masked | −0.10 | −0.12 [−0.14, −0.10] | −0.19 | −0.05 | +0.03 | +0.04 | −0.03 | −0.004 | −0.016 |
| A_ovr | masked | −0.17 [−0.23, −0.11] | **−0.18** [−0.20, −0.15] | **−0.29** [−0.31, −0.28] | +0.01 [−0.01, 0.03] | +0.04 [0.02, 0.07] | | | | |
| A_ovr | random | +0.49 | −0.15 | −0.01 | −0.11 | +0.14 | | | | |
| B_ctxA | masked | −0.02 | −0.09 [−0.10, −0.07] | −0.12 [−0.13, −0.11] | −0.01 [−0.03, 0.00] | +0.02 | | | | |
| A_T, A_att, B_res (failed generators) | masked | ≈ 0 | −0.01 to +0.00 | −0.02 to −0.00 | ≈ 0 | ≈ 0 | | | | |
| B_flat (control: first groups carry no designed meaning) | masked | −0.01 [−0.06, 0.04] | −0.06 [−0.08, −0.04] | −0.10 [−0.11, −0.09] | −0.01 [−0.02, 0.01] | +0.03 | +0.02 | −0.01 | −0.006 | −0.010 |

**What the data show:**
1. **Masking the coarse prefix leaves deterministic position accuracy unchanged or slightly better, but makes stochastic
   generation narrower.**
   - Coverage falls 0.09–0.23 and spread 0.12–0.34 in every hierarchical arm whose generator works (not in the three
     near-chance ones).
   - For B, samples move less (motion −0.067) and lose identity more often (+0.14).
   - Masking is not a pure gain in determinism: legality also worsens slightly (+0.03 to +0.12).
2. **B keeps precision when masked** (−0.01 [−0.03, 0.01]): its samples are still near *some* valid future, just fewer
   distinct ones. A loses precision as well (−0.11).
3. **A random coarse prefix keeps the spread but costs precision, legality and DET** (B: spread −0.00, precision −0.13,
   ILL +0.19, DET +0.63). The model's *own* coarse draw gives both spread and precision.
4. **The pattern holds in the best new generator too.** A_ovr, masked: COV −0.18, spread −0.29, precision kept (+0.01).
   In the three failed generators masking changes nothing: their samples are not coordinated by anything.
5. **B_flat, where masking is equally far from the training masks, shows a much smaller effect** (spread −0.10, COV −0.06)
   than B (spread −0.34, COV −0.21).

**Interpretation, as a hypothesis.** The sampled coarse codes may act as a shared latent choice that selects one future
and coordinates the fine positions around it. This matters for *which* of several valid futures is produced, not for
extrapolating a determined trajectory.

**Competing explanations that the saved data cannot exclude:**
- **(a) Mask-distribution shift.**
  - The masked condition presents "levels ≤ 1 hidden while level 2 is partly visible". Under `train_masks` this family has
    frequency 0.16%, against 11% for the normal "generate level 2, later passes" family: about 70× rarer.
  - The narrowing could be an off-distribution effect.
  - B_flat is equally off-distribution and narrows about a third as much, so the shift alone is not the whole effect. It
    is not excluded as part of it.
  - > **Correction (Study 3 Phase 0 audit, 2026-12-26; interpretation only, every number and verdict above stands).**
    > Instrumenting the actual sampler shows the masked condition is two passes. G2 is drawn under the all-hidden mask,
    > the commonest training mask (7.46%, 5.3× *more* frequent than the normal G2 mask). G3 is then drawn under
    > G0/G1-hidden, G2-visible, which `train_masks` never produces (10⁻⁷³). The 0.16% vs 11% comparison above measured
    > two families that neither pass uses, so the "70× rarer" sentence is superseded. A post hoc decomposition on
    > Study 1 A and B found the in-distribution part alone (k = 2 masked C3) already produces most of the legality and
    > identity damage. The never-trained pass adds identity loss in B but nothing measurable in A. B_flat receives the
    > same masks, so it remains an exact mask-matched control. Details: `study3/audit/PHASE0_AUDIT.md` §1.
- **(b) Removal of shared sampling randomness.**
  - In gen, each sample's coarse draw injects randomness once, shared by all fine positions. Masked generation has
    randomness only at the fine positions, which can average out in the tracked trajectory.
  - The random-prefix condition is shared randomness *without* context-consistent information. It restores the spread
    (B: −0.00) but not precision. So shared randomness is sufficient for spread, and the context-consistent draw adds
    precision.
  - This is evidence *for* a coordination role of early shared random choices. It is not specific to their being coarse
    or hierarchical codes: any shared random code might do.
- **(c) Reduced effective computation and decoding inconsistency.**
  - Compute per call is identical, but the masked condition discards whatever the coarse passes computed.
  - Masked samples are also decoded with the draft's coarse codes and fine codes generated without them. That mismatch
    could reduce sharpness (B −0.038) and motion.
  - Neither can be separated with the saved data.

**Decisive next experiment (not run).** Train a generator in which a shared, non-hierarchical latent (e.g., a random code
of the same size, not decoded) is sampled first, and compare coverage, spread and precision with B and with B_flat, at
matched masks. Add a masked-prefix condition that appears in training at its D1 frequency.
> Correction (2026-12-26): the pattern to train is G0/G1 hidden with G2 visible (never trained), and the all-hidden
> parallel draw must be controlled separately (study3/audit/PHASE0_AUDIT.md §1.4).

---------------------------------------------------------------------------------------------------------------------
## 3. Architectural attribution (240k generators)

### 3.1 Generator quality (dev2, fwd2 sampler, 2,048 contexts; COV 256 × 16)

| arm | change from parent | tokenizer params | ILL | IDN | DET px | COV / ceiling | FVD | sharpness | gen CE per level (nats) |
|---|---|---|---|---|---|---|---|---|---|
| A_ref240 | — (Study 1 A tokenizer) | 5.18M | 0.867 | 0.769 | 3.79 | 0.393 | 394 | 0.49 | 4.60 / 4.06 / 3.93 / 4.25 |
| B_ref240 | — (Study 1 B tokenizer) | 7.42M | 0.507 | 0.783 | 1.98 | 0.695 | 344 | 0.72 | 5.53 / 4.73 / 4.84 / 4.73 |
| **A_ovr** | A, override composition | 5.20M (+0.3%) | **0.437** | **0.474** | 2.03 | **0.762** | **219** | 0.63 | 4.36 / 3.38 / 2.99 / 3.05 |
| A_T | A at 4-frame latent | 5.21M | 0.949 | 0.958 | 6.82 | 0.216 | 468 | 0.55 | 4.36 / 5.11 / 5.25 / 5.21 |
| A_att | A + latent transformers | 7.42M | 0.971 | 0.986 | 9.55 | 0.081 | 617 | 0.65 | 5.41 / 5.48 / 5.51 / 5.68 |
| B_flat | B, no hierarchy | 7.42M | 0.772 | 0.936 | 2.87 | 0.459 | 504 | 0.78 | 5.25 / 4.80 / 5.18 / 5.90 |
| B_fine | B tokenizer, fine-only generator | 7.42M | 0.749 | 0.715 | 2.86 | 0.526 | 611 | 0.66 | — / — / — / 5.02 |
| B_res | B, residual composition | 7.42M | 0.941 | 0.971 | 6.30 | 0.230 | 463 | 0.70 | 5.51 / 6.26 / 6.28 / 5.94 |
| B_ctxA | B_ref240 recipe with A's context encoder | 7.42M (B) | 0.599 | 0.816 | 2.26 | 0.602 | 397 | 0.71 | 5.58 / 4.94 / 5.07 / 4.93 |

The per-level CEs are not comparable across tokenizers in absolute terms, because the codebooks differ.

### 3.2 Preregistered screens

| screen | question | verdict | key numbers |
|---|---|---|---|
| REF gate | B_ref240 better than A_ref240? | **supported** | ILL +0.36 [0.34, 0.38] |
| H1 | composition vs aggregation main effects | **supported** by rule; its B half rests on the near-chance B_res generator (composition effect or run failure; §3.4) | composition main effect ILL +0.43 Holm CI [0.41, 0.45]; IDN +0.25, DET +3.04, COV +0.42, all supported; aggregation main effect ILL −0.07 [−0.09, −0.06] |
| H2 | does B's temporal resolution explain B's gain? | **rejected** | A_T closure −0.23 [−0.29, −0.17]; A_T is worse than A on IDN, DET, COV |
| H3 | removing the hierarchy (B_flat) hurts? | **supported** | ILL +0.27, IDN +0.15, DET +0.89, COV +0.24 (B_ref240 better on all) |
| H3b | B_ref240 better than the fine-only generator? | **supported** | ILL +0.24, DET +0.88, COV +0.17; IDN −0.06 inconclusive |
| H4 | does the context encoder explain B's gain? | **inconclusive** (neither equivalent nor ≥ half the gap) | B_ctxA worse than B_ref240: ILL −0.09 [−0.12, −0.06] (half-gap 0.18), DET −0.28, COV −0.09 harmful; IDN equivalent |
| H5 | capacity (A_att) | "supported" by rule; **not interpretable** | A_att's generator failed (§3.4) |
| H6 | natural-error compounding (Study 1 generators) | **supported** | full ÷ worst-level: A 1.53 [1.48, 1.58], B 1.06 [1.05, 1.07] |
| seed-noise rule | | **unmeasured** | seed 41 not run (budget) |

**The tokenizer technical gate (§3.5) qualifies every row that compares a new tokenizer arm.**

### 3.3 The fine-only generator (H3b) and the null-plan caveat
B_fine has to be decoded with a fixed "null plan" for G0–G2. The preregistered control decodes B_ref240's samples with the
same null plan. Then B_ref240-null vs B_fine is:
- ILL +0.03 inconclusive;
- DET +0.14 inconclusive;
- COV +0.02 inconclusive;
- IDN equivalent.

Most of H3b's gap is therefore the decoder's need for the true coarse codes. True G3 with the null plan reconstructs at
20.9 dB (ILL 0.114), against 26.3 dB with the true codes. H3b and H-D measure "the coarse codes the decoder needs are
generated". They do not show that the coarse codes help generate the fine level.

### 3.4 A_att and B_res: near-chance generators
- **A_att.** The tokenizer is fine: reconstruction 24.6 dB, ILL 0.026. But the 240k generator cannot model its
  codes: CE 5.4–5.7 nats at every level, and samples at ILL 0.97, DET 9.6 px.
- **Audit (post hoc).** Same encode path as every arm. Its codes are less stable under 1/255 pixel noise (finest level:
  0.88 unchanged vs A 0.97), but B_flat is as unstable (0.85) without failing this way.
- **Conclusion.** H5's rule output ("capacity does not explain B") is **not evidence about capacity**. Capacity is not
  ruled out. A_att is itself a residual-sum tokenizer, so its failure may belong to the composition pattern below.
- **B_res fails the same way.**
  - Its tokenizer is the best of the B family on reconstruction: 27.37 dB, +1.07 over B; ILL 0.019.
  - Its 240k generator stays near chance: CE 5.5 / 6.3 / 6.3 / 5.9 nats against ln 1024 = 6.93. Samples reach ILL 0.94,
    DET 6.3 px, COV 0.23.
  - B_res also has the least stable codes (0.84 unchanged under 1/255 noise).
  - Code stability alone does not predict failure: B_flat (0.85) trains to a usable generator.
- **Consequences:**
  - **H1** compares ½[(A_ovr − A_ref240) + (B_ref240 − B_res)]. Its B half compares a working generator against a
    near-chance one, and that has two readings that cannot be separated here:
    - **(i) The failure is the composition effect.** Across all seven tokenizers, every residual-sum tokenizer gives a
      poor or near-chance 240k generator (A_ref240 ILL 0.87; A_att 0.97; A_T 0.95; B_res 0.94). Every non-residual one
      gives a usable generator (B_ref240 0.51; A_ovr 0.44; B_flat 0.77).
    - **(ii) An optimisation failure specific to this run.** Single seed; and B_res also drops cross-level attention and
      the [DROP] embedding.
  - The rule result stands as computed (supported), but its **magnitude is not interpretable** without seeds. The A half
    alone (A_ovr vs A_ref240, ILL 0.437 vs 0.867) is the cleaner contrast, though it is itself a bundle.
  - The negative aggregation main effect comes from the same B_res result.
  - What a 240k generator *can learn* from these codes is a property of the tokenizer as much as reconstruction is.
    Whether a longer schedule, another seed or a larger generator would rescue A_att / B_res was not tested.

### 3.5 The tokenizer technical gate (prereg §4.2), audited at the reviewer's request
- **The gate, verbatim:** "Gate for every tokenizer arm: reconstruction (all levels) within 1.5 dB of its parent and usage
  ≥ 900 codes per level; failing arms are reported as technical failures (retried once with the Study 1 E0 fixes if the
  failure is codebook collapse), never as evidence."
- **Implementation.** It was **not enforced in code**. `train_tok2.py` logs usage on 256 videos, and `s2_analyze.py` does
  not read it. The prereg does not name the pool on which usage is measured.
- **Measurements:**

| arm | parent | usage per level, 256 training-eval videos | usage per level, 2,048 dev2 videos (saved encodings) | recon PSNR dev2 (dB) | Δ vs parent |
|---|---|---|---|---|---|
| A (parent) | — | 545 / 883 / 1023 / 1024 | 909 / 1001 / 1024 / 1024 | 21.99 | — |
| B (parent) | — | 630 / 992 / 1024 / 1024 | 1020 / 1024 / 1024 / 1024 | 26.30 | — |
| B_flat | B | 620 / 973 / 1024 / 1024 | 1018 / 1024 / 1024 / 1024 | 29.31 | +3.02 |
| B_res | B | 652 / 989 / 1024 / 1024 | 1022 / 1024 / 1024 / 1024 | 27.37 | +1.07 |
| A_att | A | 622 / 958 / 1023 / 1024 | 1011 / 1022 / 1024 / 1024 | 24.59 | +2.60 |
| A_T | A | 634 / 913 / 1024 / 1024 | 1005 / 1016 / 1024 / 1024 | 23.52 | +1.53 |
| A_ovr | A | 539 / 934 / 1024 / 1024 | 946 / 1021 / 1024 / 1024 | 23.53 | +1.54 |
| uniform-draw expectation | | 647.5 / 1005.3 / 1024 / 1024 | 1023.7 / 1024 / 1024 / 1024 | | |

- **Ambiguities, not resolved here:**
  1. **Usage.**
     - On the 256-video training eval, level 0 has only 1,024 draws. Perfectly uniform use of all 1,024 codes would show
       about 648 distinct codes, so **no tokenizer can pass 900 at level 0 on that protocol**. The parents A and B
       (545, 630) would fail too.
     - On the 2,048-video dev2 encodings (8,192 level-0 draws), every arm passes at every level. The lowest are A 909 and
       A_ovr 946.
  2. **Reconstruction.**
     - Read literally as |Δ| ≤ 1.5 dB, B_flat, A_att, A_T and A_ovr all fail, by being *better* than their parent.
     - Read as "not worse by more than 1.5 dB" (a degradation check), all pass.
- **Consequences:**
  - **Under the literal 256-video usage reading:** every new tokenizer arm is a technical failure. H1, H2, H3, H5 and the
    D1-core rows of new arms would then be **ineligible as evidence**, although their numerical comparisons stand as
    computed. H3b, H4, H6, H9, CI_fine, D1 on Study 1 A and B, and the REF gate use only Study 1 tokenizers and are
    unaffected.
  - **Under the 2,048-video reading** (with the degradation reading of reconstruction), every arm passes.
- **Status.** The prereg does not decide between the readings, and this report does not choose one. Every affected result
  is marked "eligibility conditional on the §3.5 gate interpretation".

### 3.6 Attribution facts (A_ovr, B_res)
- **A_ovr vs A:**
  - +16.7k tokenizer parameters (+0.3%; 5,197,249 vs 5,180,545).
  - +3.5% training FLOPs per step (833 vs 805 GF at batch 16).
  - Encode 6.9 vs 7.5 GF; decode 10.1 vs 10.1 GF per video.
  - Same data, steps and generator recipe.
- **The improvement over A_ref240 is large on every metric:** ILL 0.437 vs 0.867, COV 0.76 vs 0.39, FVD 219 vs 394.
- **Changes the switch made at the same time** (ARMS.md §3):
  - override instead of residual quantization;
  - levels encoded independently, not conditioned on coarser levels;
  - a per-level standalone reconstruction loss;
  - straight-through per level;
  - nested dropout with learned [DROP] maps instead of truncating a cumulative sum;
  - a 1×1×1 fusion conv instead of a sum.
- **What this does and does not show.** The observation is that this bundle of changes produces the gain at almost no
  extra size or compute. It does **not** show that composition alone produces it: any of the co-occurring changes, notably
  nested dropout and the per-level losses, could be responsible.
- **B_res vs B.** Same parameter tensors. +33% training FLOPs (1,305 vs 982 GF), +36% step time, decoder transformer run
  once per level. The other changes: residual memory instead of block-causal attention, residual-pooled query
  initialization, no [DROP] embedding.
- The 2×2 crosses these bundles, so it does not isolate composition (ARMS.md §4).

---------------------------------------------------------------------------------------------------------------------
## 4. Repair, compensation and coarse utility

| question | evidence | Study 1 B | Study 1 A |
|---|---|---|---|
| Does correct coarse information help? | U (det2) | yes, +0.21 px | yes, +0.66 px |
| Can wrong information be compensated? | CF (other-context prefix keeps truth-following) | mostly, 0.84 | no, 0.49 |
| Are valid alternatives respected? | PFR C3 | yes, 0.81 | partly, 0.64 |
| Is diversity preserved? | own coarse: spread 0.87, COV 0.85; masked: −0.34 / −0.21 | with its own coarse, yes | own: spread 0.88, COV 0.62 |
| Is dependence on the hierarchy kept? | PFR C3 > 0; C1 ≈ 0 | yes, through generation only | yes, through generation and decoding |

- **A flat corruption curve is not evidence of repair.** CF ≈ 0.84–0.95 for B can mean robust use, or ignoring
  (B_ref240's U and Rnd are inconclusive and its PFR is only 0.23). The labels separate the two: Study 1 B is
  USE-AND-COMPENSATE; B_ref240 is closer to ignoring.
- **No explicit revision was trained** (M2 not in scope).
- **Natural-error compounding (H6), Study 1 generators, det2:**
  - B's own sampling errors at G0–G2 leave DET at 1.07 px, the oracle value. Only G3 matters (1.71), and the full sample
    (1.81) is barely worse than the worst single level.
  - A's per-level errors add up: 1.30 / 1.35 / 1.43 / 1.74 for single levels, 2.66 for the full sample.

---------------------------------------------------------------------------------------------------------------------
## 5. Controlled upward feedback (H9) and CI_fine

### 5.1 H9: feedback vs blind revision, frozen Study 1 generators
- **Gates.** All 12 call-identity gates pass: (block, fine set, noise) hashes match in both arms, both variants and all
  three pools.
- **Family.** Holm over 2 arms × 2 variants × 2 metrics. MES = 10% of the blind value. Differences are blind − feedback at
  R = 8, so positive means feedback is better.

| arm | variant | ILL (dev2, n = 2,048) | DET px (det2, n = 512) |
|---|---|---|---|
| B | full | +0.037, Holm CI [0.011, 0.063], MES 0.038: **inconclusive** (CI excludes 0, estimate < MES) | +0.03 [−0.01, 0.07]: equivalent |
| B | eighth | +0.006 [−0.013, 0.026]: equivalent | +0.004 [−0.013, 0.022]: equivalent |
| A | full | +0.006 [−0.019, 0.030]: equivalent | +0.009 [−0.031, 0.049]: equivalent |
| A | eighth | +0.007 [−0.013, 0.028]: equivalent | −0.006 [−0.031, 0.021]: equivalent |

**Verdict by rule: H9 not supported**, because no cell is supported. It is also **not formally "rejected"**: one cell is
inconclusive, and rejection needs every cell equivalent and CI_fine (c) ≤ 0.

**Trajectory over rounds** (draft R0 → R4 → R8):

| arm | pool, metric | draft | feedback full R4 / R8 | blind full R4 / R8 |
|---|---|---|---|---|
| B | dev2 ILL | 0.365 | 0.363 / 0.347 | 0.365 / 0.384 |
| B | det2 DET | 1.80 | 1.80 / 1.78 | 1.81 / 1.80 |
| B | COV / ceiling | 0.848 | 0.850 / 0.847 | 0.842 / 0.840 |
| A | dev2 ILL | 0.668 | 0.708 / 0.717 | 0.724 / 0.723 |
| A | det2 DET | 2.62 | 2.65 / 2.62 | 2.67 / 2.63 |
| A | COV / ceiling | 0.615 | 0.590 / 0.588 | 0.578 / 0.578 |

- **Revision changes codes but not outcomes.**
  - Each round resamples the 2-position coarse block to a different code 97–98% of the time in B, and 93–94% in A.
  - Per-round position error stays flat: B 1.80 → 1.77 (feedback) / 1.80 (blind); A 2.61 → 2.61 / 2.62.
  - The share of contexts improving or worsening by > 0.5 px per round is equal within each arm: about 6% each in B full,
    about 15% each in A full.
- **Revising A's full fine set makes legality worse** (ILL +0.05 against the draft in both modes). Revision with these
  frozen generators is not neutral for A.
- **Headroom (best-of-N, dev2 COV pool, ILL):**
  - B: 0.43 (N = 1), 0.19 (N = 2), 0.08 (N = 4), 0.03 (N = 16).
  - A: 0.63, 0.50, 0.31, 0.09.
  - Most samples have a legal alternative within 16 draws, so the flat curve between 4 and 16 passes is **not** absence of
    headroom.
- **Training frequency of the pass-1 masks:**
  - feedback: G0 0.66%, G1 0.15%;
  - blind: G0 0.0%, G1 0.50%.
  - The blind G0 pattern never occurs in training, so blind revision of G0 is out of distribution for these checkpoints.

### 5.2 CI_fine: does the fine level carry information about the coarse level?
det2, 128 contexts, every coarse token in G0 ∪ G1. CI_fine is in nats, averaged per context: log-probability with the
fine level visible minus with it hidden.

| case | B exact | B consequence class | A exact | A consequence class |
|---|---|---|---|---|
| (a) oracle code set (128 contexts) | **−0.067** [−0.086, −0.047] | **−0.013** [−0.017, −0.010] | +0.006 [−0.016, 0.028] | +0.001 [−0.005, 0.007] |
| (b) drafts (128) | −0.040 [−0.066, −0.011] | −0.003 [−0.009, 0.002] | −0.024 [−0.052, 0.003] | +0.002 [−0.005, 0.009] |
| (c) draft tokens outside their class (B: 24 contexts; A: 61) | −0.168 [−0.360, 0.004] | **−0.022 [−0.096, 0.040]** | −0.099 [−0.210, 0.007] | **−0.021 [−0.062, 0.017]** |

- **Precondition for an upward-revision design: CI_fine (c) > 0 with the CI excluding 0. Not met for either arm.**
- **Showing the fine level does not make the correct coarse code more likely.**
  - In B, it makes the exact oracle code slightly *less* likely: (a) −0.067.
  - The fine level does not point toward better coarse choices for tokens that are wrong in the draft.
- **Supporting numbers:**
  - Draft tokens outside their consequence class: B 3.0%, A 10.5%.
  - Mean class size: 22 of 23 candidates (B), 20 of 23 (A). Most substitutions are downstream-equivalent.
  - Covered probability mass: about 0.60 (B), 0.66 (A).
  - > **Correction (Study 3 Phase 0 audit, 2026-12-26; verdicts unchanged).** With 34–40% of the probability mass
    > uncovered, the class estimator is a difference of two lower bounds, not a bound. The class values (b) and (c) are
    > identified only within about ±1.3 nats (B, case c), so their sign is not established. The classes are also nearly
    > saturated: about 97% (B) and 90% (A) of candidates are in class. "Precondition not met" stays true of the
    > preregistered estimator and is not evidence that the true quantity is ≤ 0. The exact-code result is unaffected:
    > B's G1 positions, where both masks are trained, give −0.064 [−0.085, −0.042]. The G0 fine-hidden mask is never
    > trained. The implemented candidate set (top-16 of four conditionals plus oracle and draft) is a superset of the
    > preregistered one. Details: `study3/audit/PHASE0_AUDIT.md` §2.
- **PSNR ≥ 35 dB rule vs consequence class:**
  - They agree on 96.7% of candidates in B and 86.5% in A.
  - PSNR-equivalent but consequence-non-equivalent codes move tracked positions by 0.90 px (B) and 1.09 px (A) on
    average.
  - The ARCHITECTURE.md latent-equivalence assumption is roughly right for B and visibly wrong for A.

Reporting constraints, fixed in the prereg:
- A negative result on frozen Study 1 checkpoints does **not** establish that explicitly trained bidirectional generation
  cannot work.
- A flat curve between 4 and 16 forward passes does **not** establish that revision has no headroom. Best-of-N headroom is
  reported alongside.

---------------------------------------------------------------------------------------------------------------------
## 6. Removing the hierarchy
- **B_flat** (no hierarchy; same parameters and FLOPs):
  - The best tokenizer reconstruction of all arms (29.3 dB).
  - A much worse generator than B_ref240 on all four metrics (H3).
  - Its D1 profile is IGNORE: the first groups do not act as plans.
- **B_fine** (no coarse generation): worse than B_ref240 (H3b), but the gap mostly vanishes under the shared null plan
  (§3.3).
- **Conclusion.** Removing the hierarchy from the *tokenizer* hurts generation, at a +3 dB reconstruction *gain*. Hierarchy
  here is not needed for compression; it makes the codes more generatable.

---------------------------------------------------------------------------------------------------------------------
## 7. Compute and audits
### 7.1 Compute
- **Budget.** `results/s2/gpu_ledger.json`, the union of the wall intervals of every GPU-holding process. **Final: 11.425
  union GPU-hours of the 12.0 cap**, from 2026-12-25 14:33 to 2026-12-26 02:16. Up to three jobs shared the TITAN RTX, so
  the per-job intervals sum to 32.0 job-hours.

| category | job-hours (own intervals) | items |
|---|---|---|
| tokenizers (5 arms, ≤ 3.8–4.3 h wall caps) | 13.67 | B_res 3.33 (with resume-test attempts), A_att 3.08, B_flat 2.76, A_T 2.44, A_ovr 2.05 |
| generators, 240k each (9 arms) | 11.82 | 1.24–1.40 each |
| fwd2 evaluation generation | 1.17 | 0.09–0.16 per arm; S1A / S1B natural-only 0.02 each |
| D1 generation | 3.01 | Study 1 A, B full: 0.71 each; D1-core per 240k arm 0.17–0.21 |
| H9 + CI_fine generation | 1.38 | 0.69 per Study 1 arm |
| tests, smoke runs, profiling, resume checks | 0.93 | |
| interrupted: B_ref240 seed 41 | 0.03 | stopped after 2 min by the priority guard; counted |

- **Not run** (cost estimate vs remaining budget at its gate):
  - B_ref240 seed 41 needs ≈ 1.6 h (generator + evaluation).
  - Decoder adaptation needs ≥ 1.0 h after seed 41.
  - Unused: 0.575 h.
- **Ledger housekeeping.** Five entries from the S2-0 resume checks were killed on purpose and never closed (`done` false).
  They count to their last tick, so up to 60 s each may be uncounted, < 0.1 h in all. The union of 11.425 h has no
  allowance for this; adding 0.1 h stays under the cap.
- **CPU (not budgeted).** Scoring, analysis and audits ran on CPU (`CUDA_VISIBLE_DEVICES=-1`).
  - This VM's native CPU code crashes often: 1,440 supervised attempts, of which 1,367 ended in an access violation
    (0xC0000005).
  - Every CPU job is resumable from chunk caches. The completeness audit (§7.2) found no stale, missing or duplicated
    chunk.
- **Scheduler bookkeeping fix (02:30).**
  - The scheduler's live total had counted CPU-only jobs, and would have hard-stopped CPU scoring at 12.0 h while the GPU
    was idle.
  - The fix counts GPU jobs only. The cap, the stop-launch threshold and the ledger are unchanged (PROGRESS_S2.md).

### 7.2 Statistical and numerical audit (requested by the reviewer)
**Holm.**
- `classify` now applies the true step-down procedure. p-values are sorted; adjusted p_(k) = max over j ≤ k of
  min(1, (m − j + 1) p_(j)), with monotone enforcement. A family stops rejecting at the first non-rejection.
- The earlier code used the per-rank interval rule only. Holm rejection is now *also* required for supported / harmful,
  and the interval-only class is kept as `class_interval_only`.
- **No class changed in any family** after the re-run.
- Bootstrap: 10,000 context resamples, with the same index sets reused across the arms of a comparison (paired).

**Coverage and caches** (`posthoc.json` → completeness, spot_rescore):
- 24 result directories, 703 scored items (H9 included). Every array has the expected length for its pool.
- The only length mismatches are leftover partial chunk files in `runs/s2/eval/chunks`. They are never read once their
  item is final.
- No chunk cache is older than the item it belongs to.
- Re-scoring 9 random items from raw samples (contexts 256–511; ILL, IDN, DET) gave **identical** values.
- Every item has exactly one value per context. Combined with the staleness check and the identical re-scores, this
  shows that no crash / resume path dropped or duplicated a batch. Chunks are written atomically.
- The two analysis-code fixes during the run (scheduler live total, CI_fine batching) changed bookkeeping / caching only.

**Contexts per metric and missingness:**

| readout | pool | contexts | missing (by construction) |
|---|---|---|---|
| ILL (fwd2, D1 dev2) | dev2 | 2,048 | 0% |
| DET (fwd2) | dev2 | 2,006 | 2.05% (42 contexts with an undeterminable future), the same for every arm |
| DET (D1, H6, H9) | det2 | 512 in every D1 family test (all arms) | 0% in the paired D1 tests |
| IDN | dev2 / det2 | determinable subset: per arm and condition, 0.7%–11.1% missing | paired comparisons use the intersection: H1 1,724; H2 1,811; H5 1,838; H4 1,897; REF and H3 similar |
| COV / ceiling, spread, precision | dev2 contexts 0–255 × 16 | 249 | 2.7% (7 contexts with zero ceiling), the same for every arm |
| PF / PFR | dev2 free contexts | 2,002 (far subset 1,646) | the same for every arm |
| CI_fine | det2 | 128; case (c): B 24, A 61 | case (c) is conditional on draft errors |

- IDN missingness differs between arms because an undeterminable identity depends on the sample: failed generators
  produce fewer determinable digits.
- That is the reason IDN comparisons are paired on the intersection, and IDN carries the H0 restriction (§1).

---------------------------------------------------------------------------------------------------------------------
## 8. Interpretation: five roles of a hierarchy
Not established unless stated.

| role | established by current evidence | uncertain | most decisive next experiment |
|---|---|---|---|
| **Compression** | No support. B_flat reconstructs best (+3 dB over B), and B's decoder barely uses G0–G2 once G3 is fixed. | Whether rate-matched hierarchical tokenizers lose any reconstruction | — (not the bottleneck) |
| **Intermediate computational plan** | Supplied plans are followed (B PFR 0.81). Correct plans help a little (U +0.21 px). Masking plans does not hurt deterministic DET (M equivalent; H-A not met for any arm). | Whether the model's own plans add accuracy beyond the context | A generator whose coarse codes are replaced by a matched non-hierarchical latent (§2.4) |
| **Coordinating uncertainty** (POST HOC) | Masking coarse codes narrows coverage and spread in every working hierarchical arm (Study 1 A, B; A_ref240, B_ref240, A_ovr, B_ctxA) while DET is unchanged. A random shared prefix restores spread but not precision. | Off-distribution masks; shared randomness (not hierarchy) may be enough; decoding mismatch | Shared random latent vs hierarchical codes at matched masks, plus training-time masked-prefix exposure |
| **Protection against accumulated errors** | H6 supported (A 1.53 vs B 1.06). B's decoding ignores coarse errors. A_ovr (non-residual bundle) is the best generator. H1 composition is supported by rule. Every residual-sum tokenizer gives a poor or near-chance generator (§3.4). | Which element of the A_ovr bundle matters; whether B_res would train with another seed or schedule | Ablate A_ovr's changes one at a time (nested dropout, per-level loss, fusion) at fixed composition |
| **Explicit bidirectional revision** | With frozen checkpoints, feedback revision is not better than blind revision (7 of 8 cells equivalent; B full ILL +0.037 inconclusive). Fine levels carry no usable upward information (CI_fine (c) ≤ 0, CI includes 0). Revision changes codes, not outcomes. Large best-of-N headroom. | Untrained for revision (the feedback masks are 0.15–0.66% of training; blind G0 never occurs); only 2 checkpoints | Train with feedback masks at matched compute (M2), conditional on CI_fine (c) > 0 |

---------------------------------------------------------------------------------------------------------------------
## 9. Answers to the ten questions
**Notation:**
- **[O]** observed, under a preregistered rule.
- **[P]** post hoc observation.
- **[H]** hypothesis, not tested.
- "Conditional on §3.5" means the result compares a new tokenizer arm, so its eligibility as evidence depends on how the
  ambiguous tokenizer gate is read.

**1. Is B hierarchical in a way that benefits generation?**
- **Yes for the tokenizer, narrowly for the generator.**
  - [O] Removing the hierarchy from B's tokenizer (B_flat) makes the 240k generator worse on every metric (H3; conditional
    on §3.5), although B_flat reconstructs 3 dB better.
  - [O] Coarse codes matter during generation: oracle coarse codes help (U = +0.21 px) and random ones hurt (Rnd = +0.63).
- **But the benefit is not that the coarse level is needed for accuracy:**
  - [O] Masking the coarse codes is equivalent on DET (M).
  - [O] B's decoder barely reads G0–G2 once G3 is fixed (C1 ≈ 0; H6 substitution).

**2. Are coarse levels used as plans?**
- [O] **Supplied plans are followed**: PFR 0.81 for Study 1 B, 0.64 for A.
- [O] **Plans are not necessary for deterministic accuracy**: M equivalent for every working arm except A_ovr (inconclusive).
- [O] H-A ("coarse levels are plans the model needs") is met by no arm.
- [P] The model's own plans shape *which* future is sampled. Masking them narrows coverage (B −0.21) and spread (−0.34)
  while precision holds (§2.4).
- [O] The 240k references follow plans much less (PFR 0.23–0.31), and B_ctxA ignores its coarse level (H-B). Plan use
  depends on training length, seed or recipe.

**3. Is the gain explained by parameters, temporal resolution, aggregation, composition, context encoding or something
else?**
- **Temporal resolution: no.** [O] H2 rejected: A at 4-frame latent (A_T) is worse, closure −0.23. Conditional on §3.5.
- **Parameters: not ruled out.** [O] H5's rule output is uninterpretable because A_att's generator failed (§3.4). A_att is
  residual, like A, so capacity and composition are confounded in that arm.
- **Context encoder: partly.** [O] H4 inconclusive: B_ctxA is worse than B_ref240 by 0.09 ILL, about half the H4
  threshold.
- **Composition vs aggregation: bundled.**
  - [O] H1 is supported by rule, but its B half compares against a near-chance generator (B_res), so its magnitude is not
    interpretable (§3.4).
  - [P] The clean observation: A's tokenizer with the override bundle (A_ovr) generates as well as or better than
    B_ref240 (ILL 0.44 vs 0.51; COV 0.76 vs 0.70; FVD 219 vs 344), at +0.3% parameters and +3.5% training FLOPs over A.
  - Composition alone is not isolated (§3.6).
- **What tracks the gain is how learnable the codes are, and that tracks residual composition.**
  - [P] Three tokenizers that reconstruct well (A_att 24.6 dB, B_res 27.4 dB, A_T 23.5 dB) give generators near chance.
    Reconstruction does not predict generatability.
  - [P] Across all seven tokenizers:
    - every one whose levels are a **residual sum** (A, A_att, A_T, B_res) gives a poor or near-chance generator;
    - every **non-residual** one (B, A_ovr, B_flat) gives a usable one.
  - [H] Residual codes may be hard to model because each level's code depends on the exact quantisation error left by
    the coarser levels.
  - Status: single seed, 7 tokenizers, bundled changes. It is consistent with a composition effect in the broad sense, but
    is not proof of one.

**4. Can fine levels compensate for wrong coarse decisions while keeping useful coarse information?**
- [O] Study 1 B: **USE-AND-COMPENSATE** (CF 0.84 with U and PFR > 0). Study 1 A: USE-NO-COMPENSATE (CF 0.49).
- [O] Among 240k arms only B_ref240 (CF 0.95) and B_ctxA (0.96) compensate, and both barely use the coarse level
  (H-C / H-B). A_ovr sits in between (CF 0.70, PFR 0.65).
- Compensation and use trade off in every arm except Study 1 B.

**5. Does controlled upward feedback help?**
- [O] **Not with frozen checkpoints.** H9 is not supported: 7 of 8 cells are equivalent, and B full ILL +0.037 is
  inconclusive.
- [O] CI_fine (c) is ≤ 0 with a CI that includes 0 in both arms, so the precondition for an upward-revision design fails.
- [O] Fine levels carry no usable information about which coarse code is right. In B, seeing them makes the oracle code
  slightly less likely.
- See the two reporting constraints in §5.

**6. Does removing the hierarchy hurt?**
- [O] **Yes**, in the tokenizer (B_flat; H3, conditional on §3.5) and in generation order (B_fine; H3b).
- [O] H3b's gap is mostly the decoder's need for true coarse codes: under the shared null plan, B_ref240 ≈ B_fine (§3.3).
  The order of generation itself was not shown to matter.

**7. Which findings survive alternative explanations?**

| finding | status |
|---|---|
| (i) B's hierarchical tokenizer is more generatable than its flat version | **survives**, with the §3.5 caveat |
| (ii) supplied coarse codes steer generation (PFR, U, Rnd) | **survives** |
| (iii) coarse codes are not needed for deterministic accuracy (M) | **survives** |
| (iv) A compounds errors across levels, B does not (H6) | **survives** |
| (v) frozen generators gain nothing from feedback revision, and fine levels carry no upward information | **survives** |
| A_ovr's gain over A | survives as an observation, **not** as "composition alone" |
| "coarse codes coordinate uncertainty" | **post hoc**; confounded by mask shift, shared randomness and decoding mismatch (§2.4) |
| H5 (capacity) | does not survive (failed generator) |
| H1's B half | magnitude not interpretable: composition effect vs run-specific failure, single seed |

**8. Which mechanism has the strongest potential?**
- [H] **Non-residual (override-style) hierarchical codes, sampled coarse-first.**
  - They are the only codes here that a 240k generator learns well (A_ovr, B; §9.3).
  - The best generators (A_ovr, Study 1 B) are also those whose own coarse draws carry precision and spread together,
    while their decoders tolerate coarse errors (§2.4, H6).
- Explicit revision has large best-of-N headroom (B ILL 0.43 → 0.03 at N = 16). But nothing in the frozen models can
  find the better sample: the fine level does not point to better coarse codes. A trained selector or verifier would
  have to.

**9. What is the next experiment?**
- One controlled ablation of the A_ovr bundle at matched compute: residual → override, keeping or removing nested dropout
  and per-level losses. Three or four 240k generators of ≈ 1.3 GPU-h each, with two seeds for the reference and a second
  seed of B_res.
- Plus the shared-random-latent control of §2.4.
- This addresses the largest unexplained effect (A_ovr) and the post hoc coordination hypothesis at the same time.
- Upward revision should wait until a model shows CI_fine (c) > 0.

**10. What evidence is still missing?** See §10.

## 10. Missing evidence
1. **Seed noise.** B_ref240 seed 41 was not run (budget gate). Every 240k comparison is single-seed. The preregistered
   seed-noise rule is unmeasured, so a between-arm gap smaller than a typical seed gap cannot be excluded. The large gaps
   (H3, H2, A_ovr vs A_ref240) are 3–10× their CIs; the small ones (H4) are not safe.
2. **Decoder adaptation** (item 9): not run.
3. **Why A_att and B_res fail to train**, and whether a longer schedule, another seed or a larger generator would fix
   them. H5 and half of H1 depend on this.
4. **Isolation of composition** from the other A_ovr changes (§3.6).
5. **A resolution of the tokenizer gate** (§3.5): which pool, and whether "within 1.5 dB" is two-sided. This needs the
   prereg author's reading, not a post hoc choice.
6. **Controls for the post hoc coordination hypothesis:**
   - masked-prefix exposure in training;
   - a shared random latent;
   - consistent decoding of masked samples.
7. **Trained bidirectional revision.** Only frozen checkpoints were tested. Feedback masks are 0.15–0.66% of training,
   and the blind G0 pattern is 0%.
8. **Confirmation.** Every result here is exploratory on dev2 / det2 / mcal2. Study 1's final pool and Study 2's
   confirm2 were not opened.
9. **H0 gaps.** ILL misses single-frame jumps and freezes; IDN misses gradual morphs. No metric here detects them.

---------------------------------------------------------------------------------------------------------------------
## 11. Visual examples (`results/s2/figs/`)
- `arms_fwd2.png`: one fwd2 sample per 240k arm on four dev2 contexts (same context and noise across arms), plus the
  simulator future and the B_ref240 null-plan decode.
  - A_att, A_T and B_res visibly lose digit shape within a few frames.
  - A_ovr and B_ref240 keep shape and plausible motion.
- `d1_A_det2.png`, `d1_B_det2.png`: the D1 conditions (gen, oracle, masked, random, other) on det2, Study 1 generators.
- `d1_A_altvalid.png`, `d1_B_altvalid.png`: plan following. C1 vs C3 vs C3g under an alternative valid coarse plan.
- `h9_A_det2.png`, `h9_B_det2.png`: draft vs feedback / blind revision at R = 8 (both variants). The revised futures are
  visually near-identical to the draft and to each other.
