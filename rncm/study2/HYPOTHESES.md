# Study 2 hypotheses

> **Amendment 1 (2026-12-25, reviewer approval of a modified 12 GPU-h plan).** `rncm/prereg/S2.md` supersedes this file
> where they differ. Added: H-A…H-D and the D1 coarse-dependence rules (prereg §3.5), H3b (no coarse generation), the
> seed-noise rule (§1.1), the H9 reporting constraint (§5.1) and the consequence-class CI_fine target (§5.2, replacing the
> PSNR class). In this stage every hypothesis is a single-pipeline screen; H7, H8, H10–H12 are not tested.

**Status of this file.** These hypotheses are fixed before any Study 2 run, and the thresholds are fixed with them. They go into `prereg/S2.md` (hashed in PROGRESS.md) after the reviewer approves the roadmap. They may not change after any Study 2 result is seen. Study 1's hypotheses and gates (H-Q promoted; H-EF not promoted; H-R not supported; E0 FAIL; D-TECH FAIL) stay as recorded.

## Shared rules

**Minimum effect sizes (MES).** Study 1's MES are reused, and new metrics get MES of the same kind:

| metric | MES |
|---|---|
| ILL, IDN, DET | 10% relative |
| COV / ceiling | 0.03 absolute |
| FVD | 10% relative |
| PSNR | 0.5 dB |
| latency | 15% relative |
| sharpness ratio | 0.05 absolute |

**Classes.** Each comparison gets one of:
- **supported**: the Holm-adjusted CI excludes 0, the point estimate is at least the MES, and the sign agrees in every seed;
- **equivalent**: the CI lies within ±MES;
- **harmful**: the mirror image of supported;
- **inconclusive**: anything else.

**Scope of each kind of claim.**
- *Principal* hypotheses (marked **P**) need ≥ 3 independent pipelines per arm (a tokenizer seed plus a generator seed) and confirmation on confirm2.
- *Screening* hypotheses (marked **S**) use one pipeline and decide only what runs next. They are never reported as findings.

**Distinguishing failures from evidence.** Every hypothesis has a technical gate (the implementation works) that is checked before its evidence is read. A failed gate is a *technical failure*: it says nothing about the hypothesis. Each outcome is reported in one of four kinds:
- (i) technical failure;
- (ii) evidence against (equivalent or harmful);
- (iii) insufficient power (inconclusive, with the CI width reported);
- (iv) support.

## Hypotheses

The summary table states each hypothesis and what result would support or reject it. The technical gate, the expected result and the consequence of each outcome are in the notes that follow.

| ID | kind | statement | supported if | rejected if |
|---|---|---|---|---|
| H0 metric validity | gate for all | ILL, IDN and DET stay valid on degraded videos within the degradation range generators actually produce | false-alarm and miss rates ≤ 10% per metric within the range observed in Study 1 samples (sharpness ≥ 0.35) | otherwise: the metric is restricted to its valid range, or replaced (FVD, the sharpness ratio) |
| H1 composition (H-OVR) | S, then P | in the 2×2 {A, A_ovr, B_res, B}, override composition improves generation ILL; its main effect is at least the MES and larger than the aggregation main effect | composition main effect supported, and larger than the aggregation main effect | equivalent; or the aggregation main effect dominates |
| H2 temporal handicap | S | A_T closes at least half of the A → B ILL gap | closure ≥ 0.5 with the CI above 0.3 | closure ≤ 0.2 |
| H3 hierarchy itself | S, then P | removing the hierarchy (B_flat) worsens generation relative to B | B − B_flat supported on ILL or COV | equivalent on all four |
| H4 context encoder | S | the arm's context encoder is not what drives B > A | swapping context encoders changes ILL by less than the MES | a swap moves more than half the gap |
| H5 capacity | S | B's gain is not explained by its extra parameters | A_att closes less than a third of the A → B ILL gap | A_att closes more than two thirds |
| H6 natural-error tolerance | P (diagnostic) | at equal natural-error rates, decoded consequences are smaller and do not accumulate across levels in override hierarchies | in B, the full-sample position error ≤ 1.15 × the worst single-level substitution; in A it is ≥ 1.3 × | the ratios overlap |
| H7 consequence-aligned decoder (C2) | P | decoder adaptation with set-valued targets (M1-set) improves generation beyond its controls without collapsing | ILL or IDN supported against **each** control, with COV/ceiling not harmful | equivalent to M1-clean or M1-paired |
| H8 repair training (C1) | P | repair-trained generators on override hierarchies improve validity and flatten the repair curve beyond residual + BSC | B+repair beats the B compute-matched control on ILL or IDN (supported, not harmful on COV), and its repair-curve slope is below A+BSC's | equivalent to the compute control; or A+BSC repairs as well |
| H9 upward feedback, controlled (H-R′) | S | with everything else equal, coarse redraws that see the finer draft beat blind redraws | feedback − blind supported on ILL or DET in either variant, in A or B | equivalent in both variants and both arms; corrected CI_fine ≤ 0 |
| H10 adaptive depth | S (measurement) | the depth oracle gain exceeds the best-of-N noise control | the gain exceeds the noise control by at least the MES, with ≥ 25% latency saving | otherwise |
| H11 generalization | P | the H1 and H7 / H8 effects keep their sign and at least the MES in simulator v2 | supported in v2 with 2 seeds and a consistent sign | sign reverses, or equivalent |
| H12 training length | S | B's advantage is not just faster learning | at 1.44M videos, B − A ILL ≥ 50% of the gap at 480k | the gap at 1.44M ≤ 25% of the 480k gap |

### H0 metric validity
- **Gate.** The synthetic degradations reproduce the sharpness / motion statistics of real samples: at least one degradation per type within ±0.05 of the A3 ratios.
- **If restricted.** Every downstream claim is limited to the metrics found valid.

### H1 composition (H-OVR)
- **Gate.** All four arms reach reconstruction within 1.5 dB of their parent, with no codebook collapse (usage ≥ 900 per level).
- **Expected** (from A2): composition carries most of the effect.
- **Meaning of each outcome.**
  - Supported: the central mechanism of C1 holds. Run H8 on the override arms and confirm with 3 seeds.
  - Rejected with aggregation dominating: the contribution is "learned queries", which is VideoFlexTok territory. C1 is weakened; prioritize C2.

### H2 temporal handicap
- **Gate.** A_T's reconstruction is at least as good as A's.
- **Expected:** a partial closure, 0.3–0.6.
- **If supported:** the strong residual baseline becomes A_T, and every later B comparison uses A_T, not A.

### H3 hierarchy itself
- **Gate.** B_flat reconstructs within 1 dB of B at the full budget.
- **Expected:** B_flat is worse at the 84-token prefix (no ordering). At the full budget the outcome is uncertain.
- **Meaning of each outcome.**
  - Supported: hierarchical organization itself helps generation, which is the user's core question.
  - Equivalent: what helps is learned holistic tokens, not hierarchy. The paper's claim must then change.

### H4 context encoder
- **Gate.** None (a generator-only change).
- **Expected:** a small effect.
- **If rejected:** the confound is real, and all later arms use a shared context encoder.

### H5 capacity
- **Gate.** A_att trains stably.
- **Expected:** little closure. A1 shows the extra parameters are FLOP-cheap, and B's decoder robustness is not a capacity property.
- **If rejected:** parameter matching becomes mandatory for every arm.

### H6 natural-error tolerance
- **Gate.** ≥ 512 determined contexts from det2.
- **Expected:** replicates A2.
- **If supported:** this is the mechanism evidence for the paper.

### H7 consequence-aligned decoder (C2)
- **The controls.** M1-clean, M1-rand, M1-nbr, M1-paired and M1-unpaired (ARCHITECTURE.md §3.1).
- **Additional supported conditions.**
  - Clean reconstruction drops by no more than 0.5 dB.
  - Edit EFF drops by no more than 0.05.
  - The sharpness ratio drops by no more than 0.05.
  - The gain holds with a second generator seed.
- **Gate.** Snapping checks (§3.1 a); training stable.
- **Expected:** a modest gain over M1-clean; uncertain against M1-paired.
- **Meaning of each outcome.**
  - Supported: C2 holds. Run the decoder-swap and M3 tests (72-h plan) to find out whether it is representational.
  - Rejected: decoder adaptation adds nothing beyond published methods. Drop C2 as a contribution.

### H8 repair training (C1)
- **Gate.** Coarse reliance drops by no more than 50%; the 84-token prefix is not harmful.
- **Expected:** a gain for B. For A+BSC, a smaller repair range.
- **Meaning of each outcome.**
  - Supported: C1 holds, and becomes the paper's central claim.
  - Rejected: repair is not trainable beyond Study 1's corruption training. The contribution falls back to H1 / H6 as an analysis.

### H9 upward feedback, controlled (H-R′)
- **Gate.** Identical calls, seeds and positions are verified by hashes.
- **Expected:** equivalent, given the flat pass curve (ARCHITECTURE.md §4.1).
- **Meaning of each outcome.**
  - Supported: run STAGE S2-5 (outcome-trained revision).
  - Rejected: upward revision is deprioritized for Study 2. H-R stays "not supported"; it is not "rejected" outside this setting.

### H10 adaptive depth
- **Expected:** no.
- **If rejected:** no controller is built.

### H11 generalization
- **Gate.** The v2 simulator tests pass. The v2 ceilings: reconstruction ILL ≤ 0.1.
- **Meaning of each outcome.**
  - Supported: this is the evidence needed before BAIR.
  - Rejected: the claim is limited to non-interacting dynamics.

### H12 training length
- **Gate.** Long runs finish.
- **Expected:** the gap persists, since the B/A ratio fell with training in Study 1.
- **Meaning of each outcome.**
  - Supported: an asymptotic advantage.
  - Rejected: the claim changes to sample efficiency.

## What would change the architecture

| outcome | architectural decision |
|---|---|
| H1 supported | keep override composition as the core of the representation; residual variants become baselines only |
| H1 equivalent, aggregation dominant | the core is learned queries; the paper must differentiate from VideoFlexTok on generation (level-parallel, robustness), not on the tokenizer |
| H3 equivalent | drop the hierarchy claim; levels are kept only for early stopping, which is itself weak (H10) |
| H7 supported, decoder swap removes the gain | C2 is a decoder method; frame it as a domain-specific improvement over RobusTok / SAD, not a representation contribution |
| H8 supported | C1 is the central contribution; the generator recipe gains the repair family; upward revision becomes unnecessary for full-budget generation |
| H9 supported | reinstate upward revision as a trained component (STAGE S2-5) |
| H11 rejected | stop before BAIR; report the scope limit |
