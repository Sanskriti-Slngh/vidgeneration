# Study 3, Phase 0: remaining audit of Study 2 (D1 mask exposure, CI_fine candidate set)

Date: 2026-12-26. CPU only. No GPU, no checkpoint loaded, no sample generated, no sealed pool opened.
Scripts:
- [phase0_masks.py](phase0_masks.py) produced [mask_exposure.json](../../results/s3/phase0/mask_exposure.json).
- [phase0_posthoc.py](phase0_posthoc.py) produced [posthoc_phase0.json](../../results/s3/phase0/posthoc_phase0.json).

Everything below is post hoc. **No measured Study 2 outcome and no preregistered verdict is changed.** Only the
*interpretation* of one diagnostic is corrected. A dated correction note was added to REPORT_S2.md §2.4 and §5.2. The
original text is kept.

---------------------------------------------------------------------------------------------------------------------
## 1. The reviewer's claim, verified by instrumenting the actual sampler

### 1.1 Method
- The real Study 2 sampling code (`csampler.CSampler`, `csampler.regenerate`, `h9_ci.h9_run`, `h9_ci.round_sets` and
  the CI_fine conditionals of `h9_ci.ci_stage`) was run with a recording stand-in for the generator.
  - The stand-in logs every mask passed to `gen(ctx, codes, mask)` and the positions drawn in that pass, and returns
    zero logits.
  - The only other change is that `h9_ci`'s module-level device was pointed at the CPU.
- Each recorded 340-bit mask was scored analytically under `models.train_masks`, the training distribution of every
  Study 1 and Study 2 generator except B_fine:

  P(mask) = 0.5 · P_forward + 0.35 · P_any-order + 0.15 · P_single, where P(cosine_count(n) = h) = (2/π)[acos((h−1)/n) − acos(h/n)] and subsets are uniform given the count.

- The analytic signature probabilities were checked against 10^6 draws of the real `train_masks`. Every signature agrees
  (max |z| = 1.94).
- "Neighbourhood" is the mass of training masks whose hidden fraction is within 0.125 of the pattern's in every group.

### 1.2 What D1's masked condition actually presents (k = 1, s = 1, `regenerate(..., levels=(2, 3), hide_prefix=True)`)

Pattern notation: per group G0/G1/G2/G3; H = fully hidden, v = fully visible.

| pass | pattern | targets | exact P under `train_masks` | expected training draws (480k / 240k) | neighbourhood |
|---|---|---|---|---|---|
| masked, pass 1 | H/H/H/H | all 64 of G2 | **7.46%** | 35,800 / 17,900 | 14.6% |
| masked, pass 2 | H/H/v/H | all 256 of G3 | **7.8 × 10⁻⁷⁴** | 0 / 0 | **0** |
| gen (normal), G2 pass | v/v/H/H | all 64 of G2 | 1.41% | 6,760 / 3,380 | 5.3% |
| gen (normal), G3 pass | v/v/v/H | all 256 of G3 | 0.91% | 4,390 / 2,200 | 6.3% |

**The reviewer is correct on both counts.**
- G2 is generated with every group hidden, including G2 and G3.
  - This is exactly the mask of the first pass of *every* forward draft, and the most frequent single pattern in
    training.
  - It is 5.3× **more** frequent than the normal G2-generation mask, not rarer.
  - The loss is on every hidden position, so each of these draws trains the G2 heads.
- G3 is generated with G0/G1 hidden and G2 fully visible.
  - `train_masks` can produce this only through an any-order draw that happens to hide exactly those 276 positions,
    probability 10⁻⁷³.
  - It is **never** trained: no training mask lies within 0.125 of it in every group.

**What `s2_analyze.mask_freqs` measured instead.**
- "Levels ≤ 1 hidden while level 2 partly visible" (0.16%) is G0, G1 and G3 fully hidden with *at least one* G2 position
  visible.
  - Its mass comes almost entirely from near-all-hidden any-order masks with one or two G2 positions visible.
  - The fully-visible-G2 member that pass 2 actually uses has probability 10⁻⁷³.
- The 11% comparator, "generate level 2, later passes", is a family the s = 1 sampler never uses.
- The **70× ratio therefore describes neither pass** and should not be read as a measure of how far the masked condition
  is from training.

**Other k values (Study 1 A, B, full D1 plan), same instrumentation:**

| condition | passes (pattern → targets) | training exposure |
|---|---|---|
| k = 2 masked C3 | H/H/H/H → G3 | 7.46%: entirely in distribution |
| k = 1 masked C2 | H/H/v/H → G3 | never |
| k = 0 masked C3 | H/H/H/H → G1; H/v/H/H → G2; H/v/v/H → G3 | the last two never (2 × 10⁻³⁰, 5 × 10⁻⁸³) |
| k = 0 masked C2 | H/v/v/H → G3 | never |
| any k, prefix visible (oracle / other / random / altvalid / crand / cnat / cdraft) | the normal forward patterns | in distribution |

Prefix-visible conditions present normal masks but out-of-distribution *values*. Training corrupts 10% of visible codes
uniformly; "random" corrupts 100% of the prefix, and "other" is a consistent code set from another context.

**B_flat remains a mask-matched control.**
- It uses the same groups, the same `train_masks` and the same D1 sampler, so it receives exactly the same masks as B.
- The REPORT_S2 statement that B_flat is "equally off-distribution" stays correct. The reason is now exact rather than
  approximate.

### 1.3 Post hoc decomposition of the masked effect by pass (Study 1 A and B; saved items only)
Paired differences against the draft (D1 "gen"), bootstrap over contexts. dev2 has 2,048 contexts; det2 has 512.

| arm | item | what differs from gen | ΔILL | ΔIDN | Δ dist. to truth (px) | Δ dist. to alt. future (px) | Δsharpness | ΔDET (det2) |
|---|---|---|---|---|---|---|---|---|
| B | k2 masked C3 | G3 drawn from the context-only conditional, **in-distribution mask** | **+0.171** [0.146, 0.197] | **+0.219** [0.194, 0.242] | **−1.04** [−1.15, −0.93] | −0.84 | −0.050 | −0.06 [−0.11, −0.02] |
| B | k1 masked C2 | G3 under the **never-trained** mask; G2 = draft (coordinated) | +0.012 [−0.010, 0.035] | +0.132 [0.109, 0.154] | −0.55 [−0.62, −0.47] | −0.53 | −0.021 | −0.07 [−0.11, −0.04] |
| B | k1 masked C3 (the D1 M condition) | both of the above for G2 then G3 | +0.061 [0.035, 0.085] | +0.136 [0.111, 0.161] | −0.95 [−1.08, −0.81] | −0.77 | −0.038 | −0.09 [−0.14, −0.04] |
| B | k1 oracle C2 (reference) | G3 regenerated in distribution, true G0–G2 | −0.100 | −0.052 | −4.48 | −0.24 | −0.011 | −0.19 |
| A | k2 masked C3 | in-distribution, context-only G3 | **+0.137** [0.117, 0.157] | **+0.108** [0.084, 0.133] | +0.19 [0.11, 0.27] | +0.15 | −0.040 | −0.07 [−0.12, −0.03] |
| A | k1 masked C2 | never-trained mask only | +0.011 [−0.005, 0.026] | +0.002 [−0.015, 0.018] | −0.00 [−0.04, 0.04] | −0.01 | −0.003 | −0.03 [−0.06, −0.01] |
| A | k1 masked C3 | both | +0.108 [0.086, 0.131] | +0.050 [0.024, 0.077] | −0.53 [−0.65, −0.41] | −0.52 | −0.026 | −0.18 [−0.23, −0.12] |

**Reading (post hoc, Study 1 checkpoints, one seed):**
1. **Hiding an earlier draw degrades samples even when every mask is in distribution.**
   - k2 masked C3 uses only the most common training mask. It produces the largest legality and identity losses in both
     arms.
   - Mask-distribution shift is therefore **not necessary** for the masked degradation.
   - The operative change is that a whole group is drawn in one parallel pass from conditionals that share no earlier
     sampled decision. The draws are conditionally independent given the context alone.
2. **The never-trained pass matters in B and barely in A.**
   - In B, k1 masked C2 accounts for most of the identity loss of the full masked condition (+0.13 of +0.14) and about
     half of its movement toward the mean (−0.55 of −0.95 px).
   - In A it changes nothing measurable.
   - So mask shift is a plausible *part* of B's effect and is not needed to explain A's.
3. **Masked samples move toward the centre of the plausible futures.**
   - In B, distance to the true future and to an alternative valid future both fall, which is what samples near the mean
     of the outcome distribution would do.
   - This is consistent with the coverage and spread losses in REPORT_S2 §2.4, and with the slight DET *improvement* on
     det2: when the future is determined, the mean is the truth.
4. **Decoder inconsistency (explanation D) is present in every masked row.**
   - The decoded code set always combines the draft's prefix with dependents generated without it.
   - The sharpness loss could come partly from this, and it is not separated here.
5. **Limits.**
   - Coverage and spread were measured only for k1 masked C3, so coverage itself cannot be decomposed. The distance to
     truth and to the alternative future is a proxy.
   - The decomposition exists only for the two Study 1 generators. The 240k arms have core D1 items (k = 1, C3) only.

### 1.4 Corrected interpretation (replaces competing explanation (a) of REPORT_S2 §2.4 as an *interpretation*; the numbers there stand)
- The masked condition is two passes, one in distribution and one never trained.
  - The coverage narrowing cannot be attributed to "a 70× rarer mask family".
  - The direct description is: **G2 is sampled without any shared earlier draw (in-distribution mask), and then G3 is
    sampled under a mask the generator never saw.**
- On Study 1 A and B, the in-distribution part alone reproduces most of the legality and identity damage.
  - This strengthens explanation (b), the removal of shared earlier randomness or decisions, relative to (a).
  - It does not decide between "the coarse codes carry information about which future" and "any shared earlier draw
    coordinates the parallel draws". That is Study 3's Phase 3 question.
- The "decisive next experiment" in REPORT_S2 §2.4 asked for "a masked-prefix condition that appears in training at its
  D1 frequency". The corrected specification is: train the generator on the H/H/v/H pattern (dependents given a visible
  G2 with G0/G1 hidden) at a stated rate, *and* separately control the all-hidden parallel draw.
  - In Phase 3 this is arm G-MASK (MECHANISM.md §3.3), which makes pass 2 in distribution.
  - What remains of the masked − gen gap in G-MASK is then the effect of drawing G2 with no shared earlier draw.
  - G-FLAT and G-NOISE separate that from coarse-first order and from shared randomness as such.
- Preregistered verdicts are unaffected.
  - M (D1-core) is defined as the DET difference of exactly this condition. Its measured values and classes stand.
  - Only the §2.4 sentence attributing a possible effect to a "70× rarer" family is superseded.

### 1.5 H9 and CI_fine masks (same instrumentation)

| condition | pattern | exposure | REPORT_S2 said |
|---|---|---|---|
| H9 feedback pass 1, block in G0 | 2h/v/v/v | signature 0.65% (exact pattern 0.11%) | 0.66% ✓ (signature level) |
| H9 feedback pass 1, block in G1 | v/2h/v/v | signature 0.15% (exact pattern 0.0013%) | 0.15% ✓ |
| H9 blind pass 1, block in G0 | 2h/v/H/H | 3 × 10⁻³²: never | 0.0% ✓ |
| H9 blind pass 1, block in G1 | v/2h/H/H | signature 0.50% | 0.50% ✓ |
| H9 pass 2, variant "full" | v/v/H/H | 1.41% | not reported |
| H9 pass 2, variant "eighth" | v/v/8h/32h | signature 8 × 10⁻⁶ (any-order only); neighbourhood 5.9% | **not reported** |
| CI_fine, G0 token, fine visible | 1h/v/v/v | signature 0.60% | not reported |
| CI_fine, G0 token, fine hidden | 1h/v/H/H | 10⁻³³: **never** | **not reported** |
| CI_fine, G1 token, fine visible | v/1h/v/v | signature 0.15% | not reported |
| CI_fine, G1 token, fine hidden | v/1h/H/H | signature 0.50% | not reported |

New facts:
1. The "eighth" variant's fine pass in H9 uses a per-group count split that only any-order masks produce. It is near
   typical any-order fractions (neighbourhood 5.9%) but not an exact trained family.
2. For the four G0 tokens, CI_fine compares a trained conditional (fine visible) with a **never-trained** one (fine
   hidden), so the G0 part of CI_fine is confounded by mask shift. The G1 part, 16 of the 20 positions per context, is
   not. See §2.3.

---------------------------------------------------------------------------------------------------------------------
## 2. CI_fine: preregistered vs implemented candidate set, and the incomplete probability mass

### 2.1 Distinctions between prereg/S2.md §5.2 and `h9_ci.ci_stage` / `s2_analyze.ci_fine`

| # | prereg | implementation | consequence |
|---|---|---|---|
| 1 | Candidates: "top-16 codes under each of the two conditionals, plus the oracle code" (≤ 33 per case) | Union of the top-16 under all **four** conditionals ({oracle, draft} base × {fine visible, hidden}), plus the oracle **and** the draft code (≤ 66; mean 22.9 after de-duplication), shared by cases (a), (b), (c) | A superset of the prereg set for every case. Class sums (lower bounds) are ≥ the prereg version in both terms, with no systematic sign. Including the draft code is required for case (c) to be defined at all. |
| 2 | Class: substitution "into the oracle code set" | As prereg, for **all** cases | For (b) and (c), the probabilities are conditionals given the **draft's** other coarse and fine tokens, but class membership is judged in the **oracle** context. The (c) class is therefore not the draft's own consequence class. Literal to the prereg, conceptually mismatched. |
| 3 | Distance: "within 1.0 px (mean over frames and digits)" | Mean over frames and digits after taking the better of the two digit-to-track assignments (swap-invariant) | Slightly larger classes than a fixed assignment would give. Identity is checked separately by IDN. |
| 4 | "and whose IDN outcome is unchanged" | IDN computed only for position-equivalent candidates. NaN = NaN counts as unchanged (both undeterminable) | Equivalent to the prereg conjunction. |
| 5 | Average "per context" | Mean over the 20 coarse positions per context, then bootstrap over 128 contexts | G0 (4 positions) and G1 (16) weighted per position. G0's fine-hidden term is never trained (§1.5). |
| 6 | "Covered probability mass is reported" | Reported as about 0.60 (B) and 0.66 (A) | Reported, but its consequence was not evaluated: §2.2. |
| 7 | Reference: oracle-coarse regeneration with fixed noise | As prereg (noise keyed by context, identical for every candidate) | None. |

### 2.2 Consequence of the incomplete candidate mass
- For each position, the true class probability P_class lies in [lb, lb + u], where lb is the in-class candidate mass and
  u = 1 − (candidate mass) is the uncovered mass.
- The preregistered estimator, log lb_full − log lb_hidden, is a difference of two lower bounds. It is **not** a bound
  on CI_class, and its sign is not guaranteed.
- The identified interval is [log lb_f − log(lb_h + u_h), log(lb_f + u_f) − log lb_h].

| arm | uncovered mass (mean) | conditional entropy (nats) | class share of candidates | class (c), prereg estimator | class (c) identified interval of the per-context mean | extrapolated (uncovered codes in class at the candidates' rate) |
|---|---|---|---|---|---|---|
| B | 0.40 | 4.5 (≈ 90 effective codes) | 97.2% | −0.022 [−0.096, 0.040] | **[−1.31, +1.29]** | −0.002 [−0.022, 0.013] |
| A | 0.34 | 4.1 | 89.6% | −0.021 [−0.062, 0.017] | **[−1.05, +1.01]** | −0.016 [−0.039, 0.007] |

Bootstrap CIs on the interval endpoints are ±0.25 or less and are omitted. Case (a): B [−0.60, +0.58], A [−0.54, +0.55].

Class membership by the candidate's rank under the fine-hidden conditional:
- B: 97.7% (rank 1), 97.6% (2–4), 97.2% (5–16), 96.5% (17–64), 83.8% (> 64).
- A: 93.0%, 90.7%, 89.6%, 87.4%, 77.4%.

**Consequences:**
1. **The sign of CI_class is not identified by the saved data.**
   - The prereg classes (b) and (c) point estimates are inside an interval of width more than 2 nats.
   - The preregistered statement "precondition not met" remains true as a statement about the preregistered estimator.
     It must not be read as evidence that the true quantity is ≤ 0.
2. **The consequence classes are nearly saturated.**
   - At 1.0 px, almost every plausible substitution of one coarse token is downstream-equivalent once G2–G3 are
     regenerated: 97% in B and 90% in A, falling only slowly with rank.
   - If the uncovered codes behave like the candidates, class mass is close to 1 under both conditionals, and CI_class ≈ 0
     by construction (extrapolated column).
   - In that regime CI_class cannot be large in either direction. The test had little room to detect a positive value at
     this class definition, independent of the generator.
   - This agrees with H9's 93–98% block code change rates with flat outcomes: single coarse tokens rarely decide the
     tracked future in these checkpoints.
3. **The exact-code CI_fine is unaffected by coverage and keeps its sign.**
   - B (a) exact: −0.067 [−0.086, −0.047] overall; −0.078 on G0 (mask-confounded) and **−0.064 [−0.085, −0.042] on G1
     (both masks trained)**. So B's negative exact result does not rest on the never-trained G0 mask.
   - A (a) exact: +0.006 overall; G0 +0.054 [0.013, 0.095] (mask-confounded), G1 −0.006 [−0.031, 0.019].
   - A's only non-zero exact cell is the confounded one.
4. **The H9 verdict stands.**
   - It is "not supported, not formally rejected". Formal rejection needed every cell equivalent and CI_fine (c) ≤ 0;
     neither held.
   - The audit adds a reason not to over-read the CI_fine half of that rule: with 34–40% of the mass uncovered, the class
     version could not have established ≤ 0 or > 0 without scoring the uncovered codes.

### 2.3 What a valid CI_fine needs (carried into Study 3's preregistration draft)
- Score the **full** class mass, or importance-sample the uncovered codes with a stated budget and an unbiased estimator.
- Define the class in the **same** context as the probabilities: the draft's own context for (b) and (c).
- Use only positions whose two conditionals are both trained masks, or train the needed masks.
- Report a class-saturation statistic: the share of the probability mass in the class under each conditional. A test
  whose classes cover more than 90% of the mass under both conditionals is declared uninformative before looking at the
  difference.

---------------------------------------------------------------------------------------------------------------------
## 3. What changes for Study 3
1. A study claiming that coarse tokens "organize uncertainty" must separate three mechanisms:
   - **information**: the coarse codes say which future;
   - **coordination**: a shared earlier draw, whatever its content, breaks the conditional independence of parallel
     draws;
   - **mask exposure**: the generator was never trained on the probe's mask.
   Study 2's masked condition mixes all three, and on Study 1 B also mixes in decoder inconsistency.
2. Every probe mask in Study 3 is checked by `phase0_masks.exposure()` before it is used. A probe whose pattern has zero
   training exposure is either trained explicitly at a stated rate or not used. This is a unit-tested gate (prereg draft
   §G5).
3. CI_fine-style quantities are replaced, in Phase 3, by quantities measured on simulator event variables (bounce
   outcomes). These have no candidate truncation.
