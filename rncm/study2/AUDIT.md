# Phase 0: independent audit of Study 1 (commit 938a0eb)

**Scope.** This audit is a code inspection plus four new analyses (A1–A4) that ran **on the CPU only**. No GPU was used and nothing was trained. The analyses used the Study 1 dev pool and saved Study 1 outputs; the final pool was not opened. All four are exploratory and post hoc, and none is a preregistered criterion. E0 FAIL and D-TECH FAIL stand unchanged. No Study 1 result file was modified.

**Analysis scripts and outputs** (`rncm/study2/audit/`):

| script | what it measures | output |
|---|---|---|
| `a1_params_flops.py` | parameters and FLOPs per module | `a1_params_flops.json` |
| `a2_natural_errors.py` | the generators' real code errors, their consequences, and re-encoding consistency | `a2_natural_errors.json` |
| `a3_blur_motion.py` | sharpness, motion energy, and the breakdown of identity failures | `a3_blur_motion.json` |
| `a4_oracle_depth.py` | an oracle bound on adaptive depth, against a best-of-2 noise control | `a4_oracle_depth.json` |

The VM's native CPU crashes (exit 3221225477) hit A2 eleven times. The script resumes from cached chunks, so the final numbers are complete. The crash entries are in `audit/cpu_crash_log_audit.jsonl`, not in the Study 1 log.

**Severity scale.**
- **High:** changes or blocks a Study 1 conclusion.
- **Medium:** weakens it or needs a control.
- **Low:** reporting, or affects interpretation only.

"Survives" says whether the Study 1 conclusion still stands.

## Summary table

| # | issue | where | severity | Study 1 conclusion affected | survives? |
|---|---|---|---|---|---|
| F1 | A's finest level is temporally coarser than the latent: (4,8,8) codes linearly upsampled to (10,8,8). A cannot represent full-rate motion detail; B can | `models.py` `A_LEVELS`, `ResidualTok.__init__` (`vq.full = (10,8,8)`); `ncm_mac/src/tokenizer.py` `up()` | **High** | B > A as a statement about learned queries vs residual multiscale | Only as "B > *this* A". A is a non-standard residual baseline: VAR-style tokenizers end at the latent grid |
| F2 | A and B differ in ≥ 8 components at once | `models.py` | **High** (known) | attribution | Already stated in REPORT_S1 §9; quantified here |
| F3 | Parameters +43%, but tokenizer FLOPs only +4.6% (encode) / +8.8% (decode) / +10% (training forward); measured step time +21%. "400k single-video FLOP equivalents" is matched in videos, not FLOPs | A1; `results/throughput_raw.json` | Medium | B > A | Yes; the compute difference is small, the parameter difference is not |
| F4 | The 84-token "budget" does not skip any computation: B's decoder runs all 340 token slots ([DROP] embeddings) and all 640 position queries; the generator runs the full 660-token sequence on every pass | `QueryTok.dec_from_q`, `AOGen.forward`; A1 | **High** for efficiency claims | "B at 84 tokens" as an efficiency result | The quality result survives. The efficiency saving is 2 of 8 passes, ≈ 11% of FLOPs at fwd2; and B at fwd1 (4 passes, 340 tokens) is both faster and better |
| F5 | Wall-clock: one generator pass costs 0.244 s and one decode 0.747 s per 256 videos, so decoding ≈ 3 generator passes. fwd1 ≈ 1.72 s vs fwd2 ≈ 2.70 s per 256 videos (1.57×), not 2× | `results/throughput_raw.json` | Medium | "4 passes suffice" | Yes as a quality statement; latency must be stated with the decoder included. Measured at batch 256 only, under GPU sharing; batch-1 latency unmeasured |
| F6 | Reconstruction alone does not explain B's advantage | REPORT_S1 §3–4 | — | | **Yes, strengthened.** At matched reconstruction (B 84-token recon ILL 0.04 / FVD 127 vs A 340-token recon 0.06 / 119), B still generates better (ILL 0.52 vs 0.66, FVD 137 vs 223). The generator-minus-ceiling gaps also favour B. Caveat: the context encoder differs too (F11) |
| F7 | Mechanism evidence (new): in B, fine codes override coarse codes at decode time; in A, coarse errors are additive and accumulate across levels | A2 (44 determined contexts) | — (finding) | | New, exploratory; see details |
| F8 | Metrics do not reward blur or reduced motion here: B's samples are *sharper* (0.76 vs 0.54 of true sharpness) and move more (0.84 vs 0.77). The arms that blur (A; C/D) score worse on ILL. ILL, DET and COV see only positions, so a blurry digit at the right place would pass them; IDN and FVD partly catch it | A3 | Medium (metric design) | | Yes |
| F9 | Adaptive depth has a small oracle bound: B oracle ILL 0.36 → 0.30 at −11% FLOPs, while best-of-2 sampling noise alone gives −0.19 | A4 | Medium | REPORT_S1 §12 item 5 ("adaptive depth supported") | **No**: the report's recommendation overstated it |
| F10 | Corrective information (H-R): n = 44 contexts (not reported); masks change same-level *and* finer visibility; the oracle-code target is non-identifiable; the upward conditional is under-trained | `s1_eval.corrective_information`; `train_masks` | **High** | "corrective information negative in every arm" | **No** as evidence against upward information. It is an invalid test, not a negative result |
| F11 | Each generator is conditioned on its *own* arm's encoder latent of the context frames | `train_gen.encode_batch` (`tok.context`) | Medium | B > A in generation | Partly: part of B's gain could come from a better context representation. Needs a control |
| F12 | f2c16 vs blind16 differ in rounds (6 vs 4), fine regeneration (1/8 vs all) and mask distribution | `models.Sampler.f2c / blind`, `run_sampler` | **High** for H-R | "H-R not supported" | **No** as a controlled test; it stands only as a comparison of two specific samplers |
| F13 | The generators were still improving at 480k videos | `runs/s1/gen_*/log.jsonl`; REPORT_S1 §10 | Medium | B > A magnitude | Ordering stable at 120k / 240k / 480k; whether the gap narrows at convergence is unknown |
| F14 | CIs cover context variation only, from one tokenizer seed and one generator seed per arm; no multiplicity correction across metrics and comparisons | `evalmetrics.paired_boot`, `s1_report.py` | **High** for confirmation | all promotions | The point estimates stand; the uncertainty about a *training-seed-level* claim is unquantified |
| F15 | Dev-pool use: monitored during training (no model selection); then heavily reused for post-hoc analyses | `train_tok.py`, `train_gen.py`, `runs/s1/*.py` | Medium | | No contamination of training or selection was found. The dev pool is now **spent** for confirmation; Study 2 needs fresh pools |
| F16 | Detector-based metrics were validated on simulator and reconstructed videos, not on degraded or generated ones | `tools/validate_metrics.py`, prereg E0 | Medium | ILL, IDN for C/D especially | Unknown; needs a degraded-video validation (STAGE S2-0a) |
| F17 | Identity failures dominate the remaining errors and are mostly "lost / morphed" digits (B 0.45, A 0.47), not swaps (0.15) | A3 | Medium (research priority) | | — |
| F18 | Code identity is unstable: 35–39% (A) and 10–32% (B) of real codes change on decode → re-encode, and 83–97% of generated codes | A2 | Medium | probes, CE comparisons, any oracle-code metric | Cross-tokenizer CE comparisons are not measures of "difficulty" |

## Details

### F1. A's temporal handicap (High)

**Code.** `A_LEVELS = [(1,2,2), (1,4,4), (4,4,4), (4,8,8)]` (`rncm/models.py:33`). `ResidualTok` sets `self.tok.vq.full = (10, 8, 8)`. `ncm_mac/src/tokenizer.py` `MultiscaleResidualVQ3D.up()` linearly resizes every level to (10, 8, 8), and `down()` area-pools the full-resolution residual to the level grid.

**Consequence.** A's finest codes average 2.5 latent frames, and frame-level motion inside each 2.5-frame window can only come from linear interpolation followed by the 3×3×3 Φ conv. B's 256 level-3 tokens cross-attend to all 640 latent positions, and its decoder maps 340 tokens to 640 positions with a learned 2-layer transformer.

**Why the design ended up this way.** Within 340 tokens, a residual 3D pyramid cannot end at the 640-cell latent grid. VAR's finest scale *equals* the latent grid; A's does not.

**Evidence that this matters.**
- A's reconstruction is 22.0 dB vs 26.3 dB.
- A's reconstructions are blurrier: sharpness 0.66 vs 0.85 of truth, motion energy 0.85 vs 0.94 (A3).

**What survives.** "B beats this residual configuration at 340 codes", not "learned queries beat residual multiscale tokenization".

**Fix in Study 2.** Residual baselines whose finest level reaches the latent grid at the same token budget:
- A_T: an encoder with temporal stride, latent (4,8,8) = 256 cells, so the finest level equals the latent;
- A_LU: a learned upsampler;
- a residual hierarchy inside the learned-query architecture (B_res).

See ARCHITECTURE.md §2.

### F2–F3. What differs between A and B, and by how much (High / Medium)

| component | A | B |
|---|---|---|
| aggregation (encoder) | fixed: area-pool of the residual onto grid cells | learned: 340 queries, 2-layer transformer cross-attending to 640 latent features |
| de-aggregation (decoder) | fixed: linear upsample + Φ conv per level, summed | learned: 640 position queries attend to 340 tokens (2 layers) |
| level composition | additive residual on one shared latent | separate tokens, block-causal (finer queries see coarser); decoder sees all tokens jointly |
| finest temporal resolution | 4 of 10 latent frames | unconstrained |
| quantizer | Euclidean EMA VQ, dead-code restart | cosine (ℓ2-normalized) EMA VQ in 32 dims, factorized 192 → 32 → 192, restart, **1,000-step continuous warm-up** then data-initialized codebook |
| level dropout | stochastic depth p = 0.5 (truncate the cumulative latent at a random level) | nested dropout p = 0.5 (finer groups → learned [DROP] embedding) |
| positional prior / init | grid by construction | queries initialized from area-pooled features of A's grid + Fourier positions |
| parameters | 5.18 M | 7.42 M (+2.24 M: query transformer 1.29 M, decoder transformer 1.39 M) |
| FLOPs (per 10-frame video) | encode 7.45 G, decode 10.09 G, train-forward 17.0 G | encode 7.80 G (+4.6%), decode 10.98 G (+8.8%), train-forward 18.8 G (+10%) |
| measured step time, batch 16, fp16 | 0.123 s | 0.149 s (+21%) |
| tokenizer training | 25,000 steps × 16 = 400k videos | the same |
| context latent fed to the generator | A's conv encoder (pre_norm) | B's conv encoder (pre_norm), trained under B's objective |

**FLOP split.** The convolutional encoder and decoder account for about 88% (encode) and 87% (decode) of B's tokenizer FLOPs. The extra parameters sit in FLOP-cheap transformers (A1). A *parameter-matched* residual baseline is therefore not *compute-matched* in the same way, and both are needed.

**Data exposure** is identical: same `Source` seeds per stream, same step counts, same batch. Tokenizer arms see the same videos in the same order up to the RNG consumed by dropout.

### F4–F5. Token budget, passes and real latency (High for efficiency claims)

**What the code computes.**
- `QueryTok.decode(..., upto=2)` replaces the dropped level-3 tokens with `self.drop + tpos`, and the decoder still runs 640 queries over 340 keys. A1: decode FLOPs at upto = 2 equal those at full (10.98 G).
- `AOGen.forward` embeds all 340 code slots (masked ones as MASK) plus 320 context tokens on every pass: 13.2 GFLOP per pass whatever the mask.
- Truncating the sequence to context + 84 tokens would cost 7.9 G per pass. That configuration was never trained and is not equivalent: the generator saw MASK placeholders for the finer levels.

**Measured.** `results/throughput_raw.json`, batch 256, fp16, shared GPU: generator pass 0.244 s, decode 0.747 s.

**Latency per 256 videos, generator + decode** (computed from those measurements):

| setting | passes | tokens | latency | ILL (B) |
|---|---|---|---|---|
| fwd1 | 4 | 340 | 1.72 s | 0.341 |
| fwd2 | 8 | 340 | 2.70 s | 0.360 |
| fwd2 prefix | 6 | 84 | 2.21 s | 0.519 |
| fwd4 | 16 | 340 | 4.65 s | 0.371 |

**Conclusion.** fwd1 at the full budget dominates the 84-token setting on both quality and latency. The 84-token result is a statement about **what the coarse prefix encodes**, not about efficiency. The 4-vs-8-pass result is a real 1.57× throughput gain at batch 256. Batch-1 latency, peak memory and a truncated-sequence generator were not measured; STAGE S2-0b measures them.

### F6. Can reconstruction quality alone explain B's generation advantage? (No)

Three pieces of evidence:
- (i) **Matched reconstruction.** B's 84-token reconstruction (PSNR 22.1, ILL 0.04, FVD 127) roughly equals A's full reconstruction (22.0, 0.06, 119). Yet B's 84-token *generation* is better than A's full generation: ILL 0.52 vs 0.66, DET 2.13 vs 2.74 px, FVD 137 vs 223 (REPORT_S1 §4).
- (ii) **Gap to the ceiling.** Generator-minus-own-ceiling gaps are smaller for B (ILL 0.34 vs 0.61; REPORT_S1 §3).
- (iii) **Sharpness.** B's generations lose less sharpness relative to their own reconstructions: 0.762 / 0.846 = 0.90 vs 0.536 / 0.656 = 0.82 (A3).

**Alternative explanations still open.**
- (a) Fewer tokens to generate at budget 84.
- (b) B's context latent (F11).
- (c) Error tolerance of the decoder/hierarchy (F7). This is the leading candidate.

### F7. Mechanism evidence: override vs additive composition (new finding, exploratory)

**Data.** A2, on the 44 dev contexts whose futures are fully determined. The tokenizer's code of the recorded future is the only correct answer here, at least in decoded space.

**Method.** Start from the oracle code set. Replace level g with the generator's fwd2 codes ("natural"), or the same positions with uniformly random codes ("random"). Decode and score.

| level substituted | A: PSNR vs clean, natural / random | A: position error px, natural / random | B: PSNR vs clean, natural / random | B: position error px, natural / random |
|---|---|---|---|---|
| none (oracle recon) | — | 1.18 | — | 0.97 |
| 0 | 31.1 / 28.6 | 1.28 / 1.27 | **42.9 / 39.9** | **0.97 / 0.96** |
| 1 | 28.2 / 26.0 | 1.25 / 1.43 | **43.9 / 40.0** | **0.97 / 0.96** |
| 2 | 26.4 / 24.0 | 1.40 / 1.58 | **36.5 / 30.3** | **1.00 / 0.98** |
| 3 | 20.5 / 19.1 | 1.79 / 2.61 | 20.3 / **14.0** | 1.90 / **5.45** |
| all levels (the actual sample) | — | **2.73** | — | **2.01** |

Mismatch with the oracle codes is 84–98% at every level in both arms, so code identity is not the right error measure (F18). Natural errors are closer to the oracle in code-embedding space than random ones: A 0.69–0.80 of the random distance, B 0.49–0.75.

**Readings.**
1. **In B, levels 0–2 are almost ignored at full decoding.** Even *random* coarse codes leave positions unchanged (0.96–0.98 px vs 0.97). The finest level carries a complete re-description, and the coarse codes act on the output only through the generator's conditioning. In A, coarse errors move the output (PSNR 26–31 dB).
2. **Errors accumulate across levels in A but not in B.** A's full sample (2.73 px) is much worse than its worst single-level substitution (1.79); B's (2.01) is close to its level-3 substitution (1.90).
3. **B's decoder is highly selective.** Random level-3 codes are catastrophic (5.45 px), while the generator's actual level-3 errors are mild (1.90). For A the contrast is small (2.61 vs 1.79). So B's generator errors fall in a "harmless" region of the code space far more than random corruptions do. This is why random-corruption robustness (REPORT_S1 §6) understates the difference between arms: natural and random errors differ by arm.

**Limits.**
- n = 44 contexts, biased towards futures with no random events.
- One seed.
- Position error and PSNR only.

STAGE S2-3a repeats this with ≥ 512 determined contexts from a fresh pool and adds ILL and IDN.

### F8. Do the metrics reward blur, reduced motion or easy decoding? (A3)

Relative to the simulator truth, over 2,048 dev contexts:

| item | sharpness | motion energy | ink | IDN | of which swap | of which lost / morphed |
|---|---|---|---|---|---|---|
| A recon | 0.66 | 0.85 | 1.00 | 0.017 | 0.014 | 0.014 |
| A fwd2 | 0.54 | 0.77 | 0.96 | 0.493 | 0.148 | 0.469 |
| B recon | 0.85 | 0.94 | 1.00 | 0.007 | 0.007 | 0.006 |
| B fwd2 | 0.76 | 0.84 | 0.97 | 0.473 | 0.154 | 0.451 |
| C fwd2 | 0.42 | 0.69 | 0.99 | 0.702 | 0.407 | 0.701 |
| D fwd2 | 0.35 | 0.65 | 1.00 | 0.858 | 0.525 | 0.858 |

- **No arm wins by blurring.** The ordering on ILL matches the ordering on sharpness.
- **Design weakness.** ILL, DET and COV use only the detected positions. A blurred digit at the right position passes them, and a sharp digit with a morphed glyph passes ILL.
- **Study 2 additions:**
  - report a sharpness ratio and a motion-energy ratio for every item;
  - require that no "supported" generation claim coincide with a sharpness ratio drop of more than 0.05;
  - keep FVD and IDN as primary metrics.
- **Diversity.** The spread ratio is 0.91 for B and 0.95 for A. B is slightly less diverse; COV (recall over valid futures) is higher for B.

### F9. Adaptive depth: oracle bound (A4)

**Valid per-context oracle.** `gen_budget2` is the 84-token prefix of the *same* fwd2 sample as the 340-token result. Stopping at 84 tokens is therefore a valid per-context choice whenever the prefix is already legal (ILL = 0).

**Results.**
- For B, 48% of contexts are legal at 84 tokens.
- With an oracle, ILL goes 0.360 → 0.301 (−0.06), FLOPs go 116.7 → 104.0 G (−11%), and DET gets worse (1.64 → 1.78 px).
- The −0.06 comes entirely from the 6% of contexts where adding level 3 *breaks* a legal prefix.
- Choosing the better of two *independent* full samples (fwd1 vs fwd2) gives −0.19: three times the depth oracle, and it is pure sampling-noise selection.
- For A, the depth oracle gains 0.002.

**Conclusion.** At this scale, adaptive depth has little intrinsic value and little compute to save. The REPORT_S1 §12 recommendation that adaptive depth is "supported by the budget results" is not borne out.

**A useful by-product:** a selection signal with best-of-2 headroom of 0.19 ILL exists. Any *validity-aware* selection or revision has that much room; blind resampling does not.

### F10. The corrective-information diagnostic (High)

**Code.** `s1_eval.corrective_information`.

1. **n = 44.** `det_ctx = flatnonzero(ev.det.all((1, 2)))[:512]` keeps the dev contexts whose future is fully determined. Only **44 of 2,048** qualify. The JSON records this, but REPORT_S1 §7 does not.
2. **Two things change at once.** `lp_coarse` masks `gid >= g`, i.e. the whole of group g *and* all finer groups, while `lp_full` masks only position i. The difference therefore changes access to the other same-level tokens as well as the finer ones. The user's reading is correct.
   - **Correct contrast:** CI_fine(i) = log p(c_i* | y, c_{coarse \ i}, c_{fine}) − log p(c_i* | y, c_{coarse \ i}, fine masked). Every other coarse token is visible in both terms.
3. **The target is non-identifiable.**
   - The draft's coarse codes differ from the oracle code in 90–98% of positions, even for determined futures. In A, 35–39% of the oracle codes themselves change on decode → re-encode (F18).
   - So "log p(oracle code)" scores agreement with one of many near-equivalent codes, and, in B, a code the decoder largely ignores (F7).
   - The target must be consequence-based (the decoded validity of the revision) or use the code's decoded equivalence class.
4. **The conditional is under-trained.**
   - The upward conditional p(c_coarse | fine visible) appears in training only in the "single group" mask family: 15% of samples, half of them for groups 0–1.
   - The f2c sampler's 2-token coarse blocks straddle groups 0 and 1 in 34% of rounds (64/190). Such masks, with everything else visible, essentially never occur in training (the AO family would need about 2 of 340 masked, probability < 0.4%).
   - The negative "upward_on_real_codes" for B (−0.094 nats, CI excludes 0) says the model's conditionals with finer codes visible are miscalibrated. It does not say finer codes lack information about coarser ones; in B the encoder is block-causal, so they must carry some.
5. **A structural point.** The fine draft was generated *from* the draft coarse codes, so it is evidence *for* the wrong coarse code. A self-consistent model's posterior p(coarse | fine draft) should return the draft. Upward information can correct a coarse error only if the fine draft carries independent evidence, such as computation that exposed an inconsistency. Study 1's design did not ask whether such evidence exists.

**Verdict.** "Corrective information is negative in every arm" is not evidence against upward feedback. It is the output of a test with four validity problems. H-R stays "not supported by the samplers run", **not** "rejected".

### F11. Context conditioning differs by arm (Medium)

`train_gen.encode_batch` uses `tok.context(x[:, :5])`, which is `pre_norm(enc(x5))` of *the arm's own* encoder. The encoder architecture is identical, but its weights were trained under different objectives. Part of the generation difference may come from how informative the context latent is.

**Control.** Train generators for A's and B's codes conditioned on one shared context encoder: a frozen copy of one arm's encoder, or a separately trained context encoder. STAGE S2-2 includes this as a single-difference arm.

### F12. f2c16 vs blind16 (High for H-R)

**Verified in `models.Sampler`.**

| sampler | draft | rounds | each round | passes |
|---|---|---|---|---|
| f2c16 | `forward(1)` (4 passes) | 6 | redraw a random 2-token block of G0 ∪ G1 given everything; then redraw a random 1/8 of G2 and of G3 given everything | 4 + 12 = 16 |
| blind16 | `forward(1)` | 4 | mask a 2-token coarse block **and all of G2 + G3**, redraw the block given the other coarse codes; then regenerate G2, then G3, forward (1 pass each) | 4 + 12 = 16 |

The two differ in:
- the number of revision rounds (6 vs 4);
- how much of the fine level is regenerated (1/8 vs all);
- how consistent the fine level is with the revised coarse codes afterwards (f2c leaves 7/8 of the fine codes generated under the *old* coarse codes);
- the training-distribution coverage of their masks (F10.4).

Only the pass count is matched. ARCHITECTURE.md §4.2 specifies the controlled pair.

### F13. Were the generators sufficiently trained? (Medium)

ILL at 120k / 240k / 480k videos:

| arm | 120k | 240k | 480k |
|---|---|---|---|
| A | 0.97 | 0.83 | 0.66 |
| B | 0.69 | 0.48 | 0.36 |

- The ratio B/A falls from 0.71 to 0.58 to 0.55, so B's relative advantage *grew* with training. It is not evidence that B merely learns faster.
- Neither curve has flattened, and the 120k and 240k checkpoints sit mid-schedule, not at the end of a cosine schedule.
- Absolute levels are far from the ceilings (B ILL 0.36 vs ceiling 0.02).

**Study 2:**
- at least one long-training pair (A and B at 1.44M videos);
- a learning-curve comparison with schedules that *end* at each budget.

### F14. Uncertainty (High for confirmation)

**What the intervals cover.** `paired_boot` resamples contexts only. Each arm is one tokenizer seed and one generator seed, so the CIs ignore seed-to-seed variation, which is often the largest source of variance for VQ tokenizers (codebook dynamics).

**Multiplicity.** None:
- 4 metrics × 5 preregistered comparisons;
- plus secondary comparisons;
- the promotion rule needed specific metrics to pass, at 95% per metric.

**What survives.** The B-vs-A effects are large: ILL improvement 0.46 [0.42, 0.50] against an MES of 0.10. Unless seed variance is very large, they would probably survive, but that is not established.

**Study 2:**
- ≥ 3 independent pipelines (tokenizer seed + generator seed) for principal comparisons;
- a hierarchical bootstrap (seeds, then contexts);
- sign consistency in every seed;
- Holm correction within each stage's primary family (EXPERIMENT_ROADMAP.md §0).

### F15. Contamination of held-out pools (Medium)

**Searched:** `train_tok.py`, `train_gen.py`, `s1_eval.py`, `s1_report.py`, `runs/s1/*.py`, the prereg.

**Where the dev pool was used:**
- tokenizer monitoring: dev 0–255, plus 256 held-out pairs from a dev-derived seed;
- generator monitoring: dev 0–511;
- the visual record: dev 1024–1031;
- all evaluation: dev 0–2047, and held-out classes from seed dev + 1.

**What did not use it:**
- No checkpoint was selected on dev; all arms use their final checkpoint.
- The E0 fixes (cosine VQ, warm-up, content init, restarts) were found on overfit training sets.
- The metric thresholds were calibrated on metric_cal (simulator only).
- The final pool: `splits.seed('final')` raises an error, and `results/final_openings.jsonl` does not exist.

**Conclusion.**
- No leakage into training or selection was found.
- The dev pool has been used for many post-hoc analyses (decoder robustness, A2–A4, figures), so it should be treated as a *development* pool from now on.
- Study 2 needs fresh pools: dev2 for development and confirm2, opened once per stage decision (EXPERIMENT_ROADMAP.md §0.3).

### F16. Are the identity and legality metrics reliable on generated and degraded videos? (Medium)

**What was validated.** The locator, the legality checker and the identity test were validated on simulator videos (metric_cal) and on reconstructions (the ceiling items: recon IDN 0.007–0.017, ILL 0.02–0.06). The dev floor of the detector-based ILL is 2.9% on true videos (REPORT_S1 §10).

**What was not.** No validation on blurred, ghosted, morphed or partially erased digits, which is what generators produce. C and D's ILL of 0.97 may be partly detector failure on blur. B's improvement could include easier detection of sharper digits; that would still be a real quality difference, but the metric would over-weight it.

**Study 2.** STAGE S2-0a (CPU): degrade simulator videos synthetically with known positions; measure locator error and the false-alarm / miss rates of ILL and IDN by degradation type and strength. The degradations are blur levels, double / ghost digits, glyph interpolation towards another digit, jitter, and frozen motion. A metric is used as primary only in the range where it is validated.

### F17. Identity is the dominant remaining failure (Medium, priority)

- IDN for the generators is 0.47–0.49, against ceilings ≤ 0.017. About 95% of these failures are "lost / morphed" (A3).
- It does not change with passes and is slightly worse at 84 tokens.
- The glyph must be carried from the context frames through the generator into the finest codes.
- A cheap control in Study 2: does conditioning the decoder on the context frames (a known technique, iVideoGPT-style conditional tokenization [M]) remove most of the identity failures? If it does, it is a large confound for any representation claim about identity.

### F18. Code identity is unstable (Medium)

On decode → re-encode (A2):

| | level 0 | level 1 | level 2 | level 3 |
|---|---|---|---|---|
| A, real codes | 35% | 37% | 38% | 39% |
| B, real codes | 10% | 21% | 30% | 32% |
| A, generated codes | 93% | 87% | 83% | 85% |
| B, generated codes | 97% | 95% | 94% | 89% |

Many code sets decode to near-identical videos; RecaP reports 55% agreement for images.

**Consequences.**
- (a) Per-token CE across tokenizers measures prediction among synonyms, not difficulty.
- (b) Any oracle-code metric (corrective information, probes, "mismatch rate") is a poor proxy.
- (c) Error analyses must be in decoded space.

## Additional checks that found no problem

- **Resume equivalence and RNG state.** PASS (`results/s1/resume_repro.json`). Ledger accounting includes failed and crashed attempts (`tools/supervise.py`).
- **Data streams.** Tokenizer and generator training draw from fixed seeds (`Source(10_000 + seed·1000)`, `Source(20_000 + …)`) and MNIST *train* glyphs. Evaluation sets use MNIST *test* glyphs (`EvalSet` → `digits(False)`). So generalization across glyph sets is part of every evaluation.
- **Held-out class pairs.** Excluded from training (`mode="train"`). M4 held-out-minus-in-distribution differences are small (ILL +0.02 A, +0.007 B).
- **Generator recipe.** Identical across arms: masks, 10% visible-code corruption, optimizer, steps, seeds.

## What Study 1 genuinely established (after this audit)

On a two-digit coupled simulator, with one seed, on the dev pool, exploratory:

1. With one fixed level-parallel generator recipe, the learned-query hierarchy B produces much more valid, sharper and better-covering futures than the specific residual tokenizer A, at 340 codes. The gain exceeds what reconstruction quality explains.
2. One pass per level is enough in every arm. fwd1 is the best quality/latency point, at 1.57× the throughput of fwd2 with the decoder included.
3. Training the decoder on mixed token pairs (C, D) makes it fragile and destroys generation.
4. In B, the decoded output is nearly insensitive to coarse codes once fine codes are present, and coarse generation errors do not accumulate. In A they do (n = 44, exploratory).

## What remains confounded or untested

1. Which of the A/B differences produces item 1. A's temporal handicap (F1) and the context encoder (F11) are the first suspects.
2. Seed variance.
3. Training length.
4. Whether upward feedback helps. Study 1's tests were invalid (F10, F12).
5. Metric validity on degraded videos.
6. Anything beyond two digits.
