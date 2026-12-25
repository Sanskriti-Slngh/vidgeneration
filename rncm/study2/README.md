# R-NCM Study 2: design for review (2026-12-25)

**Status: design only.** No GPU work, no training, no dataset download, and no access to the sealed final pool. Study 1's results and failed gates are unchanged (E0 FAIL, D-TECH FAIL).

The audit ran four CPU-only analyses on Study 1's saved outputs and its dev pool, `audit/a1`–`a4`. They are exploratory.

| file | content |
|---|---|
| [AUDIT.md](AUDIT.md) | Phase 0: 18 audited issues, with evidence, severity, and whether each Study 1 conclusion survives |
| [LITERATURE.md](LITERATURE.md) | Phase 1: 21 papers read in part (fetches returned about 40k characters verbatim, the rest as summaries) and about 10 from search only; read status tagged [V] / [S] / [A] / [I]; comparison of the closest works |
| [NOVELTY.md](NOVELTY.md) | what is already published, what is ours, candidate contributions C1–C4 against their closest precedents |
| [ARCHITECTURE.md](ARCHITECTURE.md) | attribution tokenizer family, mechanisms M1–M3 (objectives, gradient flow, failure modes, controls), controlled revision, simulator v2 |
| [HYPOTHESES.md](HYPOTHESES.md) | H0–H12 with thresholds, gates, and what each outcome changes |
| [EXPERIMENT_ROADMAP.md](EXPERIMENT_ROADMAP.md) | stages S2-0 to S2-8, standards, the three plans |
| [DECISION_TREE.md](DECISION_TREE.md) | what runs next under each outcome |
| [COMPUTE.md](COMPUTE.md) | measured throughput, per-stage costs, 12 / 36 / 72 h plans, safeguards |
| [RISKS.md](RISKS.md) | 19 risks and their mitigations |
| `audit/` | CPU audit scripts and outputs |

## Executive summary

### 1. What did Study 1 genuinely establish?

Within its scope (two-digit coupled simulator, one seed, dev pool, exploratory):
- With an identical level-parallel generator, the learned-query hierarchy **B** generates far more valid, sharper and better-covering futures than the residual tokenizer **A** at 340 codes:
  - illegal motion 0.36 vs 0.66;
  - sharpness 0.76 vs 0.54 of the truth.
- The gain exceeds what reconstruction explains: at matched reconstruction, B's 84-token prefix still generates better than A's 340 tokens.
- One pass per level suffices; fwd1 is the best quality/latency point.
- Pair (swap) training destroys decoder robustness.

**New mechanism evidence from this audit** (44 determined contexts; exploratory):
- In B, the finest level *overrides* the coarse codes at decoding: even random coarse codes leave decoded positions unchanged.
- In A, coarse errors are additive and accumulate across levels: full-sample position error 2.73 px vs ≤ 1.79 px for any single level. B's is 2.01 px vs 1.90 px.
- B's real fine-level errors are far milder than random ones: 1.90 vs 5.45 px.

### 2. What remains confounded?

- **Which A/B difference matters.** At least 8 components differ. Above all, A's finest level has only 4 of the 10 latent frames and is linearly interpolated (AUDIT F1); and each generator is conditioned on its own arm's context encoder (F11).
- Seed variance (CIs cover contexts only).
- Training length (still improving at 480k).
- **Upward feedback.** Study 1's test was invalid:
  - f2c16 and blind16 differ in rounds and fine regeneration (F12);
  - the corrective-information diagnostic used 44 contexts, changed same-level and finer visibility together, used non-identifiable oracle-code targets, and an under-trained conditional (F10).
- **The "84 tokens" efficiency.** Nothing is skipped, so the saving is about 11% of FLOPs; fwd1 at 340 tokens is faster *and* better (F4, F5).
- Metric validity on degraded videos (F16).

### 3. Which research direction has the strongest empirical support?

**Error-tolerant hierarchical representation for parallel generation:**
- the hierarchy's *composition* (override vs additive) and its consequence for how generator errors propagate;
- decoding that is aligned to the generator's real errors.

Adaptive depth has the weakest support (oracle gain −0.06 ILL vs −0.19 from best-of-2 sampling noise; F9). Upward revision has no valid evidence either way, and theory predicts little headroom when one pass per level already suffices.

### 4. What is the closest existing published architecture?

| aspect | closest published work |
|---|---|
| tokenizer | **VideoFlexTok** (ICML 2026): register tokens over video latents, causal, nested dropout, coarse-to-fine; AR generator |
| level-parallel generation from hierarchical 1D tokens | **ResTok + HAR** (images) |
| generation scheme | **NCM** (text) |
| generation-aware decoding | **RobusTok**, **Sample-Aligned Decoders**, **EOSTok's APR loss** |
| later-level repair | **Infinity BSC**, **DetailFlow** self-correction |

### 5. What specifically could constitute our novel contribution?

**C1, repairable hierarchies.**
- In an *override* hierarchy, whose finest level fully re-describes the content, coarse generation errors do not reach the output.
- A level-parallel generator *trained to repair* self-generated coarse errors improves physical validity and identity beyond residual hierarchies with Infinity-BSC-style repair, at equal tokens and compute.
- This is "reconsidering earlier decisions with finer information" realized downstream, as a measured repair curve.
- **No paper read** compares override and additive composition for error propagation, or trains repair in an override hierarchy.

**C2 (secondary), consequence-aligned decoding with set-valued targets.**
- The decoder is trained on the generator's real errors, with the nearest *valid* future as target (multiple futures respected).
- A decoder-swap control tests whether the gain is representational.
- Alone this is incremental over RobusTok, SAD and EOSTok.

### 6. What would falsify that contribution?

Any one of the following:
- the single-difference ablations show B's gain is capacity, A's temporal handicap, or the context encoder, while override vs residual within one architecture makes no difference (H1, H2);
- the F7 effect does not replicate at n ≥ 512 (H6);
- repair training does not beat a compute-matched control (H8);
- A+BSC repairs as well (H8);
- the effects disappear across seeds, on a fresh confirmation pool, or in the harder simulator (H11).

### 7. What is the most informative next experiment?

**The 2×2 composition × aggregation screen** {A, A_ovr, B_res, B}, together with the temporal-handicap control A_T and the hierarchy-removal control B_flat (STAGE S2-2), plus the zero-training repair curve on Study 1 checkpoints (S2-1). Together these decide:
- whether B's gain is about hierarchy, composition, learned queries, or A's grid handicap;
- whether the C1 premise holds.

### 8. Recommended overnight execution plan

**Plan 12** (about 12 GPU-h hard cap; 10.45 h planned):
1. S2-0 sanity: CPU metric validation on degraded videos, profiling, fresh pools, reproduction and resume tests.
2. S2-1 checkpoint tests: the controlled feedback-vs-blind pair in your design, the corrected corrective-information test, the repair curve, best-of-N headroom.
3. S2-3a natural errors at scale.
4. S2-3b decoder adaptation M1 with 5 controls.
5. S2-2 attribution screen: 4 new tokenizers, 240k-schedule generators, reference and context-swap generators (doubling as a generator-seed variance estimate).

Then stop and report.

### 9. What would a credible paper based on this work claim?

> In level-parallel discrete video generation, residual multiscale tokenizers propagate and accumulate coarse-level generation errors into the output, whereas override hierarchies of learned-query tokens do not. Training the generator to repair self-generated coarse errors improves physical legality and identity at equal tokens and compute, beyond published later-level self-correction and decoder-adaptation methods. This is shown with single-difference ablations over ≥ 3 seeds and with exact validity metrics, and it holds in a harder physics simulator with interactions and occlusion.

If C1 fails, the fallback paper is an attribution and analysis result: "what makes learned-query hierarchies better for parallel video generation".

### 10. What evidence would be necessary before making that claim?

Claim gates, EXPERIMENT_ROADMAP.md §0.4:
- ≥ 3 independent pipelines per arm, with a hierarchical bootstrap and Holm correction;
- a fresh confirmation pool opened once;
- the strongest residual baseline (A_T or A_ovr) and a published-style learned-query baseline (B_flex or B_flat) at equal tokens, with compute matched or reported;
- compute-matched controls for every training addition;
- measured latency;
- validated metrics on degraded videos;
- replication in simulator v2.

For any claim about real video: BAIR, which needs a separate approval to download, with FVD improving by ≥ 10% in ≥ 3 of 4 seeds.

**Plans:** Plan 36 supports the attribution claim. Plan 72 supports C1 and generalization except BAIR.

## Decisions requested from the reviewer

1. Approve or modify the Study 2 roadmap, and choose one of the 12 / 36 / 72 h plans.
2. Approve the fresh pools (dev2, confirm2, det2, mcal2) and the confirm-once rule.
3. Confirm the reframing of the revision hypothesis. The controlled upward test (H9) is kept, and repair (C1) is the main route to "revisable" generation.
4. Later and separately: a BAIR download, if simulator v2 supports scaling.
