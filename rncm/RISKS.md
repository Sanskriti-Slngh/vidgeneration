# R-NCM v3: risks (v2 table kept; rows marked v3 are new or revised)

Each risk has four parts: what can go wrong, how likely it is, how it would show, and what the plan does about it.

## Scientific risks

| # | risk | likelihood | detection | mitigation |
|---|---|---|---|---|
| S1 | **No factorization gap.** Parallel decoding within a level is not what limits quality, so H1 and H2 have nothing to fix | medium–high. Our NCM (1 pass per level) and MaskGIT (8 global steps) were within seed noise | E2 step curve (H_none) | Measured before any new tokenizer is built. Node D2 asks the user before going further |
| S2 | **The environment is too easy.** SM-MNIST digits never interact, so a plain Q tokenizer is already modular and swap training cannot show anything | medium | E3 "too easy" rule (Q-unpaired swap error ≤ 1.5 × floor) | E7 (collisions, occlusion) can be brought forward (D3e) |
| S3 | **Gains come from the data, not the mechanism.** Paired arms see causally coupled pairs that baselines do not | high if uncontrolled | | Q-unpaired (same pixels, no pairing) and Q-randpair (pairing, no coupling) at matched FLOPs. Baselines train on the same simulator stream |
| S4 | **Controllability without generation gains.** The most common outcome in the literature (Force Prompting, C-JEPA) | high | E4 "controllability-only" | Pre-declared branch D4c with a different paper direction. Not treated as failure, but not passed off as a generation result |
| S5 | **Upward feedback adds nothing.** ncm_bidir G4 already found full ≈ blind | high | E5 H2b | The claim is dropped and blind or re-mask revision kept, or revision removed altogether |
| S6 | **Revision reduces diversity** | high for greedy, low for Gibbs at temperature 1 | COV and spread ratio in E5; R4/R5 as negative controls | Gibbs kernel by design. COV non-inferiority is part of every revision criterion |
| S7 | **A trivial baseline matches the mechanism** (FORCE's distance-only selection beat its method) | medium | E4 edit protocol (region re-mask); E5 R6 (SAR) and R7 (MaskGIT) | Strong simple baselines are in every comparison |
| S8 | **The continuous baseline dominates the discrete models** | medium | E2 flow arm | Node D2c: discrete vs continuous goes to the user |
| S9 | **Results do not transfer to real video**, because simulator pairs are unavailable there | high for H3 | E8b exploratory only | Stage-R claims rest on mechanisms that need no simulator pairs (Q structure, revision). Swap substitutes stay exploratory |
| S11 (v3) | **The gain is a coarse-plan effect, not event alignment.** RMDM-like conditioning on any learned coarse latent explains it | high | B ≈ C ≈ D in study 1 | Arms B and D exist for this. Only C > D and C > B with the R_1 / TC_1 signature supports H-EF |
| S12 (v3) | **Instruments too weak for the effect size.** ILL misses faults within about 4 px of a legal path; IDN misses 71% of morphs; COV is capped at 0.72 by sample counts | medium | measured (REVIEW_RESPONSE.md) | COV reported against the ceiling. Undeterminable videos counted per arm. Small-fault differences show only in DET and energy, which are reported. Morph detection is a deferred improvement |
| S13 (v3) | **One-seed study 1 misleads.** Seed spread of earlier models was 5–17% of FVD | high | | Study 1 can only promote, never claim or drop. S2 confirms with 3 seeds and the four outcome classes |
| S14 (v3) | **Revision kernels drift from the model's distribution** (block-parallel and state-dependent selection, inconsistent conditionals) | high for large blocks or lowp | the distribution-preservation checks of ARCHITECTURE.md §B5 | small random blocks; lowp only with an MH correction; drift reported |
| S10 | **The novelty is overtaken** by a concurrent paper on fine-to-coarse revision or interventional tokens | medium | literature re-check at AP2 and AP3 | LITERATURE.md is refreshed at each checkpoint. The contributions are framed as testable mechanisms, not as "first" claims |

## Technical risks

| # | risk | detection | mitigation |
|---|---|---|---|
| T1 | **Leakage through masks or side channels** (proposal's influence masks; unquantized paths) | E0 leakage tests: zero gradient at masked inputs; codes-only decoder test | Masks only as functions of codes (Q-m) |
| T2 | **Leakage in AO training.** A masked code visible through the corruption path, or the context encoder seeing target frames | E0 unit tests; context comes only from frames 0–4 | Tests run on every code change |
| T3 (revised v3) | **Degenerate swap selection.** "Everything" is unreachable under the midpoint rule; 339/340 or diffuse selections are reachable | \|Ŝ\| distribution, n_eff, leak, overlap, dump token | degenerate = empty, > 85 tokens, or leak > 0.5. Over 50% of held-out pairs ⇒ D-TECH. FB2 (top-k) needs approval |
| T4 | **Codebook collapse** (VQ) or predictive-loss collapse (EOSTok) | code usage per group, logged | EMA VQ with dead-code restarts as in `tok_joint`. Predictive loss only in E6b with a collapse rule |
| T5 | **Forward prediction degraded by the shared objective** (the G3 repeat) | gate F in E2 | One pre-declared fallback, then user review |
| T6 | **The probe fails on generated videos** (blur, artefacts), so ILL or IDN measure tracking failure, not physics | E0 known-bad tests. "Undetermined" rates are reported, never silently counted as valid | Undetermined rates are reported per arm. An arm with more than 10% undetermined is flagged, and its ILL is reported with and without them |
| T7 | **FVD unreliable** at 64×64 grey with a small I3D sample | E0 reproduction (66 ± 5) | Validity metrics are primary; FVD is secondary |
| T8 | **The coupled simulator differs in distribution from `make_batch`** | E0 χ² tests | If it fails, all FVD references are recomputed and old checkpoints are not compared |
| T9 | **Windows numpy/torch access violations** (seen in the diagnostic) | crashes in mixed processes | Numpy-heavy analysis runs in its own process, as in `diag_lite.py` |
| T10 | **Shared-GPU contention or OOM from other people's programs** | free-memory check before launch | Wait, never stop them. Ledger time counts only our process |
| T11 | **Training not converged,** so arm differences reflect speed of learning | E1 pilot curves; generator validation curves | Budgets are 3× the earlier ones. If the last 20% of training still improves a primary metric by more than 2% relative, the comparison is labelled "not converged" in the report |
| T13 (v3) | **torch CPU convolutions crash intermittently on this VM** (access violation, reproduced with random inputs, all thread and oneDNN settings) | 21 of 22 whole-script attempts crashed; interpreter exit also segfaults | conv nets run on the GPU in real evaluations; CPU tools cache per batch and use `tools/run_retry.py`; numpy for pure arithmetic |
| T14 (v3) | **The old tracker mis-orders digits after crossings** (`probe.track`: 8.3% of frames, 99th-percentile error 23 px). Earlier per-digit numbers (det_err, energy) inherit this | measured | `track_legal` (0.64%). Old numbers are not re-interpreted, only flagged |
| T15 (v3) | **The final pool leaks** (v2's seed 4321 was a used pool) | `tests/test_metrics_splits.py` | fresh sealed seeds; `open_final` with a logged token; a test forbids any other caller |
| T12 | **Seed variance too large** for 3 seeds | power rule after E2 | 5 seeds proposed, which needs approval |

## Process risks

| # | risk | mitigation |
|---|---|---|
| P1 | Forking paths: many metrics and arms | Few primary metrics per experiment, Holm correction, preregistration hash before training, final test opened once per stage |
| P2 | Tuning a failed experiment until it passes | Forbidden by §0.5. Redesigns are new exploratory experiments |
| P3 | Compute overrun | Ledger. The chain stops at 110% of a stage's approved budget |
| P4 | Over-claiming novelty | LITERATURE.md §1 lists the prior work for every component. RESEARCH_CONTRIBUTIONS.md states only what the evidence would support |
| P5 | Losing earlier results | Nothing outside `rncm/` is modified. Earlier checkpoints are read only |
