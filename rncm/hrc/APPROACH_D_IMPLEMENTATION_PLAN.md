# Approach D: implementation plan

Status (updated 2027-01-01): implemented (commits 7e6e1f2 … 5fac21e) and run: D1 complete, D3 not run
(`APPROACH_D_POSTMORTEM.md`). The cap in §5 below is the original 1.90 h; it was raised to 2.20 h after run 1
(PREREGISTRATION §0). Original status at writing: "plan only (2026-12-31), branch `sd-approach-d`. Nothing here is
implemented, trained or launched."
Companion documents:
- `APPROACH_D_DESIGN.md`
- `APPROACH_D_PREREGISTRATION.md`
- `PROTOCOL_HRC.md` §16 (on this branch)

Rules for all code:
- New code goes in new files only.
- The S1, D0 and E2 code is imported read-only: `hrc_sd.py`, `hrc_sd_eval.py`, `hrc_sd_precheck.py`,
  `hrc_sd_train.py`, `hrc_sd_run_s1.py`, `hrc_eval.py`, `hrc_lik.py`, `hrc_sample.py`, `hrc_loss.py`. The S1 code is
  not edited, in the same way S1 did not edit E2's code.
- Checkpoints, D0 outputs and S1 outputs are never written.

## 1. Repository facts this plan relies on (verified 2026-12-31 against commit 8855ddc)

| # | fact | where verified | consequence |
|---|---|---|---|
| F1 | The D0 graphs come from `runs/hrc/sd_s1/SDd_s<seed>/struct.npz`: I[c, i, j] from `hrc_sd_eval.dep_info` on **dev2 0..255** (`stage_struct`: `ev.frames[:n]`, n = 256, z* = `lik.npz["zstar"][:n]`) | `hrc_sd_eval.py` `stage_struct` | graph selection saw only contexts 0..255 |
| F2 | D0 refuses evaluation contexts that overlap discovery (`run_seed` raises `ValueError`); its evaluation was dev2 **256..1279** | `hrc_sd_precheck.py` `run_seed` | D0's result is held-out from selection. But 256..1279 has now informed the design (20% chosen as primary), so Approach D's **primary** evaluation uses **1280..2047** (§4 below) |
| F3 | dev2 has **2,048** contexts (`s2common.dev2`: `EvalSet.cached("dev2", …, 2048, 64, "train", 16)`) | `study2/s2common.py` | held-out pool for D: 256..2047; primary 1280..2047 (768) |
| F4 | S1's generation (`HE.N_VAL = 2048` from context 0) and COV (`ctx[:N_COV]`, contexts 0..255) **include the discovery contexts** | `hrc_eval.py` l. 53, 101; `hrc_sd_eval.gen_config` | D's generation must pass explicit context ids, not `arange(n)` from 0 |
| F5 | The video tokenizer loads with `.eval()` (`s3common.load_tok`), and `encode` runs under `torch.no_grad` and calls `tok.encode` → `_run(update=False)` | `study3/s3common.py`, `study2/s2common.py`, `study2/tok2.py` l. 299–323 | the tokenizer's EMA codebooks cannot update during D training |
| F6 | `PostEnc` (the concept encoder and codebook heads h1, h2, z1_emb, queries) has **no buffers and no dropout** | introspection: `SDGen().post.named_buffers()` = [] | freezing = `requires_grad_(False)` **and** exclusion from the optimizer (AdamW decays any parameter it holds that has a gradient; a parameter with grad None is skipped) |
| F7 | `forward_plan` and `forward_hrc` **share the transformer trunk** (`self.tf.blocks`) | `hrc_sd.py` `forward_plan` | a graph-specific fine-tune also changes video decoding: the trunk-drift confound. Handled by cross-decoding (§4.4) |
| F8 | Plan-specific parameters: `z_emb.*`, `z_pos.*`, `z_type`, `z_head.*`, `gate.*` (fixed mode: `gate.*` unused, grad None) | introspection | all are trainable in D except `post.*` |
| F9 | `load_sd` restores the `fixed_graph` buffer from the checkpoint | `hrc_sd_eval.load_sd` | every evaluation asserts the loaded graph equals the arm's registered graph (hash) |
| F10 | S1's `sd_step_loss` plan rows: A (all hidden), B (z¹ visible, z² hidden), P (ARDM within one level), plus n_L = 4 leave-few-out rows; targets are soft `sg q`; inputs are posterior samples (detached) | `hrc_sd.sd_step_loss` | S1 did **not** train the RM-CE estimator. D replaces these rows with RM rows (§2.2) |
| F11 | SDd_s<seed> = E2 + 3,000 dense S1 steps (encoder trained), data stream `simcoupled.Source(1000·seed + 500)`, validation on dev2 0..255 only (final step kept; no checkpoint selection) | `hrc_sd_train.py` | D initializes every arm from SDd (the graph's own source); no held-out context was used to choose SDd |
| F12 | A fixed-graph gated plan pass costs the same FLOPs whatever the graph (masking, not pruning) | `hrc_sd.plan_mask`, `gated_attn` | sparsity saves **no** compute in this implementation; inference compute is matched by construction |

## 2. New files

### 2.1 `hrc/hrc_sd_d.py` (library; no GPU code paths of its own)

```python
ARMS = dict(MEAS="measured", RANDB="block", RANDU="uniform", DENSE="dense", EMPTY="empty", ADAPT="adaptive")
RHO = 0.20                      # primary; 110 edges
D_STEPS, D_LIMIT_H = 1000, ...  # limit = ledger at approval + approved D allowance (PREREGISTRATION §8)

def graph_for(arm, seed) -> Tensor(24, 24)
    # MEAS:  hrc_sd_precheck.measured_graph(struct I of SDd_s<seed>, 0.20); asserted equal to D0's stored graph
    # RANDU: D0's stored random_0.20_0 graph (seed 64_000 + 1000*si + 200 + 0); asserted equal to the stored copy
    # RANDB: block_random(MEAS, 66_000 + 1000*si): exact per-block counts (z1z1, z1z2, z2z1, z2z2), uniform within block
    # DENSE: all off-diagonal; EMPTY: zeros
def graph_hash(G) -> str        # sha1 of the int8 bytes; stored in config and checked at every load

def freeze_encoder(model):      # post.requires_grad_(False); returns the frozen names; the optimizer excludes them
def rm_masks(B, gen) -> (B, 24) bool    # |H| ~ U{1..24}, uniform subset: S1's estimator distribution (pm_masks)

def rmce_step_loss(model, ctx, codes, mode, shares=SHARES_V2, w_plan=3.0, adapt=None):
    """Video rows exactly as sd_step_loss (dense forward_hrc, q samples, straight-through; E frozen so no E grads).
    Plan rows (the A + B + P rows of recipe v2, 14 of 32) become RM rows:
        inputs  z* = argmax q (frozen E) at visible slots, [MASK] at hidden
        targets z* at hidden slots (hard CE)
        loss    24 * mean_{j in H} CE  -- exactly the evaluation estimator, fresh random masks
    No A/B KL rows, no leave-few-out rows, no L0 price.
    adapt: None (fixed/dense/empty) or an AdaptState (D3) adding mu * (E[density] - RHO)."""

class AdaptState:               # D3 only: Lagrangian density constraint
    # gate logits b_ij initialized +B_IN on measured edges, -B_OUT elsewhere; GateNet's context term starts at 0 (w = 0)
    # dual ascent: mu <- mu + eta_mu * (density_sampled - RHO) each step (two-sided: holds density at the target)
```

Design notes, fixed in the preregistration:
- **Why hard z* targets.** Evaluation RM-CE is defined on z* (S1 §14.3), and the encoder is frozen, so z* is a fixed
  function of (c, v). Training on z* makes train and evaluation the same problem.
- **What stays on samples.** Video rows keep posterior *samples*, as in SDd's training, so the decoder is not changed
  in kind.
- **The mismatch is measured.** The sample-versus-argmax agreement is logged every validation as a confound readout.
- **Plan weight.** w_plan = 3.0 equals the summed weights of the replaced A, B and P terms. The plan-versus-video loss
  balance is therefore the same as S1's.

### 2.2 `hrc/hrc_sd_d_train.py`

A copy of `hrc_sd_train.py` with these changes:
- `--arm {MEAS,RANDB,RANDU,DENSE,EMPTY,ADAPT}`; the graph comes from `graph_for`; `--init` defaults to
  `runs/hrc/gen_SDd_s<seed>/gen.pt`.
- `freeze_encoder` runs before the optimizer is built. The optimizer holds only parameters with `requires_grad`. At
  steps 1 and 1000, the encoder state is asserted bit-identical to the init (sha1 of the `post.*` tensors).
- The loss is `rmce_step_loss`.
- Data stream `simcoupled.Source(1000·seed + 700)`: new, and the same for every arm of a seed.
- `torch.manual_seed(seed)`, so initialization is identical across arms. Only the graph buffer differs; the gate
  network is present but unused, except in ADAPT.
- **Schedule.** 1,000 steps. AdamW trunk LR 1.2e-4 (S1's), warm-up 100 steps, cosine to 0. The same for every arm.
  The ADAPT gate group uses LR 3e-3 (S1's).
- **Validation** at steps 250, 500, 750 and 1000 on **dev2 0..255 only** (discovery contexts): RM-CE(z*), the
  dense-path video terms, and the sample-versus-argmax agreement. Validation is used only for the safety stops
  (PREREGISTRATION §7), never for choosing a checkpoint.
- **GPU refusals.** The script refuses unless `H.require_gpu_approval` passes, `runs/hrc/SD_D_APPROVED` exists, and
  `ledger + --est_h ≤ D_LIMIT_H`. On CPU it asserts `not torch.cuda.is_initialized()`.

### 2.3 `hrc/hrc_sd_d_eval.py` (stages)

| stage | device | what | sizes |
|---|---|---|---|
| `rmce` | GPU (small) | RM-CE(z*) of every arm under its graph; also RM-CE under the *other* graphs for MEAS and RANDB (swap check) | dev2 1280..2047 (primary) and 256..1279 (secondary); 8 masks, S1 keys (`pm_masks_for`) |
| `gen` | GPU | plans by the **f22** schedule (4 plan passes, the arm's graph), realized by the arm's own model; 3 independent (plan, realization) keys, plus a second realization of plan 1 | 1280..2047 × 3 keys (plans 80_001..80_003, realizations 80_501..80_503) + plan 80_001 with realization 80_511 |
| `xdec` | GPU | the **same plans** (key 80_001) realized by the **common decoder** (SDd_s<seed>, untouched), 1 key | 1280..2047 × 1 key (80_601) |
| `cov` | GPU | coverage: 128 contexts × 16 plans (f22) | dev2 1280..1407; keys 80_011 / 80_611 |
| `sdgen` | GPU (exploratory) | the dependency-aware schedule `sd_generate` (P_max = 4) for the sparse arms | 1280..2047 × 1 key |
| `struct` | GPU (small) | dependence map I of DENSE (and ADAPT's gates) after training | dev2 256..383 (128 contexts; not the primary set) |
| `score` | CPU | `hrc_eval.score_det`: LEGAL, VREF, DET_px, VREF_dist, IDN; COV; realization consistency | — |
| `analyze` | CPU | `decide()` per PREREGISTRATION §6; paired bootstrap over contexts (2,000) | — |

Every stage:
- passes **explicit context ids** (keyed randomness uses the true dev2 id);
- asserts no overlap with 0..255;
- checks the arm's `graph_hash`;
- records union hours in the ledger.

### 2.4 `hrc/hrc_sd_d_run.py`

- **Phase order.**
  1. `train_D1` (MEAS, RANDB, DENSE, EMPTY; both seeds; two runs at a time).
  2. `eval_D1` (rmce, gen, xdec, cov).
  3. `score_D1` and `analyze_D1` (CPU).
  4. **Gate:** structural success (PREREGISTRATION §6.1) at both seeds.
  5. Only if the gate passes: `train_D3` (ADAPT), then `eval_D3`, `score_D3`, `analyze_D3`.
- **Budget.** Before each GPU phase, the S1 runner's pattern (`run(phases, launch, total_fn, status_path,
  finalize)`): ledger + the phase estimate ≤ `D_LIMIT_H`, otherwise `budget_stop`. On failure it stops after the
  phase, letting the sibling job finish. Status goes to `runs/hrc/sd_d/runner_status.json`.
- `main()` requires `H.require_gpu_approval` and the marker.

## 3. CPU correctness tests (new functions in `tests/test_hrc.py`; all must pass before any GPU request)

1. `sd_d_graphs_cpu`:
   - MEAS equals D0's stored `measured_0.20`;
   - RANDU equals D0's `random_0.20_0`;
   - RANDB has exactly MEAS's per-block counts, 110 edges and no diagonal;
   - every graph has exactly 110 off-diagonal edges (DENSE 552, EMPTY 0);
   - hashes are stable.
2. `sd_d_discovery_only_cpu`:
   - `graph_for` reads only `struct.npz` (n = 256), which itself covers contexts 0..255;
   - every eval stage raises on any context id < 256;
   - the primary set is 1280..2047.
3. `sd_d_encoder_frozen_cpu`:
   - 5 training steps on CPU (tiny batch): all `post.*` parameters are bit-identical; no encoder parameter appears in
     any optimizer group;
   - the tokenizer's parameters and buffers (including the EMA codebooks) are bit-identical;
   - a positive control without `freeze_encoder` changes them.
4. `sd_d_rmce_objective_cpu`:
   - for a fixed mask and z*, the RM-row loss equals the evaluation estimator (`hrc_sd_precheck.rmce` on one mask)
     to 1e-6;
   - |H| is uniform on 1..24 over 10⁵ draws (χ² test, p > 0.01);
   - plan rows receive no A, B or L terms and no L0 price.
5. `sd_d_identical_budget_cpu`:
   - for MEAS and RANDB with the same seed: the same initial state dict (except `fixed_graph`), the same data batches
     (first 3 batches' sha1), the same role assignment and masks (random-draw order independent of the graph), the
     same optimizer hyperparameters, and the same number of optimizer steps;
   - the loss differs only through the graph.
6. `sd_d_trunk_shared_cpu`: documents F7. A gradient step on RM rows alone changes `forward_hrc` outputs. This is
   the reason for the cross-decoding stage.
7. `sd_d_xdec_cpu`: cross-decoding realizes arm X's plan with the common decoder; with X = the common model, it equals
   `gen`'s output bit for bit.
8. `sd_d_adapt_constraint_cpu`: on a toy with a fake loss favouring 0 edges (the S1 failure mode), the Lagrangian
   holds density within ±0.02 of 0.20 after 300 steps. The same toy with S1's λ price collapses (positive control).
9. `sd_d_decide_cpu`: each rule of PREREGISTRATION §6 on synthetic inputs, including every boundary and the
   missing-arm cases (a missing comparator gives None, never a pass: the rule from the S1 review).
10. `sd_d_budget_runner_cpu`: a fake launcher and ledger:
    - a budget stop when the estimate is exceeded;
    - the D3 gate skips ADAPT when structural success fails;
    - clean stop on failure;
    - resume.
11. `sd_d_resume_cpu`: stopping at step 3 and resuming gives the same state as an uninterrupted run (ulp-precise, as
    `sd_train_resume_cpu`).
12. `sd_d_no_sealed_cpu`: no stage can open confirm2, confirm3 or the Study 1 pool.

## 4. Evaluation pipeline details

### 4.1 Contexts

- Discovery 0..255 (graphs, validation).
- Pilot D0b 256..511.
- Secondary evaluation 256..1279 (D0's set).
- **Primary evaluation 1280..2047** (768 contexts; never used for graph selection, D0 or D0b).

### 4.2 Plan prediction

RM-CE(z*) per context, S1 estimator and masks. Dense and empty are trained arms of the same budget, not untrained
references.

### 4.3 Generation at matched inference compute

- The f22 schedule: 2 z¹ passes, then 2 z² passes, then 4 realization passes. It is identical for every arm, so plan
  passes, FLOPs and tokens are matched exactly (F12).
- `sd_generate` is exploratory only: a sparse graph allows a dependency-aware order, and the empty graph could use
  1 pass.

### 4.4 Cross-decoding (trunk-drift control)

- Each arm's plan-key-80_001 plans are also realized by the untouched SDd decoder (key 80_601).
- Arm differences that survive cross-decoding are attributable to the **plans**. Differences present only under
  self-decoding are attributable to **decoder drift**.

### 4.5 Fresh realizations

- 3 independent (plan, realization) keys per context for the quality estimates.
- Plan 80_001 also gets a second realization (80_511). Realization consistency (track agreement of the same plan
  across the two realizations) measures plan control.

### 4.6 Representation

| readout | source |
|---|---|
| encoder stability | hash equality; z* agreement with the init = 1 on all evaluation contexts |
| measured structure inside DENSE after training | Jaccard(top-110 of DENSE's I, MEAS) and the share of I mass on MEAS edges, 128 contexts |
| ADAPT | final graph per context (`hc_eval`): density mean and SD, Jaccard with MEAS, edges added and removed, the share of added edges in DENSE's top-40% by I, context variability |

### 4.7 Compute

| readout | source |
|---|---|
| training FLOPs per step | `hrc_cost.flops` on the D step; × steps |
| inference FLOPs per sample | 4 gated plan passes (344 queries, 368 keys) + 4 realization passes (684 tokens), counted |
| runtime | ledger union hours per phase; wall-clock per 256-sample batch (descriptive) |

## 5. Expected runtime (union GPU hours; estimates from S1 ledger entries)

| phase | basis | union h |
|---|---|---|
| train D1: 8 runs × 1,000 steps, 2 concurrent | S1: 0.63 h per window of two 3,000-step runs → 0.21 h per window of 1,000 | 0.84 |
| eval D1: rmce (4 arms × 1,792 contexts × 8 masks) | S1 lik ≈ 0.07 h per seed pair for 1,024 contexts and more passes | 0.05 |
| eval D1: gen (4 arms × 768 × 4 realizations) + xdec (4 × 768) + cov (4 × 2,048) per seed | S1: about 150 s per 2,048 samples | 0.49 |
| eval D1: struct (DENSE, 128 contexts) | S1 struct 0.068 h per 256 | 0.02 |
| **D1 subtotal** | | **1.40** |
| train D3: 2 runs (ADAPT) | 1 window | 0.21 |
| eval D3 | rmce + gen + xdec + cov for 1 arm | 0.12 |
| **D3 subtotal (only if the structural gate passes)** | | **0.33** |
| margin | about 10% | 0.17 |
| **cap requested (PREREGISTRATION §8, option A)** | | **1.90** |

- CPU work (scoring, analysis, D0b, tests) is not counted.
- The ledger is at 9.37 h. The cap would take it to at most 11.27 h, leaving 4.73 h below the 16-h cap. S4 (about
  4 h) would still fit, with about 0.7 h margin. Option B (+RANDU) costs 2.28 h.
