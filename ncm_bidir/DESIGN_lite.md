# Exploratory CPU diagnostic after gate V (lightweight predictors, objectives, selection)

**Status: EXPLORATORY.** Written before running. Gate V stays recorded as **FAIL** (`results/adaptive_train.json`), and nothing here
changes a previous verdict. No retraining of either value transformer and no new rollouts. No GPU: the script runs with
`CUDA_VISIBLE_DEVICES=` and refuses to start if CUDA is visible. Inputs are only the existing files:
`results/adaptive_collect_raw.npz`, `results/adaptive_rewards.npz`, `runs/adaptive_collect_feats.pt` and
`runs/adaptive_value_{cross,blind}.pt`.

## Data
There are 1,536 contexts, each with 8 sampled coarse positions (L0: 1, L1: 3, L2: 4) and 4 NCM alternatives per position, giving
49,152 measured single edits. The reward is `r = -dmotion + 5*didentity - 0.5*dvalidity`. Beneficial means `dmotion <= -0.10 and
didentity >= 0`. "No edit" has reward 0 by construction, since every outcome is a difference from the unedited draft.

## Features (all available at inference time)
- **Candidate:** log p(cand); log p(cand) - log p(current); rank j; edit size D(cand, current).
- **Position:** normalized entropy; max p; p(current); rank of current. These are teacher-forced NCM statistics at the cell.
- **Level and position:** linear models get a one-hot of the global coarse cell (36 cells, which also encodes the level). Trees get
  the level and cell id as numbers.

## Models (hyperparameters fixed here, not tuned)
| id | model | objective |
|---|---|---|
| ridge | linear, standardized features, lambda = 1 | MSE on r |
| huber_lin | linear | Huber (delta 1) on r, matching the transformers' loss |
| logit | linear, L2 = 1e-3 | logistic on beneficial |
| rank_lin | linear | pairwise logistic (RankNet) over all pairs within a context with r_a != r_b |
| gbt_reg | gradient-boosted trees, depth 3, 200 rounds, lr 0.05, min leaf 100, 32 bins | MSE on r |
| gbt_cls | same trees | logistic on beneficial |
| gbt_rank | same trees | MSE on context-demeaned r (a pointwise ranking surrogate) |
| size | no model | edit size D alone |

## Validation
- **(A) Grouped 8-fold CV.** Contexts are randomly permuted (seed 0) into 8 folds. Every edit of a context is in one fold, so no
  edits from the same video cross between training and test.
- **(B) The gate V split.** Train on the first 1,344 contexts and test on the last 192 (the transformers' held-out set). This is the
  only setting where the lightweight models and the existing transformers are compared directly. Transformer predictions are CPU
  forward passes of the saved checkpoints, with no training.

## Metrics on test contexts
1. **Pooled:** AUROC for beneficial (the gate V metric), Spearman with r, and MSE and Huber relative to a constant predictor.
2. **Within context:** mean over contexts of Spearman(pred, r) over the 32 edits; the same within each position (4 candidates);
   mean within-context AUROC for beneficial (over contexts that have both classes); and top-1 precision, the share of contexts where
   the highest-scored edit is beneficial.
3. **Realized reward of selection** (the measured outcome of the chosen action, mean over contexts, with a 95% context-bootstrap
   interval):
   - **S1:** choose one action per context among the 32 measured edits plus no-edit.
   - **S2:** choose one action per sampled position among its 4 candidates plus no-edit (the mean over positions).
   - Scorers can always edit their top-1 choice. They can also be gated: edit only if score > tau, where tau is chosen on the
     training folds only, from the 0-100 percentiles of training scores in steps of 5 plus "never edit", maximizing training realized
     reward.
   - **References:** no-edit (0); uniformly random edit; uniformly random over edit-or-none; argmax (edit to candidate j=0 when
     p(cand0) > p(current), and in S1 the position with the largest log ratio; otherwise no edit); edit size alone; and the hindsight
     oracle. The oracle is an upper bound, and in S1 it is biased upward by picking the max of 32 outcomes.
   - Rewards are also broken down into dmotion, didentity and dvalidity, together with the edit rate and the share of contexts with
     r < 0.
4. **Objective alignment (descriptive):**
   - the AUROC for beneficial of the true r itself (the ceiling for a perfect reward regressor under gate V);
   - the share of r variance between contexts, between positions within a context, and between candidates within a position;
   - the share of |r| > 1 (Huber's linear regime);
   - the correlation between r and the beneficial label.

## Interpretation rule (fixed in advance)
A lightweight model "carries a usable signal" only if its S1 or S2 gated realized reward has a context-bootstrap 95% interval
entirely above 0, and its point estimate is above the edit-size-alone policy, under grouped CV (A). Anything else is reported as no
usable signal. However it comes out, this result is exploratory and does not reopen the frozen-NCM line. It would at most motivate a
separately preregistered experiment.

## Execution notes (added after running; no analysis choice changed)
1. **Hiding the GPU.** On this Windows machine an empty `CUDA_VISIBLE_DEVICES=` does not hide the GPU, and the first launch was
   refused by the script's own guard. All runs used `CUDA_VISIBLE_DEVICES=-1`, and no GPU was used at any point.
2. **Two processes.** With torch loaded in the same process, numpy and torch operations crashed nondeterministically with Windows
   access violations, at different places in three runs. A pure-numpy process ran the same tree fits cleanly. The script is split:
   - `--stage prep` (torch) only extracts the cached per-cell statistics and runs the saved transformers forward on CPU.
   - `--stage analyze` is numpy only, and asserts that torch is never imported.

   No partial result from a crashed run was kept.
3. **Linear solvers.** In the analyze stage the Huber, logistic and RankNet linear models are fitted with numpy IRLS and Newton
   instead of torch L-BFGS. The objectives and penalties are the same. RankNet's penalty is 1e-3, which the plan above did not state.
4. **Transformer reproduction check.** The CPU forward passes reproduce gate V's held-out AUROC exactly: 0.5203 cross and 0.526 blind.
