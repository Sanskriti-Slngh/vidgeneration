# Results (2026-12-19)

Plan and criteria: `PREREGISTRATION.md` (frozen copy and hash in `results/`). Prior work: `LITERATURE.md`. All numbers: `results/*.json`.
"Registered" = decided by a rule fixed beforehand. "Exploratory" = looked at afterwards; a lead, not evidence.

## Main question: does predicting a concept first make continuous generation easier?

**Registered verdict: INVALID ASSAY. The experiment cannot answer the question.** The positive control failed: even the oracle lost to direct generation.

| what the renderer is given | saved in the renderer | price | net saving, nats per video |
|---|---|---|---|
| NCM levels 0-2 (36 codes) | 90 [83, 98] | 162 | -72 [-79, -64]; by seed -71, -2, -142 |
| control: 36 single-scale codes | -341 [-345, -336] | 206 | -547 |
| oracle: both positions in every frame | -299 [-307, -291] | 9 | -308 |
| free oracle: only what the context fixes | -345 [-350, -340] | 0 | -345 |
| shuffled concept (1 seed) | -418 [-424, -412] | - | - |

(95% intervals over 512 test videos. Direct codelength: 9,776 nats.)

*Why it failed.* The direct arm got 41% more training steps, to pay for the concept arms' predictor. All renderers were still improving when training
stopped, so those steps alone were worth about 420 nats (direct against shuffled, same network), more than most of the effects being measured. Two design
errors: too little training, and charging the extra steps against the oracle arms too, which have no predictor to pay for.

**What survives**, because the direct arm does not enter:
- **S2, registered: coarse NCM codes are a much better hint than the same number of single-scale codes.** Renderer 431 nats better (391, 473, 429 by seed)
  and 44 nats cheaper to predict. So it is not true that any 36 codes would do.

**Exploratory, one seed:** against the shuffled arm (same steps, no information) the first 9 codes save 330 nats for a price of 44, the first 36 save 509 for 162, and the
oracle saves 119 for 9. This favours concepts, but it ignores the predictor's own training compute, and the sign of the answer flips with that choice.

## Q1. What does each level encode?

Ridge probes on the reconstruction after k levels (512 test videos; intervals about +-0.03):

| levels used | codes | position, R2 | velocity, R2 | unpredictable part of the future, R2 | identity, recall (shuffled labels: 0.19) |
|---|---|---|---|---|---|
| 0 | 1 | 0.26 | 0.03 | 0.06 | 0.30 |
| 0-1 | 9 | 0.91 | 0.57 | 0.46 | 0.42 |
| 0-2 | 36 | 0.94 | 0.70 | 0.49 | 0.49 |
| 0-4 | 225 | 0.94 | 0.78 | 0.52 | 0.55 |
| all | 1,473 | 0.94 | 0.80 | 0.48 | 0.50 |
| context frames only | - | 0.40 | 0.30 | -0.02 | 0.54 |

**"Motion first, identity later" is refuted (registered).** Motion is nearly complete after 9 codes, but identity reaches its final level by 36 codes, not later. Caveat: a
linear probe reads identity poorly at every level (0.55 at best), so this says little about where shape detail lives.

## Q2. Do coarse concepts reduce uncertainty in the rest?

They do help the renderer (S2 above). Whether they help by more than they cost is open: see the main question.

## Q3. Do learned concepts approach the oracle?

- **They contain the information.** Among simulated futures that look different, 99.3% get different codes within the first 9 codes and 99.99% within 36 (58% for the first code alone).
- The registered ratio to the oracle is meaningless here, because the oracle's net saving was negative.

## Q4. Where do fine-level errors come from?

| candidate | measurement | registered reading |
|---|---|---|
| real uncertainty | 9.0 nats per video, against 6,108 nats of NCM code loss (0.15%) | not a cause |
| unstable codes | explain 5.3% of the fine-level loss (under the 10% line) | not a cause |
| **hard conditional prediction** | 65% of the excess error with soft, 79% with sampled fine levels, when the coarse codes are TRUE | **main cause** |
| errors in its own coarse codes | the remaining 35% and 21% | second |
| decoder sensitivity | 19.5x the damage of random error of the same size (over the line of 2) | "sensitive", but misleading |

The decoder rule was badly chosen. Really moving both digits, rescaled to the same latent size, does *more* damage than NCM's error (ratio 0.53-0.84, exploratory). The decoder
faithfully draws wrong content; it is not fragile. Even when the future is completely fixed, NCM gets only 35%, 8% and 8% of the codes right at levels 0, 1, 2.
Limit: such videos are 1% of all and have slow digits far from walls.

## From the ORCD jobs that were already approved

**The tie between NCM and MaskGIT holds over 3 seeds** (160k videos each, test FVD): NCM with 3 random levels 66, 60, 62; MaskGIT with 32 steps 69, 57, 73; with 8 steps at T = 0.7 74, 64, 79.

**Shape against trajectory** (512 test videos, 10 samples). The controls now separate the two: right paths with wrong digits score 1.6 px and 0.19 identity.

| | digit identity kept | at frame 10 | trajectory error where the future is fixed, px |
|---|---|---|---|
| true futures (measurement limit) | 0.97 | 0.97 | 1.5 |
| NCM, 3 random levels | 0.51 | 0.41 | 5.5 |
| MaskGIT, 8 steps, T = 0.7 | 0.52 | 0.39 | 6.2 |
| MaskGIT, 32 steps | 0.51 | 0.40 | 6.9 |

Digits never change in the simulator, so losing half of them is hallucination, not uncertainty, and it is the same for both methods.
Correction: 16% of the frames counted as "fixed" here are not, because a bounce in the last context frame is invisible. The trajectory errors are therefore somewhat too
high for every model. `concept_study/sim.py` has the right definition; the earlier `src/probe.py` and `src/diversity.py` do not.

## Proposed corrected test (NOT run, needs approval)

Same arms and the same S1-S3, with the two errors fixed:
1. Direct, 9 codes, 36 codes and oracle, 3 seeds, trained 4x longer with a constant learning rate and averaged weights, so that every checkpoint is usable.
2. Net saving reported as a curve against total training compute, each arm charged only for what it uses. This also shows whether the advantage fades with training.
3. Validity rule: the oracle must beat direct generation at equal steps. If it does not, stop and drop the idea for this setting.
4. 20,000 fitting videos: the code predictors overfitted on 6,000 while the renderers were still underfitting.

Cost: about 2 hours on the Mac, no cluster. A flow-matching pair is worth training only if this succeeds.
