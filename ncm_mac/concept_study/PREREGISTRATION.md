# Does predicting concepts first make continuous video generation easier?

Written 2026-12-19, before any experiment below was run. Changes after that go in "Deviations" at the end, with the reason.

## The question, stated so that it can fail

Conditioning on a concept taken from the true future always helps, because it leaks the future. So "lower error given the
concept" proves nothing. The fair question charges for the concept:

    net saving(C) = [ L(z | X) - L(z | X, C) ]  -  NLL(C | X)          all in nats per video

z = continuous latent of the 10 future frames, X = the 5 context frames, C = the concept codes, L = codelength of a small denoiser
(variational bound of a Gaussian diffusion: 1/2 * integral of squared denoising error over the signal-to-noise ratio, down to a noise floor).
For perfect models the net saving is at most 0: the chain rule says that splitting a problem does not shrink it. **A positive value
therefore means exactly one thing: a limited model finds "concept, then details" easier than "everything at once".**

Efficiency = gross saving / NLL(C | X): nats saved in the renderer per nat spent on predicting the concept.

## Setting

Stochastic Moving MNIST, the frozen multiscale tokenizer (`runs/tok_joint`), C3 = levels 0-2 (36 of 1,473 codes). New videos, never used
before in this project: 6,000 for fitting (MNIST train digits, seed 90001) and 512 for testing (MNIST test digits, seed 777001).
The visible state is what the context frames show; a bounce at the last context frame is NOT visible (its new velocity appears one frame later).

## Main experiment (question 2, and the go / no-go decision)

Tiny networks only (3 layers, width 128, under 1M parameters), same data, same noise draws for all arms, 3 seeds. The direct arm gets extra
training steps equal to the compute the concept arms spend on predicting their concept.

| arm | what the denoiser sees besides X | price |
|---|---|---|
| direct | nothing | 0 |
| learned concept | C3 | NLL of a tiny level-by-level predictor |
| equal-size control | 36 finest-level codes at evenly spread positions | NLL of the same kind of predictor |
| oracle | where both digits are in every future frame (unlabelled blobs, no shapes) | exact entropy of the simulator's bounces |
| free oracle | the same, only for frames the context already determines | 0: no new information, only pre-computed motion |
| shuffled concept (negative control, 1 seed) | another video's C3 | not priced |

Noise floor = the tokenizer's own quantization error, so nobody is paid for detail that NCM cannot represent either.

**Assay check.** The oracle's net saving must be positive (95% interval above 0) and the shuffled concept's gross saving must not be (interval
includes or lies below 0, or is under 5% of the oracle's). Otherwise the experiment cannot answer the question, and says so.

**Success = all three:**
- S1. Net saving of C3 > 0, with the 95% paired bootstrap interval above 0 in each of the 3 seeds.
- S2. Net saving of C3 > net saving of the equal-size control, interval above 0 (pooled over seeds).
- S3. It is not trivially small: at least 25% of the oracle's net saving.

**Failure:** S1 does not hold. Predicting concepts then only moves the difficulty. **Partial:** S1 holds but not S2 (any hint helps; the hierarchy is
not special) or not S3 (real but small). Training a flow-matching pair is proposed only after success or partial.

## Supporting questions

**Q1. What does each level encode?** Ridge regressions from the reconstruction after k levels, fitted on 6,000 and tested on 512 videos.
Targets: digit identity (recall of the two classes), mean digit position, velocity, and the *innovation*: position minus its average over the true
possible futures, i.e. the part of the future that the context cannot tell.
- "Motion first" is supported if levels 0-2 reach at least 50% of the all-level R2 for the innovation while reaching at most 50% of the all-level
  gain over chance for identity. It is refuted if identity arrives as early as motion.

**Q3. Do learned concepts approach the oracle?** Ratio of net savings, C3 / oracle. At least 0.5: close. Below 0.25: far.
Also: does C3 pin down the future? Among 32 simulated futures per context, the share of visibly different ones (2 px or more somewhere) that get different codes.

**Q4. Where do fine-level errors come from?** On videos whose future is fully determined by the context, so that every error is the model's own.
- *Intrinsic uncertainty:* exact bounce entropy against NCM's total code loss.
- *Concept representation:* codes are called unstable if under 50% of them survive noise of 2% of the pixel range, and the entropy this
  causes is compared with NCM's loss. Share of the loss explained at least 50%: representation is the main cause. Under 10%: not a cause.
- *Conditional prediction vs concept errors:* latent error of NCM's fine levels on TRUE coarse codes, against the extra error from its own sampled
  coarse codes. Whichever is at least 60% of the sum is the main cause.
- *Decoder sensitivity:* pixel error caused by NCM's latent error divided by that of random error of the same size. 2 or more: sensitive. Under 1.2: not.

## Compute limit

CPU first. No network over 1M parameters, none trained for more than about 3 minutes, under about 45 minutes of machine time in total. No cluster jobs.

## Deviations

1. *Before any run.* The equal-size control now uses 36 codes of the single-scale tokenizer (MaskGIT's) instead of the finest multiscale level. Finest-level
   codes are residual detail and nearly meaningless alone, so beating them would prove little. The new control is harder to beat: each code is real
   content at its place. Same count (36), same vocabulary (1,024). Positions: frames 1, 4, 6, 9 x rows 1, 4, 6 x columns 1, 4, 6.
2. *Before any run.* The oracle's price uses ln 36 nats per bounce that can still affect a visible frame. This is an upper bound (some draws look the
   same), so it slightly understates the oracle.
3. *Implementation details fixed before the first score was seen:* 24 strongest latent directions, 2 x 2 patches, 1,500 steps (direct: 2,119), the best of the checks on 500
   held-back videos is kept, decision script hashed in `results/prereg_sha256.txt`. One-code and nine-code arms (1 seed) were added for the dose response.
4. *After the registered decoder measurement:* a fairer reference was added (digits really moved), reported as exploratory.
5. *Compute:* the main run took 45 minutes; with the other analyses the total was about 50, slightly over the limit of "about 45". The direct runs took up to 3.5 minutes each.
