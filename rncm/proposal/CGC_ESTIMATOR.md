# CGC: audited estimator (2026-12-29, after the user's review of the proposal)

This note replaces §5.2 of `CONSEQUENCE_GROUNDED_CONCEPTS.md`, which had three errors:

1. It drew prior candidates with the multi-pass masked sampler but weighted them with a context-only factorized prior p₀. These are different distributions, so those weights were not importance weights for anything the model generates.
2. It used the realizer's **mean** token CE as a log-likelihood. That is a tempered surrogate on the wrong scale: 340 tokens are averaged, while 20 plan tokens are summed.
3. It called the resampling step "unbiased" without saying it is unbiased only for the self-normalized estimator. That estimator is itself biased, though consistent.

## 1. The model that actually generates

The plan sampler (`p2sample.draw_plan`, `s3sampler.draw_S`, arm `lat`) works as follows:
- **Order:** a keyed random order σ over the 20 slots, independent of all values.
- **Passes:** 4 passes committing 1 / 3 / 5 / 11 slots, B₁ … B₄.
- **Draws:** Gumbel-max at T = 1, which is exact categorical sampling from the prior head π given the context and the slots already committed.

$$Q(z \mid c, \sigma) = \prod_{b=1}^{4} \prod_{j \in B_b(\sigma)} \pi_j\big(z_j \mid c,\ z_{B_{<b}(\sigma)}\big)$$

The realizer (`p2sample.realize`) works the same way:
- **Order:** a keyed random order ρ over the 340 code positions.
- **Passes:** 4 passes with cosine counts 26 / 74 / 110 / 130, C₁ … C₄.

$$R(x \mid z, c, \rho) = \prod_{b=1}^{4} \prod_{t \in C_b(\rho)} r_t\big(x_t \mid c,\ z,\ x_{C_{<b}(\rho)}\big)$$

The model's distribution over futures marginalizes the orders:

$$p(x \mid c) = \sum_{\sigma, \rho} P(\sigma)\,P(\rho) \sum_z Q(z \mid c, \sigma)\, R(x \mid z, c, \rho)$$

Neither the training masks nor p₀ appear in this expression:
- **Training masks.** The prior is trained with a cosine-count random hidden set, and the realizer with all tokens hidden w.p. ½, otherwise `train_masks`. Both are any-order masked objectives. They are not log Q or log R.
- **p₀.** The all-hidden prior π(· | c, nothing committed) is the distribution of the first pass only.

## 2. Importance-weighted maximum likelihood on the extended space

Treat (z, σ, ρ) as latent variables.

**Target:** π(z, σ, ρ) = P(σ) P(ρ) Q(z | c, σ) R(x | z, c, ρ).

**Proposal (mixture, α = ½):**

$$r(z, \sigma, \rho) = \big[\alpha\, q(z \mid x, c) + (1-\alpha)\, Q(z \mid c, \sigma)\big]\, P(\sigma)\, P(\rho)$$

- With probability α, draw z from the posterior q, and σ independently.
- Otherwise, draw σ and then z from the sampler.
- ρ is always drawn independently.
- q is categorical with explicit probabilities. In C0 that is the learned q. In SS it is q at κ = 18.6. For the argmin VQ arms, the code is a deterministic argmin, so these arms have no proper proposal; they are excluded from the weight diagnostics.

**Weight:**

$$w = \frac{\pi}{r} = \frac{Q(z \mid c,\sigma)\, R(x \mid z,c,\rho)}{\alpha\, q(z \mid x,c) + (1-\alpha)\, Q(z \mid c,\sigma)}$$

**Unbiasedness:** E_r[w] = Σ π = p(x | c). Every factor is computable:
- **log Q(z | c, σ)** for any z: 4 teacher-forced prior passes in σ's pass structure. For the sampler's own draws, it is recorded during sampling.
- **log R(x | z, c, ρ):** 4 teacher-forced realizer passes in ρ's pass structure, summed over all 340 tokens.
- **log q(z | x, c):** Σⱼ log qⱼ(zⱼ), since q factorizes over slots.

**Gradient (self-normalized, as RWS; biased, consistent as K → ∞).** With K candidates and w̃ₖ = wₖ / Σ w:

$$\nabla_\theta \log p(x\mid c) \approx \sum_k \tilde w_k\, \nabla_\theta\big[\log Q(z_k \mid c,\sigma_k) + \log R(x \mid z_k, c, \rho)\big]$$

What each part of this means:
- **Prior part:** the CE of the slots committed in each pass, given the slots committed before it, in candidate k's own σ. This is **the sampler's pass structure, not the training-mask distribution.** Keeping the current random-mask prior loss gives a different objective, an any-order pseudo-likelihood. That is a surrogate.
- **Realizer part:** the same holds for the 4-pass teacher-forced CE in ρ.
- **Weights:** they carry no gradient.
- **Prior gradient into the encoder:** it stays blocked, as in PPL-3. The candidates' plan vectors enter Q and R as inputs.
- **Resampling one candidate** k̂ ∝ w̃ for the backward pass: an unbiased estimate of the self-normalized gradient above, not of ∇ log p.
- **Posterior / proposal:** RWS's wake-q step Σₖ w̃ₖ ∇ log q(zₖ | x, c) approximately minimizes KL(p(z | x, c) ‖ q). It is **not** a gradient of log p(x | c).
- **The ST anchor from C0:** realizer CE on a posterior sample, straight-through into the encoder. It is a separate objective.
- **The full training rule:** importance-weighted ML for the prior and realizer, plus two auxiliary objectives for q. Call it a **composite objective**, not "maximum likelihood".

## 3. Scale, and what exact weighting does

- log R sums 340 tokens: about 340 × 3 nats ≈ 10³ nats per candidate, with between-candidate differences of tens to hundreds of nats.
- log Q sums 20 slots: about 60–140 nats.
- With exact weights, w̃ is dominated by R and is expected to **degenerate**, with ESS → 1. The update becomes "train on the candidate whose plan best reconstructs x". Usually that is a posterior candidate, which brings back posterior imitation.
- Whether prior candidates ever win meaningful credit is an empirical question, and the diagnostic measures it.
- **Tempering** (w ∝ Q · R^β · …, β < 1) or the per-token mean (roughly β = 1/340 applied to a one-pass factorized surrogate) gives non-degenerate weights. It is a **heuristic** (a power likelihood). It no longer estimates p(x | c), and β would have to be fixed a priori, not tuned.
- **The all-hidden factorized score** s₀(z, x) = Σₜ log rₜ(xₜ | c, z, nothing visible) is the likelihood of a *one-pass* realizer, a cruder model than R. Its advantage: it never sees any true future token, so it cannot score well by copying visible parts of x. The diagnostic reports it alongside the exact path likelihood.

## 4. Consequences for the proposal

- An **exact** CGC uses the extended-space weights above, with pass-structured prior and realizer losses. It is importance-weighted ML only for the prior and the realizer.
- Any tempered or mean-CE variant is a **heuristic surrogate** and must be labelled as one.
- If exact weights almost never credit prior candidates, the exact method has almost no learning signal beyond what we already train. The heuristic variants would then be a new, separately justified design decision, not a consequence of maximum likelihood.
- The training-free diagnostic (`study3/cgcdiag/PROTOCOL_CGCDIAG.md`) measures exactly this.
