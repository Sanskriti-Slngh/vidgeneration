"""F1 Phase 3 supplement (CPU, no new generation): do G-LAT's prior latent draws lie where its posterior latents lie?
Inputs: S_c1.pt (the prior S of every dev2 val row, from the repro job) and the ORACLE fwd2.pt latent (posterior of the
true future, same 2,048 val contexts). Measures, per seed:
  - marginal code usage: entropy and live codes, prior vs posterior; per-position total variation between them, with
    the finite-sample floor from matched halves (posterior half vs posterior half);
  - nearest-neighbour Hamming distance (20 positions) from each prior draw to the posterior set of OTHER contexts,
    against posterior-to-posterior (leave-one-out) and SHUF; a "prior hole" shows as prior draws farther from every
    posterior than posteriors are from each other;
  - same-context agreement: Hamming(prior_i, posterior_i) vs Hamming(posterior_{i+1}, posterior_i).
Writes results/s3/followup/prior_hole.json."""
import os, sys
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    os.environ.pop("CUDA_VISIBLE_DEVICES")
import json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.cuda.is_available = lambda: False
import s3common as C  # noqa: E402

FU = os.path.join(C.RUNS3, "followup", "f1")


def ent(x, V):
    c = np.bincount(x.ravel(), minlength=V).astype(float); p = c / c.sum()
    return float(-(p[p > 0] * np.log(p[p > 0])).sum()), int((c > 0).sum())


def nn_dist(A, B, exclude_same=False):
    out = np.empty(len(A))
    for i in range(0, len(A), 256):
        d = (A[i:i + 256, None, :] != B[None]).sum(-1).astype(float)
        if exclude_same:
            idx = np.arange(i, min(i + 256, len(A)))
            d[np.arange(len(idx)), idx] = np.inf
        out[i:i + 256] = d.min(1)
    return out


def main():
    res = {}
    for s in (40, 41):
        prior = torch.load(os.path.join(FU, f"GLAT_s{s}_repro", "S_c1.pt"), weights_only=False)["S_val"].long().numpy()
        post = torch.load(os.path.join(FU, f"GLAT_s{s}_ORACLE", "fwd2.pt"), weights_only=False)["latent"].long().numpy()
        V = int(max(prior.max(), post.max())) + 1
        tv = [0.5 * np.abs(np.bincount(prior[:, j], minlength=V) / len(prior) - np.bincount(post[:, j], minlength=V) / len(post)).sum()
              for j in range(prior.shape[1])]
        h = len(post) // 2                             # matched-size TV: the finite-sample floor (1,024 vs 1,024)
        tvh = lambda X, Y: float(np.mean([0.5 * np.abs(np.bincount(X[:, j], minlength=V) / len(X) - np.bincount(Y[:, j], minlength=V) / len(Y)).sum()
                                          for j in range(X.shape[1])]))
        tv_half = dict(posterior_half_vs_posterior_half=tvh(post[:h], post[h:]), prior_half_vs_posterior_half=tvh(prior[:h], post[h:]),
                       prior_half_vs_prior_half=tvh(prior[:h], prior[h:]))
        pp = nn_dist(post, post, exclude_same=True)
        pr = nn_dist(prior, post)                      # prior draw -> nearest posterior (any context)
        same_prior = (prior != post).sum(1)
        same_shuf = (np.roll(post, -1, 0) != post).sum(1)
        res[f"s{s}"] = dict(
            n=len(prior), n_positions=prior.shape[1], codebook_upper=V,
            entropy_live={"prior": ent(prior, V), "posterior": ent(post, V)},
            per_position_TV_prior_vs_posterior=dict(mean=float(np.mean(tv)), min=float(np.min(tv)), max=float(np.max(tv))),
            per_position_TV_matched_halves=tv_half,
            nn_hamming_to_posterior_set={"posterior_loo": dict(mean=float(pp.mean()), median=float(np.median(pp))),
                                         "prior": dict(mean=float(pr.mean()), median=float(np.median(pr)))},
            same_context_hamming={"prior_vs_own_posterior": float(same_prior.mean()), "other_posterior_vs_own_posterior": float(same_shuf.mean())})
    json.dump(dict(note=__doc__, results=res), open(os.path.join(C.RES3, "followup", "prior_hole.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
