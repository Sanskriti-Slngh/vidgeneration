"""EXPLORATORY CPU pre-check for CONTEXT_DEPENDENT_DEPENDENCIES_DESIGN.md §2.4 (post hoc; written after D1; no GPU,
no training, reads existing files only).

Question: does the DENSE plan prior's measured dependence I[c, i, j] vary with the context in the way the simulator's
ground truth says it should? In noise-coupled SM-MNIST the two digits move independently and all randomness enters at
wall bounces, so a digit's future is determined by the context until its first bounce (EvalSet.graphs[c][d]
["first_bounce"], frames 4..14 -> 0..10). If concept dependence is context-dependent in a meaningful way, contexts whose
digits bounce early (more undetermined future) should show more plan dependence than contexts with late or no bounces.

Inputs (existing):
  runs/hrc/sd_s1/SDd_s<seed>/struct.npz         I on dev2 0..255 (the D0 discovery map; SDd, before Approach D)
  runs/hrc/sd_d/eval/DENSE_s<seed>/struct.npz   I on dev2 256..383 (Approach D's DENSE arm after RM-CE training)
Caveat: I is computed at the true codes z* with all other slots visible (leave-one-out), so its variation over contexts
mixes context dependence with dependence on the realized future (z* values). This check cannot separate the two.

Output: results/hrc/cd_design/bounce_precheck.json"""
import json, os, sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
import numpy as np  # noqa: E402

C = H.C
import hrc_sd as SD, hrc_sd_d as DD  # noqa: E402

OUT = os.path.join(H.RES, "cd_design", "bounce_precheck.json")
K1 = SD.HM.K1


def rank(x):
    """average ranks (ties share their mean rank), as in the usual Spearman coefficient."""
    x = np.asarray(x, np.float64)
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x)); r[o] = np.arange(len(x), dtype=np.float64)
    u, inv = np.unique(x, return_inverse=True)
    return np.bincount(inv, r)[inv] / np.bincount(inv)[inv]


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def boot_spearman(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = [spearman(a[ix], b[ix]) for ix in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return dict(rho=spearman(a, b), ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], n=int(len(a)))


def features(ev, ids):
    fb = np.array([[min(int(ev.graphs[c][d]["first_bounce"]), 11) for d in range(2)] for c in ids], np.float64)
    # first_bounce = index of the first wall check with a random draw (0..10), 11 if none in the 11 frames 4..14;
    # frames t <= first_bounce are determined by the context
    return dict(determined_frames_total=np.minimum(fb + 1, 11).sum(1), earliest_first_bounce=fb.min(1),
                digits_bouncing_in_window=(fb <= 10).sum(1).astype(np.float64))


def summarize(I):
    off = SD.OFFDIAG.numpy()
    X = np.where(off[None], I, 0.0)
    blocks = {n: X[:, a:b, c:d].sum((1, 2)) for n, (a, b, c, d) in zip(DD.BLOCK_NAMES, DD.BLOCKS)}
    tot = X.sum((1, 2))
    top = np.sort(X.reshape(len(X), -1), 1)[:, ::-1]
    conc = top[:, :110].sum(1) / np.maximum(tot, 1e-12)             # share of I in the context's own top-110 edges
    Gm = (np.nanmean(X, 0).ravel().argsort()[::-1][:110])
    glob = X.reshape(len(X), -1)[:, Gm].sum(1) / np.maximum(tot, 1e-12)   # share in the context-mean top-110 edges
    return dict(total=tot, **blocks), dict(own_top110_share=conc, global_top110_share=glob)


def main():
    ev = C.dev2()
    res = dict(label="EXPLORATORY post hoc CPU pre-check (CONTEXT_DEPENDENT_DEPENDENCIES_DESIGN.md §2.4); not a test of any "
                     "preregistered hypothesis", caveat=__doc__.split("Caveat: ")[1].split("\n\nOutput")[0].replace("\n", " "))
    for tag, path, ids in (("SDd_disc", lambda s: os.path.join(DD.SD1_ROOT, f"SDd_s{s}", "struct.npz"), range(0, 256)),
                           ("D1_DENSE", lambda s: os.path.join(DD.ROOT, "eval", f"DENSE_s{s}", "struct.npz"), DD.STRUCT_IDS)):
        for s in DD.SEEDS:
            Z = np.load(path(s))
            I = Z["I"][:len(ids)].astype(np.float64)
            if "ids" in Z:
                assert list(Z["ids"]) == list(ids)
            f = features(ev, list(ids))
            mass, conc = summarize(I)
            row = dict(n=len(ids), ids=f"{ids[0]}..{ids[-1]}",
                       ground_truth=dict(share_no_bounce_in_window=float((f["digits_bouncing_in_window"] == 0).mean()),
                                         share_one_digit=float((f["digits_bouncing_in_window"] == 1).mean()),
                                         share_both_digits=float((f["digits_bouncing_in_window"] == 2).mean())),
                       concentration=dict(own_top110_share_mean=float(conc["own_top110_share"].mean()),
                                          global_top110_share_mean=float(conc["global_top110_share"].mean())),
                       spearman={})
            for fk, fv in f.items():
                for mk, mv in mass.items():
                    row["spearman"][f"{mk}~{fk}"] = boot_spearman(mv, fv)
            # mean total I by number of digits bouncing in the window
            row["total_I_by_digits_bouncing"] = {str(k): (float(mass["total"][f["digits_bouncing_in_window"] == k].mean())
                                                          if (f["digits_bouncing_in_window"] == k).any() else None) for k in (0, 1, 2)}
            res[f"{tag}_s{s}"] = row
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    for k, v in res.items():
        if isinstance(v, dict) and "spearman" in v:
            print(k, v["ground_truth"], v["concentration"], v["total_I_by_digits_bouncing"])
            for kk in ("total~determined_frames_total", "total~digits_bouncing_in_window", "z1z1~digits_bouncing_in_window",
                       "z2z2~digits_bouncing_in_window"):
                print("   ", kk, v["spearman"][kk])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
