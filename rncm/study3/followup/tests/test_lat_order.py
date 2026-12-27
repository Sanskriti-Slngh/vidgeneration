"""CPU tests of the F1 realization variants (study3/followup/lat_order.py) on a randomly initialized AOGenS("lat").
Run before any F1 GPU job. usage: venv python rncm/study3/followup/tests/test_lat_order.py -> results/s3/followup/tests_lat_order.json"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import s3common as C  # noqa: E402
import torch  # noqa: E402
import models as Mo  # noqa: E402
import latent_gen as LG  # noqa: E402
import s3sampler as SS  # noqa: E402
import lat_order as L  # noqa: E402

torch.manual_seed(0)
GEN = LG.AOGenS("lat").eval()
GEN.post.vq.initialized.fill_(True)
B = 3
CTX = torch.randn(B, GEN.ctx_proj.in_features, 5, 8, 8)
IDS = torch.tensor([7, 1_000_003, 42])
S_SEED, R_SEED = 41_001, 41_501
RES = {}


def check(name, cond, detail=None):
    RES[name] = dict(pass_=bool(cond), detail=detail)
    print(("PASS " if cond else "FAIL ") + name, "" if detail is None else detail, flush=True)


def per_pass_group_counts(order, counts):
    out, done = [], 0
    g = Mo.GROUP_OF[order]
    for c in counts:
        out.append([[int((g[b, done:done + c] == k).sum()) for k in range(4)] for b in range(order.shape[0])])
        done += c
    return out


def main():
    with torch.no_grad():
        ref, st_ref = SS.sample(GEN, "lat", CTX, IDS, S_SEED, R_SEED)
        outs, sts, calls, commits = {}, {}, {}, {}
        for cond in L.COND:
            cc = L.CallCounter(GEN)
            counter = {}
            outs[cond], sts[cond] = L.sample_variant(GEN, CTX, IDS, S_SEED, R_SEED, cond=cond, counter=counter)
            calls[cond] = cc.n
            cc.restore()
            commits[cond] = counter["commits_exactly_once"]
        check("C1 reproduces s3sampler.sample(lat) bit for bit", torch.equal(outs[1], ref))
        check("identical sampled latent S in all four conditions",
              all(torch.equal(sts[c]["s"], st_ref["s"]) for c in L.COND))
        check("8 generator calls per sample in every condition (4 S + 4 realization)", all(v == 8 for v in calls.values()), calls)
        check("every visual token committed exactly once", all(commits.values()), commits)
        check("conditions differ from the baseline (C2..C4 not identical to C1)",
              all(not torch.equal(outs[c], outs[1]) for c in (2, 3, 4)))
        # orders
        kd = SS.KeyDraw(IDS, R_SEED, torch.device("cpu"))
        o_r = L.realization_order(kd, "random")
        o_c = L.realization_order(kd, "c2f")
        perm_ok = all(sorted(o.tolist()) == list(range(Mo.N_TOK)) for o in torch.cat([o_r, o_c]))
        check("both orders are permutations of the 340 positions", perm_ok)
        g = Mo.GROUP_OF[o_c]
        check("c2f order is coarse-to-fine (group ids non-decreasing)", bool((g[:, 1:] >= g[:, :-1]).all()))
        same_within = all(o_c[b][Mo.GROUP_OF[o_c[b]] == k].tolist() == o_r[b][Mo.GROUP_OF[o_r[b]] == k].tolist()
                          for b in range(B) for k in range(4))
        check("c2f within-group order = the random permutation restricted to the group (coupled)", same_within)
        pc2 = per_pass_group_counts(o_c, L.COSINE)
        check("C2 per-pass group commits = [4,16,6,0], [0,0,58,16], [0,0,0,110], [0,0,0,130]",
              all(pc2[j][b] == e for j, e in enumerate([[4, 16, 6, 0], [0, 0, 58, 16], [0, 0, 0, 110], [0, 0, 0, 130]]) for b in range(B)))
        pc4 = per_pass_group_counts(o_c, L.GROUP)
        check("C4 pass j realizes exactly visual group j", all(pc4[j][b] == [Mo.GROUPS[k] if k == j else 0 for k in range(4)]
                                                           for j in range(4) for b in range(B)))
        # batch invariance (keyed per row)
        single = torch.cat([L.sample_variant(GEN, CTX[i:i + 1], IDS[i:i + 1], S_SEED, R_SEED, cond=4)[0] for i in range(B)])
        check("C4 rows independent of batch composition", torch.equal(single, outs[4]))
        # shared per-pass Gumbel field: a position committed in the same pass in C1 and C3 under the same state would
        # use the same noise; check that the noise tensors are the same object-level draws
        n1 = kd.gumbel(torch.zeros(B, Mo.N_TOK, 8), L.TAG_R, 1)
        n2 = SS.KeyDraw(IDS, R_SEED, torch.device("cpu")).gumbel(torch.zeros(B, Mo.N_TOK, 8), L.TAG_R, 1)
        check("per-pass keyed Gumbel draws are reproducible across conditions", torch.equal(n1, n2))
        # override path (Phase 3 diagnostic)
        s_new = (st_ref["s"] + 5) % LG.V
        o_ov, st_ov = L.sample_variant(GEN, CTX, IDS, S_SEED, R_SEED, cond=1, s_override=s_new)
        check("s_override uses the given latent", torch.equal(st_ov["s"], s_new) and o_ov.shape == ref.shape)
    rep = L.support_report(n_mc=4000)
    ok = all(0 <= p["p_exact_count_vector"] <= 1 and p["zero_support_share"] == 0 for ps in rep.values() for p in ps)
    check("every sampler state of every condition has non-zero training probability", ok)
    check("C4 states after pass 1 are forward-pattern masks", all(p["family_share_of_exact"]["forward"] > 0 for p in rep["C4 c2f+group"][1:]))
    out = os.path.join(C.RES3, "followup", "tests_lat_order.json")
    json.dump(dict(all_pass=all(r["pass_"] for r in RES.values()), tests=RES), open(out, "w", encoding="utf-8"), indent=1)
    print("all pass" if all(r["pass_"] for r in RES.values()) else "SOME FAILED", "->", out)
    return 0 if all(r["pass_"] for r in RES.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
