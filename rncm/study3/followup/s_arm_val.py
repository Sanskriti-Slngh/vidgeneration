"""Study 3 follow-up (exploratory diagnostic, Phase 1): validation cross-entropy of the shared-token arms (G-NOISE, G-LAT)
under the conditioning they are actually trained / sampled with, next to train_gen3.val_ce's logged diagnostic.

train_gen3.val_ce scores the forward pattern (groups < g visible true codes, groups >= g hidden; CE at group g) with the
20 shared tokens HIDDEN (s_mask embedding). Neither arm ever receives an R loss with S hidden in training (G-NOISE never
hides S; G-LAT's R loss is only on posterior rows, where S is visible), so that number is an untrained condition.
Here, on the same 512 dev2 videos and the same forward pattern, plus the all-hidden pattern (the state of realization
pass 1), with S:
  G-NOISE  hidden (= val_ce, reproduced) | nu visible, one uniform draw (sampling condition) | nu visible, best of K = 4
           draws per example (training objective's selection, here on validation targets: optimistic)
  G-LAT    hidden (= val_ce) | S = prior sample (sampling condition, s3sampler.draw_S, 4 passes) | S = posterior latent of
           the true future (training condition; ORACLE: it sees the future)
Reference: plug-in unigram entropy of each group's codes on these videos. Weights are evaluated as saved; nothing is
trained. GPU seconds, logged in the Study 3 ledger.
usage: venv python rncm/study3/followup/s_arm_val.py
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import s3common as C  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import models as Mo  # noqa: E402
import latent_gen as LG  # noqa: E402
import s3sampler as SS  # noqa: E402

dev = torch.device("cuda")
OUT = os.path.join(C.RES3, "followup", "s_arm_val.json")
N, BB, K, SEED = 512, 32, 4, 77_001
ARMS = dict(GNOISE_s40="noise", GNOISE_s41="noise", GLAT_s40="lat", GLAT_s41="lat")


def load(name, arm):
    g = LG.AOGenS(arm)
    g.load_state_dict(torch.load(os.path.join(C.RUNS3, f"gen_{name}", "gen.pt"), map_location="cpu"))
    return g.to(dev).eval()


def ce_rows(gen, x, c, m, s_vec, s_hid, sel):
    """(B,) mean CE over sel positions of each row."""
    with torch.autocast("cuda", dtype=torch.float16):
        lg, _ = gen.forward_s(x, c, m, s_vec, s_hid)
    ce = F.cross_entropy(lg.float().reshape(-1, Mo.VOCAB), c.reshape(-1), reduction="none").view(c.shape)
    return (ce * sel).sum(1) / sel.sum(1)


@torch.no_grad()
def run(name, arm, codes, ctx):
    gen = load(name, arm)
    gid = Mo.GROUP_OF.to(dev)
    D = gen.ctx_type.shape[0]
    pats = {f"fwd_G{g}": ((gid >= g), (gid == g)) for g in range(4)}
    pats["all_hidden_all340"] = (torch.ones_like(gid, dtype=torch.bool), torch.ones_like(gid, dtype=torch.bool))
    res = {}
    conds = ["S_hidden_valce"] + (["nu_visible_one_draw", f"nu_visible_best_of_{K}"] if arm == "noise"
                                  else ["S_prior_sample", "S_posterior_ORACLE"])
    for cn in conds:
        res[cn] = {}
    for pn, (m1, s1) in pats.items():
        acc = {cn: [] for cn in conds}
        for i in range(0, N, BB):
            c, x = codes[i:i + BB], ctx[i:i + BB]
            B = len(c)
            m = m1[None].expand(B, -1)
            sel = s1[None].expand(B, -1).float()
            hid = torch.ones(B, LG.N_S, dtype=torch.bool, device=dev)
            vis = torch.zeros(B, LG.N_S, dtype=torch.bool, device=dev)
            acc["S_hidden_valce"].append(ce_rows(gen, x, c, m, torch.zeros(B, LG.N_S, D, device=dev), hid, sel))
            ids = torch.arange(i, i + B, device=dev)
            if arm == "noise":
                g = torch.Generator(device=dev).manual_seed(SEED + i)
                nus = torch.randint(0, LG.V, (K, B, LG.N_S), device=dev, generator=g)
                per = torch.stack([ce_rows(gen, x, c, m, gen.s_embed_ids(nus[k]), vis, sel) for k in range(K)])
                acc["nu_visible_one_draw"].append(per[0])
                acc[f"nu_visible_best_of_{K}"].append(per.min(0).values)
            else:
                st = SS.draw_S(gen, "lat", x, ids, SEED)
                acc["S_prior_sample"].append(ce_rows(gen, x, c, m, gen.s_embed_ids(st["s"]), vis, sel))
                _, _, idx = gen.post(x, c)
                acc["S_posterior_ORACLE"].append(ce_rows(gen, x, c, m, gen.s_embed_ids(idx), vis, sel))
        for cn in conds:
            v = torch.cat(acc[cn])
            res[cn][pn] = round(float(v.mean()), 4)
    return res


def main():
    job = C.ledger.Job("S3 follow-up s_arm_val", mem_gib=3.0)
    tok = C.load_tok("A_ovr")
    codes, ctx = C.encode(tok, C.dev2().frames[:N], bs=128)
    uni = {}
    for g in range(4):
        cg = codes[:, Mo.OFFS[g]:Mo.OFFS[g + 1]].reshape(-1)
        p = torch.bincount(cg, minlength=Mo.VOCAB).float(); p = p / p.sum()
        uni[f"G{g}"] = round(float(-(p[p > 0] * p[p > 0].log()).sum()), 4)
    out = dict(doc=__doc__.split("\nusage")[0], n_videos=N, unigram_entropy_plugin=uni, arms={})
    for name, arm in ARMS.items():
        out["arms"][name] = run(name, arm, codes, ctx)
        job.tick(force=True)
        print(name, json.dumps(out["arms"][name]), flush=True)
    out["logged_val_ce_final"] = {n: json.loads([l for l in open(os.path.join(C.RUNS3, f"gen_{n}", "log.jsonl")) if '"eval"' in l][-1])["eval"]["fwd_ce"]
                                  for n in ARMS}
    job.close()
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
