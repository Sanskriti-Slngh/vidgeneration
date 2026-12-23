"""EXPLORATORY diagnostic (2026-12-23, after the G3 failure; the G3 verdict stands, nothing here is a gated result).
Existing checkpoints only, no training, no FVD. Arms A0, A1, A2-off, A2 (full), A3 (blind), A6 (post-hoc argmax), A8 (greedy cascade),
matched seeds (eval_bidir_v2.gen). The first n test contexts (held out from training), K samples each.
Measures: identity, determined-position error, legality, energy distance (all / free frames), diversity (free-frame spread and its
correlation with the true spread), and on fully determined videos the codes each revision corrects vs corrupts.
Paired 95% bootstrap intervals over contexts.
Hard GPU limit: HARD_MIN for profile + run together (ledger entries starting with 'diag_explore'); arms stop when reached.
usage: python diag_explore.py --profile        (A2 only, small, to fix n / K / pool)
       python diag_explore.py --n 128 --k 8 --pool 20000
"""
import argparse, json, os, sys, time
import numpy as np
import torch

import paths
from util import dump, ledger, setup_gpu
from train_gen import load_tok
from revise import M, load_rev
from data import eval_set, load_digits
from simdata import make_batch_state, determined
from eval_bidir import corrected_truth, score_v2, boot, TOK, A0P, A1P, A2P
import eval_bidir_v2 as ev2

ARMS = ["A0", "A1", "A2off", "A2", "A3", "A6", "A8"]
REVISERS = ["A2", "A3", "A6"]
HARD_MIN = 10.0


def spent_min():
    p = os.path.join(paths.RESULTS, "gpu_ledger.json")
    rows = json.load(open(p)) if os.path.exists(p) else []
    return sum(r["gpu_sec"] for r in rows if r["name"].startswith("diag_explore")) / 60


@torch.no_grad()
def codes_fully_determined(models, tok, dev, pool, k, deadline):
    digits = load_digits(train=False)
    rng = np.random.default_rng(9999)
    keep = []
    for _ in range(max(pool // 2000, 1)):
        v, b4, _ = make_batch_state(rng, digits, 2000)
        keep.append(v[determined(b4).all((1, 2))])
    x = torch.from_numpy(np.concatenate(keep))
    true = [torch.cat(c).cpu() for c in zip(*[tok.encode_codes(x[i:i + 256, 5:].to(dev)) for i in range(0, len(x), 256)])]
    res = dict(n_videos=len(x), k=k)
    for arm in REVISERS:
        if time.time() > deadline:
            res["stopped_before"] = arm; break
        corr, cor_, ch, n_ = torch.zeros(M + 1), torch.zeros(M + 1), torch.zeros(M + 1), torch.zeros(M + 1)
        per_video = torch.zeros(len(x))  # corrected - corrupted per video (levels 0-4), for an interval
        for j in range(k):
            _, infos = ev2.gen(models, tok, arm, x, j, dev, want_info=True)
            for l in range(M + 1):
                dc = torch.cat([inf["draft_codes"][l] for inf in infos]); rc = torch.cat([inf["rev_codes"][l] for inf in infos])
                c = dc != rc
                a, b = (c & (rc == true[l])), (c & (dc == true[l]))
                corr[l] += a.sum(); cor_[l] += b.sum(); ch[l] += c.sum(); n_[l] += c.numel()
                per_video += a.sum(1).float() - b.sum(1).float()
        d = (per_video / k).numpy()
        bs = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
        res[arm] = dict(changed=[round(v, 4) for v in (ch / n_).tolist()], corrected=[round(v, 4) for v in (corr / n_).tolist()],
                        corrupted=[round(v, 4) for v in (cor_ / n_).tolist()], total_corrected=int(corr.sum()), total_corrupted=int(cor_.sum()),
                        net_per_video=[round(float(d.mean()), 3), round(float(np.percentile(d[bs].mean(1), 2.5)), 3), round(float(np.percentile(d[bs].mean(1), 97.5)), 3)])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--code_k", type=int, default=2)
    a = ap.parse_args()
    dev = setup_gpu()
    left = HARD_MIN - spent_min()
    if left <= 0.5:
        print("hard limit reached; not starting"); sys.exit(2)
    t0 = time.time()
    deadline = t0 + (left - 0.3) * 60
    tok = load_tok(TOK, dev)
    models = {"A0": load_rev(A0P, tok, dev, init_only=True)[0].eval(), "A1": load_rev(A1P, tok, dev)[0].eval(), "A2": load_rev(A2P, tok, dev)[0].eval()}
    if a.profile:
        n, K = 16, 2
        truth, nets = corrected_truth(n), ev2.load_probe()
        test = eval_set("test", 2048, 15)
        torch.cuda.synchronize(); t = time.time()
        v = torch.stack([ev2.gen(models, tok, "A2", test[:n], j, dev)[0] for j in range(K)], 1)
        torch.cuda.synchronize(); t_gen = time.time() - t
        t = time.time(); score_v2(v, truth, nets); t_score = time.time() - t
        t = time.time(); cr = codes_fully_determined(models, tok, dev, 2000, 1, deadline); t_codes = time.time() - t
        unit = (t_gen + t_score) / (n * K)
        prof = dict(sec_per_context_sample=round(unit, 4), gen_sec=round(t_gen, 2), score_sec=round(t_score, 2),
                    codes_sec_for_pool2000_k1_3arms=round(t_codes, 2), n_det_in_2000=cr["n_videos"],
                    est_min_n128_k8_7arms=round(unit * 128 * 8 * 7 / 60, 2),
                    est_min_codes_pool20000_k2=round(t_codes * 10 * 2 / 60, 2))
        sec = time.time() - t0
        prof["gpu_sec"] = round(sec, 1)
        dump(prof, "diag_explore_profile.json")
        ledger("diag_explore_profile", sec)
        print(json.dumps(prof)); return
    n, K = a.n, a.k
    truth, nets = corrected_truth(n), ev2.load_probe()
    test = eval_set("test", 2048, 15)
    rows, per = {}, {}
    for arm in ARMS:
        if time.time() > deadline:
            print("hard limit: stopping before", arm); break
        ta = time.time()
        v = torch.stack([ev2.gen(models, tok, arm, test[:n], j, dev)[0] for j in range(K)], 1)
        r, p = score_v2(v, truth, nets)
        r.update(arm=arm, transformer_calls=ev2.CALLS[arm], prefix_passes=1, sec=round(time.time() - ta, 1))
        rows[arm], per[arm] = r, p
        print(json.dumps({kk: r[kk] for kk in ("arm", "identity", "det_err", "illegal", "energy", "energy_free", "free_spread", "true_free_spread", "spread_corr", "sec")}), flush=True)
    pairs = {}
    for x_, y_ in (("A2", "A3"), ("A2", "A2off"), ("A3", "A2off"), ("A2", "A6"), ("A2", "A8"), ("A6", "A2off"), ("A8", "A2off"), ("A2", "A1"), ("A1", "A0")):
        if x_ in per and y_ in per:
            P, Q = per[x_], per[y_]
            pairs[f"{x_}-{y_}"] = dict(identity=boot(P["identity"], Q["identity"]), det_err=boot(P["det_err"], Q["det_err"], P["has_det"]),
                                       free_spread=boot(P["free_spread"], Q["free_spread"], P["has_free"]))
    diversity = {arm: dict(free_spread=rows[arm]["free_spread"], ratio_to_A2off=round(rows[arm]["free_spread"] / rows["A2off"]["free_spread"], 4) if "A2off" in rows else None,
                           energy_free=rows[arm]["energy_free"], energy_free_minus_A2off=round(rows[arm]["energy_free"] - rows["A2off"]["energy_free"], 4) if "A2off" in rows else None,
                           illegal=rows[arm]["illegal"], spread_corr=rows[arm]["spread_corr"]) for arm in rows}
    for arm in diversity:
        d = diversity[arm]
        d["collapse_flag_rule"] = (d["ratio_to_A2off"] is not None and d["ratio_to_A2off"] < 0.8 and d["energy_free_minus_A2off"] > 0)
    codes = codes_fully_determined(models, tok, dev, a.pool, a.code_k, deadline) if time.time() < deadline else dict(skipped="time")
    torch.cuda.synchronize()
    sec = time.time() - t0
    res = dict(label="EXPLORATORY diagnostic after the G3 failure; not a gated result; G3 verdict (FAIL) stands",
               settings=dict(n=n, k=K, pool=a.pool, code_k=a.code_k, contexts="first n of the test split", seeds="eval_bidir_v2.seed_for, matched across arms",
                             checkpoints=dict(A0=os.path.relpath(A0P, paths.HERE), A1=os.path.relpath(A1P, paths.HERE), A2=os.path.relpath(A2P, paths.HERE))),
               rows=rows, pairs=pairs, diversity=diversity, codes_fully_determined=codes, gpu_sec=round(sec, 1))
    dump(res, "diag_explore.json")
    ledger("diag_explore", sec)
    print(json.dumps(dict(pairs=pairs, diversity=diversity, codes=codes), indent=1))
    print("diag GPU minutes:", round(spent_min(), 2))


if __name__ == "__main__":
    main()
