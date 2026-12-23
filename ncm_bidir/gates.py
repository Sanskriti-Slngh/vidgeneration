"""Gates G3 and G4 (DESIGN_v2 section 7), after both fine-tunes. -> results/g3_g4.json
G3: forward-mode validation cross-entropy per level (256 val videos, clean inputs) of A2 within 2% of A1 (A0 reported too).
G4: on 256 held-out val contexts, A2 drafts levels 0..M itself (seeded); targets = codes of the nearest of 16 valid futures (as in
    training). Pass if the full-mode revised codes match the target more often than the draft does, at each of levels 0, 1, 2.
    The blind mode is reported, not gated.
"""
import json, os, sys, time
import numpy as np
import torch

import paths
from paths import NCM
from util import dump, ledger, setup_gpu
from train_gen import load_tok, encode_batch
from revise import M, load_rev
from simdata import candidate_videos, choose_targets
from data import eval_set
from sim import simulate

TOK = os.path.join(NCM, "runs", "tok_joint")
RUNS = dict(A0=os.path.join(NCM, "runs", "gen_ncm_10k", "gen.pt"), A1=os.path.join(paths.HERE, "runs", "ft_norev", "gen.pt"),
            A2=os.path.join(paths.HERE, "runs", "ft_rev", "gen.pt"))


@torch.no_grad()
def val_ce(g, tok, val, dev):
    g.eval(); g.corrupt = False
    tot = 0
    for i in range(0, len(val), 32):
        x = val[i:i + 32].to(dev)
        zc, codes = encode_batch(tok, x)
        torch.manual_seed(i)
        _, c, _ = g.loss(tok, zc, codes)
        tot = tot + c.cpu() * len(x)
    return (tot / len(val)).tolist()


@torch.no_grad()
def g4(g, tok, dev, n=256, bs=32):
    s = simulate(1234, n, False)
    video, b4, gl = torch.from_numpy(s["video"]), s["before4"], torch.from_numpy(s["glyphs"])
    assert torch.equal(video, eval_set("val", n, 15))
    acc = {m: torch.zeros(M + 1) for m in ("draft", "full", "blind")}
    rec = 0
    for i in range(0, n, bs):
        x = video[i:i + bs].to(dev)
        z_ctx = tok.encode_latent(x[:, :5])
        torch.manual_seed(5000 + i)
        contribs, dcodes, pkv = g.draft(tok, z_ctx)
        cands = candidate_videos(video[i:i + bs], b4[i:i + bs], gl[i:i + bs], 16, 9000 + i, dev)
        tgt, j, _ = choose_targets(tok, cands, sum(contribs), M)
        rec += int((j == 0).sum())
        for mode in ("full", "blind"):
            lg = g.rev_logits(tok, contribs, mode, pkv=pkv)
            acc[mode] += torch.stack([(l.argmax(-1) == tgt[k]).float().mean(1).sum().cpu() for k, l in enumerate(lg)])
        acc["draft"] += torch.stack([(dcodes[k] == tgt[k]).float().mean(1).sum().cpu() for k in range(M + 1)])
    acc = {m: (v / n).tolist() for m, v in acc.items()}
    return dict(acc=acc, target_is_recorded=rec / n, ok=all(acc["full"][k] > acc["draft"][k] for k in (0, 1, 2)))


def main():
    dev = setup_gpu()
    from util import used_min, BUDGET_TOTAL_MIN  # audit addendum: budget guard
    if used_min() + 3 > BUDGET_TOTAL_MIN:
        print('budget guard: not starting'); sys.exit(2)
    t0 = time.time()
    tok = load_tok(TOK, dev)
    val = eval_set("val", 256, 15)
    res = dict(val_ce={})
    models = {}
    for arm, p in RUNS.items():
        g, _ = load_rev(p, tok, dev, init_only=(arm == "A0"))
        models[arm] = g
        res["val_ce"][arm] = [round(v, 4) for v in val_ce(g, tok, val, dev)]
    a1, a2 = res["val_ce"]["A1"], res["val_ce"]["A2"]
    res["g3_rel_diff_A2_vs_A1"] = [round(b / a - 1, 4) for a, b in zip(a1, a2)]
    res["g3_ok"] = all(b <= a * 1.02 for a, b in zip(a1, a2))
    res["g4"] = g4(models["A2"], tok, dev)
    res["g4_ok"] = res["g4"]["ok"]
    torch.cuda.synchronize()
    sec = time.time() - t0
    res["gpu_sec"] = round(sec, 1)
    dump(res, "g3_g4.json")
    print(json.dumps(res, indent=1))
    print("GPU minutes used so far:", round(ledger("gates_g3_g4", sec), 2))
    sys.exit(0 if res["g3_ok"] and res["g4_ok"] else 1)


if __name__ == "__main__":
    main()
