"""E4 v2 pipeline test P0: F adequacy probe (E4_V2_AMENDMENTS.md §B8). Trains ONLY the plan model F and measures its fit;
no gate, schedule, revision or discovery quantity is computed, so no Stage 1 rule is observed. Used to fix F's
training budget before Stage 1. Adequacy ratio = KL(p || q_SEQ) / TC_p with TC_p = E_p log p(x | c) + n log V
(exact: every marginal is uniform). Small world: exact over 16 contexts; full world: MC over 2,048 p-samples.
  python e4_f_probe.py small|full -> results/hrc/e4/e4_f_probe_<size>.json   (the original D = 64, L = 3 probe)
  python e4_f_probe.py full --D 128 --L 4 --tag full_D128L4 -> e4_f_probe_full_D128L4.json (approved option (a))
  python e4_f_probe.py full --tag full_D64L3_rerun            -> a same-seed reproduction of the original, saved for
                                                                 the error breakdown (e4_f_diagnose.py)
Weights are saved to runs/hrc/e4/fprobe_<tag>.pt at every checkpoint when --tag is given. Training distribution,
steps, batch, schedule and the adequacy evaluation are identical in every variant."""
import itertools, json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F_  # noqa: E402

import e4_core as K  # noqa: E402
import e4_eq as Q  # noqa: E402
import e4_models as M  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "hrc", "e4")
RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "hrc", "e4")


def adequacy(Fm, w, size, rng):
    n = w.n
    if size == "small":
        grid = torch.tensor(list(itertools.product(range(w.V), repeat=n)))
        cs = np.random.default_rng(88_450).standard_normal((16, 8)).astype(np.float32)
        kl, tc = [], []
        for c in cs:
            p = w.log_p(grid.numpy(), np.repeat(c[None], len(grid), 0)).numpy()
            lq, _, _ = K.teacher_forced_logq(Fm, K.Seq(n), torch.from_numpy(c)[None].expand(len(grid), -1), grid)
            P = np.exp(p)
            kl.append((P * (p - lq.numpy())).sum()); tc.append((P * p).sum() + n * math.log(w.V))
        return dict(kl=float(np.mean(kl)), tc=float(np.mean(tc)), ratio=float(np.mean(kl) / np.mean(tc)))
    c, _, x = w.sample(np.random.default_rng(88_451), 2048)
    lp = w.log_p(x, c).numpy()
    lq, _, _ = K.teacher_forced_logq(Fm, K.Seq(n), K.tt(c), K.tt(x))
    d = lp - lq.numpy()
    tc = lp + n * math.log(w.V)
    return dict(kl=float(d.mean()), kl_se=float(d.std() / math.sqrt(len(d))), tc=float(tc.mean()), ratio=float(d.mean() / tc.mean()))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("size", choices=["small", "full"])
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    size, tag = a.size, a.tag or a.size
    if a.tag is None and (a.D, a.L) != (64, 3):
        raise SystemExit("a non-default F needs --tag (the original probe's JSON is preserved)")
    w = Q.EqWorld(n=7, V=3, R=3, kappa_L=1.5, seed=88_301) if size == "small" else Q.EqWorld()
    steps, batch, lr, every = 16_000, 512, 2e-3, 2000
    torch.manual_seed(40)
    Fm = M.FullNet(w.n, w.V, D=a.D, L=a.L)
    opt = torch.optim.AdamW(Fm.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = np.random.default_rng(40_011)
    res = dict(size=size, D=a.D, L=a.L, n_params=M.n_params(Fm), steps=steps, batch=batch, lr=lr,
               schedule="cosine to 0.05 lr", threads=torch.get_num_threads(), checkpoints=[])
    t0 = time.time()
    for s in range(1, steps + 1):
        c, _, x = w.sample(rng, batch)
        c, x = K.tt(c), K.tt(x)
        hid = K.rand_hidden(rng, batch, w.n)
        ce = F_.cross_entropy(Fm(c, x, ~hid).reshape(-1, w.V), x.reshape(-1), reduction="none").view(batch, w.n)
        loss = (w.n * (ce * hid).sum(1) / hid.sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if s % every == 0:
            Fm.eval()
            ad = adequacy(Fm, w, size, rng); ad.update(step=s, seconds=round(time.time() - t0, 1))
            res["checkpoints"].append(ad); print(ad, flush=True)
            Fm.train()
            json.dump(res, open(os.path.join(OUT, f"e4_f_probe_{tag}.json"), "w", encoding="utf-8", newline="\n"), indent=1)
            if a.tag:
                torch.save(dict(state=Fm.state_dict(), D=a.D, L=a.L, step=s), os.path.join(RUNS, f"fprobe_{tag}.pt"))


if __name__ == "__main__":
    main()
