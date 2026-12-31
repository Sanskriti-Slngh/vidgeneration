"""Direction A loss-scale check (CPU only; EXPLORATORY; 2026-12-31). For a checkpoint (and a fresh initialization with
the same torch seed), on dev2 videos with the posterior plan visible (an R row) and no input corruption, compare the
two realizer estimators on the SAME model and videos:
  ARDM (HRC):            k ~ U{1..N};                    L = mean_rows N * mean_{hidden} CE
  pooled cosine (G-FLAT): k = ceil(N cos(pi u / 2)), u ~ U(0, 1);  L = N * sum_rows,hidden CE / sum_rows k
Both put total weight 1 on the mask levels x = k / N (uniform for ARDM; x / sqrt(1 - x^2) for pooled cosine), so their
values differ only through how CE depends on x. Reports both values, their ratio, and CE per token by mask-level bin.
-> results/hrc/audit12/loss_scale_<tag>.json
usage: venv python rncm/hrc/hrc_loss_scale_cpu.py --ckpt runs/hrc/gen_HRCe2_s40/gen.pt --tag HRCe2_s40"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import hrc_common as H  # noqa: E402
import hrc_eval as HE, hrc_sample as HS, hrc_model as HM  # noqa: E402
import models as Mo  # noqa: E402

N_VID, N_MASK, BS = 256, 8, 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--init_seed", type=int, default=40)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    ev = H.C.dev2()
    tok = H.C.load_tok("A_ovr", dev="cpu")
    with torch.no_grad():
        codes, ctx = H.C.encode(tok, ev.frames[:N_VID], bs=64, dev="cpu")
    models = {}
    if a.ckpt:
        models["trained"] = HE.load_model(a.ckpt, torch.device("cpu"))
    torch.manual_seed(a.init_seed)
    models["init"] = HM.HRCGen().eval()
    g = torch.Generator().manual_seed(0)
    N = Mo.N_TOK
    k_ardm = torch.randint(1, N + 1, (N_MASK, N_VID), generator=g)
    k_cos = Mo.cosine_count(torch.full((N_MASK, N_VID), float(N)), torch.rand(N_MASK, N_VID, generator=g))
    order = torch.rand(N_MASK, N_VID, N, generator=g).argsort(-1).argsort(-1)
    out = dict(label="EXPLORATORY CPU loss-scale check for Direction A (no training)", n_videos=N_VID, n_masks=N_MASK,
               ckpt=a.ckpt, models={})
    bins = np.linspace(0, 1, 11)
    for name, m in models.items():
        ids = torch.arange(N_VID)
        with torch.no_grad():
            z1, z2, _, _ = HS.posterior_plan(m, ctx, codes, ids, HE.SEED_POST)
        F1 = torch.zeros_like(z1, dtype=torch.bool); F2 = torch.zeros_like(z2, dtype=torch.bool)
        res = {}
        for kind, kk in (("ardm", k_ardm), ("cosine", k_cos)):
            ce_sum, k_sum, per_row, xs, cs = 0.0, 0, [], [], []
            for j in range(N_MASK):
                msk = order[j] < kk[j][:, None]
                for i in range(0, N_VID, BS):
                    sl = slice(i, i + BS)
                    lv, _, _ = HS.logits(m, ctx[sl], codes[sl], msk[sl], z1[sl], F1[sl], z2[sl], F2[sl])
                    ce = F.cross_entropy(lv.reshape(-1, Mo.VOCAB), codes[sl].reshape(-1), reduction="none").view(-1, N)
                    hid = msk[sl].float()
                    s = (ce * hid).sum(1)
                    ce_sum += float(s.sum()); k_sum += int(hid.sum())
                    per_row.append((N * s / hid.sum(1)).numpy())
                    xs.append((hid.sum(1) / N).numpy()); cs.append((s / hid.sum(1)).numpy())
            per_row, xs, cs = np.concatenate(per_row), np.concatenate(xs), np.concatenate(cs)
            res[kind] = dict(per_row_mean_estimator=float(per_row.mean()), pooled_estimator=float(N * ce_sum / k_sum),
                             mean_mask_fraction=float(xs.mean()),
                             ce_per_token_by_mask_fraction={f"{bins[b]:.1f}-{bins[b + 1]:.1f}": float(cs[(xs > bins[b]) & (xs <= bins[b + 1])].mean())
                                                            for b in range(10) if ((xs > bins[b]) & (xs <= bins[b + 1])).any()})
            print(name, kind, {k: v for k, v in res[kind].items() if k != "ce_per_token_by_mask_fraction"}, round(time.time() - t0), "s", flush=True)
        res["HRC_E2_objective_value"] = res["ardm"]["per_row_mean_estimator"]
        res["DirectionA_objective_value"] = res["cosine"]["pooled_estimator"]
        res["ratio_A_over_E2"] = res["DirectionA_objective_value"] / res["HRC_E2_objective_value"]
        out["models"][name] = res
    assert not torch.cuda.is_initialized()
    out["seconds"] = round(time.time() - t0)
    os.makedirs(os.path.join(H.RES, "audit12"), exist_ok=True)
    json.dump(out, open(os.path.join(H.RES, "audit12", f"loss_scale_{a.tag}.json"), "w", newline="\n"), indent=1)
    print("wrote", flush=True)


if __name__ == "__main__":
    main()
