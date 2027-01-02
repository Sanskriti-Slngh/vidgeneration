"""CD0 hardware amendment (matrix §5.1, item 5): CPU re-computation of the GPU job from the SAME inputs (inputs.pt).
One process per seed (--seed). Recomputes on CPU, FP32:
  z* (evaluation set), both prior samples (ranking + evaluation sets)          -> slot agreement with the GPU
  both leak-free maps from the GPU's samples (identical inputs)                -> |diff|, top-55 / top-110 edge swaps per
                                                                                  context, global-graph swaps
  the GO-relevant graphs rebuilt from the CPU maps                              -> contexts whose graph differs
  RM-CE on the first 64 evaluation contexts under every graph (GPU graphs)     -> |diff|
  contexts whose GO-relevant graph differs are re-scored on CPU under the CPU graph -> rmce_cpu_graphs.pt, so the GO
                                                                                  rule can be applied both ways
-> runs/hrc/cd0/s<seed>/cpu_verify.pt and results/hrc/cd_design/cd0_cpu_verify_s<seed>.json"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE  # noqa: E402
import cd_common as CC  # noqa: E402
import cd0_dense_check as CD  # noqa: E402

N_RM = 64


def swaps(A, B, k):
    """A, B (n, S, S) maps -> per-context number of edges in A's top-k and not in B's (= edge swaps)."""
    a = CC.topk_graph(A, k).reshape(len(A), -1) > 0
    b = CC.topk_graph(B, k).reshape(len(B), -1) > 0
    return (a & ~b).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    s = a.seed
    t0 = time.time()
    inp = torch.load(os.path.join(CD.OUT, "inputs.pt"))
    load = lambda n: torch.load(os.path.join(CD.OUT, f"s{s}", f"{n}.pt"))
    m = SE.load_sd(os.path.join(DD.ROOT, f"gen_DENSE_s{s}", "gen.pt"), "cpu")
    R, V = dict(seed=s), {}
    off = SD.OFFDIAG

    zs_g = load("zstar_eval")["zstar"]
    zs_c = torch.cat([CC.zstar(m, inp["ctx_e"][i:i + 64], inp["codes_e"][i:i + 64]) for i in range(0, 256, 64)])
    R["zstar_slot_agree"] = float((zs_c == zs_g).float().mean())

    maps_c = {}
    for part, ctx, ids in (("rank", inp["ctx_r"], CD.RANK), ("eval", inp["ctx_e"], CD.EVAL)):
        zg, Ig = load(f"samples_{part}"), load(f"maps_{part}")
        for i, key in enumerate(CD.KEYS):
            zc = torch.cat([CC.sample_prior(m, ctx[b:b + 64], torch.tensor(ids[b:b + 64]), key) for b in range(0, 256, 64)])
            R[f"z{i + 1}_{part}_slot_agree"] = float((zc == zg[f"z{i + 1}"]).float().mean())
            R[f"z{i + 1}_{part}_contexts_identical"] = int((zc == zg[f"z{i + 1}"]).all(1).sum())
            Ic = torch.cat([CC.fast_dep_info(m, ctx[b:b + 16], zg[f"z{i + 1}"][b:b + 16]) for b in range(0, 256, 16)])
            maps_c[f"I{i + 1}_{part}"] = Ic
            G = Ig[f"I{i + 1}"]
            d = (Ic - G)[:, off].abs()
            R[f"I{i + 1}_{part}"] = dict(max_abs=float(d.max()), mean_abs=float(d.mean()),
                                         max_rel=float((d / G[:, off].abs().clamp_min(1e-3)).max()),
                                         **{f"top{k}_swaps_total": int(swaps(Ic.numpy(), G.numpy(), k).sum()) for k in (55, 110)},
                                         **{f"top{k}_contexts_with_swap": int((swaps(Ic.numpy(), G.numpy(), k) > 0).sum()) for k in (55, 110)})
        print(part, time.time() - t0, flush=True)

    # GO-relevant graphs rebuilt from the CPU maps
    d_c = dict(maps_c)
    Gc = CD.graphs(s, d_c, inp, "primary")
    Gg = load("graphs_primary")
    rm_g = load("rmce_primary")
    diff = {n: (Gc[n] != Gg[n]).flatten(1).any(1) for n in Gg}
    R["go_graph_contexts_differing"] = {n: int(v.sum()) for n, v in diff.items()}
    rm_cg = {}
    for n in Gg:
        r = rm_g[n].clone()
        idx = torch.nonzero(diff[n]).flatten()
        if len(idx):
            r[idx] = CC.rmce_rows(m, inp["ctx_e"][idx], zs_g[idx], inp["masks_e"][idx], Gc[n][idx])
        rm_cg[n] = r
    R["rmce_cpu_graphs_minus_gpu_mean"] = {n: float((rm_cg[n] - rm_g[n]).mean()) for n in Gg}

    # RM-CE from identical inputs on a 64-context subset, every graph
    G2, rm2 = load("graphs_secondary") if os.path.exists(os.path.join(CD.OUT, f"s{s}", "graphs_secondary.pt")) else {}, \
        load("rmce_secondary") if os.path.exists(os.path.join(CD.OUT, f"s{s}", "rmce_secondary.pt")) else {}
    allG, allR = {**Gg, **G2}, {**rm_g, **rm2}
    sub = slice(0, N_RM)
    rd = {}
    for n in allR:
        rc = CC.rmce_rows(m, inp["ctx_e"][sub], zs_g[sub], inp["masks_e"][sub], allG[n][sub])
        rd[n] = float((rc - allR[n][sub]).abs().max())
    R["rmce_subset_max_abs"] = rd
    R["rmce_subset_n"] = N_RM
    R["cpu_s"] = round(time.time() - t0, 1)
    torch.save(dict(maps_cpu=maps_c, graphs_cpu=Gc, rmce_cpu_graphs=rm_cg), os.path.join(CD.OUT, f"s{s}", "cpu_verify.pt"))
    json.dump(R, open(os.path.join(CD.RES, f"cd0_cpu_verify_s{s}.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
