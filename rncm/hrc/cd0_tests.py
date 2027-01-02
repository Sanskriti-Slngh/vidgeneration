"""CD0 CPU tests, run before the GPU job (matrix §5.1 / §5.2). -> results/hrc/cd_design/cd0_tests.json"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE, hrc_sd_precheck as D0  # noqa: E402
import cd_common as CC, cd0_pairs as CP  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import simcoupled as SC  # noqa: E402
from tools import splits as SPL  # noqa: E402

C = H.C
OUT = os.path.join(H.RES, "cd_design", "cd0_tests.json")
RANK, EVAL = range(256, 512), range(512, 768)
NEW_SEEDS = (85_001, 85_002, 85_100, 85_200, 85_300, 86_000)


def main():
    R = {}
    ev = C.dev2()
    ids = list(range(512, 516))
    tok = C.load_tok("A_ovr", dev="cpu")
    codes, ctx = C.encode(tok, ev.frames[ids], bs=16, dev="cpu")
    m = SE.load_sd(os.path.join(DD.ROOT, "gen_DENSE_s40", "gen.pt"), "cpu")
    zs = CC.zstar(m, ctx, codes)
    off = SD.OFFDIAG

    # T1 fast map == dep_info
    I0, I1 = SE.dep_info(m, ctx, zs), CC.fast_dep_info(m, ctx, zs)
    d = float((I0 - I1)[:, off].abs().max())
    same = [bool((CC.topk_graph(I0.numpy(), k) == CC.topk_graph(I1.numpy(), k)).all()) for k in (55, 110)]
    R["fast_dep_info_equals_dep_info"] = dict(max_abs=d, topk_identical=same, ok=d < 1e-4 and all(same))

    # T2 fp32 plan_lp == hrc_sd.plan_lp (CPU)
    hid = torch.rand(4, SD.S, generator=torch.Generator().manual_seed(3)) < 0.5
    g = torch.ones(4, SD.S, SD.S)
    d = float((SD.plan_lp(m, ctx, zs, hid, g) - CC.plan_lp(m, ctx, zs, hid, g)).abs().max())
    R["plan_lp_equal"] = dict(max_abs=d, ok=d < 1e-4)

    # T3 RM-CE == D1's rmce_gates (dense and the s40 MEAS graph)
    masks = D0.pm_masks_for(ids)
    out = {}
    for name, G in (("dense", torch.ones(SD.S, SD.S) * off), ("meas", DD.graph_for("MEAS", 40))):
        a = DD.rmce_gates(m, ctx, zs, masks, DD.graph_rows(G, 4, "cpu"))
        b = CC.rmce_rows(m, ctx, zs, masks, torch.as_tensor(G).float().expand(4, SD.S, SD.S).clone())
        out[name] = float((a - b).abs().max())
    R["rmce_equals_d1"] = dict(max_abs=out, ok=max(out.values()) < 1e-3)

    # T4 sampler == hrc_sd_eval.fixed22 on CPU (same generators on CPU)
    za, _ = SE.fixed22(m, ctx, torch.tensor(ids), 85_001, torch.ones(4, SD.S, SD.S))
    zb = CC.sample_prior(m, ctx, torch.tensor(ids), 85_001)
    R["sampler_equals_fixed22"] = dict(slot_agree=float((za == zb).float().mean()), ok=float((za == zb).float().mean()) >= 0.99)

    # T5 first_bounce == EvalSet ground truth (all 512 CD0 contexts)
    ii = list(RANK) + list(EVAL)
    fb = CP.first_bounce(ev.state4[ii])
    gt = np.array([[ev.graphs[i][d]["first_bounce"] for d in range(2)] for i in ii])
    R["first_bounce_matches"] = dict(agree=float((fb == gt).mean()), ok=bool((fb == gt).all()))

    # T6 pair constraints
    P = CP.build()
    fb = P["fb"].reshape(-1, 4, 2); st = P["state"].reshape(-1, 4, 2, 4); lab = P["labels"].reshape(-1, 4, 2)
    dg = P["digit"].reshape(-1, 4)
    cnt = np.array([CP._ctx(P["state"][i:i + 1], P["U"][i:i + 1])[1][0] for i in range(len(P["state"]))]).reshape(-1, 4, 2)
    ok_n = (st[:, 1] == st[:, 0]).all() and (lab[:, 1] != lab[:, 0]).all()
    ok_s = (fb[:, 2] == fb[:, 0]).all() and (cnt[:, 2] == cnt[:, 0]).all()
    b = np.arange(len(fb))
    d_s = dg[:, 3]
    moved = np.abs(fb[b, 3, d_s] - fb[b, 0, d_s])
    cross = (fb[b, 3, d_s] == 11) != (fb[b, 0, d_s] == 11)
    ok_t = ((moved >= 3) | cross).all() and (fb[b, 3, 1 - d_s] == fb[b, 0, 1 - d_s]).all() and (cnt[:, 3] == cnt[:, 0]).all()
    fr = P["frames"].reshape(-1, 4, 15, 64, 64)[:, :, :5]
    ok_f = all((np.abs(fr[:, v] - fr[:, 0]).sum((1, 2, 3)) > 0).all() for v in (1, 2, 3))
    R["pairs"] = dict(n_base=int(len(fb)), nuis=bool(ok_n), same=bool(ok_s), struct=bool(ok_t), context_frames_differ=bool(ok_f),
                      struct_into_or_out_of_window=float(cross.mean()), ok=bool(ok_n and ok_s and ok_t and ok_f))

    # T7 graph builders
    rng = np.random.default_rng(0)
    I = rng.random((8, SD.S, SD.S)).astype(np.float32)
    okg = []
    for rho in (0.10, 0.20):
        k = int(round(rho * 552))
        a = CC.topk_graph(np.nanmean(np.where(off.numpy(), I, np.nan), 0)[None], k)[0]
        okg.append(bool((a == D0.measured_graph(I, rho).numpy()).all()))
        G = CC.topk_graph(I, k); okg.append(bool((G.reshape(8, -1).sum(1) == k).all()) and not G[:, ~off.numpy()].any())
        cg = CC.count_graph(I[0], G.sum(1)); okg.append(bool((cg.sum(1) == G.sum(1)).all()))
        mk = D0.pm_masks_for(range(8)).numpy()
        vg = CC.vis_graph(I[0], mk, k)
        okg.append(bool(all((vg[bb, t][mk[bb, t]] == 0).all() and vg[bb, t].sum() <= k for bb in range(8) for t in range(8))))
    R["graph_builders"] = dict(checks=okg, ok=all(okg))

    # T8 seeds unused elsewhere; no sealed pool
    used = set(SPL.SEEDS.values()) | {SPL._FINAL, SPL._CONFIRM2} | set(SPL.OLD_POOLS.values())
    R["seeds_fresh"] = dict(ok=not (set(NEW_SEEDS) & used))
    R["context_sets"] = dict(ok=not (set(RANK) | set(EVAL)) & (set(DD.PRIMARY) | set(DD.DISC)) and not set(RANK) & set(EVAL))

    R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(R, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
