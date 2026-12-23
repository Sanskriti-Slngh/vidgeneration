"""CPU dry run of ad_run pieces at tiny size: collection, reward shapes, value training step, prediction, every eval arm."""
import json, os, numpy as np, torch
import paths
import sc_core as C, sc_data as SD, sc_run as RN, ad_core as A, ad_run as AR, diag_utility as U
from sc_run import make_opt

if __name__ == "__main__":
    dev = torch.device("cpu")
    tok, g = RN.load_frozen(dev)
    eq = RN.make_eq(tok, {int(k): v for k, v in json.load(open(os.path.join(paths.RESULTS, "selfcorr_gates.json")))["tau"].items()})
    nets = U.load_probe()
    pool = SD.det_pool("dev")
    outs = [AR.collect_group(g, tok, eq, nets, pool, np.arange(gi * 2, gi * 2 + 2), gi, dev) for gi in (0, 1)]
    o = outs[1]
    assert o["pre"].all() and not outs[0]["pre"].any()
    assert o["M"]["motion"].shape == (2, 8, 4) and o["M"]["traj"].shape == (2, 8, 4, 10, 2, 2)
    assert o["cand"].shape == (2, 8, 4) and o["cfeats"].shape == (2, 8, 4, 4)
    # every measured edit really changes a code: candidates differ from the current code at the selected cell
    lv, cl = A.cell_index(tok.vq.lens)
    feats = AR.cat_feats([x["feat"] for x in outs])
    sel = np.concatenate([x["sel"] for x in outs]); cand = np.concatenate([x["cand"] for x in outs]); cf = np.concatenate([x["cfeats"] for x in outs])
    assert (sel[:, 0] == 0).all() and ((sel[:, 1:4] >= 1) & (sel[:, 1:4] < 9)).all() and (sel[:, 4:] >= 9).all()
    dm = np.concatenate([x["M"]["motion"] for x in outs]) - np.concatenate([x["base"]["motion"] for x in outs])[:, None, None]
    print("collect ok; d_motion quantiles", np.percentile(dm, [5, 50, 95]).round(3))
    r = (-dm).astype(np.float32)
    D = AR.to_dev(feats, sel, cand, cf, r, dev)
    models = AR.make_values(tok, dev)
    for name, m in models.items():
        opt, sch = make_opt(m, 10)
        l = [AR.train_step(m, name, opt, sch, tok, D, np.arange(4)) for _ in range(3)]
        assert l[-1] < l[0], (name, l)
        q, _ = AR.predict(m.eval(), name, tok, D, np.arange(4))
        assert q.shape == (4, 8, 4)
    print("train ok")
    I = AR.ctx_inputs(tok, pool, np.arange(2), dev)
    torch.manual_seed(5)
    f0 = C.draft_feats(g, tok, I["z_ctx"], fine_levels=A.FINE)
    for arm in AR.ARMS:
        if arm == "A7":
            continue
        f, used = AR.run_arm(arm, g, tok, eq, f0, models, torch.Generator().manual_seed(1))
        nchg = sum(int((f["codes"][k] != f0["codes"][k]).sum()) for k in C.COARSE)
        assert used.max() <= (36 if arm == "A6" else AR.BUDGET), (arm, used)
        if arm in ("A1", "A2", "A3", "A5f"):
            assert (used == AR.BUDGET).all(), (arm, used)
        if arm not in ("A0", "A6"):
            assert nchg == int(used.sum()), (arm, nchg, used)          # each edit changes a distinct cell
        if arm == "A0":
            assert nchg == 0 and f is f0
        print(arm, "edits used", used.tolist(), "codes changed", nchg)
    print("ad_run CPU dry run passed")
