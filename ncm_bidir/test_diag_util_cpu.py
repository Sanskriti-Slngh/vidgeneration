"""CPU test of diag_utility at tiny size: no-op exactness, one changed code per single edit, combos, validity controls."""
import json, numpy as np, torch
import diag_utility as U
import sc_data as SD
import sc_run as RN

if __name__ == "__main__":
    dev = torch.device("cpu")
    tok, g = RN.load_frozen(dev)
    eq = RN.make_eq(tok, json.load(open(U.os.path.join(U.R, "selfcorr_gates.json")))["tau"] and {int(k): v for k, v in json.load(open(U.os.path.join(U.R, "selfcorr_gates.json")))["tau"].items()})
    nets = U.load_probe()
    SD.POOLS["util"]["n"] = 8
    pool = SD.det_pool("util")
    G = U.run_group(g, tok, eq, nets, pool, np.arange(2), dev)
    rows = G["rows"]
    assert len({(r["ctx"], r["level"], r["cell"]) for r in rows}) == 16
    assert all(r["code"] != r["drawn"] for r in rows)
    assert all(sum(r["is_ncm"] for r in rows if (r["ctx"], r["level"], r["cell"]) == k) == 4 for k in {(r["ctx"], r["level"], r["cell"]) for r in rows})
    orc = [r for r in rows if r["is_oracle"]]
    assert all(r["code"] == r["target"] for r in orc)
    sm = U.apply_edits(g, tok, G, G["edits"], nets, bs=24)
    bm, cm = U.base_metrics(g, tok, G, nets)
    # an edit that changes nothing reproduces the base metrics exactly
    nop = U.apply_edits(g, tok, G, [(0, []), (1, [])], nets)
    assert np.allclose(nop["motion"], bm["motion"]) and np.allclose(nop["identity"], bm["identity"]), (nop["motion"], bm["motion"])
    cb = U.combos(G, rows, sm, bm)
    print("rows", len(rows), "oracle rows", len(orc), "combos", [(c["kind"], len(c["members"])) for c in cb])
    dm = sm["motion"] - bm["motion"][[r["lc"] for r in rows]]
    print("d_motion quantiles", np.percentile(dm, [5, 50, 95]).round(3))
    cp = pool["pos"][:2, SD.CTX - 1]
    v_true = U.validity(pool["pos"][:2, SD.CTX:].astype(np.float32), cp)
    assert np.allclose(v_true, 0), v_true
    v_oth = U.validity(pool["pos"][[1, 0], SD.CTX:].astype(np.float32), cp)
    v_tr = U.validity(cm["true_traj"], cp)
    print("validity exact true", v_true, "tracked true", v_tr.round(3), "other context", v_oth.round(3), "draft", U.validity(bm["traj"], cp).round(3))
    assert (v_oth > 1).all()
    print("diag_utility CPU test passed")
