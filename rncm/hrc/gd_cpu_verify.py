"""GD GPU-vs-CPU replay check (protocol §6, as CD0's): the first K evaluation contexts of a seed recomputed on CPU
from the same keys and compared with the GPU units. CPU only.
  python gd_cpu_verify.py --seed 40 [--k 8]  -> results/hrc/gd/gd_cpu_verify_s<seed>.json"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
H.set_threads()
import torch  # noqa: E402

import hrc_model as HM, hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE  # noqa: E402
import cd_common as CC, gd_common as G, gd_run as GR  # noqa: E402

S = SD.S


def mx(a, b):
    a, b = torch.nan_to_num(a.double(), nan=0.0), torch.nan_to_num(b.double(), nan=0.0)
    return float((a - b).abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    k = min(a.k, 4) if a.smoke else a.k
    cfg = GR.SMOKE if a.smoke else GR.FULL
    root = os.path.join(GR.RUNS, "gd_smoke" if a.smoke else "gd")
    d = os.path.join(root, f"s{a.seed}")
    ld = lambda n: torch.load(os.path.join(d, f"{n}.pt")) if os.path.exists(os.path.join(d, f"{n}.pt")) else None
    inp, alt = torch.load(os.path.join(root, "inputs.pt")), torch.load(os.path.join(root, "inputs_alt.pt"))
    m = SE.load_sd(os.path.join(DD.ROOT, f"gen_DENSE_s{a.seed}", "gen.pt"), "cpu")
    ce, ke, ka = inp["ctx_e"][:k], inp["codes_e"][:k], alt["codes_alt"][:k]
    ids = torch.tensor(GR.EVAL[:k])
    out = {}
    # plans, z*, completions
    pe = ld("plans_S2_eval")
    zc = torch.stack([G.partial_plan(m, ce, ids, GR.KEY_PLAN + p, "S2")[0] for p in range(2)])
    out["plans_S2_identical"] = bool(torch.equal(zc, pe["z"][:2, :k]))
    zs = CC.zstar(m, ce, ke); za = CC.zstar(m, ce, ka)
    out["zstar_identical"] = bool(torch.equal(zs, ld("zstar")["z"][:k]))
    out["zstar_alt_identical"] = bool(torch.equal(za, ld("zstar_alt")["z"][:k]))
    cg = ld("comp_S2_p0_r0")
    if cg is not None:
        cc = G.complete(m, ce, pe["z"][0][:k], pe["V"][0][:k], ids, GR.comp_key(0, 0))
        out["completion_S2_identical"] = bool(torch.equal(cc, cg["z"][:k]))
    # maps on the GPU's states (numerics only), selection swaps, RM-CE of the PLAN policy
    me, mp = ld("maps_S2_eval"), ld("maps_S2_post")
    V = pe["V"][0][:k]
    Uc, Mc, _ = G.state_maps(m, ce, pe["z"][0][:k], V, cand=list(range(HM.K1)))
    Up, Mp, _ = G.state_maps(m, ce, zs, V, cand=list(range(HM.K1)))
    out["maps_S2_max_abs"] = dict(U=mx(Uc, me["U"][0][:k]), M2=mx(Mc, me["M2"][0][:k]), U_post=mx(Up, mp["U"][:k]), M2_post=mx(Mp, mp["M2"][:k]))
    sw, dce = {}, {}
    ev = ld("eval_post_S2")
    for dd in GR.DS:
        gc, gg = G.select_degree(Up, V, dd), G.select_degree(mp["U"][:k], V, dd)
        sw[f"d{dd}"] = int((gc != gg).sum() // 2)
        if ev is not None:
            dce[f"d{dd}"] = float((G.state_ce(m, ce, zs, V, gc) - ev[f"PLAN_d{dd}"][:k]).abs().max())
    out["plan_topd_edge_swaps"], out["plan_rmce_max_abs_diff"] = sw, dce
    # S3 (incl. the donor plans)
    p3 = ld("plans_S3_eval")
    if p3 is not None:
        z3 = G.partial_plan(m, ce, ids, GR.KEY_PLAN, "S3")[0]
        out["plans_S3_identical"] = bool(torch.equal(z3, p3["z"][0][:k]))
        m3e = ld("maps_S3_eval")
        U3 = G.state_maps(m, ce, p3["z"][0][:k], p3["V"][0][:k])[0]
        out["maps_S3_max_abs_U"] = mx(U3, m3e["U"][0][:k])
    # E1-M1 / E1-M3 (one unit each)
    u1 = ld("m1_p0_r0")
    if u1 is not None:
        I = CC.fast_dep_info(m, ce, u1["z"][:k], rows=400)
        out["m1_max_abs_I"] = mx(I, u1["I"][:k])
    u3 = ld("m3_p0")
    if u3 is not None:
        M3 = G.m3_map(m, ce, pe["z"][0][:k], V, ids, u3["key"], R=cfg["R3"])
        out["m3_max_abs"] = mx(M3, u3["M3"][:k])
    ident = [v for kk, v in out.items() if kk.endswith("identical")]
    out["ok"] = bool(all(ident) and max(out["maps_S2_max_abs"].values()) < 1e-3)
    fn = os.path.join(root, f"gd_cpu_verify_s{a.seed}_smoke.json") if a.smoke else os.path.join(H.RES, "gd", f"gd_cpu_verify_s{a.seed}.json")
    json.dump(out, open(fn, "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
