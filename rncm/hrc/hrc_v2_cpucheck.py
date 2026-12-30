"""Recipe v2 CPU conditions (PROTOCOL_HRC.md §10, criteria fixed before the v2 results; CPU only).
(a)-(c): the named tests in results/hrc/tests_phaseA.json (all Phase A tests must pass too).
(d): matched CPU runs of v1 and v2 (seed 39, batch 8, 300 steps, warm-up 150, validation every 100 steps on 64 dev2
contexts). v2 passes if at every validation, at both levels, Hq >= 0.5 nats/slot and >= 16 distinct codes, and the
final checkpoint's data dependence of q (total variation, hrc_diag.code_usage on the same 64 contexts) is >= 10x v1's.
Non-discriminative if v1 itself passes the per-validation part.
usage: venv python rncm/hrc/hrc_v2_cpucheck.py <dir of col_v1 / col_v2 runs>  -> results/hrc/v2_cpu_check.json"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import torch  # noqa: E402
import hrc_diag as HD  # noqa: E402

TESTS_ABC = dict(a="v2_no_bypass_on_hidden_rows", b="v2_hidden_rows_reach_both_levels", c1="v2_recipe_v1_unchanged",
                 c2="v2_relaxed_warmup_rows")


def vals(run_dir):
    out = []
    for line in open(os.path.join(run_dir, "log.jsonl")):
        j = json.loads(line)
        if "eval" in j:
            out.append({k: j["eval"].get(k) for k in ("step", "Hq1", "Hq2", "distinct_z1_codes", "distinct_z2_codes",
                                                      "kl1_level", "kl2_level", "gain", "hit1", "hit2", "active1", "active2")})
    return out


def per_val_ok(v):
    return all(r["Hq1"] >= 0.5 and r["Hq2"] >= 0.5 and r["distinct_z1_codes"] >= 16 and r["distinct_z2_codes"] >= 16 for r in v)


def main():
    base = sys.argv[1]
    import hrc_eval as HE
    ev = H.C.dev2()
    tok = H.C.load_tok("A_ovr", dev="cpu")
    vcodes, vctx = H.C.encode(tok, ev.frames[:64], bs=64, dev="cpu")
    res = dict(criteria="PROTOCOL_HRC.md §10 (d)", runs={})
    for r in ("v1", "v2"):
        d = os.path.join(base, f"col_{r}")
        m = HE.load_model(os.path.join(d, "gen.pt"), torch.device("cpu"))
        res["runs"][r] = dict(validations=vals(d), final_code_usage=HD.code_usage(m, vctx.float(), vcodes))
        res["runs"][r]["per_validation_ok"] = per_val_ok(res["runs"][r]["validations"])
    R = res["runs"]
    tv = {lv: (R["v2"]["final_code_usage"][f"q{lv}_data_dependence_tv"], R["v1"]["final_code_usage"][f"q{lv}_data_dependence_tv"])
          for lv in (1, 2)}
    res["data_dependence_ratio_v2_over_v1"] = {f"z{lv}": a / max(b, 1e-12) for lv, (a, b) in tv.items()}
    tv_ok = all(a >= 10 * b for a, b in tv.values())
    res["d_pass"] = bool(R["v2"]["per_validation_ok"] and tv_ok)
    res["d_discriminative"] = not R["v1"]["per_validation_ok"]
    tp = json.load(open(os.path.join(H.RES, "tests_phaseA.json")))
    res["tests"] = {k: bool(tp.get(n, {}).get("ok")) for k, n in TESTS_ABC.items()}
    res["all_tests_pass"] = all(v.get("ok") for k, v in tp.items() if not k.startswith("_"))
    res["failing_tests"] = [k for k, v in tp.items() if not k.startswith("_") and not v.get("ok")]
    res["conditions_met"] = bool(res["d_pass"] and all(res["tests"].values()) and res["all_tests_pass"])
    json.dump(res, open(os.path.join(H.RES, "v2_cpu_check.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1, default=float))
    for r in ("v1", "v2"):
        print(r, json.dumps(R[r]["final_code_usage"], default=float))
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
