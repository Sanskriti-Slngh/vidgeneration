"""Design check before the S3-A evaluation (review finding 4): is the shared early variable S identical across the
completions that share an S key, at the ACTUAL Phase 3 batch layout (eval3.p3_item: k = 128 nested rows per context,
2 contexts per batch of 256; k = 64 coupled rows, 4 contexts per batch)? GPU fp16 changed token draws across DIFFERENT
batch sizes in the visual check, so every arm's S is drawn exactly as p3_item draws it and compared within groups.
Also reported (information only): S agreement for the same keys drawn at a different layout (one context per batch).
Uses the S3-0 smoke generators (same code paths as the trained arms) on calibration contexts mcal3 1024..1031: no
evaluation pool, no trained-arm output. Ledger job. -> results/s3/amend/s_identity_precheck.json"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3common as C  # noqa: E402  (first: selects the Study 3 ledger)
import ledger  # noqa: E402
import simevents as SE  # noqa: E402
import s3sampler as SS  # noqa: E402
import eval3 as E3  # noqa: E402

OUT = os.path.join(C.RES3, "amend", "s_identity_precheck.json")


def draw(gen, arm, ctx1, i, slots, s_seed, per):
    """S states for context i under the p3_item layout with `per` contexts per batch (context i repeated as the
    batch partner, distinct ids, exactly as p3_item builds rows)."""
    k = len(slots)
    sl = torch.tensor(slots, device=E3.dev)
    cs = [i + 10 * j for j in range(per)]                                   # distinct context ids in one batch
    c = ctx1.expand(k * per, -1, -1, -1, -1)
    base = torch.cat([torch.full((k,), 10 ** 6 * q, device=E3.dev, dtype=torch.long) for q in cs])
    s_ids = base + sl[:, 0].repeat(per)
    out = []
    for j in range(0, len(c), E3.BS):
        st = SS.draw_S(gen, arm, c[j:j + E3.BS], s_ids[j:j + E3.BS], s_seed)
        out.append(E3.s_state_of(arm, st))
    return torch.cat(out)[:k].cpu().numpy().astype(np.int64)               # rows of context cs[0]


def main():
    job = ledger.Job("S3-A shared-S precheck (smoke generators, calibration contexts)", mem_gib=C.MEM_EVAL)
    pool = SE.mcal3(2048, "primary")
    tok = C.load_tok("A_ovr")
    nested = [(p, 1000 + 10 * p + f) for p in range(E3.P_S) for f in range(E3.F_R)]
    pairs = []
    for q in range(E3.N_PAIR):
        sa, sb, ra, rb = 100 + 2 * q, 101 + 2 * q, 5000 + 2 * q, 5001 + 2 * q
        pairs += [(sa, ra), (sa, rb), (sb, ra), (sb, rb)]
    res = {}
    with torch.no_grad():
        _, ctx = C.encode(tok, pool.frames[1024:1032])
        for arm in ("hier", "mask", "flat", "lat", "noise", "naive"):
            p = os.path.join(C.RUNS3, "smoke", f"gen_{arm}", "gen.pt")
            if not os.path.exists(p):
                res[arm] = "no smoke generator"; continue
            gen = E3.load_gen(arm, p)
            r = {}
            for item, slots, seed, per in (("nested", nested, E3.SEED_P3, 2), ("coupled", pairs, E3.SEED_CPL, 4)):
                s_slot = np.array([x[0] for x in slots])
                ok, agree_other = [], []
                for i in range(8):
                    S_act = draw(gen, arm, ctx[i:i + 1], i, slots, seed, per)
                    S_one = draw(gen, arm, ctx[i:i + 1], i, slots, seed, 1)
                    ok.append(all((S_act[s_slot == g] == S_act[s_slot == g][:1]).all() for g in np.unique(s_slot)))
                    agree_other.append(float((S_act == S_one).all(1).mean()))
                r[item] = dict(contexts=8, groups_identical_at_actual_layout=bool(all(ok)),
                               rows_identical_to_one_context_layout=float(np.mean(agree_other)))
            res[arm] = r
            del gen; torch.cuda.empty_cache()
            print(arm, r, flush=True)
    res["status"] = "pass" if all(isinstance(v, dict) and v["nested"]["groups_identical_at_actual_layout"] and
                                  v["coupled"]["groups_identical_at_actual_layout"] for v in res.values() if isinstance(v, dict)) else "FAIL"
    res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    job.close()
    print("written", OUT, res["status"])


if __name__ == "__main__":
    main()
