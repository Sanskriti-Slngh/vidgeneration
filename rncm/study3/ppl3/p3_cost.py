"""PPL-3 inference-cost accounting (PROTOCOL_PPL3.md §1.1, §5.4). GPU, PPL-3 ledger, seed-40 checkpoints (calls and FLOPs
are architectural; latency is measured once).

For every arm and condition the samples are drawn through the SAME code path the evaluations used:
  G-FLAT std / p3      s3sampler.sample(gen, 'flat')                       (eval3.std_stage, batched_sample)
  G-HIER               s3sampler.sample(gen, 'hier')
  G-LAT (Study 3)      s3sampler.sample(gen, 'lat') (original draw_S / draw_R)
  DP, plan arms        p2sample.install(prior) + s3sampler.sample(gen, 'lat')   (eval_p2 std / p3)
  plan prefixes        p2sample.draw_plan(m) + p2sample.realize(hidden)       (eval_p2 prefix, p3eval compact)
  ORACLE               posterior_plan + realize (diagnostic only: needs the true future)
  G-FLAT n-call        p3eval.flat_sample(n)
Measured per condition:
  calls     forward hooks on every transformer module that runs a sequence (gen.tf, DP.tf, the posterior's blocks):
            number of calls per sample batch and their sequence lengths
  FLOPs     torch.utils.flop_counter.FlopCounterMode over the whole sampling of 8 samples, divided by 8 (matmuls and
            attention; elementwise ops excluded), split by module (generator / dedicated prior / posterior)
  latency   seconds per 256-sample batch, generation only (plan + realization), median of 3 interleaved repetitions on
            the SHARED GPU (other users' load included), and decode + detect separately
Output: results/s3/ppl3/cost.json"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3eval as PE  # noqa: E402  (PPL-3 ledger; eval_p2 arms)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402
Q, EP, E3, PS, SS, CG, Mo = PE.Q, PE.EP, PE.E3, PE.PS, PE.SS, PE.CG, PE.Mo
C = Q.C
dev = PE.dev
N_S = PE.N_S


class Counter:
    def __init__(self):
        self.calls = []
        self.hs = []

    def attach(self, name, mod):
        def hook(m, inp, out, name=name):
            x = inp[0]
            self.calls.append((name, int(x.shape[1])))
        self.hs.append(mod.register_forward_hook(hook))

    def close(self):
        for h in self.hs:
            h.remove()


def counted(models, fn):
    c = Counter()
    for nm, m in models.items():
        if m is None:
            continue
        if hasattr(m, "tf"):
            c.attach(nm + ".tf", m.tf)
        if hasattr(m, "post") and hasattr(m.post, "blocks"):
            c.attach(nm + ".post", m.post.blocks[0])
    try:
        fn()
    finally:
        c.close()
    agg = {}
    for nm, L in c.calls:
        a = agg.setdefault(nm, dict(calls=0, seq_lens=[]))
        a["calls"] += 1
        if L not in a["seq_lens"]:
            a["seq_lens"].append(L)
    return agg


def flops_of(fn):
    fc = FlopCounterMode(display=False)
    with fc:
        fn()
    return fc.get_total_flops()


def timed(fn, reps=3):
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.time(); fn(); torch.cuda.synchronize(); ts.append(time.time() - t)
    return ts


def main():
    job = C.ledger.Job("PPL3 cost accounting", mem_gib=C.MEM_EVAL)
    E3.JOB = job
    tok = C.load_tok("A_ovr")
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:256])
    ids = torch.arange(256, device=dev)
    s = 40
    gflat = E3.load_gen("flat", Q.P.GFLAT_GEN(s))
    ghier = E3.load_gen("hier", Q.P.GHIER_GEN[s])
    glat = E3.load_gen("lat", Q.P.GLAT_GEN(s))
    dp = CG.DPrior(); dp.load_state_dict(torch.load(Q.GEN2(f"DP_s{s}"), map_location="cpu")); dp = dp.to(dev).eval()
    c0 = CG.CatGenS(); c0.load_state_dict(torch.load(Q.GEN2(f"C0_s{s}"), map_location="cpu")); c0 = c0.to(dev).eval()
    sv, rv = E3.SEED_VAL, E3.SEED_VAL + 500

    def via_sample(gen, arm, prior_fn=None, order="random"):
        def f(c, i):
            if prior_fn is not None:
                PS.install(prior_fn, order)
            try:
                return SS.sample(gen, arm, c, i, sv, rv)[0]
            finally:
                PS.uninstall()
        return f

    def prefix(gen, prior_fn, m, order="slot"):
        def f(c, i):
            if m == 0:
                return PS.realize(gen, c, i, rv, torch.zeros(len(c), N_S, dtype=torch.long, device=dev), torch.ones(len(c), N_S, dtype=torch.bool, device=dev))
            sp, h = PS.draw_plan(prior_fn, c, i, sv, order, m=m)
            return PS.realize(gen, c, i, rv, sp, h)
        return f

    def oracle(gen, m=20):
        def f(c, i):
            post = PS.posterior_plan(gen, c, true[:len(c)], i)
            vis = EP.first_subset(len(c), m)
            return PS.realize(gen, c, i, rv, post, ~vis)
        return f

    def flat_n(k):
        return lambda c, i: PE.flat_sample(gflat, c, i, rv, k)

    jp_c0, jp_glat, dpf = PS.joint_prior(c0), PS.joint_prior(glat), PS.dedicated_prior(dp)
    conds = {
        "G-FLAT std (s3sampler flat: S 1/3/5/11 + R 19/45/75/181)": (dict(gen=gflat), via_sample(gflat, "flat")),
        "G-HIER std (CSampler forward(2) x 2 group pairs)": (dict(gen=ghier), via_sample(ghier, "hier")),
        "G-LAT std (Study 3 draw_S / draw_R)": (dict(gen=glat), via_sample(glat, "lat")),
        "DP std (dedicated prior plan + G-LAT realizer)": (dict(gen=glat, dp=dp), via_sample(glat, "lat", dpf)),
        "plan arm std (C0; same for CA / CB / CAB / G-LAT-40 / PPL-3 arms)": (dict(gen=c0), via_sample(c0, "lat", jp_c0)),
        "plan arm std, slot order": (dict(gen=c0), via_sample(c0, "lat", jp_c0, "slot")),
        "ORACLE (posterior plan + realization; diagnostic)": (dict(gen=c0), oracle(c0)),
    }
    for m in (0, 1, 2, 4, 8, 20):
        conds[f"plan arm PRIOR plan of m = {m} slots (slot order)"] = (dict(gen=c0), prefix(c0, jp_c0, m))
    for m in (1, 2, 4, 8):
        conds[f"plan arm PRIOR plan of m = {m} slots (random order)"] = (dict(gen=c0), prefix(c0, jp_c0, m, "random"))
    for k in PE.FLAT_PASSES:
        conds[f"G-FLAT {k} calls (cosine schedule, p3eval.flatcalls)"] = (dict(gen=gflat), flat_n(k))
    out = {}
    with torch.no_grad():
        for nm, (models, fn) in conds.items():
            calls = counted(models, lambda: fn(ctx[:8], ids[:8]))
            fl = flops_of(lambda: fn(ctx[:8], ids[:8])) / 8
            out[nm] = dict(calls_per_sample_batch=calls, flops_per_sample=fl)
            job.tick()
        for rep in range(3):                                      # interleaved latency repetitions
            for nm, (models, fn) in conds.items():
                out[nm].setdefault("latency_s_256", []).extend(timed(lambda: fn(ctx, ids), reps=1))
            job.tick()
        import evalmetrics as EM
        codes = via_sample(c0, "lat", jp_c0)(ctx, ids)
        dd = timed(lambda: EM.detect(C.decode(tok, codes)[:, None]), reps=3)
    for nm in out:
        out[nm]["latency_median_s_256"] = float(np.median(out[nm]["latency_s_256"]))
        out[nm]["generator_calls"] = sum(v["calls"] for k, v in out[nm]["calls_per_sample_batch"].items() if k.endswith(".tf"))
        out[nm]["GFLOPs_per_sample"] = out[nm]["flops_per_sample"] / 1e9
    res = dict(conditions=out, decode_detect_s_256=dict(each=dd, median=float(np.median(dd))),
               note="calls counted with forward hooks on the transformer modules (gen.tf: 660 tokens for G-FLAT / G-HIER, 680 for plan arms; "
                    "DP.tf: 340); 'post' = the posterior encoder's first cross-attention block (ORACLE only). Latency: shared TITAN RTX, "
                    "other users' processes running; medians of 3 interleaved repetitions.",
               at=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(res, open(os.path.join(Q.RES, "cost.json"), "w", encoding="utf-8"), indent=1)
    job.close()
    for nm, r in out.items():
        print(f"{nm:70s} calls {r['generator_calls']:2d} {json.dumps(r['calls_per_sample_batch'])} GFLOPs/sample {r['GFLOPs_per_sample']:.2f} lat {r['latency_median_s_256']:.2f}s")


if __name__ == "__main__":
    main()
