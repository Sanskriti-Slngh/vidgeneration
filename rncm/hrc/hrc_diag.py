"""Per-checkpoint optimization diagnostics (CPU only; CUDA never initialized). Requested 2026-12-30: report the 500,
1,500 and 3,750-step diagnostics separately -- posterior entropy, code usage, posterior gain, KL and gradient flow.
For each checkpoint of an arm:
  * code usage (E only, cheap): on dev2 contexts 0..255 with the keyed posterior draw (SEED_VAL): mean entropy of q per
    slot (Hq), distinct codes per level, code-usage perplexity per level (exp of the entropy of the pooled code histogram),
    distinct z1 tuples, and the data dependence of q: mean total-variation distance between q(z1 | video i) and the
    average q over videos (0 = q ignores the video).
  * gain / KL / active slots: read from the run's own validation at that step (log.jsonl; 256 dev2 contexts, SEED_VAL,
    2 masks); at the midpoint (3,750 = gen_120k.pt) from the midpoint evaluation lik_mid.pt (256 contexts, SEED_POST,
    4 masks) when present. The source is recorded.
  * gradient flow: one fixed batch of 32 dev2 videos (contexts 256..287; not validation contexts), the recipe's own
    loss at that step (role mix, temperature); per loss group (realizer rows R/R1/R2/R0/RH, rate A, rate B, prior P),
    the L2 gradient norm reaching E's level-1 path, E's level-2 path, E's shared trunk, and M's slot embeddings of level
    1 and 2; plus M's whole-network norm. A realizer that ignores the concepts sends ~0 gradient into M_z* and E_head*.
usage: venv python rncm/hrc/hrc_diag.py --arm HRC_s40 --recipe v1 [--steps 500,1500,3750]
-> results/hrc/diag/<arm>_diag.json"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import hrc_model as HM, hrc_loss as HL, hrc_sample as HS  # noqa: E402

SEED_VAL = 41001
GROUPS_LOSS = dict(realizer=("R", "R1", "R2", "R0", "RH"), rate_A=("A",), rate_B=("B",), prior_P=("P",))


def param_groups(m):
    P = dict(m.post.named_parameters())
    pick = lambda pre: [P[k] for k in P if k.startswith(pre)]
    return dict(E_level1=pick(("h1.", "q1", "b1.", "n1.")), E_level2=pick(("h2.", "q2", "z1_emb", "b2.", "n2.", "z1_pos")),
                E_trunk=pick(("emb.", "cpos", "ctx_proj")), M_z1=[m.z_emb[0]], M_z2=[m.z_emb[1]],
                M_all=[p for n, p in m.named_parameters() if not n.startswith("post.")])


def ckpt_path(arm, step):
    gd = os.path.join(H.RUNS, f"gen_{arm}")
    p = os.path.join(gd, f"gen_step{step:05d}.pt")
    if not os.path.exists(p) and step == 3750:
        p = os.path.join(gd, "gen_120k.pt")
    return p


@torch.no_grad()
def code_usage(m, ctx, codes):
    ids = torch.arange(ctx.shape[0])
    z1, z2, lq1, lq2 = HS.posterior_plan(m, ctx, codes, ids, SEED_VAL)
    out = {}
    for lv, z, lq, C in ((1, z1, lq1, HM.C1), (2, z2, lq2, HM.C2)):
        lq = F.log_softmax(lq, -1); q = lq.exp()
        hist = torch.bincount(z.reshape(-1), minlength=C).float(); hist /= hist.sum()
        ent = float(-(hist[hist > 0] * hist[hist > 0].log()).sum())
        qbar = q.mean(0, keepdim=True)
        out[f"Hq{lv}"] = float(-(q * lq).sum(-1).mean())
        out[f"distinct_z{lv}_codes"] = int(z.unique().numel())
        out[f"usage_perplexity_z{lv}"] = float(np.exp(ent))
        out[f"q{lv}_data_dependence_tv"] = float(0.5 * (q - qbar).abs().sum(-1).mean())
    out["distinct_z1_tuples"] = int(len({tuple(r) for r in z1.tolist()}))
    return out


def grad_flow(m, ctx, codes, recipe, step):
    m.train()
    shares = HL.RECIPES[recipe]["shares"]
    torch.manual_seed(0)
    loss, st, P = HL.step_loss(m, ctx, codes, shares=shares, tau=HL.tau_at(recipe, step), return_parts=True)
    T = P["terms"]
    groups = param_groups(m)
    out = {}
    for gname, roles in GROUPS_LOSS.items():
        term = sum(HL.WEIGHTS[r] * T[r] for r in roles if shares.get(r, 0.0) > 0) / HL.N
        if not torch.is_tensor(term) or not term.requires_grad:
            continue
        row = {}
        for k, ps in groups.items():
            g = torch.autograd.grad(term, ps, allow_unused=True, retain_graph=True)
            row[k] = float(sum(float(x.norm()) ** 2 for x in g if x is not None) ** 0.5)
        out[gname] = row
    m.eval()
    return dict(per_loss_group=out, tau=HL.tau_at(recipe, step), batch_stats={k: st[k] for k in ("Hq1", "Hq2", "kl1", "kl2", "distinct_z1", "distinct_z2")})


def logged_val(arm, step):
    p = os.path.join(H.RUNS, f"gen_{arm}", "log.jsonl")
    for line in open(p):
        j = json.loads(line)
        if "eval" in j and j["eval"].get("step") == step:
            e = j["eval"]
            return dict(source="training validation (log.jsonl)", **{k: e.get(k) for k in (
                "gain", "rec_full", "rec_none", "kl1_level", "kl2_level", "active1", "active2", "hit1", "hit2",
                "Hq1", "Hq2", "distinct_z1_codes", "distinct_z2_codes")})
    mp = os.path.join(H.RUNS, "eval", f"{arm}_mid", "lik_mid.pt")
    if step == 3750 and os.path.exists(mp):
        s = torch.load(mp, weights_only=False)["summary"]
        return dict(source="midpoint evaluation (lik_mid.pt)", **{k: s.get(k) for k in (
            "gain", "rec_full", "rec_none", "kl1_level", "kl2_level", "active1", "active2", "hit1", "hit2",
            "active1_share", "active2_share", "Hq1", "Hq2", "distinct_z1_codes", "distinct_z2_codes")})
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--recipe", default="v1", choices=tuple(HL.RECIPES))
    ap.add_argument("--steps", default="500,1500,3750")
    a = ap.parse_args()
    import hrc_eval as HE
    ev = H.C.dev2()
    tok = H.C.load_tok("A_ovr", dev="cpu")
    vcodes, vctx = H.C.encode(tok, ev.frames[:256], bs=128, dev="cpu")
    gcodes, gctx = H.C.encode(tok, ev.frames[256:288], bs=32, dev="cpu")
    out_p = os.path.join(H.RES, "diag", f"{a.arm}_diag.json"); os.makedirs(os.path.dirname(out_p), exist_ok=True)
    res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    res.update(arm=a.arm, recipe=a.recipe)
    for step in [int(s) for s in a.steps.split(",")]:
        p = ckpt_path(a.arm, step)
        if not os.path.exists(p):
            res[str(step)] = dict(missing=p); continue
        m = HE.load_model(p, torch.device("cpu"))
        r = dict(checkpoint=os.path.relpath(p, H.RNCM), code_usage=code_usage(m, vctx.float(), vcodes),
                 validation=logged_val(a.arm, step), gradient_flow=grad_flow(m, gctx.float(), gcodes, a.recipe, step))
        res[str(step)] = r
        json.dump(res, open(out_p, "w"), indent=1, default=float)
        print(step, json.dumps(r, default=float)[:600], flush=True)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
